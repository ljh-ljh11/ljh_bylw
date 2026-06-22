from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from models.bs_channel_state import channel_feature_dim_from_mode
except Exception:
    from bs_channel_state import channel_feature_dim_from_mode


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BSSubcarrierAllocator(nn.Module):
    """
    BS-side subcarrier allocator.

    channel_feat can be either [B,U,M] or [B,U,M,C].  The multi-feature mode lets
    the allocator see both frequency selectivity and large-scale user strength.
    The output always exposes both hard_mask and alloc_prob so downstream modules
    can avoid thresholding soft probabilities.
    """

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.users = int(getattr(opt, "users"))
        self.num_subcarriers = int(getattr(opt, "M"))
        self.patch_dim = int(getattr(opt, "tx_patch_grid", 8)) ** 2

        self.semantic_dim = int(getattr(opt, "bs_semantic_dim", 64))
        self.channel_dim = int(getattr(opt, "bs_channel_dim", 32))
        self.fusion_hidden_dim = int(getattr(opt, "bs_fusion_hidden_dim", 64))
        self.dropout = float(getattr(opt, "bs_dropout", 0.0))
        self.temperature = float(getattr(opt, "bs_softmax_temperature", 1.0))
        self.channel_feature_mode = str(getattr(opt, "bs_channel_feature_mode", "normalized_plus_raw")).lower()
        if self.channel_feature_mode == "norm":
            self.channel_feature_mode = "normalized"
        if self.channel_feature_mode == "rich":
            self.channel_feature_mode = "normalized_plus_raw"
        self.channel_feature_dim = int(
            getattr(opt, "bs_channel_feature_dim", channel_feature_dim_from_mode(self.channel_feature_mode))
        )

        self.semantic_mlp = MLP(
            in_dim=self.patch_dim,
            hidden_dim=max(self.semantic_dim, self.patch_dim),
            out_dim=self.semantic_dim,
            dropout=self.dropout,
        )

        self.channel_mlp = nn.Sequential(
            nn.Linear(self.channel_feature_dim, self.channel_dim),
            nn.GELU(),
            nn.Linear(self.channel_dim, self.channel_dim),
        )

        self.score_head = nn.Sequential(
            nn.Linear(self.semantic_dim + self.channel_dim, self.fusion_hidden_dim),
            nn.LayerNorm(self.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.fusion_hidden_dim, 1),
        )

    def forward(
        self,
        patch_scores: torch.Tensor,
        channel_feat: torch.Tensor,
        temperature: Optional[float] = None,
        hard: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if patch_scores.ndim != 3:
            raise ValueError(f"patch_scores must be [B,U,P], got {tuple(patch_scores.shape)}")
        if channel_feat.ndim == 3:
            channel_feat = channel_feat.unsqueeze(-1)
        if channel_feat.ndim != 4:
            raise ValueError(f"channel_feat must be [B,U,M] or [B,U,M,C], got {tuple(channel_feat.shape)}")

        B, U, P = patch_scores.shape
        B2, U2, M, C = channel_feat.shape
        if B != B2 or U != U2:
            raise ValueError(
                f"patch_scores shape {tuple(patch_scores.shape)} and channel_feat shape "
                f"{tuple(channel_feat.shape)} are incompatible"
            )
        if U != self.users:
            raise ValueError(f"Expected users={self.users}, got {U}")
        if P != self.patch_dim:
            raise ValueError(f"Expected patch_dim={self.patch_dim}, got {P}")
        if M != self.num_subcarriers:
            raise ValueError(f"Expected num_subcarriers={self.num_subcarriers}, got {M}")
        if C != self.channel_feature_dim:
            raise ValueError(
                f"Expected channel feature dim {self.channel_feature_dim}, got {C}. "
                f"Check bs_channel_feature_mode/cache/checkpoint compatibility."
            )

        tau = float(self.temperature if temperature is None else temperature)
        tau = max(tau, 1e-6)

        semantic_embed = self.semantic_mlp(patch_scores)                # [B,U,D_sem]
        semantic_embed = semantic_embed.unsqueeze(2).expand(-1, -1, M, -1)

        channel_embed = self.channel_mlp(channel_feat)                  # [B,U,M,D_ch]

        fusion = torch.cat([semantic_embed, channel_embed], dim=-1)
        alloc_logits = self.score_head(fusion).squeeze(-1)              # [B,U,M]

        alloc_prob = F.softmax(alloc_logits / tau, dim=1)
        assign_idx = alloc_prob.argmax(dim=1)                           # [B,M]
        hard_mask = F.one_hot(assign_idx, num_classes=U).permute(0, 2, 1).float()

        if hard and self.training:
            alloc_out = hard_mask - alloc_prob.detach() + alloc_prob
        elif hard:
            alloc_out = hard_mask
        else:
            alloc_out = alloc_prob

        return {
            "alloc_logits": alloc_logits,
            "alloc_prob": alloc_prob,
            "alloc_mask": alloc_out,       # legacy / diagnostics
            "hard_mask": hard_mask,        # always true one-hot hard allocation
            "soft_mask": alloc_prob,       # explicit alias used by the uplink
            "assign_idx": assign_idx,
        }

    @staticmethod
    def sharpness_regularizer(alloc_prob: torch.Tensor) -> torch.Tensor:
        entropy = -(alloc_prob.clamp_min(1e-8) * alloc_prob.clamp_min(1e-8).log()).sum(dim=1)
        return entropy.mean()

    @staticmethod
    def fairness_regularizer(alloc_prob: torch.Tensor) -> torch.Tensor:
        usage = alloc_prob.mean(dim=-1)
        target = torch.full_like(usage, 1.0 / usage.shape[1])
        return F.mse_loss(usage, target)
