
from typing import Dict, Optional

import torch
import torch.nn as nn

from models.vit_attention import ViTPatchAttention
from models.bs_channel_state import BSChannelFeatureBuilder
from models.bs_subcarrier_allocator import BSSubcarrierAllocator


class BSSchedulerSystem(nn.Module):
    """
    只实现 BS 端:
        1) 从多用户图像提取 patch attention
        2) 接收“来自真实物理信道”的频域信道状态
        3) 输出子载波分配策略

    关键变化:
        - 不再默认在内部独立随机生成一份信道给 BS
        - 最终主链路应显式传入 channel_gain 或 channel_feat
        - 这样 BS 调度与真实 OFDM 物理传输就能共享同一份底层信道
    """

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.users = int(getattr(opt, "users"))
        self.num_subcarriers = int(getattr(opt, "M"))
        self.patch_dim = int(getattr(opt, "tx_patch_grid", 8)) ** 2

        self.vit_attention = ViTPatchAttention(
            model_name=getattr(opt, "vit_model_name", "deit_tiny_patch16_224.fb_in1k"),
            pretrained=bool(getattr(opt, "use_pretrained_vit", True)),
            vit_input_size=int(getattr(opt, "vit_input_size", 224)),
            target_grid=int(getattr(opt, "tx_patch_grid", 8)),
            input_range="minus_one_to_one",
            normalize_scores=True,
            freeze=bool(getattr(opt, "freeze_vit", True)),
            device=self.device,
        )

        self.channel_feature_builder = BSChannelFeatureBuilder(opt, device=self.device)
        self.allocator = BSSubcarrierAllocator(opt)

        self.to(self.device)

    @torch.no_grad()
    def extract_patch_scores(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.ndim != 5:
            raise ValueError(f"imgs must be [B,U,C,H,W], got {tuple(imgs.shape)}")
        B, U, C, H, W = imgs.shape
        if U != self.users:
            raise ValueError(f"Expected users={self.users}, got {U}")

        flat = imgs.view(B * U, C, H, W).to(self.device)
        patch_scores = self.vit_attention(flat)                         # [B*U, P]
        patch_scores = patch_scores.view(B, U, self.patch_dim)         # [B, U, P]
        return patch_scores

    def forward(
        self,
        imgs: torch.Tensor,
        channel_gain: Optional[torch.Tensor] = None,
        channel_feat: Optional[torch.Tensor] = None,
        temperature: Optional[float] = None,
        hard: bool = False,
    ) -> Dict[str, torch.Tensor]:
        imgs = imgs.to(self.device)
        B = imgs.shape[0]

        patch_scores = self.extract_patch_scores(imgs)                 # [B, U, P]

        if channel_gain is None and channel_feat is None:
            raise ValueError(
                "BSSchedulerSystem.forward now requires channel_gain or channel_feat "
                "from the shared physical channel. "
                "建议流程: 先生成真实多径 taps -> H_true -> channel_gain/channel_feat，"
                "再把这同一份 channel_gain/channel_feat 传给 BSSchedulerSystem。"
            )

        gain = None
        feat = None

        if channel_gain is not None:
            gain = channel_gain.to(self.device)
            if gain.ndim != 3 or gain.shape[1] != self.users or gain.shape[2] != self.num_subcarriers:
                raise ValueError(
                    f"channel_gain must be [B,{self.users},{self.num_subcarriers}], got {tuple(gain.shape)}"
                )
            feat = (
                channel_feat.to(self.device)
                if channel_feat is not None
                else self.channel_feature_builder._build_feature(gain)
            )
        else:
            feat = channel_feat.to(self.device)
            if feat.ndim not in (3, 4) or feat.shape[1] != self.users or feat.shape[2] != self.num_subcarriers:
                raise ValueError(
                    f"channel_feat must be [B,{self.users},{self.num_subcarriers}] or [B,{self.users},{self.num_subcarriers},C], got {tuple(feat.shape)}"
                )

        alloc_dict = self.allocator(
            patch_scores=patch_scores,
            channel_feat=feat,
            temperature=temperature,
            hard=hard,
        )

        return {
            "patch_scores": patch_scores,
            "channel_gain": gain,
            "channel_feat": feat,
            **alloc_dict,
        }
