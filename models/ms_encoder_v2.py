from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class SharedPatchEncoder(nn.Module):
    """Shared patch encoder: [B,P,3,H_p,W_p] -> [B,P,D]."""

    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        if patches.ndim != 5:
            raise ValueError(f"patches must be [B,P,C,H_p,W_p], got {tuple(patches.shape)}")
        B, P, C, H_p, W_p = patches.shape
        x = patches.reshape(B * P, C, H_p, W_p)
        x = self.backbone(x)
        x = self.proj(x)
        return x.reshape(B, P, -1)


class MSEncoder(nn.Module):
    """
    Single-user semantic patch encoder with explicit hard/soft allocation inputs.

    alloc_hard_mask decides which subcarriers really exist in the physical grid.
    alloc_soft_mask is used only for differentiable soft-capacity estimation.
    This avoids thresholding soft probabilities and accidentally producing an
    empty allocation when train_hard_alloc=False.
    """

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.image_size = int(getattr(opt, "image_size", 64))
        self.tx_patch_grid = int(getattr(opt, "tx_patch_grid", 8))
        self.num_patches = self.tx_patch_grid ** 2
        self.S = int(getattr(opt, "S"))
        self.M = int(getattr(opt, "M"))
        self.q_patch = int(getattr(opt, "ms_q_patch", 4))
        self.patch_hidden_dim = int(getattr(opt, "ms_patch_encoder_hidden", 64))
        self.patch_latent_dim = int(getattr(opt, "ms_patch_latent_dim", getattr(opt, "C_channel", 16)))
        self.normalize_patch_symbols = bool(getattr(opt, "ms_normalize_patch_symbols", True))
        self.soft_prefix_tau = float(getattr(opt, "ms_soft_prefix_tau", 0.25))
        self.use_st_prefix = bool(getattr(opt, "ms_use_st_prefix", True))

        if self.image_size % self.tx_patch_grid != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by tx_patch_grid={self.tx_patch_grid}"
            )
        if self.q_patch <= 0:
            raise ValueError("ms_q_patch must be > 0")

        self.patch_h = self.image_size // self.tx_patch_grid
        self.patch_w = self.image_size // self.tx_patch_grid
        self.required_total = self.num_patches * self.q_patch

        self.patch_encoder = SharedPatchEncoder(
            in_channels=3,
            hidden_dim=self.patch_hidden_dim,
            latent_dim=self.patch_latent_dim,
        )
        self.symbol_head = nn.Sequential(
            nn.Linear(self.patch_latent_dim, self.patch_hidden_dim),
            nn.GELU(),
            nn.Linear(self.patch_hidden_dim, 2 * self.q_patch),
        )
        self.to(self.device)

    def patchify(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim != 4:
            raise ValueError(f"img must be [B,3,H,W], got {tuple(img.shape)}")
        B, C, H, W = img.shape
        if C != 3:
            raise ValueError(f"Expected 3-channel image, got C={C}")
        if H != self.image_size or W != self.image_size:
            raise ValueError(
                f"Expected image size [{self.image_size}, {self.image_size}], got [{H}, {W}]"
            )
        patches = img.unfold(2, self.patch_h, self.patch_h).unfold(3, self.patch_w, self.patch_w)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        return patches.reshape(B, self.num_patches, C, self.patch_h, self.patch_w)

    def encode_patches(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        patches = self.patchify(img)
        patch_latent = self.patch_encoder(patches)
        return patches, patch_latent

    def latent_to_symbols(self, patch_latent: torch.Tensor) -> torch.Tensor:
        if patch_latent.ndim != 3:
            raise ValueError(f"patch_latent must be [B,P,D], got {tuple(patch_latent.shape)}")
        B, P, _D = patch_latent.shape
        out = self.symbol_head(patch_latent)
        out = out.reshape(B, P, self.q_patch, 2)
        patch_symbols = torch.complex(out[..., 0], out[..., 1])
        if self.normalize_patch_symbols:
            power = patch_symbols.abs().pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8)
            patch_symbols = patch_symbols / power.sqrt()
        return patch_symbols

    def _squeeze_user_mask(self, mask: torch.Tensor, name: str) -> torch.Tensor:
        mask = mask.to(self.device)
        if mask.ndim == 3:
            if mask.shape[1] != 1:
                raise ValueError(f"When {name} is 3D, expected [B,1,M], got {tuple(mask.shape)}")
            mask = mask[:, 0, :]
        if mask.ndim != 2 or mask.shape[1] != self.M:
            raise ValueError(f"{name} must be [B,M] or [B,1,M], got {tuple(mask.shape)}")
        return mask

    def _resolve_alloc_mask_hard(
        self,
        alloc_hard_mask: Optional[torch.Tensor],
        alloc_mask_legacy: Optional[torch.Tensor],
        assign_idx: Optional[torch.Tensor],
        user_index: Optional[int],
    ) -> torch.Tensor:
        if alloc_hard_mask is not None:
            return self._squeeze_user_mask(alloc_hard_mask, "alloc_hard_mask") > 0.5

        if assign_idx is not None:
            if user_index is None:
                raise ValueError("user_index must be provided when using assign_idx")
            assign_idx = assign_idx.to(self.device)
            if assign_idx.ndim != 2 or assign_idx.shape[1] != self.M:
                raise ValueError(f"assign_idx must be [B,M], got {tuple(assign_idx.shape)}")
            return assign_idx.eq(int(user_index))

        if alloc_mask_legacy is not None:
            return self._squeeze_user_mask(alloc_mask_legacy, "alloc_mask") > 0.5

        raise ValueError("Provide alloc_hard_mask, assign_idx+user_index, or legacy alloc_mask.")

    def _estimate_soft_subcarrier_count(
        self,
        alloc_soft_mask: Optional[torch.Tensor],
        alloc_mask_legacy: Optional[torch.Tensor],
        alloc_mask_hard: torch.Tensor,
    ) -> torch.Tensor:
        if alloc_soft_mask is not None:
            return self._squeeze_user_mask(alloc_soft_mask, "alloc_soft_mask").sum(dim=-1)
        if alloc_mask_legacy is not None:
            return self._squeeze_user_mask(alloc_mask_legacy, "alloc_mask").sum(dim=-1)
        return alloc_mask_hard.float().sum(dim=-1)

    def _build_sorted_subcarriers_one(
        self,
        alloc_mask_hard_one: torch.Tensor,
        channel_gain_one: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        sc_idx = torch.nonzero(alloc_mask_hard_one, as_tuple=False).squeeze(-1)
        K = int(sc_idx.numel())
        sorted_sc_padded = torch.full((self.M,), -1, dtype=torch.long, device=channel_gain_one.device)
        sorted_gain_padded = torch.zeros((self.M,), dtype=channel_gain_one.dtype, device=channel_gain_one.device)
        if K == 0:
            return sc_idx, sorted_sc_padded, sorted_gain_padded, 0
        sc_gain = channel_gain_one[sc_idx]
        order = torch.argsort(sc_gain, descending=True)
        sorted_sc_valid = sc_idx[order]
        sorted_gain_valid = sc_gain[order]
        sorted_sc_padded[:K] = sorted_sc_valid
        sorted_gain_padded[:K] = sorted_gain_valid
        return sorted_sc_valid, sorted_sc_padded, sorted_gain_padded, K

    def _build_hard_prefix_mask(self, capacity_hard: torch.Tensor, total_len: int) -> torch.Tensor:
        pos = torch.arange(total_len, device=capacity_hard.device).unsqueeze(0)
        return (pos < capacity_hard.unsqueeze(1)).float()

    def _build_soft_prefix_mask(
        self,
        capacity_soft: torch.Tensor,
        total_len: int,
        tau: Optional[float] = None,
    ) -> torch.Tensor:
        tau = self.soft_prefix_tau if tau is None else float(tau)
        tau = max(tau, 1e-6)
        pos = torch.arange(total_len, device=capacity_soft.device, dtype=capacity_soft.dtype).unsqueeze(0)
        return torch.sigmoid((capacity_soft.unsqueeze(1) - pos - 0.5) / tau)

    def _build_resource_order(self, sorted_sc_valid_one: torch.Tensor) -> torch.Tensor:
        K = int(sorted_sc_valid_one.numel())
        if K == 0:
            return torch.empty(0, 2, dtype=torch.long, device=sorted_sc_valid_one.device)
        s_idx = torch.arange(self.S, device=sorted_sc_valid_one.device).repeat_interleave(K)
        m_idx = sorted_sc_valid_one.repeat(self.S)
        return torch.stack([s_idx, m_idx], dim=-1)

    def _map_serial_to_grid_one(self, serial_symbols_used_one: torch.Tensor, resource_order_one: torch.Tensor) -> torch.Tensor:
        tx_grid_one = torch.zeros(
            self.S, self.M,
            dtype=serial_symbols_used_one.dtype,
            device=serial_symbols_used_one.device,
        )
        if resource_order_one.numel() == 0:
            return tx_grid_one
        L = min(serial_symbols_used_one.shape[0], resource_order_one.shape[0])
        idx = resource_order_one[:L]
        tx_grid_one[idx[:, 0], idx[:, 1]] = serial_symbols_used_one[:L]
        return tx_grid_one

    def forward(
        self,
        img: torch.Tensor,
        patch_scores: torch.Tensor,
        channel_gain: torch.Tensor,
        alloc_mask: Optional[torch.Tensor] = None,
        alloc_hard_mask: Optional[torch.Tensor] = None,
        alloc_soft_mask: Optional[torch.Tensor] = None,
        assign_idx: Optional[torch.Tensor] = None,
        user_index: Optional[int] = None,
        soft_prefix_tau: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        img = img.to(self.device)
        patch_scores = patch_scores.to(self.device)
        channel_gain = channel_gain.to(self.device)

        if img.ndim != 4:
            raise ValueError(f"img must be [B,3,H,W], got {tuple(img.shape)}")
        if patch_scores.ndim != 2:
            raise ValueError(f"patch_scores must be [B,P], got {tuple(patch_scores.shape)}")
        if channel_gain.ndim != 2:
            raise ValueError(f"channel_gain must be [B,M], got {tuple(channel_gain.shape)}")

        B = img.shape[0]
        if patch_scores.shape[0] != B:
            raise ValueError("img and patch_scores batch size mismatch")
        if channel_gain.shape[0] != B:
            raise ValueError("img and channel_gain batch size mismatch")
        if patch_scores.shape[1] != self.num_patches:
            raise ValueError(f"Expected patch_scores.shape[1] == {self.num_patches}, got {patch_scores.shape[1]}")
        if channel_gain.shape[1] != self.M:
            raise ValueError(f"Expected channel_gain.shape[1] == {self.M}, got {channel_gain.shape[1]}")

        alloc_mask_hard = self._resolve_alloc_mask_hard(
            alloc_hard_mask=alloc_hard_mask,
            alloc_mask_legacy=alloc_mask,
            assign_idx=assign_idx,
            user_index=user_index,
        )
        k_soft = self._estimate_soft_subcarrier_count(
            alloc_soft_mask=alloc_soft_mask,
            alloc_mask_legacy=alloc_mask,
            alloc_mask_hard=alloc_mask_hard,
        )

        num_alloc_subcarriers_hard = alloc_mask_hard.long().sum(dim=-1)
        capacity_hard = self.S * num_alloc_subcarriers_hard
        capacity_soft = self.S * k_soft

        patches, patch_latent = self.encode_patches(img)
        patch_symbols = self.latent_to_symbols(patch_latent)

        sorted_patch_idx = torch.argsort(patch_scores, dim=-1, descending=True)
        patch_order_inverse = torch.argsort(sorted_patch_idx, dim=-1)

        gather_idx = sorted_patch_idx.unsqueeze(-1).expand(-1, -1, self.q_patch)
        patch_symbols_sorted = torch.gather(patch_symbols, dim=1, index=gather_idx)
        serial_symbols = patch_symbols_sorted.reshape(B, self.required_total)

        serial_mask_hard = self._build_hard_prefix_mask(
            capacity_hard=capacity_hard.clamp(max=self.required_total),
            total_len=self.required_total,
        )
        serial_mask_soft = self._build_soft_prefix_mask(
            capacity_soft=capacity_soft.clamp(max=float(self.required_total)),
            total_len=self.required_total,
            tau=soft_prefix_tau,
        )
        if self.use_st_prefix:
            serial_mask_st = serial_mask_hard - serial_mask_soft.detach() + serial_mask_soft
        else:
            serial_mask_st = serial_mask_hard

        serial_symbols_used = serial_symbols * serial_mask_st.to(serial_symbols.dtype)

        tx_grid = torch.zeros(B, self.S, self.M, dtype=serial_symbols.dtype, device=self.device)
        sorted_subcarrier_idx = torch.full((B, self.M), -1, dtype=torch.long, device=self.device)
        sorted_subcarrier_gain = torch.zeros((B, self.M), dtype=channel_gain.dtype, device=self.device)

        for b in range(B):
            sorted_sc_valid_b, sorted_sc_padded_b, sorted_gain_padded_b, _K_b = self._build_sorted_subcarriers_one(
                alloc_mask_hard_one=alloc_mask_hard[b],
                channel_gain_one=channel_gain[b],
            )
            sorted_subcarrier_idx[b] = sorted_sc_padded_b
            sorted_subcarrier_gain[b] = sorted_gain_padded_b
            resource_order_b = self._build_resource_order(sorted_sc_valid_b)
            tx_grid[b] = self._map_serial_to_grid_one(serial_symbols_used[b], resource_order_b)

        return {
            "patches": patches,
            "patch_latent": patch_latent,
            "patch_symbols": patch_symbols,
            "sorted_patch_idx": sorted_patch_idx,
            "patch_order_inverse": patch_order_inverse,
            "patch_symbols_sorted": patch_symbols_sorted,
            "serial_symbols": serial_symbols,
            "serial_mask_hard": serial_mask_hard,
            "serial_mask_soft": serial_mask_soft,
            "serial_mask_st": serial_mask_st,
            "serial_symbols_used": serial_symbols_used,
            "tx_grid": tx_grid,
            "alloc_mask_hard": alloc_mask_hard,
            "sorted_subcarrier_idx": sorted_subcarrier_idx,
            "sorted_subcarrier_gain": sorted_subcarrier_gain,
            "num_alloc_subcarriers_hard": num_alloc_subcarriers_hard,
            "k_soft": k_soft,
            "capacity_hard": capacity_hard,
            "capacity_soft": capacity_soft,
            "required_total": torch.full((B,), self.required_total, dtype=torch.long, device=self.device),
        }


class MSPatchDemapper(nn.Module):
    """Map equalized OFDMA grids back to fixed patch-symbol order."""

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.tx_patch_grid = int(getattr(opt, "tx_patch_grid", 8))
        self.num_patches = self.tx_patch_grid ** 2
        self.S = int(getattr(opt, "S"))
        self.M = int(getattr(opt, "M"))
        self.q_patch = int(getattr(opt, "ms_q_patch", 4))
        self.required_total = self.num_patches * self.q_patch
        self.to(self.device)

    def _build_resource_order_from_sorted_subcarriers(self, sorted_sc_valid_one: torch.Tensor) -> torch.Tensor:
        K = int(sorted_sc_valid_one.numel())
        if K == 0:
            return torch.empty(0, 2, dtype=torch.long, device=sorted_sc_valid_one.device)
        s_idx = torch.arange(self.S, device=sorted_sc_valid_one.device).repeat_interleave(K)
        m_idx = sorted_sc_valid_one.repeat(self.S)
        return torch.stack([s_idx, m_idx], dim=-1)

    def _extract_rx_serial_one(
        self,
        rx_grid_one: torch.Tensor,
        sorted_subcarrier_idx_one: torch.Tensor,
        serial_mask_hard_one: torch.Tensor,
        rx_reliability_grid_one: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        valid_sc = sorted_subcarrier_idx_one[sorted_subcarrier_idx_one >= 0]
        resource_order = self._build_resource_order_from_sorted_subcarriers(valid_sc)

        rx_serial_symbols_one = torch.zeros(self.required_total, dtype=rx_grid_one.dtype, device=rx_grid_one.device)
        rx_serial_mask_one = torch.zeros(self.required_total, dtype=torch.float32, device=rx_grid_one.device)
        rx_serial_reliability_one = torch.zeros(self.required_total, dtype=torch.float32, device=rx_grid_one.device)

        if resource_order.numel() == 0:
            return rx_serial_symbols_one, rx_serial_mask_one, rx_serial_reliability_one

        sent_len = int(serial_mask_hard_one.sum().item())
        read_len = min(sent_len, resource_order.shape[0], self.required_total)
        if read_len <= 0:
            return rx_serial_symbols_one, rx_serial_mask_one, rx_serial_reliability_one

        idx = resource_order[:read_len]
        rx_serial_symbols_one[:read_len] = rx_grid_one[idx[:, 0], idx[:, 1]]
        rx_serial_mask_one[:read_len] = 1.0
        if rx_reliability_grid_one is not None:
            rx_serial_reliability_one[:read_len] = rx_reliability_grid_one[idx[:, 0], idx[:, 1]].float()
        else:
            rx_serial_reliability_one[:read_len] = 1.0
        return rx_serial_symbols_one, rx_serial_mask_one, rx_serial_reliability_one

    def forward(
        self,
        rx_grid: torch.Tensor,
        sorted_patch_idx: torch.Tensor,
        sorted_subcarrier_idx: torch.Tensor,
        serial_mask_hard: torch.Tensor,
        rx_reliability_grid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        rx_grid = rx_grid.to(self.device)
        sorted_patch_idx = sorted_patch_idx.to(self.device)
        sorted_subcarrier_idx = sorted_subcarrier_idx.to(self.device)
        serial_mask_hard = serial_mask_hard.to(self.device)
        if rx_reliability_grid is not None:
            rx_reliability_grid = rx_reliability_grid.to(self.device)

        if rx_grid.ndim != 3:
            raise ValueError(f"rx_grid must be [B,S,M], got {tuple(rx_grid.shape)}")
        if sorted_patch_idx.ndim != 2:
            raise ValueError(f"sorted_patch_idx must be [B,P], got {tuple(sorted_patch_idx.shape)}")
        if sorted_subcarrier_idx.ndim != 2:
            raise ValueError(f"sorted_subcarrier_idx must be [B,M], got {tuple(sorted_subcarrier_idx.shape)}")
        if serial_mask_hard.ndim != 2:
            raise ValueError(f"serial_mask_hard must be [B,T], got {tuple(serial_mask_hard.shape)}")
        if rx_reliability_grid is not None and rx_reliability_grid.shape != rx_grid.shape:
            raise ValueError(
                f"rx_reliability_grid must have shape {tuple(rx_grid.shape)}, got {tuple(rx_reliability_grid.shape)}"
            )

        B = rx_grid.shape[0]
        rx_serial_symbols = torch.zeros(B, self.required_total, dtype=rx_grid.dtype, device=self.device)
        rx_serial_mask = torch.zeros(B, self.required_total, dtype=torch.float32, device=self.device)
        rx_serial_reliability = torch.zeros(B, self.required_total, dtype=torch.float32, device=self.device)

        for b in range(B):
            rel_b = None if rx_reliability_grid is None else rx_reliability_grid[b]
            symbols_b, mask_b, reliability_b = self._extract_rx_serial_one(
                rx_grid_one=rx_grid[b],
                sorted_subcarrier_idx_one=sorted_subcarrier_idx[b],
                serial_mask_hard_one=serial_mask_hard[b],
                rx_reliability_grid_one=rel_b,
            )
            rx_serial_symbols[b] = symbols_b
            rx_serial_mask[b] = mask_b
            rx_serial_reliability[b] = reliability_b

        rx_patch_symbols_sorted = rx_serial_symbols.reshape(B, self.num_patches, self.q_patch)
        rx_patch_mask_sorted = rx_serial_mask.reshape(B, self.num_patches, self.q_patch)
        rx_patch_reliability_sorted = rx_serial_reliability.reshape(B, self.num_patches, self.q_patch)

        gather_back = sorted_patch_idx.unsqueeze(-1).expand(-1, -1, self.q_patch)
        rx_patch_symbols = torch.zeros_like(rx_patch_symbols_sorted)
        rx_patch_mask = torch.zeros_like(rx_patch_mask_sorted)
        rx_patch_reliability = torch.zeros_like(rx_patch_reliability_sorted)

        rx_patch_symbols.scatter_(dim=1, index=gather_back, src=rx_patch_symbols_sorted)
        rx_patch_mask.scatter_(dim=1, index=gather_back, src=rx_patch_mask_sorted)
        rx_patch_reliability.scatter_(dim=1, index=gather_back, src=rx_patch_reliability_sorted)

        return {
            "rx_serial_symbols": rx_serial_symbols,
            "rx_serial_mask": rx_serial_mask,
            "rx_serial_reliability": rx_serial_reliability,
            "rx_patch_symbols_sorted": rx_patch_symbols_sorted,
            "rx_patch_mask_sorted": rx_patch_mask_sorted,
            "rx_patch_reliability_sorted": rx_patch_reliability_sorted,
            "rx_patch_symbols": rx_patch_symbols,
            "rx_patch_mask": rx_patch_mask,
            "rx_patch_reliability": rx_patch_reliability,
        }
