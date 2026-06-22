import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def channel_feature_dim_from_mode(mode: str) -> int:
    mode = str(mode).lower()
    if mode == "norm":
        mode = "normalized"
    if mode == "rich":
        mode = "normalized_plus_raw"
    if mode in ("normalized", "raw"):
        return 1
    if mode == "normalized_plus_raw":
        return 4
    raise ValueError(f"Unsupported bs_channel_feature_mode: {mode}")


class BSChannelFeatureBuilder(nn.Module):
    """
    Build BS-side channel features from the physical channel gain |H|^2.

    Modes:
        normalized:           [normalized_log_gain]
        raw:                  [log_gain]
        normalized_plus_raw:  [normalized_log_gain, log_gain, per_user_mean, per_user_std]

    The last mode keeps both subcarrier selectivity and large-scale user strength,
    which the previous per-user normalization mostly removed.
    """

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.users = int(getattr(opt, "users"))
        self.num_subcarriers = int(getattr(opt, "M"))

        self.use_log_channel_feature = bool(getattr(opt, "use_log_channel_feature", True))
        self.normalize_channel_feature = bool(getattr(opt, "normalize_channel_feature", True))
        self.feature_mode = str(getattr(opt, "bs_channel_feature_mode", "normalized_plus_raw")).lower()
        if self.feature_mode == "norm":
            self.feature_mode = "normalized"
        if self.feature_mode == "rich":
            self.feature_mode = "normalized_plus_raw"
        self.feature_dim = channel_feature_dim_from_mode(self.feature_mode)

        self.to(self.device)

    def _raw_feature(self, gain: torch.Tensor) -> torch.Tensor:
        return torch.log1p(gain) if self.use_log_channel_feature else gain

    def _normalized_feature(self, raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = raw.mean(dim=-1, keepdim=True)
        std = raw.std(dim=-1, keepdim=True).clamp_min(1e-6)
        norm = (raw - mean) / std
        return norm, mean, std

    def _build_feature(self, gain: torch.Tensor) -> torch.Tensor:
        """
        Input:
            gain: [B, U, M]
        Output:
            [B, U, M] for one-channel modes, or [B, U, M, C] for multi-feature modes.
        """
        if gain.ndim != 3:
            raise ValueError(f"gain must be [B,U,M], got {tuple(gain.shape)}")
        if gain.shape[1] != self.users or gain.shape[2] != self.num_subcarriers:
            raise ValueError(
                f"Expected gain shape [B,{self.users},{self.num_subcarriers}], got {tuple(gain.shape)}"
            )

        raw = self._raw_feature(gain)
        norm, mean, std = self._normalized_feature(raw)

        if self.feature_mode == "normalized":
            return norm if self.normalize_channel_feature else raw
        if self.feature_mode == "raw":
            return raw
        if self.feature_mode == "normalized_plus_raw":
            return torch.stack(
                [
                    norm,
                    raw,
                    mean.expand_as(raw),
                    std.expand_as(raw),
                ],
                dim=-1,
            )
        raise ValueError(f"Unsupported bs_channel_feature_mode: {self.feature_mode}")

    @torch.no_grad()
    def build_from_gain(self, gain: torch.Tensor) -> Dict[str, torch.Tensor]:
        gain = gain.to(self.device)
        feat = self._build_feature(gain)
        return {"channel_gain": gain, "channel_feat": feat}

    @torch.no_grad()
    def build_from_response(self, H_complex: torch.Tensor) -> Dict[str, torch.Tensor]:
        if H_complex.ndim != 3:
            raise ValueError(f"H_complex must be [B,U,M], got {tuple(H_complex.shape)}")

        H_complex = H_complex.to(self.device)
        gain = H_complex.abs().pow(2)
        feat = self._build_feature(gain)
        return {"H_complex": H_complex, "channel_gain": gain, "channel_feat": feat}


class RandomMultiUserChannelState(BSChannelFeatureBuilder):
    """Compatibility helper for older tests. Prefer the shared physical channel in final training."""

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__(opt, device=device)

        self.beta_min = float(getattr(opt, "channel_beta_min", 0.1))
        self.beta_max = float(getattr(opt, "channel_beta_max", 4.0))
        self.beta_mode = str(getattr(opt, "channel_beta_mode", "random")).lower()

        if self.beta_mode not in ("none", "random", "sorted"):
            raise ValueError(
                f"Unsupported channel_beta_mode={self.beta_mode}. "
                "Expected one of: none, random, sorted."
            )
        if self.beta_min <= 0 or self.beta_max <= 0:
            raise ValueError("channel_beta_min/channel_beta_max must be > 0")
        if self.beta_min > self.beta_max:
            raise ValueError("channel_beta_min must be <= channel_beta_max")

        self.to(self.device)

    def _sample_large_scale(self, batch_size: int) -> torch.Tensor:
        if self.beta_mode == "none":
            return torch.ones(batch_size, self.users, device=self.device)
        if self.beta_mode == "sorted":
            beta_1d = torch.linspace(self.beta_max, self.beta_min, self.users, device=self.device)
            return beta_1d.view(1, self.users).expand(batch_size, -1).contiguous()
        beta = torch.empty(batch_size, self.users, device=self.device)
        beta.uniform_(self.beta_min, self.beta_max)
        return beta

    def _sample_small_scale(self, batch_size: int) -> torch.Tensor:
        real = torch.randn(batch_size, self.users, self.num_subcarriers, device=self.device)
        imag = torch.randn(batch_size, self.users, self.num_subcarriers, device=self.device)
        return (real + 1j * imag) / math.sqrt(2.0)

    @torch.no_grad()
    def forward(self, batch_size: int) -> Dict[str, torch.Tensor]:
        beta = self._sample_large_scale(batch_size)
        small_h = self._sample_small_scale(batch_size)

        H_complex = torch.sqrt(beta.unsqueeze(-1)) * small_h
        gain = H_complex.abs().pow(2)
        feat = self._build_feature(gain)

        return {
            "beta": beta,
            "channel_beta_mode": self.beta_mode,
            "H_complex": H_complex,
            "channel_gain": gain,
            "channel_feat": feat,
        }
