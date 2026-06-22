from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

try:
    from models.ms_encoder_v2 import MSEncoder, MSPatchDemapper
    from models.bs_channel_state import BSChannelFeatureBuilder
except Exception:
    from ms_encoder_v2 import MSEncoder, MSPatchDemapper
    from bs_channel_state import BSChannelFeatureBuilder


def add_cp(x: torch.Tensor, cp_len: int) -> torch.Tensor:
    return torch.cat((x[..., -cp_len:], x), dim=-1)


def rm_cp(x: torch.Tensor, cp_len: int) -> torch.Tensor:
    return x[..., cp_len:]


def batch_conv1d_same(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    assert x.shape[0] == weights.shape[0]
    b, _t = x.shape
    l = weights.shape[1]
    x = x.unsqueeze(0)
    weights = weights.unsqueeze(1)
    x = F.pad(x, (l - 1, 0), "constant", 0)
    out = F.conv1d(x, weight=weights, bias=None, stride=1, groups=b, padding=0)
    return out.squeeze(0)


def normalize_complex(x: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    pwr = torch.mean(x.abs() ** 2, dim=-1, keepdim=True).clamp_min(1e-8)
    return (power ** 0.5) * x / pwr.sqrt()


class MultiUserMultipathChannel(nn.Module):
    """
    Shared physical multipath channel for all BS scheduling and OFDMA transmission.

    New channel-side behavior:
        - Small-scale multipath fading is still sampled tap-by-tap.
        - A per-user large-scale gain beta is applied to the same taps used by
          both BS scheduling and the actual OFDMA physical link.
        - This makes inter-user channel quality differences explicit and keeps
          BS-side channel features consistent with the real transmission channel.

    Args controlled by opt:
        channel_beta_mode:
            "none"   -> beta = 1 for every user.
            "random" -> beta ~ Uniform(channel_beta_min, channel_beta_max).
            "sorted" -> deterministic per-sample profile from beta_max to beta_min.
        channel_beta_min/channel_beta_max:
            Large-scale gain range. Wider range means stronger user disparity.
    """

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.users = int(getattr(opt, "users"))
        self.M = int(getattr(opt, "M"))
        self.L = int(getattr(opt, "L"))
        self.decay = float(getattr(opt, "decay", 4.0))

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

        power = torch.exp(-torch.arange(self.L, dtype=torch.float32) / self.decay)
        power = power / power.sum()
        self.register_buffer("tap_power", power, persistent=False)
        self.feature_builder = BSChannelFeatureBuilder(opt, device=self.device)
        self.to(self.device)

    def sample_large_scale_beta(self, batch_size: int) -> torch.Tensor:
        """Return per-user large-scale gain beta with shape [B,U]."""
        if self.beta_mode == "none":
            return torch.ones(batch_size, self.users, device=self.device)

        if self.beta_mode == "sorted":
            beta_1d = torch.linspace(self.beta_max, self.beta_min, self.users, device=self.device)
            return beta_1d.view(1, self.users).expand(batch_size, -1).contiguous()

        beta = torch.empty(batch_size, self.users, device=self.device)
        beta.uniform_(self.beta_min, self.beta_max)
        return beta

    def sample_taps(self, batch_size: int, beta: Optional[torch.Tensor] = None) -> torch.Tensor:
        std = torch.sqrt(self.tap_power / 2.0).view(1, 1, self.L)
        real = torch.randn(batch_size, self.users, self.L, device=self.device) * std
        imag = torch.randn(batch_size, self.users, self.L, device=self.device) * std
        taps = torch.complex(real, imag)

        if beta is None:
            beta = self.sample_large_scale_beta(batch_size)
        beta = beta.to(self.device)
        if beta.shape != (batch_size, self.users):
            raise ValueError(f"beta must be [B,U]={batch_size,self.users}, got {tuple(beta.shape)}")

        return taps * torch.sqrt(beta).unsqueeze(-1)

    def taps_to_freq_response(self, taps: torch.Tensor) -> torch.Tensor:
        if taps.ndim != 3:
            raise ValueError(f"taps must be [B,U,L], got {tuple(taps.shape)}")
        B, U, L = taps.shape
        if U != self.users or L != self.L:
            raise ValueError(f"Expected taps shape [B,{self.users},{self.L}], got {tuple(taps.shape)}")
        if self.M < self.L:
            raise ValueError(f"M={self.M} must be >= L={self.L}")
        pad = torch.zeros(B, U, self.M - self.L, dtype=taps.dtype, device=taps.device)
        taps_zp = torch.cat([taps, pad], dim=-1)
        return torch.fft.fft(taps_zp, dim=-1)

    def build_channel_feature(self, channel_gain: torch.Tensor) -> torch.Tensor:
        return self.feature_builder._build_feature(channel_gain)

    def build_state_from_taps(self, taps: torch.Tensor) -> Dict[str, torch.Tensor]:
        H_true = self.taps_to_freq_response(taps)
        channel_gain = H_true.abs().pow(2)
        channel_feat = self.build_channel_feature(channel_gain)
        return {
            "taps": taps,
            "H_true": H_true,
            "channel_gain": channel_gain,
            "channel_feat": channel_feat,
        }

    def sample_state(self, batch_size: int) -> Dict[str, torch.Tensor]:
        beta = self.sample_large_scale_beta(batch_size)
        taps = self.sample_taps(batch_size, beta=beta)
        state = self.build_state_from_taps(taps)
        state["beta"] = beta
        state["channel_beta_mode"] = self.beta_mode
        return state

    def apply(self, waveforms: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
        if waveforms.ndim != 3:
            raise ValueError(f"waveforms must be [B,U,T], got {tuple(waveforms.shape)}")
        if taps.ndim != 3:
            raise ValueError(f"taps must be [B,U,L], got {tuple(taps.shape)}")
        B, U, T = waveforms.shape
        if U != self.users:
            raise ValueError(f"Expected users={self.users}, got {U}")
        x = waveforms.reshape(B * U, T)
        h = taps.reshape(B * U, self.L)
        ind = torch.arange(self.L - 1, -1, -1, device=self.device)
        h_real = h.real[:, ind].float()
        h_imag = h.imag[:, ind].float()
        x_real = x.real.float()
        x_imag = x.imag.float()
        y_real = batch_conv1d_same(x_real, h_real) - batch_conv1d_same(x_imag, h_imag)
        y_imag = batch_conv1d_same(x_real, h_imag) + batch_conv1d_same(x_imag, h_real)
        return torch.complex(y_real, y_imag).reshape(B, U, T)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.2 * self.net(x)


class PatchSymbolImageDecoder(nn.Module):
    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.image_size = int(getattr(opt, "image_size", 64))
        self.tx_patch_grid = int(getattr(opt, "tx_patch_grid", 8))
        self.num_patches = self.tx_patch_grid ** 2
        self.q_patch = int(getattr(opt, "ms_q_patch", 4))
        self.patch_token_dim = int(getattr(opt, "rx_patch_token_dim", 64))
        self.hidden_dim = int(getattr(opt, "rx_decoder_hidden", 64))
        self.use_reliability = bool(getattr(opt, "rx_use_reliability", True))
        self.num_res_blocks = int(getattr(opt, "rx_decoder_res_blocks", getattr(opt, "rx_res_blocks", 1)))

        per_symbol_channels = 4 if self.use_reliability else 3
        self.patch_proj = nn.Sequential(
            nn.Linear(self.q_patch * per_symbol_channels, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.patch_token_dim),
            nn.LayerNorm(self.patch_token_dim),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(self.patch_token_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            *[ResidualConvBlock(self.hidden_dim) for _ in range(self.num_res_blocks)],
        )

        up_blocks = []
        cur_size = self.tx_patch_grid
        while cur_size < self.image_size:
            up_blocks.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
                    nn.GELU(),
                    *[ResidualConvBlock(self.hidden_dim) for _ in range(self.num_res_blocks)],
                )
            )
            cur_size *= 2
        self.up_blocks = nn.ModuleList(up_blocks)
        self.final = nn.Sequential(
            nn.Conv2d(self.hidden_dim, self.hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        )
        self.to(self.device)

    def forward(
        self,
        rx_patch_symbols: torch.Tensor,
        rx_patch_mask: torch.Tensor,
        rx_patch_reliability: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rx_patch_symbols = rx_patch_symbols.to(self.device)
        rx_patch_mask = rx_patch_mask.to(self.device)
        if rx_patch_reliability is not None:
            rx_patch_reliability = rx_patch_reliability.to(self.device)

        B, P, Q = rx_patch_symbols.shape
        if P != self.num_patches or Q != self.q_patch:
            raise ValueError(
                f"Expected rx_patch_symbols shape [B,{self.num_patches},{self.q_patch}], got {tuple(rx_patch_symbols.shape)}"
            )
        parts = [rx_patch_symbols.real, rx_patch_symbols.imag, rx_patch_mask]
        if self.use_reliability:
            if rx_patch_reliability is None:
                rx_patch_reliability = rx_patch_mask
            parts.append(rx_patch_reliability)
        feat = torch.cat(parts, dim=-1)
        patch_tokens = self.patch_proj(feat)
        token_map = patch_tokens.reshape(B, self.tx_patch_grid, self.tx_patch_grid, self.patch_token_dim)
        token_map = token_map.permute(0, 3, 1, 2).contiguous()
        x = self.stem(token_map)
        for blk in self.up_blocks:
            x = blk(x)
        return self.final(x)


class MultiUserSemanticOFDMAUplink(nn.Module):
    """Multi-user semantic OFDMA uplink with shared physical channel."""

    def __init__(self, opt, device: Optional[torch.device] = None):
        super().__init__()
        self.opt = opt
        self.device = device if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.users = int(getattr(opt, "users"))
        self.S = int(getattr(opt, "S"))
        self.M = int(getattr(opt, "M"))
        self.K = int(getattr(opt, "K"))
        self.N_pilot = int(getattr(opt, "N_pilot", 1))
        self.snr = float(getattr(opt, "snr", 10.0))
        self.pilot_path = str(getattr(opt, "pilot_path", "./models/Pilot_bit.pt"))
        self.rx_reliability_clip = float(getattr(opt, "rx_reliability_clip", 20.0))

        self.ms_encoder = MSEncoder(opt, device=self.device)
        self.ms_demapper = MSPatchDemapper(opt, device=self.device)
        self.rx_decoder = PatchSymbolImageDecoder(opt, device=self.device)
        self.channel = MultiUserMultipathChannel(opt, device=self.device)
        self.register_buffer("base_pilot", self._build_base_pilot(), persistent=False)
        self.to(self.device)

    def sample_shared_channel_state(self, batch_size: int) -> Dict[str, torch.Tensor]:
        return self.channel.sample_state(batch_size)

    def build_shared_channel_state_from_taps(self, taps: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.channel.build_state_from_taps(taps)

    def _build_base_pilot(self) -> torch.Tensor:
        pilot_path = Path(self.pilot_path)
        pilot_path.parent.mkdir(parents=True, exist_ok=True)
        if pilot_path.exists():
            bits = torch.load(pilot_path, map_location="cpu")
        else:
            bits = torch.randint(0, 2, (self.M, 2), dtype=torch.int64)
            torch.save(bits, pilot_path)
        bits = bits.to(self.device)
        pilot = (2 * bits - 1).float()
        pilot = torch.view_as_complex(pilot)
        return normalize_complex(pilot, power=1.0)

    def _stack_user_encoder_outputs(
        self,
        imgs: torch.Tensor,
        patch_scores: torch.Tensor,
        channel_gain: torch.Tensor,
        alloc_mask: Optional[torch.Tensor] = None,
        alloc_hard_mask: Optional[torch.Tensor] = None,
        alloc_soft_mask: Optional[torch.Tensor] = None,
        assign_idx: Optional[torch.Tensor] = None,
        soft_prefix_tau: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        out_list = []
        for u in range(self.users):
            legacy_u = None if alloc_mask is None else alloc_mask[:, u, :]
            hard_u = None if alloc_hard_mask is None else alloc_hard_mask[:, u, :]
            soft_u = None if alloc_soft_mask is None else alloc_soft_mask[:, u, :]
            out_u = self.ms_encoder(
                img=imgs[:, u],
                patch_scores=patch_scores[:, u],
                channel_gain=channel_gain[:, u],
                alloc_mask=legacy_u,
                alloc_hard_mask=hard_u,
                alloc_soft_mask=soft_u,
                assign_idx=assign_idx,
                user_index=u,
                soft_prefix_tau=soft_prefix_tau,
            )
            out_list.append(out_u)
        return {k: torch.stack([o[k] for o in out_list], dim=1) for k in out_list[0].keys()}

    def _build_user_pilots(self, alloc_mask_hard: torch.Tensor) -> torch.Tensor:
        B, U, _M = alloc_mask_hard.shape
        base = self.base_pilot.view(1, 1, 1, self.M).expand(B, U, self.N_pilot, self.M)
        return base * alloc_mask_hard.unsqueeze(2).to(base.dtype)

    def _ofdm_ifft_addcp(self, freq_blocks: torch.Tensor) -> torch.Tensor:
        return add_cp(torch.fft.ifft(freq_blocks, dim=-1), self.K)

    def _blocks_to_waveform(self, td_blocks_cp: torch.Tensor) -> torch.Tensor:
        B, U, T_blk, MK = td_blocks_cp.shape
        return td_blocks_cp.reshape(B, U, T_blk * MK)

    def _waveform_to_blocks(self, waveform: torch.Tensor, total_blocks: int) -> torch.Tensor:
        B, T = waveform.shape
        expected = total_blocks * (self.M + self.K)
        if T != expected:
            raise ValueError(f"Expected waveform length {expected}, got {T}")
        return waveform.reshape(B, total_blocks, self.M + self.K)

    def _remove_cp_fft(self, td_blocks_cp: torch.Tensor) -> torch.Tensor:
        return torch.fft.fft(rm_cp(td_blocks_cp, self.K), dim=-1)

    def _estimate_channel_ls(self, Y_pilot: torch.Tensor, pilot_fd: torch.Tensor, alloc_mask_hard: torch.Tensor) -> torch.Tensor:
        B = Y_pilot.shape[0]
        H_est = torch.zeros(B, self.M, dtype=Y_pilot.dtype, device=self.device)
        denom = pilot_fd.mean(dim=1)
        for b in range(B):
            valid_b = alloc_mask_hard[b]
            if valid_b.any():
                H_est[b, valid_b] = Y_pilot[b, :, valid_b].mean(dim=0) / denom[b, valid_b]
        return H_est

    def _noise_var_fd(self, noise_var: torch.Tensor) -> torch.Tensor:
        # noise_var is measured in the time waveform. torch.fft.fft is unnormalized,
        # so frequency-domain noise variance scales by M.
        return noise_var.squeeze(-1).clamp_min(1e-12) * float(self.M)

    def _equalize_user_data(
        self,
        Y_data: torch.Tensor,
        H_est: torch.Tensor,
        alloc_mask_hard: torch.Tensor,
        mode: str = "mmse",
        noise_var: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rx_grid = torch.zeros_like(Y_data)
        H_safe = torch.where(H_est.abs() < 1e-8, torch.ones_like(H_est), H_est)
        if mode.lower() == "zf":
            eq = Y_data / H_safe.unsqueeze(1)
        elif mode.lower() == "mmse":
            if noise_var is None:
                raise ValueError("noise_var must be provided for MMSE equalization")
            noise_fd = self._noise_var_fd(noise_var)
            eq = Y_data * H_safe.conj().unsqueeze(1) / (
                H_safe.abs().pow(2).unsqueeze(1) + noise_fd.view(-1, 1, 1)
            )
        else:
            raise ValueError(f"Unsupported equalization mode: {mode}")
        mask = alloc_mask_hard.unsqueeze(1).expand_as(eq)
        rx_grid[mask] = eq[mask]
        return rx_grid

    def _build_reliability_grid(
        self,
        H_est: torch.Tensor,
        alloc_mask_hard: torch.Tensor,
        noise_var: torch.Tensor,
    ) -> torch.Tensor:
        noise_fd = self._noise_var_fd(noise_var)
        eff_snr = H_est.abs().pow(2) / noise_fd.view(-1, 1)
        clip = max(self.rx_reliability_clip, 1e-6)
        rel = torch.log1p(eff_snr).clamp(max=clip) / clip
        rel = rel.unsqueeze(1).expand(-1, self.S, -1).contiguous().float()
        out = torch.zeros_like(rel)
        mask = alloc_mask_hard.unsqueeze(1).expand_as(out)
        out[mask] = rel[mask]
        return out

    def forward(
        self,
        imgs: torch.Tensor,
        patch_scores: torch.Tensor,
        alloc_mask: Optional[torch.Tensor] = None,
        alloc_hard_mask: Optional[torch.Tensor] = None,
        alloc_soft_mask: Optional[torch.Tensor] = None,
        assign_idx: Optional[torch.Tensor] = None,
        snr_db: Optional[float] = None,
        channel_taps: Optional[torch.Tensor] = None,
        equalizer: str = "mmse",
        soft_prefix_tau: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        imgs = imgs.to(self.device)
        patch_scores = patch_scores.to(self.device)
        if alloc_mask is not None:
            alloc_mask = alloc_mask.to(self.device)
        if alloc_hard_mask is not None:
            alloc_hard_mask = alloc_hard_mask.to(self.device)
        if alloc_soft_mask is not None:
            alloc_soft_mask = alloc_soft_mask.to(self.device)
        if assign_idx is not None:
            assign_idx = assign_idx.to(self.device)
        if channel_taps is not None:
            channel_taps = channel_taps.to(self.device)

        snr_db = self.snr if snr_db is None else float(snr_db)
        B, U = imgs.shape[:2]
        if U != self.users:
            raise ValueError(f"Expected users={self.users}, got {U}")

        channel_state = self.channel.sample_state(B) if channel_taps is None else self.channel.build_state_from_taps(channel_taps)
        taps = channel_state["taps"]
        H_true = channel_state["H_true"]
        channel_gain = channel_state["channel_gain"]

        enc_outputs = self._stack_user_encoder_outputs(
            imgs=imgs,
            patch_scores=patch_scores,
            channel_gain=channel_gain,
            alloc_mask=alloc_mask,
            alloc_hard_mask=alloc_hard_mask,
            alloc_soft_mask=alloc_soft_mask,
            assign_idx=assign_idx,
            soft_prefix_tau=soft_prefix_tau,
        )
        tx_grid_users = enc_outputs["tx_grid"]
        alloc_mask_hard = enc_outputs["alloc_mask_hard"]

        pilot_fd = self._build_user_pilots(alloc_mask_hard)
        tx_fd_blocks = torch.cat([pilot_fd, tx_grid_users], dim=2)
        total_blocks = self.N_pilot + self.S
        channel_forward_mode = str(getattr(self.opt, "channel_forward_mode", "time")).lower()

        if channel_forward_mode == "freq" and self.K >= self.channel.L - 1:
            # CP-OFDM equivalent fast path: circular convolution becomes per-subcarrier multiplication.
            rx_fd_clean_users = tx_fd_blocks * H_true.unsqueeze(2)
            rx_fd_clean = rx_fd_clean_users.sum(dim=1)
            pwr_time_equiv = torch.mean(rx_fd_clean.abs() ** 2, dim=(1, 2), keepdim=False).view(B, 1) / float(self.M)
            noise_var = pwr_time_equiv * (10.0 ** (-snr_db / 10.0))
            noise_fd_var = noise_var * float(self.M)
            noise_fd = torch.sqrt(noise_fd_var.view(B, 1, 1) / 2.0) * (
                torch.randn_like(rx_fd_clean) + 1j * torch.randn_like(rx_fd_clean)
            )
            rx_fd_blocks = rx_fd_clean + noise_fd
            tx_td_blocks_cp = None
            tx_waveforms = None
            y_users = None
            y_sum_clean = None
            y_sum_noisy = None
        else:
            tx_td_blocks_cp = self._ofdm_ifft_addcp(tx_fd_blocks)
            tx_waveforms = self._blocks_to_waveform(tx_td_blocks_cp)
            y_users = self.channel.apply(tx_waveforms, taps)
            y_sum_clean = y_users.sum(dim=1)
            pwr = torch.mean(y_sum_clean.abs() ** 2, dim=-1, keepdim=True)
            noise_var = pwr * (10.0 ** (-snr_db / 10.0))
            noise = torch.sqrt(noise_var / 2.0) * (torch.randn_like(y_sum_clean) + 1j * torch.randn_like(y_sum_clean))
            y_sum_noisy = y_sum_clean + noise
            rx_td_blocks_cp = self._waveform_to_blocks(y_sum_noisy, total_blocks=total_blocks)
            rx_fd_blocks = self._remove_cp_fft(rx_td_blocks_cp)

        Y_pilot = rx_fd_blocks[:, :self.N_pilot, :]
        Y_data = rx_fd_blocks[:, self.N_pilot:, :]

        H_est_list = []
        rx_grid_list = []
        reliability_grid_list = []
        demap_list = []
        rec_img_list = []

        for u in range(self.users):
            H_est_u = self._estimate_channel_ls(Y_pilot=Y_pilot, pilot_fd=pilot_fd[:, u], alloc_mask_hard=alloc_mask_hard[:, u])
            rx_grid_u = self._equalize_user_data(
                Y_data=Y_data,
                H_est=H_est_u,
                alloc_mask_hard=alloc_mask_hard[:, u],
                mode=equalizer,
                noise_var=noise_var,
            )
            reliability_grid_u = self._build_reliability_grid(
                H_est=H_est_u,
                alloc_mask_hard=alloc_mask_hard[:, u],
                noise_var=noise_var,
            )
            demap_u = self.ms_demapper(
                rx_grid=rx_grid_u,
                sorted_patch_idx=enc_outputs["sorted_patch_idx"][:, u],
                sorted_subcarrier_idx=enc_outputs["sorted_subcarrier_idx"][:, u],
                serial_mask_hard=enc_outputs["serial_mask_hard"][:, u],
                rx_reliability_grid=reliability_grid_u,
            )
            rec_img_u = self.rx_decoder(
                rx_patch_symbols=demap_u["rx_patch_symbols"],
                rx_patch_mask=demap_u["rx_patch_mask"],
                rx_patch_reliability=demap_u["rx_patch_reliability"],
            )
            H_est_list.append(H_est_u)
            rx_grid_list.append(rx_grid_u)
            reliability_grid_list.append(reliability_grid_u)
            demap_list.append(demap_u)
            rec_img_list.append(rec_img_u)

        H_est = torch.stack(H_est_list, dim=1)
        rx_grid_eq = torch.stack(rx_grid_list, dim=1)
        rx_reliability_grid = torch.stack(reliability_grid_list, dim=1)
        rec_imgs = torch.stack(rec_img_list, dim=1)
        demap_outputs = {k: torch.stack([d[k] for d in demap_list], dim=1) for k in demap_list[0].keys()}

        return {
            "channel_state": channel_state,
            "pilot_path": self.pilot_path,
            "enc_outputs": enc_outputs,
            "pilot_fd": pilot_fd,
            "tx_fd_blocks": tx_fd_blocks,
            "tx_td_blocks_cp": tx_td_blocks_cp,
            "tx_waveforms": tx_waveforms,
            "y_users": y_users,
            "y_sum_clean": y_sum_clean,
            "y_sum_noisy": y_sum_noisy,
            "noise_var": noise_var,
            "rx_fd_blocks": rx_fd_blocks,
            "Y_pilot": Y_pilot,
            "Y_data": Y_data,
            "H_est": H_est,
            "rx_grid_eq": rx_grid_eq,
            "rx_reliability_grid": rx_reliability_grid,
            "demap_outputs": demap_outputs,
            "rec_imgs": rec_imgs,
        }


class JointBSSemanticOFDMAUplink(nn.Module):
    """Joint BS scheduler + uplink wrapper."""

    def __init__(self, bs_scheduler: nn.Module, uplink: MultiUserSemanticOFDMAUplink):
        super().__init__()
        self.bs_scheduler = bs_scheduler
        self.uplink = uplink

    def forward(
        self,
        imgs: torch.Tensor,
        snr_db: Optional[float] = None,
        hard: bool = True,
        temperature: Optional[float] = None,
        equalizer: str = "mmse",
        channel_taps: Optional[torch.Tensor] = None,
        soft_prefix_tau: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        imgs = imgs.to(self.uplink.device)
        B = imgs.shape[0]
        channel_state = self.uplink.sample_shared_channel_state(B) if channel_taps is None else self.uplink.build_shared_channel_state_from_taps(channel_taps.to(self.uplink.device))
        bs_out = self.bs_scheduler(
            imgs=imgs,
            channel_gain=channel_state["channel_gain"],
            temperature=temperature,
            hard=hard,
        )
        uplink_out = self.uplink(
            imgs=imgs,
            patch_scores=bs_out["patch_scores"],
            alloc_hard_mask=bs_out["hard_mask"],
            alloc_soft_mask=bs_out["alloc_prob"],
            assign_idx=bs_out["assign_idx"],
            snr_db=snr_db,
            channel_taps=channel_state["taps"],
            equalizer=equalizer,
            soft_prefix_tau=soft_prefix_tau,
        )
        return {
            "channel_state": channel_state,
            "pilot_path": self.uplink.pilot_path,
            "bs_out": bs_out,
            "uplink_out": uplink_out,
        }
