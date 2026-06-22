# Channel-only V3 training script
# Generated from train_semantic_ofdma_cached_v3_channel_gain_loss.py.
# Purpose:
#   - keep channel-beta disparity and channel-gain-aware allocation training;
#   - do NOT use low-semantic injection or semantic-demand matching loss;
#   - recommended when reverting to the channel-difference-only project direction.
#
# Notes:
#   This script intentionally keeps:
#     --train_stage
#     --stage_ckpt
#     --lambda_channel_gain
#     --channel_gain_loss_source
#     --balanced_joint_alloc
#     --alloc_fairness_source
#     --log_alloc_counts / allocation diagnostics
#
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from option_v2 import get_args
except Exception:
    from option import get_args

from dataloader_patch_scores import get_dataloader_with_cached_patch_scores
from models.bs_channel_state import BSChannelFeatureBuilder
from models.bs_subcarrier_allocator import BSSubcarrierAllocator
from models.semantic_ofdma_uplink_v2 import MultiUserSemanticOFDMAUplink
from models import networks


STAGES = ("auto", "patch_ae", "awgn_fixed", "multipath_fixed", "joint")
# V3.1 changes in this script:
# - optional balanced hard allocation in joint stage to prevent user starvation;
# - fairness loss can be computed on straight-through/hard allocation, not only soft probabilities;
# - extra diagnostics: fair_soft, fair_st, fair_hard, round-robin difference rate;


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--patch_scores_dir", type=str, default="./precomputed_patch_scores")
    parser.add_argument("--max_train_steps_per_epoch", type=int, default=0)
    parser.add_argument("--max_val_steps_per_epoch", type=int, default=0)
    parser.add_argument("--val_freq", type=int, default=1)
    parser.add_argument("--cudnn_benchmark", type=str, default="true")

    # V3 staged training controls.
    parser.add_argument(
        "--train_stage",
        type=str,
        default="auto",
        choices=STAGES,
        help=(
            "V3 stage. patch_ae: no OFDM/no channel upper-bound test; "
            "awgn_fixed: fixed allocation + flat AWGN; "
            "multipath_fixed: fixed allocation + multipath + MMSE/ZF; "
            "joint: learned BS allocator + multipath; "
            "auto: backward-compatible v2 warmup schedule."
        ),
    )
    parser.add_argument(
        "--stage_ckpt",
        type=str,
        default="",
        help="Checkpoint from the previous stage. Loads model weights only, not optimizer/scheduler.",
    )
    parser.add_argument(
        "--strict_stage_load",
        type=str,
        default="false",
        help="If true, require exact stage checkpoint key/shape match. False loads only matching keys.",
    )
    parser.add_argument(
        "--stage_load_optimizer",
        type=str,
        default="false",
        help="Usually false. Use resume_path/continue_train for same-stage optimizer resume instead.",
    )
    parser.add_argument(
        "--log_alloc_counts",
        type=str,
        default="true",
        help="If true, print per-user allocated subcarrier counts in training logs.",
    )
    parser.add_argument(
        "--alloc_count_show_samples",
        type=int,
        default=2,
        help="How many samples from the current batch to show with exact per-user counts. 0 shows only batch mean.",
    )
    parser.add_argument(
        "--alloc_fairness_source",
        type=str,
        default="st",
        choices=("soft", "st", "hard"),
        help=(
            "Which allocation tensor is used for fairness loss in joint stage. "
            "soft=alloc_prob; st=straight-through alloc_mask; hard=hard_mask detached. "
            "Use st to penalize actual hard imbalance while keeping gradients."
        ),
    )
    parser.add_argument(
        "--balanced_joint_alloc",
        type=str,
        default="true",
        help=(
            "If true in joint stage, enforce per-sample balanced hard subcarrier counts "
            "while still using allocator logits to choose which subcarriers each user gets. "
            "This prevents user starvation such as [0,0,256,0]."
        ),
    )
    parser.add_argument(
        "--log_alloc_diagnostics",
        type=str,
        default="true",
        help="If true, log soft/ST/hard fairness diagnostics and round-robin difference rate.",
    )
    parser.add_argument(
        "--lambda_channel_gain",
        type=float,
        default=0.02,
        help=(
            "Weight of the differentiable channel-gain allocation objective in joint stage. "
            "The loss is -log(soft_assigned_gain / round_robin_gain), so high gain_ratio is rewarded "
            "and low gain_ratio is penalized. Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--channel_gain_loss_source",
        type=str,
        default="soft",
        choices=("soft", "st", "hard"),
        help=(
            "Allocation mask used by the channel-gain objective. "
            "Use soft for differentiable allocator training; st/hard are mainly diagnostic."
        ),
    )
    parser.add_argument(
        "--channel_gain_loss_eps",
        type=float,
        default=1e-6,
        help="Numerical epsilon for channel-gain ratio loss.",
    )
    parser.add_argument(
        "--channel_gain_ratio_clip_max",
        type=float,
        default=10.0,
        help="Upper clamp for gain_ratio inside -log loss to avoid overly large negative loss.",
    )
    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return extra


def str2bool_local(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise ValueError(f"Cannot parse bool value: {v}")


def ensure_defaults(opt):
    defaults = {
        "seed": 42,
        "lambda_recon": 1.0,
        "lambda_fairness": 0.01,
        "lambda_sharpness": 0.0,
        "lambda_channel_gain": 0.02,
        "channel_gain_loss_source": "soft",
        "channel_gain_loss_eps": 1e-6,
        "channel_gain_ratio_clip_max": 10.0,
        "lambda_sharpness_start_epoch": 6,
        "train_hard_alloc": True,
        "equalizer": "mmse",
        "channel_forward_mode": "freq",
        "max_grad_norm": 1.0,
        "save_freq": 1,
        "log_interval": 20,
        "resume_path": "",
        "best_metric": "val_loss",
        "train_bs_allocator": True,
        "train_ms_patch_encoder": True,
        "train_ms_symbol_head": True,
        "train_rx_decoder": True,
        "use_pretrained_vit": True,
        "ms_soft_prefix_tau": 0.25,
        "fixed_alloc_epochs": 3,
        "fixed_alloc_strategy": "round_robin",
        "alloc_temperature_start": 1.5,
        "alloc_temperature_end": 0.7,
        "alloc_temperature_anneal_epochs": 20,
        "bs_channel_feature_mode": "normalized_plus_raw",
        "rx_use_reliability": True,
        "rx_decoder_res_blocks": 2,
        "rx_reliability_clip": 20.0,
        "val_channel_seed": 12345,
        "prefetch_factor": 2,
    }
    for k, v in defaults.items():
        if not hasattr(opt, k):
            setattr(opt, k, v)
    return opt


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(opt) -> torch.device:
    if len(getattr(opt, "gpu_ids", [])) > 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{opt.gpu_ids[0]}")
    return torch.device("cpu")


def denorm_to_01(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.5 + 0.5).clamp(0.0, 1.0)


def compute_psnr_from_minus1_1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_01 = denorm_to_01(pred)
    target_01 = denorm_to_01(target)
    mse = torch.mean((pred_01 - target_01) ** 2).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def build_recon_loss(opt) -> nn.Module:
    loss_name = str(getattr(opt, "recon_loss", "mse")).lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unsupported recon_loss: {loss_name}")


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad = bool(trainable)
    module.train() if trainable else module.eval()


def collect_trainable_parameters(*modules: nn.Module) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    for module in modules:
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def stage_trainability(stage: str, opt) -> Dict[str, bool]:
    """Return the intended trainability of each learnable block for the selected V3 stage."""
    if stage in ("patch_ae", "awgn_fixed", "multipath_fixed"):
        return {
            "bs_allocator": False,
            "patch_encoder": bool(getattr(opt, "train_ms_patch_encoder", True)),
            "symbol_head": bool(getattr(opt, "train_ms_symbol_head", True)),
            "rx_decoder": bool(getattr(opt, "train_rx_decoder", True)),
        }
    # joint and auto retain user-provided switches.
    return {
        "bs_allocator": bool(getattr(opt, "train_bs_allocator", True)),
        "patch_encoder": bool(getattr(opt, "train_ms_patch_encoder", True)),
        "symbol_head": bool(getattr(opt, "train_ms_symbol_head", True)),
        "rx_decoder": bool(getattr(opt, "train_rx_decoder", True)),
    }


def configure_trainable_modules(
    bs_allocator: BSSubcarrierAllocator,
    uplink: MultiUserSemanticOFDMAUplink,
    opt,
    stage: str,
) -> Dict[str, int]:
    tr = stage_trainability(stage, opt)
    set_module_trainable(bs_allocator, tr["bs_allocator"])
    set_module_trainable(uplink.ms_encoder.patch_encoder, tr["patch_encoder"])
    set_module_trainable(uplink.ms_encoder.symbol_head, tr["symbol_head"])
    set_module_trainable(uplink.rx_decoder, tr["rx_decoder"])

    def total(m):
        return sum(p.numel() for p in m.parameters())

    def trainable(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    return {
        "vit_total": 0,
        "vit_trainable": 0,
        "bs_allocator_total": total(bs_allocator),
        "bs_allocator_trainable": trainable(bs_allocator),
        "ms_patch_encoder_total": total(uplink.ms_encoder.patch_encoder),
        "ms_patch_encoder_trainable": trainable(uplink.ms_encoder.patch_encoder),
        "ms_symbol_head_total": total(uplink.ms_encoder.symbol_head),
        "ms_symbol_head_trainable": trainable(uplink.ms_encoder.symbol_head),
        "rx_decoder_total": total(uplink.rx_decoder),
        "rx_decoder_trainable": trainable(uplink.rx_decoder),
    }


def apply_runtime_mode(train: bool, bs_allocator: nn.Module, uplink: nn.Module, opt, stage: str) -> None:
    bs_allocator.train() if train else bs_allocator.eval()
    uplink.train() if train else uplink.eval()

    tr = stage_trainability(stage, opt)
    if not tr["bs_allocator"]:
        bs_allocator.eval()
    if not tr["patch_encoder"]:
        uplink.ms_encoder.patch_encoder.eval()
    if not tr["symbol_head"]:
        uplink.ms_encoder.symbol_head.eval()
    if not tr["rx_decoder"]:
        uplink.rx_decoder.eval()


def get_alloc_temperature(opt, epoch: int) -> float:
    start = float(getattr(opt, "alloc_temperature_start", getattr(opt, "bs_softmax_temperature", 1.0)))
    end = float(getattr(opt, "alloc_temperature_end", start))
    n = max(1, int(getattr(opt, "alloc_temperature_anneal_epochs", 1)))
    fixed_epochs = int(getattr(opt, "fixed_alloc_epochs", 0))
    learned_epoch = max(0, epoch - fixed_epochs)
    t = min(1.0, learned_epoch / float(n))
    return start + (end - start) * t


def get_effective_lambda_sharpness(opt, epoch: int) -> float:
    start_epoch = int(getattr(opt, "lambda_sharpness_start_epoch", 1))
    return float(getattr(opt, "lambda_sharpness", 0.0)) if epoch >= start_epoch else 0.0


def build_fixed_allocation(batch_size: int, users: int, M: int, device: torch.device) -> Dict[str, torch.Tensor]:
    assign = (torch.arange(M, device=device) % users).view(1, M).expand(batch_size, -1).contiguous()
    hard = F.one_hot(assign, num_classes=users).permute(0, 2, 1).float()
    logits = torch.where(hard > 0.5, torch.zeros_like(hard), torch.full_like(hard, -20.0))
    return {
        "alloc_logits": logits,
        "alloc_prob": hard,
        "alloc_soft_mask": hard,
        "soft_mask": hard,
        "alloc_mask": hard,
        "hard_mask": hard,
        "alloc_hard_mask": hard,
        "assign_idx": assign,
        "temperature": torch.tensor(0.0, device=device),
        "mode": "fixed_round_robin",
    }


def balanced_assignment_from_logits(alloc_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build a per-sample balanced hard allocation from allocator logits.

    The allocator still decides *which* subcarriers each user receives, but each
    sample is constrained to give every user nearly the same number of
    subcarriers. This is useful for multi-user semantic transmission because it
    prevents hard argmax collapse where one user gets all M subcarriers while
    others get none.

    Args:
        alloc_logits: [B, U, M]

    Returns:
        assign_idx: [B, M]
        hard_mask: [B, U, M]
    """
    if alloc_logits.ndim != 3:
        raise ValueError(f"alloc_logits must be [B,U,M], got {tuple(alloc_logits.shape)}")
    B, U, M = alloc_logits.shape
    device = alloc_logits.device
    base = M // U
    remainder = M % U
    quota = torch.full((U,), base, dtype=torch.long, device=device)
    if remainder > 0:
        quota[:remainder] += 1

    assign_all = []
    for b in range(B):
        logits_b = alloc_logits[b].detach()
        assigned = torch.full((M,), -1, dtype=torch.long, device=device)
        counts = torch.zeros(U, dtype=torch.long, device=device)

        # Greedy maximum-weight balanced matching approximation.
        flat_scores = logits_b.reshape(-1)
        order = torch.argsort(flat_scores, descending=True)
        for flat_idx in order.tolist():
            u = flat_idx // M
            m = flat_idx % M
            if assigned[m] >= 0:
                continue
            if counts[u] >= quota[u]:
                continue
            assigned[m] = u
            counts[u] += 1
            if torch.all(counts >= quota):
                break

        # Safety fallback for any unassigned subcarriers.
        if (assigned < 0).any():
            remaining_ms = torch.nonzero(assigned < 0, as_tuple=False).flatten().tolist()
            for m in remaining_ms:
                remaining_users = torch.nonzero(counts < quota, as_tuple=False).flatten()
                if remaining_users.numel() == 0:
                    remaining_users = torch.arange(U, device=device)
                best_local = torch.argmax(logits_b[remaining_users, m])
                u = int(remaining_users[best_local].item())
                assigned[m] = u
                counts[u] += 1

        assign_all.append(assigned)

    assign_idx = torch.stack(assign_all, dim=0)
    hard_mask = F.one_hot(assign_idx, num_classes=U).permute(0, 2, 1).float()
    return assign_idx, hard_mask


def apply_balanced_joint_allocation(
    alloc_dict: Dict[str, torch.Tensor],
    train: bool,
    enabled: bool,
) -> Dict[str, torch.Tensor]:
    """Optionally replace hard allocation by balanced hard allocation."""
    if not enabled:
        return alloc_dict
    if "alloc_logits" not in alloc_dict or "alloc_prob" not in alloc_dict:
        return alloc_dict

    alloc_prob = alloc_dict["alloc_prob"]
    assign_idx, hard_mask = balanced_assignment_from_logits(alloc_dict["alloc_logits"])

    alloc_dict = dict(alloc_dict)
    alloc_dict["raw_assign_idx"] = alloc_dict.get("assign_idx")
    alloc_dict["raw_hard_mask"] = alloc_dict.get("hard_mask")
    alloc_dict["assign_idx"] = assign_idx
    alloc_dict["hard_mask"] = hard_mask
    alloc_dict["alloc_hard_mask"] = hard_mask
    alloc_dict["balanced_joint_alloc"] = torch.tensor(1.0, device=alloc_prob.device)

    # Straight-through balanced hard mask: hard forward, soft backward.
    if train:
        alloc_dict["alloc_mask"] = hard_mask - alloc_prob.detach() + alloc_prob
    else:
        alloc_dict["alloc_mask"] = hard_mask
    return alloc_dict


def allocation_round_robin_diff_rate(alloc_dict: Optional[Dict[str, torch.Tensor]], users: int) -> Optional[torch.Tensor]:
    if alloc_dict is None or alloc_dict.get("assign_idx") is None:
        return None
    assign_idx = alloc_dict["assign_idx"].detach().long()
    if assign_idx.ndim != 2:
        return None
    M = assign_idx.shape[1]
    rr = (torch.arange(M, device=assign_idx.device) % users).view(1, M)
    return (assign_idx != rr).float().mean()


def allocation_fairness_value(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    if mask.ndim != 3:
        return None
    usage = mask.float().mean(dim=-1)
    target = torch.full_like(usage, 1.0 / usage.shape[1])
    return F.mse_loss(usage, target)


def get_allocation_diagnostics(
    alloc_dict: Optional[Dict[str, torch.Tensor]],
    reference_loss: torch.Tensor,
    users: int,
) -> Dict[str, torch.Tensor]:
    zero = zero_loss_like(reference_loss)
    if alloc_dict is None:
        return {
            "fair_soft": zero,
            "fair_st": zero,
            "fair_hard": zero,
            "rr_diff_rate": zero,
        }

    soft = alloc_dict.get("alloc_prob")
    st = alloc_dict.get("alloc_mask")
    hard = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask"))

    fair_soft = allocation_fairness_value(soft)
    fair_st = allocation_fairness_value(st)
    fair_hard = allocation_fairness_value(hard.detach() if hard is not None else None)
    rr_diff = allocation_round_robin_diff_rate(alloc_dict, users=users)

    return {
        "fair_soft": fair_soft if fair_soft is not None else zero,
        "fair_st": fair_st if fair_st is not None else zero,
        "fair_hard": fair_hard if fair_hard is not None else zero,
        "rr_diff_rate": rr_diff if rr_diff is not None else zero,
    }


def select_fairness_source(alloc_dict: Dict[str, torch.Tensor], source: str) -> torch.Tensor:
    source = str(source).lower()
    if source == "soft":
        return alloc_dict["alloc_prob"]
    if source == "hard":
        hard = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask"))
        if hard is None:
            return alloc_dict["alloc_prob"]
        # Hard mask is non-differentiable. This option is mainly diagnostic.
        return hard.detach()
    # Default: straight-through allocation mask. Forward sees hard/balanced usage,
    # backward still flows through alloc_prob when alloc_mask is ST.
    return alloc_dict.get("alloc_mask", alloc_dict["alloc_prob"])

def count_allocated_subcarriers(
    alloc_dict: Optional[Dict[str, torch.Tensor]],
    users: int,
) -> Optional[torch.Tensor]:
    """
    Return allocated subcarrier counts per user for each sample.

    Output:
        counts: [B, U] on CPU, or None when the current stage has no allocation
            such as patch_ae.

    Priority:
        1) assign_idx, because it is the actual hard user chosen per subcarrier.
        2) hard_mask / alloc_hard_mask.
        3) alloc_mask / alloc_prob as a fallback.
    """
    if alloc_dict is None:
        return None

    if "assign_idx" in alloc_dict and alloc_dict["assign_idx"] is not None:
        assign_idx = alloc_dict["assign_idx"].detach().long()
        if assign_idx.ndim != 2:
            return None
        counts = F.one_hot(assign_idx, num_classes=users).sum(dim=1).float()
        return counts.cpu()

    for key in ("hard_mask", "alloc_hard_mask", "alloc_mask", "alloc_prob", "soft_mask", "alloc_soft_mask"):
        mask = alloc_dict.get(key, None)
        if mask is None:
            continue
        mask = mask.detach().float()
        if mask.ndim == 3 and mask.shape[1] == users:
            return mask.sum(dim=-1).cpu()

    return None


def format_alloc_counts(
    counts: Optional[torch.Tensor],
    show_samples: int = 2,
) -> str:
    """Format [B,U] subcarrier counts into a compact log string."""
    if counts is None:
        return "alloc=-"

    if counts.numel() == 0:
        return "alloc=[]"

    counts = counts.detach().cpu().float()
    mean_counts = counts.mean(dim=0)
    mean_txt = ",".join(f"u{i}:{mean_counts[i].item():.1f}" for i in range(mean_counts.numel()))

    show_samples = max(0, int(show_samples))
    if show_samples == 0:
        return f"alloc_mean=[{mean_txt}]"

    samples = []
    for b in range(min(show_samples, counts.shape[0])):
        vals = ",".join(str(int(round(v))) for v in counts[b].tolist())
        samples.append(f"b{b}=[{vals}]")
    sample_txt = " ".join(samples)
    return f"alloc_mean=[{mean_txt}] {sample_txt}"


def make_unit_taps(batch_size: int, users: int, L: int, device: torch.device) -> torch.Tensor:
    taps = torch.zeros(batch_size, users, L, dtype=torch.complex64, device=device)
    taps[..., 0] = 1.0 + 0.0j
    return taps


def call_rx_decoder_compat(
    rx_decoder: nn.Module,
    rx_patch_symbols: torch.Tensor,
    rx_patch_mask: torch.Tensor,
    rx_patch_reliability: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compatible decoder call.

    Optimized decoder accepts rx_patch_reliability; the original decoder accepts
    only (rx_patch_symbols, rx_patch_mask). This lets this V3 train script work
    as a train-script-only drop-in for both versions.
    """
    if rx_patch_reliability is not None:
        try:
            return rx_decoder(
                rx_patch_symbols=rx_patch_symbols,
                rx_patch_mask=rx_patch_mask,
                rx_patch_reliability=rx_patch_reliability,
            )
        except TypeError:
            pass
    try:
        return rx_decoder(rx_patch_symbols=rx_patch_symbols, rx_patch_mask=rx_patch_mask)
    except TypeError:
        return rx_decoder(rx_patch_symbols, rx_patch_mask)


def call_uplink_compat(
    uplink: MultiUserSemanticOFDMAUplink,
    imgs: torch.Tensor,
    patch_scores: torch.Tensor,
    alloc_dict: Dict[str, torch.Tensor],
    snr_db: float,
    channel_taps: torch.Tensor,
    equalizer: str,
    soft_prefix_tau: float,
) -> Dict[str, torch.Tensor]:
    """
    Compatible uplink call.

    Optimized V2/V3 model files support alloc_hard_mask + alloc_soft_mask.
    The original model file supports only alloc_mask. Try the newer API first,
    then fall back to the original API.
    """
    try:
        return uplink(
            imgs=imgs,
            patch_scores=patch_scores,
            alloc_hard_mask=alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask")),
            alloc_soft_mask=alloc_dict.get("alloc_prob", alloc_dict.get("soft_mask", alloc_dict.get("alloc_soft_mask"))),
            assign_idx=alloc_dict["assign_idx"],
            snr_db=snr_db,
            channel_taps=channel_taps,
            equalizer=equalizer,
            soft_prefix_tau=soft_prefix_tau,
        )
    except TypeError:
        return uplink(
            imgs=imgs,
            patch_scores=patch_scores,
            alloc_mask=alloc_dict["alloc_mask"],
            assign_idx=alloc_dict["assign_idx"],
            snr_db=snr_db,
            channel_taps=channel_taps,
            equalizer=equalizer,
            soft_prefix_tau=soft_prefix_tau,
        )


def get_cached_loaders_compat(opt, extra, device: torch.device):
    """
    Compatible dataloader construction.

    Optimized dataloader supports prefetch_factor; original dataloader does not.
    """
    kwargs = dict(
        root=opt.data_root,
        users=opt.users,
        batch_size=opt.batch_size,
        num_workers=opt.num_workers,
        pin_memory=(opt.pin_memory and device.type == "cuda"),
        image_size=opt.image_size,
        patch_scores_dir=extra.patch_scores_dir,
        tx_patch_grid=opt.tx_patch_grid,
        vit_model_name=opt.vit_model_name,
    )
    try:
        return get_dataloader_with_cached_patch_scores(
            **kwargs,
            prefetch_factor=getattr(opt, "prefetch_factor", 2),
        )
    except TypeError:
        return get_dataloader_with_cached_patch_scores(**kwargs)


def pure_patch_autoencoder_forward(
    imgs: torch.Tensor,
    uplink: MultiUserSemanticOFDMAUplink,
) -> Dict[str, torch.Tensor]:
    """Stage A: no OFDM, no channel, no subcarrier allocation."""
    B, U, C, H, W = imgs.shape
    flat_imgs = imgs.reshape(B * U, C, H, W)
    _patches, patch_latent = uplink.ms_encoder.encode_patches(flat_imgs)
    rx_patch_symbols = uplink.ms_encoder.latent_to_symbols(patch_latent)  # [B*U,P,Q]
    rx_patch_mask = torch.ones_like(rx_patch_symbols.real)
    rx_patch_reliability = torch.ones_like(rx_patch_symbols.real)
    rec_flat = call_rx_decoder_compat(
        rx_decoder=uplink.rx_decoder,
        rx_patch_symbols=rx_patch_symbols,
        rx_patch_mask=rx_patch_mask,
        rx_patch_reliability=rx_patch_reliability,
    )
    rec_imgs = rec_flat.reshape(B, U, C, H, W)
    return {
        "rec_imgs": rec_imgs,
        "rx_patch_symbols": rx_patch_symbols.reshape(B, U, rx_patch_symbols.shape[1], rx_patch_symbols.shape[2]),
        "rx_patch_mask": rx_patch_mask.reshape(B, U, rx_patch_mask.shape[1], rx_patch_mask.shape[2]),
        "rx_patch_reliability": rx_patch_reliability.reshape(B, U, rx_patch_reliability.shape[1], rx_patch_reliability.shape[2]),
    }


def select_stage_mode(stage: str, epoch: int, opt) -> str:
    """Resolve auto stage into either multipath_fixed or joint for the current epoch."""
    if stage != "auto":
        return stage
    fixed_epochs = int(getattr(opt, "fixed_alloc_epochs", 0))
    return "multipath_fixed" if fixed_epochs > 0 and epoch <= fixed_epochs else "joint"


def build_alloc_dict_for_mode(
    mode: str,
    batch_size: int,
    patch_scores: torch.Tensor,
    channel_gain: torch.Tensor,
    bs_feature_builder: BSChannelFeatureBuilder,
    bs_allocator: BSSubcarrierAllocator,
    opt,
    device: torch.device,
    train: bool,
    epoch: int,
) -> Tuple[Optional[Dict[str, torch.Tensor]], float]:
    alloc_temperature = get_alloc_temperature(opt, epoch)
    if mode in ("patch_ae",):
        return None, alloc_temperature
    if mode in ("awgn_fixed", "multipath_fixed"):
        return build_fixed_allocation(batch_size, int(opt.users), int(opt.M), device), alloc_temperature

    # Joint mode.
    channel_feat = bs_feature_builder._build_feature(channel_gain)
    hard_alloc = bool(getattr(opt, "train_hard_alloc", True)) if train else True
    alloc_dict = bs_allocator(
        patch_scores=patch_scores,
        channel_feat=channel_feat,
        temperature=alloc_temperature,
        hard=hard_alloc,
    )
    alloc_dict = apply_balanced_joint_allocation(
        alloc_dict=alloc_dict,
        train=train,
        enabled=str2bool_local(getattr(opt, "balanced_joint_alloc", True)),
    )
    return alloc_dict, alloc_temperature


def forward_for_stage(
    imgs: torch.Tensor,
    patch_scores: torch.Tensor,
    bs_feature_builder: BSChannelFeatureBuilder,
    bs_allocator: BSSubcarrierAllocator,
    uplink: MultiUserSemanticOFDMAUplink,
    opt,
    device: torch.device,
    train: bool,
    epoch: int,
    stage: str,
) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], str, float]:
    mode = select_stage_mode(stage, epoch, opt)
    B = imgs.shape[0]

    if mode == "patch_ae":
        out = pure_patch_autoencoder_forward(imgs=imgs, uplink=uplink)
        return out, None, mode, get_alloc_temperature(opt, epoch)

    if mode == "awgn_fixed":
        taps = make_unit_taps(B, int(opt.users), int(opt.L), device=device)
        channel_state = uplink.build_shared_channel_state_from_taps(taps)
    else:
        channel_state = uplink.sample_shared_channel_state(B)

    channel_gain = channel_state["channel_gain"]
    alloc_dict, alloc_temperature = build_alloc_dict_for_mode(
        mode=mode,
        batch_size=B,
        patch_scores=patch_scores,
        channel_gain=channel_gain,
        bs_feature_builder=bs_feature_builder,
        bs_allocator=bs_allocator,
        opt=opt,
        device=device,
        train=train,
        epoch=epoch,
    )
    if alloc_dict is None:
        raise RuntimeError(f"alloc_dict cannot be None in mode={mode}")

    out = call_uplink_compat(
        uplink=uplink,
        imgs=imgs,
        patch_scores=patch_scores,
        alloc_dict=alloc_dict,
        snr_db=opt.snr,
        channel_taps=channel_state["taps"],
        equalizer=opt.equalizer,
        soft_prefix_tau=opt.ms_soft_prefix_tau,
    )
    # Expose channel state to metric code. This does not affect gradients.
    out["channel_gain"] = channel_gain
    out["channel_taps"] = channel_state["taps"]
    return out, alloc_dict, mode, alloc_temperature


def zero_loss_like(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_zeros(())


def select_channel_gain_loss_mask(alloc_dict: Dict[str, torch.Tensor], source: str) -> torch.Tensor:
    """Select allocation mask for the differentiable channel-gain objective."""
    source = str(source).lower()
    if source == "hard":
        hard = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask"))
        if hard is not None:
            return hard.detach()
    if source == "st":
        st = alloc_dict.get("alloc_mask")
        if st is not None:
            return st
    # Default and recommended option: soft probabilities keep gradients flowing
    # directly into the BS allocator logits.
    return alloc_dict["alloc_prob"]


def build_round_robin_mask(batch_size: int, users: int, M: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Round-robin mask [B,U,M], where subcarrier m is assigned to user m % U."""
    assign = (torch.arange(M, device=device) % users).view(1, M).expand(batch_size, -1)
    return F.one_hot(assign, num_classes=users).permute(0, 2, 1).to(dtype=dtype)


def average_gain_under_mask(mask: torch.Tensor, channel_gain: torch.Tensor, eps: float) -> torch.Tensor:
    """Average channel gain per sample and user under a [B,U,M] allocation mask."""
    counts = mask.sum(dim=-1).clamp_min(eps)
    return (mask * channel_gain).sum(dim=-1) / counts


def compute_channel_gain_objective(
    alloc_dict: Optional[Dict[str, torch.Tensor]],
    channel_gain: Optional[torch.Tensor],
    reference_loss: torch.Tensor,
    opt,
    mode: str,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Differentiable objective for channel-aware subcarrier allocation.

    For each sample/user, compare the average channel gain of the allocator's
    assignment against a fixed round-robin baseline:

        gain_ratio = assigned_channel_gain / round_robin_channel_gain
        loss = -mean(log(gain_ratio))

    Therefore gain_ratio > 1 decreases the loss, while gain_ratio < 1 increases
    the loss. The default mask source is alloc_prob so gradients flow to the BS
    allocator even when balanced hard allocation is used for the forward link.
    """
    zero = zero_loss_like(reference_loss)
    aux = {
        "channel_gain_loss": zero.detach(),
        "soft_gain_ratio": zero.detach(),
        "hard_gain_ratio": zero.detach(),
        "soft_assigned_gain": zero.detach(),
        "hard_assigned_gain": zero.detach(),
        "round_robin_gain": zero.detach(),
    }

    if alloc_dict is None or channel_gain is None or mode != "joint":
        return zero, aux
    if "alloc_prob" not in alloc_dict:
        return zero, aux

    gain = channel_gain.abs() if torch.is_complex(channel_gain) else channel_gain.float()
    if gain.ndim != 3:
        return zero, aux

    B, U, M = gain.shape
    eps = float(getattr(opt, "channel_gain_loss_eps", 1e-6))
    clip_max = float(getattr(opt, "channel_gain_ratio_clip_max", 10.0))
    clip_max = max(1.0, clip_max)

    rr_mask = build_round_robin_mask(B, U, M, gain.device, gain.dtype)
    rr_gain = average_gain_under_mask(rr_mask, gain, eps=eps).detach()

    soft_mask = select_channel_gain_loss_mask(
        alloc_dict,
        source=str(getattr(opt, "channel_gain_loss_source", "soft")),
    ).to(dtype=gain.dtype)
    soft_assigned_gain = average_gain_under_mask(soft_mask, gain, eps=eps)
    soft_gain_ratio = soft_assigned_gain / rr_gain.clamp_min(eps)
    ratio_for_loss = soft_gain_ratio.clamp(min=eps, max=clip_max)
    channel_gain_loss = -torch.log(ratio_for_loss).mean()

    hard_mask = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask"))
    if hard_mask is not None:
        hard_gain = average_gain_under_mask(hard_mask.detach().to(dtype=gain.dtype), gain, eps=eps)
        hard_ratio = hard_gain / rr_gain.clamp_min(eps)
    else:
        hard_gain = soft_assigned_gain.detach()
        hard_ratio = soft_gain_ratio.detach()

    aux.update(
        {
            "channel_gain_loss": channel_gain_loss.detach(),
            "soft_gain_ratio": soft_gain_ratio.detach().mean(),
            "hard_gain_ratio": hard_ratio.detach().mean(),
            "soft_assigned_gain": soft_assigned_gain.detach().mean(),
            "hard_assigned_gain": hard_gain.detach().mean(),
            "round_robin_gain": rr_gain.detach().mean(),
        }
    )
    return channel_gain_loss, aux


def compute_objective(
    rec_imgs: torch.Tensor,
    imgs: torch.Tensor,
    alloc_dict: Optional[Dict[str, torch.Tensor]],
    channel_gain: Optional[torch.Tensor],
    recon_criterion: nn.Module,
    opt,
    epoch: int,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, Dict[str, torch.Tensor]]:
    recon_loss = recon_criterion(rec_imgs, imgs)
    aux = get_allocation_diagnostics(
        alloc_dict=alloc_dict,
        reference_loss=recon_loss,
        users=int(getattr(opt, "users", 1)),
    )
    if alloc_dict is None or mode in ("patch_ae", "awgn_fixed", "multipath_fixed"):
        fairness_loss = zero_loss_like(recon_loss)
        sharpness_loss = zero_loss_like(recon_loss)
        channel_gain_loss = zero_loss_like(recon_loss)
        lambda_sharpness_eff = 0.0
        lambda_channel_gain_eff = 0.0
        channel_aux = {
            "channel_gain_loss": channel_gain_loss.detach(),
            "soft_gain_ratio": channel_gain_loss.detach(),
            "hard_gain_ratio": channel_gain_loss.detach(),
            "soft_assigned_gain": channel_gain_loss.detach(),
            "hard_assigned_gain": channel_gain_loss.detach(),
            "round_robin_gain": channel_gain_loss.detach(),
        }
    else:
        fair_source = select_fairness_source(
            alloc_dict,
            source=str(getattr(opt, "alloc_fairness_source", "st")),
        )
        fairness_loss = BSSubcarrierAllocator.fairness_regularizer(fair_source)
        sharpness_loss = BSSubcarrierAllocator.sharpness_regularizer(alloc_dict["alloc_prob"])
        channel_gain_loss, channel_aux = compute_channel_gain_objective(
            alloc_dict=alloc_dict,
            channel_gain=channel_gain,
            reference_loss=recon_loss,
            opt=opt,
            mode=mode,
        )
        lambda_sharpness_eff = get_effective_lambda_sharpness(opt, epoch)
        lambda_channel_gain_eff = float(getattr(opt, "lambda_channel_gain", 0.0))

    total_loss = (
        float(getattr(opt, "lambda_recon", 1.0)) * recon_loss
        + float(getattr(opt, "lambda_fairness", 0.0)) * fairness_loss
        + lambda_sharpness_eff * sharpness_loss
        + lambda_channel_gain_eff * channel_gain_loss
    )
    aux.update(channel_aux)
    aux["fairness_source_loss"] = fairness_loss.detach()
    aux["lambda_channel_gain_eff"] = recon_loss.new_tensor(float(lambda_channel_gain_eff))
    return total_loss, recon_loss, fairness_loss, sharpness_loss, channel_gain_loss, lambda_sharpness_eff, aux

def load_state_dict_flexible(module: nn.Module, state_dict: Dict[str, torch.Tensor], strict: bool, name: str) -> None:
    if strict:
        module.load_state_dict(state_dict, strict=True)
        print(f"[Load] {name}: strict=True, loaded all keys")
        return

    current = module.state_dict()
    matched = {}
    skipped = []
    for k, v in state_dict.items():
        if k in current and current[k].shape == v.shape:
            matched[k] = v
        else:
            skipped.append(k)
    current.update(matched)
    module.load_state_dict(current, strict=True)
    print(f"[Load] {name}: loaded {len(matched)} matching tensors, skipped {len(skipped)}")
    if skipped[:8]:
        print(f"[Load] {name}: skipped examples: {skipped[:8]}")


def load_stage_checkpoint(
    path: str,
    bs_feature_builder: nn.Module,
    bs_allocator: nn.Module,
    uplink: nn.Module,
    device: torch.device,
    strict: bool = False,
) -> Optional[Dict]:
    if not path:
        return None
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"stage_ckpt not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    if "bs_feature_builder" in ckpt:
        load_state_dict_flexible(bs_feature_builder, ckpt["bs_feature_builder"], strict=False, name="bs_feature_builder")
    if "bs_allocator" in ckpt:
        load_state_dict_flexible(bs_allocator, ckpt["bs_allocator"], strict=strict, name="bs_allocator")
    if "uplink" in ckpt:
        load_state_dict_flexible(uplink, ckpt["uplink"], strict=strict, name="uplink")
    else:
        raise KeyError(f"stage_ckpt does not contain 'uplink': {ckpt_path}")
    prev_stage = ckpt.get("extra_config", {}).get("train_stage", ckpt.get("opt", {}).get("train_stage", "unknown"))
    print(f"[Stage Load] Loaded model weights from {ckpt_path} (previous stage: {prev_stage})")
    return ckpt


def save_checkpoint(
    save_path: Path,
    epoch: int,
    bs_feature_builder: nn.Module,
    bs_allocator: nn.Module,
    uplink: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    history: List[Dict[str, float]],
    best_score: float,
    opt,
    extra_config: Dict,
) -> None:
    payload = {
        "epoch": epoch,
        "bs_feature_builder": bs_feature_builder.state_dict(),
        "bs_allocator": bs_allocator.state_dict(),
        "uplink": uplink.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
        "best_score": best_score,
        "opt": vars(opt),
        "extra_config": extra_config,
    }
    torch.save(payload, save_path)


def maybe_resume(
    opt,
    bs_feature_builder: nn.Module,
    bs_allocator: nn.Module,
    uplink: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    save_dir: Path,
    device: torch.device,
) -> Tuple[int, List[Dict[str, float]], float]:
    start_epoch = 1
    history: List[Dict[str, float]] = []
    best_score = float("inf") if opt.best_metric == "val_loss" else -float("inf")

    candidate = None
    if opt.resume_path:
        candidate = Path(opt.resume_path)
    elif getattr(opt, "continue_train", False):
        candidate = save_dir / "latest.pt"

    if candidate is None or not candidate.exists():
        return start_epoch, history, best_score

    ckpt = torch.load(candidate, map_location=device)
    if "bs_feature_builder" in ckpt:
        bs_feature_builder.load_state_dict(ckpt["bs_feature_builder"], strict=False)
    bs_allocator.load_state_dict(ckpt["bs_allocator"], strict=True)
    uplink.load_state_dict(ckpt["uplink"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])

    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    start_epoch = int(ckpt["epoch"]) + 1
    history = ckpt.get("history", [])
    best_score = ckpt.get("best_score", best_score)

    print(f"[Resume] Loaded checkpoint from: {candidate}")
    print(f"[Resume] Start epoch: {start_epoch}")
    return start_epoch, history, best_score


def run_one_epoch(
    loader,
    bs_feature_builder: BSChannelFeatureBuilder,
    bs_allocator: BSSubcarrierAllocator,
    uplink: MultiUserSemanticOFDMAUplink,
    optimizer: torch.optim.Optimizer,
    recon_criterion: nn.Module,
    device: torch.device,
    opt,
    train: bool,
    epoch: int,
    max_steps: int,
    stage: str,
) -> Dict[str, float]:
    apply_runtime_mode(train=train, bs_allocator=bs_allocator, uplink=uplink, opt=opt, stage=stage)

    meter = {
        "total_loss": 0.0,
        "recon_loss": 0.0,
        "fairness_loss": 0.0,
        "sharpness_loss": 0.0,
        "channel_gain_loss": 0.0,
        "soft_gain_ratio": 0.0,
        "hard_gain_ratio": 0.0,
        "soft_assigned_gain": 0.0,
        "hard_assigned_gain": 0.0,
        "round_robin_gain": 0.0,
        "fair_soft": 0.0,
        "fair_st": 0.0,
        "fair_hard": 0.0,
        "rr_diff_rate": 0.0,
        "psnr": 0.0,
        "num_samples": 0,
    }
    last_mode = select_stage_mode(stage, epoch, opt)
    last_temperature = get_alloc_temperature(opt, epoch)
    last_lambda_sharpness = 0.0
    alloc_count_sum = torch.zeros(int(opt.users), dtype=torch.float64)
    alloc_count_num = 0
    last_alloc_counts = None

    total_steps = len(loader) if max_steps <= 0 else min(len(loader), max_steps)

    for step, batch in enumerate(loader, start=1):
        if max_steps > 0 and step > max_steps:
            break

        imgs, _labels, patch_scores = batch
        imgs = imgs.to(device, non_blocking=True)
        patch_scores = patch_scores.to(device, non_blocking=True).float()
        batch_size = imgs.shape[0]

        with torch.set_grad_enabled(train):
            out, alloc_dict, mode, alloc_temperature = forward_for_stage(
                imgs=imgs,
                patch_scores=patch_scores,
                bs_feature_builder=bs_feature_builder,
                bs_allocator=bs_allocator,
                uplink=uplink,
                opt=opt,
                device=device,
                train=train,
                epoch=epoch,
                stage=stage,
            )
            rec_imgs = out["rec_imgs"]
            total_loss, recon_loss, fairness_loss, sharpness_loss, channel_gain_loss, lambda_sharpness_eff, alloc_aux = compute_objective(
                rec_imgs=rec_imgs,
                imgs=imgs,
                alloc_dict=alloc_dict,
                channel_gain=out.get("channel_gain", None),
                recon_criterion=recon_criterion,
                opt=opt,
                epoch=epoch,
                mode=mode,
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if opt.max_grad_norm is not None and opt.max_grad_norm > 0:
                    params = collect_trainable_parameters(bs_allocator, uplink)
                    torch.nn.utils.clip_grad_norm_(params, max_norm=float(opt.max_grad_norm))
                optimizer.step()

        psnr = compute_psnr_from_minus1_1(rec_imgs.detach(), imgs.detach())
        meter["total_loss"] += float(total_loss.detach().cpu()) * batch_size
        meter["recon_loss"] += float(recon_loss.detach().cpu()) * batch_size
        meter["fairness_loss"] += float(fairness_loss.detach().cpu()) * batch_size
        meter["sharpness_loss"] += float(sharpness_loss.detach().cpu()) * batch_size
        meter["channel_gain_loss"] += float(channel_gain_loss.detach().cpu()) * batch_size
        meter["soft_gain_ratio"] += float(alloc_aux["soft_gain_ratio"].detach().cpu()) * batch_size
        meter["hard_gain_ratio"] += float(alloc_aux["hard_gain_ratio"].detach().cpu()) * batch_size
        meter["soft_assigned_gain"] += float(alloc_aux["soft_assigned_gain"].detach().cpu()) * batch_size
        meter["hard_assigned_gain"] += float(alloc_aux["hard_assigned_gain"].detach().cpu()) * batch_size
        meter["round_robin_gain"] += float(alloc_aux["round_robin_gain"].detach().cpu()) * batch_size
        meter["fair_soft"] += float(alloc_aux["fair_soft"].detach().cpu()) * batch_size
        meter["fair_st"] += float(alloc_aux["fair_st"].detach().cpu()) * batch_size
        meter["fair_hard"] += float(alloc_aux["fair_hard"].detach().cpu()) * batch_size
        meter["rr_diff_rate"] += float(alloc_aux["rr_diff_rate"].detach().cpu()) * batch_size
        meter["psnr"] += float(psnr.detach().cpu()) * batch_size
        meter["num_samples"] += batch_size
        last_mode = mode
        last_temperature = alloc_temperature
        last_lambda_sharpness = lambda_sharpness_eff

        alloc_counts = count_allocated_subcarriers(alloc_dict, users=int(opt.users))
        if alloc_counts is not None:
            alloc_count_sum += alloc_counts.double().sum(dim=0)
            alloc_count_num += int(alloc_counts.shape[0])
            last_alloc_counts = alloc_counts

        if train and (step % int(opt.log_interval) == 0 or step == total_steps):
            temp_txt = "-" if mode in ("patch_ae", "awgn_fixed", "multipath_fixed") else f"{alloc_temperature:.2f}"
            alloc_txt = ""
            if str2bool_local(getattr(opt, "log_alloc_counts", True)):
                alloc_txt = " " + format_alloc_counts(
                    alloc_counts,
                    show_samples=int(getattr(opt, "alloc_count_show_samples", 2)),
                )
            diag_txt = ""
            if str2bool_local(getattr(opt, "log_alloc_diagnostics", True)) and mode not in ("patch_ae",):
                diag_txt = (
                    f" fair_soft={float(alloc_aux['fair_soft'].detach().cpu()):.4f}"
                    f" fair_st={float(alloc_aux['fair_st'].detach().cpu()):.4f}"
                    f" fair_hard={float(alloc_aux['fair_hard'].detach().cpu()):.4f}"
                    f" rr_diff={float(alloc_aux['rr_diff_rate'].detach().cpu()):.3f}"
                    f" ch_loss={float(alloc_aux['channel_gain_loss'].detach().cpu()):.4f}"
                    f" soft_gain_ratio={float(alloc_aux['soft_gain_ratio'].detach().cpu()):.3f}"
                    f" hard_gain_ratio={float(alloc_aux['hard_gain_ratio'].detach().cpu()):.3f}"
                )
            print(
                f"[Epoch {epoch:03d}][Train][{step:04d}/{total_steps:04d}] "
                f"stage={stage} mode={mode} T={temp_txt} "
                f"total={float(total_loss.detach().cpu()):.4f} "
                f"recon={float(recon_loss.detach().cpu()):.4f} "
                f"fair={float(fairness_loss.detach().cpu()):.4f} "
                f"sharp={float(sharpness_loss.detach().cpu()):.4f} "
                f"lambda_sharp={lambda_sharpness_eff:.4g} "
                f"psnr={float(psnr.detach().cpu()):.2f}dB"
                f"{alloc_txt}"
                f"{diag_txt}"
            )

    num = max(1, meter["num_samples"])
    if alloc_count_num > 0:
        avg_alloc_counts = (alloc_count_sum / float(alloc_count_num)).tolist()
    else:
        avg_alloc_counts = []
    return {
        "total_loss": meter["total_loss"] / num,
        "recon_loss": meter["recon_loss"] / num,
        "fairness_loss": meter["fairness_loss"] / num,
        "sharpness_loss": meter["sharpness_loss"] / num,
        "channel_gain_loss": meter["channel_gain_loss"] / num,
        "soft_gain_ratio": meter["soft_gain_ratio"] / num,
        "hard_gain_ratio": meter["hard_gain_ratio"] / num,
        "soft_assigned_gain": meter["soft_assigned_gain"] / num,
        "hard_assigned_gain": meter["hard_assigned_gain"] / num,
        "round_robin_gain": meter["round_robin_gain"] / num,
        "fair_soft": meter["fair_soft"] / num,
        "fair_st": meter["fair_st"] / num,
        "fair_hard": meter["fair_hard"] / num,
        "rr_diff_rate": meter["rr_diff_rate"] / num,
        "psnr": meter["psnr"] / num,
        "alloc_temperature": last_temperature,
        "lambda_sharpness_eff": last_lambda_sharpness,
        "stage_mode": last_mode,
        "fixed_alloc": float(last_mode in ("awgn_fixed", "multipath_fixed")),
        "avg_alloc_counts": avg_alloc_counts,
        "last_alloc_counts": last_alloc_counts.tolist() if last_alloc_counts is not None else [],
    }


def run_validation_with_optional_fixed_rng(fn, opt, device: torch.device):
    seed = int(getattr(opt, "val_channel_seed", -1))
    if seed < 0:
        return fn()
    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return fn()


def main():
    extra = parse_extra_args()
    opt = ensure_defaults(get_args())
    # Extra argparse options are stored on opt so helper functions can access them.
    opt.log_alloc_counts = str2bool_local(extra.log_alloc_counts)
    opt.alloc_count_show_samples = int(extra.alloc_count_show_samples)
    opt.alloc_fairness_source = str(extra.alloc_fairness_source).lower()
    opt.balanced_joint_alloc = str2bool_local(extra.balanced_joint_alloc)
    opt.log_alloc_diagnostics = str2bool_local(extra.log_alloc_diagnostics)
    opt.lambda_channel_gain = float(extra.lambda_channel_gain)
    opt.channel_gain_loss_source = str(extra.channel_gain_loss_source).lower()
    opt.channel_gain_loss_eps = float(extra.channel_gain_loss_eps)
    opt.channel_gain_ratio_clip_max = float(extra.channel_gain_ratio_clip_max)
    train_stage = str(extra.train_stage).lower()
    if train_stage not in STAGES:
        raise ValueError(f"Unsupported train_stage={train_stage}; choices={STAGES}")
    setattr(opt, "train_stage", train_stage)

    torch.backends.cudnn.benchmark = str2bool_local(extra.cudnn_benchmark)
    set_seed(int(opt.seed))
    device = get_device(opt)
    print(f"[Device] {device}")
    print(f"[Stage] train_stage={train_stage}")

    train_loader, test_loader = get_cached_loaders_compat(opt=opt, extra=extra, device=device)

    bs_feature_builder = BSChannelFeatureBuilder(opt, device=device)
    bs_allocator = BSSubcarrierAllocator(opt).to(device)
    uplink = MultiUserSemanticOFDMAUplink(opt, device=device)
    recon_criterion = build_recon_loss(opt)

    if extra.stage_ckpt:
        load_stage_checkpoint(
            path=extra.stage_ckpt,
            bs_feature_builder=bs_feature_builder,
            bs_allocator=bs_allocator,
            uplink=uplink,
            device=device,
            strict=str2bool_local(extra.strict_stage_load),
        )

    trainable_summary = configure_trainable_modules(bs_allocator, uplink, opt, stage=train_stage)
    print("[Trainable Summary]")
    for k, v in trainable_summary.items():
        print(f"  {k}: {v}")

    trainable_params = collect_trainable_parameters(bs_allocator, uplink)
    if len(trainable_params) == 0:
        raise ValueError("No trainable parameters found. Check train_stage and train_* switches.")
    print(f"[Params] trainable = {sum(p.numel() for p in trainable_params) / 1e6:.3f} M")

    optimizer = torch.optim.Adam(trainable_params, lr=opt.lr, betas=(opt.beta1, opt.beta2))
    scheduler = networks.get_scheduler(optimizer, opt)

    if extra.stage_ckpt and str2bool_local(extra.stage_load_optimizer):
        ckpt = torch.load(extra.stage_ckpt, map_location=device)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            print("[Stage Load] optimizer loaded because --stage_load_optimizer true")
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
            print("[Stage Load] scheduler loaded because --stage_load_optimizer true")

    save_dir = Path(opt.checkpoints_dir) / opt.name
    save_dir.mkdir(parents=True, exist_ok=True)

    start_epoch, history, best_score = maybe_resume(
        opt=opt,
        bs_feature_builder=bs_feature_builder,
        bs_allocator=bs_allocator,
        uplink=uplink,
        optimizer=optimizer,
        scheduler=scheduler,
        save_dir=save_dir,
        device=device,
    )

    extra_config = {
        "patch_scores_dir": extra.patch_scores_dir,
        "max_train_steps_per_epoch": extra.max_train_steps_per_epoch,
        "max_val_steps_per_epoch": extra.max_val_steps_per_epoch,
        "val_freq": extra.val_freq,
        "cudnn_benchmark": str2bool_local(extra.cudnn_benchmark),
        "cached_patch_scores": True,
        "optimized_version": "v3",
        "train_stage": train_stage,
        "stage_ckpt": extra.stage_ckpt,
        "strict_stage_load": str2bool_local(extra.strict_stage_load),
        "log_alloc_counts": str2bool_local(extra.log_alloc_counts),
        "alloc_count_show_samples": int(extra.alloc_count_show_samples),
        "alloc_fairness_source": str(extra.alloc_fairness_source).lower(),
        "balanced_joint_alloc": str2bool_local(extra.balanced_joint_alloc),
        "log_alloc_diagnostics": str2bool_local(extra.log_alloc_diagnostics),
        "lambda_channel_gain": float(extra.lambda_channel_gain),
        "channel_gain_loss_source": str(extra.channel_gain_loss_source).lower(),
        "channel_gain_loss_eps": float(extra.channel_gain_loss_eps),
        "channel_gain_ratio_clip_max": float(extra.channel_gain_ratio_clip_max),
    }
    (save_dir / "train_config_cached.json").write_text(
        json.dumps({**vars(opt), **extra_config}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[Train] save_dir = {save_dir}")
    print(f"[Cache] patch_scores_dir = {extra.patch_scores_dir}")
    print(
        f"[Mode] stage={train_stage}, equalizer={opt.equalizer}, "
        f"channel_forward_mode={getattr(opt, 'channel_forward_mode', 'freq')}, "
        f"bs_channel_feature_mode={opt.bs_channel_feature_mode}, "
        f"balanced_joint_alloc={getattr(opt, 'balanced_joint_alloc', False)}, "
        f"alloc_fairness_source={getattr(opt, 'alloc_fairness_source', 'st')}, "
        f"lambda_channel_gain={getattr(opt, 'lambda_channel_gain', 0.0)}, "
        f"channel_gain_loss_source={getattr(opt, 'channel_gain_loss_source', 'soft')}"
    )

    last_val_metrics = {
        "total_loss": float("nan"),
        "recon_loss": float("nan"),
        "fairness_loss": float("nan"),
        "sharpness_loss": float("nan"),
        "channel_gain_loss": float("nan"),
        "soft_gain_ratio": float("nan"),
        "hard_gain_ratio": float("nan"),
        "psnr": float("nan"),
        "stage_mode": select_stage_mode(train_stage, 1, opt),
    }

    for epoch in range(start_epoch, int(opt.epochs) + 1):
        t0 = time.time()
        train_metrics = run_one_epoch(
            loader=train_loader,
            bs_feature_builder=bs_feature_builder,
            bs_allocator=bs_allocator,
            uplink=uplink,
            optimizer=optimizer,
            recon_criterion=recon_criterion,
            device=device,
            opt=opt,
            train=True,
            epoch=epoch,
            max_steps=int(extra.max_train_steps_per_epoch),
            stage=train_stage,
        )

        do_val = int(extra.val_freq) > 0 and (epoch % int(extra.val_freq) == 0)
        if do_val:
            def _val_call():
                with torch.no_grad():
                    return run_one_epoch(
                        loader=test_loader,
                        bs_feature_builder=bs_feature_builder,
                        bs_allocator=bs_allocator,
                        uplink=uplink,
                        optimizer=optimizer,
                        recon_criterion=recon_criterion,
                        device=device,
                        opt=opt,
                        train=False,
                        epoch=epoch,
                        max_steps=int(extra.max_val_steps_per_epoch),
                        stage=train_stage,
                    )
            val_metrics = run_validation_with_optional_fixed_rng(_val_call, opt, device)
            last_val_metrics = val_metrics
        else:
            val_metrics = last_val_metrics

        if opt.lr_policy == "plateau":
            scheduler.step(val_metrics["total_loss"] if do_val else train_metrics["total_loss"])
        else:
            scheduler.step()

        lr_cur = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        epoch_log = {
            "epoch": epoch,
            "stage": train_stage,
            "stage_mode": train_metrics.get("stage_mode", "unknown"),
            "lr": lr_cur,
            "train_total_loss": train_metrics["total_loss"],
            "train_recon_loss": train_metrics["recon_loss"],
            "train_fairness_loss": train_metrics["fairness_loss"],
            "train_sharpness_loss": train_metrics["sharpness_loss"],
            "train_channel_gain_loss": train_metrics.get("channel_gain_loss", float("nan")),
            "train_soft_gain_ratio": train_metrics.get("soft_gain_ratio", float("nan")),
            "train_hard_gain_ratio": train_metrics.get("hard_gain_ratio", float("nan")),
            "train_soft_assigned_gain": train_metrics.get("soft_assigned_gain", float("nan")),
            "train_hard_assigned_gain": train_metrics.get("hard_assigned_gain", float("nan")),
            "train_round_robin_gain": train_metrics.get("round_robin_gain", float("nan")),
            "train_fair_soft": train_metrics.get("fair_soft", float("nan")),
            "train_fair_st": train_metrics.get("fair_st", float("nan")),
            "train_fair_hard": train_metrics.get("fair_hard", float("nan")),
            "train_rr_diff_rate": train_metrics.get("rr_diff_rate", float("nan")),
            "train_psnr": train_metrics["psnr"],
            "val_total_loss": val_metrics["total_loss"],
            "val_recon_loss": val_metrics["recon_loss"],
            "val_fairness_loss": val_metrics.get("fairness_loss", float("nan")),
            "val_sharpness_loss": val_metrics.get("sharpness_loss", float("nan")),
            "val_channel_gain_loss": val_metrics.get("channel_gain_loss", float("nan")),
            "val_soft_gain_ratio": val_metrics.get("soft_gain_ratio", float("nan")),
            "val_hard_gain_ratio": val_metrics.get("hard_gain_ratio", float("nan")),
            "val_soft_assigned_gain": val_metrics.get("soft_assigned_gain", float("nan")),
            "val_hard_assigned_gain": val_metrics.get("hard_assigned_gain", float("nan")),
            "val_round_robin_gain": val_metrics.get("round_robin_gain", float("nan")),
            "val_fair_soft": val_metrics.get("fair_soft", float("nan")),
            "val_fair_st": val_metrics.get("fair_st", float("nan")),
            "val_fair_hard": val_metrics.get("fair_hard", float("nan")),
            "val_rr_diff_rate": val_metrics.get("rr_diff_rate", float("nan")),
            "val_psnr": val_metrics["psnr"],
            "alloc_temperature": train_metrics.get("alloc_temperature", float("nan")),
            "lambda_sharpness_eff": train_metrics.get("lambda_sharpness_eff", float("nan")),
            "fixed_alloc": bool(train_metrics.get("fixed_alloc", 0.0)),
            "train_avg_alloc_counts": train_metrics.get("avg_alloc_counts", []),
            "val_avg_alloc_counts": val_metrics.get("avg_alloc_counts", []),
            "elapsed_sec": elapsed,
        }
        history.append(epoch_log)

        epoch_alloc_txt = ""
        if str2bool_local(getattr(opt, "log_alloc_counts", True)):
            avg_counts = train_metrics.get("avg_alloc_counts", [])
            if avg_counts:
                avg_tensor = torch.tensor(avg_counts, dtype=torch.float32).view(1, -1)
                epoch_alloc_txt = " | " + format_alloc_counts(avg_tensor, show_samples=0)
            else:
                epoch_alloc_txt = " | alloc=-"

        print(
            f"[Epoch {epoch:03d}] stage={train_stage}/{train_metrics.get('stage_mode', 'unknown')} "
            f"lr={lr_cur:.6e} | "
            f"train_total={train_metrics['total_loss']:.4f}, train_psnr={train_metrics['psnr']:.2f}dB | "
            f"val_total={val_metrics['total_loss']:.4f}, val_psnr={val_metrics['psnr']:.2f}dB | "
            f"train_hard_gain_ratio={train_metrics.get('hard_gain_ratio', float('nan')):.3f}, "
            f"val_hard_gain_ratio={val_metrics.get('hard_gain_ratio', float('nan')):.3f} | "
            f"time={elapsed:.1f}s"
            f"{epoch_alloc_txt}"
        )

        save_checkpoint(
            save_dir / "latest.pt",
            epoch,
            bs_feature_builder,
            bs_allocator,
            uplink,
            optimizer,
            scheduler,
            history,
            best_score,
            opt,
            extra_config,
        )
        if epoch % int(opt.save_freq) == 0:
            save_checkpoint(
                save_dir / f"epoch_{epoch:03d}.pt",
                epoch,
                bs_feature_builder,
                bs_allocator,
                uplink,
                optimizer,
                scheduler,
                history,
                best_score,
                opt,
                extra_config,
            )

        if do_val:
            current_score = val_metrics["total_loss"] if opt.best_metric == "val_loss" else val_metrics["psnr"]
            is_better = current_score < best_score if opt.best_metric == "val_loss" else current_score > best_score
            if is_better:
                best_score = current_score
                save_checkpoint(
                    save_dir / "best.pt",
                    epoch,
                    bs_feature_builder,
                    bs_allocator,
                    uplink,
                    optimizer,
                    scheduler,
                    history,
                    best_score,
                    opt,
                    extra_config,
                )
                print(f"[Best] {opt.best_metric} updated -> {best_score:.6f}")

        (save_dir / "history_cached.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Done] V3 staged cached patch-score training finished.")


if __name__ == "__main__":
    main()
