# -*- coding: utf-8 -*-
"""
evaluate_semantic_ofdma_cached_test_channel_only.py

Channel-only evaluation script for the channel-beta / channel-gain-aware branch.

六种测试分配模式:
  fixed                   : 固定 round-robin, 每个用户严格 M/users 个子载波
  learned                 : 原始 allocator hard argmax 分配, 可能数量不均衡
  learned_balanced        : allocator 决定子载波偏好, 但强制每个用户拿到均衡数量
  random / random_balanced: 随机均衡分配, 每个用户严格 M/users 个子载波
  channel_greedy          : 每个子载波分给该子载波信道增益最大的用户, 不保证公平
  channel_greedy_balanced : 按信道增益贪心, 但强制每个用户拿到均衡数量

额外输出:
  - PSNR / reconstruction loss
  - SSIM / LPIPS perceptual metrics
  - allocation counts
  - channel gain ratio: assigned_channel_gain / round_robin_channel_gain
  - channel-aware satisfaction
  - beta statistics, if current channel model returns beta

输出:
  - compare_batch_xxx.png
  - eval_summary.json
  - eval_batches.json
"""

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image, make_grid

from option import get_args

from dataloader_patch_scores import get_dataloader_with_cached_patch_scores
from models.bs_channel_state import BSChannelFeatureBuilder
from models.bs_subcarrier_allocator import BSSubcarrierAllocator
from models.semantic_ofdma_uplink_v2 import MultiUserSemanticOFDMAUplink


def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower()
    if v in ("yes", "true", "t", "1", "y", "on"):
        return True
    if v in ("no", "false", "f", "0", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v!r}")


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint_path", type=str, default="./checkpoints/channel_only_stage_d_gain/best.pt")
    parser.add_argument("--patch_scores_dir", type=str, default="./precomputed_patch_scores")
    parser.add_argument("--eval_split", type=str, default="val", choices=["val", "train"])
    parser.add_argument("--num_eval_batches", type=int, default=20)
    parser.add_argument("--num_save_batches", type=int, default=2)
    parser.add_argument("--save_max_pairs", type=int, default=8,
                        help="maximum number of GT/reconstruction pairs shown in each saved comparison image; set <=0 to save the full batch")
    parser.add_argument("--save_dir", type=str, default="./eval_results_channel_only")
    parser.add_argument("--eval_snr", "--snr", dest="eval_snr", type=float, default=None,
                        help="override SNR during evaluation; --snr is kept as a convenient alias")
    parser.add_argument("--compute_ssim", type=str2bool, default=True,
                        help="compute SSIM, higher is better")
    parser.add_argument("--compute_lpips", type=str2bool, default=True,
                        help="compute LPIPS, lower is better; requires `pip install lpips`")
    parser.add_argument("--lpips_net", type=str, default="alex", choices=["alex", "vgg", "squeeze"],
                        help="LPIPS backbone; alex is the common/default choice")
    parser.add_argument("--lpips_chunk_size", type=int, default=64,
                        help="number of images per LPIPS forward chunk")
    parser.add_argument("--ssim_window_size", type=int, default=11)
    parser.add_argument("--ssim_sigma", type=float, default=1.5)
    parser.add_argument("--eval_batch_size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--eval_alloc_mode",
        type=str,
        default="learned",
        choices=[
            "fixed",
            "learned",
            "learned_balanced",
            "random",
            "random_balanced",
            "channel_greedy",
            "channel_greedy_balanced",
        ],
        help=(
            "fixed: deterministic round-robin; "
            "learned: raw learned hard allocation; "
            "learned_balanced: learned subcarrier preference with balanced per-user counts; "
            "random/random_balanced: random balanced allocation with equal per-user counts; "
            "channel_greedy: assign each subcarrier to the user with the largest channel gain, without fairness quota; "
            "channel_greedy_balanced: greedy by channel gain with balanced per-user counts"
        ),
    )

    # 传统综合满意度
    parser.add_argument("--sat_psnr_floor", type=float, default=15.0)
    parser.add_argument("--sat_psnr_target", type=float, default=25.0)
    parser.add_argument("--sat_quality_weight", type=float, default=0.7)
    parser.add_argument("--sat_resource_weight", type=float, default=0.3)

    # channel-aware satisfaction
    parser.add_argument("--channel_sat_psnr_target", type=float, default=19.0)
    parser.add_argument("--channel_sat_psnr_scale", type=float, default=2.0)
    parser.add_argument("--channel_sat_gain_scale", type=float, default=0.10)

    # Channel-beta evaluation override.
    # ckpt means use the mode/range saved in checkpoint opt.
    parser.add_argument("--eval_channel_beta_mode", type=str, default="ckpt",
                        choices=["ckpt", "none", "random", "sorted"],
                        help="override channel_beta_mode during evaluation; ckpt uses checkpoint setting")
    parser.add_argument("--eval_channel_beta_min", type=float, default=-1.0,
                        help="override channel_beta_min during evaluation when > 0")
    parser.add_argument("--eval_channel_beta_max", type=float, default=-1.0,
                        help="override channel_beta_max during evaluation when > 0")

    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return extra


def namespace_from_dict(d: Dict) -> SimpleNamespace:
    return SimpleNamespace(**d)


def obj_to_dict(obj) -> Dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, SimpleNamespace):
        return vars(obj)
    if hasattr(obj, "__dict__"):
        return vars(obj)
    return {}


def merge_opt(fallback_opt, ckpt_opt_obj):
    merged = vars(fallback_opt).copy()
    merged.update(obj_to_dict(ckpt_opt_obj))
    return namespace_from_dict(merged)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(opt) -> torch.device:
    if len(getattr(opt, "gpu_ids", [])) > 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{opt.gpu_ids[0]}")
    return torch.device("cpu")


def ensure_eval_defaults(opt):
    defaults = {
        "train_bs_allocator": False,
        "train_ms_patch_encoder": False,
        "train_ms_symbol_head": False,
        "train_rx_decoder": False,
        "equalizer": "mmse",
        "ms_soft_prefix_tau": 0.25,
        "pin_memory": True,
        "num_workers": 4,
        "best_metric": "val_loss",
        "bs_channel_feature_mode": "normalized_plus_raw",
        "channel_forward_mode": "freq",
        "rx_use_reliability": True,
        "rx_decoder_res_blocks": 2,
        "rx_reliability_clip": 20.0,
        "prefetch_factor": 2,
    }
    for k, v in defaults.items():
        if not hasattr(opt, k):
            setattr(opt, k, v)
    return opt


def build_recon_loss(opt) -> nn.Module:
    loss_name = str(getattr(opt, "recon_loss", "mse")).lower()
    if loss_name == "mse":
        return nn.MSELoss(reduction="mean")
    if loss_name == "l1":
        return nn.L1Loss(reduction="mean")
    raise ValueError(f"Unsupported recon_loss: {loss_name}")


def denorm_to_01(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.5 + 0.5).clamp(0.0, 1.0)


def compute_psnr_from_minus1_1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_01 = denorm_to_01(pred)
    target_01 = denorm_to_01(target)
    mse = torch.mean((pred_01 - target_01) ** 2).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def compute_per_image_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_01 = denorm_to_01(pred)
    target_01 = denorm_to_01(target)
    mse = ((pred_01 - target_01) ** 2).mean(dim=(2, 3, 4)).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def _make_gaussian_kernel(window_size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * float(sigma) ** 2))
    g = g / g.sum().clamp_min(1e-12)
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_per_image_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """
    Compute SSIM for each image.
    Input tensors are expected to be [B,U,C,H,W] in [-1,1].
    Output shape is [B,U]. Higher is better.
    """
    B, U, C, H, W = pred.shape
    pred_01 = denorm_to_01(pred).reshape(B * U, C, H, W)
    target_01 = denorm_to_01(target).reshape(B * U, C, H, W)

    ws = int(window_size)
    ws = min(ws, H, W)
    if ws % 2 == 0:
        ws -= 1
    ws = max(ws, 3)

    kernel = _make_gaussian_kernel(ws, sigma, C, pred_01.device, pred_01.dtype)
    pad = ws // 2

    mu_x = F.conv2d(pred_01, kernel, padding=pad, groups=C)
    mu_y = F.conv2d(target_01, kernel, padding=pad, groups=C)

    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y

    sigma_x = F.conv2d(pred_01 * pred_01, kernel, padding=pad, groups=C) - mu_x_sq
    sigma_y = F.conv2d(target_01 * target_01, kernel, padding=pad, groups=C) - mu_y_sq
    sigma_xy = F.conv2d(pred_01 * target_01, kernel, padding=pad, groups=C) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x + sigma_y + c2)
    ssim_map = numerator / denominator.clamp_min(1e-12)
    return ssim_map.mean(dim=(1, 2, 3)).view(B, U).clamp(-1.0, 1.0)


def build_lpips_model(enabled: bool, net: str, device: torch.device):
    if not enabled:
        return None
    try:
        import lpips
    except ImportError as exc:
        raise ImportError(
            "LPIPS metric requires the `lpips` package. Install it with: pip install lpips "
            "or run this script with --compute_lpips false."
        ) from exc

    model = lpips.LPIPS(net=str(net)).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def compute_per_image_lpips(
    pred: torch.Tensor,
    target: torch.Tensor,
    lpips_model,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Compute LPIPS for each image.
    Input tensors are expected to be [B,U,C,H,W] in [-1,1].
    Output shape is [B,U]. Lower is better.
    """
    if lpips_model is None:
        raise ValueError("lpips_model is None")

    B, U, C, H, W = pred.shape
    pred_flat = pred.detach().clamp(-1.0, 1.0).reshape(B * U, C, H, W)
    target_flat = target.detach().clamp(-1.0, 1.0).reshape(B * U, C, H, W)

    # LPIPS expects 3-channel RGB. Repeat grayscale inputs if needed.
    if C == 1:
        pred_flat = pred_flat.repeat(1, 3, 1, 1)
        target_flat = target_flat.repeat(1, 3, 1, 1)
    elif C > 3:
        pred_flat = pred_flat[:, :3]
        target_flat = target_flat[:, :3]

    vals = []
    chunk = max(1, int(chunk_size))
    for start in range(0, pred_flat.shape[0], chunk):
        end = min(start + chunk, pred_flat.shape[0])
        vals.append(lpips_model(pred_flat[start:end], target_flat[start:end]).view(-1))
    return torch.cat(vals, dim=0).view(B, U)


def save_compare_images(
    imgs: torch.Tensor,
    rec_imgs: torch.Tensor,
    save_path: Path,
    nrow: int = 8,
    max_pairs: int = 8,
):
    B, U, C, H, W = imgs.shape
    gt = denorm_to_01(imgs.detach().cpu()).reshape(B * U, C, H, W)
    rec = denorm_to_01(rec_imgs.detach().cpu()).reshape(B * U, C, H, W)

    total_pairs = B * U
    if max_pairs is None or int(max_pairs) <= 0:
        num_pairs = total_pairs
    else:
        num_pairs = min(total_pairs, int(max_pairs))

    pairs = []
    for i in range(num_pairs):
        pairs.append(gt[i])
        pairs.append(rec[i])

    if not pairs:
        return 0

    pair_nrow = max(1, min(U, num_pairs))
    image_nrow = max(2, 2 * pair_nrow)
    image_nrow = min(image_nrow, max(2, 2 * num_pairs))

    pairs = torch.stack(pairs, dim=0)
    grid = make_grid(pairs, nrow=image_nrow, padding=2)
    save_image(grid, save_path)
    return num_pairs


def compute_jain_index(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    x = x.clamp_min(0.0)
    n = x.shape[dim]
    numerator = x.sum(dim=dim).pow(2)
    denominator = float(n) * x.pow(2).sum(dim=dim).clamp_min(eps)
    return (numerator / denominator).clamp(0.0, 1.0)


def count_alloc_per_user(assign_idx: torch.Tensor, users: int) -> torch.Tensor:
    counts = []
    assign_cpu = assign_idx.detach().cpu().long()
    for b in range(assign_cpu.shape[0]):
        c = torch.bincount(assign_cpu[b], minlength=users)
        counts.append(c)
    return torch.stack(counts, dim=0).float()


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


def build_hard_allocation_from_assign(assign_idx: torch.Tensor, users: int, mode_name: str) -> Dict[str, torch.Tensor]:
    """
    Build a hard allocation dictionary from assign_idx.
    assign_idx: [B,M], each entry is user index in [0, users).
    """
    if assign_idx.ndim != 2:
        raise ValueError(f"assign_idx must be [B,M], got {tuple(assign_idx.shape)}")

    device = assign_idx.device
    hard = F.one_hot(assign_idx.long(), num_classes=users).permute(0, 2, 1).float()
    logits = torch.where(hard > 0.5, torch.zeros_like(hard), torch.full_like(hard, -20.0))
    return {
        "alloc_logits": logits,
        "alloc_prob": hard,
        "alloc_soft_mask": hard,
        "soft_mask": hard,
        "alloc_mask": hard,
        "hard_mask": hard,
        "alloc_hard_mask": hard,
        "assign_idx": assign_idx.long(),
        "temperature": torch.tensor(0.0, device=device),
        "mode": mode_name,
    }


def build_random_balanced_allocation(batch_size: int, users: int, M: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """
    Random balanced baseline. Each sample gets an independent random assignment,
    while each user receives exactly floor/ceil(M/users) subcarriers.
    """
    base = M // users
    remainder = M % users
    user_ids = []
    for u in range(users):
        quota_u = base + (1 if u < remainder else 0)
        user_ids.extend([u] * quota_u)

    template = torch.tensor(user_ids, dtype=torch.long, device=device)
    assign_all = []
    for _ in range(batch_size):
        perm = torch.randperm(M, device=device)
        assign_all.append(template[perm])
    assign_idx = torch.stack(assign_all, dim=0)
    return build_hard_allocation_from_assign(assign_idx, users=users, mode_name="random_balanced")


def build_channel_greedy_allocation(channel_gain: torch.Tensor, users: int) -> Dict[str, torch.Tensor]:
    """
    Unconstrained channel-greedy baseline. Each subcarrier is assigned to the user
    with the largest instantaneous channel gain on that subcarrier. This can be
    unfair and can allocate zero subcarriers to weak users.
    """
    if channel_gain.ndim != 3:
        raise ValueError(f"channel_gain must be [B,U,M], got {tuple(channel_gain.shape)}")
    assign_idx = torch.argmax(channel_gain.detach(), dim=1).long()
    return build_hard_allocation_from_assign(assign_idx, users=users, mode_name="channel_greedy")


def build_channel_greedy_balanced_allocation(channel_gain: torch.Tensor, users: int) -> Dict[str, torch.Tensor]:
    """
    Balanced channel-greedy baseline. It uses channel_gain as the score, but forces
    every user to receive floor/ceil(M/users) subcarriers.
    """
    if channel_gain.ndim != 3:
        raise ValueError(f"channel_gain must be [B,U,M], got {tuple(channel_gain.shape)}")
    assign_idx, _hard_mask = balanced_assignment_from_scores(channel_gain.detach())
    return build_hard_allocation_from_assign(assign_idx, users=users, mode_name="channel_greedy_balanced")


def balanced_assignment_from_scores(scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    根据 allocator score/logit 做 balanced hard allocation。
    输入 scores: [B,U,M]
    输出 assign_idx: [B,M], hard_mask: [B,U,M]
    M=256, U=4 时，每个用户严格拿 64 个。
    """
    if scores.ndim != 3:
        raise ValueError(f"scores must be [B,U,M], got {tuple(scores.shape)}")

    B, U, M = scores.shape
    device = scores.device

    base = M // U
    remainder = M % U
    quota = torch.full((U,), base, dtype=torch.long, device=device)
    if remainder > 0:
        quota[:remainder] += 1

    assign_all = []
    for b in range(B):
        scores_b = scores[b].detach()
        assigned = torch.full((M,), -1, dtype=torch.long, device=device)
        counts = torch.zeros(U, dtype=torch.long, device=device)

        flat_scores = scores_b.reshape(-1)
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

        if (assigned < 0).any():
            remaining_ms = torch.nonzero(assigned < 0, as_tuple=False).flatten().tolist()
            for m in remaining_ms:
                candidate_users = torch.nonzero(counts < quota, as_tuple=False).flatten()
                if candidate_users.numel() == 0:
                    candidate_users = torch.arange(U, device=device)
                best_local = torch.argmax(scores_b[candidate_users, m])
                u = int(candidate_users[best_local].item())
                assigned[m] = u
                counts[u] += 1

        assign_all.append(assigned)

    assign_idx = torch.stack(assign_all, dim=0)
    hard_mask = F.one_hot(assign_idx, num_classes=U).permute(0, 2, 1).float()
    return assign_idx, hard_mask


def apply_balanced_eval_allocation(alloc_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    eval/test 阶段 learned_balanced allocation。
    使用 allocator 的 alloc_logits 或 alloc_prob 决定谁更适合哪个子载波，
    但强制每个用户拿到 M/users 个子载波。
    """
    if "alloc_logits" in alloc_dict and alloc_dict["alloc_logits"] is not None:
        scores = alloc_dict["alloc_logits"]
    elif "alloc_prob" in alloc_dict and alloc_dict["alloc_prob"] is not None:
        scores = torch.log(alloc_dict["alloc_prob"].clamp_min(1e-12))
    else:
        raise KeyError("alloc_dict must contain alloc_logits or alloc_prob for learned_balanced mode.")

    assign_idx, hard_mask = balanced_assignment_from_scores(scores)
    new_alloc = dict(alloc_dict)

    new_alloc["raw_assign_idx"] = alloc_dict.get("assign_idx", None)
    new_alloc["raw_hard_mask"] = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask", None))

    new_alloc["assign_idx"] = assign_idx
    new_alloc["hard_mask"] = hard_mask
    new_alloc["alloc_hard_mask"] = hard_mask
    new_alloc["alloc_mask"] = hard_mask

    # 保留 allocator 概率作为 soft mask, 兼容 soft-prefix / reliability 逻辑。
    # 若想测试完全硬 balanced, 可改成 hard_mask。
    if "alloc_prob" in alloc_dict and alloc_dict["alloc_prob"] is not None:
        new_alloc["alloc_soft_mask"] = alloc_dict["alloc_prob"]
        new_alloc["soft_mask"] = alloc_dict["alloc_prob"]
    else:
        new_alloc["alloc_soft_mask"] = hard_mask
        new_alloc["soft_mask"] = hard_mask

    new_alloc["balanced_eval_alloc"] = torch.tensor(1.0, device=hard_mask.device)
    return new_alloc


def call_bs_allocator_compat(bs_allocator, patch_scores, channel_feat, hard: bool = True) -> Dict[str, torch.Tensor]:
    try:
        return bs_allocator(patch_scores=patch_scores, channel_feat=channel_feat, hard=hard)
    except TypeError:
        return bs_allocator(patch_scores, channel_feat, hard=hard)


def call_uplink_compat(uplink, imgs, patch_scores, alloc_dict, snr_db, channel_taps, equalizer, soft_prefix_tau):
    hard_mask = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask"))
    soft_mask = alloc_dict.get("alloc_soft_mask", alloc_dict.get("alloc_prob", alloc_dict.get("soft_mask")))

    try:
        return uplink(
            imgs=imgs,
            patch_scores=patch_scores,
            alloc_hard_mask=hard_mask,
            alloc_soft_mask=soft_mask,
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
            alloc_mask=alloc_dict.get("alloc_mask", hard_mask),
            assign_idx=alloc_dict["assign_idx"],
            snr_db=snr_db,
            channel_taps=channel_taps,
            equalizer=equalizer,
            soft_prefix_tau=soft_prefix_tau,
        )


def get_cached_loaders_compat(opt, extra, device):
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
        return get_dataloader_with_cached_patch_scores(**kwargs, prefetch_factor=getattr(opt, "prefetch_factor", 2))
    except TypeError:
        return get_dataloader_with_cached_patch_scores(**kwargs)


def compute_user_satisfaction_metrics(
    psnr_each: torch.Tensor,
    alloc_counts: torch.Tensor,
    total_subcarriers: int,
    psnr_floor: float = 15.0,
    psnr_target: float = 25.0,
    quality_weight: float = 0.7,
    resource_weight: float = 0.3,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    if psnr_each.ndim != 2:
        raise ValueError(f"psnr_each should have shape [B,U], got {tuple(psnr_each.shape)}")
    if alloc_counts.shape != psnr_each.shape:
        raise ValueError(f"alloc_counts shape {tuple(alloc_counts.shape)} != psnr_each {tuple(psnr_each.shape)}")
    if psnr_target <= psnr_floor:
        raise ValueError("sat_psnr_target must be larger than sat_psnr_floor")

    _B, U = psnr_each.shape
    fair_share = float(total_subcarriers) / float(U)

    q_weight = float(quality_weight)
    r_weight = float(resource_weight)
    weight_sum = max(q_weight + r_weight, eps)
    q_weight = q_weight / weight_sum
    r_weight = r_weight / weight_sum

    quality_sat = ((psnr_each - psnr_floor) / (psnr_target - psnr_floor)).clamp(0.0, 1.0)
    resource_sat = (alloc_counts / max(fair_share, eps)).clamp(0.0, 1.0)
    user_sat = q_weight * quality_sat + r_weight * resource_sat
    sat_jain = compute_jain_index(user_sat, dim=1, eps=eps)
    sat_mean_per_sample = user_sat.mean(dim=1)
    composite_sat = sat_mean_per_sample * sat_jain

    return {
        "quality_sat": quality_sat,
        "resource_sat": resource_sat,
        "user_sat": user_sat,
        "sat_jain": sat_jain,
        "sat_mean_per_sample": sat_mean_per_sample,
        "composite_sat": composite_sat,
    }


def allocation_channel_gain_metrics(alloc_dict, channel_gain: torch.Tensor, users: int) -> Dict[str, torch.Tensor]:
    hard = alloc_dict.get("hard_mask", alloc_dict.get("alloc_hard_mask"))
    if hard is None:
        raise KeyError("alloc_dict must contain hard_mask or alloc_hard_mask")
    if channel_gain.ndim != 3:
        raise ValueError(f"channel_gain should be [B,U,M], got {tuple(channel_gain.shape)}")

    B, U, M = channel_gain.shape
    if U != users:
        raise ValueError(f"users mismatch: users={users}, channel_gain U={U}")
    if hard.shape[:3] != channel_gain.shape:
        raise ValueError(f"hard mask shape {tuple(hard.shape)} does not match channel_gain {tuple(channel_gain.shape)}")

    hard = hard.float()
    counts = hard.sum(dim=-1).clamp_min(1.0)
    assigned_gain = (hard * channel_gain).sum(dim=-1) / counts

    rr_assign = torch.arange(M, device=channel_gain.device).view(1, M) % U
    rr_mask = F.one_hot(rr_assign.expand(B, M), num_classes=U).permute(0, 2, 1).float()
    rr_counts = rr_mask.sum(dim=-1).clamp_min(1.0)
    rr_gain = (rr_mask * channel_gain).sum(dim=-1) / rr_counts

    gain_ratio = assigned_gain / rr_gain.clamp_min(1e-12)
    return {"assigned_gain": assigned_gain, "round_robin_gain": rr_gain, "gain_ratio": gain_ratio}


def compute_channel_aware_satisfaction_metrics(
    psnr_each: torch.Tensor,
    alloc_dict,
    channel_gain: torch.Tensor,
    users: int,
    psnr_target: float = 19.0,
    psnr_scale: float = 2.0,
    resource_gain_scale: float = 0.10,
) -> Dict[str, torch.Tensor]:
    psnr_scale = max(1e-6, float(psnr_scale))
    resource_gain_scale = max(1e-6, float(resource_gain_scale))

    gain = allocation_channel_gain_metrics(alloc_dict=alloc_dict, channel_gain=channel_gain, users=users)
    quality_sat = torch.sigmoid((psnr_each - float(psnr_target)) / psnr_scale)
    gain_ratio = gain["gain_ratio"]
    channel_resource_sat = torch.sigmoid((gain_ratio - 1.0) / resource_gain_scale)
    channel_user_sat = torch.sqrt((quality_sat * channel_resource_sat).clamp_min(0.0))
    channel_jain = compute_jain_index(channel_user_sat, dim=1)
    channel_mean_per_sample = channel_user_sat.mean(dim=1)
    channel_composite = channel_mean_per_sample * channel_jain

    return {
        "channel_quality_sat": quality_sat,
        "channel_resource_sat": channel_resource_sat,
        "channel_user_sat": channel_user_sat,
        "channel_jain": channel_jain,
        "channel_mean_per_sample": channel_mean_per_sample,
        "channel_composite": channel_composite,
        "gain_ratio": gain_ratio,
        "assigned_gain": gain["assigned_gain"],
        "round_robin_gain": gain["round_robin_gain"],
    }


def load_checkpoint_models(checkpoint_path: Path, opt, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)

    bs_feature_builder = BSChannelFeatureBuilder(opt, device=device)
    bs_allocator = BSSubcarrierAllocator(opt).to(device)
    uplink = MultiUserSemanticOFDMAUplink(opt, device=device)

    if "bs_feature_builder" in ckpt:
        bs_feature_builder.load_state_dict(ckpt["bs_feature_builder"], strict=False)
    if "bs_allocator" not in ckpt:
        raise KeyError("checkpoint 里缺少 'bs_allocator'")

    bs_allocator.load_state_dict(ckpt["bs_allocator"], strict=True)
    uplink.load_state_dict(ckpt["uplink"], strict=True)

    bs_feature_builder.eval()
    bs_allocator.eval()
    uplink.eval()

    for module in [bs_feature_builder, bs_allocator, uplink]:
        for p in module.parameters():
            p.requires_grad = False

    return ckpt, bs_feature_builder, bs_allocator, uplink


@torch.no_grad()
def build_eval_allocation(eval_alloc_mode, B, U, M, patch_scores, channel_gain, bs_feature_builder, bs_allocator, device):
    eval_alloc_mode = str(eval_alloc_mode).lower()

    if eval_alloc_mode == "fixed":
        return build_fixed_allocation(batch_size=B, users=U, M=M, device=device)

    if eval_alloc_mode in ("random", "random_balanced"):
        return build_random_balanced_allocation(batch_size=B, users=U, M=M, device=device)

    if eval_alloc_mode == "channel_greedy":
        return build_channel_greedy_allocation(channel_gain=channel_gain, users=U)

    if eval_alloc_mode == "channel_greedy_balanced":
        return build_channel_greedy_balanced_allocation(channel_gain=channel_gain, users=U)

    if eval_alloc_mode in ("learned", "learned_balanced"):
        channel_feat = bs_feature_builder._build_feature(channel_gain)
        alloc_dict = call_bs_allocator_compat(
            bs_allocator=bs_allocator,
            patch_scores=patch_scores,
            channel_feat=channel_feat,
            hard=True,
        )
        if eval_alloc_mode == "learned_balanced":
            alloc_dict = apply_balanced_eval_allocation(alloc_dict)
        return alloc_dict

    raise ValueError(f"Unsupported eval_alloc_mode: {eval_alloc_mode}")


@torch.no_grad()
def evaluate(
    loader,
    bs_feature_builder,
    bs_allocator,
    uplink,
    recon_criterion,
    opt,
    device,
    save_dir: Path,
    num_eval_batches: int,
    num_save_batches: int,
    save_max_pairs: int,
    eval_alloc_mode: str,
    sat_cfg: Dict,
    channel_sat_cfg: Dict,
    lpips_model=None,
    compute_ssim: bool = True,
    compute_lpips: bool = True,
    ssim_window_size: int = 11,
    ssim_sigma: float = 1.5,
    lpips_chunk_size: int = 64,
):
    total_recon = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    total_images = 0

    per_user_ssim_sum = None
    per_user_lpips_sum = None

    alloc_count_sum = None
    alloc_count_num = 0
    per_user_psnr_sum = None

    sat_quality_sum = sat_resource_sum = sat_user_sum = 0.0
    sat_jain_sum = sat_composite_sum = 0.0
    sat_sample_count = 0
    sat_user_count = 0
    sat_quality_per_user_sum = sat_resource_per_user_sum = sat_user_per_user_sum = None

    ch_quality_sum = ch_resource_sum = ch_user_sum = 0.0
    ch_jain_sum = ch_composite_sum = 0.0
    ch_gain_ratio_sum = ch_assigned_gain_sum = ch_rr_gain_sum = 0.0
    ch_quality_per_user_sum = ch_resource_per_user_sum = ch_user_per_user_sum = None
    ch_gain_ratio_per_user_sum = ch_assigned_gain_per_user_sum = ch_rr_gain_per_user_sum = None

    beta_sum = None
    beta_num = 0
    channel_gain_sum = None
    channel_gain_num = 0

    per_batch_records: List[Dict] = []
    max_batches = len(loader) if num_eval_batches <= 0 else min(len(loader), num_eval_batches)
    eval_alloc_mode = str(eval_alloc_mode).lower()

    for step, batch in enumerate(loader, start=1):
        if num_eval_batches > 0 and step > num_eval_batches:
            break

        imgs, _labels, patch_scores = batch
        imgs = imgs.to(device, non_blocking=True)
        patch_scores = patch_scores.to(device, non_blocking=True).float()

        B, U = imgs.shape[:2]
        M = int(opt.M)

        channel_state = uplink.sample_shared_channel_state(B)
        channel_gain = channel_state["channel_gain"]

        if isinstance(channel_state, dict) and "beta" in channel_state:
            beta_cpu = channel_state["beta"].detach().float().cpu()
            beta_sum = beta_cpu.sum(dim=0) if beta_sum is None else beta_sum + beta_cpu.sum(dim=0)
            beta_num += beta_cpu.shape[0]

        gain_cpu = channel_gain.detach().float().cpu().mean(dim=-1)
        channel_gain_sum = gain_cpu.sum(dim=0) if channel_gain_sum is None else channel_gain_sum + gain_cpu.sum(dim=0)
        channel_gain_num += gain_cpu.shape[0]

        alloc_dict = build_eval_allocation(
            eval_alloc_mode=eval_alloc_mode,
            B=B,
            U=U,
            M=M,
            patch_scores=patch_scores,
            channel_gain=channel_gain,
            bs_feature_builder=bs_feature_builder,
            bs_allocator=bs_allocator,
            device=device,
        )

        uplink_out = call_uplink_compat(
            uplink=uplink,
            imgs=imgs,
            patch_scores=patch_scores,
            alloc_dict=alloc_dict,
            snr_db=float(opt.snr),
            channel_taps=channel_state["taps"],
            equalizer=str(opt.equalizer),
            soft_prefix_tau=float(getattr(opt, "ms_soft_prefix_tau", 0.25)),
        )
        rec_imgs = uplink_out["rec_imgs"]

        recon_loss = recon_criterion(rec_imgs, imgs)
        psnr_batch = compute_psnr_from_minus1_1(rec_imgs, imgs)
        psnr_each = compute_per_image_psnr(rec_imgs, imgs)

        ssim_each = None
        lpips_each = None
        if compute_ssim:
            ssim_each = compute_per_image_ssim(
                rec_imgs,
                imgs,
                window_size=int(ssim_window_size),
                sigma=float(ssim_sigma),
            )
        if compute_lpips:
            lpips_each = compute_per_image_lpips(
                rec_imgs,
                imgs,
                lpips_model=lpips_model,
                chunk_size=int(lpips_chunk_size),
            )

        num_imgs = B * U
        total_recon += float(recon_loss.detach().cpu()) * num_imgs
        total_psnr += float(psnr_batch.detach().cpu()) * num_imgs
        if ssim_each is not None:
            total_ssim += float(ssim_each.mean().detach().cpu()) * num_imgs
        if lpips_each is not None:
            total_lpips += float(lpips_each.mean().detach().cpu()) * num_imgs
        total_images += num_imgs

        counts = count_alloc_per_user(alloc_dict["assign_idx"], users=U)
        alloc_count_sum = counts.sum(dim=0) if alloc_count_sum is None else alloc_count_sum + counts.sum(dim=0)
        alloc_count_num += counts.shape[0]

        psnr_each_cpu = psnr_each.detach().cpu()
        ssim_each_cpu = ssim_each.detach().cpu() if ssim_each is not None else None
        lpips_each_cpu = lpips_each.detach().cpu() if lpips_each is not None else None
        sat = compute_user_satisfaction_metrics(
            psnr_each=psnr_each_cpu,
            alloc_counts=counts,
            total_subcarriers=M,
            psnr_floor=float(sat_cfg["psnr_floor"]),
            psnr_target=float(sat_cfg["psnr_target"]),
            quality_weight=float(sat_cfg["quality_weight"]),
            resource_weight=float(sat_cfg["resource_weight"]),
        )

        ch_sat = compute_channel_aware_satisfaction_metrics(
            psnr_each=psnr_each,
            alloc_dict=alloc_dict,
            channel_gain=channel_gain,
            users=U,
            psnr_target=float(channel_sat_cfg["psnr_target"]),
            psnr_scale=float(channel_sat_cfg["psnr_scale"]),
            resource_gain_scale=float(channel_sat_cfg["resource_gain_scale"]),
        )
        ch_sat_cpu = {k: v.detach().cpu() for k, v in ch_sat.items()}

        if per_user_psnr_sum is None:
            per_user_psnr_sum = psnr_each_cpu.sum(dim=0)
            if ssim_each_cpu is not None:
                per_user_ssim_sum = ssim_each_cpu.sum(dim=0)
            if lpips_each_cpu is not None:
                per_user_lpips_sum = lpips_each_cpu.sum(dim=0)
            sat_quality_per_user_sum = sat["quality_sat"].sum(dim=0)
            sat_resource_per_user_sum = sat["resource_sat"].sum(dim=0)
            sat_user_per_user_sum = sat["user_sat"].sum(dim=0)
            ch_quality_per_user_sum = ch_sat_cpu["channel_quality_sat"].sum(dim=0)
            ch_resource_per_user_sum = ch_sat_cpu["channel_resource_sat"].sum(dim=0)
            ch_user_per_user_sum = ch_sat_cpu["channel_user_sat"].sum(dim=0)
            ch_gain_ratio_per_user_sum = ch_sat_cpu["gain_ratio"].sum(dim=0)
            ch_assigned_gain_per_user_sum = ch_sat_cpu["assigned_gain"].sum(dim=0)
            ch_rr_gain_per_user_sum = ch_sat_cpu["round_robin_gain"].sum(dim=0)
        else:
            per_user_psnr_sum += psnr_each_cpu.sum(dim=0)
            if ssim_each_cpu is not None:
                per_user_ssim_sum += ssim_each_cpu.sum(dim=0)
            if lpips_each_cpu is not None:
                per_user_lpips_sum += lpips_each_cpu.sum(dim=0)
            sat_quality_per_user_sum += sat["quality_sat"].sum(dim=0)
            sat_resource_per_user_sum += sat["resource_sat"].sum(dim=0)
            sat_user_per_user_sum += sat["user_sat"].sum(dim=0)
            ch_quality_per_user_sum += ch_sat_cpu["channel_quality_sat"].sum(dim=0)
            ch_resource_per_user_sum += ch_sat_cpu["channel_resource_sat"].sum(dim=0)
            ch_user_per_user_sum += ch_sat_cpu["channel_user_sat"].sum(dim=0)
            ch_gain_ratio_per_user_sum += ch_sat_cpu["gain_ratio"].sum(dim=0)
            ch_assigned_gain_per_user_sum += ch_sat_cpu["assigned_gain"].sum(dim=0)
            ch_rr_gain_per_user_sum += ch_sat_cpu["round_robin_gain"].sum(dim=0)

        sat_quality_sum += float(sat["quality_sat"].sum().item())
        sat_resource_sum += float(sat["resource_sat"].sum().item())
        sat_user_sum += float(sat["user_sat"].sum().item())
        sat_jain_sum += float(sat["sat_jain"].sum().item())
        sat_composite_sum += float(sat["composite_sat"].sum().item())

        ch_quality_sum += float(ch_sat_cpu["channel_quality_sat"].sum().item())
        ch_resource_sum += float(ch_sat_cpu["channel_resource_sat"].sum().item())
        ch_user_sum += float(ch_sat_cpu["channel_user_sat"].sum().item())
        ch_jain_sum += float(ch_sat_cpu["channel_jain"].sum().item())
        ch_composite_sum += float(ch_sat_cpu["channel_composite"].sum().item())
        ch_gain_ratio_sum += float(ch_sat_cpu["gain_ratio"].sum().item())
        ch_assigned_gain_sum += float(ch_sat_cpu["assigned_gain"].sum().item())
        ch_rr_gain_sum += float(ch_sat_cpu["round_robin_gain"].sum().item())

        sat_sample_count += B
        sat_user_count += B * U

        record = {
            "step": step,
            "eval_alloc_mode": eval_alloc_mode,
            "recon_loss": float(recon_loss.detach().cpu()),
            "psnr": float(psnr_batch.detach().cpu()),
            "psnr_each_mean": float(psnr_each.mean().detach().cpu()),
            "psnr_per_user": psnr_each_cpu.mean(dim=0).tolist(),
            "ssim": float(ssim_each_cpu.mean().item()) if ssim_each_cpu is not None else None,
            "ssim_per_user": ssim_each_cpu.mean(dim=0).tolist() if ssim_each_cpu is not None else None,
            "lpips": float(lpips_each_cpu.mean().item()) if lpips_each_cpu is not None else None,
            "lpips_per_user": lpips_each_cpu.mean(dim=0).tolist() if lpips_each_cpu is not None else None,
            "alloc_counts_mean": counts.mean(dim=0).tolist(),
            "quality_satisfaction_mean": float(sat["quality_sat"].mean().item()),
            "resource_satisfaction_mean": float(sat["resource_sat"].mean().item()),
            "user_satisfaction_mean": float(sat["user_sat"].mean().item()),
            "user_satisfaction_per_user": sat["user_sat"].mean(dim=0).tolist(),
            "satisfaction_jain": float(sat["sat_jain"].mean().item()),
            "composite_satisfaction": float(sat["composite_sat"].mean().item()),
            "channel_quality_satisfaction_mean": float(ch_sat_cpu["channel_quality_sat"].mean().item()),
            "channel_resource_satisfaction_mean": float(ch_sat_cpu["channel_resource_sat"].mean().item()),
            "channel_user_satisfaction_mean": float(ch_sat_cpu["channel_user_sat"].mean().item()),
            "channel_satisfaction_jain": float(ch_sat_cpu["channel_jain"].mean().item()),
            "channel_composite_satisfaction": float(ch_sat_cpu["channel_composite"].mean().item()),
            "channel_gain_ratio": float(ch_sat_cpu["gain_ratio"].mean().item()),
            "assigned_channel_gain": float(ch_sat_cpu["assigned_gain"].mean().item()),
            "round_robin_channel_gain": float(ch_sat_cpu["round_robin_gain"].mean().item()),
            "beta_per_user": (
                channel_state["beta"].detach().float().cpu().mean(dim=0).tolist()
                if isinstance(channel_state, dict) and "beta" in channel_state else None
            ),
            "channel_gain_per_user": channel_gain.detach().float().cpu().mean(dim=(0, 2)).tolist(),
            "channel_gain_ratio_per_user": ch_sat_cpu["gain_ratio"].mean(dim=0).tolist(),
            "assigned_channel_gain_per_user": ch_sat_cpu["assigned_gain"].mean(dim=0).tolist(),
            "round_robin_channel_gain_per_user": ch_sat_cpu["round_robin_gain"].mean(dim=0).tolist(),
        }
        per_batch_records.append(record)

        if step <= num_save_batches:
            save_path = save_dir / f"compare_batch_{step:03d}.png"
            shown_pairs = save_compare_images(
                imgs,
                rec_imgs,
                save_path=save_path,
                nrow=2 * U,
                max_pairs=save_max_pairs,
            )
            print(f"[Saved image] {save_path} (pairs_shown={shown_pairs})")

        if step % 10 == 0 or step == max_batches:
            print(
                f"[Eval][{step:04d}/{max_batches:04d}] "
                f"recon={float(recon_loss.detach().cpu()):.4f} "
                f"psnr={float(psnr_batch.detach().cpu()):.2f}dB "
                f"ssim={(float(ssim_each_cpu.mean().item()) if ssim_each_cpu is not None else float('nan')):.4f} "
                f"lpips={(float(lpips_each_cpu.mean().item()) if lpips_each_cpu is not None else float('nan')):.4f} "
                f"sat={float(sat['composite_sat'].mean().item()):.3f} "
                f"ch_sat={float(ch_sat_cpu['channel_composite'].mean().item()):.3f} "
                f"gain_ratio={float(ch_sat_cpu['gain_ratio'].mean().item()):.3f} "
                f"alloc_mode={eval_alloc_mode} "
                f"alloc_mean={counts.mean(dim=0).tolist()}"
            )

    avg_recon = total_recon / max(1, total_images)
    avg_psnr = total_psnr / max(1, total_images)
    avg_ssim = total_ssim / max(1, total_images) if compute_ssim else None
    avg_lpips = total_lpips / max(1, total_images) if compute_lpips else None
    avg_alloc_counts = (alloc_count_sum / max(1, alloc_count_num)).tolist() if alloc_count_sum is not None else None

    denom_samples = max(1, sat_sample_count)
    denom_users = max(1, sat_user_count)

    summary = {
        "num_eval_batches": max_batches,
        "num_images": total_images,
        "avg_recon_loss": avg_recon,
        "avg_psnr": avg_psnr,
        "avg_ssim": avg_ssim,
        "avg_lpips": avg_lpips,
        "avg_alloc_counts_per_user": avg_alloc_counts,
        "M": int(opt.M),
        "S": int(opt.S),
        "users": int(opt.users),
        "snr": float(opt.snr),
        "equalizer": str(opt.equalizer),
        "ms_q_patch": int(opt.ms_q_patch),
        "eval_alloc_mode": eval_alloc_mode,
        "channel_beta_mode": str(getattr(opt, "channel_beta_mode", "unknown")),
        "channel_beta_min": float(getattr(opt, "channel_beta_min", 1.0)),
        "channel_beta_max": float(getattr(opt, "channel_beta_max", 1.0)),
        "avg_beta_per_user": (beta_sum / max(1, beta_num)).tolist() if beta_sum is not None else None,
        "avg_channel_gain_per_user": (channel_gain_sum / max(1, channel_gain_num)).tolist() if channel_gain_sum is not None else None,
        "satisfaction_config": {
            "psnr_floor": float(sat_cfg["psnr_floor"]),
            "psnr_target": float(sat_cfg["psnr_target"]),
            "quality_weight": float(sat_cfg["quality_weight"]),
            "resource_weight": float(sat_cfg["resource_weight"]),
            "formula": "quality_sat=clip((psnr-psnr_floor)/(psnr_target-psnr_floor),0,1); resource_sat=clip(alloc_count/(M/users),0,1); user_sat=wq*quality_sat+wr*resource_sat; composite=mean_user_sat_per_sample*Jain(user_sat_per_user)",
        },
        "avg_psnr_per_user": (per_user_psnr_sum / denom_samples).tolist() if per_user_psnr_sum is not None else None,
        "avg_ssim_per_user": (per_user_ssim_sum / denom_samples).tolist() if per_user_ssim_sum is not None else None,
        "avg_lpips_per_user": (per_user_lpips_sum / denom_samples).tolist() if per_user_lpips_sum is not None else None,
        "avg_quality_satisfaction": sat_quality_sum / denom_users,
        "avg_resource_satisfaction": sat_resource_sum / denom_users,
        "avg_user_satisfaction": sat_user_sum / denom_users,
        "avg_quality_satisfaction_per_user": (sat_quality_per_user_sum / denom_samples).tolist() if sat_quality_per_user_sum is not None else None,
        "avg_resource_satisfaction_per_user": (sat_resource_per_user_sum / denom_samples).tolist() if sat_resource_per_user_sum is not None else None,
        "avg_user_satisfaction_per_user": (sat_user_per_user_sum / denom_samples).tolist() if sat_user_per_user_sum is not None else None,
        "avg_satisfaction_jain": sat_jain_sum / denom_samples,
        "avg_composite_satisfaction": sat_composite_sum / denom_samples,
        "channel_aware_satisfaction_config": {
            "psnr_target": float(channel_sat_cfg["psnr_target"]),
            "psnr_scale": float(channel_sat_cfg["psnr_scale"]),
            "resource_gain_scale": float(channel_sat_cfg["resource_gain_scale"]),
            "formula": "quality_sat=sigmoid((psnr-psnr_target)/psnr_scale); gain_ratio=assigned_channel_gain/round_robin_channel_gain; channel_resource_sat=sigmoid((gain_ratio-1)/resource_gain_scale); channel_user_sat=sqrt(quality_sat*channel_resource_sat); channel_composite=mean(channel_user_sat_per_sample)*Jain(channel_user_sat_per_user)",
        },
        "avg_channel_quality_satisfaction": ch_quality_sum / denom_users,
        "avg_channel_resource_satisfaction": ch_resource_sum / denom_users,
        "avg_channel_user_satisfaction": ch_user_sum / denom_users,
        "avg_channel_satisfaction_jain": ch_jain_sum / denom_samples,
        "avg_channel_composite_satisfaction": ch_composite_sum / denom_samples,
        "avg_channel_gain_ratio": ch_gain_ratio_sum / denom_users,
        "avg_assigned_channel_gain": ch_assigned_gain_sum / denom_users,
        "avg_round_robin_channel_gain": ch_rr_gain_sum / denom_users,
        "avg_channel_quality_satisfaction_per_user": (ch_quality_per_user_sum / denom_samples).tolist() if ch_quality_per_user_sum is not None else None,
        "avg_channel_resource_satisfaction_per_user": (ch_resource_per_user_sum / denom_samples).tolist() if ch_resource_per_user_sum is not None else None,
        "avg_channel_user_satisfaction_per_user": (ch_user_per_user_sum / denom_samples).tolist() if ch_user_per_user_sum is not None else None,
        "avg_channel_gain_ratio_per_user": (ch_gain_ratio_per_user_sum / denom_samples).tolist() if ch_gain_ratio_per_user_sum is not None else None,
        "avg_assigned_channel_gain_per_user": (ch_assigned_gain_per_user_sum / denom_samples).tolist() if ch_assigned_gain_per_user_sum is not None else None,
        "avg_round_robin_channel_gain_per_user": (ch_rr_gain_per_user_sum / denom_samples).tolist() if ch_rr_gain_per_user_sum is not None else None,
    }

    return summary, per_batch_records


def main():
    extra = parse_extra_args()
    fallback_opt = get_args()

    checkpoint_path = Path(extra.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    raw_ckpt = torch.load(checkpoint_path, map_location="cpu")
    opt = merge_opt(fallback_opt, raw_ckpt.get("opt", {}))
    opt = ensure_eval_defaults(opt)

    # Important: checkpoint opt is merged after command-line opt, so re-apply
    # eval-time overrides here. Otherwise --snr can be overwritten by ckpt opt.
    if extra.eval_snr is not None:
        opt.snr = float(extra.eval_snr)

    if extra.eval_batch_size > 0:
        opt.batch_size = int(extra.eval_batch_size)

    if str(extra.eval_channel_beta_mode).lower() != "ckpt":
        opt.channel_beta_mode = str(extra.eval_channel_beta_mode).lower()
    if float(extra.eval_channel_beta_min) > 0:
        opt.channel_beta_min = float(extra.eval_channel_beta_min)
    if float(extra.eval_channel_beta_max) > 0:
        opt.channel_beta_max = float(extra.eval_channel_beta_max)

    sat_cfg = {
        "psnr_floor": float(extra.sat_psnr_floor),
        "psnr_target": float(extra.sat_psnr_target),
        "quality_weight": float(extra.sat_quality_weight),
        "resource_weight": float(extra.sat_resource_weight),
    }
    channel_sat_cfg = {
        "psnr_target": float(extra.channel_sat_psnr_target),
        "psnr_scale": float(extra.channel_sat_psnr_scale),
        "resource_gain_scale": float(extra.channel_sat_gain_scale),
    }

    set_seed(int(extra.seed))
    device = get_device(opt)
    lpips_model = build_lpips_model(
        enabled=bool(extra.compute_lpips),
        net=str(extra.lpips_net),
        device=device,
    )

    ckpt_stage = (
        raw_ckpt.get("extra_config", {}).get("train_stage", None)
        or obj_to_dict(raw_ckpt.get("opt", {})).get("train_stage", None)
        or getattr(opt, "train_stage", "unknown")
    )

    print(f"[Device] {device}")
    print(f"[Checkpoint] {checkpoint_path}")
    print(f"[Eval split] {extra.eval_split}")
    print(f"[Config] users={opt.users}, M={opt.M}, S={opt.S}, batch_size={opt.batch_size}, snr={opt.snr}")
    print(
        f"[Channel beta] mode={getattr(opt, 'channel_beta_mode', 'unknown')}, "
        f"min={getattr(opt, 'channel_beta_min', 'unknown')}, "
        f"max={getattr(opt, 'channel_beta_max', 'unknown')}"
    )
    print(f"[Checkpoint stage] {ckpt_stage}")
    print(f"[Eval allocation mode] requested={extra.eval_alloc_mode}")
    print(f"[Metrics] SSIM={bool(extra.compute_ssim)}, LPIPS={bool(extra.compute_lpips)} net={extra.lpips_net}")
    print(f"[Save compare images] num_save_batches={int(extra.num_save_batches)}, save_max_pairs={int(extra.save_max_pairs)}")

    save_dir = Path(extra.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    _ckpt, bs_feature_builder, bs_allocator, uplink = load_checkpoint_models(
        checkpoint_path=checkpoint_path,
        opt=opt,
        device=device,
    )
    recon_criterion = build_recon_loss(opt)

    train_loader, val_loader = get_cached_loaders_compat(opt=opt, extra=extra, device=device)
    loader = val_loader if extra.eval_split == "val" else train_loader

    summary, records = evaluate(
        loader=loader,
        bs_feature_builder=bs_feature_builder,
        bs_allocator=bs_allocator,
        uplink=uplink,
        recon_criterion=recon_criterion,
        opt=opt,
        device=device,
        save_dir=save_dir,
        num_eval_batches=int(extra.num_eval_batches),
        num_save_batches=int(extra.num_save_batches),
        save_max_pairs=int(extra.save_max_pairs),
        eval_alloc_mode=str(extra.eval_alloc_mode),
        sat_cfg=sat_cfg,
        channel_sat_cfg=channel_sat_cfg,
        lpips_model=lpips_model,
        compute_ssim=bool(extra.compute_ssim),
        compute_lpips=bool(extra.compute_lpips),
        ssim_window_size=int(extra.ssim_window_size),
        ssim_sigma=float(extra.ssim_sigma),
        lpips_chunk_size=int(extra.lpips_chunk_size),
    )

    summary_path = save_dir / "eval_summary.json"
    records_path = save_dir / "eval_batches.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    records_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[Summary]")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[Saved summary] {summary_path}")
    print(f"[Saved records] {records_path}")


if __name__ == "__main__":
    main()
