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
from torchvision.utils import save_image, make_grid


from option import get_args


from dataloader_patch_scores import get_dataloader_with_cached_patch_scores
from models.bs_channel_state import BSChannelFeatureBuilder
from models.bs_subcarrier_allocator import BSSubcarrierAllocator
from models.semantic_ofdma_uplink_v2 import MultiUserSemanticOFDMAUplink


def parse_extra_args():
    """
    评估脚本自己的参数。
    这里用 parse_known_args，把其余参数留给 option_v2 / option。
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint_path", type=str, default="./checkpoints/v3_stage_d_multipath_adaptive/best.pt",
                        help="checkpoint path, e.g. ./checkpoints/ofdm_semantic_multiple/best.pt")
    parser.add_argument("--patch_scores_dir", type=str, default="./precomputed_patch_scores",
                        help="directory containing offline patch score caches")
    parser.add_argument("--eval_split", type=str, default="val", choices=["val", "train"],
                        help="which split to evaluate")
    parser.add_argument("--num_eval_batches", type=int, default=20,
                        help="number of batches to evaluate; <=0 means all batches")
    parser.add_argument("--num_save_batches", type=int, default=2,
                        help="number of batches whose images will be saved")
    parser.add_argument("--save_dir", type=str, default="./eval_results",
                        help="where to save reconstructed images and metrics")
    parser.add_argument("--eval_batch_size", type=int, default=0,
                        help="override checkpoint batch_size during evaluation; <=0 uses checkpoint batch_size")
    parser.add_argument("--seed", type=int, default=123,
                        help="random seed for evaluation channel sampling")
    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return extra


def namespace_from_dict(d: Dict) -> SimpleNamespace:
    return SimpleNamespace(**d)


def merge_opt(fallback_opt, ckpt_opt_dict: Dict):
    """
    作用:
        优先使用 checkpoint 里保存的训练参数，保证模型结构和训练时一致。
        如果 checkpoint 里缺某些字段，再用当前 option 解析出的默认值补齐。
    """
    merged = vars(fallback_opt).copy()
    merged.update(ckpt_opt_dict)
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
        "prefetch_factor": 2,
    }
    for k, v in defaults.items():
        if not hasattr(opt, k):
            setattr(opt, k, v)
    return opt


def build_recon_loss(opt) -> nn.Module:
    loss_name = getattr(opt, "recon_loss", "mse").lower()
    if loss_name == "mse":
        return nn.MSELoss(reduction="mean")
    if loss_name == "l1":
        return nn.L1Loss(reduction="mean")
    raise ValueError(f"Unsupported recon_loss: {loss_name}")


def denorm_to_01(x: torch.Tensor) -> torch.Tensor:
    """
    输入:
        x: [-1,1] 图像
    输出:
        [0,1] 图像
    """
    return (x * 0.5 + 0.5).clamp(0.0, 1.0)


def compute_psnr_from_minus1_1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_01 = denorm_to_01(pred)
    target_01 = denorm_to_01(target)
    mse = torch.mean((pred_01 - target_01) ** 2).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def compute_per_image_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    输入:
        pred/target: [B,U,3,H,W], 值域 [-1,1]
    输出:
        psnr_each: [B,U]
    """
    pred_01 = denorm_to_01(pred)
    target_01 = denorm_to_01(target)
    mse = ((pred_01 - target_01) ** 2).mean(dim=(2, 3, 4)).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def save_compare_images(
    imgs: torch.Tensor,
    rec_imgs: torch.Tensor,
    save_path: Path,
    nrow: int = 8,
):
    """
    保存原图/重建图交替排列的对比图。

    输入:
        imgs: [B,U,3,H,W]
            作用是原图
        rec_imgs: [B,U,3,H,W]
            作用是恢复图
    """
    B, U, C, H, W = imgs.shape

    gt = denorm_to_01(imgs.detach().cpu()).reshape(B * U, C, H, W)
    rec = denorm_to_01(rec_imgs.detach().cpu()).reshape(B * U, C, H, W)

    pairs = []
    for i in range(B * U):
        pairs.append(gt[i])
        pairs.append(rec[i])
    pairs = torch.stack(pairs, dim=0)

    grid = make_grid(pairs, nrow=nrow, padding=2)
    save_image(grid, save_path)


def count_alloc_per_user(assign_idx: torch.Tensor, users: int) -> torch.Tensor:
    """
    输入:
        assign_idx: [B,M]
            作用是每个子载波分给哪个用户
    输出:
        counts: [B,U]
            作用是每个 batch 样本里，每个用户分到的子载波数
    """
    counts = []
    for b in range(assign_idx.shape[0]):
        c = torch.bincount(assign_idx[b].detach().cpu(), minlength=users)
        counts.append(c)
    return torch.stack(counts, dim=0).float()


def load_checkpoint_models(checkpoint_path: Path, opt, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device)

    bs_feature_builder = BSChannelFeatureBuilder(opt, device=device)
    bs_allocator = BSSubcarrierAllocator(opt).to(device)
    uplink = MultiUserSemanticOFDMAUplink(opt, device=device)

    if "bs_feature_builder" in ckpt:
        bs_feature_builder.load_state_dict(ckpt["bs_feature_builder"], strict=False)

    if "bs_allocator" not in ckpt:
        raise KeyError(
            "当前评估脚本期望加载缓存版训练脚本保存的 checkpoint，里面应包含 'bs_allocator'。"
        )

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
def evaluate(
    loader,
    bs_feature_builder: BSChannelFeatureBuilder,
    bs_allocator: BSSubcarrierAllocator,
    uplink: MultiUserSemanticOFDMAUplink,
    recon_criterion: nn.Module,
    opt,
    device: torch.device,
    save_dir: Path,
    num_eval_batches: int,
    num_save_batches: int,
):
    total_recon = 0.0
    total_psnr = 0.0
    total_images = 0

    alloc_count_sum = None
    alloc_count_num = 0

    per_batch_records: List[Dict] = []

    max_batches = len(loader) if num_eval_batches <= 0 else min(len(loader), num_eval_batches)

    for step, batch in enumerate(loader, start=1):
        if num_eval_batches > 0 and step > num_eval_batches:
            break

        imgs, labels, patch_scores = batch
        imgs = imgs.to(device, non_blocking=True)                         # [B,U,3,H,W]
        patch_scores = patch_scores.to(device, non_blocking=True).float() # [B,U,P]

        B, U = imgs.shape[:2]

        # 1) 采样当前 batch 的真实物理信道
        channel_state = uplink.sample_shared_channel_state(B)
        channel_gain = channel_state["channel_gain"]

        # 2) cached patch_scores + channel_feat -> 子载波分配
        channel_feat = bs_feature_builder._build_feature(channel_gain)
        alloc_dict = bs_allocator(
            patch_scores=patch_scores,
            channel_feat=channel_feat,
            hard=True,
        )

        # 3) 上行链路 + 恢复
        uplink_out = uplink(
            imgs=imgs,
            patch_scores=patch_scores,
            alloc_hard_mask=alloc_dict["hard_mask"],
            alloc_soft_mask=alloc_dict["alloc_prob"],
            assign_idx=alloc_dict["assign_idx"],
            snr_db=opt.snr,
            channel_taps=channel_state["taps"],
            equalizer=opt.equalizer,
            soft_prefix_tau=opt.ms_soft_prefix_tau,
        )

        rec_imgs = uplink_out["rec_imgs"]

        recon_loss = recon_criterion(rec_imgs, imgs)
        psnr_batch = compute_psnr_from_minus1_1(rec_imgs, imgs)
        psnr_each = compute_per_image_psnr(rec_imgs, imgs)

        num_imgs = B * U
        total_recon += float(recon_loss.detach().cpu()) * num_imgs
        total_psnr += float(psnr_batch.detach().cpu()) * num_imgs
        total_images += num_imgs

        counts = count_alloc_per_user(alloc_dict["assign_idx"], users=U)  # [B,U]
        if alloc_count_sum is None:
            alloc_count_sum = counts.sum(dim=0)
        else:
            alloc_count_sum += counts.sum(dim=0)
        alloc_count_num += counts.shape[0]

        record = {
            "step": step,
            "recon_loss": float(recon_loss.detach().cpu()),
            "psnr": float(psnr_batch.detach().cpu()),
            "psnr_each_mean": float(psnr_each.mean().detach().cpu()),
            "alloc_counts_mean": counts.mean(dim=0).tolist(),
        }
        per_batch_records.append(record)

        if step <= num_save_batches:
            save_path = save_dir / f"compare_batch_{step:03d}.png"
            save_compare_images(imgs, rec_imgs, save_path=save_path, nrow=2 * U)
            print(f"[Saved image] {save_path}")

        if step % 10 == 0 or step == max_batches:
            print(
                f"[Eval][{step:04d}/{max_batches:04d}] "
                f"recon={float(recon_loss.detach().cpu()):.4f} "
                f"psnr={float(psnr_batch.detach().cpu()):.2f}dB "
                f"alloc_mean={counts.mean(dim=0).tolist()}"
            )

    avg_recon = total_recon / max(1, total_images)
    avg_psnr = total_psnr / max(1, total_images)

    avg_alloc_counts = None
    if alloc_count_sum is not None:
        avg_alloc_counts = (alloc_count_sum / max(1, alloc_count_num)).tolist()

    summary = {
        "num_eval_batches": max_batches,
        "num_images": total_images,
        "avg_recon_loss": avg_recon,
        "avg_psnr": avg_psnr,
        "avg_alloc_counts_per_user": avg_alloc_counts,
        "M": int(opt.M),
        "S": int(opt.S),
        "users": int(opt.users),
        "snr": float(opt.snr),
        "equalizer": str(opt.equalizer),
        "ms_q_patch": int(opt.ms_q_patch),
    }

    return summary, per_batch_records


def main():
    extra = parse_extra_args()
    fallback_opt = get_args()

    checkpoint_path = Path(extra.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # 先加载 checkpoint，优先使用训练时的 opt，避免模型结构不一致
    raw_ckpt = torch.load(checkpoint_path, map_location="cpu")
    ckpt_opt_dict = raw_ckpt.get("opt", {})
    opt = merge_opt(fallback_opt, ckpt_opt_dict)
    opt = ensure_eval_defaults(opt)

    if extra.eval_batch_size > 0:
        opt.batch_size = int(extra.eval_batch_size)

    set_seed(int(extra.seed))
    device = get_device(opt)
    print(f"[Device] {device}")
    print(f"[Checkpoint] {checkpoint_path}")
    print(f"[Eval split] {extra.eval_split}")
    print(f"[Config] users={opt.users}, M={opt.M}, S={opt.S}, batch_size={opt.batch_size}, snr={opt.snr}")

    save_dir = Path(extra.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 重新在 device 上加载模型
    ckpt, bs_feature_builder, bs_allocator, uplink = load_checkpoint_models(
        checkpoint_path=checkpoint_path,
        opt=opt,
        device=device,
    )

    recon_criterion = build_recon_loss(opt)

    train_loader, val_loader = get_dataloader_with_cached_patch_scores(
        root=opt.data_root,
        users=opt.users,
        batch_size=opt.batch_size,
        num_workers=opt.num_workers,
        pin_memory=(opt.pin_memory and device.type == "cuda"),
        image_size=opt.image_size,
        patch_scores_dir=extra.patch_scores_dir,
        tx_patch_grid=opt.tx_patch_grid,
        vit_model_name=opt.vit_model_name,
        prefetch_factor=getattr(opt, "prefetch_factor", 2),
    )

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
