# -*- coding: utf-8 -*-
"""
visualize_single_patch_recon.py

用途：
    从测试集/验证集中选一张多用户图像中的某个用户图像，
    生成：
        1) 原图
        2) Patch划分图
        3) Patch级语义重要性热力图
        4) 系统复原图

依赖：
    复用 evaluate_semantic_ofdma_cached_test_channel_only.py 中的：
        - get_args / merge_opt / ensure_eval_defaults
        - load_checkpoint_models
        - get_cached_loaders_compat
        - build_eval_allocation
        - call_uplink_compat
        - denorm_to_01

运行示例：
    python visualize_single_patch_recon.py \
        --checkpoint_path ./checkpoints/v3_stage_d_multipath_adaptive/best.pt \
        --patch_scores_dir ./precomputed_patch_scores \
        --eval_split val \
        --eval_alloc_mode learned \
        --batch_id 0 \
        --user_id 0 \
        --save_dir ./vis_patch_demo
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

from option import get_args

from evaluate_semantic_ofdma_cached_test_channel_only import (
    merge_opt,
    obj_to_dict,
    ensure_eval_defaults,
    set_seed,
    get_device,
    denorm_to_01,
    load_checkpoint_models,
    get_cached_loaders_compat,
    build_eval_allocation,
    call_uplink_compat,
)


def parse_args():
    parser = argparse.ArgumentParser()

    # 和你原测试脚本保持一致的核心参数
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="./checkpoints/v3_stage_d_multipath_adaptive/best.pt",
    )
    parser.add_argument(
        "--patch_scores_dir",
        type=str,
        default="./precomputed_patch_scores",
    )
    parser.add_argument(
        "--eval_split",
        type=str,
        default="val",
        choices=["val", "train"],
    )
    parser.add_argument(
        "--eval_alloc_mode",
        type=str,
        default="learned",
        choices=["fixed", "learned", "learned_balanced"],
    )
    parser.add_argument("--eval_batch_size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--save_dir", type=str, default="./vis_patch_demo")

    # 选哪一张图
    parser.add_argument(
        "--batch_id",
        type=int,
        default=0,
        help="选择第几个batch，从0开始",
    )
    parser.add_argument(
        "--sample_id",
        type=int,
        default=0,
        help="batch内部第几个样本，从0开始",
    )
    parser.add_argument(
        "--user_id",
        type=int,
        default=0,
        help="多用户组中第几个用户，从0开始",
    )

    # 信道 / SNR 可视化设置
    parser.add_argument(
        "--snr",
        type=float,
        default=1.0,
        help="测试SNR。为了和你原测试脚本一致，默认1.0",
    )
    parser.add_argument(
        "--equalizer",
        type=str,
        default="mmse",
        choices=["mmse", "zf"],
    )

    # 画图参数
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
    )
    parser.add_argument(
        "--fig_name",
        type=str,
        default="single_patch_importance_recon.png",
    )
    parser.add_argument(
        "--save_separate",
        action="store_true",
        help="同时保存原图、patch图、heatmap、复原图四张单独图片",
    )

    # channel beta override，保持和原测试脚本兼容
    parser.add_argument(
        "--eval_channel_beta_mode",
        type=str,
        default="ckpt",
        choices=["ckpt", "none", "random", "sorted"],
    )
    parser.add_argument("--eval_channel_beta_min", type=float, default=-1.0)
    parser.add_argument("--eval_channel_beta_max", type=float, default=-1.0)

    return parser.parse_args()


def tensor_img_to_numpy_01(img_tensor: torch.Tensor) -> np.ndarray:
    """
    输入:
        img_tensor: [3,H,W], 范围[-1,1]
    输出:
        img_np: [H,W,3], 范围[0,1]
    """
    img_01 = denorm_to_01(img_tensor.detach().cpu())
    img_np = img_01.permute(1, 2, 0).numpy()
    return np.clip(img_np, 0.0, 1.0)


def normalize_map(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - x.min()
    x = x / (x.max() + eps)
    return x


def draw_patch_grid(ax, grid: int, color: str = "#00e5ff", linewidth: float = 0.8):
    """
    在imshow图像上画GxG patch网格。
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    width = x1 - x0
    height = y0 - y1

    for i in range(1, grid):
        ax.axvline(i * width / grid, color=color, linewidth=linewidth, alpha=0.9)
        ax.axhline(i * height / grid, color=color, linewidth=linewidth, alpha=0.9)


def make_attention_overlay(img_np: np.ndarray, score_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    将patch重要性热力图放大并叠加到原图上。
    """
    from PIL import Image

    h, w, _ = img_np.shape
    score_norm = normalize_map(score_map)

    heat_rgb = plt.get_cmap("jet")(score_norm)[..., :3]
    heat_img = Image.fromarray((heat_rgb * 255).astype(np.uint8))
    heat_img = heat_img.resize((w, h), Image.Resampling.NEAREST)
    heat_up = np.asarray(heat_img).astype(np.float32) / 255.0

    overlay = (1.0 - alpha) * img_np + alpha * heat_up
    return np.clip(overlay, 0.0, 1.0)


def add_arrow_between_axes(fig, ax_from, ax_to, text=None):
    """
    在两个subplot之间画粉色箭头，模仿你给的示意图风格。
    """
    box1 = ax_from.get_position()
    box2 = ax_to.get_position()

    x_start = box1.x1 + 0.008
    y_start = (box1.y0 + box1.y1) / 2.0
    x_end = box2.x0 - 0.008
    y_end = (box2.y0 + box2.y1) / 2.0

    arrow = patches.FancyArrowPatch(
        (x_start, y_start),
        (x_end, y_end),
        transform=fig.transFigure,
        arrowstyle="simple",
        mutation_scale=18,
        linewidth=0,
        color="#d81b60",
        alpha=0.95,
    )
    fig.add_artist(arrow)

    if text is not None:
        fig.text(
            (x_start + x_end) / 2.0,
            y_start + 0.055,
            text,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="black",
        )


def save_single_image(path: Path, img_np: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(3, 3), dpi=300)
    plt.imshow(img_np)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_heatmap_image(path: Path, score_map: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(3, 3), dpi=300)
    plt.imshow(score_map, cmap="hot", interpolation="nearest")
    plt.axis("off")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout(pad=0.1)
    plt.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close()


@torch.no_grad()
def main():
    args = parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    set_seed(int(args.seed))

    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # 读取checkpoint和opt，逻辑和你原测试脚本一致
    fallback_opt = get_args()
    raw_ckpt = torch.load(checkpoint_path, map_location="cpu")
    opt = merge_opt(fallback_opt, raw_ckpt.get("opt", {}))
    opt = ensure_eval_defaults(opt)

    opt.snr = float(args.snr)
    opt.equalizer = str(args.equalizer)

    if args.eval_batch_size > 0:
        opt.batch_size = int(args.eval_batch_size)

    if str(args.eval_channel_beta_mode).lower() != "ckpt":
        opt.channel_beta_mode = str(args.eval_channel_beta_mode).lower()
    if float(args.eval_channel_beta_min) > 0:
        opt.channel_beta_min = float(args.eval_channel_beta_min)
    if float(args.eval_channel_beta_max) > 0:
        opt.channel_beta_max = float(args.eval_channel_beta_max)

    device = get_device(opt)

    print(f"[Device] {device}")
    print(f"[Checkpoint] {checkpoint_path}")
    print(f"[Eval split] {args.eval_split}")
    print(
        f"[Config] users={opt.users}, M={opt.M}, S={opt.S}, "
        f"batch_size={opt.batch_size}, snr={opt.snr}, equalizer={opt.equalizer}"
    )
    print(f"[Eval alloc mode] {args.eval_alloc_mode}")

    # 加载模型
    _ckpt, bs_feature_builder, bs_allocator, uplink = load_checkpoint_models(
        checkpoint_path=checkpoint_path,
        opt=opt,
        device=device,
    )

    # 加载cached patch score数据
    # 这里复用你原测试代码的dataloader逻辑
    # 原脚本中 get_cached_loaders_compat 需要 extra.patch_scores_dir，
    # 因此这里构造一个简单对象。
    class Extra:
        pass

    extra = Extra()
    extra.patch_scores_dir = args.patch_scores_dir

    train_loader, val_loader = get_cached_loaders_compat(
        opt=opt,
        extra=extra,
        device=device,
    )
    loader = val_loader if args.eval_split == "val" else train_loader

    # 取指定batch
    selected_batch = None
    for batch_idx, batch in enumerate(loader):
        if batch_idx == int(args.batch_id):
            selected_batch = batch
            break

    if selected_batch is None:
        raise RuntimeError(f"batch_id={args.batch_id} 超出loader范围。")

    imgs, labels, patch_scores = selected_batch
    imgs = imgs.to(device)
    patch_scores = patch_scores.to(device).float()

    B, U = imgs.shape[:2]
    sample_id = int(args.sample_id)
    user_id = int(args.user_id)

    if sample_id < 0 or sample_id >= B:
        raise ValueError(f"sample_id must be in [0,{B - 1}], got {sample_id}")
    if user_id < 0 or user_id >= U:
        raise ValueError(f"user_id must be in [0,{U - 1}], got {user_id}")

    # 采样共享信道状态
    channel_state = uplink.sample_shared_channel_state(B)
    channel_gain = channel_state["channel_gain"]

    # 构建资源分配
    alloc_dict = build_eval_allocation(
        eval_alloc_mode=str(args.eval_alloc_mode),
        B=B,
        U=U,
        M=int(opt.M),
        patch_scores=patch_scores,
        channel_gain=channel_gain,
        bs_feature_builder=bs_feature_builder,
        bs_allocator=bs_allocator,
        device=device,
    )

    # 真实链路复原图像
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

    # 取单张图
    img_u = imgs[sample_id, user_id]
    rec_u = rec_imgs[sample_id, user_id]
    score_u = patch_scores[sample_id, user_id].detach().cpu()

    grid = int(getattr(opt, "tx_patch_grid", 8))
    expected_p = grid * grid
    if score_u.numel() != expected_p:
        raise ValueError(
            f"patch_scores长度={score_u.numel()}，但 tx_patch_grid={grid}, expected={expected_p}"
        )

    score_map = score_u.reshape(grid, grid).numpy()
    score_map = normalize_map(score_map)

    img_np = tensor_img_to_numpy_01(img_u)
    rec_np = tensor_img_to_numpy_01(rec_u)
    overlay_np = make_attention_overlay(img_np, score_map, alpha=0.45)

    # 保存总图
    fig = plt.figure(figsize=(13.5, 3.2), dpi=int(args.dpi))
    gs = GridSpec(
        1,
        4,
        figure=fig,
        width_ratios=[1.0, 1.05, 1.05, 1.0],
        wspace=0.55,
    )

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 3])

    ax0.imshow(img_np)
    ax0.set_title("Input Image", fontsize=10)
    ax0.axis("off")

    ax1.imshow(overlay_np)
    draw_patch_grid(ax1, grid=grid, color="#00e5ff", linewidth=0.75)
    ax1.set_title("Patch Importance\nwith Grid", fontsize=10)
    ax1.axis("off")

    im = ax2.imshow(score_map, cmap="hot", interpolation="nearest")
    ax2.set_title("Patch Importance\nHeatmap", fontsize=10)
    ax2.set_xticks([])
    ax2.set_yticks([])
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6)

    ax3.imshow(rec_np)
    ax3.set_title("Reconstructed Image", fontsize=10)
    ax3.axis("off")

    # 箭头文字
    add_arrow_between_axes(fig, ax0, ax1, text="ViT")
    add_arrow_between_axes(fig, ax2, ax3, text="OFDMA\ntransmission")
    add_arrow_between_axes(fig, ax1, ax2, text=None)

    fig.suptitle(
        f"User {user_id} Patch-level Semantic Importance and Reconstruction",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )

    out_path = save_dir / args.fig_name
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print(f"[Saved figure] {out_path}")

    # 保存单独图片
    if args.save_separate:
        save_single_image(save_dir / "01_input_image.png", img_np)
        save_single_image(save_dir / "02_patch_importance_overlay.png", overlay_np)
        save_heatmap_image(save_dir / "03_patch_importance_heatmap.png", score_map)
        save_single_image(save_dir / "04_reconstructed_image.png", rec_np)

        print(f"[Saved separate images] {save_dir}")

    # 保存一些元信息
    meta = {
        "checkpoint_path": str(checkpoint_path),
        "eval_split": args.eval_split,
        "eval_alloc_mode": args.eval_alloc_mode,
        "batch_id": int(args.batch_id),
        "sample_id": int(args.sample_id),
        "user_id": int(args.user_id),
        "tx_patch_grid": int(grid),
        "snr": float(opt.snr),
        "equalizer": str(opt.equalizer),
        "users": int(opt.users),
        "M": int(opt.M),
        "S": int(opt.S),
        "label": (
            int(labels[sample_id, user_id].item())
            if labels is not None and torch.is_tensor(labels)
            else None
        ),
        "alloc_count_user": (
            int(alloc_dict["hard_mask"][sample_id, user_id].sum().detach().cpu().item())
            if "hard_mask" in alloc_dict
            else None
        ),
        "patch_score_min": float(score_map.min()),
        "patch_score_max": float(score_map.max()),
    }

    meta_path = save_dir / "single_patch_recon_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved meta] {meta_path}")


if __name__ == "__main__":
    main()