import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from option import get_args
from dataloader import get_dataloader
from models.vit_attention import ViTPatchAttention


# 更暖的热力图配色：黑 -> 深红 -> 红 -> 橙 -> 黄 -> 近白
WARM_HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "warm_attention",
    [
        "#0b0000",
        "#320000",
        "#650000",
        "#a60f14",
        "#de3d1d",
        "#f46d1f",
        "#fdae42",
        "#ffe680",
        "#fff6cf",
    ],
    N=256,
)


def denorm_img(x: torch.Tensor) -> torch.Tensor:
    """
    把 dataloader 输出的 [-1, 1] 图像还原到 [0, 1]
    x: [3, H, W]
    """
    x = x * 0.5 + 0.5
    return x.clamp(0.0, 1.0)



def load_local_deit_weights(vit_attn: ViTPatchAttention, weight_path: str):
    """
    把本地 model.safetensors 加载到 vit_attn.model
    """
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Local weight file not found: {weight_path}")

    print(f"[INFO] Loading local weights from: {weight_path}")
    state_dict = load_file(weight_path)
    missing, unexpected = vit_attn.model.load_state_dict(state_dict, strict=False)

    if len(missing) > 0:
        print(f"[WARN] Missing keys: {len(missing)}")
    if len(unexpected) > 0:
        print(f"[WARN] Unexpected keys: {len(unexpected)}")

    print("[OK] Local DeiT weights loaded.")



def save_one_visualization(
    img_tensor: torch.Tensor,
    raw_map_14: torch.Tensor,
    patch_map_g: torch.Tensor,
    save_path: str,
    alpha: float = 0.35,
    cmap=WARM_HEATMAP_CMAP,
):
    """
    分别保存同一个样本的 4 张可视化图，而不是合成到一张大图里。

    img_tensor:  [3, 64, 64]，值域约 [-1,1]
    raw_map_14:  [14, 14]
    patch_map_g: [G, G]，例如 [8, 8]

    save_path 可以传入：
      - ./vit_attention_vis/sample_00.png
      - ./vit_attention_vis/sample_00
    最终会输出：
      - sample_00_original.png
      - sample_00_raw_attention_14x14.png
      - sample_00_patch_heatmap_GxG.png
      - sample_00_overlay.png
    """
    img = denorm_img(img_tensor).permute(1, 2, 0).cpu().numpy()  # [H, W, 3]

    raw_map_14_np = raw_map_14.detach().cpu().numpy()
    patch_map_g_np = patch_map_g.detach().cpu().numpy()

    # GxG patch map -> resize 到图像大小，用于 overlay
    patch_map_img = F.interpolate(
        patch_map_g.unsqueeze(0).unsqueeze(0),
        size=(img.shape[0], img.shape[1]),
        mode="nearest"
    ).squeeze().cpu().numpy()

    save_base = Path(save_path)
    save_base.parent.mkdir(parents=True, exist_ok=True)

    # 如果传入 sample_00.png，就去掉 .png，把 sample_00 当作文件名前缀
    if save_base.suffix:
        save_prefix = save_base.with_suffix("")
    else:
        save_prefix = save_base

    saved_paths = []

    # 1) 原图
    original_path = save_prefix.with_name(f"{save_prefix.name}_original.png")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img)
    ax.set_title("Original")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(original_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(original_path)

    # 2) 原始 14x14 attention 热图（暖色）
    raw_attn_path = save_prefix.with_name(f"{save_prefix.name}_raw_attention_14x14.png")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(raw_map_14_np, cmap=cmap, interpolation="nearest")
    ax.set_title("Raw ViT Attention (14x14)")
    ax.axis("off")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(raw_attn_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(raw_attn_path)

    # 3) 映射后的 GxG patch 热图（暖色）
    G = patch_map_g.shape[0]
    patch_heatmap_path = save_prefix.with_name(f"{save_prefix.name}_patch_heatmap_{G}x{G}.png")
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(patch_map_g_np, cmap=cmap, interpolation="nearest")
    ax.set_title(f"Mapped Patch Heatmap ({G}x{G})")
    ax.axis("off")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(patch_heatmap_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(patch_heatmap_path)

    # 4) overlay 到原图（同样使用暖色）
    overlay_path = save_prefix.with_name(f"{save_prefix.name}_overlay.png")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img)
    ax.imshow(patch_map_img, cmap=cmap, alpha=alpha)
    ax.set_title("Overlay on Image")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(overlay_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(overlay_path)

    return saved_paths



def main():
    args = get_args()

    # 设备
    if len(args.gpu_ids) > 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_ids[0]}")
    else:
        device = torch.device("cpu")

    # 本地权重路径：你现在放在主目录下
    local_weight_path = "./model.safetensors"

    # 输出目录
    save_dir = Path("./vit_attention_vis")
    save_dir.mkdir(parents=True, exist_ok=True)

    # dataloader
    train_loader, _ = get_dataloader(
        root=args.data_root,
        users=args.users,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        image_size=args.image_size,
    )

    # 先创建模型，但不联网下载
    vit_attn = ViTPatchAttention(
        model_name=args.vit_model_name,
        pretrained=False,                 # 关键：不在线下载
        vit_input_size=args.vit_input_size,
        target_grid=args.tx_patch_grid,
        input_range="minus_one_to_one",
        normalize_scores=True,
        freeze=args.freeze_vit,
        device=device,
    ).to(device)

    # 从本地 safetensors 加载权重
    load_local_deit_weights(vit_attn, local_weight_path)

    vit_attn.eval()

    # ======= 模拟训练时调用 =======
    imgs, labels = next(iter(train_loader))   # imgs: [B, M, 3, 64, 64]
    imgs = imgs.to(device)

    B, M, C, H, W = imgs.shape
    print(f"[INFO] batch imgs shape: {imgs.shape}")

    # 拉平为 [B*M, 3, 64, 64]
    imgs_flat = imgs.view(B * M, C, H, W)

    # 原始 14x14 attention map
    raw_map_14 = vit_attn(imgs_flat, return_raw_14x14=True)   # [B*M, 1, 14, 14]

    # 映射到目标 patch 网格，例如 8x8 -> 64 个 patch
    patch_scores = vit_attn(imgs_flat, return_raw_14x14=False)  # [B*M, G*G]

    G = args.tx_patch_grid
    patch_map_g = patch_scores.view(B * M, G, G)  # [B*M, G, G]

    print(f"[INFO] raw_map_14 shape: {raw_map_14.shape}")
    print(f"[INFO] patch_scores shape: {patch_scores.shape}")
    print(f"[INFO] patch_map_{G}x{G} shape: {patch_map_g.shape}")

    # 只挑几张保存
    selected_indices = [0, 1, 2, 3, 4, 5]
    selected_indices = [i for i in selected_indices if i < B * M]

    saved_files = []
    for idx in selected_indices:
        # 这里传入的是文件名前缀；函数内部会自动加 _original/_raw_attention 等后缀
        save_base = save_dir / f"sample_{idx:02d}"
        saved_files.extend(save_one_visualization(
            img_tensor=imgs_flat[idx].detach().cpu(),
            raw_map_14=raw_map_14[idx, 0].detach().cpu(),
            patch_map_g=patch_map_g[idx].detach().cpu(),
            save_path=str(save_base),
            alpha=0.40,
        ))

    print(f"[DONE] Saved {len(saved_files)} images for {len(selected_indices)} samples to: {save_dir.resolve()}")
    for path in saved_files:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
