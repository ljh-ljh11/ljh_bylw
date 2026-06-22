import os
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from option import get_args
from dataloader import get_dataloader
from models.vit_attention import ViTPatchAttention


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
    alpha: float = 0.25,
):
    """
    img_tensor:  [3, 64, 64]，值域约 [-1,1]
    raw_map_14:  [14, 14]
    patch_map_g: [G, G]，例如 [8, 8]
    """
    img = denorm_img(img_tensor).permute(1, 2, 0).cpu().numpy()  # [H, W, 3]

    # 原始 14x14 attention map -> resize 到图像大小
    raw_map_14_img = F.interpolate(
        raw_map_14.unsqueeze(0).unsqueeze(0),
        size=(img.shape[0], img.shape[1]),
        mode="bilinear",
        align_corners=False
    ).squeeze().cpu().numpy()

    # GxG patch map -> resize 到图像大小
    patch_map_img = F.interpolate(
        patch_map_g.unsqueeze(0).unsqueeze(0),
        size=(img.shape[0], img.shape[1]),
        mode="nearest"
    ).squeeze().cpu().numpy()

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    # 1) 原图
    axes[0].imshow(img)
    axes[0].set_title("Original")
    axes[0].axis("off")

    # 2) 原始 14x14 attention 热图
    im1 = axes[1].imshow(raw_map_14.cpu().numpy(), cmap="jet")
    axes[1].set_title("Raw ViT Attention (14x14)")
    axes[1].axis("off")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # 3) 映射后的 GxG patch 热图
    im2 = axes[2].imshow(patch_map_g.cpu().numpy(), cmap="jet")
    axes[2].set_title(f"Mapped Patch Heatmap ({patch_map_g.shape[0]}x{patch_map_g.shape[1]})")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # 4) overlay 到原图
    axes[3].imshow(img)
    axes[3].imshow(patch_map_img, cmap="jet", alpha=alpha)
    axes[3].set_title("Overlay on Image")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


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

    for idx in selected_indices:
        save_path = save_dir / f"sample_{idx:02d}.png"
        save_one_visualization(
            img_tensor=imgs_flat[idx].detach().cpu(),
            raw_map_14=raw_map_14[idx, 0].detach().cpu(),
            patch_map_g=patch_map_g[idx].detach().cpu(),
            save_path=str(save_path),
            alpha=0.45,
        )

    print(f"[DONE] Saved {len(selected_indices)} visualizations to: {save_dir.resolve()}")


if __name__ == "__main__":
    main()