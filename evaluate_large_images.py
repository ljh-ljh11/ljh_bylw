# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F

from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from option import get_args

from evaluate_semantic_ofdma_cached_test_channel_only_ssim_lpips_baselines import (
    load_checkpoint_models,
    build_eval_allocation,
    call_uplink_compat,
    get_device,
    ensure_eval_defaults,
)

# =====================================================
# 修改这里
# =====================================================

IMAGE_DIR = r"./红外"
OUTPUT_DIR = r"./reconstructed_红外"

CHECKPOINT = r"./checkpoints/channel_only_stage_d_gain/best.pt"

PATCH_SIZE = 64

# =====================================================


def pad_to_multiple(img, multiple=64):

    _, h, w = img.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    img_pad = F.pad(
        img,
        (0, pad_w, 0, pad_h),
        mode="reflect"
    )

    return img_pad, h, w


def split_patches(img, patch_size=64):

    patches = []

    _, h, w = img.shape

    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):

            patches.append(
                img[:, y:y+patch_size, x:x+patch_size]
            )

    return patches


def merge_patches(
    patches,
    H,
    W,
    patch_size=64,
):

    device = patches[0].device

    recon = torch.zeros(
        3,
        H,
        W,
        device=device
    )

    idx = 0

    for y in range(0, H, patch_size):
        for x in range(0, W, patch_size):

            recon[
                :,
                y:y+patch_size,
                x:x+patch_size
            ] = patches[idx]

            idx += 1

    return recon


def load_image(path):

    img = Image.open(path).convert("RGB")

    img = transforms.ToTensor()(img)

    # [0,1] -> [-1,1]
    img = img * 2.0 - 1.0

    return img


def save_recon(img, save_path):

    img = ((img + 1.0) * 0.5).clamp(0, 1)

    save_image(img, str(save_path))


@torch.no_grad()
def main():

    opt = get_args()

    opt = ensure_eval_defaults(opt)

    device = get_device(opt)

    print("device =", device)

    ckpt, bs_feature_builder, bs_allocator, uplink = \
        load_checkpoint_models(
            Path(CHECKPOINT),
            opt,
            device
        )

    image_dir = Path(IMAGE_DIR)

    output_dir = Path(OUTPUT_DIR)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_paths = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.png"))
        + list(image_dir.glob("*.jpeg"))
    )

    print("num images =", len(image_paths))

    for group_start in range(0, len(image_paths), 4):

        group = image_paths[group_start:group_start+4]

        if len(group) < 4:
            break

        print("\n======================")
        print("group:")
        for p in group:
            print(p.name)

        imgs = []

        for p in group:
            imgs.append(load_image(p))

        # ------------------------------------------------
        # 为了保证patch数量一致
        # 全部resize到第一张图尺寸
        # ------------------------------------------------

        H0 = imgs[0].shape[1]
        W0 = imgs[0].shape[2]

        resized = []

        for img in imgs:

            img = transforms.Resize(
                (H0, W0)
            )(img)

            resized.append(img)

        imgs = resized

        padded_imgs = []

        orig_hw = []

        for img in imgs:

            img_pad, h, w = pad_to_multiple(
                img,
                PATCH_SIZE
            )

            padded_imgs.append(img_pad)

            orig_hw.append((h, w))

        Hp = padded_imgs[0].shape[1]
        Wp = padded_imgs[0].shape[2]

        patch_lists = []

        for img in padded_imgs:

            patch_lists.append(
                split_patches(
                    img,
                    PATCH_SIZE
                )
            )

        num_patches = len(
            patch_lists[0]
        )

        recon_patch_lists = [
            [],
            [],
            [],
            []
        ]

        patch_scores = torch.ones(
            (1, 4,64),
            device=device
        )

        for k in range(num_patches):

            patch_group = torch.stack(
                [
                    patch_lists[0][k],
                    patch_lists[1][k],
                    patch_lists[2][k],
                    patch_lists[3][k],
                ],
                dim=0
            ).unsqueeze(0)

            patch_group = patch_group.to(device)

            B = 1
            U = 4
            M = int(opt.M)

            channel_state = \
                uplink.sample_shared_channel_state(B)

            channel_gain = \
                channel_state["channel_gain"]

            alloc_dict = build_eval_allocation(
                eval_alloc_mode="learned",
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
                imgs=patch_group,
                patch_scores=patch_scores,
                alloc_dict=alloc_dict,
                snr_db=float(opt.snr),
                channel_taps=channel_state["taps"],
                equalizer=str(opt.equalizer),
                soft_prefix_tau=float(
                    getattr(
                        opt,
                        "ms_soft_prefix_tau",
                        0.25
                    )
                ),
            )

            rec_imgs = uplink_out["rec_imgs"]

            for u in range(4):

                recon_patch_lists[u].append(
                    rec_imgs[0, u]
                )

        # -----------------------------------------
        # 拼回图像
        # -----------------------------------------

        for u in range(4):

            recon = merge_patches(
                recon_patch_lists[u],
                Hp,
                Wp,
                PATCH_SIZE
            )

            h, w = orig_hw[u]

            recon = recon[:, :h, :w]

            save_path = output_dir / (
                group[u].stem + "_rec.png"
            )

            save_recon(
                recon.cpu(),
                save_path
            )

            print(
                "saved:",
                save_path
            )

    print("\nDone.")


if __name__ == "__main__":
    main()