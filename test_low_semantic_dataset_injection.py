import argparse
import sys

import torch


from option import get_args

from dataloader_patch_scores import get_dataloader_with_cached_patch_scores


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--patch_scores_dir", type=str, default="./precomputed_patch_scores")
    parser.add_argument("--num_batches", type=int, default=3)
    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining

    opt = get_args()
    opt.low_semantic_prob = 1.0
    opt.low_semantic_user_policy = "round_robin"
    opt.low_semantic_mode = "blank_noise"
    opt.low_semantic_score_scale_mode = "fixed"
    opt.low_semantic_score_scale = 0.1
    opt.low_semantic_noise_std = 0.03

    train_loader, _ = get_dataloader_with_cached_patch_scores(
        root=opt.data_root,
        users=opt.users,
        batch_size=opt.batch_size,
        num_workers=0,
        pin_memory=False,
        image_size=opt.image_size,
        patch_scores_dir=extra.patch_scores_dir,
        tx_patch_grid=opt.tx_patch_grid,
        vit_model_name=opt.vit_model_name,
        low_semantic_prob=opt.low_semantic_prob,
        low_semantic_user_policy=opt.low_semantic_user_policy,
        low_semantic_mode=opt.low_semantic_mode,
        low_semantic_score_scale_mode=opt.low_semantic_score_scale_mode,
        low_semantic_score_scale=opt.low_semantic_score_scale,
        low_semantic_noise_std=opt.low_semantic_noise_std,
    )

    print("Testing low-semantic injection with prob=1.0, fixed score scale=0.1")
    for i, (imgs, labels, patch_scores) in enumerate(train_loader, start=1):
        score_sum = patch_scores.sum(dim=-1)
        print(f"batch {i}: score_sum per user mean =", [round(x, 4) for x in score_sum.mean(dim=0).tolist()])
        print(f"batch {i}: min score_sum = {score_sum.min().item():.4f}, max score_sum = {score_sum.max().item():.4f}")
        if i >= extra.num_batches:
            break
    print("Done. If injection works, at least one user/sample should show a much smaller score_sum.")


if __name__ == "__main__":
    main()
