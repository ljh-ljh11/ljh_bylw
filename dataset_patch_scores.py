from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset
from torchvision import datasets


def make_patch_score_cache_path(
    cache_dir: str,
    split: str,
    users: int,
    image_size: int,
    tx_patch_grid: int,
    vit_model_name: str,
) -> Path:
    """
    作用:
        与 precompute_patch_scores.py 使用完全一致的命名规则，避免读错缓存。
    """
    model_safe = str(vit_model_name).replace("/", "_").replace(".", "_")
    return Path(cache_dir) / f"{split}_patch_scores_users{users}_img{image_size}_grid{tx_patch_grid}_{model_safe}.pt"


class MultiUserTinyImageNetCachedPatchScores(Dataset):
    """
    带离线 patch_scores 的多用户 Tiny-ImageNet 数据集。

    返回:
        imgs: [U, 3, H, W]
            作用是当前多用户图像组
        labels: [U]
            作用是当前多用户标签
        patch_scores: [U, P]
            作用是离线预计算好的每个用户 patch 重要性分数

    关键点:
        - patch_scores 按“多用户分组 idx”保存，而不是按打乱后的 batch 保存
        - 因此 DataLoader 可以 shuffle=True，idx 仍然能正确对应
    """

    def __init__(
        self,
        root: str,
        train: bool = True,
        users: int = 4,
        transform=None,
        patch_scores_dir: str = "./precomputed_patch_scores",
        image_size: int = 64,
        tx_patch_grid: int = 8,
        vit_model_name: str = "deit_tiny_patch16_224.fb_in1k",
    ):
        self.users = int(users)
        self.transform = transform
        self.image_size = int(image_size)
        self.tx_patch_grid = int(tx_patch_grid)
        self.vit_model_name = vit_model_name

        self.split = "train" if train else "val"
        self.dataset = datasets.ImageFolder(root=f"{root}/{self.split}", transform=transform)
        self.length = len(self.dataset) // self.users

        cache_path = make_patch_score_cache_path(
            cache_dir=patch_scores_dir,
            split=self.split,
            users=self.users,
            image_size=self.image_size,
            tx_patch_grid=self.tx_patch_grid,
            vit_model_name=self.vit_model_name,
        )

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Patch score cache not found: {cache_path}\n"
                f"请先运行 precompute_patch_scores.py，并确保 users/image_size/tx_patch_grid/vit_model_name 与训练一致。"
            )

        cache = torch.load(cache_path, map_location="cpu")
        self.patch_scores = cache["scores"].float()
        self.cached_labels = cache.get("labels", None)
        if self.cached_labels is not None:
            self.cached_labels = self.cached_labels.long()
        self.meta = cache.get("meta", {})
        self.cache_path = cache_path

        self._validate_cache(cache_path)

    def _validate_cache(self, cache_path: Path):
        if self.patch_scores.ndim != 3:
            raise ValueError(
                f"Cached scores must be [N_groups,U,P], got {tuple(self.patch_scores.shape)} from {cache_path}"
            )

        if self.patch_scores.shape[0] != self.length:
            raise ValueError(
                f"Cached group count mismatch: cache has {self.patch_scores.shape[0]}, "
                f"dataset has {self.length}. cache={cache_path}"
            )

        if self.patch_scores.shape[1] != self.users:
            raise ValueError(
                f"Cached user count mismatch: cache has {self.patch_scores.shape[1]}, expected {self.users}."
            )

        expected_p = self.tx_patch_grid ** 2
        if self.patch_scores.shape[2] != expected_p:
            raise ValueError(
                f"Cached patch dim mismatch: cache has {self.patch_scores.shape[2]}, expected {expected_p}."
            )

        if self.cached_labels is not None:
            if self.cached_labels.ndim != 2:
                raise ValueError(
                    f"Cached labels must be [N_groups,U], got {tuple(self.cached_labels.shape)} from {cache_path}"
                )
            if self.cached_labels.shape[0] != self.length or self.cached_labels.shape[1] != self.users:
                raise ValueError(
                    f"Cached labels shape mismatch: cache has {tuple(self.cached_labels.shape)}, "
                    f"expected ({self.length}, {self.users}). cache={cache_path}"
                )

        if self.meta:
            for key, expected in [
                ("split", self.split),
                ("users", self.users),
                ("image_size", self.image_size),
                ("tx_patch_grid", self.tx_patch_grid),
            ]:
                if key in self.meta and self.meta[key] != expected:
                    raise ValueError(
                        f"Cache metadata mismatch for {key}: cache={self.meta[key]}, expected={expected}"
                    )

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        imgs = []
        labels = []

        start_idx = idx * self.users
        for i in range(self.users):
            img, label = self.dataset[start_idx + i]
            imgs.append(img)
            labels.append(label)

        imgs = torch.stack(imgs, dim=0)          # [U,3,H,W]
        labels = torch.tensor(labels).long()     # [U]
        patch_scores = self.patch_scores[idx]    # [U,P]

        if self.cached_labels is not None:
            cached = self.cached_labels[idx]
            if not torch.equal(cached, labels):
                raise ValueError(
                    f"Patch score cache label mismatch at group idx={idx}: "
                    f"cached={cached.tolist()}, current={labels.tolist()}. "
                    f"请重新运行 precompute_patch_scores.py，确保预计算和训练使用完全相同的数据分组逻辑。 "
                    f"cache={self.cache_path}"
                )

        return imgs, labels, patch_scores
