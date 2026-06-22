import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

try:
    from option_v2 import get_args
except Exception:
    from option import get_args

from dataset_patch_scores import make_patch_score_cache_path
from models.vit_attention import ViTPatchAttention


class MultiUserTinyImageNetSequentialGroups(Dataset):
    """
    The cache generator must use the exact same grouping rule as
    MultiUserTinyImageNetCachedPatchScores: ImageFolder order, then
    group k = samples[k*users : (k+1)*users].
    """

    def __init__(self, root: str, split: str, users: int, transform=None):
        self.users = int(users)
        self.split = split
        self.dataset = datasets.ImageFolder(root=f"{root}/{split}", transform=transform)
        self.length = len(self.dataset) // self.users

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        imgs = []
        labels = []
        start_idx = int(idx) * self.users
        for i in range(self.users):
            img, label = self.dataset[start_idx + i]
            imgs.append(img)
            labels.append(label)
        return torch.stack(imgs, dim=0), torch.tensor(labels, dtype=torch.long)


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--patch_scores_dir", type=str, default="./precomputed_patch_scores",
                        help="where to save precomputed patch score files")
    parser.add_argument("--precompute_batch_size", type=int, default=None,
                        help="batch size used only for precomputing patch scores")
    parser.add_argument("--precompute_num_workers", type=int, default=None,
                        help="num_workers used only for precomputing patch scores")
    parser.add_argument("--precompute_pin_memory", type=str, default=None,
                        help="pin_memory used only for precomputing patch scores: true/false")
    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return extra


def str2bool_local(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise ValueError(f"Cannot parse bool value: {v}")


def get_device(opt) -> torch.device:
    if len(getattr(opt, "gpu_ids", [])) > 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{opt.gpu_ids[0]}")
    return torch.device("cpu")


def build_dataset(root: str, split: str, users: int, image_size: int):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5)),
    ])
    return MultiUserTinyImageNetSequentialGroups(
        root=root,
        split=split,
        users=users,
        transform=transform,
    )


def build_vit_attention(opt, device: torch.device) -> ViTPatchAttention:
    model = ViTPatchAttention(
        model_name=getattr(opt, "vit_model_name", "deit_tiny_patch16_224.fb_in1k"),
        pretrained=bool(getattr(opt, "use_pretrained_vit", True)),
        vit_input_size=int(getattr(opt, "vit_input_size", 224)),
        target_grid=int(getattr(opt, "tx_patch_grid", 8)),
        input_range="minus_one_to_one",
        normalize_scores=True,
        freeze=True,
        device=device,
    ).to(device)
    model.eval()
    return model


@torch.no_grad()
def compute_split_scores(
    split: str,
    dataset,
    vit_attention: ViTPatchAttention,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Dict[str, torch.Tensor]:
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    loader = DataLoader(dataset, **loader_kwargs)

    all_scores = []
    all_labels = []

    total = len(loader)
    for step, (imgs, labels) in enumerate(loader, start=1):
        imgs = imgs.to(device, non_blocking=pin_memory)
        labels = labels.cpu()

        B, U, C, H, W = imgs.shape
        flat = imgs.reshape(B * U, C, H, W)
        scores = vit_attention(flat)
        scores = scores.reshape(B, U, -1).cpu().float()

        all_scores.append(scores)
        all_labels.append(labels)

        if step % 50 == 0 or step == total:
            print(f"[{split}] {step:05d}/{total:05d} batches processed")

    scores = torch.cat(all_scores, dim=0).contiguous()
    labels = torch.cat(all_labels, dim=0).contiguous()

    return {"scores": scores, "labels": labels}


def make_cache_path(cache_dir: Path, split: str, opt) -> Path:
    return make_patch_score_cache_path(
        cache_dir=str(cache_dir),
        split=split,
        users=int(getattr(opt, "users")),
        image_size=int(getattr(opt, "image_size")),
        tx_patch_grid=int(getattr(opt, "tx_patch_grid", 8)),
        vit_model_name=str(getattr(opt, "vit_model_name", "vit")),
    )


def save_cache(path: Path, split: str, payload: Dict[str, torch.Tensor], opt, vit_attention: ViTPatchAttention):
    path.parent.mkdir(parents=True, exist_ok=True)

    scores = payload["scores"]
    labels = payload["labels"]

    meta = {
        "split": split,
        "users": int(getattr(opt, "users")),
        "image_size": int(getattr(opt, "image_size")),
        "tx_patch_grid": int(getattr(opt, "tx_patch_grid", 8)),
        "num_groups": int(scores.shape[0]),
        "num_users": int(scores.shape[1]),
        "patch_dim": int(scores.shape[2]),
        "vit_model_name": str(getattr(opt, "vit_model_name", "")),
        "vit_input_size": int(getattr(opt, "vit_input_size", 224)),
        "vit_weight_source": str(getattr(vit_attention, "weight_source", "")),
        "dataset_impl": "ImageFolder_sequential_groups_v2",
        "grouping_rule": "group_idx -> ImageFolder[group_idx*users + user_idx]",
    }

    torch.save({"meta": meta, "scores": scores, "labels": labels}, path)

    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[Saved] {split} scores -> {path}")
    print(f"[Saved] {split} meta   -> {meta_path}")
    print(f"[Shape] scores={tuple(scores.shape)}, labels={tuple(labels.shape)}")


def main():
    extra = parse_extra_args()
    opt = get_args()

    device = get_device(opt)
    print(f"[Device] {device}")

    batch_size = extra.precompute_batch_size if extra.precompute_batch_size is not None else int(getattr(opt, "batch_size", 8))
    num_workers = extra.precompute_num_workers if extra.precompute_num_workers is not None else int(getattr(opt, "num_workers", 0))
    pin_memory_raw = str2bool_local(extra.precompute_pin_memory)
    pin_memory = pin_memory_raw if pin_memory_raw is not None else bool(getattr(opt, "pin_memory", False))
    if device.type != "cuda":
        pin_memory = False

    cache_dir = Path(extra.patch_scores_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Cache dir] {cache_dir.resolve()}")
    print(f"[Precompute] batch_size={batch_size}, num_workers={num_workers}, pin_memory={pin_memory}")

    vit_attention = build_vit_attention(opt, device)
    print(f"[ViT weight source] {getattr(vit_attention, 'weight_source', None)}")

    for split in ["train", "val"]:
        dataset = build_dataset(
            root=getattr(opt, "data_root"),
            split=split,
            users=int(getattr(opt, "users")),
            image_size=int(getattr(opt, "image_size")),
        )
        print(f"[Dataset] split={split}, groups={len(dataset)}")

        payload = compute_split_scores(
            split=split,
            dataset=dataset,
            vit_attention=vit_attention,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        save_path = make_cache_path(cache_dir, split, opt)
        save_cache(save_path, split, payload, opt, vit_attention)

    print("[Done] Patch score precomputation finished.")


if __name__ == "__main__":
    main()
