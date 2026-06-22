from torch.utils.data import DataLoader
from torchvision import transforms

from dataset_patch_scores import MultiUserTinyImageNetCachedPatchScores


def get_dataloader_with_cached_patch_scores(
    root="./data/tiny-imagenet-200",
    users=4,
    batch_size=8,
    num_workers=0,
    pin_memory=False,
    image_size=64,
    patch_scores_dir="./precomputed_patch_scores",
    tx_patch_grid=8,
    vit_model_name="deit_tiny_patch16_224.fb_in1k",
    prefetch_factor=2,
):
    """
    返回:
        train_loader, test_loader

    每个 batch:
        imgs: [B,U,3,H,W]
        labels: [B,U]
        patch_scores: [B,U,P]
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5)),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5)),
    ])

    train_set = MultiUserTinyImageNetCachedPatchScores(
        root=root,
        train=True,
        users=users,
        transform=train_transform,
        patch_scores_dir=patch_scores_dir,
        image_size=image_size,
        tx_patch_grid=tx_patch_grid,
        vit_model_name=vit_model_name,
    )

    test_set = MultiUserTinyImageNetCachedPatchScores(
        root=root,
        train=False,
        users=users,
        transform=test_transform,
        patch_scores_dir=patch_scores_dir,
        image_size=image_size,
        tx_patch_grid=tx_patch_grid,
        vit_model_name=vit_model_name,
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = int(prefetch_factor)

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_set,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    return train_loader, test_loader
