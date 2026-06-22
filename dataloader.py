from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import MultiUserTinyImageNet


def get_dataloader(
        root='./data/tiny-imagenet-200',
        users=4,
        batch_size=8,
        num_workers=0,
        pin_memory=False,
        image_size=64
):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5),
                             (0.5, 0.5, 0.5))
    ])

    train_set = MultiUserTinyImageNet(
        root=root,
        train=True,
        users=users,
        transform=train_transform
    )

    test_set = MultiUserTinyImageNet(
        root=root,
        train=False,
        users=users,
        transform=test_transform
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    train_loader = DataLoader(
        train_set,
        shuffle=True,
        drop_last=True,
        **loader_kwargs
    )

    test_loader = DataLoader(
        test_set,
        shuffle=False,
        drop_last=False,
        **loader_kwargs
    )

    return train_loader, test_loader