import random
import torch
from torch.utils.data import Dataset
from torchvision import datasets


class MultiUserTinyImageNet(Dataset):
    def __init__(self, root, train=True, users=4, transform=None):
        self.users = users
        self.transform = transform

        split = 'train' if train else 'val'
        self.dataset = datasets.ImageFolder(root=f'{root}/{split}', transform=transform)

        self.length = len(self.dataset) // self.users

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        imgs = []
        labels = []

        # 方法1：固定连续分组
        start_idx = idx * self.users

        for i in range(self.users):
            img, label = self.dataset[start_idx + i]
            imgs.append(img)
            labels.append(label)

        imgs = torch.stack(imgs, dim=0)      # [M, C, H, W]
        labels = torch.tensor(labels)        # [M]

        return imgs, labels