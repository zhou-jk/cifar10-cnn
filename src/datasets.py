import torch
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms


def get_cifar10_dataloaders(batch_size: int = 128, num_workers: int = 2):
    """构建 CIFAR-10 的训练/验证/测试 DataLoader。"""
    # 数据预处理 & 增强
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2023, 0.1994, 0.2010]),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2023, 0.1994, 0.2010]),
    ])

    # 下载与加载 CIFAR-10
    train_dataset_full = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    # 划分训练集和验证集
    train_size = int(0.9 * len(train_dataset_full))  # 45000
    val_size = len(train_dataset_full) - train_size   # 5000
    train_dataset, val_dataset = random_split(train_dataset_full, [train_size, val_size])

    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    classes = train_dataset_full.classes
    return train_loader, val_loader, test_loader, classes
