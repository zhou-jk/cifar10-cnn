import torch.nn as nn
import torch


class SimpleCNN(nn.Module):
    """用于 CIFAR-10 的简单 CNN 模型。"""

    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            # Conv block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32 -> 16

            # Conv block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16 -> 8

            # Conv block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)       # (N, 256, 1, 1)
        x = torch.flatten(x, 1)       # (N, 256)
        x = self.classifier(x)        # (N, num_classes)
        return x


def build_model(num_classes: int = 10, device: str | None = None) -> nn.Module:
    """构建并移动到对应 device 的模型。"""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleCNN(num_classes=num_classes).to(device)
    return model
