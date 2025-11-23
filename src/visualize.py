from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np


def plot_curves(train_losses, val_losses, train_accuracies, val_accuracies, num_epochs, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 损失曲线
    plt.figure()
    plt.plot(range(1, num_epochs + 1), train_losses, label="Train Loss")
    plt.plot(range(1, num_epochs + 1), val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    # 准确率曲线
    plt.figure()
    plt.plot(range(1, num_epochs + 1), train_accuracies, label="Train Acc")
    plt.plot(range(1, num_epochs + 1), val_accuracies, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "acc_curve.png")
    plt.close()


def imshow(img, mean=None, std=None):
    if mean is None:
        mean = [0.4914, 0.4822, 0.4465]
    if std is None:
        std = [0.2023, 0.1994, 0.2010]

    img = img.cpu()
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    img = img * std + mean
    img = img.clamp(0, 1)
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis("off")


def plot_confusion_matrix(model, loader, classes, device, output_dir: str | Path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title("Confusion Matrix on CIFAR-10 Test Set")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()


def plot_sample_predictions(model, loader, classes, device, output_dir: str | Path, num_samples: int = 8):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataiter = iter(loader)
    images, labels = next(dataiter)
    images, labels = images.to(device), labels.to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(images)
        _, predicted = outputs.max(1)

    num_samples = min(num_samples, images.size(0))

    plt.figure(figsize=(10, 5))
    for i in range(num_samples):
        plt.subplot(2, (num_samples + 1) // 2, i + 1)
        imshow(images[i])
        plt.title(
            f"Pred: {classes[predicted[i].item()]}\nTrue: {classes[labels[i].item()]}"
        )
    plt.tight_layout()
    plt.savefig(output_dir / "sample_predictions.png")
    plt.close()
