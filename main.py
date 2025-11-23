from pathlib import Path

from src.train import run_training
from src.visualize import plot_curves, plot_confusion_matrix, plot_sample_predictions


def main():
    output_dir = Path("./outputs")

    result = run_training(
        num_epochs=50,
        batch_size=128,
        learning_rate=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        step_size=20,
        gamma=0.1,
        output_dir=output_dir,
    )

    plot_curves(
        result["train_losses"],
        result["val_losses"],
        result["train_accuracies"],
        result["val_accuracies"],
        num_epochs=50,
        output_dir=output_dir,
    )

    plot_confusion_matrix(
        model=result["model"],
        loader=result["test_loader"],
        classes=result["classes"],
        device=result["device"],
        output_dir=output_dir,
    )

    plot_sample_predictions(
        model=result["model"],
        loader=result["test_loader"],
        classes=result["classes"],
        device=result["device"],
        output_dir=output_dir,
        num_samples=8,
    )


if __name__ == "__main__":
    main()
