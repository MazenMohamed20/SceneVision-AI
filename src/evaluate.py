
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from model import create_model
from data_pipeline import create_dataloaders


# ==========================================
# 1. Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. Load Best Model
# ==========================================

def load_best_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    classes = checkpoint["classes"]

    model = create_model(num_classes=len(classes))

    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(DEVICE)
    model.eval()

    return model, classes, checkpoint


# ==========================================
# 3. Evaluate Model
# ==========================================

def evaluate():

    print("=" * 55)
    print("SceneVision AI - Model Evaluation")
    print("=" * 55)

    model, classes, checkpoint = load_best_model()

    _, _, test_loader, _ = create_dataloaders()

    print("Device:", DEVICE)
    print("Best Training Epoch:", checkpoint["epoch"])
    print("Classes:", classes)
    print("Testing Images:", len(test_loader.dataset))

    all_predictions = []
    all_labels = []

    # Inference
    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(labels.tolist())

    # Metrics
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(classes)))
    )

    # Print results
    print("\nTest Accuracy:")
    print(f"{accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    # Save report
    report_path = OUTPUT_DIR / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(matrix))

    # Plot confusion matrix
    plt.figure(figsize=(10, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title("SceneVision AI - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nEvaluation Completed!")
    print("Report:", report_path)
    print("Confusion Matrix:", OUTPUT_DIR / "confusion_matrix.png")

    print("=" * 55)


if __name__ == "__main__":
    evaluate()
