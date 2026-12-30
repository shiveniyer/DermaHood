
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "results/reports"
FIGURE_DIR = PROJECT_DIR / "results/figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load test predictions.
df = pd.read_csv(REPORT_DIR / "test_predictions.csv")

actual = df["label"].to_numpy()
predicted = df["predicted_label"].to_numpy()
probabilities = df["melanoma_probability"].to_numpy()

# 1. Confusion matrix.
cm = confusion_matrix(actual, predicted, labels=[0, 1])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NV (Benign)", "MEL (Melanoma)"],
)

display.plot(values_format="d")
plt.title("DermaHood - Test Confusion Matrix")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=300)
plt.close()

# 2. ROC curve.
fpr, tpr, thresholds = roc_curve(actual, probabilities)
auc = roc_auc_score(actual, probabilities)

plt.figure()
plt.plot(fpr, tpr, label=f"MobileNetV2 (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("DermaHood - ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=300)
plt.close()

# 3. Training history.
history_path = REPORT_DIR / "training_history.csv"
history = pd.read_csv(history_path)

plt.figure()
plt.plot(history["epoch"], history["accuracy"], label="Training accuracy")
plt.plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "training_accuracy.png", dpi=300)
plt.close()

plt.figure()
plt.plot(history["epoch"], history["loss"], label="Training loss")
plt.plot(history["epoch"], history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURE_DIR / "training_loss.png", dpi=300)
plt.close()

print("Graphs successfully created:")
for file in sorted(FIGURE_DIR.glob("*.png")):
    print(file)
