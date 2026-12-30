
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from data_loader import create_dataset, load_dataframe

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models/dermahood_mobilenetv2.keras"
REPORT_DIR = PROJECT_DIR / "results/reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading test dataset...")
test_dataset = create_dataset("test")

# Match the preprocessing used during training.
test_dataset = test_dataset.map(
    lambda images, labels: (preprocess_input(images * 255.0), labels)
)

print("Generating predictions...")
probabilities = model.predict(test_dataset).ravel()

# The model uses sigmoid output. A probability >= 0.5 is classified as MEL.
predictions = (probabilities >= 0.5).astype(int)

test_df = load_dataframe("test")
true_labels = test_df["label"].to_numpy(dtype=int)

# Calculate test metrics.
accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions, zero_division=0)
recall = recall_score(true_labels, predictions, zero_division=0)
f1 = f1_score(true_labels, predictions, zero_division=0)
auc = roc_auc_score(true_labels, probabilities)

tn, fp, fn, tp = confusion_matrix(
    true_labels, predictions, labels=[0, 1]
).ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0.0

print("\n===== DERMAHOOD TEST RESULTS =====")
print(f"Test images: {len(true_labels)}")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1 score:    {f1:.4f}")
print(f"ROC-AUC:     {auc:.4f}")

print("\n===== CONFUSION MATRIX =====")
print("Rows = actual, columns = predicted")
print("                 Predicted NV   Predicted MEL")
print(f"Actual NV             {tn:4d}            {fp:4d}")
print(f"Actual MEL            {fn:4d}            {tp:4d}")

print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        true_labels,
        predictions,
        labels=[0, 1],
        target_names=["NV (benign nevi)", "MEL (melanoma)"],
        zero_division=0,
    )
)

# Save individual predictions for later analysis.
results = test_df.copy()
results["melanoma_probability"] = probabilities
results["predicted_label"] = predictions

predictions_path = REPORT_DIR / "test_predictions.csv"
results.to_csv(predictions_path, index=False)

# Save numerical metrics.
metrics_path = REPORT_DIR / "test_metrics.txt"

with open(metrics_path, "w") as file:
    file.write("DERMAHOOD TEST RESULTS\n")
    file.write(f"Test images: {len(true_labels)}\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"Specificity: {specificity:.4f}\n")
    file.write(f"F1 score: {f1:.4f}\n")
    file.write(f"ROC-AUC: {auc:.4f}\n")
    file.write(f"True negatives: {tn}\n")
    file.write(f"False positives: {fp}\n")
    file.write(f"False negatives: {fn}\n")
    file.write(f"True positives: {tp}\n")

print("\nSaved predictions to:", predictions_path)
print("Saved metrics to:", metrics_path)
