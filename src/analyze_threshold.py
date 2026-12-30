
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from data_loader import create_dataset, load_dataframe

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models/dermahood_mobilenetv2.keras"

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading validation dataset...")
dataset = create_dataset("validation")
ho
dataset = dataset.map(
    lambda images, labels: (preprocess_input(images * 255.0), labels)
)

print("Generating validation predictions...")
probabilities = model.predict(dataset).ravel()

actual = load_dataframe("validation")["label"].to_numpy(dtype=int)

print("\nValidation ROC-AUC:", round(
    roc_auc_score(actual, probabilities), 4
))

print("\nTHRESHOLD COMPARISON")
print("Threshold | Accuracy | Precision | Recall | F1")
print("-" * 55)

results = []

for threshold in np.arange(0.10, 0.96, 0.05):
    predicted = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(actual, predicted)
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

    print(
        f"{threshold:8.2f} | "
        f"{accuracy:8.3f} | "
        f"{precision:9.3f} | "
        f"{recall:6.3f} | "
        f"{f1:5.3f}"
    )

results_df = pd.DataFrame(results)
qualified = results_df[results_df["precision"] >= 0.90]

print("\nTHRESHOLDS WITH AT LEAST 90% PRECISION:")

if qualified.empty:
    print("No tested threshold reached 90% precision.")
else:
    print(
        qualified.sort_values("recall", ascending=False)
        .to_string(index=False)
    )

