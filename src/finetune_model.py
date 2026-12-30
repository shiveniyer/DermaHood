
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
)

from data_loader import create_dataset

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "results" / "reports"

BASELINE_PATH = MODEL_DIR / "dermahood_mobilenetv2.keras"
FINETUNED_PATH = MODEL_DIR / "dermahood_mobilenetv2_finetuned.keras"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EPOCHS = 8
LEARNING_RATE = 0.00001

# Load datasets
print("Loading datasets...")

train_ds = create_dataset("train")
val_ds = create_dataset("validation")

def prepare_for_mobilenet(images, labels):
    images = preprocess_input(images * 255.0)
    return images, labels

train_ds = train_ds.map(
    prepare_for_mobilenet,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_ds = val_ds.map(
    prepare_for_mobilenet,
    num_parallel_calls=tf.data.AUTOTUNE
)

# Load the original model
print("Loading baseline model...")

model = tf.keras.models.load_model(BASELINE_PATH)

# Find the MobileNetV2 feature extractor
base_model = next(
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
)

# Unfreeze the feature extractor
base_model.trainable = True

# Freeze everything except the last 30 layers.
# Keep Batch Normalization layers frozen.
for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers[-30:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

print("Trainable base-model layers:",
      sum(layer.trainable for layer in base_model.layers))

# Recompile with a low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ]
)

# Callbacks
callbacks = [
    ModelCheckpoint(
        filepath=str(FINETUNED_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=1,
        verbose=1
    ),
    CSVLogger(
        str(REPORT_DIR / "finetuning_history.csv")
    )
]

# Train
print("\nStarting fine-tuning...\n")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight={
        0: 0.583,
        1: 3.512,
    },
    callbacks=callbacks
)

# Save separately from the baseline
model.save(FINETUNED_PATH)

print("\nFine-tuning finished!")
print("New model:", FINETUNED_PATH)
print("History:", REPORT_DIR / "finetuning_history.csv")
