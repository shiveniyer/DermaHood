
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
)

# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "results" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "dermahood_mobilenetv2.keras"

EPOCHS = 8

# --------------------------------------------------
# 2. LOAD EXISTING DATASETS
# --------------------------------------------------

from data_loader import create_dataset

print("Loading datasets...")

train_ds = create_dataset("train")
val_ds = create_dataset("validation")

# The data loader scales pixels to 0-1.
# MobileNetV2 preprocessing expects pixel values
# in the 0-255 range before preprocessing.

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

# --------------------------------------------------
# 3. BUILD MOBILENETV2 MODEL
# --------------------------------------------------

print("Building MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Initially freeze the pretrained feature extractor.
base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ]
)

model.summary()

# --------------------------------------------------
# 4. HANDLE CLASS IMBALANCE
# --------------------------------------------------

# Label 0 = benign nevus
# Label 1 = melanoma

class_weights = {
    0: 0.583,
    1: 3.512,
}

# --------------------------------------------------
# 5. TRAINING CALLBACKS
# --------------------------------------------------

callbacks = [
    ModelCheckpoint(
        filepath=str(MODEL_PATH),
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
        str(REPORT_DIR / "training_history.csv")
    )
]

# --------------------------------------------------
# 6. TRAIN MODEL
# --------------------------------------------------

print("\nStarting CNN training...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# --------------------------------------------------
# 7. SAVE FINAL MODEL
# --------------------------------------------------

model.save(MODEL_PATH)

print("\nTraining finished!")
print("Model saved to:", MODEL_PATH)
print("Training history saved to:", REPORT_DIR / "training_history.csv")
