from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


# --------------------------------------------------
# 1. PROJECT SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = PROJECT_DIR / "data/raw/ISIC2018_Task3_Training_Input"
PROCESSED_DIR = PROJECT_DIR / "data/processed"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


# --------------------------------------------------
# 2. LOAD DATASET INFORMATION
# --------------------------------------------------

def load_dataframe(split):
    """Load one of the prepared dataset splits."""

    if split not in {"train", "validation", "test"}:
        raise ValueError("Invalid dataset split.")

    csv_path = PROCESSED_DIR / f"{split}.csv"

    return pd.read_csv(csv_path)


# --------------------------------------------------
# 3. LOAD AND PREPROCESS INDIVIDUAL IMAGES
# --------------------------------------------------

def load_image(filename, label):
    """Load, resize, and normalize one image."""

    image_path = tf.strings.join(
        [str(IMAGE_DIR) + "/", filename]
    )

    image = tf.io.read_file(image_path)
    image = tf.io.decode_jpeg(image, channels=3)

    # Resize while preserving the original aspect ratio.
    image = tf.image.resize_with_pad(
        image,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1]
    )

    # Convert pixel values from 0-255 to 0-1.
    image = tf.cast(image, tf.float32) / 255.0

    label = tf.cast(label, tf.float32)

    return image, label


# --------------------------------------------------
# 4. CREATE BATCHED DATASETS
# --------------------------------------------------

def create_dataset(split):
    """Create a TensorFlow dataset from a CSV split."""

    df = load_dataframe(split)

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            df["filename"].astype(str).values,
            df["label"].values.astype(np.float32),
        )
    )

    # Shuffle training images only.
    if split == "train":
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=42,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# --------------------------------------------------
# 5. TEST THE IMAGE LOADER
# --------------------------------------------------

if __name__ == "__main__":

    for split in ["train", "validation", "test"]:

        dataset = create_dataset(split)

        images, labels = next(iter(dataset))

        print(f"\n{split.upper()}")
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

        print(
            "Pixel range:",
            float(tf.reduce_min(images)),
            "to",
            float(tf.reduce_max(images))
        )
