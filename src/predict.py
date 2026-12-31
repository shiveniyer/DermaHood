from pathlib import Path
import argparse
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = Path("models/dermahood_mobilenetv2_finetuned.keras")
IMAGE_SIZE = (224, 224)
THRESHOLD = 0.50


def load_image(image_path):
    image_bytes = tf.io.read_file(str(image_path))
    image = tf.image.decode_jpeg(image_bytes, channels=3)

    image = tf.image.resize_with_pad(
        image,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1]
    )

    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    image = tf.expand_dims(image, axis=0)

    return image


def predict(image_path):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = tf.keras.models.load_model(MODEL_PATH)

    image = load_image(image_path)

    score = float(model.predict(image, verbose=0)[0][0])

    if score >= THRESHOLD:
        prediction = "MEL"
    else:
        prediction = "NV"

    print("\nDermaHood CNN Prediction")
    print("-----------------------")
    print(f"Image: {image_path.name}")
    print(f"Predicted class: {prediction}")
    print(f"Melanoma model score: {score:.4f}")
    print(f"Threshold: {THRESHOLD:.2f}")
    print("\nResearch demonstration only. Not a medical diagnosis.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the DermaHood CNN on an image."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to the image to classify"
    )

    args = parser.parse_args()
    predict(args.image)