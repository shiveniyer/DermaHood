
from pathlib import Path

import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

LABELS_FILE = (
    PROJECT_DIR
    / "data/metadata/ISIC2018_Task3_Training_GroundTruth"
    / "ISIC2018_Task3_Training_GroundTruth.csv"
)

GROUPS_FILE = (
    PROJECT_DIR
    / "data/raw/ISIC2018_Task3_Training_LesionGroupings.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data/processed"
OUTPUT_FILE = OUTPUT_DIR / "binary_metadata.csv"

# Load original CSV files
labels = pd.read_csv(LABELS_FILE)
groups = pd.read_csv(GROUPS_FILE)

# Keep only melanoma and nevus examples
binary = labels.loc[
    (labels["MEL"] == 1) | (labels["NV"] == 1)
].copy()

# Assign numeric labels:
# MEL = 1
# NV = 0
binary["label"] = binary["MEL"].astype(int)

# Combine diagnosis labels and lesion information
metadata = binary.merge(
    groups,
    on="image",
    how="left",
    validate="one_to_one",
)

# Check data integrity
assert len(metadata) == len(binary)
assert metadata["lesion_id"].notna().all()
assert metadata["diagnosis_confirm_type"].notna().all()
assert metadata["image"].is_unique

# Add image filenames
metadata["filename"] = metadata["image"] + ".jpg"

# Select useful columns
metadata = metadata[
    [
        "image",
        "filename",
        "label",
        "lesion_id",
        "diagnosis_confirm_type",
    ]
]

# Save processed metadata
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
metadata.to_csv(OUTPUT_FILE, index=False)

# Display results
print("===== METADATA PREPARATION COMPLETE =====")
print("Output:", OUTPUT_FILE)
print("Total binary images:", len(metadata))
print("Melanoma images:", int((metadata["label"] == 1).sum()))
print("Nevus images:", int((metadata["label"] == 0).sum()))
print("Unique lesions:", metadata["lesion_id"].nunique())
print("Missing values:", int(metadata.isna().sum().sum()))

print("\nFirst 5 rows:")
print(metadata.head().to_string(index=False))
