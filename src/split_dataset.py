import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv("data/processed/binary_metadata.csv").reset_index(drop=True)

# Assign each image to one of 20 stratified, lesion-grouped folds.
splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=42
)

fold_id = np.full(len(df), -1, dtype=int)

for fold, (_, test_idx) in enumerate(
    splitter.split(df, df["label"], groups=df["lesion_id"])
):
    fold_id[test_idx] = fold

assert (fold_id >= 0).all(), "Some images were not assigned to a fold."

# Combine folds into approximately 70% / 15% / 15%.
train = df[fold_id < 14].copy()
validation = df[(fold_id >= 14) & (fold_id < 17)].copy()
test = df[fold_id >= 17].copy()

# Verify that no lesion appears in multiple sets.
train_ids = set(train["lesion_id"])
val_ids = set(validation["lesion_id"])
test_ids = set(test["lesion_id"])

assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)

# Save the three datasets.
train.to_csv("data/processed/train.csv", index=False)
validation.to_csv("data/processed/validation.csv", index=False)
test.to_csv("data/processed/test.csv", index=False)

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test),
]:
    print(
        f"{name}: {len(part)} images | "
        f"{part['lesion_id'].nunique()} lesions | "
        f"MEL: {(part['label'] == 1).sum()} | "
        f"NV: {(part['label'] == 0).sum()} | "
        f"{len(part) / len(df) * 100:.1f}%"
    )

print("\nLesion overlap checks: ALL PASSED")
print("Dataset splits saved successfully.")
