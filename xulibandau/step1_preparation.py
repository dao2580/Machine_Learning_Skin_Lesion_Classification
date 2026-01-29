from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# =========================
# CONFIG (EDIT)
# =========================
DATASET_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\derm7pt\release_v0")
META_PATH   = DATASET_DIR / "meta" / "meta.csv"
IMAGE_DIR   = DATASET_DIR / "images"

OUT_DIR = Path("prepared_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
USE_DERM_ONLY = True  # True: dermoscopy, False: clinical

# =========================
# 1) LOAD META
# =========================
df = pd.read_csv(META_PATH)

# Check required columns
for col in ["derm", "clinic", "diagnosis"]:
    if col not in df.columns:
        raise ValueError(f"Missing column '{col}' in meta.csv. Available: {df.columns.tolist()}")

img_col = "derm" if USE_DERM_ONLY else "clinic"

# Keep only rows with image path
df = df[df[img_col].notna()].copy()
df[img_col] = df[img_col].astype(str).str.strip()

# Resolve to absolute path under IMAGE_DIR
df["img_rel"] = df[img_col]
df["img_path"] = df["img_rel"].apply(lambda rel: (IMAGE_DIR / Path(rel)))

# Keep only rows whose image file exists
df["img_exists"] = df["img_path"].apply(lambda p: p.is_file())
df = df[df["img_exists"]].copy()

# =========================
# 2) MAP DIAGNOSIS -> BINARY LABEL (FIXED)
# =========================
# Based on your meta.csv distribution:
# - All "melanoma (...)" are malignant
# - "melanoma metastasis" is malignant
# - "basal cell carcinoma" is malignant
# - Remaining diagnoses are benign
def map_label(diagnosis: str) -> int:
    d = str(diagnosis).strip().lower()
    if "melanoma" in d:
        return 1
    if "basal cell carcinoma" in d:
        return 1
    return 0

df["diagnosis_norm"] = df["diagnosis"].astype(str).str.strip().str.lower()
df["label"] = df["diagnosis"].apply(map_label)

# =========================
# 3) STRATIFIED SPLIT (70/10/20)
# =========================
train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    stratify=df["label"],
    random_state=RANDOM_STATE
)

train_df, val_df = train_test_split(
    train_df,
    test_size=0.125,  # 0.125 * 0.80 = 0.10
    stratify=train_df["label"],
    random_state=RANDOM_STATE
)

# =========================
# 4) SAVE OUTPUTS (FIXED FILENAMES)
# =========================
cols_to_save = ["img_rel", "img_path", "diagnosis", "label"]
if "case_num" in df.columns:
    cols_to_save = ["case_num"] + cols_to_save

train_df[cols_to_save].to_csv(OUT_DIR / "train_70.csv", index=False)
val_df[cols_to_save].to_csv(OUT_DIR / "val_10.csv", index=False)
test_df[cols_to_save].to_csv(OUT_DIR / "test_20.csv", index=False)

# =========================
# 5) SUMMARY
# =========================
summary = {
    "total_samples": int(len(df)),
    "train_samples": int(len(train_df)),
    "val_samples": int(len(val_df)),
    "test_samples": int(len(test_df)),
    "total_malignant": int(df["label"].sum()),
    "total_benign": int((df["label"] == 0).sum()),
    "train_malignant": int(train_df["label"].sum()),
    "val_malignant": int(val_df["label"].sum()),
    "test_malignant": int(test_df["label"].sum()),
}

print("=== STEP 1 SUMMARY ===")
for k, v in summary.items():
    print(f"{k}: {v}")

print("\nClass ratio (malignant %):")
print(f" - total: {summary['total_malignant'] / summary['total_samples'] * 100:.2f}%")
print(f" - train: {summary['train_malignant'] / summary['train_samples'] * 100:.2f}%")
print(f" - val  : {summary['val_malignant'] / summary['val_samples'] * 100:.2f}%")
print(f" - test : {summary['test_malignant'] / summary['test_samples'] * 100:.2f}%")

print("\nSaved to:", OUT_DIR.resolve())
print(" - train_70.csv")
print(" - val_10.csv")
print(" - test_20.csv")
