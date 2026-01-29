from pathlib import Path
import pandas as pd

DATASET_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\derm7pt\release_v0")
META_PATH = DATASET_DIR / "meta" / "meta.csv"

TRAIN_IDX = DATASET_DIR / "meta" / "train_indexes.csv"
VALID_IDX = DATASET_DIR / "meta" / "valid_indexes.csv"
TEST_IDX  = DATASET_DIR / "meta" / "test_indexes.csv"

df = pd.read_csv(META_PATH)

train_idx = pd.read_csv(TRAIN_IDX).iloc[:,0].tolist()
valid_idx = pd.read_csv(VALID_IDX).iloc[:,0].tolist()
test_idx  = pd.read_csv(TEST_IDX).iloc[:,0].tolist()

n = len(df)
print("TOTAL:", n)
print("TRAIN:", len(train_idx), f"({len(train_idx)/n:.3%})")
print("VALID:", len(valid_idx), f"({len(valid_idx)/n:.3%})")
print("TEST :", len(test_idx),  f"({len(test_idx)/n:.3%})")

# (Optional) kiểm tra có overlap không
print("\nOverlap checks:")
print("train∩valid:", len(set(train_idx) & set(valid_idx)))
print("train∩test :", len(set(train_idx) & set(test_idx)))
print("valid∩test :", len(set(valid_idx) & set(test_idx)))
