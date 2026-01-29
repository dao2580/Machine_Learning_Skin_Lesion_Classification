import json
from pathlib import Path
from typing import Optional, List, Tuple

import pandas as pd
import cv2
from PIL import Image
from tqdm import tqdm

# =========================
# 0) CONFIG - EDIT THESE
# =========================
DATASET_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\derm7pt\release_v0")

META_PATH = DATASET_DIR / "meta/meta.csv"
IMAGE_DIR = DATASET_DIR / "images"

# Output folder
OUT_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\ketquacheck")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# If you want ONLY dermoscopy images, set this to True
USE_DERM_ONLY = True   # dermoscopy
# If False, it will prefer derm if exists else fallback clinic

# How many images to validate (None = all)
MAX_VALIDATE = None  # e.g., 300 for quick test

# Candidate columns
CANDIDATE_DERM_COLS = ["derm", "dermoscopy", "dermoscopic", "dermoscopic_path"]
CANDIDATE_CLINIC_COLS = ["clinic", "clinical", "clinical_path"]
CANDIDATE_DIAG_COLS = ["diagnosis", "dx", "label", "class"]

# =========================
# 1) HELPERS
# =========================

def to_jsonable(obj):
    """Convert numpy/pandas scalars & nested structures to JSON-serializable Python types."""
    import numpy as np
    import pandas as pd

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)

    # pandas NA
    if obj is pd.NA:
        return None

    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]

    return obj

def guess_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def try_read_image_cv2(path: Path) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
    try:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            return False, None
        if img.ndim == 2:
            h, w = img.shape
            return True, (h, w, 1)
        if img.ndim == 3:
            h, w, c = img.shape
            return True, (h, w, c)
        return False, None
    except Exception:
        return False, None

def pil_verify(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False

def safe_str(x) -> str:
    return "" if pd.isna(x) else str(x)

def resolve_image_path(rel_like: str) -> Path:
    """
    rel_like can be:
      - "A1l/xxx.jpg"  (most common in Derm7pt)
      - already absolute path (rare)
    """
    s = safe_str(rel_like).strip()
    if not s:
        return Path("")

    p = Path(s)

    # absolute path
    if p.is_absolute() and p.is_file():
        return p

    # relative under dataset dir
    cand1 = DATASET_DIR / p
    if cand1.is_file():
        return cand1

    # relative under images dir
    cand2 = IMAGE_DIR / p
    if cand2.is_file():
        return cand2

    # if missing extension, try common extensions
    if p.suffix == "":
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]:
            cand = IMAGE_DIR / (s + ext)
            if cand.is_file():
                return cand

    # best guess (may not exist)
    return IMAGE_DIR / p

# =========================
# 2) LOAD META
# =========================
if not META_PATH.is_file():
    raise FileNotFoundError(f"meta.csv not found at: {META_PATH}")

df = pd.read_csv(META_PATH)

derm_col = guess_column(df, CANDIDATE_DERM_COLS)
clinic_col = guess_column(df, CANDIDATE_CLINIC_COLS)
diag_col = guess_column(df, CANDIDATE_DIAG_COLS)

if derm_col is None and clinic_col is None:
    raise ValueError(
        f"Could not find derm/clinic columns.\nColumns are: {list(df.columns)}\n"
        f"Try setting CANDIDATE_DERM_COLS / CANDIDATE_CLINIC_COLS."
    )

# Choose which column to use as image source
if USE_DERM_ONLY:
    if derm_col is None:
        raise ValueError("USE_DERM_ONLY=True but no 'derm' column found in meta.csv.")
    img_col = derm_col
else:
    img_col = derm_col if derm_col is not None else clinic_col

summary_lines = []
summary_lines.append(f"Meta path: {META_PATH.resolve()}")
summary_lines.append(f"Image dir: {IMAGE_DIR.resolve()}")
summary_lines.append(f"Rows in meta: {len(df):,}")
summary_lines.append(f"Columns: {list(df.columns)}")
summary_lines.append(f"Using image column: {img_col}")
summary_lines.append(f"Diagnosis column: {diag_col}")

# =========================
# 3) BASIC META CHECKS
# =========================
meta_report = {}
meta_report["missing_values_per_column"] = df.isna().sum().to_dict()

empty_counts = {}
for c in df.columns:
    if df[c].dtype == object:
        empty_counts[c] = (df[c].astype(str).str.strip() == "").sum()
meta_report["empty_string_counts"] = empty_counts

# Duplicates on chosen image column
dup_mask = df[img_col].astype(str).duplicated(keep=False)
dups = df.loc[dup_mask, [img_col] + ([diag_col] if diag_col else [])].copy()
if len(dups) > 0:
    dups.to_csv(OUT_DIR / "duplicates.csv", index=False)
summary_lines.append(f"Duplicate entries by {img_col}: {len(dups):,}")

# Diagnosis distribution
if diag_col:
    meta_report["diagnosis_distribution"] = df[diag_col].value_counts(dropna=False).to_dict()

# =========================
# 4) FILE EXISTENCE CHECK
# =========================
paths = []
exists = []
for v in df[img_col].tolist():
    p = resolve_image_path(v)
    paths.append(str(p))
    exists.append(p.is_file())

df_paths = df.copy()
df_paths["resolved_path"] = paths
df_paths["file_exists"] = exists

missing_df = df_paths.loc[~df_paths["file_exists"], [img_col, "resolved_path"] + ([diag_col] if diag_col else [])]
if len(missing_df) > 0:
    missing_df.to_csv(OUT_DIR / "missing_images.csv", index=False)
summary_lines.append(f"Missing image files: {len(missing_df):,} (missing_images.csv)")

# =========================
# 5) IMAGE DECODE / CORRUPTION CHECK
# =========================
to_check = df_paths[df_paths["file_exists"]].copy()

if MAX_VALIDATE is not None:
    to_check = to_check.sample(min(MAX_VALIDATE, len(to_check)), random_state=42).reset_index(drop=True)
    summary_lines.append(f"Validation subset size: {len(to_check):,} (MAX_VALIDATE={MAX_VALIDATE})")
else:
    summary_lines.append(f"Validation size: {len(to_check):,} (all existing images)")

bad_rows = []
size_rows = []

for _, row in tqdm(to_check.iterrows(), total=len(to_check), desc="Validating images"):
    p = Path(row["resolved_path"])

    ok_cv2, shape = try_read_image_cv2(p)
    ok_pil = pil_verify(p)

    ok = ok_cv2 and ok_pil
    if not ok:
        bad_rows.append({
            "img_value": row[img_col],
            "resolved_path": str(p),
            "cv2_ok": ok_cv2,
            "pil_verify_ok": ok_pil,
        })
        continue

    h, w, c = shape
    size_rows.append({
        "img_value": row[img_col],
        "resolved_path": str(p),
        "height": h,
        "width": w,
        "channels": c,
    })

bad_df = pd.DataFrame(bad_rows)
if len(bad_df) > 0:
    bad_df.to_csv(OUT_DIR / "bad_images.csv", index=False)
summary_lines.append(f"Unreadable/corrupt images: {len(bad_df):,} (bad_images.csv)")

sizes_df = pd.DataFrame(size_rows)
if len(sizes_df) > 0:
    sizes_df.to_csv(OUT_DIR / "stats_sizes.csv", index=False)

    stats = {}
    for col in ["height", "width", "channels"]:
        stats[col] = {
            "min": int(sizes_df[col].min()),
            "max": int(sizes_df[col].max()),
            "mean": float(sizes_df[col].mean()),
            "median": float(sizes_df[col].median()),
        }
    meta_report["image_size_stats"] = stats

    weird_channels = sizes_df[~sizes_df["channels"].isin([1, 3, 4])]
    if len(weird_channels) > 0:
        weird_channels.to_csv(OUT_DIR / "weird_channels.csv", index=False)
        summary_lines.append(f"Weird channel images: {len(weird_channels):,} (weird_channels.csv)")

    h_lo, h_hi = sizes_df["height"].quantile([0.01, 0.99]).tolist()
    w_lo, w_hi = sizes_df["width"].quantile([0.01, 0.99]).tolist()
    outliers = sizes_df[
        (sizes_df["height"] < h_lo) | (sizes_df["height"] > h_hi) |
        (sizes_df["width"] < w_lo)  | (sizes_df["width"] > w_hi)
    ]
    if len(outliers) > 0:
        outliers.to_csv(OUT_DIR / "size_outliers.csv", index=False)
        summary_lines.append(f"Size outliers (1%-99% rule): {len(outliers):,} (size_outliers.csv)")

# =========================
# 6) SAVE SUMMARY
# =========================
meta_report_path = OUT_DIR / "meta_report.json"
summary_path = OUT_DIR / "audit_summary.txt"

meta_report_path.write_text(json.dumps(to_jsonable(meta_report), indent=2), encoding="utf-8")

summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

print("DEBUG PATH CHECK")
print("META_PATH:", META_PATH, "exists:", META_PATH.exists())
print("IMAGE_DIR:", IMAGE_DIR, "exists:", IMAGE_DIR.exists())
print("OUT_DIR:", OUT_DIR, "exists:", OUT_DIR.exists())

print("\n" + "\n".join(summary_lines))
print(f"\nSaved:\n- {meta_report_path.resolve()}\n- {summary_path.resolve()}\n- CSVs in {OUT_DIR.resolve()}")
