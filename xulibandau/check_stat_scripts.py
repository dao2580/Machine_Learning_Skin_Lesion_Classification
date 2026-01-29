from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# =========================
# CONFIG (EDIT IF NEEDED)
# =========================
SPLITS = ["train", "val", "test"]

# Your folders (adjust names to your actual outputs)
MASK_ROOT = Path("step3_outputs")       # contains split/mask/*.png
CLAHE_ROOT = Path("step2_outputs")     # contains split/clahe_rgb_256/* (optional)

# If you don't have clahe_rgb_256 saved, set this to prepared_data CSVs:
USE_FALLBACK_FROM_CSV = True
CSV_ROOT = Path("prepared_data")        # train_70.csv, val_10.csv, test_20.csv

IMG_SIZE = (256, 256)  # expected

OUT_DIR = Path("stat_scripts_outputs")
OUT_DIR.mkdir(exist_ok=True)

# thresholds just for ranking failures (not final)
FULL_MASK_THR = 0.95
TINY_MASK_THR = 0.01

# =========================
# HELPERS
# =========================
def find_image_for_mask(split: str, base_stem: str, fallback_map: dict | None):
    """
    Return BGR image (256x256) corresponding to mask filename stem.
    Try:
      1) stage1_outputs/<split>/clahe_rgb_256/<something matching stem>
      2) fallback_map[stem] -> original path from CSV -> resize
    """
    clahe_dir = CLAHE_ROOT / split / "clahe_rgb_256"
    if clahe_dir.exists():
        # search exact match by stem
        for ext in ["png", "jpg", "jpeg"]:
            p = clahe_dir / f"{base_stem}.{ext}"
            if p.exists():
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                return img

    if fallback_map is not None and base_stem in fallback_map:
        img_path = fallback_map[base_stem]
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        return img

    return None

def load_fallback_map(split: str):
    if not USE_FALLBACK_FROM_CSV:
        return None

    if split == "train":
        csv_path = CSV_ROOT / "train_70.csv"
    elif split == "val":
        csv_path = CSV_ROOT / "val_10.csv"
    else:
        csv_path = CSV_ROOT / "test_20.csv"

    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    # Your mask filenames were created from npz stem (parent__filename_without_ext)
    # In earlier scripts: npz stem == Path(name).stem where name = parent__filename.ext
    # We will create the same stem from img_path:
    mapping = {}
    for p in df["img_path"].astype(str).tolist():
        pp = Path(p)
        stem = f"{pp.parent.name}__{pp.stem}"
        mapping[stem] = str(pp)
    return mapping

def mask_border_touch_ratio(mask01: np.ndarray) -> float:
    h, w = mask01.shape
    border = np.zeros_like(mask01, dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    if mask01.sum() == 0:
        return 0.0
    return float((mask01 & border).sum()) / float(mask01.sum())

def count_components(mask01: np.ndarray) -> int:
    m = (mask01.astype(np.uint8) * 255)
    n, _, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return int(max(0, n - 1))  # exclude background

def compute_Lab_stats(bgr: np.ndarray, mask01: np.ndarray):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    A = lab[:, :, 1]
    B = lab[:, :, 2]

    inside = mask01
    outside = ~mask01

    def safe_mean(arr, m):
        if m.sum() == 0:
            return np.nan
        return float(arr[m].mean())

    stats = {
        "mean_L_in": safe_mean(L, inside),
        "mean_L_out": safe_mean(L, outside),
        "mean_A_in": safe_mean(A, inside),
        "mean_A_out": safe_mean(A, outside),
        "mean_B_in": safe_mean(B, inside),
        "mean_B_out": safe_mean(B, outside),
    }
    # useful deltas
    stats["delta_L_out_in"] = stats["mean_L_out"] - stats["mean_L_in"]
    stats["delta_A_in_out"] = stats["mean_A_in"] - stats["mean_A_out"]
    stats["delta_B_in_out"] = stats["mean_B_in"] - stats["mean_B_out"]
    return stats

# =========================
# MAIN
# =========================
def main():
    rows = []
    missing_imgs = []

    for split in SPLITS:
        mask_dir = MASK_ROOT / split / "mask"
        if not mask_dir.exists():
            print(f"[{split}] missing mask dir: {mask_dir}")
            continue

        fallback_map = load_fallback_map(split)

        mask_files = sorted(mask_dir.glob("*.png"))
        print(f"[{split}] masks: {len(mask_files)}")

        for mp in tqdm(mask_files, desc=f"{split}: analyze"):
            base_stem = mp.stem  # e.g. A2l__Ab123
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            mask01 = (mask > 127)

            h, w = mask01.shape
            area_ratio = float(mask01.mean())
            border_ratio = mask_border_touch_ratio(mask01)
            n_cc = count_components(mask01)

            img = find_image_for_mask(split, base_stem, fallback_map)
            if img is None:
                missing_imgs.append((split, base_stem, str(mp)))
                stats = {k: np.nan for k in [
                    "mean_L_in","mean_L_out","mean_A_in","mean_A_out","mean_B_in","mean_B_out",
                    "delta_L_out_in","delta_A_in_out","delta_B_in_out"
                ]}
            else:
                # ensure correct size
                if (img.shape[1], img.shape[0]) != IMG_SIZE:
                    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
                stats = compute_Lab_stats(img, mask01)

            # failure score (for ranking)
            fail_score = 0.0
            if area_ratio > FULL_MASK_THR:
                fail_score += 2.0
            if area_ratio < TINY_MASK_THR:
                fail_score += 2.0
            if border_ratio > 0.10:
                fail_score += 1.0
            if n_cc >= 3:
                fail_score += 1.0
            # if delta_L_out_in is negative => inside brighter than outside (weird for many lesions)
            if not np.isnan(stats["delta_L_out_in"]) and stats["delta_L_out_in"] < 0:
                fail_score += 0.5

            rows.append({
                "split": split,
                "file_stem": base_stem,
                "mask_path": str(mp),
                "mask_area_ratio": area_ratio,
                "border_touch_ratio": border_ratio,
                "num_components": n_cc,
                **stats,
                "fail_score": fail_score,
            })

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "mask_stats.csv"
    df.to_csv(out_csv, index=False)

    # Summary text
    summary_lines = []
    summary_lines.append(f"Total masks analyzed: {len(df)}")
    if len(df) > 0:
        summary_lines.append(f"mask_area_ratio: mean={df['mask_area_ratio'].mean():.4f}, "
                             f"median={df['mask_area_ratio'].median():.4f}")
        summary_lines.append(f"full masks (> {FULL_MASK_THR}): {(df['mask_area_ratio'] > FULL_MASK_THR).sum()}")
        summary_lines.append(f"tiny masks (< {TINY_MASK_THR}): {(df['mask_area_ratio'] < TINY_MASK_THR).sum()}")
        summary_lines.append(f"many-components (>=3): {(df['num_components'] >= 3).sum()}")

        # top fails
        top = df.sort_values("fail_score", ascending=False).head(30)
        top.to_csv(OUT_DIR / "top_fail_cases.csv", index=False)
        summary_lines.append("Saved top_fail_cases.csv (top 30 by fail_score)")

        # per split counts
        for sp in SPLITS:
            sub = df[df["split"] == sp]
            if len(sub):
                summary_lines.append(f"[{sp}] n={len(sub)}, full={(sub['mask_area_ratio']>FULL_MASK_THR).sum()}, "
                                     f"tiny={(sub['mask_area_ratio']<TINY_MASK_THR).sum()}")

    if missing_imgs:
        pd.DataFrame(missing_imgs, columns=["split","file_stem","mask_path"]).to_csv(
            OUT_DIR / "missing_images_for_stats.csv", index=False
        )
        summary_lines.append(f"Missing images for LAB stats: {len(missing_imgs)} "
                             f"(saved missing_images_for_stats.csv)")

    (OUT_DIR / "mask_stats_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n".join(summary_lines))
    print("\nSaved:", out_csv.resolve())
    print("Saved:", (OUT_DIR / "mask_stats_summary.txt").resolve())
    print("Saved:", (OUT_DIR / "top_fail_cases.csv").resolve())

if __name__ == "__main__":
    main()
