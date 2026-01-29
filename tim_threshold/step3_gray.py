# step3_gray_threshold.py
# --------------------------------------------
# Stage 3: Unsupervised-ish segmentation using grayscale + threshold
# Input:  step2_outputs/{train,val,test}/(gray_256 OR clahe_rgb_256)
# Output: step3_outputs_gray/{train,val,test}/{mask,overlay,cluster_labelmap,debug}
#
# Key goals:
# - Reduce "full mask" cases
# - Handle black borders
# - Handle lesions that are darker OR brighter than skin (auto-choose)
# - Fill holes so "islands inside lesion" become lesion
#
# Requirements: numpy, opencv-python, pandas, tqdm
# --------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# =========================
# CONFIG
# =========================
STAGE2_DIR = Path("step2_outputs")          # input from your Step2
OUT_DIR = Path("step3_outputs_gray")        # output of this step
SPLITS = ["train", "val", "test"]

# Which input folder to use (auto-detect)
# Prefer gray_256 if exists; else use clahe_rgb_256 and convert to gray
PREFER_GRAY_FOLDER = "gray_256"
FALLBACK_RGB_FOLDER = "clahe_rgb_256"

# Border ignore (to remove black frame / vignette)
BORDER = 12  # try 10~20 if needed

# Morphology
KERNEL = (7, 7)
OPEN_IT = 1
CLOSE_IT = 1

# Area constraints (for picking best candidate)
MIN_AREA = 0.01   # 1%
MAX_AREA = 0.60   # 60% (over this is suspicious / likely full mask)

# If chosen mask still too large -> try fallback thresholds
HARD_FULL = 0.75  # >75% definitely wrong

# Debug saving: save some candidate masks
SAVE_DEBUG_CANDIDATES = True

# =========================
# HELPERS
# =========================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def list_images(split: str):
    # Try gray folder first
    gdir = STAGE2_DIR / split / PREFER_GRAY_FOLDER
    if gdir.exists():
        files = sorted(list(gdir.glob("*.png"))) + sorted(list(gdir.glob("*.jpg"))) + sorted(list(gdir.glob("*.jpeg")))
        if files:
            return files, "gray"
    # Fallback rgb
    rdir = STAGE2_DIR / split / FALLBACK_RGB_FOLDER
    files = sorted(list(rdir.glob("*.png"))) + sorted(list(rdir.glob("*.jpg"))) + sorted(list(rdir.glob("*.jpeg")))
    if files:
        return files, "rgb"
    return [], "none"

def read_gray(path: Path, mode: str) -> np.ndarray:
    if mode == "gray":
        g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        return g
    # rgb (BGR) -> gray
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return g

def inner_view(img: np.ndarray, border: int):
    h, w = img.shape[:2]
    y1, y2 = border, max(border + 1, h - border)
    x1, x2 = border, max(border + 1, w - border)
    return img[y1:y2, x1:x2], (y1, y2, x1, x2)

def apply_morph(mask01: np.ndarray) -> np.ndarray:
    m = (mask01.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL)
    if CLOSE_IT > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=CLOSE_IT)
    if OPEN_IT > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=OPEN_IT)
    return (m > 0)

def largest_cc(mask01: np.ndarray) -> np.ndarray:
    m = (mask01.astype(np.uint8) * 255)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask01
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (lab == best)

def fill_holes(mask01: np.ndarray) -> np.ndarray:
    m = (mask01.astype(np.uint8) * 255)
    h, w = m.shape
    ff = m.copy()
    ffmask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ffmask, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    filled = cv2.bitwise_or(m, holes)
    return (filled > 0)

def center_score(mask01: np.ndarray) -> float:
    h, w = mask01.shape
    cy, cx = h // 2, w // 2
    r = 16
    y1, y2 = max(0, cy - r), min(h, cy + r)
    x1, x2 = max(0, cx - r), min(w, cx + r)
    patch = mask01[y1:y2, x1:x2]
    return float(patch.mean())  # 0..1

def score_mask(mask01: np.ndarray) -> float:
    # Prefer: reasonable area, centered, large connected component
    area = float(mask01.mean())
    if area < MIN_AREA:
        return -1e9 + area
    if area > 0.95:
        return -1e9
    c = center_score(mask01)
    # Soft penalty if too big
    penalty = 0.0
    if area > MAX_AREA:
        penalty = (area - MAX_AREA) * 5.0
    # Score: center helps a lot, plus area not too small
    return (c * 2.5) + (min(area, MAX_AREA) * 1.0) - penalty

def make_overlay(gray: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    # Overlay red on grayscale
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = bgr.copy()
    overlay[mask01] = (0, 0, 255)  # red in BGR
    out = cv2.addWeighted(bgr, 0.65, overlay, 0.35, 0)
    return out

def candidate_masks(gray: np.ndarray) -> list:
    """
    Generate multiple candidate masks:
    - Otsu (dark / bright)
    - Quantile (dark / bright)
    Return list of dicts: {name, mask01, info}
    """
    cands = []
    inner, (y1, y2, x1, x2) = inner_view(gray, BORDER)
    inner_vals = inner.reshape(-1).astype(np.float32)

    # Otsu on inner
    # Need uint8 input
    otsu_thr, _ = cv2.threshold(inner, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # dark lesion => gray < thr
    m_dark = (gray < otsu_thr)
    m_bright = (gray > otsu_thr)

    cands.append({"name": f"otsu_dark<thr({otsu_thr:.1f})", "mask": m_dark})
    cands.append({"name": f"otsu_bright>thr({otsu_thr:.1f})", "mask": m_bright})

    # Quantiles (more stable)
    for q in [0.20, 0.30, 0.40]:
        thr_low = float(np.quantile(inner_vals, q))
        thr_high = float(np.quantile(inner_vals, 1.0 - q))
        cands.append({"name": f"q{int(q*100)}_dark<thr({thr_low:.1f})", "mask": (gray < thr_low)})
        cands.append({"name": f"q{int(q*100)}_bright>thr({thr_high:.1f})", "mask": (gray > thr_high)})

    # Apply border ignore (force outside inner = 0)
    for c in cands:
        m = c["mask"].copy()
        if BORDER > 0:
            m[:y1, :] = False
            m[y2:, :] = False
            m[:, :x1] = False
            m[:, x2:] = False
        c["mask"] = m

    return cands

def refine_pipeline(mask01: np.ndarray) -> np.ndarray:
    m = apply_morph(mask01)
    m = largest_cc(m)
    # Fill holes to include "skin islands inside lesion"
    m = fill_holes(m)
    # Light clean again
    m = apply_morph(m)
    m = largest_cc(m)
    return m

# =========================
# MAIN
# =========================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs = []

    for split in SPLITS:
        files, mode = list_images(split)
        if not files:
            print(f"[{split}] ERROR: no images found in "
                  f"{STAGE2_DIR / split / PREFER_GRAY_FOLDER} or {STAGE2_DIR / split / FALLBACK_RGB_FOLDER}")
            continue

        out_mask = OUT_DIR / split / "mask"
        out_overlay = OUT_DIR / split / "overlay"
        out_labelmap = OUT_DIR / split / "cluster_labelmap"
        out_debug = OUT_DIR / split / "debug"

        for d in [out_mask, out_overlay, out_labelmap, out_debug]:
            ensure_dir(d)

        print(f"\n[{split}] using mode={mode}, files={len(files)}")

        for img_path in tqdm(files, desc=f"{split}: threshold"):
            name = img_path.stem
            gray = read_gray(img_path, mode)
            if gray is None:
                logs.append((split, name, "read_fail", -1.0, ""))
                continue

            # Build candidates
            cands = candidate_masks(gray)

            # Refine each candidate & score
            best = None
            best_score = -1e18
            scored = []
            for c in cands:
                m = refine_pipeline(c["mask"])
                area = float(m.mean())
                sc = score_mask(m)
                scored.append((c["name"], sc, area, m))
                if sc > best_score:
                    best_score = sc
                    best = (c["name"], sc, area, m)

            chosen_name, chosen_score, chosen_area, chosen_mask = best

            # Anti-full-mask hard rule:
            # if still too huge, try taking "inverse" of that candidate AFTER refinement,
            # then refine again, pick if better.
            if chosen_area > HARD_FULL:
                inv = refine_pipeline(~chosen_mask)
                inv_area = float(inv.mean())
                inv_sc = score_mask(inv)
                if inv_sc > chosen_score:
                    chosen_name = "INV(" + chosen_name + ")"
                    chosen_score = inv_sc
                    chosen_area = inv_area
                    chosen_mask = inv

            # Logging cases
            issue = ""
            if chosen_area < MIN_AREA:
                issue = "mask_too_small"
            elif chosen_area > MAX_AREA:
                issue = "mask_too_large"
            if chosen_area > HARD_FULL:
                issue = "mask_full"

            if issue:
                logs.append((split, name, issue, chosen_area, chosen_name))

            # Save outputs
            cv2.imwrite(str(out_mask / f"{name}.png"), (chosen_mask.astype(np.uint8) * 255))

            ov = make_overlay(gray, chosen_mask)
            cv2.imwrite(str(out_overlay / f"{name}.png"), ov)

            labelmap = (chosen_mask.astype(np.uint8) * 255)
            cv2.imwrite(str(out_labelmap / f"{name}.png"), labelmap)

            # Debug: save top 2 candidate masks (optional)
            if SAVE_DEBUG_CANDIDATES:
                scored.sort(key=lambda x: x[1], reverse=True)
                for rank, (cand_name, sc, area, m) in enumerate(scored[:2], start=1):
                    cv2.imwrite(str(out_debug / f"{name}__cand{rank}.png"), (m.astype(np.uint8) * 255))
                # Write one small text file per image (cheap and useful)
                (out_debug / f"{name}.txt").write_text(
                    f"chosen={chosen_name}\nscore={chosen_score:.4f}\narea={chosen_area:.4f}\n"
                    + "\n".join([f"{i+1}. {scored[i][0]} | score={scored[i][1]:.4f} | area={scored[i][2]:.4f}"
                                 for i in range(min(6, len(scored)))])
                , encoding="utf-8")

    # Save logs
    if logs:
        df_log = pd.DataFrame(logs, columns=["split", "name", "issue", "area_ratio", "chosen_rule"])
        df_log.to_csv(OUT_DIR / "stage3_log.csv", index=False)
        print("\nSaved log:", (OUT_DIR / "stage3_log.csv").resolve(), "Issues:", len(df_log))
        print(df_log["issue"].value_counts())
    else:
        print("\nNo issues logged.")

    print("\nDone. Outputs at:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
