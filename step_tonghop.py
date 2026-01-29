# step3_gmm_k3_superpixel.py
# ------------------------------------------------------------
# Pipeline "best effort" for Derm7pt clustering (UNSUPERVISED):
# CLAHE RGB (from step2) -> valid/FOV mask -> SLIC superpixels
# -> GMM k=3 on superpixel features -> pick top-2 lesion clusters
# -> postprocess -> conditional hole filling -> save outputs + stats
#
# Outputs:
# out_step3_gmm_k3/{split}/
#   clusters/            (cluster1/2/3 masked RGB like report)
#   lesion_mask/         (binary mask 0/255)
#   overlay/             (red overlay)
#   labelmap/            (label image)
#   run_log.csv, mask_stats.csv
# ------------------------------------------------------------

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import cv2
import numpy as np

# sklearn
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# scikit-image (for SLIC)
try:
    from skimage.segmentation import slic
    from skimage.util import img_as_float
except Exception as e:
    raise ImportError(
        "Thiếu scikit-image (skimage). Cài: pip install scikit-image\n"
        f"Chi tiết lỗi: {e}"
    )

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------

@dataclass
class Config:
    # Input root: step2 outputs from your preprocessing
    step2_root: Path = Path("step2_outputs")

    # Folder name inside each split containing images
    img_subdir: str = "clahe_rgb_256"

    # Output root
    out_root: Path = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step_tonghop_outputs")

    # Splits to process
    splits: Tuple[str, ...] = ("train", "val", "test")

    # Image extensions
    exts: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")

    # SLIC params (256x256: 250~600 segments typical)
    slic_n_segments: int = 450
    slic_compactness: float = 12.0
    slic_sigma: float = 1.0

    # GMM params
    k: int = 3
    gmm_covariance_type: str = "full"
    gmm_reg_covar: float = 1e-6
    random_state: int = 42
    max_iter: int = 200

    # Valid/FOV mask params
    valid_thresh: int = 15         # threshold on grayscale to remove black border
    valid_erode: int = 7           # shrink border a bit (odd)
    valid_min_area_ratio: float = 0.15  # if valid area too small => fallback to full image

    # Postprocessing
    open_ksize: int = 3
    close_ksize: int = 9

    # Conditional hole filling
    hole_max_frac_of_lesion: float = 0.25  # fill hole if hole_area <= frac * lesion_area
    keep_largest_cc: bool = True

    # Auto-fail guardrails (used only for logging, not hard stop)
    fail_area_small: float = 0.002    # <0.2%
    fail_area_large: float = 0.85     # >85%

    # Overlay
    overlay_alpha: float = 0.35


CFG = Config()


# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def list_images(folder: Path, exts: Tuple[str, ...]) -> List[Path]:
    if not folder.exists():
        return []
    files = []
    for ext in exts:
        files += sorted(folder.rglob(f"*{ext}"))
    return files


def imread_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Không đọc được ảnh: {path}")
    return img


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def largest_connected_component(mask01: np.ndarray) -> np.ndarray:
    """mask01: 0/1 uint8"""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    if num <= 1:
        return mask01.astype(np.uint8)
    # skip background at index 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    out = (labels == idx).astype(np.uint8)
    return out


def make_valid_mask(img_bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Return valid mask 0/1, tries to remove black frame and keep main FOV."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # remove black border: pixels > thresh considered valid
    valid = (gray > cfg.valid_thresh).astype(np.uint8)

    # keep largest component to drop stray corners
    valid = largest_connected_component(valid)

    # erode to avoid dark rim influencing clustering
    k = max(1, cfg.valid_erode)
    if k % 2 == 0:
        k += 1
    if k > 1:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        valid = cv2.erode(valid, ker, iterations=1)

    # fallback if too small
    area_ratio = float(valid.sum()) / float(valid.size)
    if area_ratio < cfg.valid_min_area_ratio:
        valid = np.ones_like(valid, dtype=np.uint8)
    return valid


def compute_superpixel_features(img_bgr: np.ndarray, segments: np.ndarray, valid01: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Features per superpixel:
      mean(L,a,b), std(L), mean(grad magnitude)
    Returns:
      feats: [N, D]
      sp_ids: [N] superpixel ids
    """
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = img_lab[:, :, 0]
    A = img_lab[:, :, 1]
    B = img_lab[:, :, 2]

    # gradient magnitude on L
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)

    sp_ids = np.unique(segments)
    feats = []
    kept_ids = []

    for sp in sp_ids:
        m = (segments == sp) & (valid01.astype(bool))
        cnt = int(m.sum())
        if cnt < 20:  # too tiny => skip
            continue
        l = L[m]; a = A[m]; b = B[m]; gm = gmag[m]
        feat = [
            float(np.mean(l)), float(np.mean(a)), float(np.mean(b)),
            float(np.std(l)),
            float(np.mean(gm)),
        ]
        feats.append(feat)
        kept_ids.append(int(sp))

    if len(feats) == 0:
        # fallback: use all segments ignoring valid
        for sp in sp_ids:
            m = (segments == sp)
            cnt = int(m.sum())
            if cnt < 20:
                continue
            l = L[m]; a = A[m]; b = B[m]; gm = gmag[m]
            feat = [
                float(np.mean(l)), float(np.mean(a)), float(np.mean(b)),
                float(np.std(l)),
                float(np.mean(gm)),
            ]
            feats.append(feat)
            kept_ids.append(int(sp))

    return np.asarray(feats, dtype=np.float32), np.asarray(kept_ids, dtype=np.int32)


def fit_gmm(feats: np.ndarray, cfg: Config) -> Tuple[GaussianMixture, StandardScaler]:
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)

    gmm = GaussianMixture(
        n_components=cfg.k,
        covariance_type=cfg.gmm_covariance_type,
        reg_covar=cfg.gmm_reg_covar,
        random_state=cfg.random_state,
        max_iter=cfg.max_iter
    )
    gmm.fit(X)
    return gmm, scaler


def predict_labels(gmm: GaussianMixture, scaler: StandardScaler, feats: np.ndarray) -> np.ndarray:
    X = scaler.transform(feats)
    return gmm.predict(X).astype(np.int32)


def label_image_from_superpixels(segments: np.ndarray, sp_ids: np.ndarray, sp_labels: np.ndarray, valid01: np.ndarray) -> np.ndarray:
    """Return per-pixel label image (int32), invalid pixels = -1."""
    lab = np.full(segments.shape, -1, dtype=np.int32)
    mapping = {int(sp): int(lbl) for sp, lbl in zip(sp_ids.tolist(), sp_labels.tolist())}
    # assign
    h, w = segments.shape
    for sp, lbl in mapping.items():
        lab[segments == sp] = lbl
    lab[valid01 == 0] = -1
    return lab


def mask_stats(mask01: np.ndarray, valid01: np.ndarray) -> Dict[str, float]:
    """Compute stats for logging."""
    valid_area = float(valid01.sum()) + 1e-9
    area = float((mask01 & valid01).sum())
    area_ratio = area / valid_area

    # border touch ratio
    border = np.zeros_like(mask01, dtype=np.uint8)
    border[0, :] = 1; border[-1, :] = 1; border[:, 0] = 1; border[:, -1] = 1
    touch = float(((mask01 & border) > 0).sum())
    touch_ratio = touch / (float(border.sum()) + 1e-9)

    # components
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask01.astype(np.uint8), connectivity=8)
    num_comp = max(0, num - 1)
    if num_comp > 0:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
        largest = float(np.max(areas))
        largest_ratio = largest / (float(np.sum(areas)) + 1e-9)
    else:
        largest_ratio = 0.0

    return {
        "area_ratio": float(area_ratio),
        "touch_border_ratio": float(touch_ratio),
        "num_components": float(num_comp),
        "largest_component_ratio": float(largest_ratio),
    }


def postprocess_mask(mask01: np.ndarray, valid01: np.ndarray, cfg: Config) -> np.ndarray:
    """Morphology + keep largest CC + conditional hole filling."""
    m = (mask01.astype(np.uint8) & valid01.astype(np.uint8))

    # close then open
    if cfg.close_ksize > 1:
        k = cfg.close_ksize if cfg.close_ksize % 2 == 1 else cfg.close_ksize + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)

    if cfg.open_ksize > 1:
        k = cfg.open_ksize if cfg.open_ksize % 2 == 1 else cfg.open_ksize + 1
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker, iterations=1)

    if cfg.keep_largest_cc:
        m = largest_connected_component(m)

    # conditional hole filling inside the main lesion component
    lesion_area = int(m.sum())
    if lesion_area > 0:
        filled = binary_fill_holes_cv(m)
        holes = (filled.astype(np.uint8) & (1 - m).astype(np.uint8))

        # fill holes by connected component area constraint
        if holes.sum() > 0:
            num, labels, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
            max_hole = int(cfg.hole_max_frac_of_lesion * lesion_area)
            for i in range(1, num):
                a = int(stats[i, cv2.CC_STAT_AREA])
                if a <= max_hole:
                    m[labels == i] = 1

    m = (m & valid01).astype(np.uint8)
    return m


def binary_fill_holes_cv(mask01: np.ndarray) -> np.ndarray:
    """
    Fill holes using cv2.floodFill correctly (avoid your earlier error).
    mask01: 0/1 uint8
    return: 0/1 uint8 filled
    """
    h, w = mask01.shape
    # invert: background=1 where mask=0
    inv = (1 - mask01).astype(np.uint8) * 255

    # flood fill from border on inv to mark external background
    flood = inv.copy()
    ffmask = np.zeros((h + 2, w + 2), np.uint8)  # MUST be (H+2, W+2)
    cv2.floodFill(flood, ffmask, seedPoint=(0, 0), newVal=128)

    # holes are inv pixels that are NOT connected to border background
    holes = (flood == 255).astype(np.uint8)

    filled = mask01.copy().astype(np.uint8)
    filled[holes == 1] = 1
    return filled


def cluster_score_for_selection(cluster_mask01: np.ndarray, valid01: np.ndarray, img_bgr: np.ndarray) -> float:
    """
    Higher score => more likely lesion.
    Heuristics:
      + darker than background
      + less touching border
      + fewer components (more compact)
    """
    m = (cluster_mask01.astype(np.uint8) & valid01.astype(np.uint8))
    if m.sum() < 30:
        return -1e9

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inside = gray[m == 1]
    outside = gray[(valid01 == 1) & (m == 0)]
    if outside.size < 30:
        outside = gray.reshape(-1)

    mean_in = float(np.mean(inside))
    mean_out = float(np.mean(outside))
    darkness = (mean_out - mean_in)  # positive => inside darker

    st = mask_stats(m, valid01)
    touch = st["touch_border_ratio"]        # lower better
    num_comp = st["num_components"]         # lower better
    area_ratio = st["area_ratio"]

    # score: darkness strong, penalize border & many components, penalize extreme area
    score = 2.0 * darkness - 120.0 * touch - 3.0 * num_comp

    # soft penalty if too small/too large
    if area_ratio < 0.002:
        score -= 40.0
    if area_ratio > 0.85:
        score -= 40.0

    return float(score)


def overlay_red(img_bgr: np.ndarray, mask01: np.ndarray, alpha: float) -> np.ndarray:
    out = img_bgr.copy()
    red = np.zeros_like(img_bgr, dtype=np.uint8)
    red[:, :, 2] = 255
    m = mask01.astype(bool)
    out[m] = cv2.addWeighted(out[m], 1 - alpha, red[m], alpha, 0)
    return out


def save_cluster_images(img_bgr: np.ndarray, label_img: np.ndarray, valid01: np.ndarray, out_dir: Path, stem: str, k: int) -> None:
    """
    Save cluster like report: background black, only pixels in that label keep color.
    label_img: per-pixel int32 in [0..k-1] or -1
    """
    ensure_dir(out_dir)
    for c in range(k):
        m = ((label_img == c) & (valid01 == 1))
        canvas = np.zeros_like(img_bgr)
        canvas[m] = img_bgr[m]
        cv2.imwrite(str(out_dir / f"{stem}_cluster{c+1}.png"), canvas)


def save_labelmap(label_img: np.ndarray, valid01: np.ndarray, out_path: Path, k: int) -> None:
    """
    Save a visualization label map (not important for evaluation).
    """
    h, w = label_img.shape
    vis = np.zeros((h, w, 3), dtype=np.uint8)
    # simple fixed colors (ok for debug)
    palette = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
    ]
    for c in range(k):
        m = (label_img == c) & (valid01 == 1)
        vis[m] = palette[c % len(palette)]
    # invalid -> black
    cv2.imwrite(str(out_path), vis)


# ------------------------------------------------------------
# Main processing per image
# ------------------------------------------------------------

def process_one(img_path: Path, cfg: Config, out_split_dir: Path) -> Dict[str, float]:
    img = imread_bgr(img_path)
    h, w = img.shape[:2]
    stem = img_path.stem

    valid01 = make_valid_mask(img, cfg)

    # SLIC expects RGB float
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb_f = img_as_float(rgb)

    segments = slic(
        rgb_f,
        n_segments=cfg.slic_n_segments,
        compactness=cfg.slic_compactness,
        sigma=cfg.slic_sigma,
        start_label=0
    ).astype(np.int32)

    feats, sp_ids = compute_superpixel_features(img, segments, valid01)
    if feats.shape[0] < cfg.k:
        # fallback: trivial mask empty
        lesion01 = np.zeros((h, w), dtype=np.uint8)
        return {
            "area_ratio": 0.0,
            "touch_border_ratio": 0.0,
            "num_components": 0.0,
            "largest_component_ratio": 0.0,
            "issue": 1.0,
        }

    gmm, scaler = fit_gmm(feats, cfg)
    sp_labels = predict_labels(gmm, scaler, feats)
    label_img = label_image_from_superpixels(segments, sp_ids, sp_labels, valid01)

    # compute score per cluster and pick top-2 (k=3)
    cluster_masks = []
    scores = []
    for c in range(cfg.k):
        cm = ((label_img == c) & (valid01 == 1)).astype(np.uint8)
        # small cleanup per cluster mask
        cm = cv2.medianBlur((cm * 255).astype(np.uint8), 5)
        cm = (cm > 0).astype(np.uint8)
        sc = cluster_score_for_selection(cm, valid01, img)
        cluster_masks.append(cm)
        scores.append(sc)

    order = np.argsort(scores)[::-1]  # desc
    pick = order[:2].tolist()         # top-2 clusters
    lesion_raw = np.zeros((h, w), dtype=np.uint8)
    for c in pick:
        lesion_raw |= cluster_masks[int(c)]

    lesion01 = postprocess_mask(lesion_raw, valid01, cfg)

    # Save outputs
    out_clusters = out_split_dir / "clusters"
    out_masks = out_split_dir / "lesion_mask"
    out_overlay = out_split_dir / "overlay"
    out_labelmap = out_split_dir / "labelmap"
    ensure_dir(out_clusters); ensure_dir(out_masks); ensure_dir(out_overlay); ensure_dir(out_labelmap)

    save_cluster_images(img, label_img, valid01, out_clusters, stem, cfg.k)
    save_labelmap(label_img, valid01, out_labelmap / f"{stem}_labelmap.png", cfg.k)

    cv2.imwrite(str(out_masks / f"{stem}.png"), (lesion01 * 255).astype(np.uint8))
    ov = overlay_red(img, lesion01, cfg.overlay_alpha)
    cv2.imwrite(str(out_overlay / f"{stem}.png"), ov)

    # stats + issue flag
    st = mask_stats(lesion01, valid01)
    issue = 0.0
    if st["area_ratio"] < cfg.fail_area_small or st["area_ratio"] > cfg.fail_area_large:
        issue = 1.0
    # also if touches border strongly
    if st["touch_border_ratio"] > 0.15:
        issue = 1.0

    st["issue"] = float(issue)
    st["picked_clusters"] = float(pick[0] * 10 + pick[1])  # packed for quick debug
    return st


def run_split(split: str, cfg: Config) -> List[Dict[str, float]]:
    in_dir = cfg.step2_root / split / cfg.img_subdir
    out_dir = cfg.out_root / split
    ensure_dir(out_dir)

    imgs = list_images(in_dir, cfg.exts)
    print(f"[{split}] Found {len(imgs)} images in: {in_dir}")

    rows: List[Dict[str, float]] = []
    for i, p in enumerate(imgs, 1):
        try:
            st = process_one(p, cfg, out_dir)
            st["split"] = split
            st["img_path"] = str(p)
            rows.append(st)
        except Exception as e:
            rows.append({
                "split": split,
                "img_path": str(p),
                "area_ratio": 0.0,
                "touch_border_ratio": 0.0,
                "num_components": 0.0,
                "largest_component_ratio": 0.0,
                "issue": 1.0,
                "picked_clusters": -1.0,
            })
            print(f"  !! Error on {p.name}: {e}")

        if i % 50 == 0:
            print(f"  processed {i}/{len(imgs)}")

    return rows


def save_csv(rows: List[Dict[str, float]], out_path: Path) -> None:
    import csv
    if len(rows) == 0:
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    cfg = CFG
    ensure_dir(cfg.out_root)

    all_rows: List[Dict[str, float]] = []
    for s in cfg.splits:
        all_rows += run_split(s, cfg)

    # save logs
    save_csv(all_rows, cfg.out_root / "mask_stats.csv")

    # quick summary
    issues = sum(int(r.get("issue", 0.0) > 0.5) for r in all_rows)
    print(f"\nDone. Total: {len(all_rows)} | issue flagged: {issues}")
    print(f"Outputs in: {cfg.out_root.resolve()}")


if __name__ == "__main__":
    main()
