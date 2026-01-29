from pathlib import Path
import warnings

import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.metrics import pairwise_distances_argmin

# =========================
# Silence warnings (speeds up terminal a lot)
# =========================
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# CONFIG
# =========================
STAGE2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR    = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\tim_threshold\step3_outputs_lan5_meanshift")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# Features
SPATIAL_W = 0.25       # 0.20-0.40
USE_TEXTURE = True
TEXTURE_W = 0.35

# Speed
MAX_FIT_SAMPLES = 1500     # fit meanshift on subset
MAX_BW_SAMPLES  = 500      # estimate bandwidth on smaller subset

# Try different quantiles for bandwidth
Q_LIST = [0.08, 0.10, 0.12]  # bạn đổi để test thêm

# Mask refine
KERNEL = (7, 7)

# Basic gating
MIN_MASK_AREA = 0.005
MAX_MASK_AREA = 0.90

# =========================
# IO + PREP
# =========================
def load_rgb(rgb_dir: Path, stem: str):
    for ext in [".png", ".jpg", ".jpeg"]:
        p = rgb_dir / f"{stem}{ext}"
        if p.exists():
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return None

def get_fov_mask(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return np.ones(gray.shape, bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    fov = (lab == best).astype(np.uint8) * 255
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, ker, iterations=1)
    return fov > 0

def texture_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return (mag / (mag.max() + 1e-6)).astype(np.float32)

def robust_norm_in_mask(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = x[mask]
    if vals.size < 20:
        return x.astype(np.float32)
    med = np.median(vals)
    q1 = np.percentile(vals, 25)
    q3 = np.percentile(vals, 75)
    iqr = float(q3 - q1) + 1e-6
    z = (x - med) / iqr
    z = np.clip(z, -3.0, 3.0)
    return ((z + 3.0) / 6.0).astype(np.float32)

# =========================
# MASK OPS
# =========================
def largest_cc(binary_mask: np.ndarray) -> np.ndarray:
    m = (binary_mask.astype(np.uint8) * 255)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return binary_mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (lab == best)

def refine_mask(mask: np.ndarray) -> np.ndarray:
    m = (mask.astype(np.uint8) * 255)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  ker, iterations=1)
    return (m > 0)

def save_gray(path: Path, img_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_u8)

def save_mask(path: Path, mask: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))

def save_overlay(path: Path, rgb: np.ndarray, mask: np.ndarray):
    vis = rgb.copy()
    m = mask.astype(bool)
    vis[m, 0] = np.clip(vis[m, 0] * 0.4 + 255 * 0.6, 0, 255)
    vis[m, 1] = np.clip(vis[m, 1] * 0.7, 0, 255)
    vis[m, 2] = np.clip(vis[m, 2] * 0.7, 0, 255)
    bgr = cv2.cvtColor(vis.astype(np.uint8), cv2.COLOR_RGB2BGR)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)

# =========================
# MeanShift
# =========================
def build_features(ab_norm, rgb, valid):
    h, w, _ = ab_norm.shape
    a = robust_norm_in_mask(ab_norm[..., 0], valid)
    b = robust_norm_in_mask(ab_norm[..., 1], valid)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(1, h - 1)
    xx /= max(1, w - 1)

    feats = [a, b, SPATIAL_W * xx, SPATIAL_W * yy]
    if USE_TEXTURE and rgb is not None:
        tex = texture_map(rgb)
        feats.insert(2, TEXTURE_W * tex)

    feat = np.stack(feats, axis=-1).astype(np.float32)
    return feat

def fit_meanshift_and_predict(feat, valid, quantile):
    X = feat[valid].reshape(-1, feat.shape[2]).astype(np.float32)

    # sample for bandwidth estimation
    if X.shape[0] > MAX_BW_SAMPLES:
        idx = np.random.choice(X.shape[0], MAX_BW_SAMPLES, replace=False)
        X_bw = X[idx]
    else:
        X_bw = X

    bw = estimate_bandwidth(X_bw, quantile=quantile, n_samples=min(MAX_BW_SAMPLES, X_bw.shape[0]))
    bw = float(max(bw, 1e-3))

    # sample for fitting meanshift
    if X.shape[0] > MAX_FIT_SAMPLES:
        idx = np.random.choice(X.shape[0], MAX_FIT_SAMPLES, replace=False)
        X_fit = X[idx]
    else:
        X_fit = X

    ms = MeanShift(bandwidth=bw, bin_seeding=True, cluster_all=True)
    ms.fit(X_fit)

    centers = ms.cluster_centers_.astype(np.float32)

    # assign all pixels to nearest center (fast + no warning)
    if centers.shape[0] == 1:
        labels_all = np.zeros((X.shape[0],), dtype=np.int32)
    else:
        labels_all = pairwise_distances_argmin(X, centers, metric="euclidean").astype(np.int32)

    cm = np.full(valid.shape, -1, np.int32)
    cm[valid] = labels_all.astype(np.int32)
    return cm, centers.shape[0], bw

def pick_lesion_cluster(cm, rgb, valid, n_clusters):
    # heuristic: lesion tends to be darker than skin in grayscale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    best_k = 0
    best_val = 1e9
    for k in range(n_clusters):
        m = (cm == k) & valid
        if m.sum() < 80:
            continue
        v = float(gray[m].mean())
        if v < best_val:
            best_val = v
            best_k = k
    return best_k

# =========================
# MAIN
# =========================
def main():
    rows = []

    for split in SPLITS:
        ab_dir  = STAGE2_DIR / split / "ab_norm_npz"
        rgb_dir = STAGE2_DIR / split / "clahe_rgb_256"

        for q in Q_LIST:
            out = OUT_DIR / split / f"q{q:.2f}"
            (out / "cluster_map").mkdir(parents=True, exist_ok=True)
            (out / "mask").mkdir(parents=True, exist_ok=True)
            (out / "overlay").mkdir(parents=True, exist_ok=True)

            npz_files = sorted(ab_dir.glob("*.npz"))
            print(f"[{split}] q={q:.2f} n={len(npz_files)}")

            for npz_path in tqdm(npz_files, desc=f"{split}: MeanShift q={q:.2f}", mininterval=1.0):
                stem = npz_path.stem
                ab_norm = np.load(npz_path)["ab_norm"].astype(np.float32)
                h, w, _ = ab_norm.shape

                rgb = load_rgb(rgb_dir, stem)
                if rgb is None:
                    continue
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                valid = get_fov_mask(rgb)

                feat = build_features(ab_norm, rgb, valid)
                cm, ncl, bw = fit_meanshift_and_predict(feat, valid, quantile=q)

                # save cluster map
                cm_vis = np.zeros((h, w), np.uint8)
                if ncl <= 1:
                    cm_vis[valid] = 180
                else:
                    levels = np.linspace(60, 255, ncl).astype(np.uint8)
                    for k in range(ncl):
                        cm_vis[cm == k] = int(levels[k])
                cm_vis[~valid] = 0
                save_gray(out / "cluster_map" / f"{stem}.png", cm_vis)

                # pick lesion cluster
                chosen_k = pick_lesion_cluster(cm, rgb, valid, ncl)
                mask = (cm == chosen_k)
                mask = largest_cc(mask)
                mask = refine_mask(mask)

                # area gate (optional)
                area = float(mask.sum()) / (valid.sum() + 1e-6)
                if area < MIN_MASK_AREA or area > MAX_MASK_AREA:
                    pass

                save_mask(out / "mask" / f"{stem}.png", mask)
                save_overlay(out / "overlay" / f"{stem}.png", rgb, mask)

                rows.append({
                    "split": split,
                    "file": stem,
                    "method": "MeanShift",
                    "quantile": float(q),
                    "bandwidth": float(bw),
                    "n_clusters": int(ncl),
                    "chosen_k": int(chosen_k),
                    "mask_area_ratio_in_fov": float(area),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "mask_stats.csv", index=False)
    print("Saved:", OUT_DIR / "mask_stats.csv")
    print("Done:", OUT_DIR)

if __name__ == "__main__":
    main()
