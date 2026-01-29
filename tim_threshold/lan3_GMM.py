from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

# scikit-learn
from sklearn.mixture import GaussianMixture

# =========================
# CONFIG
# =========================
STAGE2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR    = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\tim_threshold\step3_outputs_lan3_GMM")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# GMM
K = 3
COV_TYPE = "full"          # "full" | "diag"
MAX_ITERS = 200
RANDOM_STATE = 42

# Features
SPATIAL_W = 0.30           # 0.20-0.50
USE_TEXTURE = True
TEXTURE_W = 0.35

# Speed: sample pixels in FOV to fit GMM (then predict all)
MAX_FIT_SAMPLES = 25000

# Mask refine
KERNEL = (7, 7)

# Quality gate
MIN_MASK_AREA = 0.01
MAX_MASK_AREA = 0.95
MAX_NUM_COMPONENTS = 10
MAX_BORDER_TOUCH = 0.015

# Scoring weights
W_CENTER = 2.0
W_CONN   = 1.5
W_VAR    = 6.0
P_AREA_START = 0.55
P_AREA_W = 4.0
P_BORDER_W = 1.2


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

    h, w = m.shape
    ff = m.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    m = cv2.bitwise_or(m, holes)
    return (m > 0)

def num_components(mask: np.ndarray) -> int:
    m = (mask.astype(np.uint8) * 255)
    n, _, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return max(0, n - 1)

def border_touch_ratio(mask: np.ndarray) -> float:
    area = float(mask.sum())
    if area <= 0:
        return 0.0
    top = mask[0, :].sum()
    bot = mask[-1, :].sum()
    left = mask[:, 0].sum()
    right = mask[:, -1].sum()
    return float(top + bot + left + right) / area

def center_score(mask: np.ndarray) -> float:
    h, w = mask.shape
    cy, cx = h // 2, w // 2
    r = max(8, min(h, w) // 20)
    patch = mask[max(cy - r, 0):min(cy + r, h), max(cx - r, 0):min(cx + r, w)]
    return float(patch.mean()) if patch.size else 0.0

def quality_gate(mask: np.ndarray):
    ar = float(mask.mean())
    nc = num_components(mask)
    bt = border_touch_ratio(mask)
    reasons = []
    if ar < MIN_MASK_AREA: reasons.append("too_small")
    if ar > MAX_MASK_AREA: reasons.append("too_large")
    if nc > MAX_NUM_COMPONENTS: reasons.append("too_many_components")
    if bt > MAX_BORDER_TOUCH: reasons.append("border_touch")
    return (len(reasons) == 0), reasons, ar, nc, bt

def save_mask(path: Path, mask: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))

def save_gray(path: Path, img_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_u8)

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
# GMM CLUSTERING
# =========================
def build_features(ab_norm: np.ndarray, rgb: np.ndarray, valid: np.ndarray):
    h, w, _ = ab_norm.shape
    a = robust_norm_in_mask(ab_norm[..., 0], valid)
    b = robust_norm_in_mask(ab_norm[..., 1], valid)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(1, h - 1); xx /= max(1, w - 1)

    feats = [a, b, SPATIAL_W * xx, SPATIAL_W * yy]
    if USE_TEXTURE and rgb is not None:
        tex = texture_map(rgb)
        feats.insert(2, TEXTURE_W * tex)
    feat = np.stack(feats, axis=-1).astype(np.float32)  # (H,W,D)
    return feat, np.dstack([a, b]).astype(np.float32)

def fit_predict_gmm(feat: np.ndarray, valid: np.ndarray):
    X_all = feat[valid].reshape(-1, feat.shape[2]).astype(np.float32)
    # subsample for fitting
    if X_all.shape[0] > MAX_FIT_SAMPLES:
        idx = np.random.choice(X_all.shape[0], MAX_FIT_SAMPLES, replace=False)
        X_fit = X_all[idx]
    else:
        X_fit = X_all

    gmm = GaussianMixture(
        n_components=K,
        covariance_type=COV_TYPE,
        max_iter=MAX_ITERS,
        random_state=RANDOM_STATE,
        reg_covar=1e-6
    )
    gmm.fit(X_fit)

    labels = gmm.predict(X_all)
    cm = np.full(valid.shape, -1, dtype=np.int32)
    cm[valid] = labels
    return cm

def cluster_score(cm: np.ndarray, ab_feat: np.ndarray, valid: np.ndarray, k_id: int):
    raw = (cm == k_id) & valid
    lcc = largest_cc(raw)

    ar = float(lcc.sum()) / (valid.sum() + 1e-6)
    s_center = center_score(lcc)

    raw_area = float(raw.sum()) + 1e-6
    s_conn = float(lcc.sum() / raw_area)

    ab = ab_feat[lcc]
    s_var = float(np.var(ab, axis=0).mean()) if ab.size else 0.0

    bt = border_touch_ratio(lcc)

    p_area = P_AREA_W * max(0.0, ar - P_AREA_START)
    p_border = P_BORDER_W * bt

    score = (W_CENTER * s_center) + (W_CONN * s_conn) + (W_VAR * s_var) - p_area - p_border
    return score, lcc

# =========================
# MAIN
# =========================
def main():
    rows = []
    for split in SPLITS:
        ab_dir = STAGE2_DIR / split / "ab_norm_npz"
        rgb_dir = STAGE2_DIR / split / "clahe_rgb_256"
        out = OUT_DIR / split
        (out / "cluster_map").mkdir(parents=True, exist_ok=True)
        (out / "mask").mkdir(parents=True, exist_ok=True)
        (out / "overlay").mkdir(parents=True, exist_ok=True)
        (out / "fov").mkdir(parents=True, exist_ok=True)

        npz_files = sorted(ab_dir.glob("*.npz"))
        print(f"[{split}] n={len(npz_files)}")

        for npz_path in tqdm(npz_files, desc=f"{split}: GMM"):
            stem = npz_path.stem
            ab = np.load(npz_path)["ab_norm"].astype(np.float32)
            h, w, _ = ab.shape

            rgb = load_rgb(rgb_dir, stem)
            if rgb is None:
                continue
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            valid = get_fov_mask(rgb)

            feat, ab_feat = build_features(ab, rgb, valid)
            cm = fit_predict_gmm(feat, valid)

            # visualize cluster map
            cm_vis = np.zeros((h, w), np.uint8)
            levels = np.linspace(60, 255, K).astype(np.uint8)
            for k in range(K):
                cm_vis[cm == k] = int(levels[k])
            cm_vis[~valid] = 0
            save_gray(out / "cluster_map" / f"{stem}.png", cm_vis)
            save_mask(out / "fov" / f"{stem}.png", valid)

            # choose lesion cluster by ranking + fallback
            scored = []
            for k in range(K):
                sc, lcc = cluster_score(cm, ab_feat, valid, k)
                scored.append((sc, k, lcc))
            scored.sort(reverse=True, key=lambda x: x[0])

            chosen = None
            chosen_rank = None
            chosen_k = None
            chosen_reasons = ""

            for rank, (sc, k_id, lcc) in enumerate(scored, start=1):
                mask = refine_mask(lcc)
                ok, reasons, ar, nc, bt = quality_gate(mask)
                if ok:
                    chosen = mask
                    chosen_rank = rank
                    chosen_k = k_id
                    break

            if chosen is None:
                sc, k_id, lcc = scored[0]
                chosen = refine_mask(lcc)
                ok, reasons, ar, nc, bt = quality_gate(chosen)
                chosen_rank = 1
                chosen_k = k_id
                chosen_reasons = "|".join(reasons) if reasons else "unknown_fail"
            else:
                ar = float(chosen.mean()); nc = num_components(chosen); bt = border_touch_ratio(chosen)

            save_mask(out / "mask" / f"{stem}.png", chosen)
            save_overlay(out / "overlay" / f"{stem}.png", rgb, chosen)

            rows.append({
                "split": split,
                "file": stem,
                "method": "GMM",
                "k": K,
                "cov_type": COV_TYPE,
                "spatial_w": SPATIAL_W,
                "use_texture": int(USE_TEXTURE),
                "chosen_k": int(chosen_k),
                "chosen_rank": int(chosen_rank),
                "mask_area_ratio_in_fov": float(chosen.sum() / (valid.sum() + 1e-6)),
                "num_components": int(nc),
                "border_touch_ratio": float(bt),
                "fail_reasons": chosen_reasons
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "mask_stats.csv", index=False)
    print("Saved:", OUT_DIR / "mask_stats.csv")
    print("Done:", OUT_DIR)

if __name__ == "__main__":
    main()
