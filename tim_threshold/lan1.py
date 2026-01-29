from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

# =========================
# CONFIG (CHỈNH Ở ĐÂY)
# =========================
STAGE2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR    = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\tim_threshold\step3_outputs_lan1")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# KMeans
K = 3
SPATIAL_W = 0.35          # 0.25-0.60: lớn -> vùng mượt, ít vỡ

# Feature options
USE_TEXTURE = True        # thêm texture để map bám lesion hơn
TEXTURE_W = 0.35          # trọng số texture trong feature (nhẹ thôi)

# Quality gate (chỉ reject outlier + để fallback cluster)
MIN_MASK_AREA = 0.01
MAX_MASK_AREA = 0.95
MAX_NUM_COMPONENTS = 10
MAX_BORDER_TOUCH = 0.015

# Scoring weights (chọn cluster bằng score)
W_CENTER = 2.0
W_CONN   = 1.5
W_VAR    = 6.0
P_AREA_START = 0.55       # phạt sớm để tránh “full ảnh”
P_AREA_W = 4.0
P_BORDER_W = 1.2

# Morph refine
KERNEL = (7, 7)

# =========================
# HELPERS
# =========================
def list_files(split: str):
    ab_npz_dir = STAGE2_DIR / split / "ab_norm_npz"
    rgb_dir = STAGE2_DIR / split / "clahe_rgb_256"
    return sorted(ab_npz_dir.glob("*.npz")), rgb_dir

def load_rgb(rgb_dir: Path, stem: str):
    # hỗ trợ png/jpg/jpeg
    for ext in [".png", ".jpg", ".jpeg"]:
        p = rgb_dir / f"{stem}{ext}"
        if p.exists():
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                return None
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return rgb
    return None

def get_fov_mask(rgb: np.ndarray) -> np.ndarray:
    """Tách vùng FOV (loại góc đen) bằng Otsu + largest CC."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)

    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return np.ones(gray.shape, bool)

    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    fov = (lab == best).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fov = cv2.morphologyEx(fov, cv2.MORPH_CLOSE, kernel, iterations=1)
    return (fov > 0)

def robust_norm_in_mask(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Robust normalize per-image inside mask:
    x -> (x - median)/IQR, then scale to approx [-1,1] by tanh-like clipping.
    """
    vals = x[mask]
    if vals.size < 10:
        return x.astype(np.float32)

    med = np.median(vals)
    q1 = np.percentile(vals, 25)
    q3 = np.percentile(vals, 75)
    iqr = float(q3 - q1) + 1e-6

    z = (x - med) / iqr
    # clip to reduce outlier influence
    z = np.clip(z, -3.0, 3.0)
    # rescale to 0..1
    z01 = (z + 3.0) / 6.0
    return z01.astype(np.float32)

def texture_map(rgb: np.ndarray) -> np.ndarray:
    """texture proxy: Sobel gradient magnitude on grayscale, normalized 0..1"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx*gx + gy*gy)
    mag = mag / (mag.max() + 1e-6)
    return mag.astype(np.float32)

def kmeans_on_mask(feat: np.ndarray, valid_mask: np.ndarray, k=3) -> np.ndarray:
    """
    feat: (H,W,D) float32
    valid_mask: bool mask
    return: cluster_map (H,W) in [-1,0..k-1], -1 outside mask
    """
    X = feat[valid_mask].reshape(-1, feat.shape[2]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-3)
    _, labels, _ = cv2.kmeans(X, k, None, criteria, 15, cv2.KMEANS_PP_CENTERS)
    cm = np.full(valid_mask.shape, -1, dtype=np.int32)
    cm[valid_mask] = labels.reshape(-1)
    return cm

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
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  kernel, iterations=1)

    # fill holes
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

def center_score(mask_lcc: np.ndarray) -> float:
    h, w = mask_lcc.shape
    cy, cx = h // 2, w // 2
    r = max(8, min(h, w) // 20)
    patch = mask_lcc[max(cy - r, 0):min(cy + r, h), max(cx - r, 0):min(cx + r, w)]
    if patch.size == 0:
        return 0.0
    return float(patch.mean())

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

def cluster_score(cm: np.ndarray, ab_feat: np.ndarray, valid_mask: np.ndarray, k_id: int):
    raw = (cm == k_id) & valid_mask
    lcc = largest_cc(raw)
    ar = float(lcc.sum()) / (valid_mask.sum() + 1e-6)

    s_center = center_score(lcc)

    raw_area = float(raw.sum()) + 1e-6
    s_conn = float(lcc.sum() / raw_area)

    ab = ab_feat[lcc]  # (N,2)
    s_var = float(np.var(ab, axis=0).mean()) if ab.size else 0.0

    bt = border_touch_ratio(lcc)

    p_area = P_AREA_W * max(0.0, ar - P_AREA_START)
    p_border = P_BORDER_W * bt

    score = (W_CENTER * s_center) + (W_CONN * s_conn) + (W_VAR * s_var) - p_area - p_border
    return score, lcc, ar, s_center, s_conn, s_var, bt

def save_gray(path: Path, img_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img_u8)

def save_mask(path: Path, mask: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))

def save_overlay(path: Path, rgb: np.ndarray, mask: np.ndarray):
    """overlay đỏ nhẹ lên vùng mask"""
    vis = rgb.copy()
    m = mask.astype(bool)
    # tô đỏ: tăng R, giảm nhẹ G,B
    vis[m, 0] = np.clip(vis[m, 0] * 0.4 + 255 * 0.6, 0, 255)
    vis[m, 1] = np.clip(vis[m, 1] * 0.7, 0, 255)
    vis[m, 2] = np.clip(vis[m, 2] * 0.7, 0, 255)
    bgr = cv2.cvtColor(vis.astype(np.uint8), cv2.COLOR_RGB2BGR)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)

# =========================
# MAIN
# =========================
def main():
    rows = []

    for split in SPLITS:
        npz_files, rgb_dir = list_files(split)
        if not npz_files:
            print(f"[{split}] no npz files in {STAGE2_DIR / split / 'ab_norm_npz'}")
            continue

        out_split = OUT_DIR / split
        (out_split / "mask").mkdir(parents=True, exist_ok=True)
        (out_split / "cluster_map").mkdir(parents=True, exist_ok=True)
        (out_split / "overlay").mkdir(parents=True, exist_ok=True)
        (out_split / "fov").mkdir(parents=True, exist_ok=True)

        print(f"\n[{split}] n={len(npz_files)}")

        for npz_path in tqdm(npz_files, desc=f"{split}: clustering"):
            stem = npz_path.stem

            # load features
            ab_norm = np.load(npz_path)["ab_norm"].astype(np.float32)  # (H,W,2) in [0,1]
            h, w, _ = ab_norm.shape

            rgb = load_rgb(rgb_dir, stem)
            if rgb is None:
                # fallback: treat all valid
                valid = np.ones((h, w), bool)
                tex = None
            else:
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
                valid = get_fov_mask(rgb)
                tex = texture_map(rgb) if USE_TEXTURE else None

            # robust normalize per-image inside FOV
            a = robust_norm_in_mask(ab_norm[..., 0], valid)
            b = robust_norm_in_mask(ab_norm[..., 1], valid)
            ab_feat = np.dstack([a, b]).astype(np.float32)

            # build feature for KMeans
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            yy /= max(1, h - 1); xx /= max(1, w - 1)

            feats = [a, b, SPATIAL_W * xx, SPATIAL_W * yy]
            if USE_TEXTURE and tex is not None:
                feats.insert(2, TEXTURE_W * tex)  # [a,b,tex,x,y]
            feat = np.stack(feats, axis=-1).astype(np.float32)

            # kmeans only on valid mask
            cm = kmeans_on_mask(feat, valid, k=K)

            # rank clusters (exclude -1)
            k_ids = [k for k in np.unique(cm) if k >= 0]
            scored = []
            for k_id in k_ids:
                sc, lcc, ar, scn, scon, svar, bt = cluster_score(cm, ab_feat, valid, int(k_id))
                scored.append((sc, int(k_id), lcc, ar, scn, scon, svar, bt))
            scored.sort(reverse=True, key=lambda x: x[0])

            # try best -> fallback
            chosen = None
            chosen_rank = None
            chosen_k = None
            chosen_reasons = ""

            for rank, (sc, k_id, lcc, ar, scn, scon, svar, bt) in enumerate(scored, start=1):
                mask = refine_mask(lcc)
                ok, reasons, ar2, nc2, bt2 = quality_gate(mask)
                if ok:
                    chosen = mask
                    chosen_rank = rank
                    chosen_k = k_id
                    break

            if chosen is None:
                # fallback: take best-scored anyway
                sc, k_id, lcc, ar, scn, scon, svar, bt = scored[0]
                chosen = refine_mask(lcc)
                ok, reasons, ar2, nc2, bt2 = quality_gate(chosen)
                chosen_rank = 1
                chosen_k = k_id
                chosen_reasons = "|".join(reasons) if reasons else "unknown_fail"

            # save outputs
            save_mask(out_split / "mask" / f"{stem}.png", chosen)

            # cluster map visualization (valid only)
            cm_vis = np.zeros((h, w), np.uint8)
            for k_id in k_ids:
                cm_vis[cm == k_id] = int(50 + (200 * k_id / max(1, K - 1)))
            cm_vis[~valid] = 0
            save_gray(out_split / "cluster_map" / f"{stem}.png", cm_vis)

            # fov mask for debug
            save_mask(out_split / "fov" / f"{stem}.png", valid)

            # overlay
            if rgb is not None:
                save_overlay(out_split / "overlay" / f"{stem}.png", rgb, chosen)

            # log stats
            ar = float(chosen.sum()) / (valid.sum() + 1e-6)
            nc = num_components(chosen)
            bt = border_touch_ratio(chosen)

            rows.append({
                "split": split,
                "file": f"{stem}",
                "k": K,
                "spatial_w": SPATIAL_W,
                "use_texture": int(USE_TEXTURE),
                "chosen_k": int(chosen_k),
                "chosen_rank": int(chosen_rank),
                "mask_area_ratio_in_fov": float(ar),
                "num_components": int(nc),
                "border_touch_ratio": float(bt),
                "fail_reasons": chosen_reasons
            })

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "mask_stats.csv"
    df.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)
    print("Done. Outputs at:", OUT_DIR)

if __name__ == "__main__":
    main()
