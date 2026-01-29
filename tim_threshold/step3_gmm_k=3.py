from __future__ import annotations
from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

# =========================================================
# CONFIG - CHỈ CẦN SỬA 2 DÒNG NÀY
# =========================================================
STEP2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR   = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step3_outputs_gmm_k=3")

SPLITS = ["train", "val", "test"]   # nếu bạn không có test/val thì bỏ
IMG_EXTS = [".png", ".jpg", ".jpeg"]

# ================= GMM =================
K = 3
RANDOM_SEED = 0
MAX_PIXELS_FIT = 80000
REG_COVAR = 1e-4
MAX_ITER = 300

# ============ POSTPROCESS ==============
MIN_COMP_AREA = 200
KEEP_LARGEST = True

# Kernel động theo size ảnh (ổn hơn thay vì cố định 7/11)
def dyn_k(h, w, div, min_k=7):
    k = max(min_k, (min(h, w) // div) | 1)  # số lẻ
    return k

# ============ OVERLAY ==================
ALPHA = 0.45


# ---------------------------------------------------------
# IO
# ---------------------------------------------------------
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def read_rgb(path: Path) -> np.ndarray | None:
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------
# VALID/FOV mask: loại viền đen/nền ngoài ROI
# ---------------------------------------------------------
def compute_valid_mask(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return np.ones(gray.shape, dtype=bool)

    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == best).astype(np.uint8) * 255

    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)
    return (m > 0)


# ---------------------------------------------------------
# Hair inpaint (rất nên, vì tóc hay bị cluster thành lesion)
# ---------------------------------------------------------
def hair_mask(gray_u8: np.ndarray) -> np.ndarray:
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray_u8, cv2.MORPH_BLACKHAT, ker)
    blackhat = cv2.GaussianBlur(blackhat, (5, 5), 0)
    _, m = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ker2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.dilate(m, ker2, iterations=1)
    return (m > 0)

def inpaint_hair(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hm = hair_mask(gray) & valid
    if hm.sum() < 30:
        return rgb
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, (hm.astype(np.uint8) * 255), 3, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------
# Feature extraction (Lab + texture)
# ---------------------------------------------------------
def local_std(gray01: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    g = gray01.astype(np.float32)
    g_blur = cv2.GaussianBlur(g, (0, 0), sigma)
    g2_blur = cv2.GaussianBlur(g * g, (0, 0), sigma)
    return np.sqrt(np.clip(g2_blur - g_blur * g_blur, 0, 1))

def build_features(rgb: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0
    a = (lab[:, :, 1] - 128.0) / 128.0
    b = (lab[:, :, 2] - 128.0) / 128.0

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    tex = local_std(gray, sigma=1.5)

    idx = np.where(valid.reshape(-1))[0]
    X = np.stack([
        a.reshape(-1)[idx],
        b.reshape(-1)[idx],
        L.reshape(-1)[idx],
        tex.reshape(-1)[idx]
    ], axis=1).astype(np.float32)

    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-6
    Xn = (X - mu) / sd
    return Xn, idx


# ---------------------------------------------------------
# Cluster selection: lesion thường tối hơn => mean L nhỏ
# Ring-case: thường border lesion tách riêng => gộp top2
# ---------------------------------------------------------
def mean_L_per_cluster(labels_map: np.ndarray, L: np.ndarray, valid: np.ndarray, K: int):
    means = []
    for k in range(K):
        mk = (labels_map == k) & valid
        means.append(float(L[mk].mean()) if mk.any() else 1e9)
    return means

def pick_darkest_clusters(labels_map: np.ndarray, L: np.ndarray, valid: np.ndarray, topk=1):
    means = mean_L_per_cluster(labels_map, L, valid, K)
    order = np.argsort(means)
    return order[:topk].tolist(), means

def is_ring_like(mask_bool: np.ndarray) -> bool:
    """
    Heuristic: ring/viền thường có compactness rất cao (perimeter^2/area).
    """
    area = int(mask_bool.sum())
    if area < 300:
        return False
    m = (mask_bool.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    c = max(cnts, key=cv2.contourArea)
    A = float(cv2.contourArea(c))
    P = float(cv2.arcLength(c, True)) + 1e-6
    compact = (P * P) / (A + 1e-6)
    return compact > 80.0


# ---------------------------------------------------------
# Make ring closed + Fill holes (floodFill đúng chuẩn H+2,W+2)
# ---------------------------------------------------------
def make_ring_closed(mask_u8: np.ndarray) -> np.ndarray:
    h, w = mask_u8.shape
    k = dyn_k(h, w, div=35, min_k=9)  # mạnh hơn để khép vòng
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, ker, iterations=2)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN,  ker, iterations=1)
    return out

def fill_holes_floodfill(mask_bool: np.ndarray, valid: np.ndarray) -> np.ndarray:
    m = (mask_bool.astype(np.uint8) * 255)
    m = cv2.bitwise_and(m, (valid.astype(np.uint8) * 255))

    # khép vòng trước khi fill
    m = make_ring_closed(m)

    h, w = m.shape
    inv = cv2.bitwise_not(m)

    # floodFill yêu cầu mask size (h+2,w+2)
    ffmask = np.zeros((h + 2, w + 2), np.uint8)

    flood = inv.copy()
    cv2.floodFill(flood, ffmask, (0, 0), 0)

    holes = (flood > 0)  # phần trắng còn lại là hole (không nối ra ngoài)
    filled = (m > 0) | holes
    filled = filled & valid
    return filled


# ---------------------------------------------------------
# Postprocess: remove small comps, keep largest, fill holes
# + solidify contour lớn nhất để “vòng trắng => lấp đen”
# ---------------------------------------------------------
def solidify_largest_contour(mask_bool: np.ndarray, valid: np.ndarray) -> np.ndarray:
    m = (mask_bool.astype(np.uint8) * 255)
    m = cv2.bitwise_and(m, (valid.astype(np.uint8) * 255))

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask_bool & valid
    c = max(cnts, key=cv2.contourArea)
    solid = np.zeros_like(m)
    cv2.drawContours(solid, [c], -1, 255, thickness=-1)
    return (solid > 0) & valid

def remove_small_and_keep(mask_bool: np.ndarray, valid: np.ndarray) -> np.ndarray:
    bw = (mask_bool & valid).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return (bw > 0)

    out = np.zeros_like(bw, dtype=np.uint8)
    for cid in range(1, n):
        if stats[cid, cv2.CC_STAT_AREA] >= MIN_COMP_AREA:
            out[lab == cid] = 1
    bw = (out > 0) & valid

    if KEEP_LARGEST:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), 8)
        if n > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            bw = (lab == best) & valid
    return bw

def postprocess_mask(raw_mask: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    raw_mask: bool
    """
    # 1) clean comps
    m = remove_small_and_keep(raw_mask, valid)

    # 2) solidify contour lớn nhất (để không còn “vòng” rỗng)
    m = solidify_largest_contour(m, valid)

    # 3) fill holes chắc chắn
    m = fill_holes_floodfill(m, valid)

    # 4) clean lại
    m = remove_small_and_keep(m, valid)
    return m


# ---------------------------------------------------------
# Save outputs (cluster images, mask, overlay)
# ---------------------------------------------------------
def save_clusters(rgb: np.ndarray, labels_map: np.ndarray, valid: np.ndarray, outdir: Path, stem: str):
    ensure_dir(outdir)
    for k in range(K):
        img = np.zeros_like(rgb)
        mk = (labels_map == k) & valid
        img[mk] = rgb[mk]
        cv2.imwrite(str(outdir / f"{stem}_cluster{k+1}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def save_mask(mask: np.ndarray, outdir: Path, stem: str):
    ensure_dir(outdir)
    cv2.imwrite(str(outdir / f"{stem}.png"), (mask.astype(np.uint8) * 255))

def save_overlay(rgb: np.ndarray, mask: np.ndarray, outdir: Path, stem: str):
    ensure_dir(outdir)
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)

    red = np.zeros_like(out)
    red[..., 0] = 255.0  # R channel in RGB
    out[m] = (1 - ALPHA) * out[m] + ALPHA * red[m]

    out = np.clip(out, 0, 255).astype(np.uint8)
    cv2.imwrite(str(outdir / f"{stem}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------
# Process one split
# ---------------------------------------------------------
def process_split(split: str) -> list[dict]:
    rgb_dir = STEP2_DIR / split / "clahe_rgb_256"
    if not rgb_dir.exists():
        print(f"[WARN] Skip split {split} (missing {rgb_dir})")
        return []

    out_split   = OUT_DIR / split
    out_clusters = out_split / "clusters"
    out_masks    = out_split / "lesion_mask"
    out_overlay  = out_split / "overlay"
    ensure_dir(out_clusters)
    ensure_dir(out_masks)
    ensure_dir(out_overlay)

    imgs = []
    for ext in IMG_EXTS:
        imgs += list(rgb_dir.glob(f"*{ext}"))
    imgs = sorted(imgs)

    rows = []
    for p in tqdm(imgs, desc=f"GMM k=3 [{split}]"):
        stem = p.stem
        rgb = read_rgb(p)
        if rgb is None:
            continue

        valid = compute_valid_mask(rgb)
        rgb2 = inpaint_hair(rgb, valid)

        # Build features for valid pixels
        Xn, idx = build_features(rgb2, valid)

        # Sample for fitting
        if len(Xn) > MAX_PIXELS_FIT:
            rng = np.random.default_rng(RANDOM_SEED)
            sel = rng.choice(len(Xn), size=MAX_PIXELS_FIT, replace=False)
            X_fit = Xn[sel]
        else:
            X_fit = Xn

        gmm = GaussianMixture(
            n_components=K,
            covariance_type="full",
            reg_covar=REG_COVAR,
            max_iter=MAX_ITER,
            random_state=RANDOM_SEED
        )
        gmm.fit(X_fit)
        labels = gmm.predict(Xn).astype(np.int32)

        # labels map
        h, w = valid.shape
        labels_map = np.full((h * w,), -1, np.int32)
        labels_map[idx] = labels
        labels_map = labels_map.reshape(h, w)

        # Save cluster images like report
        save_clusters(rgb2, labels_map, valid, out_clusters, stem)

        # Choose lesion clusters
        lab = cv2.cvtColor(rgb2, cv2.COLOR_RGB2LAB)
        L = lab[:, :, 0].astype(np.float32)

        # start with darkest cluster
        ks1, meanL = pick_darkest_clusters(labels_map, L, valid, topk=1)
        mask1 = ((labels_map == ks1[0]) & valid)

        # if ring-like => merge top2 darkest clusters
        used_topk = 1
        if is_ring_like(mask1):
            ks2, meanL = pick_darkest_clusters(labels_map, L, valid, topk=2)
            raw = np.zeros_like(valid, dtype=bool)
            for k in ks2:
                raw |= ((labels_map == k) & valid)
            used_topk = 2
        else:
            raw = mask1

        final_mask = postprocess_mask(raw, valid)

        save_mask(final_mask, out_masks, stem)
        save_overlay(rgb2, final_mask, out_overlay, stem)

        area_ratio = float(final_mask.sum()) / max(1.0, float(valid.sum()))
        rows.append({
            "split": split,
            "file": stem,
            "used_topk_dark_clusters": used_topk,
            "mean_L_per_cluster": str(meanL),
            "lesion_area_ratio": area_ratio,
        })

    return rows


def main():
    ensure_dir(OUT_DIR)
    all_rows = []
    for s in SPLITS:
        all_rows += process_split(s)

    log_path = OUT_DIR / "run_log.csv"
    pd.DataFrame(all_rows).to_csv(log_path, index=False)
    print("\nDONE.")
    print("Outputs:", OUT_DIR)
    print("Log:", log_path)


if __name__ == "__main__":
    main()
