from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import coo_matrix

# =========================
# CONFIG
# =========================
STAGE2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR    = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\tim_threshold\step4_outputs_lan4_grid")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# Grid "superpixels"
GRID = 16                 # 12,16,20 đều ok. nhỏ -> chi tiết hơn nhưng chậm hơn
K = 3                     # thử K=2 và K=3

# Feature weights
SPATIAL_W = 0.30
USE_TEXTURE = True
TEXTURE_W = 0.35

# Mask refine
KERNEL = (7, 7)

# Quality gate
MIN_MASK_AREA = 0.01
MAX_MASK_AREA = 0.95
MAX_NUM_COMPONENTS = 10
MAX_BORDER_TOUCH = 0.015

# Cluster scoring
W_CENTER = 2.0
W_CONN   = 1.5
W_VAR    = 6.0
P_AREA_START = 0.55
P_AREA_W = 4.0
P_BORDER_W = 1.2


# =========================
# IO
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
# Mask helpers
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

# =========================
# Grid + Graph
# =========================
def build_grid_nodes(h, w, grid, valid_mask):
    """
    Returns:
      nodes: list of (y0,y1,x0,x1) patches
      node_valid: boolean list if patch intersects valid_mask enough
      node_center: list of (cx,cy) normalized
    """
    nodes = []
    centers = []
    node_valid = []
    for y0 in range(0, h, grid):
        for x0 in range(0, w, grid):
            y1 = min(h, y0 + grid)
            x1 = min(w, x0 + grid)
            patch_valid = valid_mask[y0:y1, x0:x1]
            # mark valid if at least 30% pixels in FOV
            ok = (patch_valid.mean() > 0.30)
            node_valid.append(ok)
            nodes.append((y0, y1, x0, x1))
            cx = (x0 + x1 - 1) / 2 / max(1, w - 1)
            cy = (y0 + y1 - 1) / 2 / max(1, h - 1)
            centers.append((cx, cy))
    return nodes, np.array(node_valid, bool), np.array(centers, np.float32)

def build_connectivity(grid_rows, grid_cols, node_valid):
    """
    4-neighborhood connectivity sparse matrix for Agglomerative.
    Only connect between valid nodes.
    """
    rows = []
    cols = []
    def idx(r, c): return r * grid_cols + c

    for r in range(grid_rows):
        for c in range(grid_cols):
            i = idx(r, c)
            if not node_valid[i]:
                continue
            # right
            if c + 1 < grid_cols:
                j = idx(r, c + 1)
                if node_valid[j]:
                    rows += [i, j]
                    cols += [j, i]
            # down
            if r + 1 < grid_rows:
                j = idx(r + 1, c)
                if node_valid[j]:
                    rows += [i, j]
                    cols += [j, i]

    data = np.ones(len(rows), dtype=np.int8)
    n = grid_rows * grid_cols
    return coo_matrix((data, (rows, cols)), shape=(n, n))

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
# Scoring cluster -> lesion-like
# =========================
def score_cluster_from_pixel_mask(pixel_mask: np.ndarray, ab_feat: np.ndarray, valid: np.ndarray):
    raw = pixel_mask & valid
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
    rows_out = []

    for split in SPLITS:
        ab_dir  = STAGE2_DIR / split / "ab_norm_npz"
        rgb_dir = STAGE2_DIR / split / "clahe_rgb_256"

        out = OUT_DIR / split
        (out / "cluster_map").mkdir(parents=True, exist_ok=True)
        (out / "mask").mkdir(parents=True, exist_ok=True)
        (out / "overlay").mkdir(parents=True, exist_ok=True)
        (out / "fov").mkdir(parents=True, exist_ok=True)

        npz_files = sorted(ab_dir.glob("*.npz"))
        print(f"[{split}] n={len(npz_files)}")

        for npz_path in tqdm(npz_files, desc=f"{split}: AggloGrid"):
            stem = npz_path.stem
            ab_norm = np.load(npz_path)["ab_norm"].astype(np.float32)  # (H,W,2)
            h, w, _ = ab_norm.shape

            rgb = load_rgb(rgb_dir, stem)
            if rgb is None:
                continue
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            valid = get_fov_mask(rgb)

            # prepare features
            a = robust_norm_in_mask(ab_norm[..., 0], valid)
            b = robust_norm_in_mask(ab_norm[..., 1], valid)
            ab_feat = np.dstack([a, b]).astype(np.float32)

            tex = texture_map(rgb) if USE_TEXTURE else None

            # grid nodes
            nodes, node_valid, centers = build_grid_nodes(h, w, GRID, valid)
            grid_rows = (h + GRID - 1) // GRID
            grid_cols = (w + GRID - 1) // GRID

            # node feature: mean(a,b,texture) + spatial
            X = []
            for idx, (y0, y1, x0, x1) in enumerate(nodes):
                if not node_valid[idx]:
                    X.append([0, 0, 0, 0, 0] if USE_TEXTURE else [0, 0, 0, 0])
                    continue

                pmask = valid[y0:y1, x0:x1]
                # mean in valid pixels of the patch
                aa = a[y0:y1, x0:x1][pmask].mean()
                bb = b[y0:y1, x0:x1][pmask].mean()
                cx, cy = centers[idx]
                if USE_TEXTURE:
                    tt = tex[y0:y1, x0:x1][pmask].mean()
                    X.append([aa, bb, TEXTURE_W * tt, SPATIAL_W * cx, SPATIAL_W * cy])
                else:
                    X.append([aa, bb, SPATIAL_W * cx, SPATIAL_W * cy])

            X = np.array(X, dtype=np.float32)

            # connectivity graph
            conn = build_connectivity(grid_rows, grid_cols, node_valid)

            # Agglomerative clustering (graph-constrained)
            # NOTE: for sklearn>=1.2, use metric='euclidean'; older uses affinity
            agg = AgglomerativeClustering(
                n_clusters=K,
                linkage="ward",
                connectivity=conn
            )

            # fit only on ALL nodes but invalid nodes have dummy features & disconnected => won't matter much.
            labels = agg.fit_predict(X)

            # build cluster map (pixel-level)
            cm = np.full((h, w), -1, np.int32)
            for nid, (y0, y1, x0, x1) in enumerate(nodes):
                if not node_valid[nid]:
                    continue
                cm[y0:y1, x0:x1] = int(labels[nid])
            cm[~valid] = -1

            # visualize cluster map
            cm_vis = np.zeros((h, w), np.uint8)
            levels = np.linspace(60, 255, K).astype(np.uint8)
            for k in range(K):
                cm_vis[cm == k] = int(levels[k])
            cm_vis[~valid] = 0
            save_gray(out / "cluster_map" / f"{stem}.png", cm_vis)
            save_mask(out / "fov" / f"{stem}.png", valid)

            # choose lesion cluster by scoring
            scored = []
            for k in range(K):
                pixel_mask = (cm == k)
                sc, lcc = score_cluster_from_pixel_mask(pixel_mask, ab_feat, valid)
                scored.append((sc, k, lcc))
            scored.sort(reverse=True, key=lambda x: x[0])

            chosen = None
            chosen_k = None
            chosen_rank = None
            chosen_reasons = ""

            for rank, (sc, k_id, lcc) in enumerate(scored, start=1):
                mask = refine_mask(lcc)
                ok, reasons, ar, nc, bt = quality_gate(mask)
                if ok:
                    chosen = mask
                    chosen_k = k_id
                    chosen_rank = rank
                    break

            if chosen is None:
                sc, k_id, lcc = scored[0]
                chosen = refine_mask(lcc)
                ok, reasons, ar, nc, bt = quality_gate(chosen)
                chosen_k = k_id
                chosen_rank = 1
                chosen_reasons = "|".join(reasons) if reasons else "unknown_fail"
            else:
                ar = float(chosen.mean())
                nc = num_components(chosen)
                bt = border_touch_ratio(chosen)

            save_mask(out / "mask" / f"{stem}.png", chosen)
            save_overlay(out / "overlay" / f"{stem}.png", rgb, chosen)

            rows_out.append({
                "split": split,
                "file": stem,
                "method": "AgglomerativeGrid",
                "grid": GRID,
                "k": K,
                "use_texture": int(USE_TEXTURE),
                "spatial_w": SPATIAL_W,
                "chosen_k": int(chosen_k),
                "chosen_rank": int(chosen_rank),
                "mask_area_ratio_in_fov": float(chosen.sum() / (valid.sum() + 1e-6)),
                "num_components": int(nc),
                "border_touch_ratio": float(bt),
                "fail_reasons": chosen_reasons
            })

    df = pd.DataFrame(rows_out)
    df.to_csv(OUT_DIR / "mask_stats.csv", index=False)
    print("Saved:", OUT_DIR / "mask_stats.csv")
    print("Done:", OUT_DIR)

if __name__ == "__main__":
    main()
