from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# CONFIG

STAGE2_DIR = Path("step2_outputs")              
OUT_DIR    = Path("step3_outputs_gray_1_best")  
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# KMeans 
K = 3
ATTEMPTS = 10

MIN_MASK_AREA = 0.01   
MAX_MASK_AREA = 0.70   

# Morphology
KERNEL = (7, 7)

BORDER_DARK_THR = 12   
REMOVE_BORDER_CC = True

# PATH HELPERS

def list_gray_files(split: str):
    gdir = STAGE2_DIR / split / "gray_256"
    if not gdir.is_dir():
        return []
    return sorted(list(gdir.glob("*.png")) + list(gdir.glob("*.jpg")) + list(gdir.glob("*.jpeg")))

def color_path(split: str, stem: str) -> Path:
    p = STAGE2_DIR / split / "clahe_rgb_256" / f"{stem}.png"
    if p.is_file(): return p
    p = STAGE2_DIR / split / "clahe_rgb_256" / f"{stem}.jpg"
    if p.is_file(): return p
    return Path("")

# UTILS
def largest_cc(mask: np.ndarray) -> np.ndarray:
    m = (mask.astype(np.uint8) * 255)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    return (lab == best)

def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = (mask.astype(np.uint8) * 255)
    h, w = m.shape
    ff = m.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    m2 = cv2.bitwise_or(m, holes)
    return (m2 > 0)

def refine_mask(mask: np.ndarray) -> np.ndarray:
    m = (mask.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  kernel, iterations=1)
    m = (m > 0)
    m = largest_cc(m)
    m = fill_holes(m)
    return m

def touches_border(mask: np.ndarray, pad=1) -> bool:
    h, w = mask.shape
    b = np.zeros_like(mask, dtype=bool)
    b[:pad, :] = True
    b[-pad:, :] = True
    b[:, :pad] = True
    b[:, -pad:] = True
    return bool((mask & b).any())

def overlay_mask_on_bgr(bgr: np.ndarray, mask: np.ndarray, alpha=0.45) -> np.ndarray:
    out = bgr.copy()
    red = np.zeros_like(bgr)
    red[..., 2] = 255
    m = mask.astype(bool)
    out[m] = (out[m] * (1 - alpha) + red[m] * alpha).astype(np.uint8)
    return out

def draw_contour_on_bgr(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = bgr.copy()
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 0, 255), 2)
    return out


# BORDER/FRAME HANDLING

def suppress_dark_border(gray: np.ndarray) -> np.ndarray:
    """
    Nếu ảnh có khung đen, coi vùng rất tối là "border", rồi thay nó bằng median của vùng sáng.
    (giúp KMeans không chọn cả nền đen thành lesion)
    """
    if not REMOVE_BORDER_CC:
        return gray

    dark = gray <= BORDER_DARK_THR
    if dark.mean() < 0.01:
        return gray

    
    bright = gray[~dark]
    if bright.size == 0:
        return gray
    med = int(np.median(bright))

    out = gray.copy()
    out[dark] = med
    return out

# KMEANS (gray + gradient)
def kmeans_gray_grad(gray: np.ndarray, k=3) -> np.ndarray:
    """
    Feature = [gray_norm, grad_norm]
    Return cluster_map (H,W) with labels 0..k-1
    """
    g = gray.astype(np.float32)

    
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    # normalize
    g_norm = (g - g.min()) / (g.max() - g.min() + 1e-6)
    grad_norm = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)

    X = np.stack([g_norm, grad_norm], axis=-1).reshape(-1, 2).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    flags = cv2.KMEANS_PP_CENTERS
    _, labels, centers = cv2.kmeans(X, k, None, criteria, ATTEMPTS, flags)

    return labels.reshape(gray.shape[:2]), centers.reshape(k, 2)

def pick_lesion_cluster(gray: np.ndarray, cluster_map: np.ndarray, centers: np.ndarray) -> int:
    """
    Chọn cluster lesion theo score:
    - lesion thường tối hơn => gray thấp
    - lesion thường có biên/texture => grad cao (gián tiếp qua centers[:,1])
    - tránh cluster "dính viền ảnh" (border-touch penalty)
    - ưu tiên cluster có phần nằm gần tâm (nhẹ thôi, KHÔNG cắt tròn)
    """
    h, w = gray.shape
    cy, cx = h // 2, w // 2

    best_k = 0
    best_score = -1e18

    for k in range(centers.shape[0]):
        m = (cluster_map == k)

    
        m_lcc = largest_cc(m)
        area = float(m_lcc.mean())

        if area < 0.002:
            continue

        center_patch = m_lcc[max(cy-12,0):min(cy+12,h), max(cx-12,0):min(cx+12,w)]
        center_score = float(center_patch.mean())

        border_pen = 1.0 if touches_border(m_lcc, pad=2) else 0.0

        g_mean = float(centers[k, 0])
        grad_mean = float(centers[k, 1])

        
        score = (-2.0 * g_mean) + (1.0 * grad_mean) + (0.6 * center_score) - (2.5 * border_pen)

        
        if area > 0.75:
            score -= 2.0

        if score > best_score:
            best_score = score
            best_k = k

    return int(best_k)


def shrink_mask_by_distance(mask: np.ndarray, target_max_area: float) -> np.ndarray:
    """
    Nếu mask quá lớn -> shrink bằng distance transform từ viền mask.
    Cách này giữ hình dạng theo viền lesion tốt hơn, không tạo đĩa tròn theo tâm.
    """
    m = mask.astype(np.uint8)
    area = m.mean()
    if area <= target_max_area:
        return mask

    
    dist = cv2.distanceTransform((m * 255), cv2.DIST_L2, 3)

    
    for t in np.linspace(0.5, dist.max(), 25):
        m2 = dist >= t
        m2 = largest_cc(m2)
        m2 = fill_holes(m2)
        if m2.mean() <= target_max_area and m2.mean() >= MIN_MASK_AREA:
            return m2

    # fallback
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, KERNEL)
    m2 = m.copy()
    for _ in range(10):
        m2 = cv2.erode(m2, kernel, iterations=1)
        mm = (m2 > 0)
        mm = largest_cc(mm)
        mm = fill_holes(mm)
        if mm.mean() <= target_max_area and mm.mean() >= MIN_MASK_AREA:
            return mm

    return mask

# MAIN

def main():
    logs = []

    for split in SPLITS:
        gray_files = list_gray_files(split)
        if len(gray_files) == 0:
            print(f"[{split}] ERROR: no gray images found in {STAGE2_DIR / split / 'gray_256'}")
            continue

        out_mask_dir    = OUT_DIR / split / "mask"
        out_overlay_dir  = OUT_DIR / split / "overlay"
        out_contour_dir  = OUT_DIR / split / "contour"
        out_clusters_dir = OUT_DIR / split / "clusters"
        out_labelmap_dir = OUT_DIR / split / "cluster_labelmap"

        for d in [out_mask_dir, out_overlay_dir, out_contour_dir, out_clusters_dir, out_labelmap_dir]:
            d.mkdir(parents=True, exist_ok=True)

        print(f"\n[{split}] files: {len(gray_files)} | K={K} | gray+grad KMeans")

        for gp in tqdm(gray_files, desc=f"{split}: step3"):
            stem = gp.stem
            gray = cv2.imread(str(gp), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                logs.append((split, stem, "cannot_read_gray", -1.0))
                continue

            
            gray2 = suppress_dark_border(gray)

            
            cluster_map, centers = kmeans_gray_grad(gray2, k=K)
            lesion_k = pick_lesion_cluster(gray2, cluster_map, centers)
            mask0 = (cluster_map == lesion_k)

            
            mask = refine_mask(mask0)

            
            area = float(mask.mean())
            issue = None
            if area < MIN_MASK_AREA:
                issue = "mask_too_small"
            elif area > MAX_MASK_AREA:
                issue = "mask_too_large"
                mask = shrink_mask_by_distance(mask, target_max_area=MAX_MASK_AREA)
                area2 = float(mask.mean())
                if area2 > MAX_MASK_AREA:
                    issue = "mask_still_too_large"

            if issue:
                logs.append((split, stem, issue, float(mask.mean())))

            #save mask
            mask_name = f"{stem}.png"
            cv2.imwrite(str(out_mask_dir / mask_name), (mask.astype(np.uint8) * 255))

            
            cp = color_path(split, stem)
            if cp.is_file():
                bgr = cv2.imread(str(cp), cv2.IMREAD_COLOR)
                if bgr is not None:
                    ov = overlay_mask_on_bgr(bgr, mask, alpha=0.45)
                    ct = draw_contour_on_bgr(bgr, mask)
                    cv2.imwrite(str(out_overlay_dir / mask_name), ov)
                    cv2.imwrite(str(out_contour_dir / mask_name), ct)
                else:
                    logs.append((split, stem, "cannot_read_color", float(mask.mean())))
            else:
                logs.append((split, stem, "missing_color_for_overlay", float(mask.mean())))

            
            cm_vis = (cluster_map.astype(np.float32) * (255.0 / max(1, K - 1))).astype(np.uint8)
            cm_color = cv2.applyColorMap(cm_vis, cv2.COLORMAP_JET)
            cv2.imwrite(str(out_labelmap_dir / mask_name), cm_color)

            # cluster images on COLOR
            if cp.is_file():
                bgr = cv2.imread(str(cp), cv2.IMREAD_COLOR)
                if bgr is not None:
                    for cid in range(K):
                        out = np.zeros_like(bgr)
                        m = (cluster_map == cid)
                        out[m] = bgr[m]
                        cv2.imwrite(str(out_clusters_dir / f"{stem}_k{cid}.png"), out)

    # save log
    if logs:
        df = pd.DataFrame(logs, columns=["split", "stem", "issue", "area_ratio"])
        df.to_csv(OUT_DIR / "stage3_log.csv", index=False)
        print("\nSaved log:", (OUT_DIR / "stage3_log.csv").resolve(), "Issues:", len(df))
        print(df["issue"].value_counts())
    else:
        print("\nNo issues logged.")

    print("\nDone. Outputs at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
