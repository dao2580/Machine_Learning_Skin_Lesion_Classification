from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

# ===== CONFIG =====
STAGE2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR    = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\tim_threshold\step3_outputs_lan2_slic")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPLITS = ["train","val","test"]

# SLIC
NUM_SUPERPIXELS = 350
SLIC_COMPACTNESS = 20     # lớn -> superpixel tròn gọn hơn, nhỏ -> bám biên nhiều hơn

# clustering
K = 3

def load_rgb(rgb_dir: Path, stem: str):
    for ext in [".png",".jpg",".jpeg"]:
        p = rgb_dir / f"{stem}{ext}"
        if p.exists():
            bgr = cv2.imread(str(p))
            if bgr is None: return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return None

def fov_mask(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (7,7), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1: return np.ones(gray.shape, bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == best).astype(np.uint8)*255
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11,11))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)
    return m > 0

def texture(gray01):
    gx = cv2.Sobel(gray01, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray01, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx*gx + gy*gy)
    return mag / (mag.max()+1e-6)

def run_split(split):
    ab_dir = STAGE2_DIR / split / "ab_norm_npz"
    rgb_dir = STAGE2_DIR / split / "clahe_rgb_256"
    out = OUT_DIR / split
    (out/"cluster_map").mkdir(parents=True, exist_ok=True)
    (out/"overlay").mkdir(parents=True, exist_ok=True)

    rows=[]
    npz_files = sorted(ab_dir.glob("*.npz"))
    for npz_path in tqdm(npz_files, desc=f"{split}: SLIC+KMeans"):
        stem = npz_path.stem
        ab = np.load(npz_path)["ab_norm"].astype(np.float32)  # (H,W,2)
        h,w,_ = ab.shape
        rgb = load_rgb(rgb_dir, stem)
        if rgb is None:
            continue
        rgb = cv2.resize(rgb, (w,h), interpolation=cv2.INTER_AREA)
        valid = fov_mask(rgb)

        gray01 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)/255.0
        tex = texture(gray01)

        # --- SLIC superpixels ---
        slic = cv2.ximgproc.createSuperpixelSLIC(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            region_size=max(5, int(np.sqrt(h*w/NUM_SUPERPIXELS))),
            ruler=SLIC_COMPACTNESS
        )
        slic.iterate(10)
        sp = slic.getLabels()  # (H,W) superpixel id
        n_sp = slic.getNumberOfSuperpixels()

        # compute per-superpixel features inside FOV
        feats=[]
        sp_ids=[]
        for sid in range(n_sp):
            m = (sp==sid) & valid
            if m.sum() < 30:  # ignore tiny superpixel/outside
                continue
            a_mean = float(ab[...,0][m].mean())
            b_mean = float(ab[...,1][m].mean())
            t_mean = float(tex[m].mean())
            # centroid
            ys, xs = np.where(m)
            cy = float(ys.mean())/max(1,h-1)
            cx = float(xs.mean())/max(1,w-1)
            feats.append([a_mean, b_mean, t_mean, cx, cy])
            sp_ids.append(sid)

        X = np.array(feats, dtype=np.float32)
        if len(X) < K:
            continue

        # kmeans on superpixels
        criteria = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
        _, labels, _ = cv2.kmeans(X, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS)

        # build cluster map from superpixel labels
        cm = np.full((h,w), -1, np.int32)
        for sid, lab in zip(sp_ids, labels.reshape(-1)):
            cm[sp==sid] = int(lab)
        cm[~valid] = -1

        # visualize (grayscale levels)
        cm_vis = np.zeros((h,w), np.uint8)
        levels = np.linspace(60,255,K).astype(np.uint8)
        for k in range(K):
            cm_vis[cm==k] = int(levels[k])
        cv2.imwrite(str(out/"cluster_map"/f"{stem}.png"), cm_vis)

        # overlay just to view clusters quickly
        overlay = rgb.copy()
        # mark cluster 0 as red-ish for debug (you can change)
        m0 = (cm==0)
        overlay[m0,0] = np.clip(overlay[m0,0]*0.3+255*0.7,0,255)
        overlay[m0,1] = overlay[m0,1]*0.7
        overlay[m0,2] = overlay[m0,2]*0.7
        cv2.imwrite(str(out/"overlay"/f"{stem}.png"), cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

        rows.append({"split":split,"file":stem,"n_superpixels":len(sp_ids)})

    return rows

def main():
    all_rows=[]
    for s in SPLITS:
        all_rows += run_split(s)
    pd.DataFrame(all_rows).to_csv(OUT_DIR/"run_log.csv", index=False)
    print("Saved:", OUT_DIR/"run_log.csv")

if __name__ == "__main__":
    main()
