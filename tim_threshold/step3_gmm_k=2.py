from pathlib import Path
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm

STEP2_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step2_outputs")
OUT_DIR   = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\step3_outputs_gmm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]
K = 2
RANDOM_SEED = 42
MAX_PIXELS_FIT = 80000

# area constraint để tránh mask rỗng / quá nhỏ
AREA_MIN = 0.03
AREA_MAX = 0.90

# postprocess
CLOSE_KERNEL = 11
OPEN_KERNEL  = 7
KEEP_TOP_COMPONENTS = 2
MIN_COMP_AREA = 120

def load_rgb(rgb_dir: Path, stem: str):
    for ext in [".png", ".jpg", ".jpeg"]:
        p = rgb_dir / f"{stem}{ext}"
        if p.exists():
            bgr = cv2.imread(str(p))
            if bgr is None:
                return None
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return None

def fov_mask(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, 8)
    if n <= 1:
        return np.ones(gray.shape, bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == best).astype(np.uint8) * 255
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, iterations=1)
    return m > 0

def standardize_with_ref(X, mu, sd):
    return (X - mu) / (sd + 1e-6)

def postprocess(mask, valid):
    m = (mask.astype(np.uint8) * 255)
    m[~valid] = 0

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k1, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k2, iterations=1)

    bw = (m > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return bw.astype(bool)

    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1]

    keep = []
    for i in order:
        if areas[i] >= MIN_COMP_AREA:
            keep.append(1 + int(i))
        if len(keep) >= KEEP_TOP_COMPONENTS:
            break

    out = np.zeros_like(bw, dtype=bool)
    for kid in keep:
        out |= (lab == kid)
    return out

def save_cluster_imgs(rgb, labels_map, valid, outdir, stem):
    outdir.mkdir(parents=True, exist_ok=True)
    for k in range(K):
        img = np.zeros_like(rgb)
        mk = (labels_map == k) & valid
        img[mk] = rgb[mk]
        cv2.imwrite(str(outdir / f"{stem}_cluster{k+1}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

def save_overlay(rgb, mask, outdir, stem):
    outdir.mkdir(parents=True, exist_ok=True)
    overlay = rgb.astype(np.float32).copy()
    m = mask
    overlay[m, 0] = np.clip(overlay[m, 0] * 0.25 + 255 * 0.75, 0, 255)
    overlay[m, 1] = overlay[m, 1] * 0.60
    overlay[m, 2] = overlay[m, 2] * 0.60
    cv2.imwrite(str(outdir / f"{stem}.png"), cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))

def choose_lesion_component(resp, gray01, ab, valid):
    """
    resp: (N,2) responsibilities for valid pixels (flattened)
    lesion component: darker (mean gray thấp) + chroma cao hơn
    """
    a = ab[:, :, 0].reshape(-1)
    b = ab[:, :, 1].reshape(-1)
    chroma = np.sqrt(a*a + b*b)

    g = gray01.reshape(-1)

    idx = np.where(valid.reshape(-1))[0]
    g = g[idx]
    c = chroma[idx]

    comp_scores = []
    for k in range(K):
        w = resp[:, k]
        w_sum = float(w.sum()) + 1e-9
        mean_g = float((w * g).sum() / w_sum)
        mean_c = float((w * c).sum() / w_sum)
        # lesion: tối hơn + chroma mạnh
        score = 1.0 * mean_c + 0.9 * (-mean_g)
        comp_scores.append(score)

    return int(np.argmax(comp_scores))

def threshold_by_area(prob_map, valid):
    """
    Chọn threshold sao cho area_ratio nằm trong [AREA_MIN, AREA_MAX]
    Nếu không đạt, fallback: lấy top quantile.
    """
    p = prob_map[valid]
    if p.size < 50:
        return 0.5

    # thử các threshold từ cao -> thấp
    for t in np.linspace(0.95, 0.30, 14):
        m = (prob_map >= t) & valid
        r = float(m.sum()) / float(valid.sum())
        if AREA_MIN <= r <= AREA_MAX:
            return float(t)

    # fallback: lấy top (1-AREA_MIN) quantile để KHÔNG rỗng
    # ví dụ AREA_MIN=0.03 => lấy top 97%
    q = max(0.05, 1.0 - AREA_MIN)
    t = float(np.quantile(p, q))
    return t

def run_split(split: str):
    from sklearn.mixture import GaussianMixture

    ab_dir  = STEP2_DIR / split / "ab_norm_npz"
    rgb_dir = STEP2_DIR / split / "clahe_rgb_256"

    out_split = OUT_DIR / split
    (out_split / "clusters").mkdir(parents=True, exist_ok=True)
    (out_split / "lesion_mask").mkdir(parents=True, exist_ok=True)
    (out_split / "overlay").mkdir(parents=True, exist_ok=True)

    rows = []
    for npz_path in tqdm(sorted(ab_dir.glob("*.npz")), desc=f"GMM K=2 stable [{split}]"):
        stem = npz_path.stem

        ab = np.load(npz_path)["ab_norm"].astype(np.float32)  # (H,W,2)
        h, w, _ = ab.shape

        rgb = load_rgb(rgb_dir, stem)
        if rgb is None:
            continue
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

        valid = fov_mask(rgb)

        gray01 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

        # ===== build features (valid pixels) =====
        idx = np.where(valid.reshape(-1))[0]
        X = np.stack([
            ab[:, :, 0].reshape(-1)[idx],
            ab[:, :, 1].reshape(-1)[idx],
        ], axis=1).astype(np.float32)

        # IMPORTANT: standardize ONCE using valid pixels
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True) + 1e-6
        Xn = standardize_with_ref(X, mu, sd)

        # sample to fit
        if len(Xn) > MAX_PIXELS_FIT:
            rng = np.random.default_rng(RANDOM_SEED)
            sel = rng.choice(len(Xn), size=MAX_PIXELS_FIT, replace=False)
            X_fit = Xn[sel]
        else:
            X_fit = Xn

        gmm = GaussianMixture(
            n_components=K,
            covariance_type="full",
            random_state=RANDOM_SEED,
            reg_covar=1e-6,
            max_iter=250
        )
        gmm.fit(X_fit)

        # responsibilities for ALL valid pixels (same scaling!)
        resp = gmm.predict_proba(Xn)  # (N,2)
        labels = resp.argmax(axis=1).astype(np.int32)

        labels_map = np.full((h*w,), -1, np.int32)
        labels_map[idx] = labels
        labels_map = labels_map.reshape(h, w)

        save_cluster_imgs(rgb, labels_map, valid, out_split / "clusters", stem)

        # choose lesion component robustly
        lesion_k = choose_lesion_component(resp, gray01, ab, valid)

        # probability map of lesion component
        prob_map = np.zeros((h*w,), np.float32)
        prob_map[idx] = resp[:, lesion_k].astype(np.float32)
        prob_map = np.clip(prob_map.reshape(h, w), 0, 1)

        # adaptive threshold to avoid empty mask
        thr = threshold_by_area(prob_map, valid)
        lesion_mask = (prob_map >= thr) & valid
        lesion_mask = postprocess(lesion_mask, valid)

        cv2.imwrite(str(out_split / "lesion_mask" / f"{stem}.png"),
                    (lesion_mask.astype(np.uint8) * 255))
        save_overlay(rgb, lesion_mask, out_split / "overlay", stem)

        area_ratio = float(lesion_mask.sum()) / max(1.0, float(valid.sum()))
        rows.append({
            "split": split,
            "file": stem,
            "lesion_component": lesion_k,
            "thr": thr,
            "lesion_area_ratio": area_ratio
        })

    return rows

def main():
    all_rows = []
    for s in SPLITS:
        all_rows += run_split(s)
    pd.DataFrame(all_rows).to_csv(OUT_DIR / "run_log.csv", index=False)
    print("Done. Outputs:", OUT_DIR)

if __name__ == "__main__":
    main()
