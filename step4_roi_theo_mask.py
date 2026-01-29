from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# =========================

STAGE2_DIR = Path("step2_outputs")
STAGE3_DIR = Path("step3_outputs_gray_1_best")  

OUT_DIR = Path("step4_roi_outputs_theo_mask")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

ROI_SIZE = 224
PAD_RATIO = 0.12          
TIGHT_PAD_RATIO = 0.03    
MIN_BBOX_SIDE = 10

SAVE_ROI_CROP = True
SAVE_ROI_CUTOUT = True     


# FALLBACK (ADDED)
FALLBACK_CENTER_RATIO = 0.65     
FALLBACK_VALID_THRESH = 25       
FALLBACK_VALID_CLOSE_K = 21      


# HELPERS

def find_image(path_dir: Path, stem: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg"]:
        p = path_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return Path("")

def load_rgb(path: Path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def load_mask(path: Path):
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    return (m > 127)

def bbox_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max()

def pad_bbox(x0, y0, x1, y1, h, w, pad_ratio):
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    pad = int(round(max(bw, bh) * pad_ratio))
    nx0 = max(0, x0 - pad)
    ny0 = max(0, y0 - pad)
    nx1 = min(w - 1, x1 + pad)
    ny1 = min(h - 1, y1 + pad)
    return nx0, ny0, nx1, ny1

def crop_and_resize(img: np.ndarray, x0, y0, x1, y1, out_size: int, is_mask=False):
    crop = img[y0:y1+1, x0:x1+1]
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)

def save_rgb(path: Path, rgb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)

def save_mask_png(path: Path, mask_bool: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask_bool.astype(np.uint8) * 255))

def largest_cc(binary01: np.ndarray) -> np.ndarray:
    m = (binary01 > 0).astype(np.uint8)
    if m.sum() == 0:
        return m
    n, lab = cv2.connectedComponents(m)
    if n <= 1:
        return m
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    keep = int(np.argmax(areas))
    return (lab == keep).astype(np.uint8)

def fallback_center_square_bbox(rgb: np.ndarray) -> tuple:
    """
    Fallback bbox (square):
    - ưu tiên center của vùng valid (non-black frame) nếu có
    - nếu không, dùng center ảnh
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)

    valid = (gray > FALLBACK_VALID_THRESH).astype(np.uint8)
    k = FALLBACK_VALID_CLOSE_K
    if k % 2 == 0:
        k += 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, ker, iterations=1)
    valid = largest_cc(valid)

    if valid.sum() > 50:
        ys, xs = np.where(valid > 0)
        cx = int(np.round(xs.mean()))
        cy = int(np.round(ys.mean()))
    else:
        cx, cy = w // 2, h // 2

    side = int(round(min(h, w) * FALLBACK_CENTER_RATIO))
    side = max(32, min(side, min(h, w)))

    half = side // 2
    x0 = max(0, cx - half)
    y0 = max(0, cy - half)
    x1 = min(w - 1, x0 + side - 1)
    y1 = min(h - 1, y0 + side - 1)


    side2 = min(x1 - x0 + 1, y1 - y0 + 1)
    x1 = x0 + side2 - 1
    y1 = y0 + side2 - 1
    return x0, y0, x1, y1


# MAIN

def main():
    logs = []

    for split in SPLITS:
        img_dir = STAGE2_DIR / split / "clahe_rgb_256"
        mask_dir = STAGE3_DIR / split / "mask"

        if not img_dir.is_dir():
            print(f"[{split}] ERROR missing: {img_dir}")
            continue
        if not mask_dir.is_dir():
            print(f"[{split}] ERROR missing: {mask_dir}")
            continue

        # outputs
        out_crop_rgb  = OUT_DIR / split / f"roi_rgb_{ROI_SIZE}"
        out_crop_mask = OUT_DIR / split / f"roi_mask_{ROI_SIZE}"
        out_tight_rgb = OUT_DIR / split / f"roi_tight_rgb_{ROI_SIZE}"
        out_tight_msk = OUT_DIR / split / f"roi_tight_mask_{ROI_SIZE}"
        out_cutout    = OUT_DIR / split / f"roi_cutout_{ROI_SIZE}"

        for d in [out_crop_rgb, out_crop_mask, out_tight_rgb, out_tight_msk, out_cutout]:
            d.mkdir(parents=True, exist_ok=True)

        mask_files = sorted(list(mask_dir.glob("*.png")) + list(mask_dir.glob("*.jpg")))
        print(f"\n[{split}] masks: {len(mask_files)}")

        for mp in tqdm(mask_files, desc=f"{split}: ROI"):
            stem = mp.stem

            ip = find_image(img_dir, stem)
            if not ip.is_file():
                logs.append((split, stem, "missing_rgb_image", -1, -1, -1, -1))
                continue

            rgb = load_rgb(ip)
            mask = load_mask(mp)
            if rgb is None or mask is None:
                logs.append((split, stem, "read_fail", -1, -1, -1, -1))
                continue

            h, w = mask.shape
            bb = bbox_from_mask(mask)

            use_fallback = False
            reason = "ok"

            if bb is None:
                use_fallback = True
                reason = "fallback_empty_mask"
            else:
                x0, y0, x1, y1 = bb
                bw, bh = (x1-x0+1), (y1-y0+1)
                if bw < MIN_BBOX_SIDE or bh < MIN_BBOX_SIDE:
                    use_fallback = True
                    reason = "fallback_bbox_too_small"

            if use_fallback:
                """fallback bbox: center square crop """
                x0, y0, x1, y1 = fallback_center_square_bbox(rgb)
                mask = np.zeros((h, w), dtype=bool)

        
            px0, py0, px1, py1 = pad_bbox(x0, y0, x1, y1, h, w, PAD_RATIO)
            roi_rgb = crop_and_resize(rgb, px0, py0, px1, py1, ROI_SIZE, is_mask=False)
            roi_m   = crop_and_resize(mask.astype(np.uint8), px0, py0, px1, py1, ROI_SIZE, is_mask=True) > 0

            if SAVE_ROI_CROP:
                save_rgb(out_crop_rgb / f"{stem}.png", roi_rgb)
                save_mask_png(out_crop_mask / f"{stem}.png", roi_m)

            tx0, ty0, tx1, ty1 = pad_bbox(x0, y0, x1, y1, h, w, TIGHT_PAD_RATIO)
            tight_rgb = crop_and_resize(rgb, tx0, ty0, tx1, ty1, ROI_SIZE, is_mask=False)
            tight_m   = crop_and_resize(mask.astype(np.uint8), tx0, ty0, tx1, ty1, ROI_SIZE, is_mask=True) > 0
            save_rgb(out_tight_rgb / f"{stem}.png", tight_rgb)
            save_mask_png(out_tight_msk / f"{stem}.png", tight_m)

    
            if SAVE_ROI_CUTOUT:
                cut = tight_rgb.copy()
                cut[~tight_m] = 0
                save_rgb(out_cutout / f"{stem}.png", cut)

            logs.append((split, stem, reason, x0, y0, x1, y1))

    df = pd.DataFrame(logs, columns=["split", "stem", "status", "x0", "y0", "x1", "y1"])
    df.to_csv(OUT_DIR / "roi_log.csv", index=False)
    print("\nSaved:", (OUT_DIR / "roi_log.csv").resolve())
    print(df["status"].value_counts())
    print("\nDone. Outputs at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
