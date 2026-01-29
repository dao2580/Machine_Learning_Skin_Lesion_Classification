from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# =========================
STAGE2_DIR = Path("step2_outputs") 
STAGE3_DIR = Path("step3_outputs_gray_1_best")

OUT_DIR = Path("step4_roi_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "val", "test"]

# ROI settings
ROI_SIZE = 224          # resize ROI về 224x224
PAD_RATIO = 0.15        
MIN_BBOX_SIDE = 10      

# Fallback settings 
FALLBACK_CENTER_CROP = True
FALLBACK_CROP_SIZE = ROI_SIZE  # 224

# Optional: 
APPLY_MASK_TO_ROI = False

# HELPERS
def list_images(img_dir: Path):
    exts = (".png", ".jpg", ".jpeg")
    files = []
    for ext in exts:
        files += list(img_dir.glob(f"*{ext}"))
    return sorted(files)

def find_image(path_dir: Path, stem: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg"]:
        p = path_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return Path("")

def find_mask(mask_dir: Path, stem: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg"]:
        p = mask_dir / f"{stem}{ext}"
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
    if len(xs) == 0 or len(ys) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    return x0, y0, x1, y1 

def pad_bbox(x0, y0, x1, y1, h, w, pad_ratio=0.15):
    bw = (x1 - x0 + 1)
    bh = (y1 - y0 + 1)
    pad = int(round(max(bw, bh) * pad_ratio))

    nx0 = max(0, x0 - pad)
    ny0 = max(0, y0 - pad)
    nx1 = min(w - 1, x1 + pad)
    ny1 = min(h - 1, y1 + pad)
    return nx0, ny0, nx1, ny1

def crop_and_resize(img: np.ndarray, x0, y0, x1, y1, out_size: int, is_mask=False):
    crop = img[y0:y1+1, x0:x1+1]
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    crop_rs = cv2.resize(crop, (out_size, out_size), interpolation=interp)
    return crop_rs

def center_crop_square(rgb: np.ndarray, crop_size: int):
    h, w = rgb.shape[:2]
    cs = int(crop_size)
    cs = min(cs, h, w)
    y0 = (h - cs) // 2
    x0 = (w - cs) // 2
    y1 = y0 + cs
    x1 = x0 + cs
    crop = rgb[y0:y1, x0:x1]
    return crop, (x0, y0, x1 - 1, y1 - 1)

def save_rgb(path: Path, rgb: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)

def save_mask_png(path: Path, mask_bool: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask_bool.astype(np.uint8) * 255))

# MAIN
def main():
    logs = []

    for split in SPLITS:
        img_dir = STAGE2_DIR / split / "clahe_rgb_256"
        mask_dir = STAGE3_DIR / split / "mask"

        if not img_dir.is_dir():
            print(f"[{split}] ERROR: missing {img_dir}")
            continue
        if not mask_dir.is_dir():
            print(f"[{split}] WARN: missing {mask_dir} -> will run ALL as fallback")
            

        out_rgb_dir  = OUT_DIR / split / f"roi_rgb_{ROI_SIZE}"
        out_mask_dir = OUT_DIR / split / f"roi_mask_{ROI_SIZE}"
        out_rgb_dir.mkdir(parents=True, exist_ok=True)
        out_mask_dir.mkdir(parents=True, exist_ok=True)

        img_files = list_images(img_dir)
        print(f"\n[{split}] images: {len(img_files)}")

        for ip in tqdm(img_files, desc=f"{split}: ROI"):
            stem = ip.stem

            rgb = load_rgb(ip)
            if rgb is None:
                logs.append((split, stem, "read_fail_rgb", -1, -1, -1, -1))
                continue

            h, w = rgb.shape[:2]

            
            mp = find_mask(mask_dir, stem) if mask_dir.is_dir() else Path("")
            mask = load_mask(mp) if mp.is_file() else None

            used_fallback = False
            status = "ok"

            if mask is not None:
                bb = bbox_from_mask(mask)
                if bb is not None:
                    x0, y0, x1, y1 = bb
                    bw, bh = (x1-x0+1), (y1-y0+1)

                    if bw >= MIN_BBOX_SIDE and bh >= MIN_BBOX_SIDE:
                        px0, py0, px1, py1 = pad_bbox(x0, y0, x1, y1, h, w, PAD_RATIO)
                        roi_rgb = crop_and_resize(rgb,  px0, py0, px1, py1, ROI_SIZE, is_mask=False)
                        roi_m   = crop_and_resize(mask.astype(np.uint8), px0, py0, px1, py1, ROI_SIZE, is_mask=True) > 0

                        if APPLY_MASK_TO_ROI:
                            roi_rgb = roi_rgb.copy()
                            roi_rgb[~roi_m] = 0

                        save_rgb(out_rgb_dir / f"{stem}.png", roi_rgb)
                        save_mask_png(out_mask_dir / f"{stem}.png", roi_m)

                        logs.append((split, stem, "ok", px0, py0, px1, py1))
                        continue
                    else:
                        status = "bbox_too_small"
                else:
                    status = "empty_mask"
            else:
                status = "mask_missing"

            # ---- Fallback center-crop ROI 
            if FALLBACK_CENTER_CROP:
                used_fallback = True
                crop, (fx0, fy0, fx1, fy1) = center_crop_square(rgb, FALLBACK_CROP_SIZE)
                roi_rgb = cv2.resize(crop, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)

                
                roi_m = np.ones((ROI_SIZE, ROI_SIZE), dtype=bool)

                save_rgb(out_rgb_dir / f"{stem}.png", roi_rgb)
                save_mask_png(out_mask_dir / f"{stem}.png", roi_m)

                logs.append((split, stem, f"fallback_center_crop_from_{status}", fx0, fy0, fx1, fy1))
            else:
                
                logs.append((split, stem, status, 0, 0, 0, 0))

    df = pd.DataFrame(logs, columns=["split", "stem", "status", "x0", "y0", "x1", "y1"])
    df.to_csv(OUT_DIR / "roi_log.csv", index=False)
    print("\nSaved log:", (OUT_DIR / "roi_log.csv").resolve())
    print(df["status"].value_counts())
    print("\nDone. Outputs at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
