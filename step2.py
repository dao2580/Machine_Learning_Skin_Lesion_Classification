# step2.py  (FIXED to match your step3.py expecting ab_norm_npz + key "ab_norm")
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

# CONFIG
PREP_DIR = Path("prepared_data")
SPLITS = {
    "train": PREP_DIR / "train_70.csv",
    "val":   PREP_DIR / "val_10.csv",
    "test":  PREP_DIR / "test_20.csv",
}

OUT_DIR = Path("step2_outputs")

IMG_SIZE = (256, 256)  

# CLAHE on L channel (LAB)
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

# Save options
SAVE_CLAHE_RGB = True     
SAVE_GRAY_256  = True     
SAVE_NPZ_ABNORM = True    

# HELPERS

def safe_name_from_img_path(img_path: str) -> str:
    """
    Make filename stable & avoid collisions:
    e.g. images/A1l/AaI010.jpg -> A1l__AaI010.jpg
    """
    p = Path(str(img_path))
    parent = p.parent.name
    return f"{parent}__{p.name}" if parent else p.name

def read_resize_bgr(path: str) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)

def apply_clahe_on_L(bgr_256: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return:
      clahe_bgr: BGR after CLAHE on L channel
      L2_uint8 : enhanced L (uint8)
      lab2     : LAB after CLAHE on L (uint8)
    """
    lab = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    L2 = clahe.apply(L)

    lab2 = cv2.merge([L2, A, B])
    clahe_bgr = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    return clahe_bgr, L2, lab2

def ab_norm_from_lab(lab2: np.ndarray) -> np.ndarray:
    """
    Your step3 expects ab_norm in [0,1].
    OpenCV LAB A,B are uint8 [0..255] -> normalize /255.
    Return shape: (H,W,2) float32 in [0,1]
    """
    A = lab2[:, :, 1].astype(np.float32) / 255.0
    B = lab2[:, :, 2].astype(np.float32) / 255.0
    return np.stack([A, B], axis=-1).astype(np.float32)

def L_norm_from_uint8(L2: np.ndarray) -> np.ndarray:
    return (L2.astype(np.float32) / 255.0)

def gray_norm_from_bgr(bgr_256: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2GRAY)
    return (g.astype(np.float32) / 255.0)

def ensure_dirs(split: str):
    (OUT_DIR / split).mkdir(parents=True, exist_ok=True)
    if SAVE_CLAHE_RGB:
        (OUT_DIR / split / "clahe_rgb_256").mkdir(parents=True, exist_ok=True)
    if SAVE_GRAY_256:
        (OUT_DIR / split / "gray_256").mkdir(parents=True, exist_ok=True)
    if SAVE_NPZ_ABNORM:
        (OUT_DIR / split / "ab_norm_npz").mkdir(parents=True, exist_ok=True)


# MAIN

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs = []

    for split, csv_path in SPLITS.items():
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split CSV: {csv_path.resolve()}")

        ensure_dirs(split)
        df = pd.read_csv(csv_path)
        if "img_path" not in df.columns:
            raise ValueError(f"{csv_path.name} missing 'img_path' column. Columns: {df.columns.tolist()}")

        print(f"\n[{split}] rows: {len(df)}")

        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{split}: step2"):
            img_path = str(row["img_path"])
            name = safe_name_from_img_path(img_path)
            stem = Path(name).stem

            bgr = read_resize_bgr(img_path)
            if bgr is None:
                logs.append((split, img_path, "read_fail"))
                continue

            clahe_bgr, L2, lab2 = apply_clahe_on_L(bgr)

            
            ab_norm = ab_norm_from_lab(lab2)            
            L_norm  = L_norm_from_uint8(L2)           
            g_norm  = gray_norm_from_bgr(clahe_bgr)     

    
            if SAVE_CLAHE_RGB:
                cv2.imwrite(str(OUT_DIR / split / "clahe_rgb_256" / name), clahe_bgr)

            if SAVE_GRAY_256:
                g_uint8 = (g_norm * 255.0).clip(0, 255).astype(np.uint8)
                cv2.imwrite(str(OUT_DIR / split / "gray_256" / f"{stem}.png"), g_uint8)

            
            if SAVE_NPZ_ABNORM:
                np.savez_compressed(
                    OUT_DIR / split / "ab_norm_npz" / f"{stem}.npz",
                    ab_norm=ab_norm.astype(np.float32),
                    L_norm=L_norm.astype(np.float32),
                    gray_norm=g_norm.astype(np.float32),
                    img_path=np.array([img_path], dtype=object),
                )

    if logs:
        pd.DataFrame(logs, columns=["split", "img_path", "issue"]).to_csv(
            OUT_DIR / "step2_log.csv", index=False
        )
        print("\nSaved log:", (OUT_DIR / "step2_log.csv").resolve(), "Issues:", len(logs))
    else:
        print("\nNo issues logged.")

    print("\nDone. Outputs at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
