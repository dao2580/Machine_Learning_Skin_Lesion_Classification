from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
import pywt

from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

# =========================
# CONFIG (match your folders)
# =========================
ROI_ROOT = Path("step4_roi_outputs")     # has train/roi_rgb_224/*.png
CSV_ROOT = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\xulibandau\prepared_data")         # train_70.csv, val_10.csv, test_20.csv

CSV_MAP = {
    "train": "train_70.csv",
    "val":   "val_10.csv",
    "test":  "test_20.csv",
}

SPLITS = ["train", "val", "test"]

# IMPORTANT: your ROI folders
ROI_SUBDIR = "roi_rgb_224"   # <-- FIXED (use roi_rgb_224, not roi/)
ROI_SIZE = 224

OUT_DIR = Path("step5_outputs_feature_engineering")
OUT_DIR.mkdir(parents=True, exist_ok=True)

PCA_VARIANCE = 0.95

# GLCM params
GLCM_LEVELS = 32
GLCM_DISTANCES = [1, 2, 4]
GLCM_ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]

# =========================
# HELPERS
# =========================
def make_roi_filename(img_rel: str) -> str:
    """
    prepared_data img_rel usually like: 'A1/Aal010.jpg'
    Your ROI naming in step4 is typically: 'A1__Aal010.png'
    """
    p = Path(str(img_rel).strip())
    folder = p.parent.name
    stem = p.stem
    return f"{folder}__{stem}.png"

def read_roi_gray_u8(roi_path: Path) -> np.ndarray:
    bgr = cv2.imread(str(roi_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(str(roi_path))

    # already 224x224, but keep safe
    bgr = cv2.resize(bgr, (ROI_SIZE, ROI_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.uint8)

def extract_glcm_features(gray_u8: np.ndarray) -> np.ndarray:
    gray_q = (gray_u8 // (256 // GLCM_LEVELS)).astype(np.uint8)

    glcm = graycomatrix(
        gray_q,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )

    feats = []
    for prop in GLCM_PROPS:
        v = graycoprops(glcm, prop)  # (len(dist), len(angle))
        feats.append(v.flatten())
    return np.concatenate(feats, axis=0).astype(np.float32)

def extract_dwt_features(gray_u8: np.ndarray) -> np.ndarray:
    g = gray_u8.astype(np.float32) / 255.0
    LL, (LH, HL, HH) = pywt.dwt2(g, "haar")

    def stats(x):
        x = x.reshape(-1)
        return np.array(
            [x.mean(), x.std(), np.mean(np.abs(x)), np.mean(x * x)],
            dtype=np.float32
        )

    return np.concatenate([stats(LL), stats(LH), stats(HL), stats(HH)], axis=0).astype(np.float32)

def build_split_features(split: str):
    csv_path = CSV_ROOT / CSV_MAP[split]
    df = pd.read_csv(csv_path)

    if "img_rel" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{csv_path} must have columns img_rel + label. Got {df.columns.tolist()}")

    roi_dir = ROI_ROOT / split / ROI_SUBDIR
    if not roi_dir.exists():
        raise FileNotFoundError(f"ROI folder not found: {roi_dir}")

    X_list, y_list, id_list = [], [], []
    issues = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{split}: feature"):
        img_rel = row["img_rel"]
        y = int(row["label"])

        roi_name = make_roi_filename(img_rel)
        roi_path = roi_dir / roi_name

        if not roi_path.is_file():
            issues.append((split, str(img_rel), roi_name, "roi_not_found"))
            continue

        try:
            gray_u8 = read_roi_gray_u8(roi_path)
            f_glcm = extract_glcm_features(gray_u8)
            f_dwt = extract_dwt_features(gray_u8)
            feat = np.concatenate([f_glcm, f_dwt], axis=0).astype(np.float32)

            X_list.append(feat)
            y_list.append(y)
            id_list.append(roi_name.replace(".png", ""))

        except Exception as e:
            issues.append((split, str(img_rel), roi_name, f"error:{type(e).__name__}"))
            continue

    if len(X_list) == 0:
        X = np.zeros((0, 1), dtype=np.float32)
    else:
        X = np.stack(X_list, axis=0)

    y = np.array(y_list, dtype=np.int64)
    return X, y, id_list, issues

def save_split_csv(filename: str, Xp: np.ndarray, y: np.ndarray, ids: list[str]):
    if len(y) == 0:
        pd.DataFrame().to_csv(OUT_DIR / filename, index=False)
        return
    cols = [f"f{i:03d}" for i in range(Xp.shape[1])]
    df = pd.DataFrame(Xp, columns=cols)
    df.insert(0, "id", ids)
    df["label"] = y
    df.to_csv(OUT_DIR / filename, index=False)

# =========================
# MAIN
# =========================
def main():
    all_issues = []

    X_train, y_train, id_train, iss_tr = build_split_features("train")
    X_val, y_val, id_val, iss_va = build_split_features("val")
    X_test, y_test, id_test, iss_te = build_split_features("test")
    all_issues += iss_tr + iss_va + iss_te

    print(f"\n[train] used={len(y_train)}")
    print(f"[val]   used={len(y_val)}")
    print(f"[test]  used={len(y_test)}")

    if len(y_train) == 0:
        if all_issues:
            pd.DataFrame(all_issues, columns=["split", "img_rel", "roi_name", "issue"]).to_csv(
                OUT_DIR / "feature_issues.csv", index=False
            )
            print(f"[WARN] feature_issues.csv saved | n={len(all_issues)}")
        raise RuntimeError("Train features are EMPTY. Check ROI folder + filename mapping.")

    raw_dim = X_train.shape[1]
    print(f"Raw feature dim: {raw_dim}")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val) if len(y_val) else np.zeros((0, raw_dim), dtype=np.float32)
    X_test_s = scaler.transform(X_test) if len(y_test) else np.zeros((0, raw_dim), dtype=np.float32)

    pca = PCA(n_components=PCA_VARIANCE, svd_solver="full", random_state=42)
    X_train_p = pca.fit_transform(X_train_s)
    X_val_p = pca.transform(X_val_s) if len(y_val) else np.zeros((0, X_train_p.shape[1]), dtype=np.float32)
    X_test_p = pca.transform(X_test_s) if len(y_test) else np.zeros((0, X_train_p.shape[1]), dtype=np.float32)

    print(f"PCA dim: {X_train_p.shape[1]} | explained={pca.explained_variance_ratio_.sum():.4f}")

    # Save artifacts
    joblib.dump(scaler, OUT_DIR / "scaler.pkl")
    joblib.dump(pca, OUT_DIR / "pca.pkl")

    np.save(OUT_DIR / "X_train.npy", X_train_p.astype(np.float32))
    np.save(OUT_DIR / "y_train.npy", y_train)
    np.save(OUT_DIR / "X_val.npy", X_val_p.astype(np.float32))
    np.save(OUT_DIR / "y_val.npy", y_val)
    np.save(OUT_DIR / "X_test.npy", X_test_p.astype(np.float32))
    np.save(OUT_DIR / "y_test.npy", y_test)

    save_split_csv("train_features_pca.csv", X_train_p, y_train, id_train)
    save_split_csv("val_features_pca.csv", X_val_p, y_val, id_val)
    save_split_csv("test_features_pca.csv", X_test_p, y_test, id_test)

    if all_issues:
        pd.DataFrame(all_issues, columns=["split", "img_rel", "roi_name", "issue"]).to_csv(
            OUT_DIR / "feature_issues.csv", index=False
        )
        print(f"[WARN] feature_issues.csv saved | n={len(all_issues)}")

    print("\nDone. Outputs at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
