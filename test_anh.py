# test_anh.py
# ============================================================
# FULL PIPELINE TEST (FIXED PATHS + CHECK GT LABEL)
# Step2 -> Step3 -> Step4 -> Step6(CNN) -> Step7(threshold)
# + optional SVM/RF (Step5) + check ground-truth from prepared_data split CSVs
# ============================================================

from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
import joblib
import pandas as pd
import pywt
from skimage.feature import graycomatrix, graycoprops
from tensorflow.keras.applications.efficientnet import preprocess_input


# =========================
PROJECT_ROOT = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro")

# ẢNH MUỐN TEST
TEST_IMAGE_PATH = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\derm7pt\release_v0\images\Gcl\Gcl003.jpg")

# OUTPUT
OUT_DIR = PROJECT_ROOT / "test_single_image_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# CNN
CNN_MODEL_PATH = PROJECT_ROOT / r"step6_outputs_cnn\best_phase2.keras"
THRESHOLD = 0.3765  # threshold step7

# prepared_data (để lấy label thật)
CSV_ROOT = PROJECT_ROOT / r"xulibandau\prepared_data"
SPLITS = {
    "train": CSV_ROOT / "train_70.csv",
    "val":   CSV_ROOT / "val_10.csv",
    "test":  CSV_ROOT / "test_20.csv",
}

# Classical ML (OPTIONAL)
SVM_MODEL_PATH = PROJECT_ROOT / "model_SVM.joblib"
RF_MODEL_PATH  = PROJECT_ROOT / "model_RF.joblib"
SCALER_PATH    = PROJECT_ROOT / r"step5_outputs_feature_engineering\scaler.pkl"
PCA_PATH       = PROJECT_ROOT / r"step5_outputs_feature_engineering\pca.pkl"



# Utils: read image unicode path

def read_image(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img



# GT label lookup from prepared_data CSVs

def norm_path(p: str) -> str:
    # normalize for comparison (windows)
    return str(p).replace("/", "\\").lower()

def stem_from_img_path(p: str) -> str:
    p = Path(str(p).replace("/", "\\"))
    return f"{p.parent.name}__{p.stem}".lower()

def stem_from_real_path(p: Path) -> str:
    return f"{p.parent.name}__{p.stem}".lower()

def find_gt_label(image_path: Path):
    target = stem_from_real_path(image_path)

    for split, csv_path in SPLITS.items():
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if "img_path" not in df.columns or "label" not in df.columns:
            continue

        stems = df["img_path"].astype(str).apply(stem_from_img_path)
        m = (stems == target)
        if m.any():
            row = df.loc[m].iloc[0]
            return int(row["label"]), split, row.to_dict()

    return None, None, None




# STEP2 – PREPROCESS (resize 256 + CLAHE on L)

def preprocess_step2(bgr: np.ndarray):
    bgr_256 = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr_256, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L2 = clahe.apply(L)
    lab2 = cv2.merge([L2, A, B])
    clahe_bgr = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2GRAY)
    return clahe_bgr, gray



# STEP3 – CLUSTERING (gray + gradient) -> mask

def keep_largest_cc(mask_u8_0_255: np.ndarray) -> np.ndarray:
    m = (mask_u8_0_255 > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return (m * 255).astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    out = (lab == best).astype(np.uint8) * 255
    return out.astype(np.uint8)

def suppress_dark_border(gray_u8, thr=12):
    dark = gray_u8 <= thr
    if dark.mean() < 0.01:
        return gray_u8
    bright = gray_u8[~dark]
    if bright.size == 0:
        return gray_u8
    med = int(np.median(bright))
    out = gray_u8.copy()
    out[dark] = med
    return out

def touches_border(mask_bool, pad=2):
    h, w = mask_bool.shape
    b = np.zeros_like(mask_bool, dtype=bool)
    b[:pad, :] = True; b[-pad:, :] = True
    b[:, :pad] = True; b[:, -pad:] = True
    return bool((mask_bool & b).any())

def keep_largest_cc_bool(mask_bool):
    m = (mask_bool.astype(np.uint8) * 255)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return mask_bool
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (lab == best)

def refine_mask_bool(mask_bool):
    m = (mask_bool.astype(np.uint8) * 255)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker, 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  ker, 1)
    m = (m > 0)
    m = keep_largest_cc_bool(m)
    return m

def step3_mask(gray_u8, k=3):
    gray_u8 = suppress_dark_border(gray_u8, thr=12)

    g = gray_u8.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, 3)
    grad = cv2.magnitude(gx, gy)

    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    grad = (grad - grad.min()) / (grad.max() - grad.min() + 1e-6)

    X = np.stack([g, grad], -1).reshape(-1, 2).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 80, 1e-3)
    _, labels, centers = cv2.kmeans(X, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    h, w = gray_u8.shape
    labels = labels.reshape(h, w)
    centers = centers.reshape(k, 2)

    cy, cx = h // 2, w // 2
    best_k, best_score = 0, -1e18

    for kk in range(k):
        m = (labels == kk)
        m = keep_largest_cc_bool(m)
        area = float(m.mean())
        if area < 0.01:      
            continue
        if area > 0.70:      
            continue

        center_patch = m[max(cy-12,0):min(cy+12,h), max(cx-12,0):min(cx+12,w)]
        center_score = float(center_patch.mean())
        border_pen = 1.0 if touches_border(m, pad=2) else 0.0

        gray_mean = float(centers[kk, 0])
        grad_mean = float(centers[kk, 1])

        score = (-2.0 * gray_mean) + (1.0 * grad_mean) + (0.6 * center_score) - (3.0 * border_pen)

        if score > best_score:
            best_score = score
            best_k = kk

    mask = (labels == best_k)
    mask = refine_mask_bool(mask)

    return mask



# STEP4 – ROI crop square around bbox + cap size

def extract_roi(img_bgr_256: np.ndarray, mask_bool: np.ndarray,
                out_size: int = 224, pad_ratio: float = 0.15, max_side_ratio: float = 0.80):
    """
    Crop square ROI around lesion bbox.
    - If mask empty -> fallback center crop (not full image)
    - Cap crop side to avoid ROI == whole image
    """
    h, w = img_bgr_256.shape[:2]
    ys, xs = np.where(mask_bool)

    if len(xs) == 0 or len(ys) == 0:
        side = int(min(h, w) * max_side_ratio)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = img_bgr_256[y0:y0+side, x0:x0+side]
        roi = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
        return roi, True, None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    side = int(max(bw, bh) * (1.0 + pad_ratio))
    side = max(side, 32)

    max_side = int(min(h, w) * max_side_ratio)
    side = min(side, max_side)

    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2

    xs0 = cx - side // 2
    ys0 = cy - side // 2
    xs1 = xs0 + side
    ys1 = ys0 + side

    pad_left = max(0, -xs0)
    pad_top = max(0, -ys0)
    pad_right = max(0, xs1 - w)
    pad_bottom = max(0, ys1 - h)

    img2 = img_bgr_256
    if pad_left or pad_top or pad_right or pad_bottom:
        img2 = cv2.copyMakeBorder(
            img_bgr_256, pad_top, pad_bottom, pad_left, pad_right,
            borderType=cv2.BORDER_REFLECT_101
        )
        xs0 += pad_left
        ys0 += pad_top

    crop = img2[ys0:ys0+side, xs0:xs0+side]
    roi = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return roi, False, (x0, y0, x1, y1)


def overlay_mask(img_bgr: np.ndarray, mask_bool: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = img_bgr.copy()
    red = np.zeros_like(out)
    red[:, :, 2] = 255
    m = mask_bool.astype(bool)
    if not np.any(m):
        return out
    blended = cv2.addWeighted(red, alpha, out, 1 - alpha, 0)
    out[m] = blended[m]
    return out



# STEP6 – CNN inference
def cnn_predict_proba(model: tf.keras.Model, roi_bgr_224: np.ndarray) -> float:
    rgb = cv2.cvtColor(roi_bgr_224, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = preprocess_input(rgb)
    x = np.expand_dims(x, axis=0)
    return float(model.predict(x, verbose=0).reshape(-1)[0])



# STEP5 – Features for SVM/RF (optional)

def extract_features_step5_style(roi_bgr_224: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr_224, cv2.COLOR_BGR2GRAY).astype(np.uint8)

    # GLCM (quantize 32 levels)
    gray_q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q, distances=[1, 2, 4],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32, symmetric=True, normed=True
    )
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
    glcm_feats = []
    for p in props:
        glcm_feats.append(graycoprops(glcm, p).flatten())
    glcm_feats = np.concatenate(glcm_feats).astype(np.float32)

    # DWT stats
    g = gray.astype(np.float32) / 255.0
    LL, (LH, HL, HH) = pywt.dwt2(g, "haar")
    def stats(x):
        x = x.reshape(-1)
        return np.array([x.mean(), x.std(), np.mean(np.abs(x)), np.mean(x*x)], dtype=np.float32)
    dwt_feats = np.concatenate([stats(LL), stats(LH), stats(HL), stats(HH)]).astype(np.float32)

    return np.concatenate([glcm_feats, dwt_feats]).astype(np.float32)



# MAIN

def main():
    print(">>> TEST IMAGE:", TEST_IMAGE_PATH)

    # --- GT label from dataset ---
    gt_label, gt_split, gt_row = find_gt_label(TEST_IMAGE_PATH)
    if gt_label is None:
        print(">>> GT: NOT FOUND in prepared_data (train/val/test). (Ảnh có thể ngoài split CSV)")
    else:
        print(f">>> GT FOUND: split={gt_split}, label={gt_label} (0=benign,1=malignant)")

    # --- Load image ---
    bgr = read_image(TEST_IMAGE_PATH)

    # Step2
    clahe_bgr_256, gray_256 = preprocess_step2(bgr)

    # Step3
    mask_bool = step3_mask(gray_256, k=3)
    white_ratio = float(mask_bool.mean())
    print(f">>> MASK white_ratio={white_ratio:.4f}")

    # Step4
    roi224, used_fallback, bbox = extract_roi(clahe_bgr_256, mask_bool, out_size=224)
    print(f">>> ROI used_fallback={used_fallback}, bbox={bbox}")

    # Save debug images
    stem = TEST_IMAGE_PATH.stem
    cv2.imwrite(str(OUT_DIR / "clahe.png"), clahe_bgr_256)
    cv2.imwrite(str(OUT_DIR / "mask.png"), (mask_bool.astype(np.uint8) * 255))
    cv2.imwrite(str(OUT_DIR / "overlay.png"), overlay_mask(clahe_bgr_256, mask_bool))
    cv2.imwrite(str(OUT_DIR / "roi224.png"), roi224)

    # --- CNN inference ---
    cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
    cnn_proba = cnn_predict_proba(cnn_model, roi224)
    cnn_pred = int(cnn_proba >= THRESHOLD)

    result = {
        "image": str(TEST_IMAGE_PATH),
        "gt_split": gt_split,
        "gt_label": gt_label,
        "mask_white_ratio": white_ratio,
        "used_fallback": used_fallback,
        "cnn_proba": float(cnn_proba),
        "threshold": float(THRESHOLD),
        "cnn_pred": int(cnn_pred),
    }

    if gt_label is not None:
        result["cnn_correct"] = int(cnn_pred == gt_label)

    # --- Optional SVM/RF ---
    if SVM_MODEL_PATH.exists() and RF_MODEL_PATH.exists() and SCALER_PATH.exists() and PCA_PATH.exists():
        svm = joblib.load(SVM_MODEL_PATH)
        rf = joblib.load(RF_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        pca = joblib.load(PCA_PATH)

        feat = extract_features_step5_style(roi224).reshape(1, -1)
        feat_p = pca.transform(scaler.transform(feat))

        svm_pred = int(svm.predict(feat_p)[0])
        rf_pred = int(rf.predict(feat_p)[0])

        result["svm_pred"] = svm_pred
        result["rf_pred"] = rf_pred

        if gt_label is not None:
            result["svm_correct"] = int(svm_pred == gt_label)
            result["rf_correct"] = int(rf_pred == gt_label)

    # Save result
    pd.DataFrame([result]).to_csv(OUT_DIR / "result.csv", index=False)

    print("\n>>> RESULT:", result)
    if gt_label is not None:
        print(f">>> CHECK: CNN pred={cnn_pred} vs GT={gt_label} => {'CORRECT' if cnn_pred==gt_label else 'WRONG'}")

    print("\n>>> Saved outputs to:", OUT_DIR)


if __name__ == "__main__":
    main()
