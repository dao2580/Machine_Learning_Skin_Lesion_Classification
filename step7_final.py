# step7_final_threshold_and_test.py
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score, accuracy_score,
    roc_auc_score, roc_curve
)

# =========================
ROI_ROOT = Path("step4_roi_outputs")             
CSV_ROOT = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\xulibandau\prepared_data")
OUT_DIR  = Path("step7_outputs_final")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = Path("step6_outputs_cnn/best_phase2.keras")

CSV_MAP = {
    "train": "train_70.csv",
    "val":   "val_10.csv",
    "test":  "test_20.csv",
}

# roi folder name
ROI_FOLDER = "roi_rgb_224"

IMG_SIZE = 224
BATCH = 32

# threshold selection strategy
# "youden" -> maximize TPR - FPR
THRESH_STRATEGY = "youden"


# HELPERS

def make_roi_filename(img_rel: str) -> str:
    """
    Map img_rel trong CSV (vd 'Ael/Ael525.jpg') -> ROI file name (vd 'Ael__Ael525.png')
    Theo format bạn đang dùng trong step4/step5.
    """
    p = img_rel.replace("\\", "/")
    stem = Path(p).stem
    parent = Path(p).parent.as_posix()
    parent_safe = parent.replace("/", "_") if parent != "." else "root"
    return f"{parent_safe}__{stem}.png"

def load_one_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img

def preprocess_efficientnet(x_uint8_rgb: np.ndarray) -> np.ndarray:
    x = x_uint8_rgb.astype(np.float32)
    return tf.keras.applications.efficientnet.preprocess_input(x)

def load_split_data(split: str):
    csv_path = CSV_ROOT / CSV_MAP[split]
    df = pd.read_csv(csv_path)

    roi_dir = ROI_ROOT / split / ROI_FOLDER
    if not roi_dir.exists():
        raise FileNotFoundError(f"ROI folder not found: {roi_dir}")

    xs, ys, ids, miss = [], [], [], []
    for _, row in df.iterrows():
        img_rel = row["img_rel"]
        y = int(row["label"])
        roi_name = make_roi_filename(img_rel)
        roi_path = roi_dir / roi_name
        if not roi_path.exists():
            miss.append((split, img_rel, roi_name))
            continue
        img = load_one_image(roi_path)
        xs.append(img)
        ys.append(y)
        ids.append(img_rel)

    if len(xs) == 0:
        raise RuntimeError(f"{split}: no ROI found/loaded. Check mapping or ROI folder.")

    X = np.stack(xs, axis=0)
    y = np.array(ys, dtype=np.int64)
    return X, y, ids, miss

def predict_probs(model, X_rgb_uint8: np.ndarray) -> np.ndarray:
    Xp = preprocess_efficientnet(X_rgb_uint8)
    probs = model.predict(Xp, batch_size=BATCH, verbose=0).reshape(-1)
    return probs

def compute_metrics(y_true, y_prob, thr: float):
    y_pred = (y_prob >= thr).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    auc  = roc_auc_score(y_true, y_prob)

    return {
        "threshold": thr,
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }

def choose_threshold(y_true, y_prob, strategy="youden"):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    if strategy == "youden":
        score = tpr - fpr
        idx = int(np.argmax(score))
        best_thr = float(thr[idx])
    elif strategy == "f1":
        candidates = np.unique(np.clip(thr, 0.0, 1.0))
        best_thr, best_f1 = 0.5, -1
        for t in candidates:
            m = compute_metrics(y_true, y_prob, float(t))
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thr = float(t)
    else:
        best_thr = 0.5

    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr})
    roc_df.to_csv(OUT_DIR / "roc_val.csv", index=False)

    return best_thr

# MAIN

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    print("[INFO] Loading model:", MODEL_PATH)
    model = load_model(MODEL_PATH)

    print("[INFO] Loading VAL...")
    X_val, y_val, ids_val, miss_val = load_split_data("val")
    print(f"[INFO] VAL loaded: {len(y_val)} | missing ROI: {len(miss_val)}")

    print("[INFO] Predict VAL probs...")
    p_val = predict_probs(model, X_val)

    best_thr = choose_threshold(y_val, p_val, strategy=THRESH_STRATEGY)
    (OUT_DIR / "chosen_threshold.txt").write_text(
        f"strategy={THRESH_STRATEGY}\nthreshold={best_thr:.6f}\n"
    )
    print(f"[INFO] Chosen threshold ({THRESH_STRATEGY}): {best_thr:.6f}")

    val_m = compute_metrics(y_val, p_val, best_thr)
    pd.DataFrame([val_m]).to_csv(OUT_DIR / "val_metrics_final.csv", index=False)
    (OUT_DIR / "val_confusion.txt").write_text(
        f"TN={val_m['tn']} FP={val_m['fp']} FN={val_m['fn']} TP={val_m['tp']}\n"
    )

    df_val_pred = pd.DataFrame({
        "img_rel": ids_val,
        "y_true": y_val,
        "prob": p_val,
        "y_pred": (p_val >= best_thr).astype(int),
    })
    df_val_pred.to_csv(OUT_DIR / "val_predictions_final.csv", index=False)

    print("[INFO] Loading TEST...")
    X_test, y_test, ids_test, miss_test = load_split_data("test")
    print(f"[INFO] TEST loaded: {len(y_test)} | missing ROI: {len(miss_test)}")

    print("[INFO] Predict TEST probs...")
    p_test = predict_probs(model, X_test)

    test_m = compute_metrics(y_test, p_test, best_thr)
    pd.DataFrame([test_m]).to_csv(OUT_DIR / "test_metrics_final.csv", index=False)
    (OUT_DIR / "test_confusion.txt").write_text(
        f"TN={test_m['tn']} FP={test_m['fp']} FN={test_m['fn']} TP={test_m['tp']}\n"
    )

    df_test_pred = pd.DataFrame({
        "img_rel": ids_test,
        "y_true": y_test,
        "prob": p_test,
        "y_pred": (p_test >= best_thr).astype(int),
    })
    df_test_pred.to_csv(OUT_DIR / "test_predictions_final.csv", index=False)

    miss_all = miss_val + miss_test
    if miss_all:
        pd.DataFrame(miss_all, columns=["split", "img_rel", "expected_roi_name"]).to_csv(
            OUT_DIR / "missing_roi_list.csv", index=False
        )
        print("[WARN] missing ROI list saved:", (OUT_DIR / "missing_roi_list.csv").resolve())

    print("\n=== FINAL (VAL) ===")
    print(val_m)
    print("\n=== FINAL (TEST) ===")
    print(test_m)
    print("\nDone. Outputs at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
