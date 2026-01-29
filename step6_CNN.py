from pathlib import Path
import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

# ========================
ROI_ROOT = Path("step4_roi_outputs")
CSV_ROOT = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\xulibandau\prepared_data")
OUT_DIR = Path("step6_outputs_cnn")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": CSV_ROOT / "train_70.csv",
    "val":   CSV_ROOT / "val_10.csv",
    "test":  CSV_ROOT / "test_20.csv",
}


ROI_SUBDIR = "roi_rgb_224"   
ROI_EXT = ".png"

IMG_SIZE = (224, 224)        
BATCH_SIZE = 16
SEED = 42

# Training schedule
EPOCHS_PHASE1 = 15           # train head (freeze backbone)
EPOCHS_PHASE2 = 40           # allow enough fine-tune
LR1 = 1e-3
LR2 = 1e-5                   

# For imbalance
USE_CLASS_WEIGHTS = True

# Mixed precision (optional)
USE_MIXED_PRECISION = False 

# REPRODUCIBILITY
def set_seed(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

# UTILS
def stem_from_img_path(img_path: str) -> str:
    """
    Từ cột img_path (vd .../images/Ael/Ael525.jpg) -> stem ROI: Ael__Ael525
    Phải khớp naming Step4.
    """
    p = Path(str(img_path))
    return f"{p.parent.name}__{p.stem}"

def roi_path(split: str, stem: str) -> Path:
    """
    ROI nằm ở step4_roi_outputs/<split>/roi_rgb_224/<stem>.png
    """
    return ROI_ROOT / split / ROI_SUBDIR / f"{stem}{ROI_EXT}"

def load_split_df(split: str) -> pd.DataFrame:
    if not SPLITS[split].is_file():
        raise FileNotFoundError(f"Missing split CSV: {SPLITS[split].resolve()}")

    df = pd.read_csv(SPLITS[split])

    needed = {"img_path", "label"}
    if not needed.issubset(set(df.columns)):
        raise ValueError(
            f"{SPLITS[split]} missing required cols {needed}. Has: {list(df.columns)}"
        )

    df["stem"] = df["img_path"].astype(str).apply(stem_from_img_path)
    df["roi_path"] = df["stem"].apply(lambda s: str(roi_path(split, s)))
    df["label"] = df["label"].astype(int)

    exists_mask = df["roi_path"].apply(lambda p: Path(p).is_file())
    missing = df.loc[~exists_mask, ["img_path", "stem", "roi_path", "label"]].copy()
    if len(missing) > 0:
        missing.to_csv(OUT_DIR / f"missing_roi_{split}.csv", index=False)

    df = df.loc[exists_mask].copy()

    keep_cols = ["roi_path", "label", "stem"]
    if "diagnosis" in df.columns:
        keep_cols.append("diagnosis")
    return df[keep_cols]

def decode_image(path, label):
    img_bytes = tf.io.read_file(path)
    img = tf.image.decode_png(img_bytes, channels=3)
    img = tf.image.resize(img, IMG_SIZE, method="bilinear")
    img = tf.cast(img, tf.float32)
    img = preprocess_input(img)
    return img, tf.cast(label, tf.int32)

def augment(img, label):
    img = tf.image.random_flip_left_right(img, seed=SEED)
    img = tf.image.random_flip_up_down(img, seed=SEED + 1)
    img = tf.image.random_brightness(img, max_delta=0.08, seed=SEED + 2)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1, seed=SEED + 3)
    return img, label

def make_ds(df: pd.DataFrame, training: bool):
    paths = df["roi_path"].astype(str).values
    labels = df["label"].astype(int).values

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(buffer_size=min(len(df), 2048), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds

def compute_class_weights(y: np.ndarray):
    # balanced weights: n/(2*count)
    n = len(y)
    n0 = int((y == 0).sum())
    n1 = int((y == 1).sum())
    w0 = n / (2.0 * max(n0, 1))
    w1 = n / (2.0 * max(n1, 1))
    return {0: float(w0), 1: float(w1)}

def build_model():
    inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    base = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=inputs)

    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model, base

def freeze_batch_norm_layers(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

def evaluate_and_save(model, ds, y_true, out_prefix: str):
    y_proba = model.predict(ds, verbose=0).reshape(-1)
    y_pred = (y_proba >= 0.5).astype(int)

    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=2).numpy()
    tp = int(cm[1, 1]); tn = int(cm[0, 0]); fp = int(cm[0, 1]); fn = int(cm[1, 0])

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    auc = tf.keras.metrics.AUC()
    auc.update_state(y_true, y_proba)
    roc_auc = float(auc.result().numpy())

    metrics = {
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp
    }
    pd.Series(metrics).to_csv(OUT_DIR / f"{out_prefix}_metrics.csv")
    np.savetxt(OUT_DIR / f"{out_prefix}_confusion.txt", cm, fmt="%d")

    pred_df = pd.DataFrame({"y_true": y_true, "y_proba": y_proba, "y_pred": y_pred})
    pred_df.to_csv(OUT_DIR / f"{out_prefix}_predictions.csv", index=False)

    print(f"[{out_prefix}] acc={acc:.4f} f1={f1:.4f} recall={recall:.4f} auc={roc_auc:.4f}")
    print(f"[{out_prefix}] CM: tn={tn} fp={fp} fn={fn} tp={tp}")


# MAIN
def main():
    set_seed(SEED)

    if USE_MIXED_PRECISION:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled.")


    train_df = load_split_df("train")
    val_df = load_split_df("val")
    test_df = load_split_df("test")

    print("Train/Val/Test sizes (after ROI exists filter):", len(train_df), len(val_df), len(test_df))
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise RuntimeError(
            "One split is empty after filtering missing ROI.\n"
            f"Check missing_roi_*.csv in: {OUT_DIR.resolve()}\n"
            "Also verify ROI_ROOT/ROI_SUBDIR and Step4 outputs."
        )

    print("Train pos rate:", float(train_df["label"].mean()))


    train_ds = make_ds(train_df, training=True)
    val_ds = make_ds(val_df, training=False)
    test_ds = make_ds(test_df, training=False)

    model, base = build_model()

    class_weights = None
    if USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(train_df["label"].values)
        print("Class weights:", class_weights)


    # Phase 1: freeze backbone

    base.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR1),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            "accuracy",
        ],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(OUT_DIR / "best_phase1.keras"),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=8,
            min_delta=1e-3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("\n=== Phase 1: train head (backbone frozen) ===")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_PHASE1,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(OUT_DIR / "model_phase1_final.keras")


    # Phase 2: fine-tuning
    
    print("\n=== Phase 2: fine-tuning ===")
    base.trainable = True

    fine_tune_at = int(len(base.layers) * 0.85)
    for i, layer in enumerate(base.layers):
        layer.trainable = (i >= fine_tune_at)

    freeze_batch_norm_layers(model)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR2),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            "accuracy",
        ],
    )

    callbacks2 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(OUT_DIR / "best_phase2.keras"),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_PHASE2,
        class_weight=class_weights,
        callbacks=callbacks2,
        verbose=2,
    )
    model.save(OUT_DIR / "model_phase2_final.keras")

    best_ckpt = OUT_DIR / "best_phase2.keras"
    if best_ckpt.is_file():
        model = tf.keras.models.load_model(best_ckpt)
        print(f"\n[INFO] Loaded best checkpoint for evaluation: {best_ckpt}")
    else:
        print(f"\n[WARN] Best checkpoint not found at: {best_ckpt}. Evaluating current model.")

    # Evaluate (val + test)
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    evaluate_and_save(model, val_ds, y_val, "val")
    evaluate_and_save(model, test_ds, y_test, "test")

    print("\nSaved all outputs to:", OUT_DIR.resolve())
    print("Done.")

if __name__ == "__main__":
    main()
