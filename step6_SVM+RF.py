# step6_SVM_RF_tuned.py
# ------------------------------------------------------------
# Stage 6: Train classical ML models (SVM + RandomForest) - TUNED
# Input : step5_outputs_feature_engineering/{X_train.npy, y_train.npy, ...}
# Output: step6_outputs_classical_ml_TUNED/
#   - metrics_summary.csv
#   - report_SVM.txt, report_RF.txt
#   - confusion_SVM_VAL.csv, confusion_SVM_TEST.csv
#   - confusion_RF_VAL.csv,  confusion_RF_TEST.csv
#   - model_SVM.joblib, model_RF.joblib
#   - svm_gridsearch_cv_results.csv (if enabled)
# ------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV
import joblib


# =========================

STEP5_DIR = Path("step5_outputs_feature_engineering")  
OUT_DIR = Path("step6_outputs_SVM+RF")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- SVM tuning
DO_SVM_GRIDSEARCH = True
SVM_CLASS_WEIGHT = "balanced"  
SVM_PARAM_GRID = {
    "C": [0.1, 1, 10, 100, 1000],
    "gamma": [1e-3, 1e-2, 1e-1, "scale"],
    "kernel": ["rbf"],
}

SVM_SCORING = "balanced_accuracy"
SVM_CV = 5

# ---- RF tuning

DO_RF_GRIDSEARCH = False
RF_RANDOM_STATE = 42

RF_TUNED_PARAMS = dict(
    n_estimators=600,
    max_depth=10,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    random_state=RF_RANDOM_STATE,
    n_jobs=-1,
)

RF_PARAM_GRID = {
    "n_estimators": [400, 600, 800],
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 3, 5, 10],
    "class_weight": ["balanced_subsample"],
}


# HELPERS

def load_split(step5_dir: Path, split: str):
    X = np.load(step5_dir / f"X_{split}.npy")
    y = np.load(step5_dir / f"y_{split}.npy")
    if y.ndim != 1:
        y = y.reshape(-1)
    return X, y

def sanity_check(X, y, split_name: str):
    if X.ndim != 2:
        raise ValueError(f"[{split_name}] X must be 2D (N, D). Got shape {X.shape}")
    if y.ndim != 1:
        y = y.reshape(-1)
    if len(X) != len(y):
        raise ValueError(f"[{split_name}] len(X) != len(y): {len(X)} vs {len(y)}")
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError(f"[{split_name}] X has NaN/Inf. Please check Step5.")
    return y

def infer_labels(y_all: np.ndarray):
    labels = np.unique(y_all)
    return np.sort(labels)

def compute_metrics(model, X, y, split_name: str, model_name: str, labels):
    pred = model.predict(X)
    row = {
        "model": model_name,
        "split": split_name,
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    cm = confusion_matrix(y, pred, labels=labels)
    return row, pred, cm

def save_confusion(cm: np.ndarray, labels, out_path: Path):
    df_cm = pd.DataFrame(
        cm,
        index=[f"true_{l}" for l in labels],
        columns=[f"pred_{l}" for l in labels],
    )
    df_cm.to_csv(out_path, index=True)

def save_report(y_true, y_pred, labels, out_path: Path, title: str):
    rep = classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)
    out_path.write_text(f"=== {title} ===\n\n{rep}\n", encoding="utf-8")


# MAIN

def main():

    X_train, y_train = load_split(STEP5_DIR, "train")
    X_val, y_val = load_split(STEP5_DIR, "val")
    X_test, y_test = load_split(STEP5_DIR, "test")

    y_train = sanity_check(X_train, y_train, "train")
    y_val = sanity_check(X_val, y_val, "val")
    y_test = sanity_check(X_test, y_test, "test")

    labels = infer_labels(np.concatenate([y_train, y_val, y_test], axis=0))

    print("[INFO] Shapes:")
    print("  X_train:", X_train.shape, "y_train:", y_train.shape)
    print("  X_val  :", X_val.shape,   "y_val  :", y_val.shape)
    print("  X_test :", X_test.shape,  "y_test :", y_test.shape)
    print("[INFO] Labels:", labels.tolist())

    rows_all = []

    # 1) SVM
    
    if DO_SVM_GRIDSEARCH:
        print("\n[SVM] GridSearchCV ...")
        base = SVC(class_weight=SVM_CLASS_WEIGHT)
        gs = GridSearchCV(
            estimator=base,
            param_grid=SVM_PARAM_GRID,
            scoring=SVM_SCORING,
            cv=SVM_CV,
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X_train, y_train)
        svm_model = gs.best_estimator_
        print("[SVM] Best params:", gs.best_params_)
        print(f"[SVM] Best CV {SVM_SCORING}:", float(gs.best_score_))
        pd.DataFrame(gs.cv_results_).to_csv(OUT_DIR / "svm_gridsearch_cv_results.csv", index=False)
    else:
        print("\n[SVM] Training fixed params ...")
        svm_model = SVC(kernel="rbf", C=10, gamma="scale", class_weight=SVM_CLASS_WEIGHT)
        svm_model.fit(X_train, y_train)

    joblib.dump(svm_model, OUT_DIR / "model_SVM.joblib")

    r_tr, pred_tr, cm_tr = compute_metrics(svm_model, X_train, y_train, "train", "SVM", labels)
    r_va, pred_va, cm_va = compute_metrics(svm_model, X_val, y_val, "val", "SVM", labels)
    r_te, pred_te, cm_te = compute_metrics(svm_model, X_test, y_test, "test", "SVM", labels)
    rows_all += [r_tr, r_va, r_te]

    save_confusion(cm_va, labels, OUT_DIR / "confusion_SVM_VAL.csv")
    save_confusion(cm_te, labels, OUT_DIR / "confusion_SVM_TEST.csv")

    #val + test
    report_path = OUT_DIR / "report_SVM.txt"
    rep_txt = []
    rep_txt.append("=== SVM ===\n\n")
    rep_txt.append("[VAL] classification_report:\n")
    rep_txt.append(classification_report(y_val, pred_va, labels=labels, digits=4, zero_division=0))
    rep_txt.append("\n\n[TEST] classification_report:\n")
    rep_txt.append(classification_report(y_test, pred_te, labels=labels, digits=4, zero_division=0))
    rep_txt.append("\n")
    report_path.write_text("".join(rep_txt), encoding="utf-8")

    # 2) Random Forest
    
    if DO_RF_GRIDSEARCH:
        print("\n[RF] GridSearchCV ...")
        base = RandomForestClassifier(random_state=RF_RANDOM_STATE, n_jobs=-1)
        gs = GridSearchCV(
            estimator=base,
            param_grid=RF_PARAM_GRID,
            scoring="balanced_accuracy",
            cv=5,
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X_train, y_train)
        rf_model = gs.best_estimator_
        print("[RF] Best params:", gs.best_params_)
        print("[RF] Best CV balanced_accuracy:", float(gs.best_score_))
        pd.DataFrame(gs.cv_results_).to_csv(OUT_DIR / "rf_gridsearch_cv_results.csv", index=False)
    else:
        print("\n[RF] Training tuned baseline ...")
        rf_model = RandomForestClassifier(**RF_TUNED_PARAMS)
        rf_model.fit(X_train, y_train)

    joblib.dump(rf_model, OUT_DIR / "model_RF.joblib")

    r_tr, pred_tr, cm_tr = compute_metrics(rf_model, X_train, y_train, "train", "RF", labels)
    r_va, pred_va, cm_va = compute_metrics(rf_model, X_val, y_val, "val", "RF", labels)
    r_te, pred_te, cm_te = compute_metrics(rf_model, X_test, y_test, "test", "RF", labels)
    rows_all += [r_tr, r_va, r_te]

    save_confusion(cm_va, labels, OUT_DIR / "confusion_RF_VAL.csv")
    save_confusion(cm_te, labels, OUT_DIR / "confusion_RF_TEST.csv")

    report_path = OUT_DIR / "report_RF.txt"
    rep_txt = []
    rep_txt.append("=== RF ===\n\n")
    rep_txt.append("[VAL] classification_report:\n")
    rep_txt.append(classification_report(y_val, pred_va, labels=labels, digits=4, zero_division=0))
    rep_txt.append("\n\n[TEST] classification_report:\n")
    rep_txt.append(classification_report(y_test, pred_te, labels=labels, digits=4, zero_division=0))
    rep_txt.append("\n")
    report_path.write_text("".join(rep_txt), encoding="utf-8")


    # Save summary
    df = pd.DataFrame(rows_all)
    df.to_csv(OUT_DIR / "metrics_summary.csv", index=False)

    print("\n[OK] Saved outputs to:", OUT_DIR.resolve())
    print(df.sort_values(["model", "split"]).to_string(index=False))


if __name__ == "__main__":
    main()
