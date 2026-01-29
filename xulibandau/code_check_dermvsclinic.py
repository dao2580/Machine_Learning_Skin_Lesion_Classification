from pathlib import Path
import pandas as pd
import shutil

# =========================
# CONFIG (EDIT THESE)
# =========================
DATASET_DIR = Path(r"C:\Users\Daonq\OneDrive\Documents\USTH\ML2\grouppro\derm7pt\release_v0")

# Nếu meta.csv của bạn nằm trong meta/meta.csv như lần trước:
META_PATH = DATASET_DIR / "meta" / "meta.csv"

# Folder chứa ảnh (có subfolder A1l/..., NEL/..., ...)
IMAGE_DIR = DATASET_DIR / "images"

# Output để copy ví dụ 1 cặp ảnh ra xem nhanh
OUT_DIR = Path("pair_example")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Copy ảnh ví dụ ra OUT_DIR hay không
COPY_EXAMPLE_IMAGES = True

# =========================
# HELPERS
# =========================
def resolve_under_images(rel_path: str) -> Path:
    """Resolve a relative path like 'NEL/Nel026.jpg' under IMAGE_DIR."""
    if rel_path is None:
        return Path("")
    rel_path = str(rel_path).strip()
    if rel_path == "" or rel_path.lower() == "nan":
        return Path("")
    p = Path(rel_path)

    # If already absolute and exists
    if p.is_absolute() and p.is_file():
        return p

    # Typical: images/<subfolder>/<file>
    return IMAGE_DIR / p

# =========================
# MAIN
# =========================
def main():
    print("META_PATH:", META_PATH)
    print("META exists:", META_PATH.exists())
    print("IMAGE_DIR:", IMAGE_DIR)
    print("IMAGE_DIR exists:", IMAGE_DIR.exists())

    if not META_PATH.exists():
        raise FileNotFoundError(f"meta.csv not found: {META_PATH}")
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"images folder not found: {IMAGE_DIR}")

    df = pd.read_csv(META_PATH)

    # Check required columns
    required = ["derm", "clinic"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in meta.csv: {missing_cols}\nAvailable columns: {df.columns.tolist()}")

    # Basic counts
    n_rows = len(df)
    n_derm = df["derm"].notna().sum()
    n_clinic = df["clinic"].notna().sum()
    n_both = df["derm"].notna().sum()  # derm is always filled in your audit, but keep general
    n_both = ((df["derm"].notna()) & (df["clinic"].notna())).sum()

    print("\n=== BASIC COUNTS ===")
    print("Total rows (cases):", n_rows)
    print("Rows with derm path:", n_derm)
    print("Rows with clinic path:", n_clinic)
    print("Rows with BOTH derm and clinic:", n_both)

    # Resolve & existence checks
    tmp = df.copy()
    tmp["derm_path"] = tmp["derm"].apply(resolve_under_images)
    tmp["clinic_path"] = tmp["clinic"].apply(resolve_under_images)

    tmp["derm_exists"] = tmp["derm_path"].apply(lambda p: p.is_file())
    tmp["clinic_exists"] = tmp["clinic_path"].apply(lambda p: p.is_file())
    tmp["both_exists"] = tmp["derm_exists"] & tmp["clinic_exists"]

    print("\n=== FILE EXISTENCE ===")
    print("Derm files exist:", int(tmp["derm_exists"].sum()), "/", n_derm)
    print("Clinic files exist:", int(tmp["clinic_exists"].sum()), "/", n_clinic)
    print("Both derm+clinic files exist:", int(tmp["both_exists"].sum()), "/", n_both)

    # Show one real example pair
    example = tmp[tmp["both_exists"]].head(1)
    if example.empty:
        print("\nNo example found where both derm and clinic files exist.")
        print("This could mean: clinic images not included in your local download, or clinic paths differ.")
        return

    row = example.iloc[0]
    diagnosis = row["diagnosis"] if "diagnosis" in tmp.columns else "(no diagnosis column)"
    case_num = row["case_num"] if "case_num" in tmp.columns else "(no case_num column)"

    print("\n=== ONE REAL PAIR EXAMPLE ===")
    print("case_num:", case_num)
    print("diagnosis:", diagnosis)
    print("derm (meta):", row["derm"])
    print("clinic (meta):", row["clinic"])
    print("derm_path:", row["derm_path"])
    print("clinic_path:", row["clinic_path"])

    # Optional: copy the two images out for quick viewing
    if COPY_EXAMPLE_IMAGES:
        derm_dst = OUT_DIR / f"example_derm__{Path(row['derm']).name}"
        clinic_dst = OUT_DIR / f"example_clinic__{Path(row['clinic']).name}"

        shutil.copy2(row["derm_path"], derm_dst)
        shutil.copy2(row["clinic_path"], clinic_dst)

        # Save a small text note
        note = OUT_DIR / "example_info.txt"
        note.write_text(
            f"case_num: {case_num}\n"
            f"diagnosis: {diagnosis}\n"
            f"derm_meta: {row['derm']}\n"
            f"clinic_meta: {row['clinic']}\n"
            f"derm_path: {row['derm_path']}\n"
            f"clinic_path: {row['clinic_path']}\n",
            encoding="utf-8"
        )

        print("\nCopied example images to:", OUT_DIR.resolve())
        print(" -", derm_dst.name)
        print(" -", clinic_dst.name)
        print(" - example_info.txt")

    # (Optional) export a CSV report of missing clinic files
    report_csv = OUT_DIR / "pair_check_report.csv"
    tmp[["case_num", "diagnosis", "derm", "clinic", "derm_exists", "clinic_exists", "both_exists"]\
        if "case_num" in tmp.columns and "diagnosis" in tmp.columns else
        ["derm", "clinic", "derm_exists", "clinic_exists", "both_exists"]
    ].to_csv(report_csv, index=False)

    print("\nSaved report:", report_csv.resolve())


if __name__ == "__main__":
    main()
