from pathlib import Path
import numpy as np
import pandas as pd


def load_ecg_data(data_dir: str = "ECG-Dataset", max_rows: int = 10000) -> pd.DataFrame:
    data_path = Path(data_dir)
    csv_files = sorted(data_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"ไม่พบไฟล์ .csv ในโฟลเดอร์ {data_path.resolve()}")

    frames = []
    for file_path in csv_files:
        # ชุดข้อมูล shayanfazeli/heartbeat มักไม่มี column header
        df = pd.read_csv(file_path, header=None)
        # หากคอลัมน์สุดท้ายเป็นตัวเลขจำนวนน้อย (0-4) มักเป็น label ของจังหวะการเต้นหัวใจ
        if df.shape[1] > 10 and df.iloc[:, -1].nunique() <= 10:
            df = df.rename(columns={df.shape[1] - 1: "label"})
        df["source_file"] = file_path.name
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    if max_rows and len(combined) > max_rows:
        combined = combined.sample(n=max_rows, random_state=42).reset_index(drop=True)

    # แปลงคอลัมน์สัญญาณให้เป็น float
    feature_cols = [c for c in combined.columns if c not in ("label", "source_file")]
    combined[feature_cols] = combined[feature_cols].apply(pd.to_numeric, errors="coerce")
    combined[feature_cols] = combined[feature_cols].interpolate(axis=1).fillna(0.0)
    return combined


def main() -> None:
    Path("results").mkdir(parents=True, exist_ok=True)
    df_raw = load_ecg_data(data_dir=".", max_rows=10000)
    out_path = Path("results/ecg_raw.csv")
    df_raw.to_csv(out_path, index=False)
    print(f"[Step 1] บันทึกข้อมูลดิบสำเร็จ -> {out_path} (shape={df_raw.shape})")


if __name__ == "__main__":
    main()