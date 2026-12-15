from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler


def extract_ecg_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [c for c in ("label", "source_file") if c in df_raw.columns]
    signal_cols = [c for c in df_raw.columns if c not in meta_cols]
    signals = df_raw[signal_cols].to_numpy(dtype=np.float64)

    # ทำ smoothing ลด noise เบื้องต้น (window_length ต้องเป็นเลขคี่และน้อยกว่าจำนวนจุด)
    win_len = min(11, signals.shape[1] if signals.shape[1] % 2 == 1 else signals.shape[1] - 1)
    if win_len >= 5:
        smoothed = savgol_filter(signals, window_length=win_len, polyorder=2, axis=1)
    else:
        smoothed = signals

    # สกัดฟีเจอร์เชิงสถิติและพลังงานต่อ 1 รูปคลื่น/ช่วงสัญญาณ ECG
    mean_val = np.mean(smoothed, axis=1)
    std_val = np.std(smoothed, axis=1)
    max_val = np.max(smoothed, axis=1)
    min_val = np.min(smoothed, axis=1)
    ptp_val = max_val - min_val  # Peak-to-Peak amplitude
    rms_val = np.sqrt(np.mean(np.square(smoothed), axis=1))
    energy_val = np.sum(np.square(smoothed), axis=1)
    skew_val = np.nan_to_num(skew(smoothed, axis=1), nan=0.0)
    kurt_val = np.nan_to_num(kurtosis(smoothed, axis=1), nan=0.0)
    diff_std_val = np.std(np.diff(smoothed, axis=1), axis=1)  # ความชัน/การเปลี่ยนแปลงฉับพลัน

    raw_feat_df = pd.DataFrame(
        {
            "mean": mean_val,
            "std": std_val,
            "max": max_val,
            "min": min_val,
            "ptp": ptp_val,
            "rms": rms_val,
            "energy": energy_val,
            "skew": skew_val,
            "kurtosis": kurt_val,
            "diff_std": diff_std_val,
        }
    )

    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(raw_feat_df)
    scaled_df = pd.DataFrame(
        scaled_array, columns=[f"{col}_scaled" for col in raw_feat_df.columns]
    )

    result = pd.concat([raw_feat_df, scaled_df], axis=1)
    for col in meta_cols:
        result[col] = df_raw[col].values
    return result


def main() -> None:
    in_path = Path("results/ecg_raw.csv")
    if not in_path.exists():
        raise FileNotFoundError("ไม่พบ results/ecg_raw.csv กรุณารัน load_data.py ก่อน")

    df_raw = pd.read_csv(in_path)
    df_features = extract_ecg_features(df_raw)
    out_path = Path("results/ecg_features.csv")
    df_features.to_csv(out_path, index=False)
    print(f"[Step 2] สกัดและปรับสเกลฟีเจอร์สำเร็จ -> {out_path} (shape={df_features.shape})")


if __name__ == "__main__":
    main()