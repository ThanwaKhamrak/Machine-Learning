from pathlib import Path
import pandas as pd


def load_mitbih_data(
    train_path: str = "data/mitbih_train.csv",
    test_path: str = "data/mitbih_test.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_file = Path(train_path)
    test_file = Path(test_path)

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "ไม่พบไฟล์ mitbih_train.csv หรือ mitbih_test.csv "
            "กรุณาดาวน์โหลดจาก Kaggle (shayanfazeli/heartbeat) แล้ววางในโฟลเดอร์ data/"
        )

    train_df = pd.read_csv(train_file, header=None)
    test_df = pd.read_csv(test_file, header=None)

    # ตั้งชื่อคอลัมน์ให้ชัดเจน
    n_features = train_df.shape[1] - 1
    columns = [f"f_{i}" for i in range(n_features)] + ["label"]
    train_df.columns = columns
    test_df.columns = columns
    return train_df, test_df


if __name__ == "__main__":
    train_df, test_df = load_mitbih_data()
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape:  {test_df.shape}")
    print("Train class distribution:\n", train_df["label"].value_counts().sort_index())