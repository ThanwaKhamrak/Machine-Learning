import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


CLASS_NAMES = {
    0: "N (Normal)",
    1: "S (Supraventricular)",
    2: "V (Ventricular)",
    3: "F (Fusion)",
    4: "Q (Unknown)",
}


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.replace([np.inf, -np.inf], np.nan).dropna().copy()
    cleaned["label"] = cleaned["label"].astype(int)
    return cleaned


def prepare_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
):
    train_clean = clean_frame(train_df)
    test_clean = clean_frame(test_df)

    X_full = train_clean.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_full = train_clean["label"].to_numpy(dtype=np.int64)

    X_test = test_clean.drop(columns=["label"]).to_numpy(dtype=np.float32)
    y_test = test_clean["label"].to_numpy(dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full,
        y_full,
        test_size=val_size,
        stratify=y_full,
        random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test