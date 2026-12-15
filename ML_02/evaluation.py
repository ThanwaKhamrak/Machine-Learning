from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_clusters(df_clustered: pd.DataFrame) -> pd.DataFrame:
    scaled_cols = [c for c in df_clustered.columns if c.endswith("_scaled")]
    X = df_clustered[scaled_cols].to_numpy(dtype=np.float64)
    labels = df_clustered["cluster"].to_numpy()

    unique_clusters = np.unique(labels)
    if len(unique_clusters) < 2 or len(X) <= len(unique_clusters):
        raise ValueError("จำนวนกลุ่มหรือจำนวนข้อมูลไม่เพียงพอสำหรับการคำนวณเมตริก")

    # ใช้ sample สำหรับ silhouette หากข้อมูลมีขนาดใหญ่มาก เพื่อลดเวลาประมวลผล
    sample_size = min(5000, len(X))
    sil_score = silhouette_score(
        X, labels, sample_size=sample_size if len(X) > sample_size else None, random_state=42
    )
    db_index = davies_bouldin_score(X, labels)
    ch_index = calinski_harabasz_score(X, labels)

    metrics = {
        "n_samples": int(len(X)),
        "n_clusters": int(len(unique_clusters)),
        "silhouette_score": float(sil_score),      # ยิ่งใกล้ 1 ยิ่งดี
        "davies_bouldin_index": float(db_index),   # ยิ่งต่ำยิ่งดี
        "calinski_harabasz_index": float(ch_index),# ยิ่งสูงยิ่งดี
    }

    if "label" in df_clustered.columns and df_clustered["label"].notna().any():
        metrics["adjusted_rand_index_vs_label"] = float(
            adjusted_rand_score(df_clustered["label"], labels)
        )

    # สรุปขนาดและค่าเฉลี่ยฟีเจอร์สำคัญของแต่ละกลุ่ม
    cluster_summary = (
        df_clustered.groupby("cluster")[["mean", "std", "ptp", "rms", "energy"]]
        .agg(["count", "mean"])
    )
    cluster_summary.columns = [f"{col}_{stat}" for col, stat in cluster_summary.columns]
    cluster_summary = cluster_summary.reset_index()

    return pd.DataFrame([metrics]), cluster_summary


def main() -> None:
    in_path = Path("results/cluster_result.csv")
    if not in_path.exists():
        raise FileNotFoundError("ไม่พบ results/cluster_result.csv กรุณารัน k_mean.py ก่อน")

    df_clustered = pd.read_csv(in_path)
    metrics_df, summary_df = evaluate_clusters(df_clustered)

    eval_path = Path("results/evaluation.csv")
    summary_path = Path("results/cluster_summary.csv")
    metrics_df.to_csv(eval_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"[Step 4] ประเมินผลสำเร็จ -> {eval_path} และ {summary_path}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()