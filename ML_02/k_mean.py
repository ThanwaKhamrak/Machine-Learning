import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def run_kmeans_and_pca(
    df_features: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
    max_k: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scaled_cols = [c for c in df_features.columns if c.endswith("_scaled")]
    if not scaled_cols:
        raise ValueError("ไม่พบคอลัมน์ *_scaled ใน results/ecg_features.csv")

    X = df_features[scaled_cols].to_numpy(dtype=np.float64)

    # คำนวณ Elbow (Inertia) สำหรับ k = 2..max_k
    elbow_rows = []
    upper_k = min(max_k, len(X) - 1) if len(X) > 2 else 2
    for k in range(2, upper_k + 1):
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km_tmp.fit(X)
        elbow_rows.append({"k": k, "inertia": float(km_tmp.inertia_)})
    elbow_df = pd.DataFrame(elbow_rows)

    # เทรน K-Means ตาม n_clusters ที่เลือก
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    clusters = kmeans.fit_predict(X)

    # ลดมิติด้วย PCA 2 มิติเพื่อช่วยในการแสดงผล
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X)

    out_df = df_features.copy()
    out_df["cluster"] = clusters
    out_df["pca_1"] = coords[:, 0]
    out_df["pca_2"] = coords[:, 1]
    out_df["pca_1_var_ratio"] = float(pca.explained_variance_ratio_[0])
    out_df["pca_2_var_ratio"] = float(pca.explained_variance_ratio_[1])
    return out_df, elbow_df


def main() -> None:
    parser = argparse.ArgumentParser(description="K-Means Clustering on ECG Features")
    parser.add_argument("--k", type=int, default=4, help="จำนวนกลุ่ม K (default: 4)")
    args = parser.parse_args()

    in_path = Path("results/ecg_features.csv")
    if not in_path.exists():
        raise FileNotFoundError("ไม่พบ results/ecg_features.csv กรุณารัน preprocess.py ก่อน")

    df_features = pd.read_csv(in_path)
    df_clustered, elbow_df = run_kmeans_and_pca(df_features, n_clusters=args.k)

    Path("results").mkdir(parents=True, exist_ok=True)
    cluster_path = Path("results/cluster_result.csv")
    elbow_path = Path("results/elbow_scores.csv")
    df_clustered.to_csv(cluster_path, index=False)
    elbow_df.to_csv(elbow_path, index=False)
    print(f"[Step 3] จัดกลุ่ม K={args.k} สำเร็จ -> {cluster_path} และ {elbow_path}")


if __name__ == "__main__":
    main()