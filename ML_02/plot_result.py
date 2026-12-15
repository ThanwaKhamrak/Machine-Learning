from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_all() -> None:
    fig_dir = Path("figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Elbow Curve
    elbow_path = Path("results/elbow_scores.csv")
    if elbow_path.exists():
        elbow_df = pd.read_csv(elbow_path)
        plt.figure(figsize=(7, 4.5))
        plt.plot(elbow_df["k"], elbow_df["inertia"], marker="o")
        plt.title("Elbow Method for Optimal K (ECG Clustering)")
        plt.xlabel("Number of Clusters (k)")
        plt.ylabel("Inertia")
        plt.tight_layout()
        plt.savefig(fig_dir / "elbow_curve.png", dpi=300)
        plt.close()

    # 2. PCA Scatter Plot by Cluster
    cluster_path = Path("results/cluster_result.csv")
    if cluster_path.exists():
        df_c = pd.read_csv(cluster_path)
        plt.figure(figsize=(8, 5.5))
        sns.scatterplot(
            data=df_c,
            x="pca_1",
            y="pca_2",
            hue="cluster",
            palette="tab10",
            alpha=0.65,
            s=18,
        )
        plt.title("ECG Clusters Projected on 2D PCA")
        plt.xlabel("PCA Component 1")
        plt.ylabel("PCA Component 2")
        plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(fig_dir / "pca_clusters.png", dpi=300)
        plt.close()

        # 3. Cluster Size Distribution
        plt.figure(figsize=(6.5, 4))
        order = sorted(df_c["cluster"].unique())
        sns.countplot(data=df_c, x="cluster", order=order, palette="tab10")
        plt.title("Number of ECG Samples per Cluster")
        plt.xlabel("Cluster")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(fig_dir / "cluster_counts.png", dpi=300)
        plt.close()

    # 4. Tuning Silhouette Comparison
    tuning_path = Path("results/tuning_kmeans.csv")
    if tuning_path.exists():
        t_df = pd.read_csv(tuning_path)
        plt.figure(figsize=(7.5, 4.5))
        sns.lineplot(data=t_df, x="k", y="silhouette_score", hue="n_init", marker="o")
        plt.title("Silhouette Score by k and n_init")
        plt.xlabel("k")
        plt.ylabel("Silhouette Score")
        plt.tight_layout()
        plt.savefig(fig_dir / "tuning_silhouette.png", dpi=300)
        plt.close()

    print(f"[Step 6] สร้างกราฟสำเร็จในโฟลเดอร์ -> {fig_dir.resolve()}")


if __name__ == "__main__":
    main = plot_all
    main()