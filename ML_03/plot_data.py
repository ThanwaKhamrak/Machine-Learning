from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from preprocess import CLASS_NAMES


def plot_class_distribution(y: np.ndarray, output_path: str = "result_plot/class_dist.png"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    values, counts = np.unique(y, return_counts=True)
    labels = [CLASS_NAMES.get(int(v), str(v)) for v in values]

    plt.figure(figsize=(8, 4.5))
    plt.bar(labels, counts)
    plt.title("ECG Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_sample_waveforms(X: np.ndarray, y: np.ndarray, output_path: str = "result_plot/ecg_samples.png"):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    classes = np.unique(y)

    fig, axes = plt.subplots(len(classes), 1, figsize=(9, 2.2 * len(classes)), sharex=True)
    if len(classes) == 1:
        axes = [axes]

    for ax, c in zip(axes, classes):
        idx = np.where(y == c)[0][0]
        ax.plot(X[idx])
        ax.set_ylabel(CLASS_NAMES.get(int(c), str(c)))
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time Step")
    fig.suptitle("Sample ECG Waveforms per Class")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str = "result_plot/confusion_matrix.png",
):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    labels = sorted(list(set(y_true) | set(y_pred)))
    display_labels = [CLASS_NAMES.get(int(i), str(i)) for i in labels]

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        labels=labels,
        display_labels=display_labels,
        cmap="Blues",
        ax=ax,
        colorbar=True,
    )
    plt.title("Decision Tree Confusion Matrix")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()