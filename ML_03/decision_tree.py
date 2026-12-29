from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier


def train_decision_tree(
    X_train,
    y_train,
    max_depth: int | None = None,
    min_samples_split: int = 2,
    min_samples_leaf: int = 1,
    class_weight: str | None = "balanced",
    random_state: int = 42,
) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate_model(model: DecisionTreeClassifier, X, y, split_name: str = "val") -> dict:
    y_pred = model.predict(X)
    return {
        "split": split_name,
        "accuracy": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, y_pred, average="macro", zero_division=0),
    }


def save_model_and_metrics(
    model: DecisionTreeClassifier,
    metrics: list[dict],
    model_path: str = "model/decision_tree.joblib",
    csv_path: str = "result_csv/baseline_metrics.csv",
):
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    pd.DataFrame(metrics).to_csv(csv_path, index=False)