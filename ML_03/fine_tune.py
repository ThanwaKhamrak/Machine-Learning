from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier


def fine_tune_decision_tree(
    X_train,
    y_train,
    X_val,
    y_val,
    save_dir: str = "model",
    csv_path: str = "result_csv/fine_tune_results.csv",
):
    param_grid = [
        {"max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 5, "class_weight": "balanced"},
        {"max_depth": 15, "min_samples_split": 10, "min_samples_leaf": 5, "class_weight": "balanced"},
        {"max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2, "class_weight": "balanced"},
        {"max_depth": 25, "min_samples_split": 2, "min_samples_leaf": 1, "class_weight": "balanced"},
        {"max_depth": 20, "min_samples_split": 10, "min_samples_leaf": 5, "class_weight": None},
    ]

    records = []
    best_score = -1.0
    best_model = None
    best_params = None

    for params in param_grid:
        clf = DecisionTreeClassifier(criterion="gini", random_state=42, **params)
        clf.fit(X_train, y_train)

        val_pred = clf.predict(X_val)
        val_macro_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        train_macro_f1 = f1_score(y_train, clf.predict(X_train), average="macro", zero_division=0)

        record = {
            **params,
            "train_macro_f1": train_macro_f1,
            "val_macro_f1": val_macro_f1,
        }
        records.append(record)

        if val_macro_f1 > best_score:
            best_score = val_macro_f1
            best_model = clf
            best_params = params

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(records).sort_values("val_macro_f1", ascending=False)
    results_df.to_csv(csv_path, index=False)

    best_model_path = Path(save_dir) / "decision_tree_best.joblib"
    joblib.dump(best_model, best_model_path)

    return best_model, best_params, results_df