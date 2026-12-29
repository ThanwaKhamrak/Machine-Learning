from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import classification_report

from plot_data import plot_confusion_matrix


def test_model(
    X_test,
    y_test,
    model_path: str = "model/decision_tree_best.joblib",
    report_csv: str = "result_csv/classification_report.csv",
    cm_plot: str = "result_plot/confusion_matrix.png",
):
    model = joblib.load(model_path)
    y_pred = model.predict(X_test)

    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    Path(report_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report_dict).transpose().to_csv(report_csv)

    plot_confusion_matrix(y_test, y_pred, output_path=cm_plot)
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))
    return y_pred