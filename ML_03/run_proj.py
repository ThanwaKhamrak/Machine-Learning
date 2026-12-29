from decision_tree import evaluate_model, save_model_and_metrics, train_decision_tree
from dt_test import test_model
from fine_tune import fine_tune_decision_tree
from load_data import load_mitbih_data
from plot_data import plot_class_distribution, plot_sample_waveforms
from preprocess import prepare_datasets


def main():
    # 1. โหลดข้อมูล
    train_df, test_df = load_mitbih_data()

    # 2. เตรียมข้อมูล
    X_train, X_val, X_test, y_train, y_val, y_test = prepare_datasets(train_df, test_df)

    # 3. พล็อตกราฟเบื้องต้น
    plot_class_distribution(y_train, "result_plot/train_class_dist.png")
    plot_sample_waveforms(X_train, y_train, "result_plot/ecg_samples.png")

    # 4. เทรน Baseline Decision Tree
    base_model = train_decision_tree(X_train, y_train, max_depth=None, class_weight="balanced")
    base_metrics = [
        evaluate_model(base_model, X_train, y_train, "train"),
        evaluate_model(base_model, X_val, y_val, "val"),
    ]
    save_model_and_metrics(base_model, base_metrics)

    # 5. Fine-tune
    _, best_params, tune_df = fine_tune_decision_tree(X_train, y_train, X_val, y_val)
    print("Best params:", best_params)
    print(tune_df.head())

    # 6. ทดสอบบน Test Set
    test_model(X_test, y_test, model_path="model/decision_tree_best.joblib")


if __name__ == "__main__":
    main()