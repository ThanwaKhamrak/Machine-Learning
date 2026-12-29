# ML-03-Classification

ECG Heartbeat Classification is a Python project that uses a Decision Tree to classify electrocardiogram (ECG) heartbeat signals into five categories: Normal (N), Supraventricular (S), Ventricular (V), Fusion (F), and Unknown (Q). It includes data loading, data visualization, preprocessing, model training, parameter tuning, and testing. The results are saved as `.csv` files and displayed using graphs.

> หมายเหตุ: ในเอกสารโจทย์สะกดคำว่า *"Discition Tree"* ซึ่งหมายถึง **Decision Tree**[cite: 2]

## Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| **Dataset** | [ECG Heartbeat Categorization Dataset (MIT-BIH)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| **Raw data** | MIT-BIH Arrhythmia Dataset, normalized ECG signals (187 time-step features + 1 label column) |
| **Missing values** | Handled using `np.nan_to_num` / `dropna` (replaced with `0.0` or cleaned if any) |
| **Preprocessing** | Separated features (`X`) and target labels (`y`); zero-padded signals already scaled in range `[0, 1]` |
| **Features** | 187 time-step amplitude values per heartbeat (`f_0`–`f_186`) |
| **Class label** | 5 classes: `0` Normal (N), `1` Supraventricular (S), `2` Ventricular (V), `3` Fusion (F), `4` Unknown (Q) |
| **Train / Test** | Pre-split by Kaggle (`mitbih_train.csv` / `mitbih_test.csv`, 21,892 test samples) |
| **Algorithm** | `DecisionTreeClassifier`, `random_state=42` |
| **Models** | Baseline (default/balanced parameters) and Tuned (`GridSearchCV` / validation tuning) |
| **Tuning** | `GridSearchCV`, 3-fold CV, `scoring = f1_macro` (`criterion`, `max_depth`, `min_samples_split`) |
| **Metrics** | Accuracy, Precision, Recall, F1-score (macro), Confusion Matrix[cite: 2] |

## Workflow (ผังงานการทำงาน)

```mermaid
flowchart TD
    A[data/: mitbih_train.csv, mitbih_test.csv] --> B[load_data.py: โหลดข้อมูล]
    B --> C[preprocess.py: จัดการค่าว่างและแยก X, y]
    C --> D[plot_data.py: กราฟสัดส่วนคลาสและคลื่น ECG]
    C --> E[decision_tree.py: เทรน Baseline Decision Tree]
    C --> F[fine_tune.py: จูนพารามิเตอร์ตาม F1 Macro]
    E --> G[บันทึก model/ และ result_csv/]
    F --> H[บันทึกโมเดลที่ดีที่สุด]
    H --> I[dt_test.py: ประเมินบน Test Set]
    I --> J[บันทึก classification_report.csv และ confusion_matrix.png]
