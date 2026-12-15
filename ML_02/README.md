# ECG Signal Clustering with K-Means

การศึกษาหลักการทำงานของ **การจัดกลุ่ม (Clustering)** ข้อมูลการตรวจวัดสัญญาณไฟฟ้าหัวใจ (Electrocardiogram: ECG) เพื่อวิเคราะห์พฤติกรรมของรูปแบบสัญญาณ โดยใช้ **K-Means Clustering** ร่วมกับ **PCA** และการประเมินผลเชิงปริมาณ

## 1. ข้อมูลนำเข้า (Input Data)

- **แหล่งข้อมูล:** ชุดข้อมูลสัญญาณ ECG (ไฟล์ `ptbdb_abnormal.csv` และ `ptbdb_normal.csv` จากชุดข้อมูล Heartbeat / PTB Diagnostic ECG)
- **ลักษณะข้อมูลดิบ:**
  - แต่ละแถวแทนสัญญาณคลื่นหัวใจ 1 ช่วง (มีทั้งหมด 189 คอลัมน์ เมื่อรวมคอลัมน์สัญญาณ `label` และ `source_file`)
  - ในการทดลองเบื้องต้น กำหนดสุ่มตัวอย่างข้อมูลสูงสุด `10,000` แถว (`max_rows=10000`) และบันทึกเป็น `results/ecg_raw.csv`

## 2. ผังงานการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A[ECG Dataset: ptbdb_abnormal.csv, ptbdb_normal.csv] --> B[Step 1: load_data.py<br/>รวมข้อมูล -> results/ecg_raw.csv]
    B --> C[Step 2: preprocess.py<br/>Savitzky-Golay Smoothing + Feature Extraction<br/>+ StandardScaler -> results/ecg_features.csv]
    C --> D[Step 3: k_mean.py<br/>Elbow Method + K-Means + 2D PCA<br/>-> results/cluster_result.csv, elbow_scores.csv]
    C --> F[Step 5: tune_kmean.py<br/>Fine-tune k & n_init<br/>-> results/tuning_kmeans.csv]
    D --> E[Step 4: evaluation.py<br/>Silhouette, Davies-Bouldin, Calinski-Harabasz<br/>-> results/evaluation.csv, cluster_summary.csv]
    D --> G[Step 6: plot_result.py<br/>สร้างกราฟ -> figures/*.png]
    E --> G
    F --> G
clustering/
├── k_cluster_run.py       # รันทั้ง Pipeline ตั้งแต่ต้นจนจบ
├── load_data.py           # Step 1: โหลดข้อมูล ECG -> results/ecg_raw.csv
├── preprocess.py          # Step 2: กรองสัญญาณ + สกัดฟีเจอร์ + Scale -> results/ecg_features.csv
├── k_mean.py              # Step 3: Elbow + K-Means + PCA -> results/cluster_result.csv
├── evaluation.py          # Step 4: ประเมินผลการจัดกลุ่ม -> results/evaluation.csv
├── tune_kmean.py          # Step 5: ปรับจูนพารามิเตอร์ K-Means -> results/tuning_kmeans.csv
├── plot_result.py         # Step 6: สร้างกราฟผลลัพธ์ -> figures/*.png
├── requirements.txt       # ไลบรารีที่ต้องติดตั้ง
├── ptbdb_abnormal.csv     # ข้อมูล ECG ผิดปกติ
├── ptbdb_normal.csv       # ข้อมูล ECG ปกติ
├── results/               # ไฟล์ผลลัพธ์รูปแบบ .csv
└── figures/               # กราฟผลลัพธ์รูปแบบ .png
pip install -r requirements.txt
python k_cluster_run.py --k 4
python load_data.py
python preprocess.py
python k_mean.py --k 4
python evaluation.py
python tune_kmean.py
python plot_result.py
