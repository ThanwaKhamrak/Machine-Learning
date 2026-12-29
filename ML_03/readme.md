# การจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG Classification) ด้วยโมเดล Decision Tree

โปรเจกต์นี้เป็นการศึกษาหลักการทำงานของการจำแนกข้อมูล (Classification) สัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) เพื่อวิเคราะห์พฤติกรรมและความผิดปกติของการเต้นของหัวใจ โดยใช้โมเดล **Decision Tree**

---

## 1. ข้อมูลนำเข้า (Dataset)

ชุดข้อมูลที่ใช้ในการทดลองคือ **ECG Heartbeat Categorization Dataset** (MIT-BIH Arrhythmia Database) จาก [Kaggle ECG Heartbeat Dataset](https://kaggle.com)

* **ลักษณะข้อมูล:** สัญญาณคลื่นไฟฟ้าหัวใจ 1 จังหวะการเต้น (ประกอบด้วยค่าสัญญาณ 187 จุดข้อมูลต่อ 1 ตัวอย่าง)
* **คลาสเป้าหมาย (Target Classes):** แบ่งออกเป็น 5 กลุ่มอาการ ได้แก่:
  * `0` : **Normal beat (N)** - การเต้นของหัวใจปกติ
  * `1` : **Supraventricular premature beat (S)** - หัวใจห้องบนเต้นก่อนจังหวะ
  * `2` : **Premature ventricular contraction (V)** - หัวใจห้องล่างเต้นก่อนจังหวะ
  * `3` : **Fusion of ventricular and normal beat (F)** - การเต้นแบบผสมระหว่างปกติและห้องล่าง
  * `4` : **Unclassifiable beat (Q)** - สัญญาณที่ไม่สามารถระบุประเภทได้

---

## 2. ผังงานขั้นตอนการทำงาน (Workflow)

```mermaid
flowchart TD
    A[เริ่มต้น: นำเข้าข้อมูล ECG Dataset] --> B[การเตรียมข้อมูล Data Preprocessing]
    B --> C[แบ่งข้อมูล Train Set และ Test Set]
    C --> D[สร้างและฝึกสอนโมเดล Decision Tree]
    D --> E[ทดสอบและทำนายผลข้อมูล Test Set]
    E --> F[ประเมินผลโมเดล Accuracy, Precision, Recall, F1-Score]
    F --> G[สรุปผลการทดลองและแสดงผลกราฟ]
```

---

## 3. รายละเอียดกระบวนการทำงาน

1. **การเตรียมข้อมูล (Data Preprocessing):**
   * โหลดข้อมูลและตรวจสอบความสมบูรณ์ของข้อมูล (`load_data.py` และ `preprocess.py`)
   * วิเคราะห์การกระจายตัวของข้อมูลในแต่ละคลาส (Class Distribution)
   * แยกคุณลักษณะข้อมูลนำเข้า ($X$: ค่าสัญญาณ ECG 187 คอลัมน์) และคลาสเป้าหมาย ($y$: ค่าตัวเลข 0–4)
2. **กระบวนการเรียนรู้ (Model Training):**
   * นำข้อมูลชุดฝึกสอน (Train Set) เข้าสู่โมเดล **Decision Tree Classifier** (`decision_tree.py`) เพื่อสร้างกฎการตัดสินใจในการจำแนกรูปแบบคลื่นไฟฟ้าหัวใจแต่ละประเภท
3. **การประเมินผล (Model Evaluation):**
   * ทดสอบประสิทธิภาพของโมเดลกับชุดข้อมูลทดสอบ (Test Set) สร้างกราฟผลลัพธ์ (`plot_data.py`) และสร้างตาราง **Confusion Matrix**

---

## 4. วิธีการใช้งาน (How to Run)

1. **โคลนโปรเจกต์ (Clone Repository):**
   ```bash
   git clone https://github.com
   cd Machine-Learning/ML_03
   ```

2. **ติดตั้งไลบรารีที่จำเป็น:**
   ```bash
   pip install -r requirements.txt
   ```

3. **เตรียมชุดข้อมูล:**
   * ดาวน์โหลดไฟล์ `mitbih_train.csv` และ `mitbih_test.csv` จาก [Kaggle ECG Heartbeat Dataset](https://kaggle.com) และนำไปวางไว้ในโฟลเดอร์ตามที่กำหนดในโค้ด

4. **รันโปรแกรม:**
   ```bash
   python run_proj.py
   ```

---

## 5. สรุปผลการทดลองและผลลัพธ์ที่คาดว่าจะได้รับ

### ตัวอย่างสัญญาณคลื่นไฟฟ้าหัวใจในแต่ละคลาส
<img src="result_plot/ecg_samples.png" alt="ECG Samples" width="700">

### การกระจายตัวของข้อมูลชุดฝึกสอน (Train Class Distribution)
<img src="result_plot/train_class_dist.png" alt="Train Class Distribution" width="700">

* **วิเคราะห์ข้อมูล:** ชุดข้อมูลมีลักษณะไม่สมดุล (Imbalanced Data) โดยคลาส `N (Normal)` มีสัดส่วนจำนวนข้อมูลมากที่สุด (เกือบ 60,000 ตัวอย่าง) เมื่อเทียบกับกลุ่มอาการผิดปกติอื่นๆ

### ตารางความสับสน (Confusion Matrix)
<img src="result_plot/confusion_matrix.png" alt="Confusion Matrix" width="700">

### สรุปผลลัพธ์
* **ประสิทธิภาพของโมเดล:** โมเดล Decision Tree สามารถเรียนรู้รูปแบบคลื่นสัญญาณและจำแนกกลุ่มอาการหลักที่มีจำนวนข้อมูลเพียงพอและมีลักษณะคลื่นชัดเจนได้อย่างแม่นยำ (เช่น คลาส `N` ทายถูก 17,842 ตัวอย่าง, คลาส `Q` ทายถูก 1,485 ตัวอย่าง และคลาส `V` ทายถูก 1,242 ตัวอย่าง)
* **ข้อสังเกตและแนวทางพัฒนา:** สำหรับคลาสที่มีจำนวนข้อมูลน้อยและมีลักษณะสัญญาณใกล้เคียงกัน (เช่น คลาส `S` และ คลาส `F`) โมเดลอาจเกิดการทำนายคลาดเคลื่อนได้ ซึ่งสามารถปรับปรุงให้แม่นยำขึ้นได้ด้วยการทำ Data Resampling (เช่น SMOTE) หรือการปรับแต่งค่า Hyperparameters (`fine_tune.py`)
