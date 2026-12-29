# การจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG Classification) ด้วย Decision Tree

โปรเจกต์นี้เป็นการศึกษาหลักการทำงานของการจำแนกข้อมูล (Classification) สัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) เพื่อวิเคราะห์พฤติกรรมและความผิดปกติของการเต้นของหัวใจ โดยใช้โมเดล **Decision Tree**

---

## 1. ข้อมูลนำเข้า (Dataset)
ชุดข้อมูลที่ใช้ในการทดลองคือ **ECG Heartbeat Categorization Dataset** (MIT-BIH Arrhythmia Database) จาก [Kaggle](https://kaggle.com) 
* **ลักษณะข้อมูล:** สัญญาณคลื่นไฟฟ้าหัวใจ 1 จังหวะการเต้น (187 จุดข้อมูลต่อ 1 ตัวอย่าง)
* **คลาสเป้าหมาย (Target Classes):** แบ่งออกเป็น 5 กลุ่มอาการ ได้แก่:
  * `0`: Normal beat (N) - การเต้นปกติ
  * `1`: Supraventricular premature beat (S) - หัวใจห้องบนเต้นก่อนจังหวะ
  * `2`: Premature ventricular contraction (V) - หัวใจห้องล่างเต้นก่อนจังหวะ
  * `3`: Fusion of ventricular and normal beat (F) - การเต้นแบบผสม
  * `4`: Unclassifiable beat (Q) - ไม่สามารถระบุประเภทได้

---

## 2. ผังงานขั้นตอนการทำงาน (Workflow)

```mermaid
flowchart TD
    A[เริ่มต้น: นำเข้าข้อมูล ECG Dataset] --> B[การเตรียมข้อมูล Data Preprocessing]
    B --> C[แบ่งข้อมูล Train / Test Set]
    C --> D[สร้างและฝึกสอนโมเดล Decision Tree]
    D --> E[ทดสอบและทำนายผล Test Set]
    E --> F[ประเมินผลโมเดล Accuracy, Precision, Recall, F1-Score]
    F --> G[สรุปผลการทดลองและแสดงผลภาพ]
```

---

## 3. รายละเอียดกระบวนการทำงาน

1. **การเตรียมข้อมูล (Data Preprocessing):**
   * ตรวจสอบค่าว่าง (Missing Values) และประเภทของข้อมูล
   * ตรวจสอบการกระจายตัวของข้อมูลแต่ละคลาส (Class Distribution)
   * แยกตัวแปรต้น ($X$: ค่าสัญญาณ ECG 187 คอลัมน์) และตัวแปรตาม ($y$: คลาสเป้าหมาย 0–4)
2. **กระบวนการเรียนรู้ (Model Training):**
   * ใช้โมเดล **Decision Tree Classifier** ในการเรียนรู้รูปแบบของสัญญาณ เพื่อสร้างกฎการตัดสินใจแยกแยะประเภทของการเต้นของหัวใจ
3. **การประเมินผล (Model Evaluation):**
   * วัดประสิทธิภาพของโมเดลด้วยค่า Accuracy, Precision, Recall, F1-Score และตาราง **Confusion Matrix**

---

## 4. วิธีการใช้งาน (How to Run)

1. **ดาวน์โหลดโปรเจกต์ (Clone Repository):**
   ```bash
   git clone <ใส่-URL-Repository-ของคุณที่นี่>
   cd <ชื่อโฟลเดอร์โปรเจกต์>
   ```

2. **ติดตั้งไลบรารีที่จำเป็น:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

3. **ดาวน์โหลดชุดข้อมูล:**
   * ดาวน์โหลดไฟล์ `mitbih_train.csv` และ `mitbih_test.csv` จาก [Kaggle ECG Heartbeat Dataset](https://kaggle.com) และนำมาวางไว้ในโฟลเดอร์ของโปรเจกต์

4. **รันโค้ดการทดลอง:**
   ```bash
   python <ชื่อไฟล์โค้ดของคุณ>.py
   ```
   *(หรือเปิดไฟล์ `.ipynb` ผ่าน Jupyter Notebook / Google Colab และกด Run All)*

---

## 5. สรุปผลการทดลอง (Experimental Results)

### ตัวอย่างสัญญาณคลื่นไฟฟ้าหัวใจในแต่ละคลาส
![ECG Samples](ecg_samples.png)
*(หมายเหตุ: ตรวจสอบชื่อโฟลเดอร์ที่เก็บรูปภาพ เช่น `images/ecg_samples.png` หากไม่ได้วางไว้ที่หน้าแรก)*

### การกระจายตัวของข้อมูลชุดฝึกสอน (Train Class Distribution)
![Train Class Distribution](train_class_dist.png)
* **ข้อสังเกต:** ข้อมูลมีลักษณะไม่สมดุล (Imbalanced Data) โดยคลาส `0` (Normal) มีจำนวนมากที่สุด ซึ่งส่งผลต่อความแม่นยำในการทำนายคลาสที่มีจำนวนน้อย

### ตารางความสับสน (Confusion Matrix) และผลลัพธ์ที่คาดว่าจะได้รับ
![Confusion Matrix](confusion_matrix.png)
* **ผลลัพธ์:** โมเดล Decision Tree สามารถจำแนกกลุ่มอาการหลัก (เช่น คลาส 0 และ คลาส 4) ได้ค่อนข้างแม่นยำ เนื่องจากมีรูปแบบกราฟที่ชัดเจนและมีจำนวนข้อมูลฝึกสอนเพียงพอ 
* **ข้อจำกัดและแนวทางพัฒนา:** ในคลาสที่มีข้อมูลน้อยและมีลักษณะคลื่นใกล้เคียงกัน (เช่น คลาส 1 และ คลาส 3) โมเดลอาจเกิดความคลาดเคลื่อนได้ สามารถปรับปรุงเพิ่มเติมได้ด้วยการทำ Resampling (เช่น SMOTE) หรือปรับค่า Hyperparameters ของต้นไม้ตัดสินใจ (เช่น `max_depth`)
