# 🩺 Predictive Healthcare Analytics Platform

An intermediate-level clinical decision-support machine learning system developed in Python to classify cardiovascular disease risk based on multi-parametric physiological data streams.

---

## 📌 Project Overview
Early detection of cardiovascular risk is vital for preventing adverse clinical events. This platform leverages historical patient health records, preprocesses noisy physiological streams, and deploys supervised machine learning algorithms (**Logistic Regression** and **Random Forest Classifier**) to stratify patients into **High Risk** and **Low Risk** categories.

---

## 📊 Dataset Highlights
* **Dataset:** Heart Failure Prediction Dataset (`heart.csv`)
* **Patient Records:** 918 instances
* **Clinical Features (11 attributes):**
  * **Physiological Vitals:** Age, Resting Blood Pressure (`RestingBP`), Serum Cholesterol (`Cholesterol`), Fasting Blood Sugar (`FastingBS`), Maximum Heart Rate (`MaxHR`), ST Depression (`Oldpeak`).
  * **Diagnostic Indicators:** Chest Pain Type (`ChestPainType`), Resting ECG (`RestingECG`), Exercise-Induced Angina (`ExerciseAngina`), ST Segment Slope (`ST_Slope`).
* **Target Variable:** `HeartDisease` (0 = Normal / Low Risk, 1 = Heart Disease / High Risk).

---

## 🛠️ Architecture & Pipeline
Raw Clinical Data (heart.csv)
      │
      ▼
Data Preprocessing (Imputation of invalid zero values in RestingBP/Cholesterol via Pandas/NumPy)
      │
      ▼
Categorical Encoding (One-Hot Encoding of ECG/symptom categories)
      │
      ▼
Feature Normalization (StandardScaler for variance equalization)
      │
      ▼
Train/Test Splitting (80% Train / 20% Stratified Test)
      │
      ▼
Model Training & Benchmarking (Logistic Regression vs. Random Forest)
      │
      ▼
Clinical Risk Stratification & Feature Importance Analysis

---

## ⚙️ Key Technical Implementations

1. **Handling Biological Anomalies:** Handled biologically impossible zero-values in `RestingBP` and `Cholesterol` by converting them to `NaN` and imputing via column medians to maintain physiological validity.
2. **Categorical Feature Encoding:** Converted non-numeric clinical features (`Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`) using `pd.get_dummies(drop_first=True)`.
3. **Variance Normalization:** Implemented `StandardScaler` to ensure features with large scales (e.g., Cholesterol ~ 200+) do not skew models relative to lower-magnitude parameters (e.g., ST depression ~ 0-4).

---

## 📈 Performance & Results

Models evaluated on a held-out clinical test set of **184 unseen patient records**:

| Metric | Logistic Regression | Random Forest Classifier |
| :--- | :---: | :---: |
| **Accuracy** | **89.13%** | 83.70% |
| **ROC-AUC** | **93.27%** | 92.34% |
| **Precision (High Risk - Class 1)** | **89.00%** | 85.00% |
| **Recall (High Risk - Class 1)** | **91.00%** | 86.00% |
| **F1-Score (High Risk - Class 1)** | **0.90** | 0.85 |

> **Clinical Insight:** Logistic Regression demonstrated superior performance, achieving a **91% Recall on high-risk patients** (catching 93 out of 102 positive cases), minimizing critical false negatives in clinical decision support.

### Top Clinical Risk Indicators (Random Forest Feature Importance)
1. **`ST_Slope_Up`** (~25.2%) — Normal exercise ST segment recovery.
2. **`ST_Slope_Flat`** (~14.2%) — Indicator of exercise-induced myocardial ischemia.
3. **`ExerciseAngina_Y`** (~10.8%) — Exertional chest pain.
4. **`MaxHR`** (~10.2%) — Peak exercise heart rate capacity.
5. **`Oldpeak`** (~9.4%) — ST segment depression magnitude.

---

## 🚀 Getting Started

### 1. Prerequisites
* Python 3.8+
* Required Libraries:
  ```bash
  pip install pandas numpy scikit-learn matplotlib seaborn

  
### 2. Execution
Clone this repository or download the project files.

Ensure heart.csv is in the project directory.

Run the analysis script / notebook:

Bash
python main.py
(Or run all cells in Google Colab / Jupyter Notebook)

🧰 Tech Stack
Language: Python

Data Manipulation: Pandas, NumPy

Machine Learning: Scikit-Learn (LogisticRegression, RandomForestClassifier, StandardScaler, train_test_split)

Visualization: Matplotlib, Seaborn
