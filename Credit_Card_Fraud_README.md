# 💳 Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using **XGBoost** with advanced feature engineering, class imbalance handling via **SMOTE**, and comprehensive evaluation metrics.

---

## 📌 Project Overview

Credit card fraud is a critical problem for financial institutions. This project builds an end-to-end fraud detection pipeline on a large real-world dataset (~1.85M transactions), achieving strong results even with extreme class imbalance (only ~0.52% fraud).

| | |
|---|---|
| **Algorithm** | XGBoost Classifier |
| **Dataset** | [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| **Task** | Binary Classification (Fraud / Legitimate) |
| **Imbalance Handling** | SMOTE (Synthetic Minority Oversampling) |
| **Language** | Python 3 |

---

## 📂 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── Credit_Card_Fraud_Detection.ipynb   # Main notebook
├── requirements.txt                    # Required Python packages
└── README.md                           # Project documentation
```

---

## 📊 Dataset

The dataset contains **1,852,394 transactions** (train + test combined) with the following features:

| Feature | Description |
|---|---|
| `trans_date_trans_time` | Transaction timestamp |
| `cc_num` | Credit card number |
| `merchant` | Merchant name |
| `category` | Merchant category |
| `amt` | Transaction amount |
| `gender` | Cardholder gender |
| `city`, `state` | Cardholder location |
| `city_pop` | City population |
| `job` | Cardholder job |
| `dob` | Date of birth |
| `merch_lat`, `merch_long` | Merchant coordinates |
| `is_fraud` | **Target** — 1 (Fraud) / 0 (Legitimate) |

**Class Distribution:**
- Legitimate: ~99.48%
- Fraud: ~0.52%

---

## 🧪 Exploratory Data Analysis

Key findings from EDA:
- **Fraud rate by category**: Some merchant categories have significantly higher fraud rates
- **Hour of day**: Fraud transactions tend to cluster at specific hours (late night / early morning)
- **Transaction amount**: Fraudulent transactions show a distinct distribution pattern

---

## ⚙️ Feature Engineering

New features created to improve model performance:

| Feature | Description |
|---|---|
| `hour` | Hour extracted from transaction timestamp |
| `day_of_week` | Day of the week |
| `month` | Month of the transaction |
| `age` | Cardholder age (derived from DOB and transaction date) |
| `distance` | Euclidean distance between cardholder and merchant locations |
| `log_amt` | Log-transformed transaction amount (handles skewness) |

---

## 🔧 Preprocessing

- **Label Encoding**: `category`, `gender`, `state` → numeric
- **Feature Dropping**: Removed high-cardinality / irrelevant columns (`cc_num`, `merchant`, `first`, `last`, `street`, `city`, `job`, `dob`, `trans_num`, `unix_time`, `zip`, raw `lat`/`long`)
- **Train/Test Split**: 80/20 stratified split
- **SMOTE**: Applied on training set to handle class imbalance → balanced to ~1.47M samples per class
- **StandardScaler**: Applied after SMOTE on training data

---

## 🤖 Model

**XGBoost Classifier** with the following configuration:

```python
XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    eval_metric='logloss',
    reg_alpha=0.1,    # L1 regularization
    reg_lambda=1.5,   # L2 regularization
    random_state=42
)
```

---

## ✅ Results

| Metric | Value |
|---|---|
| **Training Accuracy** | 93.84% |
| **Test Accuracy** | 96.45% |
| **ROC-AUC Score** | 0.9554 |
| **Fraud Recall** | 95% |
| **Fraud Precision** | 12% |
| **Fraud F1-Score** | 0.22 |

> **Note on Precision vs Recall**: In fraud detection, **high recall is prioritized** over precision — catching real fraudulent transactions is more important than false positives. The model catches 95% of all fraud cases.

**Top Features by Importance:**
- `log_amt` (transaction amount)
- `distance` (cardholder ↔ merchant distance)
- `city_pop` (city population)
- `age` (cardholder age)
- `hour` (time of day)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Abdelrahman-Eldera3/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Download from Kaggle:
👉 https://www.kaggle.com/datasets/kartik2112/fraud-detection

Place `fraudTrain.csv` and `fraudTest.csv` in the project directory and update the paths in the notebook.

### 4. Run the notebook

```bash
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

---

## 📦 Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
jupyter
```

---

## 🙋 Author

**Abdelrahman Eldera**
- GitHub: [@Abdelrahman-Eldera3](https://github.com/Abdelrahman-Eldera3)
- LinkedIn: [your-linkedin](https://linkedin.com/in/your-linkedin)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
