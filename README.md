# 🗳️ Election Fraud Detection using Machine Learning

> **A data-driven system to detect potential election irregularities using unsupervised anomaly detection and statistical feature engineering.**

---

## 🚀 Overview

This project identifies **potential election fraud patterns** by analyzing constituency-level voting data using unsupervised machine learning techniques.  
It applies **anomaly detection**, **feature engineering**, and **dynamic thresholding** to flag unusually high or skewed voting patterns such as:

- Near 100% voter turnout
- Extreme vote share dominance
- Over-voting (votes > electors)
- Irregular party dominance index (PDI)

A **FastAPI-powered web interface** allows users to upload election data and view suspicious results interactively.

---

## ⚙️ Features

✅ **End-to-End ML Pipeline**  
✅ **Feature Engineering (turnout, vote share, PDI)**  
✅ **Unsupervised Models (Isolation Forest, LOF, SVM, DBSCAN)**  
✅ **Smart Fraud Flagging (Z-score & percentile thresholding)**  
✅ **FastAPI + Jinja Frontend**  
✅ **Downloadable CSV Results**

---

## 🧩 Tech Stack

**Backend:** Python, FastAPI, Scikit-learn, Pandas, NumPy  
**Frontend:** HTML, CSS (Jinja templates)  
**DevOps:** Logging, Error handling, Modular ML pipeline

---

## 🏗️ Project Structure

```
election-fraud-detection/
├── app/
│   ├── main.py
│   ├── templates/
│   └── static/
├── src/
│   ├── feature_engineering.py
│   ├── data_preprocessing.py
│   ├── prediction.py
│   ├── utils.py
│   ├── logging.py
│   └── error.py
├── artifacts/
│   ├── models/
│   └── predictions/
├── data/
│   ├── raw/
│   └── processed/
├── requirements.txt
└── README.md
```

---

## Machine Learning Approach

| Stage                   | Technique                  | Purpose             |
| ----------------------- | -------------------------- | ------------------- |
| **Feature Engineering** | Domain metrics             | Turnout, Share, PDI |
| **Preprocessing**       | Encoding + Scaling         | Normalize inputs    |
| **Anomaly Detection**   | Isolation Forest, LOF, SVM | Identify outliers   |
| **Thresholding**        | Z-score + Percentile       | Detect risk         |
| **Output**              | Fraud flag + score         | Rank anomalies      |

---

## 🌐 Run Locally

```bash
git clone https://github.com/yourusername/election-fraud-detection.git
cd election-fraud-detection

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload
```

Visit 👉 [http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## 📊 Example Output

| st_name        | year | ac_name    | voter_turnout | vote_share | PDI  | fraud_score | fraud_flag |
| -------------- | ---- | ---------- | ------------- | ---------- | ---- | ----------- | ---------- |
| Andhra Pradesh | 1978 | Tekkali    | 97.6          | 91.2       | 0.98 | 0.97        | 1          |
| Andhra Pradesh | 1978 | Srikakulam | 105.4         | 93.3       | 0.99 | 1.00        | 1          |
| Andhra Pradesh | 1978 | Ichapuram  | 65.3          | 42.5       | 0.61 | 0.27        | 0          |

---

## 🧩 Future Enhancements

- 📊 Interactive fraud visualization dashboard (Plotly.js)
- 🗺️ Geo mapping (fraud hotspots)
- 🤖 Auto model selection
- 📈 Year-wise anomaly trend detection

---

## 👨‍💻 Author

**Diwosh Bhandara**  
B.E. Computer Science and Engineering | Rajalakshmi Engineering College  
🔗 [GitHub](https://github.com) | [LinkedIn](https://www.linkedin.com)

---

📜 Licensed under MIT License
