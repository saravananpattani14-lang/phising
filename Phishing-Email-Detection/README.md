# 🎣 Phishing Email Detection Model

A complete, beginner-friendly machine learning project that detects **phishing emails** using **Python** and **Scikit-learn**. It combines classic NLP (TF-IDF) with handcrafted, security-focused features (URL counts, suspicious keywords, uppercase ratio, etc.) to classify emails as **Phishing 🚨** or **Safe ✅**.

---

## 📌 Project Overview

Phishing emails remain one of the most common cyberattack vectors, tricking users into revealing credentials, financial information, or installing malware. This project builds an end-to-end ML pipeline that:

1. Loads and cleans a labeled email dataset.
2. Extracts both **text-based (TF-IDF)** and **handcrafted security features**.
3. Trains and compares three classic ML algorithms.
4. Automatically selects the best-performing model.
5. Saves the model so it can classify new, unseen emails instantly.

It is designed to be easy to read, modify, and extend — ideal for students, security enthusiasts, and anyone learning applied ML.

---

## ✨ Features

- ✔ Clean, modular source code split by responsibility (`src/`)
- ✔ Handcrafted feature engineering tailored to phishing detection:
  - URL detection & count
  - Suspicious keyword matching (`urgent`, `verify`, `click here`, etc.)
  - Email length
  - Special character count
  - Digit count
  - Uppercase letter ratio
- ✔ TF-IDF vectorization (unigrams + bigrams) combined with handcrafted features
- ✔ Trains **3 models** and auto-selects the best one by F1 score:
  - Logistic Regression
  - Multinomial Naive Bayes
  - Random Forest
- ✔ Full evaluation suite: Accuracy, Precision, Recall, F1, Confusion Matrix, Classification Report
- ✔ Auto-generated visualizations (confusion matrix heatmap, accuracy comparison, feature importance)
- ✔ Command-line prediction script for custom emails, with confidence score
- ✔ Graceful error handling throughout (missing files, empty input, untrained model, etc.)

---

## 🛠 Technologies Used

| Category            | Library / Tool     |
|----------------------|---------------------|
| Language             | Python 3.11+        |
| ML / Modeling        | Scikit-learn        |
| Data Handling        | Pandas, NumPy       |
| Visualization        | Matplotlib, Seaborn |
| Model Persistence    | Joblib              |
| Text Pattern Matching| Regex (`re`)        |

---

## 📊 Dataset Information

- **File:** `dataset/phishing_email.csv`
- **Columns:**
  - `email_text` — raw email subject + body text
  - `label` — `1` = Phishing, `0` = Legitimate
- The bundled CSV (~520 rows, balanced) is a **synthetic sample dataset** generated to closely mimic real-world phishing and legitimate email patterns, so the project runs out-of-the-box with no external downloads required.

> **Recommended for real-world use:** Replace `dataset/phishing_email.csv` with a larger public dataset such as:
> - [Phishing Email Detection (Kaggle)](https://www.kaggle.com/datasets/subhajournal/phishingemails)
> - [Nazario Phishing Corpus](https://monkey.org/~jose/phishing/)
> - [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)
>
> Just make sure your replacement CSV keeps the same two columns: `email_text` and `label`.

⚠️ Note: Because the bundled sample dataset is synthetic and template-based, models can score very close to 100% on it. This is expected for demo data — real-world datasets will show more realistic (lower, more nuanced) performance, which is why swapping in a larger public dataset is recommended before any production use.

---

## 📂 Folder Structure

```
Phishing-Email-Detection/
│
├── dataset/
│   └── phishing_email.csv        # Labeled email dataset
├── models/
│   ├── phishing_model.pkl        # Best trained model (saved via joblib)
│   ├── feature_builder.pkl       # Fitted TF-IDF + feature pipeline
│   └── best_model_info.txt       # Summary of the winning model's metrics
├── src/
│   ├── data_preprocessing.py     # Load + clean dataset
│   ├── feature_extraction.py     # Handcrafted features + TF-IDF
│   ├── train_model.py            # Train, evaluate, select & save best model
│   ├── predict.py                # CLI script to classify new emails
│   └── utils.py                  # Shared helpers (regex, keywords, logging)
├── screenshots/                  # Auto-generated evaluation charts
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/Phishing-Email-Detection.git
   cd Phishing-Email-Detection
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage Instructions

### 1. Train the model
Run this from the project root. It preprocesses the data, trains all 3 models, evaluates them, saves the best one, and generates charts in `screenshots/`.
```bash
python src/train_model.py
```

### 2. Predict a custom email
**Option A — Inline text:**
```bash
python src/predict.py --text "Dear user, your account has been suspended. Click here to verify your password immediately!"
```

**Option B — From a text file:**
```bash
python src/predict.py --file path/to/email.txt
```

**Option C — Interactive mode (paste email, then Ctrl+D):**
```bash
python src/predict.py
```

---

## 🧪 Example Test Emails

**🚨 Phishing example:**
```
Subject: Urgent: Verify Your Account Now
Dear Customer, we detected unusual activity on your account. Click here
http://secure-login-update.com/verify to confirm your password and SSN
within 24 hours or your account will be permanently suspended. Act now!!!
```

**✅ Safe example:**
```
Subject: Team Meeting Rescheduled to 3 PM
Hi team, just a reminder that our weekly sync has been moved to 3 PM today
in conference room B. Please bring your updated status reports.
```

---

## 📈 Sample Outputs

**Training console output (example):**
```
Model: Naive Bayes
Accuracy : 1.0000
Precision: 1.0000
Recall   : 1.0000
F1 Score : 1.0000

Best model selected: Naive Bayes (F1 Score = 1.0000)
Saved best model to models/phishing_model.pkl
```

**Prediction output (example):**
```
============================================================
Email preview: Dear Customer, your account has been suspended. Click here...
------------------------------------------------------------
Prediction: 🚨 PHISHING
Confidence: 100.00%
============================================================
```

**Generated visualizations** (saved automatically to `screenshots/`):
- `confusion_matrix.png` — heatmap of true vs. predicted labels
- `accuracy_comparison.png` — bar chart comparing all 3 models
- `feature_importance.png` — top contributing features (Random Forest)

---

## 🔮 Future Improvements

- Swap in a large-scale real-world dataset (e.g., 10k+ emails) for production-grade accuracy
- Add deep learning models (LSTM / BERT) for richer semantic understanding
- Build a simple web UI (Flask/Streamlit) for interactive email scanning
- Add sender/header-based features (SPF/DKIM checks, domain age, sender reputation)
- Support batch prediction on `.eml` / `.mbox` files
- Add cross-validation and hyperparameter tuning (GridSearchCV)
- Deploy as a REST API or browser extension for real-time inbox scanning

---

## 📄 License

This project is open-source and available under the MIT License. Feel free to use, modify, and share it.

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only**. It should not be used as the sole line of defense against real phishing attacks — always pair automated detection with user awareness training and enterprise-grade email security tools.
