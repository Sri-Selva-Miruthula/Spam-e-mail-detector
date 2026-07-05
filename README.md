# Intelligent Spam Email Detection System 🛡️

A professional Machine Learning project to detect spam emails/SMS using Natural Language Processing (NLP).

## 🚀 Overview
This project classifies messages into **Spam** or **Ham** (Legitimate) using multiple ML models. It features a complete pipeline from raw data to a production-ready Streamlit web application.

## 📁 Project Structure
```text
project/
│
├── dataset/            # Raw and processed datasets
├── models/             # Temporary model files
├── notebooks/          # Exploratory notebooks (optional)
├── app/                # Streamlit application scripts
├── saved_models/       # Pickle files for model and vectorizer
├── visuals/            # Generated charts and EDA visuals
├── requirements.txt    # Python dependencies
├── train_model.py      # Main training workflow
├── predict.py          # Inference and explanation logic
└── streamlit_app.py    # Multi-page web dashboard
```

## ✨ Features
- **Real-time Prediction:** Instant spam classification.
- **Explainable Results:** Shows why a message was tagged as spam.
- **Performance Dashboard:** Comparison of Naive Bayes, Logistic Regression, and SVM.
- **Deep EDA:** Visual insights using WordClouds and distribution plots.

## 🛠️ Technology Stack
- **Python** (Pandas, NumPy)
- **Scikit-Learn** (ML Models & Metrics)
- **NLTK** (Text Preprocessing)
- **Matplotlib & Seaborn** (Viz)
- **Streamlit** (Web UI)

## 🚦 Getting Started
1. Install dependencies: `pip install -r requirements.txt`
2. (Optional) Re-train model: `python train_model.py`
3. Run the App: `streamlit run streamlit_app.py`

---
*Developed for B.Sc. IT Minor Project Requirements.*
