# 📊 Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random_Forest-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest_Passing-22C55E?style=flat-square&logo=pytest&logoColor=white)

🚀 **Live Demo:** [Open Customer Churn Prediction App](https://customer-churn-prediction-uudta6ltrruggjnjopgxne.streamlit.app/)

An end-to-end Machine Learning classification project predicting telecom customer churn using the **Telco Customer Churn** dataset, complete with exploratory data analysis, preprocessing pipelines, a trained Random Forest classifier, and an interactive **Streamlit** prediction web app.

---

## 📸 Screenshots

### Customer Input Form & Quick Demo Profiles
![Customer Churn Prediction UI](images/demo.png)

### Live Churn Prediction & Probability Output
![Customer Churn Prediction Result](images/prediction-result.png)

---

## ✨ Features

- **Interactive Streamlit Web App (`app.py`):** Enter demographic, service, contract, and billing details to predict churn risk in real time.
- **1-Click Demo Profiles:** Instantly load a **High-Risk Customer** or **Low-Risk Customer** profile from the sidebar.
- **Calibrated Confidence & Probability Bar:** Displays churn prediction alongside exact churn probability percentage.
- **Complete ML Workflow (`Telco-Customer-Churn.ipynb`):** Data cleaning, EDA, feature engineering, preprocessing pipeline (`preprocessor.pkl`), and model evaluation (`best_model.pkl`).

---

## 🛠️ Technologies Used

- Python · Scikit-learn · Pandas · NumPy · Joblib · Streamlit · Matplotlib · Seaborn · Jupyter Notebook

---

## 📂 Project Structure

```text
Customer-Churn-Prediction/
├── app.py                       # Interactive Streamlit prediction web app
├── Telco-Customer-Churn.ipynb   # EDA, feature engineering & model training notebook
├── Telco-Customer-Churn.csv     # Telco Customer Churn dataset
├── best_model.pkl               # Trained Random Forest model
├── preprocessor.pkl             # Serialized ColumnTransformer preprocessing pipeline
├── feature_names.pkl            # Encoded feature names
├── tests/
│   └── test_churn.py            # Automated tests for model & predictions
├── images/
│   ├── demo.png                 # Streamlit UI screenshot
│   └── prediction-result.png    # Prediction output screenshot
├── pytest.ini                   # Pytest configuration
├── requirements.txt             # Dependencies
└── README.md                    # Documentation
```

---

## ⚙️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/aleezaumer46/Customer-Churn-Prediction.git
   cd Customer-Churn-Prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```

4. *(Optional)* Open `Telco-Customer-Churn.ipynb` in Jupyter Notebook or VS Code to explore the full training & evaluation pipeline.

---

## 🧪 Running Tests

```bash
pytest -v
```

---

## 👩‍💻 Author

**Aleeza Umer** — BSAI Student | AI & Machine Learning Enthusiast  
GitHub: [@aleezaumer46](https://github.com/aleezaumer46)
