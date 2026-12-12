# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to leave (churn) based on their demographics, contract type, services, and monthly/total charges.

**Live demo:** [Open Streamlit App](https://customer-churn-prediction-uudta6ltrruggjnjopgxne.streamlit.app/)

## Screenshots

![Customer Churn Prediction Form](images/demo.png)

![Customer Churn Prediction Result](images/prediction-result.png)

## How it's put together

- **`Telco-Customer-Churn.ipynb`** — Data cleaning, exploratory analysis, feature engineering, and training/evaluating the Random Forest model on `Telco-Customer-Churn.csv`.
- **`best_model.pkl` & `preprocessor.pkl`** — Saved scikit-learn classifier and `ColumnTransformer` pipeline so the web app uses the exact same preprocessing as training.
- **`app.py`** — Streamlit interface where you can either fill in customer details manually or load a **High-Risk** / **Low-Risk** demo profile from the sidebar to see the churn prediction and probability.
- **`tests/test_churn.py`** — Automated checks for model loading, prediction behavior, and the Streamlit UI.

## Running locally

```bash
git clone https://github.com/aleezaumer46/Customer-Churn-Prediction.git
cd Customer-Churn-Prediction
pip install -r requirements.txt
streamlit run app.py
```

## Tests

```bash
pytest -v
```
