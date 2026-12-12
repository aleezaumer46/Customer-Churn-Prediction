import pandas as pd
from streamlit.testing.v1 import AppTest

from app import BASE_DIR, load_artifacts, predict_churn


def test_real_dataset_rows_predict_cleanly():
    model, preprocessor = load_artifacts.__wrapped__()
    df = pd.read_csv(BASE_DIR / "Telco-Customer-Churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    churn_row = df[df["Churn"] == "Yes"].drop(columns=["Churn"]).iloc[0].to_dict()
    loyal_row = df[df["Churn"] == "No"].drop(columns=["Churn"]).iloc[0].to_dict()

    is_churn_1, prob_1 = predict_churn(churn_row, model, preprocessor)
    is_churn_2, prob_2 = predict_churn(loyal_row, model, preprocessor)

    assert isinstance(is_churn_1, bool)
    assert isinstance(is_churn_2, bool)
    assert prob_1 is not None and 0.0 <= prob_1 <= 1.0
    assert prob_2 is not None and 0.0 <= prob_2 <= 1.0


def test_streamlit_ui_runs_prediction():
    at = AppTest.from_file("app.py").run(timeout=20)
    assert not at.exception

    predict_btn = next(b for b in at.button if "Predict Customer Churn" in b.label)
    predict_btn.click().run(timeout=20)
    assert not at.exception
    assert len(at.metric) == 1
