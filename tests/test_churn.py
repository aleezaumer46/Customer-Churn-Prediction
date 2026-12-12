from app import SAMPLE_PROFILES, load_artifacts, predict_churn


def test_load_artifacts_and_predict_high_and_low_risk():
    model, preprocessor = load_artifacts.__wrapped__()
    is_churn_high, prob_high = predict_churn(
        SAMPLE_PROFILES["High Risk (Month-to-Month Fiber)"],
        model,
        preprocessor,
    )
    is_churn_low, prob_low = predict_churn(
        SAMPLE_PROFILES["Low Risk (Two-Year Loyal)"],
        model,
        preprocessor,
    )

    assert isinstance(is_churn_high, bool)
    assert isinstance(is_churn_low, bool)
    assert prob_high is not None and 0.0 <= prob_high <= 1.0
    assert prob_low is not None and 0.0 <= prob_low <= 1.0
    assert prob_high > prob_low
