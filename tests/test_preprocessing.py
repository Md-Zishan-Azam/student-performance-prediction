"""Unit tests for the preprocessing / model-support code (report section 4.7)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml import train_pipeline as tp
from backend.main import classify_risk


def make_frame(n=8):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "previous_grade": rng.uniform(30, 95, n), "attendance_rate": rng.uniform(50, 100, n),
        "assignment_score": rng.uniform(30, 95, n), "study_hours_weekly": rng.uniform(1, 20, n),
        "past_failures": rng.integers(0, 3, n),
        "parental_support": ["Low", "Medium", "High", "Medium"] * (n // 4),
        "extracurricular": ["Yes", "No"] * (n // 2), "internet_access": ["Yes", "Yes", "No", "Yes"] * (n // 4),
    })


def test_missing_values_are_imputed():
    X = make_frame()
    X.loc[0, "attendance_rate"] = np.nan
    X.loc[1, "parental_support"] = np.nan
    out = tp.build_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()


def test_unseen_category_becomes_all_zero_indicators():
    X = make_frame()
    pre = tp.build_preprocessor().fit(X)
    new = X.iloc[[0]].copy()
    new["parental_support"] = "Very High"
    out = pre.transform(new)
    cols = [i for i, n in enumerate(pre.get_feature_names_out()) if n.startswith("cat__parental_support")]
    assert len(cols) == 3
    assert np.asarray(out)[0, cols].sum() == 0


def test_scaler_uses_training_statistics_only():
    train, test = make_frame(), make_frame().assign(previous_grade=lambda d: d.previous_grade + 20)
    pre = tp.build_preprocessor().fit(train)
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    out = pre.transform(test)
    idx = tp.NUMERIC_FEATURES.index("previous_grade")
    expected = (test["previous_grade"].iloc[0] - scaler.mean_[idx]) / scaler.scale_[idx]
    assert out[0, idx] == pytest.approx(expected)


@pytest.mark.parametrize("score,tier", [(0, "High Risk"), (49.99, "High Risk"), (50, "Moderate Risk"),
                                        (69.99, "Moderate Risk"), (70, "Low Risk"), (100, "Low Risk")])
def test_risk_tier_boundaries(score, tier):
    row = {"attendance_rate": 90, "past_failures": 0, "study_hours_weekly": 12}
    assert classify_risk(score, row)[0] == tier


def test_alerts_flag_low_attendance_backlogs_and_study_time():
    alerts = classify_risk(60, {"attendance_rate": 60, "past_failures": 2, "study_hours_weekly": 3})[1]
    assert len(alerts) == 3


def test_feature_importance_covers_all_features_and_sums_to_one():
    X = make_frame(40)
    y = X["previous_grade"] * 0.5 + np.arange(40) * 0.1
    pipe = Pipeline([("preprocessor", tp.build_preprocessor()), ("model", LinearRegression())]).fit(X, y)
    imp = tp.aggregate_importance(pipe)
    assert set(imp) == set(tp.NUMERIC_FEATURES + tp.CATEGORICAL_FEATURES)
    assert sum(imp.values()) == pytest.approx(1.0, abs=0.01)
