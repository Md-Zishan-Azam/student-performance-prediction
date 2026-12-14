"""Training pipeline (Appendix 1): preprocessing, 5-fold CV, held-out evaluation, serialization."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "data" / "student_performance_dataset.csv"
DEFAULT_ARTIFACTS = ROOT / "ml" / "artifacts"

NUMERIC_FEATURES = ["previous_grade", "attendance_rate", "assignment_score",
                    "study_hours_weekly", "past_failures"]
CATEGORICAL_FEATURES = ["parental_support", "extracurricular", "internet_access"]
TARGET_COLUMN = "final_score"


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", categorical, CATEGORICAL_FEATURES)])


def aggregate_importance(pipe: Pipeline) -> dict:
    """Feature importance mapped back to the original (pre-encoding) columns."""
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    else:
        vals = np.abs(model.coef_)
    agg: dict = {}
    for name, v in zip(names, vals):
        name = name.split("__", 1)[1]
        base = next((c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
                     if name == c or name.startswith(c + "_")), name)
        agg[base] = agg.get(base, 0.0) + float(v)
    total = sum(agg.values()) or 1.0
    return dict(sorted(((k, round(v / total, 4)) for k, v in agg.items()), key=lambda kv: -kv[1]))


def train_and_evaluate(csv_path=DEFAULT_CSV, artifact_dir=DEFAULT_ARTIFACTS) -> dict:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[TARGET_COLUMN])
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    candidates = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=10,
                                              min_samples_leaf=3, random_state=42, n_jobs=-1),
    }
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    results, best_name, best_r2, best_pipe = {}, None, -np.inf, None

    for name, est in candidates.items():
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", est)])
        cv = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 0.0, 100.0)
        r2 = float(r2_score(y_test, preds))
        results[name] = {
            "cv_r2_mean": round(float(np.mean(cv)), 4),
            "test_mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "test_r2": round(r2, 4),
        }
        if r2 > best_r2:
            best_name, best_r2, best_pipe = name, r2, pipe

    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out / "best_student_model.joblib")
    report = {
        "best_model": best_name,
        "version": f"{best_name}-{datetime.now():%Y%m%d%H%M}",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "metrics": results,
        "feature_importance": aggregate_importance(best_pipe),
    }
    (out / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    if not DEFAULT_CSV.exists():            # e.g. a fresh deploy without real data
        from data.generate_dataset import generate
        generate()
    print(json.dumps(train_and_evaluate(), indent=2))
