"""Generates a SYNTHETIC student dataset with the schema from Table 3.1 of the report.

Replace data/student_performance_dataset.csv with your real institutional data
(same column names) before reporting final results.
"""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "student_performance_dataset.csv"


def generate(n: int = 1000, seed: int = 42, out: Path = OUT) -> Path:
    rng = np.random.default_rng(seed)
    prev = np.clip(rng.normal(65, 15, n), 10, 100)
    att = np.clip(rng.normal(78, 12, n) + 0.1 * (prev - 65), 30, 100)
    assign = np.clip(0.5 * prev + 0.2 * att + rng.normal(18, 8, n), 0, 100)
    study = np.clip(rng.gamma(4.0, 2.6, n) + 0.04 * (prev - 65), 0, 45)
    fail = np.clip(rng.poisson(np.clip(1.4 - prev / 70, 0.05, 1.5)), 0, 5)
    support = rng.choice(["Low", "Medium", "High"], n, p=[0.25, 0.45, 0.30])
    extra = rng.choice(["Yes", "No"], n, p=[0.45, 0.55])
    net = rng.choice(["Yes", "No"], n, p=[0.82, 0.18])

    bonus = pd.Series(support).map({"Low": -2.0, "Medium": 0.5, "High": 2.5}).to_numpy()
    final = (5 + 0.45 * prev + 0.20 * att + 0.15 * assign + 0.6 * study
             - 4.0 * fail + bonus + np.where(net == "Yes", 1.5, -1.5)
             + np.where(extra == "Yes", 0.8, 0) + rng.normal(0, 4.5, n))
    df = pd.DataFrame({
        "student_code": [f"STU-{i:04d}" for i in range(1, n + 1)],
        "previous_grade": prev.round(1), "attendance_rate": att.round(1),
        "assignment_score": assign.round(1), "study_hours_weekly": study.round(1),
        "past_failures": fail, "parental_support": support,
        "extracurricular": extra, "internet_access": net,
        "final_score": np.clip(final, 0, 100).round(1),
    })
    # A few missing cells, to exercise the imputation pipeline
    for col in ["attendance_rate", "study_hours_weekly", "assignment_score"]:
        df.loc[rng.choice(n, int(n * 0.03), replace=False), col] = np.nan
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


if __name__ == "__main__":
    print("Wrote", generate())
