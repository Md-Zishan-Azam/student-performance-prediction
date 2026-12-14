# Roadmap

## Semester 7 (this version)
Core system from the project report: preprocessing pipeline, three models, risk tiers, REST API,
dashboard, role-based login, user management, prediction history, EDA charts, automated tests.

## Semester 8 ideas (from report section 5.4, plus a few suggestions)
- **SHAP explainability:** per-student feature contributions instead of rule-based alerts.
- **LMS / ERP connectors:** scheduled import of attendance and marks.
- **Longitudinal tracking:** multi-semester trends, gradient-boosted models (XGBoost / LightGBM).
- **Advisor notifications:** email or portal alert when a student enters High Risk.
- Cohort/section labels on uploads, with filters and charts on the dashboard.
- Persistent PostgreSQL database for deployment, model version rollback, hyperparameter tuning.
- Fairness checks across groups (for example, parental support) before real use.
