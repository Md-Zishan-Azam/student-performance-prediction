# Student Performance Prediction Using Machine Learning
Repo Link - https://github.com/Md-Zishan-Azam/student-performance-prediction
Live Link - https://student-performance-prediction-ovid.onrender.com/

Python · pandas · NumPy · scikit-learn · Joblib · FastAPI · SQLite · HTML/CSS/JS · Bootstrap 5 · pytest

## Run it locally
```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```
Open http://127.0.0.1:8000. On first start the app creates the database and, if no trained model exists, generates sample data and trains one.

Demo logins (shown on the sign-in page while the defaults are in use):
`educator@nshm.edu / educator123` and `admin@nshm.edu / admin123`.

## What you can do
| Tab | Who | What |
|---|---|---|
| Check one student | everyone | form, predicted score, support level, next step |
| Check a class | everyone | CSV upload, filter, download support plan |
| Past results | everyone | search by student ID, filter, download CSV |
| About the model | everyone (admin can retrain) | accuracy table, key factors |
| Manage users | administrators | add users, disable/enable, reset passwords |
Everyone can change their own password from the top bar.

## Commands
| Task | Command |
|---|---|
| Train / retrain models | `python ml/train_pipeline.py` |
| EDA charts for the report | `python ml/eda.py` (saved in `reports/eda/`) |
| Run all tests | `python -m pytest -q` |
| Regenerate sample data | `python data/generate_dataset.py` |

## Real data
The bundled dataset is **synthetic**. Replace `data/student_performance_dataset.csv` with real data using the same columns
(`student_code, previous_grade, attendance_rate, assignment_score, study_hours_weekly, past_failures, parental_support,
extracurricular, internet_access, final_score`), then run `python ml/train_pipeline.py` and `python ml/eda.py`.
If it contains real student records, keep the repository private or add the CSV to `.gitignore`.

## Deploy (Render)
1. Push this repo to GitHub.
2. On render.com: **New → Blueprint**, pick the repo. It reads `render.yaml`.
3. Enter values for `SPP_ADMIN_PASSWORD` and `SPP_EDUCATOR_PASSWORD` when asked.
4. After the build finishes, open the `https://….onrender.com` link.

Notes: the free plan sleeps when idle (first load is slow) and its disk is temporary, so users and history reset on each redeploy/restart.
Use a persistent database (see `ROADMAP.md`) for permanent use.

## Folder layout
```
data/      dataset + generator        ml/        training, EDA, saved model
backend/   FastAPI, DB, security      frontend/  dashboard (HTML/CSS/JS)
tests/     API + preprocessing tests  render.yaml, .github/  deployment & CI
```
