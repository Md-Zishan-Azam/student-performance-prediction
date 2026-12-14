"""FastAPI inference service (Appendix 2) + auth, persistence, history, retraining and static dashboard."""
import io, json, uuid
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import db, security
from ml import train_pipeline as tp

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = tp.DEFAULT_ARTIFACTS / "best_student_model.joblib"
REPORT_PATH = tp.DEFAULT_ARTIFACTS / "evaluation_report.json"
DATASET_PATH = tp.DEFAULT_CSV

FEATURES = tp.NUMERIC_FEATURES + tp.CATEGORICAL_FEATURES
REQUIRED_COLUMNS = ["student_code"] + FEATURES
MAX_BATCH_ROWS = 5000

app = FastAPI(title="Student Performance Prediction API", version="1.0.0")
state: dict = {}


# ---------------------------------------------------------------- model lifecycle
def register_model(report: dict) -> None:
    best = report["metrics"][report["best_model"]]
    with db.connect() as conn:
        conn.execute("UPDATE model_registry SET is_active = 0")
        conn.execute(
            "INSERT OR REPLACE INTO model_registry (model_id, algorithm_name, version_tag, mae_score, "
            "rmse_score, r2_score, artifact_path, is_active) VALUES (?,?,?,?,?,?,?,1)",
            (str(uuid.uuid4()), report["best_model"], report["version"], best["test_mae"],
             best["test_rmse"], best["test_r2"], str(MODEL_PATH)))


def load_model() -> None:
    """Load the pipeline once; train it first if no artifact exists yet."""
    if not MODEL_PATH.exists():
        if not DATASET_PATH.exists():
            from data.generate_dataset import generate
            generate()
        register_model(tp.train_and_evaluate())
    state["pipeline"] = joblib.load(MODEL_PATH)
    state["report"] = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    with db.connect() as conn:   # make sure the active model is listed in the registry
        if conn.execute("SELECT COUNT(*) FROM model_registry").fetchone()[0] == 0:
            register_model(state["report"])


db.init_db()
load_model()


# ---------------------------------------------------------------- schemas
class StudentInput(BaseModel):
    student_code: str = Field(..., min_length=1, max_length=40)
    previous_grade: float = Field(..., ge=0.0, le=100.0)
    attendance_rate: float = Field(..., ge=0.0, le=100.0)
    assignment_score: float = Field(..., ge=0.0, le=100.0)
    study_hours_weekly: float = Field(..., ge=0.0, le=60.0)
    past_failures: int = Field(..., ge=0, le=10)
    parental_support: Literal["Low", "Medium", "High"]
    extracurricular: Literal["Yes", "No"]
    internet_access: Literal["Yes", "No"]


class PredictionResponse(BaseModel):
    student_code: str
    predicted_score: float
    risk_tier: str
    diagnostic_alerts: List[str]
    recommended_action: str


class LoginInput(BaseModel):
    email: str
    password: str


class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(..., min_length=8, max_length=128)


class UserCreate(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., max_length=160, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(..., min_length=8, max_length=128)
    role: Literal["educator", "admin"]


class UserUpdate(BaseModel):
    is_active: Optional[bool] = None
    role: Optional[Literal["educator", "admin"]] = None
    password: Optional[str] = Field(None, min_length=8, max_length=128)


# ---------------------------------------------------------------- auth (Algorithm 4.1)
bearer = HTTPBearer(auto_error=False)


def current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> dict:
    if creds is None:
        raise HTTPException(401, "Sign in to continue.")
    payload = security.decode_token(creds.credentials)
    if payload is None:
        raise HTTPException(401, "Your session has expired. Please sign in again.")
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (payload["sub"],)).fetchone()
    if row is None or not row["is_active"]:
        raise HTTPException(403, "This account is not active.")
    return dict(row)


def require_roles(*roles: str):
    def dep(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in roles:
            raise HTTPException(403, "You do not have permission to do this.")
        return user
    return dep


any_user = require_roles("educator", "admin")
admin_only = require_roles("admin")


# ---------------------------------------------------------------- risk logic (Table 3.2)
def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


def classify_risk(score: float, row: dict):
    alerts = []
    att, fails, hrs = _num(row.get("attendance_rate")), _num(row.get("past_failures")), _num(row.get("study_hours_weekly"))
    if att is not None and att < 75.0:
        alerts.append("Low attendance rate (<75%)")
    if fails is not None and fails > 0:
        alerts.append(f"Prior academic backlogs ({int(fails)})")
    if hrs is not None and hrs < 6.0:
        alerts.append("Low weekly self-study hours (<6 hrs)")
    if score < 50.0:
        return ("High Risk", alerts or ["Composite academic indicators below pass threshold"],
                "Immediate advisor counseling, remedial classes, and weekly attendance tracking.")
    if score < 70.0:
        return ("Moderate Risk", alerts or ["Borderline performance trajectory"],
                "Targeted assignment feedback, peer study-group placement, and bi-weekly review.")
    return ("Low Risk", alerts or ["Strong academic and attendance indicators"],
            "Continue standard curriculum and offer advanced enrichment modules.")


def log_prediction(conn, user_id: str, row: dict, score: float, tier: str, alerts: List[str]) -> None:
    rid = str(uuid.uuid4())
    vals = {k: _num(row.get(k)) for k in FEATURES}
    if vals["past_failures"] is not None:
        vals["past_failures"] = int(vals["past_failures"])
    conn.execute(
        "INSERT INTO student_records (record_id, student_code, previous_grade, attendance_rate, assignment_score, "
        "past_failures, study_hours_weekly, parental_support, extracurricular, internet_access) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (rid, str(row["student_code"]), vals["previous_grade"], vals["attendance_rate"], vals["assignment_score"],
         vals["past_failures"], vals["study_hours_weekly"], vals["parental_support"], vals["extracurricular"],
         vals["internet_access"]))
    conn.execute(
        "INSERT INTO prediction_logs (prediction_id, record_id, evaluated_by, predicted_score, risk_tier, "
        "diagnostic_flags_json, model_version) VALUES (?,?,?,?,?,?,?)",
        (str(uuid.uuid4()), rid, user_id, score, tier, json.dumps(alerts), state["report"]["version"]))


# ---------------------------------------------------------------- endpoints
@app.post("/api/auth/login")
def login(body: LoginInput):
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (body.email.strip().lower(),)).fetchone()
    if row is None or not row["is_active"] or not security.verify_password(body.password, row["password_hash"]):
        raise HTTPException(401, "Email or password is incorrect.")
    return {"access_token": security.create_token(row["user_id"], row["role"]), "token_type": "bearer",
            "user": {"name": row["full_name"], "email": row["email"], "role": row["role"]}}


@app.post("/api/predict/single", response_model=PredictionResponse)
def predict_single(student: StudentInput, user: dict = Depends(any_user)):
    row = student.model_dump()
    feature_df = pd.DataFrame([row])[FEATURES]
    score = round(float(np.clip(state["pipeline"].predict(feature_df)[0], 0.0, 100.0)), 2)
    tier, alerts, action = classify_risk(score, row)
    with db.connect() as conn:
        log_prediction(conn, user["user_id"], row, score, tier, alerts)
    return PredictionResponse(student_code=student.student_code, predicted_score=score,
                              risk_tier=tier, diagnostic_alerts=alerts, recommended_action=action)


def clean_batch(df: pd.DataFrame):
    """Coerce types, blank out impossible values (they get imputed) and report what changed."""
    warnings = []
    for col in tp.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col, lo, hi in [("previous_grade", 0, 100), ("attendance_rate", 0, 100), ("assignment_score", 0, 100),
                        ("study_hours_weekly", 0, 60), ("past_failures", 0, 10)]:
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        if bad.any():
            df.loc[bad, col] = np.nan
            warnings.append(f"{int(bad.sum())} out-of-range value(s) in '{col}' were ignored and estimated instead.")
    for col in tp.CATEGORICAL_FEATURES:
        df[col] = df[col].where(df[col].isna(), df[col].astype(str).str.strip().str.capitalize())
    return df, warnings


@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...), user: dict = Depends(any_user)):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        raise HTTPException(400, "That file could not be read as a CSV.")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise HTTPException(400, "The CSV has no student rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(400, f"Please upload at most {MAX_BATCH_ROWS} rows at a time.")
    df = df[REQUIRED_COLUMNS].reset_index(drop=True)
    df, warnings = clean_batch(df)
    preds = np.clip(state["pipeline"].predict(df[FEATURES]), 0.0, 100.0)

    records, summary = [], {"High Risk": 0, "Moderate Risk": 0, "Low Risk": 0}
    with db.connect() as conn:
        for idx, row in df.iterrows():
            score = round(float(preds[idx]), 2)
            tier, alerts, action = classify_risk(score, row.to_dict())
            summary[tier] += 1
            log_prediction(conn, user["user_id"], row.to_dict(), score, tier, alerts)
            records.append({"student_code": str(row["student_code"]), "predicted_score": score,
                            "risk_tier": tier, "diagnostic_alerts": alerts, "recommended_action": action})
    return {"total_students": len(records), "risk_summary": summary, "warnings": warnings, "predictions": records}


@app.get("/api/predictions/history")
def history(risk_tier: Optional[str] = Query(None), q: Optional[str] = Query(None, max_length=40),
            limit: int = Query(200, ge=1, le=1000), user: dict = Depends(any_user)):
    sql = ("SELECT p.created_at, r.student_code, p.predicted_score, p.risk_tier, p.diagnostic_flags_json, "
           "p.model_version, u.full_name AS evaluated_by FROM prediction_logs p "
           "JOIN student_records r ON r.record_id = p.record_id JOIN users u ON u.user_id = p.evaluated_by")
    args: list = []
    conditions = []
    if risk_tier:
        conditions.append("p.risk_tier = ?")
        args.append(risk_tier)
    if q:
        conditions.append("r.student_code LIKE ?")
        args.append(f"%{q.strip()}%")
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY p.created_at DESC, p.rowid DESC LIMIT ?"
    args.append(limit)
    with db.connect() as conn:
        rows = conn.execute(sql, args).fetchall()
    return [{**dict(r), "diagnostic_alerts": json.loads(r["diagnostic_flags_json"])} for r in rows]


@app.get("/api/model/metrics")
def model_metrics(user: dict = Depends(any_user)):
    return state["report"]


@app.post("/api/model/retrain")
async def retrain(file: UploadFile = File(...), user: dict = Depends(admin_only)):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "That file could not be read as a CSV.")
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in FEATURES + [tp.TARGET_COLUMN] if c not in df.columns]
    if missing:
        raise HTTPException(400, f"Missing columns: {', '.join(missing)}")
    if len(df.dropna(subset=[tp.TARGET_COLUMN])) < 50:
        raise HTTPException(400, "Please provide at least 50 rows with a final_score value.")
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    report = tp.train_and_evaluate()
    register_model(report)
    load_model()
    return report


@app.get("/api/config")
def config():
    return {"demo_mode": db.demo_mode()}


@app.get("/api/health")
def health():
    return {"status": "ok", "model": state["report"]["best_model"]}


@app.post("/api/auth/change-password")
def change_password(body: PasswordChange, user: dict = Depends(any_user)):
    if not security.verify_password(body.current_password, user["password_hash"]):
        raise HTTPException(400, "Your current password is incorrect.")
    with db.connect() as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?",
                     (security.hash_password(body.new_password), user["user_id"]))
    return {"message": "Password updated."}


@app.get("/api/users")
def list_users(admin: dict = Depends(admin_only)):
    with db.connect() as conn:
        rows = conn.execute("SELECT user_id, full_name, email, role, is_active, created_at FROM users "
                            "ORDER BY created_at, full_name").fetchall()
    return [{**dict(r), "is_active": bool(r["is_active"])} for r in rows]


@app.post("/api/users", status_code=201)
def create_user(body: UserCreate, admin: dict = Depends(admin_only)):
    email = body.email.strip().lower()
    uid = str(uuid.uuid4())
    with db.connect() as conn:
        if conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise HTTPException(409, "A user with this email already exists.")
        conn.execute("INSERT INTO users (user_id, full_name, email, password_hash, role) VALUES (?,?,?,?,?)",
                     (uid, body.full_name.strip(), email, security.hash_password(body.password), body.role))
    return {"user_id": uid, "email": email, "role": body.role}


@app.patch("/api/users/{user_id}")
def update_user(user_id: str, body: UserUpdate, admin: dict = Depends(admin_only)):
    if user_id == admin["user_id"] and (body.is_active is False or (body.role and body.role != "admin")):
        raise HTTPException(400, "You can't disable or demote your own account.")
    with db.connect() as conn:
        if not conn.execute("SELECT 1 FROM users WHERE user_id = ?", (user_id,)).fetchone():
            raise HTTPException(404, "User not found.")
        if body.is_active is not None:
            conn.execute("UPDATE users SET is_active = ? WHERE user_id = ?", (int(body.is_active), user_id))
        if body.role:
            conn.execute("UPDATE users SET role = ? WHERE user_id = ?", (body.role, user_id))
        if body.password:
            conn.execute("UPDATE users SET password_hash = ? WHERE user_id = ?",
                         (security.hash_password(body.password), user_id))
    return {"message": "User updated."}


@app.get("/api/template/csv")
def template_csv():
    sample = ("student_code,previous_grade,attendance_rate,assignment_score,study_hours_weekly,past_failures,"
              "parental_support,extracurricular,internet_access\n"
              "STU-1001,85,94,88,14,0,High,Yes,Yes\n"
              "STU-1002,62,76,65,9,1,Medium,No,Yes\n"
              "STU-1003,38,55,40,3,3,Low,No,No\n")
    return Response(sample, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=sample_students.csv"})


app.mount("/", StaticFiles(directory=str(ROOT / "frontend"), html=True), name="frontend")
