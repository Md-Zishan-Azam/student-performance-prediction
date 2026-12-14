"""Automated verification suite (Appendix 4 / Table 4.2: TC-01 ... TC-07)."""
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def auth(email="educator@nshm.edu", password="educator123"):
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def student(**over):
    base = {"student_code": "STU-001", "previous_grade": 85.0, "attendance_rate": 94.0, "assignment_score": 88.0,
            "past_failures": 0, "study_hours_weekly": 14.0, "parental_support": "High",
            "extracurricular": "Yes", "internet_access": "Yes"}
    base.update(over)
    return base


def test_tc01_valid_high_performer_low_risk():
    r = client.post("/api/predict/single", json=student(), headers=auth())
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["predicted_score"] <= 100.0
    assert body["risk_tier"] == "Low Risk"


def test_tc02_rejects_invalid_attendance_and_negative_study_hours():
    assert client.post("/api/predict/single", json=student(attendance_rate=125.0), headers=auth()).status_code == 422
    assert client.post("/api/predict/single", json=student(study_hours_weekly=-2), headers=auth()).status_code == 422


def test_tc03_low_marks_and_failures_high_risk():
    p = student(student_code="STU-003", previous_grade=38, attendance_rate=55, assignment_score=40,
                study_hours_weekly=3, past_failures=3, parental_support="Low", extracurricular="No", internet_access="No")
    body = client.post("/api/predict/single", json=p, headers=auth()).json()
    assert body["predicted_score"] < 50 and body["risk_tier"] == "High Risk"


def test_tc04_batch_valid_csv():
    csv = (b"student_code,previous_grade,attendance_rate,assignment_score,study_hours_weekly,past_failures,"
           b"parental_support,extracurricular,internet_access\n"
           b"A,85,94,88,14,0,High,Yes,Yes\nB,62,76,65,9,1,Medium,No,Yes\nC,38,55,40,3,3,Low,No,No\n")
    r = client.post("/api/predict/batch", files={"file": ("c.csv", csv, "text/csv")}, headers=auth())
    assert r.status_code == 200
    body = r.json()
    assert body["total_students"] == 3 and sum(body["risk_summary"].values()) == 3


def test_tc05_batch_missing_columns():
    r = client.post("/api/predict/batch", files={"file": ("c.csv", b"student_code,previous_grade\nS,65\n", "text/csv")}, headers=auth())
    assert r.status_code == 400 and "attendance_rate" in r.json()["detail"]


def test_tc06_unseen_category_is_handled():
    r = client.post("/api/predict/batch", headers=auth(), files={"file": ("c.csv", (
        b"student_code,previous_grade,attendance_rate,assignment_score,study_hours_weekly,past_failures,"
        b"parental_support,extracurricular,internet_access\nS,70,80,70,10,0,Very High,Yes,Yes\n"), "text/csv")})
    assert r.status_code == 200


def test_tc07_unauthenticated_history_rejected():
    assert client.get("/api/predictions/history").status_code == 401


def test_wrong_password_and_role_guard():
    assert client.post("/api/auth/login", json={"email": "educator@nshm.edu", "password": "nope"}).status_code == 401
    assert client.post("/api/model/retrain", headers=auth(), files={"file": ("t.csv", b"a\n1\n", "text/csv")}).status_code == 403


def test_history_records_predictions():
    client.post("/api/predict/single", json=student(student_code="HIST-1"), headers=auth())
    rows = client.get("/api/predictions/history", headers=auth()).json()
    assert any(r["student_code"] == "HIST-1" for r in rows)


# ---------------------------------------------------------------- user management / usability
def admin():
    return auth("admin@nshm.edu", "admin123")


def new_user(h, email, password="StrongPass1", role="educator"):
    return client.post("/api/users", headers=h, json={"full_name": "Prof Test", "email": email,
                                                       "password": password, "role": role})


def test_admin_can_create_disable_and_enable_user():
    h = admin()
    r = new_user(h, "Prof.Test@nshm.edu")
    assert r.status_code == 201
    uid = r.json()["user_id"]
    login = {"email": "prof.test@nshm.edu", "password": "StrongPass1"}
    assert client.post("/api/auth/login", json=login).status_code == 200
    assert client.patch(f"/api/users/{uid}", headers=h, json={"is_active": False}).status_code == 200
    assert client.post("/api/auth/login", json=login).status_code == 401
    assert client.patch(f"/api/users/{uid}", headers=h, json={"is_active": True}).status_code == 200
    assert client.post("/api/auth/login", json=login).status_code == 200


def test_duplicate_email_and_weak_password_rejected():
    h = admin()
    assert new_user(h, "dup@nshm.edu").status_code == 201
    assert new_user(h, "dup@nshm.edu").status_code == 409
    assert new_user(h, "short@nshm.edu", password="abc").status_code == 422


def test_educator_cannot_manage_users():
    assert client.get("/api/users", headers=auth()).status_code == 403
    assert new_user(auth(), "x@nshm.edu").status_code == 403


def test_admin_cannot_disable_own_account():
    h = admin()
    me = next(u for u in client.get("/api/users", headers=h).json() if u["email"] == "admin@nshm.edu")
    assert client.patch(f"/api/users/{me['user_id']}", headers=h, json={"is_active": False}).status_code == 400


def test_change_password():
    h = admin()
    new_user(h, "pw@nshm.edu", password="OldPass123")
    t = auth("pw@nshm.edu", "OldPass123")
    assert client.post("/api/auth/change-password", headers=t,
                       json={"current_password": "wrong", "new_password": "NewPass123"}).status_code == 400
    assert client.post("/api/auth/change-password", headers=t,
                       json={"current_password": "OldPass123", "new_password": "NewPass123"}).status_code == 200
    assert client.post("/api/auth/login", json={"email": "pw@nshm.edu", "password": "OldPass123"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "pw@nshm.edu", "password": "NewPass123"}).status_code == 200


def test_history_search_by_student_code():
    client.post("/api/predict/single", json=student(student_code="SEARCH-ME-42"), headers=auth())
    rows = client.get("/api/predictions/history?q=SEARCH-ME", headers=auth()).json()
    assert rows and all("SEARCH-ME" in r["student_code"] for r in rows)


def test_config_and_health_are_public():
    assert "demo_mode" in client.get("/api/config").json()
    assert client.get("/api/health").json()["status"] == "ok"
