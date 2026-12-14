"""SQLite persistence (swap the connection for PostgreSQL in production)."""
import os, sqlite3
from contextlib import contextmanager
from pathlib import Path

from backend import security

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = Path(__file__).with_name("schema.sql")


def db_path() -> str:
    return os.environ.get("SPP_DB", str(ROOT / "spp.db"))


@contextmanager
def connect():
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()          # one atomic transaction per request
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


DEMO_USERS = [
    ("u-admin", "Administrator", "admin@nshm.edu", os.environ.get("SPP_ADMIN_PASSWORD", "admin123"), "admin"),
    ("u-educator", "Demo Educator", "educator@nshm.edu", os.environ.get("SPP_EDUCATOR_PASSWORD", "educator123"), "educator"),
]


def demo_mode() -> bool:
    """True while the well-known demo passwords are in use (the login page then shows them)."""
    return "SPP_ADMIN_PASSWORD" not in os.environ and "SPP_EDUCATOR_PASSWORD" not in os.environ


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA.read_text(encoding="utf-8"))
        for uid, name, email, pw, role in DEMO_USERS:
            conn.execute(
                "INSERT OR IGNORE INTO users (user_id, full_name, email, password_hash, role) "
                "VALUES (?,?,?,?,?)", (uid, name, email, security.hash_password(pw), role))
