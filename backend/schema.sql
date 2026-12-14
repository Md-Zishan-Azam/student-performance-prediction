-- Relational schema (SQLite / PostgreSQL compatible) -- Table 3.3 / Appendix 3
CREATE TABLE IF NOT EXISTS users (
  user_id VARCHAR(36) PRIMARY KEY,
  full_name VARCHAR(120) NOT NULL,
  email VARCHAR(160) UNIQUE NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  role VARCHAR(20) NOT NULL CHECK (role IN ('educator', 'admin')),
  is_active BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- Numeric feature columns are nullable so batch rows with blank cells can be logged
CREATE TABLE IF NOT EXISTS student_records (
  record_id VARCHAR(36) PRIMARY KEY,
  student_code VARCHAR(40) NOT NULL,
  previous_grade REAL CHECK (previous_grade BETWEEN 0 AND 100),
  attendance_rate REAL CHECK (attendance_rate BETWEEN 0 AND 100),
  assignment_score REAL CHECK (assignment_score BETWEEN 0 AND 100),
  past_failures INTEGER CHECK (past_failures BETWEEN 0 AND 10),
  study_hours_weekly REAL CHECK (study_hours_weekly BETWEEN 0 AND 60),
  parental_support VARCHAR(16),
  extracurricular VARCHAR(8),
  internet_access VARCHAR(8),
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS prediction_logs (
  prediction_id VARCHAR(36) PRIMARY KEY,
  record_id VARCHAR(36) NOT NULL REFERENCES student_records(record_id),
  evaluated_by VARCHAR(36) NOT NULL REFERENCES users(user_id),
  predicted_score REAL NOT NULL,
  risk_tier VARCHAR(24) NOT NULL,
  diagnostic_flags_json TEXT NOT NULL,
  model_version VARCHAR(32) NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS model_registry (
  model_id VARCHAR(36) PRIMARY KEY,
  algorithm_name VARCHAR(64) NOT NULL,
  version_tag VARCHAR(48) UNIQUE NOT NULL,
  mae_score REAL NOT NULL,
  rmse_score REAL NOT NULL,
  r2_score REAL NOT NULL,
  artifact_path VARCHAR(255) NOT NULL,
  is_active BOOLEAN NOT NULL DEFAULT FALSE,
  trained_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_pred_tier_created ON prediction_logs (risk_tier, created_at);
