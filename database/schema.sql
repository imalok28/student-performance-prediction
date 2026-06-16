-- Schema for Student Performance Prediction System

-- Table: students
CREATE TABLE IF NOT EXISTS students (
    student_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    attendance_percentage REAL NOT NULL,
    assignment_scores REAL NOT NULL,
    quiz_scores REAL NOT NULL,
    midterm_score REAL NOT NULL,
    study_hours_per_week REAL NOT NULL,
    participation_score REAL NOT NULL,
    previous_gpa REAL NOT NULL,
    extracurricular_activities TEXT NOT NULL,
    parental_education_level TEXT NOT NULL,
    final_grade REAL,
    grade_category TEXT,
    -- Predicted/Risk Assessment Fields (filled by Early Warning System / batch inference)
    predicted_grade REAL,
    predicted_category TEXT,
    risk_level TEXT,
    risk_factors TEXT
);

-- Index for querying at-risk students quickly
CREATE INDEX IF NOT EXISTS idx_students_risk_level ON students(risk_level);
CREATE INDEX IF NOT EXISTS idx_students_predicted_category ON students(predicted_category);
