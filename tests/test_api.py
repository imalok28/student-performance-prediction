import os
import sys
import pytest
from fastapi.testclient import TestClient

# Adjust path to import from src
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from api import app

client = TestClient(app)

def test_predict_grade_endpoint():
    payload = {
        "attendance_percentage": 92.5,
        "assignment_scores": 88.0,
        "quiz_scores": 85.0,
        "midterm_score": 80.0,
        "study_hours_per_week": 15.5,
        "participation_score": 90.0,
        "previous_gpa": 3.4,
        "parental_education_level": "Bachelor",
        "extracurricular_activities": "Yes"
    }
    
    response = client.post("/predict-grade", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert "predicted_final_grade" in data
    assert isinstance(data["predicted_final_grade"], float)
    assert 0.0 <= data["predicted_final_grade"] <= 100.0

def test_risk_assessment_endpoint():
    # Test with partial features
    payload = {
        "student_id": "STU_TEST_01",
        "name": "Test Student",
        "attendance_percentage": 62.0,
        "study_hours_per_week": 3.0,
        "midterm_score": 45.0
        # Other scores missing (to test preprocessor imputation)
    }
    
    response = client.post("/risk-assessment", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["student_id"] == "STU_TEST_01"
    assert data["name"] == "Test Student"
    assert "predicted_grade" in data
    assert "predicted_category" in data
    assert "risk_level" in data
    assert "explanation" in data
    
    # Low study hours + low attendance + poor midterm must trigger risk flags
    assert data["risk_level"] in ["High", "Medium"]
    assert "attendance" in data["explanation"].lower() or "study" in data["explanation"].lower()

def test_get_at_risk_students_endpoint():
    response = client.get("/students/at-risk")
    assert response.status_code == 200
    
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        first = data[0]
        assert "student_id" in first
        assert "name" in first
        assert "risk_level" in first
