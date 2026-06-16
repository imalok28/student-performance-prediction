import pytest
import pandas as pd
import numpy as np
from src.preprocessing import StudentPreprocessor, PARENT_EDU_MAP

def test_categorical_encoding():
    # Setup test dataframe
    df = pd.DataFrame({
        "attendance_percentage": [80.0, 90.0],
        "assignment_scores": [85.0, 75.0],
        "quiz_scores": [80.0, 70.0],
        "midterm_score": [85.0, 75.0],
        "study_hours_per_week": [12.0, 15.0],
        "participation_score": [80.0, 85.0],
        "previous_gpa": [3.2, 3.5],
        "extracurricular_activities": ["Yes", "No"],
        "parental_education_level": ["High School", "PhD"]
    })
    
    preprocessor = StudentPreprocessor()
    preprocessor.fit(df)
    transformed = preprocessor.transform(df)
    
    # Check categorical encoding
    assert transformed.loc[0, "extracurricular_activities"] == 1
    assert transformed.loc[1, "extracurricular_activities"] == 0
    assert transformed.loc[0, "parental_education_level"] == PARENT_EDU_MAP["High School"]
    assert transformed.loc[1, "parental_education_level"] == PARENT_EDU_MAP["PhD"]

def test_imputation():
    # Dataframe with missing values
    df_missing = pd.DataFrame({
        "attendance_percentage": [np.nan],
        "assignment_scores": [np.nan],
        "quiz_scores": [np.nan],
        "midterm_score": [np.nan],
        "study_hours_per_week": [np.nan],
        "participation_score": [np.nan],
        "previous_gpa": [np.nan],
        "extracurricular_activities": [np.nan],
        "parental_education_level": [np.nan]
    })
    
    preprocessor = StudentPreprocessor()
    preprocessor.fit(df_missing)
    transformed = preprocessor.transform(df_missing)
    
    # Ensure no NaN exists in the transformed features
    assert not transformed.isna().any().any()
    # Check default parent education mapping (2 for Bachelor)
    assert transformed.loc[0, "parental_education_level"] == 2
    # Check default extracurricular (0 for No)
    assert transformed.loc[0, "extracurricular_activities"] == 0

def test_engineered_features():
    df = pd.DataFrame({
        "attendance_percentage": [80.0],
        "assignment_scores": [90.0],
        "quiz_scores": [80.0],
        "midterm_score": [60.0],
        "study_hours_per_week": [10.0],
        "participation_score": [80.0],
        "previous_gpa": [3.0],
        "extracurricular_activities": ["Yes"],
        "parental_education_level": ["Bachelor"]
    })
    
    preprocessor = StudentPreprocessor()
    preprocessor.fit(df)
    
    # Verify exact feature engineering logic before scaling (use raw_df internals)
    raw_df = df.copy()
    raw_df = preprocessor._encode_categorical(raw_df)
    raw_df = preprocessor._engineer_features(raw_df)
    
    # Check formulas
    # study_efficiency = 10 * 80 / 100 = 8.0
    assert raw_df.loc[0, "study_efficiency"] == 8.0
    
    # assignment_to_exam_ratio = 90 / (60 + 1) = 90 / 61 = 1.4754
    assert pytest.approx(raw_df.loc[0, "assignment_to_exam_ratio"], rel=1e-4) == 90.0 / 61.0
    
    # weighted_performance_index = 0.3*90 + 0.2*80 + 0.3*60 + 0.2*80 = 27 + 16 + 18 + 16 = 77.0
    assert raw_df.loc[0, "weighted_performance_index"] == 77.0
