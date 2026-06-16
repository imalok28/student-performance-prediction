import os
import joblib
import logging
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Parent education mapping (ordinal)
PARENT_EDU_MAP = {
    "High School": 0,
    "Associate": 1,
    "Bachelor": 2,
    "Master": 3,
    "PhD": 4
}

class StudentPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_features=None):
        self.numeric_features = numeric_features or [
            "attendance_percentage",
            "assignment_scores",
            "quiz_scores",
            "midterm_score",
            "study_hours_per_week",
            "participation_score",
            "previous_gpa"
        ]
        self.scaler = StandardScaler()
        self.fitted = False
        
        # Training metrics for feature engineering references
        self.mean_attendance = 85.0
        self.engineered_features = [
            "attendance_trend",
            "assignment_to_exam_ratio",
            "weighted_performance_index",
            "study_efficiency"
        ]
        
    def fit(self, X: pd.DataFrame, y=None):
        """
        Fit scaler and learn baseline metrics from training data.
        """
        logger.info("Fitting StudentPreprocessor...")
        X_df = X.copy()
        
        # Impute missing values first to avoid NaNs during fit calculations
        X_df = self._impute_missing_values(X_df)
        X_df = self._encode_categorical(X_df)
        
        # Capture training mean attendance for trend calculation
        if "attendance_percentage" in X_df.columns:
            self.mean_attendance = float(X_df["attendance_percentage"].mean())
            
        # Perform feature engineering to get the correct shape for scaling
        X_eng = self._engineer_features(X_df)
        
        # Scale all numeric features (including engineered ones)
        features_to_scale = self.numeric_features + self.engineered_features
        available_features = [f for f in features_to_scale if f in X_eng.columns]
        
        if available_features:
            self.scaler.fit(X_eng[available_features])
            
        self.fitted = True
        logger.info(f"Preprocessor fitted successfully. Scaled features: {available_features}")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocesses and transforms input features.
        """
        if not self.fitted:
            raise ValueError("Preprocessor has not been fitted yet. Call fit() first.")
            
        X_df = X.copy()
        
        # 1. Fill missing values (imputation)
        X_df = self._impute_missing_values(X_df)
        
        # 2. Encode categorical features
        X_df = self._encode_categorical(X_df)
        
        # 3. Engineer new features
        X_df = self._engineer_features(X_df)
        
        # 4. Scale numeric features
        features_to_scale = self.numeric_features + self.engineered_features
        available_features = [f for f in features_to_scale if f in X_df.columns]
        
        if available_features:
            scaled_values = self.scaler.transform(X_df[available_features])
            X_df[available_features] = scaled_values
            
        # Return only the model features
        model_features = [
            "parental_education_level",
            "extracurricular_activities"
        ] + available_features
        
        # Sort column list to guarantee consistent column ordering
        return X_df[model_features]

    def _impute_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Imputes missing values with reasonable defaults for robustness.
        """
        # Fill numeric missing values with defaults/medians (e.g. 75% or 0)
        numeric_defaults = {
            "attendance_percentage": 85.0,
            "assignment_scores": 70.0,
            "quiz_scores": 70.0,
            "midterm_score": 70.0,
            "study_hours_per_week": 10.0,
            "participation_score": 70.0,
            "previous_gpa": 3.0
        }
        for col, default in numeric_defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].fillna(default)
                
        # Fill categorical missing values
        if "parental_education_level" not in df.columns:
            df["parental_education_level"] = "Bachelor"
        else:
            df["parental_education_level"] = df["parental_education_level"].fillna("Bachelor")
            
        if "extracurricular_activities" not in df.columns:
            df["extracurricular_activities"] = "No"
        else:
            df["extracurricular_activities"] = df["extracurricular_activities"].fillna("No")
            
        return df

    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encodes categorical variables into numerical values.
        """
        # Ordinal encode parental education level
        if "parental_education_level" in df.columns:
            df["parental_education_level"] = df["parental_education_level"].map(
                lambda x: PARENT_EDU_MAP.get(x, 2)  # default to Bachelor (2) if unknown
            )
            
        # Binary encode extracurricular activities (Yes -> 1, No -> 0)
        if "extracurricular_activities" in df.columns:
            df["extracurricular_activities"] = df["extracurricular_activities"].map(
                lambda x: 1 if str(x).lower().strip() == "yes" else 0
            )
            
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates engineered features requested in pipeline.
        """
        # Attendance trend: difference between current student's attendance and class mean
        # (Positive values mean above average, negative means below average)
        if "attendance_percentage" in df.columns:
            df["attendance_trend"] = df["attendance_percentage"] - self.mean_attendance
        else:
            df["attendance_trend"] = 0.0
            
        # Assignment-to-exam score ratio (higher means assignments are stronger than exam)
        if "assignment_scores" in df.columns and "midterm_score" in df.columns:
            # Add 1.0 to avoid division by zero
            df["assignment_to_exam_ratio"] = df["assignment_scores"] / (df["midterm_score"] + 1.0)
        else:
            df["assignment_to_exam_ratio"] = 1.0
            
        # Weighted performance index
        if all(col in df.columns for col in ["assignment_scores", "quiz_scores", "midterm_score", "participation_score"]):
            df["weighted_performance_index"] = (
                0.3 * df["assignment_scores"] +
                0.2 * df["quiz_scores"] +
                0.3 * df["midterm_score"] +
                0.2 * df["participation_score"]
            )
        else:
            df["weighted_performance_index"] = 70.0
            
        # Study efficiency (study hours * attendance percentage / 100)
        if "study_hours_per_week" in df.columns and "attendance_percentage" in df.columns:
            df["study_efficiency"] = (df["study_hours_per_week"] * df["attendance_percentage"]) / 100.0
        else:
            df["study_efficiency"] = 10.0
            
        return df

def save_preprocessor(preprocessor, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(preprocessor, filepath)
    logger.info(f"Preprocessor saved to {filepath}")

def load_preprocessor(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Preprocessor not found at {filepath}")
    preprocessor = joblib.load(filepath)
    logger.info(f"Preprocessor loaded from {filepath}")
    return preprocessor
