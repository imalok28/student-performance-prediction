import os
import logging
import joblib
import pandas as pd
import numpy as np

# Setup logging
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

class EarlyWarningSystem:
    def __init__(self):
        self.preprocessor_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
        self.regressor_path = os.path.join(MODELS_DIR, "best_regressor.joblib")
        self.classifier_path = os.path.join(MODELS_DIR, "best_classifier.joblib")
        
        self.preprocessor = None
        self.regressor = None
        self.classifier = None
        self.loaded = False
        
    def load_models(self):
        """
        Loads preprocessor and model binaries from disk.
        """
        if self.loaded:
            return
            
        try:
            if not all(os.path.exists(p) for p in [self.preprocessor_path, self.regressor_path, self.classifier_path]):
                raise FileNotFoundError("One or more model binaries are missing. Run model training first.")
                
            self.preprocessor = joblib.load(self.preprocessor_path)
            self.regressor = joblib.load(self.regressor_path)
            self.classifier = joblib.load(self.classifier_path)
            self.loaded = True
            logger.info("Early Warning System models loaded successfully.")
        except Exception as e:
            logger.error(f"Error loading models in Early Warning System: {e}", exc_info=True)
            raise e

    def assess_student_risk(self, student_data: dict) -> dict:
        """
        Predicts final grade, classifies risk category, and determines key risk factors.
        student_data: Dictionary containing student features. Can contain partial fields.
        """
        self.load_models()
        
        # Convert dictionary to DataFrame
        # If student_id/name are not provided, we fill with placeholders
        input_data = student_data.copy()
        if "student_id" not in input_data:
            input_data["student_id"] = "TEMP_ID"
        if "name" not in input_data:
            input_data["name"] = "Temp Name"
            
        df = pd.DataFrame([input_data])
        
        # Keep copy of raw numeric values for risk explanation rules before scaling
        raw_values = {
            "attendance_percentage": input_data.get("attendance_percentage"),
            "assignment_scores": input_data.get("assignment_scores"),
            "quiz_scores": input_data.get("quiz_scores"),
            "midterm_score": input_data.get("midterm_score"),
            "study_hours_per_week": input_data.get("study_hours_per_week"),
            "participation_score": input_data.get("participation_score"),
            "previous_gpa": input_data.get("previous_gpa")
        }
        
        # Apply defaults for missing values in raw values to check them fairly
        defaults = {
            "attendance_percentage": 85.0,
            "assignment_scores": 70.0,
            "quiz_scores": 70.0,
            "midterm_score": 70.0,
            "study_hours_per_week": 10.0,
            "participation_score": 70.0,
            "previous_gpa": 3.0
        }
        for k, v in raw_values.items():
            if v is None:
                raw_values[k] = defaults[k]
            elif isinstance(v, (int, float)) and np.isnan(v):
                raw_values[k] = defaults[k]
        
        # Preprocess features
        X_trans = self.preprocessor.transform(df)
        
        # Predict numeric grade
        pred_grade = float(self.regressor.predict(X_trans)[0])
        pred_grade = min(100.0, max(0.0, pred_grade))
        
        # Predict grade category
        # If classifier is XGBoost, it returns indices so we map back to labels
        # Let's inspect model type
        if hasattr(self.classifier, "classes_"):
            # scikit-learn classifier
            pred_category = str(self.classifier.predict(X_trans)[0])
        else:
            # XGBoost classifier
            pred_idx = self.classifier.predict(X_trans)[0]
            # Map back
            class_names = ["Excellent", "Good", "Average", "At-Risk", "Fail"]
            # To handle cases where some classes were missing in training
            # (We use the class map from the preprocessor/train script)
            pred_category = class_names[pred_idx] if pred_idx < len(class_names) else "Average"

        # Determine risk level
        # High Risk: Predicted category Fail or At-Risk, or predicted grade < 60
        # Medium Risk: Predicted category Average, or predicted grade 60-70
        # Low Risk: Predicted category Good or Excellent, or predicted grade >= 70
        if pred_category in ["Fail", "At-Risk"] or pred_grade < 60.0:
            risk_level = "High"
        elif pred_category == "Average" or (60.0 <= pred_grade < 70.0):
            risk_level = "Medium"
        else:
            risk_level = "Low"
            
        # Determine Contributing Risk Factors (Top 2-3 factors)
        # We check features that fall below key benchmark thresholds.
        # Thresholds derived from data generator logic and feature importance
        factors = []
        
        # 1. Attendance (highly critical)
        att = raw_values["attendance_percentage"]
        if att < 75.0:
            factors.append((f"Low attendance ({att:.1f}%)", 3))
        elif att < 85.0:
            factors.append((f"Sub-optimal attendance ({att:.1f}%)", 1))
            
        # 2. Study hours (highly critical)
        hrs = raw_values["study_hours_per_week"]
        if hrs < 6.0:
            factors.append((f"Low study hours ({hrs:.1f} hrs/week)", 3))
        elif hrs < 10.0:
            factors.append((f"Sub-optimal study hours ({hrs:.1f} hrs/week)", 1))
            
        # 3. Midterm performance (extremely high weight)
        mid = raw_values["midterm_score"]
        if mid < 55.0:
            factors.append((f"Poor midterm performance ({mid:.1f}%)", 3))
        elif mid < 70.0:
            factors.append((f"Below-average midterm score ({mid:.1f}%)", 1))
            
        # 4. Assignment scores
        ass = raw_values["assignment_scores"]
        if ass < 55.0:
            factors.append((f"Low assignment scores ({ass:.1f}%)", 2))
        elif ass < 70.0:
            factors.append((f"Below-average assignment scores ({ass:.1f}%)", 1))
            
        # 5. Quiz scores
        quiz = raw_values["quiz_scores"]
        if quiz < 55.0:
            factors.append((f"Low quiz scores ({quiz:.1f}%)", 2))
            
        # 6. Participation
        part = raw_values["participation_score"]
        if part < 50.0:
            factors.append((f"Low classroom participation ({part:.1f}%)", 1.5))
            
        # 7. Previous GPA
        gpa = raw_values["previous_gpa"]
        if gpa < 2.2:
            factors.append((f"Low historical GPA ({gpa:.2f})", 1))

        # Sort factors by severity score (descending)
        factors.sort(key=lambda x: x[1], reverse=True)
        top_factors = [f[0] for f in factors[:3]]
        
        # If no risk factors are triggered but the model predicts medium/high risk
        if not top_factors:
            if risk_level == "High":
                top_factors = ["Overall low performance across multiple indicators"]
            elif risk_level == "Medium":
                top_factors = ["Slight performance decline in current coursework"]
            else:
                top_factors = ["No major risk factors detected"]
                
        explanation = ", ".join(top_factors)
        
        return {
            "student_id": input_data["student_id"],
            "name": input_data["name"],
            "predicted_grade": round(pred_grade, 1),
            "predicted_category": pred_category,
            "risk_level": risk_level,
            "explanation": explanation
        }

# Global singleton instance for easy imports
ews = EarlyWarningSystem()
