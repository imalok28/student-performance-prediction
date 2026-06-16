import os
import logging
from typing import Optional, List
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
import uvicorn

from utils import get_db, query_at_risk_students, update_student_predictions, query_all_students
from early_warning import ews

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("student_api")

app = FastAPI(
    title="Student Performance Prediction API",
    description="API for predicting student grades and assessing academic risk levels.",
    version="1.0.0"
)

# Enable CORS for Streamlit dashboard compatibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas
class StudentFeatures(BaseModel):
    attendance_percentage: float = Field(..., ge=0.0, le=100.0, description="Attendance percentage (0-100)")
    assignment_scores: float = Field(..., ge=0.0, le=100.0, description="Average assignment score (0-100)")
    quiz_scores: float = Field(..., ge=0.0, le=100.0, description="Average quiz score (0-100)")
    midterm_score: float = Field(..., ge=0.0, le=100.0, description="Midterm exam score (0-100)")
    study_hours_per_week: float = Field(..., ge=0.0, le=168.0, description="Weekly study hours")
    participation_score: float = Field(..., ge=0.0, le=100.0, description="Class participation score (0-100)")
    previous_gpa: float = Field(..., ge=0.0, le=4.0, description="Previous GPA (0-4.0)")
    parental_education_level: str = Field(..., description="Parental education category")
    extracurricular_activities: str = Field(..., description="Extracurricular participation ('Yes' or 'No')")

class PartialStudentFeatures(BaseModel):
    student_id: Optional[str] = Field(None, description="Optional unique student ID")
    name: Optional[str] = Field(None, description="Optional student name")
    attendance_percentage: Optional[float] = Field(None, ge=0.0, le=100.0)
    assignment_scores: Optional[float] = Field(None, ge=0.0, le=100.0)
    quiz_scores: Optional[float] = Field(None, ge=0.0, le=100.0)
    midterm_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    study_hours_per_week: Optional[float] = Field(None, ge=0.0, le=168.0)
    participation_score: Optional[float] = Field(None, ge=0.0, le=100.0)
    previous_gpa: Optional[float] = Field(None, ge=0.0, le=4.0)
    parental_education_level: Optional[str] = Field(None)
    extracurricular_activities: Optional[str] = Field(None)

class PredictionResponse(BaseModel):
    predicted_final_grade: float

class RiskAssessmentResponse(BaseModel):
    student_id: str
    name: str
    predicted_grade: float
    predicted_category: str
    risk_level: str
    explanation: str

class StudentRecord(BaseModel):
    student_id: str
    name: str
    attendance_percentage: float
    assignment_scores: float
    quiz_scores: float
    midterm_score: float
    study_hours_per_week: float
    participation_score: float
    previous_gpa: float
    extracurricular_activities: str
    parental_education_level: str
    final_grade: Optional[float] = None
    grade_category: Optional[str] = None
    predicted_grade: Optional[float] = None
    predicted_category: Optional[str] = None
    risk_level: Optional[str] = None
    risk_factors: Optional[str] = None


@app.on_event("startup")
def startup_event():
    """
    On startup, load the ML models and pre-populate database prediction fields.
    """
    logger.info("Initializing Early Warning System models...")
    ews.load_models()
    
    # Pre-populate database with predictions for all existing records
    # This ensures GET /students/at-risk works out-of-the-box
    db = next(get_db())
    try:
        students = query_all_students(db)
        logger.info(f"Pre-populating predictions in database for {len(students)} students...")
        
        updated_count = 0
        for student in students:
            # Check if predictions are already done. If not, generate them.
            if not student.get("risk_level"):
                assessment = ews.assess_student_risk(student)
                update_student_predictions(
                    db=db,
                    student_id=student["student_id"],
                    pred_grade=assessment["predicted_grade"],
                    pred_cat=assessment["predicted_category"],
                    risk_lvl=assessment["risk_level"],
                    factors=assessment["explanation"]
                )
                updated_count += 1
                
        logger.info(f"Database pre-population completed. Updated {updated_count} student records.")
    except Exception as e:
        logger.error(f"Error during startup database pre-population: {e}")
    finally:
        db.close()


@app.post("/predict-grade", response_model=PredictionResponse)
def predict_grade(features: StudentFeatures):
    """
    Predicts the numeric final grade of a student based on their complete features.
    """
    try:
        # Convert Pydantic features to dictionary for assessment
        data_dict = features.dict()
        assessment = ews.assess_student_risk(data_dict)
        return PredictionResponse(predicted_final_grade=assessment["predicted_grade"])
    except Exception as e:
        logger.error(f"Error in /predict-grade endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/risk-assessment", response_model=RiskAssessmentResponse)
def risk_assessment(features: PartialStudentFeatures, db: Session = Depends(get_db)):
    """
    Assesses student risk level based on partial (mid-semester) student features.
    Saves predictions to database if student_id exists.
    """
    try:
        # Extract features and filter out None values to let the preprocessor impute them
        data_dict = {k: v for k, v in features.dict().items() if v is not None}
        
        # Perform assessment
        assessment = ews.assess_student_risk(data_dict)
        
        # If student exists in the database, persist these predictions
        student_id = assessment["student_id"]
        if student_id and student_id != "TEMP_ID":
            # Verify if student exists in database first
            from sqlalchemy import text
            exists = db.execute(
                text("SELECT 1 FROM students WHERE student_id = :sid"), 
                {"sid": student_id}
            ).scalar()
            
            if exists:
                update_student_predictions(
                    db=db,
                    student_id=student_id,
                    pred_grade=assessment["predicted_grade"],
                    pred_cat=assessment["predicted_category"],
                    risk_lvl=assessment["risk_level"],
                    factors=assessment["explanation"]
                )
                logger.info(f"Saved risk assessment updates to database for student {student_id}")
                
        return RiskAssessmentResponse(**assessment)
    except Exception as e:
        logger.error(f"Error in /risk-assessment endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Risk assessment failed: {str(e)}")


@app.get("/students/at-risk", response_model=List[StudentRecord])
def get_at_risk_students(db: Session = Depends(get_db)):
    """
    Retrieves a list of all currently at-risk or failed students from the database.
    """
    try:
        at_risk_students = query_at_risk_students(db)
        logger.info(f"Retrieved {len(at_risk_students)} at-risk students from database.")
        return [StudentRecord(**s) for s in at_risk_students]
    except Exception as e:
        logger.error(f"Error in /students/at-risk endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to fetch at-risk students: {str(e)}")


if __name__ == "__main__":
    # Run FastAPI server
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
