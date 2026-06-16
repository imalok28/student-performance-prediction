import os
import logging
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

# Setup base logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("student_prediction")

# Database setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "database", "students.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db():
    """
    Dependency helper to yield database session.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def query_all_students(db):
    """
    Fetches all student records from the database.
    """
    try:
        result = db.execute(text("SELECT * FROM students"))
        # Convert row objects to list of dicts
        keys = result.keys()
        students = [dict(zip(keys, row)) for row in result.fetchall()]
        return students
    except Exception as e:
        logger.error(f"Error querying all students: {e}", exc_info=True)
        return []

def query_at_risk_students(db):
    """
    Fetches only students flagged as High risk or categorized as At-Risk or Fail.
    """
    try:
        query = text("""
            SELECT * FROM students 
            WHERE risk_level = 'High' 
               OR predicted_category IN ('At-Risk', 'Fail')
               OR grade_category IN ('At-Risk', 'Fail')
        """)
        result = db.execute(query)
        keys = result.keys()
        students = [dict(zip(keys, row)) for row in result.fetchall()]
        return students
    except Exception as e:
        logger.error(f"Error querying at-risk students: {e}", exc_info=True)
        return []

def update_student_predictions(db, student_id: str, pred_grade: float, pred_cat: str, risk_lvl: str, factors: str):
    """
    Updates a student's prediction results in the database.
    """
    try:
        query = text("""
            UPDATE students 
            SET predicted_grade = :pred_grade, 
                predicted_category = :pred_cat, 
                risk_level = :risk_lvl, 
                risk_factors = :factors
            WHERE student_id = :student_id
        """)
        db.execute(query, {
            "pred_grade": pred_grade,
            "pred_cat": pred_cat,
            "risk_lvl": risk_lvl,
            "factors": factors,
            "student_id": student_id
        })
        db.commit()
        return True
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating predictions for student {student_id}: {e}", exc_info=True)
        return False
