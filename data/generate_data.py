#!/usr/bin/env python3
import os
import random
import logging
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants for data generation
NUM_STUDENTS = 1200
SEED = 42

# Sample names to combine
FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", 
    "William", "Elizabeth", "David", "Barbara", "Richard", "Susan", "Joseph", "Jessica", 
    "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Nancy", "Daniel", "Lisa", 
    "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra", "Donald", "Ashley", 
    "Steven", "Kimberly", "Paul", "Emily", "Andrew", "Donna", "Joshua", "Michelle"
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", 
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", 
    "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", 
    "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson", "Walker", 
    "Young", "Allen", "King", "Wright", "Scott", "Torres", "Nguyen", "Hill", "Flores"
]

PARENTAL_EDUCATION_OPTIONS = ["High School", "Associate", "Bachelor", "Master", "PhD"]

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

def generate_synthetic_data(num_records=NUM_STUDENTS) -> pd.DataFrame:
    """
    Generates a realistic synthetic student dataset with correlations and noise.
    """
    logger.info(f"Generating {num_records} synthetic student records...")
    
    student_ids = [f"STU{i:04d}" for i in range(1, num_records + 1)]
    
    # Generate random unique-ish names
    names = []
    for _ in range(num_records):
        first = random.choice(FIRST_NAMES)
        last = random.choice(LAST_NAMES)
        names.append(f"{first} {last}")
    
    # Latent variables for correlation
    # We create a latent 'ability/engagement' factor for each student (between 0 and 1)
    ability = np.random.uniform(0.0, 1.0, size=num_records)
    
    # Attendance percentage (45% to 100%)
    # Correlated with ability
    attendance = 45 + 55 * (0.5 * ability + 0.5 * np.random.beta(5, 2, size=num_records))
    attendance = np.clip(attendance, 45.0, 100.0)
    
    # Study hours per week (1 to 25)
    # Correlated with ability and attendance
    study_hours = 1 + 24 * (0.5 * ability + 0.3 * (attendance / 100.0) + 0.2 * np.random.uniform(0, 1, num_records))
    study_hours = np.clip(study_hours, 1.0, 25.0)
    
    # Previous GPA (1.5 to 4.0)
    # Correlated with ability
    previous_gpa = 1.5 + 2.5 * (0.7 * ability + 0.3 * np.random.uniform(0, 1, num_records))
    previous_gpa = np.clip(previous_gpa, 1.5, 4.0)
    
    # Parental education level
    # Higher education level slightly correlates with ability/resources (correlation bias)
    parental_edu_idx = []
    for ab in ability:
        p = [0.3, 0.3, 0.2, 0.15, 0.05]  # baseline probabilities
        if ab > 0.8:
            p = [0.05, 0.1, 0.3, 0.35, 0.2]
        elif ab > 0.5:
            p = [0.15, 0.25, 0.35, 0.2, 0.05]
        elif ab < 0.2:
            p = [0.6, 0.25, 0.1, 0.04, 0.01]
        
        p = np.array(p) / sum(p)
        parental_edu_idx.append(np.random.choice(PARENTAL_EDUCATION_OPTIONS, p=p))
        
    # Extracurricular activities (Yes/No)
    # Weak correlation with ability/engagement
    extracurricular = []
    for ab in ability:
        prob = 0.25 + 0.5 * ab
        extracurricular.append("Yes" if random.random() < prob else "No")
        
    # Intermediate academic components
    # Assignment scores (20 to 100) - highly correlated with study hours and ability
    assignment_scores = 20 + 80 * (0.45 * ability + 0.35 * (study_hours / 25.0) + 0.2 * np.random.uniform(0, 1, num_records))
    assignment_scores = np.clip(assignment_scores, 20.0, 100.0)
    
    # Quiz scores (20 to 100) - correlated with assignments and ability
    quiz_scores = 20 + 80 * (0.35 * ability + 0.45 * (assignment_scores / 100.0) + 0.2 * np.random.uniform(0, 1, num_records))
    quiz_scores = np.clip(quiz_scores, 20.0, 100.0)
    
    # Midterm score (20 to 100) - correlated with quiz, assignment, ability
    midterm_score = 20 + 80 * (0.4 * ability + 0.2 * (study_hours / 25.0) + 0.3 * (quiz_scores / 100.0) + 0.1 * np.random.uniform(0, 1, num_records))
    midterm_score = np.clip(midterm_score, 20.0, 100.0)
    
    # Participation score (20 to 100) - correlated with attendance and extracurriculars
    participation_score = []
    for i in range(num_records):
        extra_bonus = 8.0 if extracurricular[i] == "Yes" else 0.0
        p_score = 20 + 72 * (0.55 * ability[i] + 0.25 * (attendance[i] / 100.0) + 0.2 * random.random()) + extra_bonus
        participation_score.append(min(100.0, max(20.0, p_score)))
    participation_score = np.array(participation_score)
    
    # Calculate final grade (0-100) with weighted sum + noise
    # Weight formula:
    # 0.25 * midterm + 0.25 * assignments + 0.15 * quiz + 0.10 * participation + 0.10 * attendance + 0.10 * (study_hours * 4) + 0.05 * (previous_gpa * 25) + noise
    noise = np.random.normal(0, 3.0, size=num_records)
    
    final_grade = (
        0.25 * midterm_score +
        0.25 * assignment_scores +
        0.15 * quiz_scores +
        0.10 * participation_score +
        0.10 * attendance +
        0.10 * (study_hours * 4.0) +
        0.05 * (previous_gpa * 25.0) +
        noise
    )
    final_grade = np.clip(final_grade, 0.0, 100.0)
    
    # Map final grade to category
    # Excellent: >= 90
    # Good: 78 to 90
    # Average: 60 to 78
    # At-Risk: 45 to 60
    # Fail: < 45
    grade_categories = []
    for grade in final_grade:
        if grade >= 90.0:
            grade_categories.append("Excellent")
        elif grade >= 78.0:
            grade_categories.append("Good")
        elif grade >= 60.0:
            grade_categories.append("Average")
        elif grade >= 45.0:
            grade_categories.append("At-Risk")
        else:
            grade_categories.append("Fail")
            
    # Round metrics to realistic decimals
    df = pd.DataFrame({
        "student_id": student_ids,
        "name": names,
        "attendance_percentage": np.round(attendance, 1),
        "assignment_scores": np.round(assignment_scores, 1),
        "quiz_scores": np.round(quiz_scores, 1),
        "midterm_score": np.round(midterm_score, 1),
        "study_hours_per_week": np.round(study_hours, 1),
        "participation_score": np.round(participation_score, 1),
        "previous_gpa": np.round(previous_gpa, 2),
        "extracurricular_activities": extracurricular,
        "parental_education_level": parental_edu_idx,
        "final_grade": np.round(final_grade, 1),
        "grade_category": grade_categories
    })
    
    return df

def main():
    set_seed()
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    
    df = generate_synthetic_data()
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "student_data.csv")
    df.to_csv(csv_path, index=False)
    
    logger.info(f"Synthetic dataset saved to {csv_path}")
    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Grade category value counts:\n{df['grade_category'].value_counts()}")

if __name__ == "__main__":
    main()
