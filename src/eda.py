#!/usr/bin/env python3
import os
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from preprocessing import StudentPreprocessor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "data", "plots")

def generate_eda_visualizations():
    """
    Performs EDA on the student performance dataset and saves charts.
    """
    logger.info("Starting Exploratory Data Analysis...")
    if not os.path.exists(CSV_PATH):
        logger.error(f"Data CSV not found at {CSV_PATH}. Generate data first.")
        return
        
    os.makedirs(PLOTS_DIR, exist_ok=True)
    
    # Load raw data
    df = pd.read_csv(CSV_PATH)
    
    # Set plot styles
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = [10, 6]
    plt.rcParams['font.size'] = 11
    
    # 1. Distribution of Grade Categories
    logger.info("Generating grade category distribution plot...")
    plt.figure()
    # Ordered category list
    order = ["Excellent", "Good", "Average", "At-Risk", "Fail"]
    available_order = [cat for cat in order if cat in df["grade_category"].unique()]
    
    palette = {
        "Excellent": "#2a9d8f",
        "Good": "#e9c46a",
        "Average": "#f4a261",
        "At-Risk": "#e76f51",
        "Fail": "#d62828"
    }
    
    sns.countplot(data=df, x="grade_category", order=available_order, palette=palette)
    plt.title("Distribution of Student Grade Categories", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Grade Category")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "grade_category_distribution.png"), dpi=150)
    plt.close()
    
    # 2. Correlation Matrix
    logger.info("Generating correlation matrix heatmap...")
    # Map categoricals to numeric for correlation
    temp_df = df.copy()
    temp_df["extracurricular_activities"] = temp_df["extracurricular_activities"].map({"Yes": 1, "No": 0})
    parent_edu_map = {"High School": 0, "Associate": 1, "Bachelor": 2, "Master": 3, "PhD": 4}
    temp_df["parental_education_level"] = temp_df["parental_education_level"].map(parent_edu_map)
    
    numeric_cols = temp_df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude dummy IDs or targets if they are non-numeric
    if "student_id" in numeric_cols:
        numeric_cols.remove("student_id")
        
    corr = temp_df[numeric_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, square=True, linewidths=0.5)
    plt.title("Correlation Matrix of Student Features", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_matrix.png"), dpi=150)
    plt.close()
    
    # 3. Study Hours vs Final Grade Scatter Plot
    logger.info("Generating Study Hours vs Final Grade plot...")
    plt.figure()
    sns.regplot(data=df, x="study_hours_per_week", y="final_grade", 
                scatter_kws={"alpha":0.6, "color":"#1f77b4"}, 
                line_kws={"color":"#ff7f0e", "linewidth":2})
    plt.title("Study Hours per Week vs. Final Grade", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Study Hours per Week")
    plt.ylabel("Final Grade (0-100)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "study_hours_vs_grade.png"), dpi=150)
    plt.close()
    
    # 4. Attendance vs Final Grade Scatter Plot
    logger.info("Generating Attendance vs Final Grade plot...")
    plt.figure()
    sns.regplot(data=df, x="attendance_percentage", y="final_grade", 
                scatter_kws={"alpha":0.6, "color":"#2ca02c"}, 
                line_kws={"color":"#d62728", "linewidth":2})
    plt.title("Attendance Percentage vs. Final Grade", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Final Grade (0-100)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "attendance_vs_grade.png"), dpi=150)
    plt.close()
    
    # 5. Feature Importance Preview
    logger.info("Generating feature importance preview...")
    # Setup preprocessor
    preprocessor = StudentPreprocessor()
    X = df.drop(columns=["student_id", "name", "final_grade", "grade_category"])
    y = df["final_grade"]
    
    # Preprocess
    preprocessor.fit(X)
    X_trans = preprocessor.transform(X)
    
    # Fit Random Forest to get initial importances
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_trans, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    features = X_trans.columns
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices], y=[features[i] for i in indices], palette="viridis")
    plt.title("Feature Importance Preview (Random Forest Regressor)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Relative Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importances.png"), dpi=150)
    plt.close()
    
    logger.info(f"EDA completed successfully. All plots saved to {PLOTS_DIR}/")

if __name__ == "__main__":
    generate_eda_visualizations()
