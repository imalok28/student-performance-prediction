#!/usr/bin/env python3
import os
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
)
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb

from preprocessing import StudentPreprocessor, save_preprocessor

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

def load_data():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV data file not found at {CSV_PATH}. Make sure to generate data first.")
    return pd.read_csv(CSV_PATH)

def train_regression(X_train, X_test, y_train, y_test):
    logger.info("Training Regression Models...")
    
    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    
    # 2. Random Forest Regressor
    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_reg.fit(X_train, y_train)
    y_pred_rf = rf_reg.predict(X_test)
    
    # 3. XGBoost Regressor
    xgb_reg = xgb.XGBRegressor(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42, n_jobs=-1)
    xgb_reg.fit(X_train, y_train)
    y_pred_xgb = xgb_reg.predict(X_test)
    
    # Evaluate
    results = {}
    for name, model, y_pred in [("Linear Regression", lr, y_pred_lr), 
                                ("Random Forest Regressor", rf_reg, y_pred_rf), 
                                ("XGBoost Regressor", xgb_reg, y_pred_xgb)]:
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        results[name] = {
            "model": model,
            "rmse": rmse,
            "r2": r2,
            "mae": mae
        }
        logger.info(f"{name} -> RMSE: {rmse:.4f}, R2: {r2:.4f}, MAE: {mae:.4f}")
        
    # Choose best model (lowest RMSE)
    best_name = min(results, key=lambda k: results[k]["rmse"])
    logger.info(f"Best Regression Model: {best_name}")
    return results, best_name

def train_classification(X_train, X_test, y_train, y_test, class_names):
    logger.info("Training Classification Models...")
    
    # Calculate sample weights for XGBoost to handle imbalance
    sample_weights_train = compute_sample_weight(class_weight="balanced", y=y_train)
    
    # Map classes to integers (0 to C-1) for XGBoost
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    idx_to_class = {i: name for i, name in enumerate(class_names)}
    
    y_train_idx = y_train.map(class_to_idx)
    y_test_idx = y_test.map(class_to_idx)
    
    # 1. Logistic Regression (Baseline)
    log_reg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42, n_jobs=-1)
    log_reg.fit(X_train, y_train)
    y_pred_lr = log_reg.predict(X_test)
    
    # 2. Random Forest Classifier
    rf_clf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1)
    rf_clf.fit(X_train, y_train)
    y_pred_rf = rf_clf.predict(X_test)
    
    # 3. XGBoost Classifier
    xgb_clf = xgb.XGBClassifier(
        n_estimators=100, 
        learning_rate=0.08, 
        max_depth=5, 
        objective="multi:softprob", 
        random_state=42,
        n_jobs=-1
    )
    xgb_clf.fit(X_train, y_train_idx, sample_weight=sample_weights_train)
    y_pred_xgb_idx = xgb_clf.predict(X_test)
    y_pred_xgb = pd.Series(y_pred_xgb_idx).map(idx_to_class).values
    
    results = {}
    for name, model, y_pred in [("Logistic Regression", log_reg, y_pred_lr), 
                                ("Random Forest Classifier", rf_clf, y_pred_rf), 
                                ("XGBoost Classifier", xgb_clf, y_pred_xgb)]:
        acc = accuracy_score(y_test, y_pred)
        # Detailed metrics
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        # Extract macro metrics
        macro_prec = report["macro avg"]["precision"]
        macro_rec = report["macro avg"]["recall"]
        macro_f1 = report["macro avg"]["f1-score"]
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=class_names)
        
        results[name] = {
            "model": model,
            "accuracy": acc,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "macro_f1": macro_f1,
            "classification_report": report,
            "confusion_matrix": cm,
            "predictions": y_pred
        }
        logger.info(f"{name} -> Accuracy: {acc:.4f}, Macro Recall: {macro_rec:.4f}, Macro F1: {macro_f1:.4f}")
        
    # Since missed At-Risk/Fail is the costliest error, we select the model with the highest macro F1-score or high recall on At-Risk/Fail.
    # Let's compute average recall for "At-Risk" and "Fail" classes to make the selection.
    recall_at_risk_fail = {}
    for name in results:
        rep = results[name]["classification_report"]
        # Default recall to 0 if class not present in predictions/test
        r_at_risk = rep.get("At-Risk", {}).get("recall", 0.0)
        r_fail = rep.get("Fail", {}).get("recall", 0.0)
        mean_critical_recall = (r_at_risk + r_fail) / 2.0
        recall_at_risk_fail[name] = mean_critical_recall
        logger.info(f"{name} -> Combined Recall (At-Risk + Fail): {mean_critical_recall:.4f}")
        
    # Select best model based on combined At-Risk/Fail recall, fallback to Macro F1 if equal
    best_name = max(results, key=lambda k: (recall_at_risk_fail[k], results[k]["macro_f1"]))
    logger.info(f"Best Classification Model: {best_name}")
    
    return results, best_name

def write_evaluation_report(reg_results, best_reg_name, clf_results, best_clf_name, class_names):
    """
    Writes a detailed model performance markdown report.
    """
    report_path = os.path.join(MODELS_DIR, "evaluation_report.md")
    
    content = []
    content.append("# Model Evaluation Report")
    content.append("\nThis report details the comparison and evaluation of the models trained for student performance prediction.\n")
    
    # Regression Table
    content.append("## 1. Regression Task: Predicting Numerical Final Grade")
    content.append("| Model | RMSE | R² Score | MAE |")
    content.append("|---|---|---|---|")
    for name, res in reg_results.items():
        prefix = "**" if name == best_reg_name else ""
        suffix = "**" if name == best_reg_name else ""
        content.append(f"| {prefix}{name}{suffix} | {res['rmse']:.4f} | {res['r2']:.4f} | {res['mae']:.4f} |")
    
    content.append(f"\n**Selected Regressor**: {best_reg_name} (based on lowest RMSE)\n")
    
    # Classification Table
    content.append("## 2. Classification Task: Predicting Grade Category")
    content.append("| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | At-Risk Recall | Fail Recall |")
    content.append("|---|---|---|---|---|---|---|")
    for name, res in clf_results.items():
        prefix = "**" if name == best_clf_name else ""
        suffix = "**" if name == best_clf_name else ""
        rep = res["classification_report"]
        r_at_risk = rep.get("At-Risk", {}).get("recall", 0.0)
        r_fail = rep.get("Fail", {}).get("recall", 0.0)
        content.append(f"| {prefix}{name}{suffix} | {res['accuracy']:.4f} | {res['macro_precision']:.4f} | {res['macro_recall']:.4f} | {res['macro_f1']:.4f} | {r_at_risk:.4f} | {r_fail:.4f} |")
        
    content.append(f"\n**Selected Classifier**: {best_clf_name} (selected based on highest combined recall for critical At-Risk and Fail classes to minimize missed interventions)\n")
    
    # Detailed classification reports
    content.append("## 3. Detailed Class-wise Metrics (Best Classifier)")
    content.append("```")
    best_clf_rep = clf_results[best_clf_name]["classification_report"]
    # We reconstruct a clean textual table format
    df_rep = pd.DataFrame(best_clf_rep).transpose()
    content.append(df_rep.to_string())
    content.append("```\n")
    
    # Confusion Matrix
    content.append("### Confusion Matrix (Best Classifier)")
    content.append("Row represents actual class, column represents predicted class.\n")
    cm = clf_results[best_clf_name]["confusion_matrix"]
    
    content.append("| Actual \\ Predicted | " + " | ".join(class_names) + " |")
    content.append("|" + "---|"* (len(class_names) + 1))
    for i, actual_name in enumerate(class_names):
        row_str = f"| **{actual_name}** | " + " | ".join(str(val) for val in cm[i]) + " |"
        content.append(row_str)
        
    with open(report_path, 'w') as f:
        f.write("\n".join(content))
        
    logger.info(f"Evaluation report written to {report_path}")

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    df = load_data()
    
    # Features and targets
    X = df.drop(columns=["student_id", "name", "final_grade", "grade_category"])
    y_reg = df["final_grade"]
    y_clf = df["grade_category"]
    
    # Stratified split for classification to maintain class proportions
    X_train_raw, X_test_raw, y_train_reg, y_test_reg, y_train_clf, y_test_clf = train_test_split(
        X, y_reg, y_clf, test_size=0.20, random_state=42, stratify=y_clf
    )
    
    # 1. Fit Preprocessor on Training Data
    preprocessor = StudentPreprocessor()
    preprocessor.fit(X_train_raw)
    
    # Save preprocessor
    save_preprocessor(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
    
    # Transform
    X_train = preprocessor.transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    # Train Regression Models
    reg_results, best_reg_name = train_regression(X_train, X_test, y_train_reg, y_test_reg)
    best_regressor = reg_results[best_reg_name]["model"]
    joblib.dump(best_regressor, os.path.join(MODELS_DIR, "best_regressor.joblib"))
    logger.info(f"Saved best regressor to {MODELS_DIR}/best_regressor.joblib")
    
    # Train Classification Models
    class_names = ["Excellent", "Good", "Average", "At-Risk", "Fail"]
    # Filter classes that actually exist in target variable
    class_names = [c for c in class_names if c in y_clf.unique()]
    
    clf_results, best_clf_name = train_classification(X_train, X_test, y_train_clf, y_test_clf, class_names)
    best_classifier = clf_results[best_clf_name]["model"]
    joblib.dump(best_classifier, os.path.join(MODELS_DIR, "best_classifier.joblib"))
    logger.info(f"Saved best classifier to {MODELS_DIR}/best_classifier.joblib")
    
    # Write evaluation report
    write_evaluation_report(reg_results, best_reg_name, clf_results, best_clf_name, class_names)
    
if __name__ == "__main__":
    main()
