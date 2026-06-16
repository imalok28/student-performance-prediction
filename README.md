# AI-Powered Student Performance Prediction System

An end-to-end, production-ready system that analyzes student attendance, assignment scores, and exam performance to predict final grades and flag at-risk students early. It features a FastAPI backend service and an interactive, visually rich Streamlit dashboard for teachers and admins.

---

## Folder Structure

```
student-performance-prediction/
├── data/
│   ├── generate_data.py          # Synthetic dataset generator
│   └── student_data.csv          # Generated CSV dataset
├── database/
│   ├── schema.sql                # SQL database schema
│   ├── db_setup.py               # SQLite database setup and CSV loader
│   └── students.db               # SQLite database file
├── src/
│   ├── preprocessing.py          # Preprocessing and feature engineering pipeline
│   ├── eda.py                    # Exploratory Data Analysis plotting script
│   ├── train_models.py           # Model training, comparison, and evaluation
│   ├── early_warning.py          # Early warning system logic & explanations
│   ├── api.py                    # FastAPI server
│   └── utils.py                  # Database and logging utility functions
├── app/
│   └── streamlit_dashboard.py    # Multi-tab Streamlit dashboard
├── models/
│   ├── preprocessor.joblib       # Serialized fit preprocessor
│   ├── best_regressor.joblib     # Serialized best regression model
│   ├── best_classifier.joblib    # Serialized best classification model
│   └── evaluation_report.md      # Model evaluation performance report
├── tests/
│   ├── test_preprocessing.py     # Unit tests for preprocessing
│   └── test_api.py               # Unit tests for API endpoints
├── requirements.txt              # Project dependencies
└── README.md                     # Documentation
```

---

## Setup & Installation

### 1. Prerequisites
- Python 3.10+
- `pip` package manager

### 2. Install Dependencies
Clone or copy the project files to your workspace and install the required libraries:
```bash
pip install -r requirements.txt
```

---

## Workflow Execution Steps

### Step 1: Generate Synthetic Dataset
Generate a realistic synthetic dataset containing 1,200 records with correlations and noise:
```bash
python3 data/generate_data.py
```
This saves the dataset to `data/student_data.csv`.

### Step 2: Initialize Database and Load Data
Create the database tables and import the CSV records into SQLite:
```bash
python3 database/db_setup.py
```
This creates the SQLite database at `database/students.db`.

### Step 3: Run Exploratory Data Analysis (EDA)
Generate analysis plots and save them as images:
```bash
PYTHONPATH=src python3 src/eda.py
```
Visualizations are saved under `data/plots/` (e.g., correlations, distributions, and feature importances).

### Step 4: Train and Save Models
Train baseline models (Linear/Logistic Regression), Random Forest, and XGBoost. The script selects the best-performing models, saves them to `models/`, and generates an evaluation report:
```bash
PYTHONPATH=src python3 src/train_models.py
```

### Step 5: Start the Backend API
Run the FastAPI server to expose endpoints for predictions:
```bash
PYTHONPATH=src python3 src/api.py
```
The API documentation is accessible at [http://localhost:8000/docs](http://localhost:8000/docs).

### Step 6: Start the Streamlit Dashboard
Launch the interactive dashboard to search students, view metrics, and upload new data:
```bash
streamlit run app/streamlit_dashboard.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

### Run Unit Tests
Run the pytest test suite to verify the preprocessing and API functionalities:
```bash
PYTHONPATH=. pytest -v tests/
```

---

## API Endpoints

- **`POST /predict-grade`**: Expects complete student features (attendance, GPA, etc.) and returns the predicted numeric final grade (0-100).
- **`POST /risk-assessment`**: Expects partial student features, imputes missing metrics, runs predictions, and returns `risk_level` (`High`, `Medium`, `Low`) and a text explanation of the top contributing risk factors. If a valid `student_id` is supplied, it automatically persists predictions in the database.
- **`GET /students/at-risk`**: Returns a list of all currently flagged at-risk or failed students from the SQLite database.

---

## Model Evaluation Results

### 1. Regression Task: Predicting Numerical Final Grade
Evaluation metrics computed on the test set:

| Model | RMSE | R² Score | MAE |
|---|---|---|---|
| **Linear Regression (Selected)** | **3.0201** | **0.9578** | **2.3753** |
| Random Forest Regressor | 3.1991 | 0.9527 | 2.5784 |
| XGBoost Regressor | 3.3587 | 0.9479 | 2.6803 |

*Linear Regression was selected due to having the lowest RMSE and highest R² on this dataset representation.*

### 2. Classification Task: Predicting Grade Category (Multi-class)
Evaluation metrics (with a special focus on recall for critical At-Risk and Fail classes):

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | At-Risk Recall | Fail Recall |
|---|---|---|---|---|---|---|
| **Logistic Regression (Selected)** | **0.7542** | **0.6876** | **0.7839** | **0.7139** | **0.8000** | **0.6957** |
| Random Forest Classifier | 0.7417 | 0.6657 | 0.6184 | 0.6332 | 0.8000 | 0.5217 |
| XGBoost Classifier | 0.7500 | 0.6736 | 0.7163 | 0.6867 | **0.8143** | 0.5217 |

*Logistic Regression was selected as the best classifier due to its superior combined recall on critical classes ("At-Risk" and "Fail"), ensuring teachers do not miss students requiring early intervention.*
