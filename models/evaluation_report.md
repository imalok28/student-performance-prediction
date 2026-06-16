# Model Evaluation Report

This report details the comparison and evaluation of the models trained for student performance prediction.

## 1. Regression Task: Predicting Numerical Final Grade
| Model | RMSE | R² Score | MAE |
|---|---|---|---|
| **Linear Regression** | 3.0201 | 0.9578 | 2.3753 |
| Random Forest Regressor | 3.1991 | 0.9527 | 2.5784 |
| XGBoost Regressor | 3.3587 | 0.9479 | 2.6803 |

**Selected Regressor**: Linear Regression (based on lowest RMSE)

## 2. Classification Task: Predicting Grade Category
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | At-Risk Recall | Fail Recall |
|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.7542 | 0.6876 | 0.7839 | 0.7139 | 0.8000 | 0.6957 |
| Random Forest Classifier | 0.7417 | 0.6657 | 0.6184 | 0.6332 | 0.8000 | 0.5217 |
| XGBoost Classifier | 0.7500 | 0.6736 | 0.7163 | 0.6867 | 0.8143 | 0.5217 |

**Selected Classifier**: Logistic Regression (selected based on highest combined recall for critical At-Risk and Fail classes to minimize missed interventions)

## 3. Detailed Class-wise Metrics (Best Classifier)
```
              precision    recall  f1-score     support
At-Risk        0.756757  0.800000  0.777778   70.000000
Average        0.871795  0.764045  0.814371   89.000000
Excellent      0.470588  1.000000  0.640000    8.000000
Fail           0.571429  0.695652  0.627451   23.000000
Good           0.767442  0.660000  0.709677   50.000000
accuracy       0.754167  0.754167  0.754167    0.754167
macro avg      0.687602  0.783939  0.713855  240.000000
weighted avg   0.774343  0.754167  0.758161  240.000000
```

### Confusion Matrix (Best Classifier)
Row represents actual class, column represents predicted class.

| Actual \ Predicted | Excellent | Good | Average | At-Risk | Fail |
|---|---|---|---|---|---|
| **Excellent** | 8 | 0 | 0 | 0 | 0 |
| **Good** | 9 | 33 | 8 | 0 | 0 |
| **Average** | 0 | 10 | 68 | 11 | 0 |
| **At-Risk** | 0 | 0 | 2 | 56 | 12 |
| **Fail** | 0 | 0 | 0 | 7 | 16 |