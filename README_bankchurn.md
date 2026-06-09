# Bank Customer Churn Prediction

## Overview
Binary classification project predicting whether a bank customer will churn
(leave the bank) based on demographic and account data.
Dataset: Kaggle Playground Series S4E1 (165,034 customers).

## Key Challenge
Imbalanced dataset — 79% not churned vs 21% churned.
Used `scale_pos_weight` in XGBoost to handle class imbalance.

## Model & Results
| Metric | Score |
|--------|-------|
| Accuracy | 0.82 |
| Recall (Churn) | 0.78 |
| F1-score (Churn) | 0.65 |
| AUC | ~0.89 |

## Key Findings
- Age is the strongest predictor of churn
- Active members churn significantly less
- Customers with more products are less likely to churn
- Geography (Germany) shows higher churn rate

## Approach
1. Exploratory Data Analysis (EDA)
2. Label encoding for categorical features (Gender, Geography)
3. Train/test split with stratification (80/20)
4. XGBoost with scale_pos_weight to handle imbalance
5. Evaluation via confusion matrix and classification report

## Tech Stack
Python · Pandas · Scikit-learn · XGBoost · Matplotlib · Seaborn

## Files
- `main.ipynb` — full analysis, modeling and evaluation
- `confusion_matrix.png` — model evaluation visualization
- `feature_importance.png` — top features driving churn
