# Customer Churn Prediction

An end-to-end machine learning project to predict bank customer churn using customer demographic, account, and activity features. The goal is to identify customers who are likely to leave so that retention strategies can be applied proactively.

## Project Overview

This project builds a binary classification pipeline for bank customer churn prediction. The workflow includes:

- Exploratory Data Analysis (EDA)
- Feature engineering
- Data preprocessing
- Model training
- Model evaluation

Four models were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

## Dataset Overview

**Target variable**
- `churn`  
  - `0` = retained
  - `1` = churned

**Features**

**Numerical**
- `credit_score`
- `age`
- `tenure`
- `balance`
- `products_number`
- `estimated_salary`

**Categorical**
- `country`
- `gender`

**Binary**
- `credit_card`
- `active_member`

**Other**
- `customer_id` used only as an identifier and not as a predictive feature

The dataset contains no missing values, so no imputation was required. The data was split into 80% training and 20% testing sets using stratified sampling on the churn label. :contentReference[oaicite:2]{index=2}

## Exploratory Data Analysis

EDA was performed to understand customer behavior and identify features associated with churn.

### Key findings

- Age is a strong churn indicator, with customers aged 41–60 showing higher churn rates.
- Germany has the highest churn rate among countries.
- Female customers churn at a higher rate than male customers.
- Inactive members churn more often than active members.
- Customers with 3 or 4 products show much higher churn than customers with 1 or 2 products.
- Balance and credit score show some separation between churned and retained groups.
- Credit card ownership has little impact on churn. :contentReference[oaicite:3]{index=3}

## Preprocessing Pipeline

The following preprocessing steps were applied:

1. Label encoding for `gender`
   - Female = 0
   - Male = 1

2. One-hot encoding for `country`
   - Dummy variables created with `drop_first=True`

3. Train-test split
   - 80/20 split
   - `stratify=y` used to preserve class proportions

4. Standard scaling
   - Applied only to Logistic Regression
   - Fit on training data and applied to both training and test sets

Tree-based models were trained on unscaled features. :contentReference[oaicite:4]{index=4}

## Models Trained

### 1. Logistic Regression
A baseline linear model trained on scaled data.

- Accuracy: ~81%
- ROC-AUC: ~0.77
- Limitation: low recall for churned customers

### 2. Decision Tree
A single interpretable tree trained on unscaled features.

- Accuracy: ~79%
- ROC-AUC: ~0.73
- Limitation: prone to overfitting and high variance

### 3. Random Forest
An ensemble of 100 decision trees.

- Accuracy: ~87%
- ROC-AUC: ~0.86
- Strength: better balance between precision and recall

### 4. XGBoost
A boosted tree-based model with strong performance on tabular data.

- Accuracy: ~87–88%
- ROC-AUC: ~0.88
- Strength: best recall for churned customers
- Selected as the best-performing model

These model results are summarized in the report’s performance comparison section. :contentReference[oaicite:5]{index=5}

## Model Comparison

| Model | Accuracy | ROC-AUC | Recall (Churn) | Scaling |
|---|---:|---:|---|---|
| Logistic Regression | ~81% | ~0.77 | Low | Yes |
| Decision Tree | ~79% | ~0.73 | Moderate | No |
| Random Forest | ~87% | ~0.86 | Good | No |
| XGBoost | ~87–88% | ~0.88 | Best | No |

Based on these results, **XGBoost** was selected as the final model, with **Random Forest** as a strong alternative. :contentReference[oaicite:6]{index=6} :contentReference[oaicite:7]{index=7}

## Conclusion

XGBoost delivered the best overall performance for customer churn prediction, achieving the highest ROC-AUC and the best recall on churned customers. Random Forest also performed strongly and provides a simpler ensemble alternative. :contentReference[oaicite:8]{index=8}

## Recommendations and Future Improvements

To improve the model further:

- Address class imbalance using SMOTE or `class_weight='balanced'`
- Perform hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`
- Extract feature importance from Random Forest and XGBoost
- Add cross-validation using `StratifiedKFold`
- Serialize the final model with `joblib`
- Tune the decision threshold below 0.5 to improve recall if needed :contentReference[oaicite:9]{index=9}

## Tech Stack

- Python
- pandas
- NumPy
- matplotlib
- seaborn
- scikit-learn
- XGBoost

## Project Structure

```bash
customer-churn-prediction/
│── data/
│   └── Bank Customer Churn Prediction.csv
│── notebooks/
│   └── churn_prediction.ipynb
│── reports/
│   └── Customer_Churn_Prediction_Report.pdf
│── models/
│   └── final_model.pkl
│── README.md
