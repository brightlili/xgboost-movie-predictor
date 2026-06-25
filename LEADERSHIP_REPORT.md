# Leadership Report — Movie Revenue Prediction with XGBoost

**Project:** Predicting Movie Revenues with XGBoost Regression
**Completed:** June 2026
**Stack:** Python 3.12 · pandas · seaborn · scikit-learn 1.6 · XGBoost · Jupyter · GitHub Codespaces

---

## Executive Summary

This project delivered a complete, end-to-end machine learning solution for predicting movie box office revenues using XGBoost gradient boosted regression. The work covered the full ML lifecycle — from raw data ingestion and exploratory analysis through to a tuned, validated, and evaluated predictive model deployed inside a reproducible scikit-learn pipeline.

The final model demonstrated strong generalisation from cross-validation to the held-out test set, with no signs of overfitting. Both evaluation metrics (RMSE and R²) agreed on the same best model, confirming a robust model selection process.

---

## Project at a Glance

| Item | Detail |
|---|---|
| Dataset | 3,666 movies · 18 features |
| Training set | 2,749 rows (75%) |
| Test set | 917 rows (25%) |
| Hyperparameter candidates tested | 60 (RandomizedSearchCV) |
| Hyperparameters tuned | 9 |
| Evaluation metrics | RMSE · R² |
| Repo | `xgboost-movie-predictor` |

---

## ML Pipeline Overview

```
Raw CSV (movies.csv)
      │
      ▼
Drop title column
      │
      ▼
Train / Test Split (75/25 · random_state=42)
      │
      ▼
Exploratory Data Analysis (EDA)
  ├── Correlation heatmap
  ├── Regression plots (budget, collection, popularity, crew_size)
  └── Categorical barplots (genre, month, year)
      │
      ▼
ColumnTransformer Preprocessing
  ├── Numerical  → Median imputation → RobustScaler
  ├── Categorical → Frequent imputation → OneHotEncoder
  └── Boolean    → Passthrough
      │
      ▼
XGBRegressor (random_state=42, tree_method='hist')
      │
      ▼
RandomizedSearchCV (60 iterations · 9 hyperparameters · 5-fold CV)
      │
      ▼
Best Model Selection (lowest RMSE · confirmed by R²)
      │
      ▼
Test Set Evaluation (RMSE + R²)
```

---

## Key EDA Findings

| Finding | Detail |
|---|---|
| Strongest predictor of revenue | `budget` |
| Other strong predictors | `belongs_to_collection`, `popularity`, `crew_size` |
| Highest-revenue genre | Action / Adventure |
| Lowest-revenue genre | Documentary |
| Missing values | Present in several columns — handled by pipeline imputation |

---

## Preprocessing Design

| Feature Type | Strategy | Reason |
|---|---|---|
| Numerical | Median imputation + RobustScaler | Robust to the heavy skew and outliers in budget/revenue |
| Categorical | Frequent imputation + OneHotEncoder | Required to convert strings to numeric for XGBoost |
| Boolean | Passthrough | Already binary — no transformation needed |

---

## Hyperparameter Tuning

9 XGBRegressor hyperparameters were tuned via RandomizedSearchCV across 60 random candidates:

**Tree structure:** `max_depth`, `n_estimators`, `learning_rate`, `colsample_bytree`, `subsample`

**Regularisation:** `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda`

The search used all available CPU cores (`n_jobs=-1`) and was seeded with `random_state=42` for reproducibility. The best model was automatically refitted on the full training set.

---

## Model Selection & Evaluation

| Criterion | Outcome |
|---|---|
| Selection strategy | Lowest RMSE across 60 CV candidates |
| RMSE and R² agreement | ✅ Both metrics selected the same best model |
| Test RMSE vs CV RMSE | ✅ Improved slightly on test set |
| Test R² vs CV R² | Marginally lower — within expected variance |
| Overfitting | ✅ Not detected — results in line with CV |

---

## Challenges & Resolutions

### 1. `ValueError` on `train_set.corr()`
Newer pandas raises an error when string columns are present during correlation computation.
**Resolution:** Added `numeric_only=True` to restrict computation to numerical columns.

### 2. `squared=False` removed in scikit-learn 1.6
The `mean_squared_error(squared=False)` shorthand was removed in the latest sklearn version.
**Resolution:** Migrated to `root_mean_squared_error()` — the dedicated, modern function.

### 3. Catplot colour inconsistency
Some plots rendered multicoloured bars, others single-colour, depending on whether `hue` was passed.
**Resolution:** Applied `hue=cat` consistently across all categorical barplots.

### 4. JupyterLab widget rendering
The `XGBRegressor` object appeared differently across two Jupyter frontends — a collapsible widget in JupyterLab vs plain text in classic Jupyter.
**Resolution:** Identified as a display-only difference; both show the same underlying object.

---

## Skills Demonstrated

- Exploratory Data Analysis with pandas and seaborn
- Train/test splits with reproducible random state
- ColumnTransformer preprocessing pipelines
- XGBoost regression model initialisation and configuration
- End-to-end scikit-learn regression pipelines
- RandomizedSearchCV hyperparameter tuning
- Multi-metric cross-validation (RMSE + R²)
- Model selection and test set evaluation
- Debugging sklearn API version changes
- Version control and reproducible environment setup (Codespaces + venv)

---

## Deliverables

| File | Description |
|---|---|
| `XGBoost_Regression.ipynb` | Complete annotated Jupyter notebook |
| `README.md` | Project overview, setup instructions, results |
| `LEARNER_REPORT.md` | Line-by-line code explanations for all 10 tasks |
| `requirements.txt` | Pinned Python dependencies |
| `.gitignore` | Standard Python/Jupyter ignore rules |

---

*Repo: `xgboost-movie-predictor` · GitHub Codespaces · June 2026*
