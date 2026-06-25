# 🎬 Movie Revenue Prediction with XGBoost

> Predicting movie revenues using XGBoost regression models. Covers EDA with pandas & seaborn, scikit-learn ML pipelines, hyperparameter tuning with RandomizedSearchCV, and model evaluation.

---

## 📌 Project Overview

This project builds an end-to-end machine learning pipeline to predict movie revenues using the XGBoost regression algorithm. It covers the full ML workflow — from raw data exploration to a tuned, production-ready model — using industry-standard Python libraries.

---

## 🎯 Objectives

- Perform Exploratory Data Analysis (EDA) with pandas and seaborn
- Build and evaluate XGBoost regression models
- Create reusable machine learning pipelines with scikit-learn
- Tune and optimize models using cross-validation and hyperparameter search
- Select the best model through rigorous evaluation metrics

---

## 🗂️ Project Structure

```
movie-revenue-xgboost/
│
├── XGBoost_Regression.ipynb   # Main Jupyter notebook
├── movies.csv                 # Dataset
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
└── .gitignore
```

---

## 📊 Dataset

The dataset (`movies.csv`) contains 3,666 movies with the following features:

| Column | Type | Description |
|---|---|---|
| `title` | str | Movie title (dropped before modeling) |
| `main_genre` | str | Primary genre (e.g. Drama, Action) |
| `belongs_to_collection` | bool | Whether the movie is part of a franchise |
| `budget` | float | Production budget (USD) |
| `revenue` | float | Box office revenue — **target variable** |
| `production_companies` | float | Number of production companies |
| `vote_average` | float | Average audience rating |
| `popularity` | float | Popularity score |
| `runtime` | float | Movie runtime (minutes) |
| `cast_size` | int | Number of cast members |
| `crew_size` | int | Number of crew members |
| `cast_tr` | float | Cast total revenue (historical) |
| `director_tr` | float | Director total revenue (historical) |
| `production_company_tr` | float | Production company total revenue |
| `English` | bool | Whether the movie is in English |
| `title_length` | int | Number of characters in the title |
| `rel_year` | int | Release year |
| `rel_month` | str | Release month |

---

## ⚙️ ML Pipeline

```
Raw Data
   │
   ▼
Train/Test Split (75/25, random_state=42)
   │
   ▼
EDA (Correlations, Regression Plots, Categorical Barplots)
   │
   ▼
ColumnTransformer Preprocessing
   ├── Numerical  → Median Imputation → RobustScaler
   ├── Categorical → Frequent Imputation → OneHotEncoder
   └── Boolean    → Passthrough
   │
   ▼
XGBRegressor (random_state=42, tree_method='hist')
   │
   ▼
RandomizedSearchCV (60 iterations, 9 hyperparameters)
   │
   ▼
Best Model Evaluation (RMSE + R²) on Test Set
```

---

## 🔍 Key EDA Findings

- **`budget`** shows the strongest correlation with `revenue`
- **`belongs_to_collection`** (franchise membership) has significant predictive power
- **`popularity`** and **`crew_size`** also correlate meaningfully with revenue
- Action and Adventure genres tend to generate higher mean revenues than Drama or Documentary

---

## 🧪 Hyperparameter Search Space

| Hyperparameter | Values Searched |
|---|---|
| `max_depth` | 3–10 |
| `n_estimators` | 100, 150, 200 |
| `learning_rate` | 0.01–0.11 |
| `colsample_bytree` | 0.3–1.0 |
| `subsample` | 0.3–1.0 |
| `min_child_weight` | 1–13 |
| `gamma` | 0–5 |
| `reg_alpha` | 0–1.0 |
| `reg_lambda` | 0–1.0 |

---

## 📈 Results

| Metric | Cross-Validation | Test Set |
|---|---|---|
| RMSE | (CV best score) | Improved vs CV |
| R² | (CV best score) | Slightly lower vs CV |

Both RMSE and R² agreed on the same best model during cross-validation, confirming a consistent model selection. Test set results were in line with CV results, indicating no significant overfitting.

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/your-username/xgboost-movie-predictor.git
cd xgboost-movie-predictor
```

### 2. Set up virtual environment
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter
```bash
jupyter notebook
```

Open `XGBoost_Regression.ipynb` and select the **Python (venv)** kernel.

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` | Data loading, manipulation, EDA |
| `numpy` | Numerical operations |
| `matplotlib` | Base plotting |
| `seaborn` | Statistical visualizations |
| `scikit-learn` | Pipelines, preprocessing, CV, metrics |
| `xgboost` | Gradient boosted regression model |

---

## 📄 License

This project is for educational purposes.