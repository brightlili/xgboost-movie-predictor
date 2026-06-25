# 📘 Learner Report — Movie Revenue Prediction with XGBoost

**Project:** Predicting Movie Revenues with XGBoost Regression
**Stack:** Python · pandas · seaborn · scikit-learn · XGBoost

---

## Table of Contents

1. [Task 1 — Load & Inspect the Dataset](#task-1)
2. [Task 2 — Train/Test Split](#task-2)
3. [Task 3 — EDA: Correlations & Regression Plots](#task-3)
4. [Task 4 — EDA: Categorical Data](#task-4)
5. [Task 5 — Prepare Data for Preprocessing](#task-5)
6. [Task 6 — Preprocessing Pipeline](#task-6)
7. [Task 7 — XGBoost Model & Regression Pipeline](#task-7)
8. [Task 8 — Hyperparameter Tuning with RandomizedSearchCV](#task-8)
9. [Task 9 — CV Evaluation & Model Selection](#task-9)
10. [Task 10 — Test Set Evaluation](#task-10)
11. [Challenges Faced](#challenges)

---

## Task 1 — Load & Inspect the Dataset {#task-1}

### Code

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
```

**Line-by-line explanation:**

| Line | Explanation |
|---|---|
| `import pandas as pd` | Imports the pandas library for tabular data manipulation. Aliased as `pd` by convention. |
| `import numpy as np` | Imports NumPy for numerical operations and array handling. Aliased as `np`. |
| `import matplotlib.pyplot as plt` | Imports the pyplot interface of matplotlib for creating charts and plots. |

```python
df = pd.read_csv("movies.csv")
df
```

| Line | Explanation |
|---|---|
| `pd.read_csv("movies.csv")` | Reads the CSV file into a pandas DataFrame. Each row becomes a movie record; each column becomes a feature. |
| `df` | Displays the full DataFrame in the Jupyter notebook output. |

```python
df.info()
```

| Line | Explanation |
|---|---|
| `df.info()` | Prints a concise summary: column names, non-null counts, and dtypes. Used to spot missing values and identify column types (str, float64, int64, bool). |

```python
df.describe()
```

| Line | Explanation |
|---|---|
| `df.describe()` | Returns descriptive statistics (count, mean, std, min, 25%, 50%, 75%, max) for all numerical columns. Used to identify outliers, data errors, or implausible ranges (e.g. zero budgets). |

```python
df.hist(figsize=(15, 12), bins=50)
plt.show()
```

| Line | Explanation |
|---|---|
| `df.hist(figsize=(15, 12), bins=50)` | Creates a histogram for every numerical column in one call. `figsize` controls the canvas size; `bins=50` gives finer granularity to see skew or outliers. |
| `plt.show()` | Renders and displays the plot. Required in script mode; optional but good practice in notebooks. |

---

## Task 2 — Train/Test Split {#task-2}

### Code

```python
df.drop(columns="title", inplace=True)
```

| Line | Explanation |
|---|---|
| `df.drop(columns="title")` | Removes the `title` column since it's a free-text identifier, not a regression feature. |
| `inplace=True` | Modifies `df` directly instead of returning a new DataFrame. |

```python
from sklearn.model_selection import train_test_split

train_set, test_set = train_test_split(df, test_size=0.25, shuffle=True, random_state=42)
```

| Line | Explanation |
|---|---|
| `from sklearn.model_selection import train_test_split` | Imports the utility for splitting datasets. |
| `test_size=0.25` | Reserves 25% of data for testing, leaving 75% for training. |
| `shuffle=True` | Randomly shuffles the data before splitting to avoid ordering bias. |
| `random_state=42` | Seeds the random number generator so results are reproducible. |

```python
train_set.info()
test_set.info()
```

| Line | Explanation |
|---|---|
| `.info()` on each set | Verifies the split produced the expected number of rows and confirms no data was lost. |

---

## Task 3 — EDA: Correlations & Regression Plots {#task-3}

### Code

```python
corr_matrix = train_set.corr(numeric_only=True)
```

| Line | Explanation |
|---|---|
| `train_set.corr()` | Computes pairwise Pearson correlation coefficients between all columns. Values range from -1 (perfect negative) to +1 (perfect positive). |
| `numeric_only=True` | Restricts computation to numerical columns only, skipping str and bool columns that would cause a `ValueError`. |

```python
import seaborn as sns

plt.figure(figsize=(15, 12))
sns.heatmap(corr_matrix, square=True, annot=True, cmap="RdBu", center=0, vmax=0.8)
plt.show()
```

| Line | Explanation |
|---|---|
| `plt.figure(figsize=(15, 12))` | Creates a new figure with a wide canvas so the heatmap labels are legible. |
| `sns.heatmap(corr_matrix, ...)` | Draws the correlation matrix as a colour-coded grid. |
| `square=True` | Forces each cell to be square, making the grid symmetrical and easier to read. |
| `annot=True` | Prints the correlation value inside each cell. |
| `cmap="RdBu"` | Red-to-blue diverging palette — red = negative correlation, blue = positive. |
| `center=0` | Anchors the white/neutral colour at zero correlation. |
| `vmax=0.8` | Caps the colour scale at 0.8 so mid-range correlations are still distinguishable. |

```python
features = ["budget", "belongs_to_collection", "popularity", "crew_size"]
for i in features:
    sns.lmplot(x=i, y="revenue", data=train_set)
    plt.show()
```

| Line | Explanation |
|---|---|
| `features = [...]` | List of the four features most correlated with revenue from the heatmap. |
| `for i in features:` | Loops through each feature to create one plot per pair. |
| `sns.lmplot(x=i, y="revenue", ...)` | Creates a scatter plot with a fitted regression line and confidence interval. Shows the linear relationship between each feature and revenue. |

**Key Finding:** `budget` shows the strongest correlation with `revenue`.

---

## Task 4 — EDA: Categorical Data {#task-4}

### Code

```python
categoricals = train_set.select_dtypes(exclude=np.number).columns.tolist()
categoricals.append("rel_year")
```

| Line | Explanation |
|---|---|
| `select_dtypes(exclude=np.number)` | Selects columns that are NOT numerical — returns str and bool columns. |
| `.columns.tolist()` | Converts the resulting column index to a plain Python list. |
| `categoricals.append("rel_year")` | Manually adds `rel_year` even though it's stored as int. It represents a discrete year label, not a continuous quantity, so it's treated as categorical for EDA. |

```python
for cat in categoricals:
    sns.catplot(x=cat, y="revenue", data=train_set, kind="bar", hue=cat, aspect=2)
    plt.xticks(rotation=45)
    plt.show()
```

| Line | Explanation |
|---|---|
| `kind="bar"` | Creates a bar chart showing mean revenue per category with a 95% confidence interval. |
| `hue=cat` | Colors each bar differently by its own category (cosmetic — one bar per category). |
| `aspect=2` | Makes the plot twice as wide as tall, giving category labels room to breathe. |
| `plt.xticks(rotation=45)` | Rotates the x-axis labels 45° so they don't overlap, especially for `rel_year`. |

---

## Task 5 — Prepare Data for Preprocessing {#task-5}

### Code

```python
target = "revenue"
features = train_set.drop(columns=[target]).columns.to_list()

X_train = train_set[features].copy()
y_train = train_set[target].copy()
X_test = test_set[features].copy()
y_test = test_set[target].copy()
```

| Line | Explanation |
|---|---|
| `target = "revenue"` | Stores the target column name as a variable for reuse. |
| `train_set.drop(columns=[target]).columns.to_list()` | Gets all feature names by removing the target column and converting to a list. |
| `.copy()` | Creates a deep copy so future transformations don't accidentally modify the original DataFrames. |

```python
numeric_feat = list(X_train.select_dtypes(include=np.number).columns)
text_feat = list(X_train.select_dtypes(include="str").columns)
```

| Line | Explanation |
|---|---|
| `select_dtypes(include=np.number)` | Selects only int64 and float64 columns — the numerical features. |
| `select_dtypes(include="str")` | Selects only string/object columns — the categorical text features. |
| Boolean features are neither numerical nor str, so they are handled implicitly by `remainder="passthrough"` in the next step. |

---

## Task 6 — Preprocessing Pipeline {#task-6}

### Code

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
```

| Import | Purpose |
|---|---|
| `Pipeline` | Chains multiple preprocessing steps into one object. |
| `SimpleImputer` | Fills missing values (NaN) using a chosen strategy. |
| `RobustScaler` | Scales features using the median and IQR — not affected by outliers like `StandardScaler` is. |
| `OneHotEncoder` | Converts categorical strings into binary columns (one per category). |
| `ColumnTransformer` | Applies different transformations to different column subsets simultaneously. |

```python
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler())
])
```

| Line | Explanation |
|---|---|
| `SimpleImputer(strategy="median")` | Fills NaN values in numerical columns with the column median. Median is preferred over mean here because it's robust to the extreme revenue outliers in the data. |
| `RobustScaler()` | Scales each feature by removing the median and dividing by the IQR. Handles the heavily skewed distributions seen in budget and revenue. |

```python
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder())
])
```

| Line | Explanation |
|---|---|
| `SimpleImputer(strategy="most_frequent")` | Fills NaN values in categorical columns with the most common category — sensible default for genres or months. |
| `OneHotEncoder()` | Converts each category value into a separate binary (0/1) column. Required because XGBoost cannot natively process string features. |

```python
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numeric_feat),
        ('cat', cat_pipeline, text_feat)
    ],
    remainder="passthrough"
)
```

| Line | Explanation |
|---|---|
| `transformers=[...]` | List of (name, transformer, columns) tuples — applies each pipeline to its designated columns. |
| `remainder="passthrough"` | Any column not listed (the two boolean columns: `belongs_to_collection`, `English`) is passed through unchanged. |

---

## Task 7 — XGBoost Model & Regression Pipeline {#task-7}

### Code

```python
from xgboost import XGBRegressor

model = XGBRegressor(random_state=42, tree_method="hist")
```

| Line | Explanation |
|---|---|
| `XGBRegressor` | XGBoost's scikit-learn compatible regression estimator. Uses gradient boosting to iteratively fit weak decision trees to residuals. |
| `random_state=42` | Seeds the random number generator for reproducibility. |
| `tree_method="hist"` | Uses histogram-based tree building — significantly faster than the default `exact` method, especially on large datasets. |

```python
regressor = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])
```

| Line | Explanation |
|---|---|
| `Pipeline(steps=[...])` | Chains the preprocessor and model into one object. When `.fit()` is called, it fits the preprocessor and then fits the model on the transformed data. When `.predict()` is called, it applies the same transformation before predicting — preventing data leakage. |
| Step names `"preprocessor"` and `"model"` | These names are used to reference hyperparameters in the grid search with the `model__` prefix. |

---

## Task 8 — Hyperparameter Tuning {#task-8}

### Code

```python
param_grid = [{
    "model__max_depth": [3, 4, 5, 6, 7, 8, 9, 10],
    "model__n_estimators": [100, 150, 200],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.07, 0.09, 0.11],
    "model__colsample_bytree": [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
    "model__subsample": [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
    "model__min_child_weight": [1, 3, 5, 7, 9, 11, 13],
    "model__gamma": [0, 1, 2, 3, 4, 5],
    "model__reg_alpha": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],
    "model__reg_lambda": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],
}]
```

| Parameter | Role |
|---|---|
| `model__max_depth` | Controls tree depth. Deeper = more complex = risk of overfitting. |
| `model__n_estimators` | Number of boosting rounds (trees). More trees = slower but potentially better. |
| `model__learning_rate` | Shrinks each tree's contribution. Lower = more robust but needs more trees. |
| `model__colsample_bytree` | Fraction of features sampled per tree. Adds randomness, prevents overfitting. |
| `model__subsample` | Fraction of training rows sampled per tree. Reduces variance. |
| `model__min_child_weight` | Minimum sum of instance weights in a leaf. Higher = more conservative splits. |
| `model__gamma` | Minimum loss reduction required to make a split. Higher = more regularisation. |
| `model__reg_alpha` | L1 regularisation on weights. Promotes sparsity. |
| `model__reg_lambda` | L2 regularisation on weights. Reduces large weight magnitudes. |
| `model__` prefix | Required by scikit-learn Pipeline so the grid knows these belong to the `"model"` step. |

```python
scores = ["neg_root_mean_squared_error", "r2"]
refit = "neg_root_mean_squared_error"

rscv = RandomizedSearchCV(
    estimator=regressor,
    param_distributions=param_grid,
    n_iter=60,
    n_jobs=-1,
    scoring=scores,
    refit=refit,
    random_state=42
)
rscv.fit(X=X_train, y=y_train)
```

| Parameter | Explanation |
|---|---|
| `estimator=regressor` | The full pipeline (preprocessor + model) to tune. |
| `param_distributions=param_grid` | The search space of hyperparameters to sample from. |
| `n_iter=60` | Tests 60 random combinations from the grid. Much faster than GridSearchCV's exhaustive search. |
| `n_jobs=-1` | Uses all available CPU cores in parallel to speed up computation. |
| `scoring=scores` | Evaluates each candidate with both RMSE and R² simultaneously. |
| `refit="neg_root_mean_squared_error"` | After the search, refits the best model (lowest RMSE) on the full training set. |
| `random_state=42` | Ensures the same 60 random combinations are picked every run. |
| `neg_` prefix on RMSE | scikit-learn maximises scores, so RMSE is negated — the "best" (least negative) corresponds to the lowest actual RMSE. |

---

## Task 9 — CV Evaluation & Model Selection {#task-9}

### Code

```python
rscv.best_params_
rscv.best_score_
```

| Line | Explanation |
|---|---|
| `best_params_` | Returns the hyperparameter combination that produced the lowest RMSE across all 60 candidates. |
| `best_score_` | Returns the best (most negative) RMSE score from cross-validation. |

```python
cv_results = pd.DataFrame(rscv.cv_results_)[[
    "params",
    "mean_test_neg_root_mean_squared_error",
    "mean_test_r2",
    "rank_test_neg_root_mean_squared_error",
    "rank_test_r2"
]]
cv_results = cv_results.sort_values("mean_test_neg_root_mean_squared_error", ascending=False)
```

| Line | Explanation |
|---|---|
| `pd.DataFrame(rscv.cv_results_)` | Converts the full cross-validation results dictionary into a readable DataFrame — one row per candidate. |
| Column selection `[[...]]` | Keeps only the most informative columns: parameters, mean scores, and ranks. |
| `sort_values(..., ascending=False)` | Sorts by RMSE score descending (least negative = best RMSE = top row). |

**Conclusion:** RMSE and R² ranks agreed on the same best model, confirming the selection is robust.

---

## Task 10 — Test Set Evaluation {#task-10}

### Code

```python
pred = rscv.predict(X_test)
```

| Line | Explanation |
|---|---|
| `rscv.predict(X_test)` | Uses the refitted best pipeline to generate revenue predictions on the held-out test set. The preprocessor is applied automatically before the model predicts. |

```python
from sklearn.metrics import root_mean_squared_error, r2_score

rmse = root_mean_squared_error(y_test, pred)
r2 = r2_score(y_test, pred)
```

| Line | Explanation |
|---|---|
| `root_mean_squared_error(y_test, pred)` | Computes RMSE: the square root of the average squared difference between true and predicted revenue. Lower is better. Same unit as revenue (USD). |
| `r2_score(y_test, pred)` | Computes R²: the proportion of variance in revenue explained by the model. 1.0 = perfect; 0.0 = no better than predicting the mean. |

**Test Set Conclusion:** Results were in line with CV results — RMSE improved slightly on the test set, while R² was marginally lower. No significant overfitting detected.

---

## Challenges Faced {#challenges}

### 1. `ValueError: could not convert string to float: 'Drama'`
**Where:** Task 3, `train_set.corr()`
**Cause:** The default `corr()` method in newer pandas attempts to convert all columns to float, including string columns like `main_genre`.
**Fix:** Added `numeric_only=True` to restrict correlation to numerical columns only.
```python
corr_matrix = train_set.corr(numeric_only=True)
```

---

### 2. `squared=False` Parameter Removed in scikit-learn 1.6
**Where:** Task 10, computing RMSE
**Cause:** `mean_squared_error(squared=False)` was deprecated in sklearn 1.4 and fully removed in 1.6. Fresh installs of Python 3.12 pull in sklearn 1.6+.
**Fix:** Switched to the dedicated `root_mean_squared_error` function.
```python
# Old (broken in sklearn 1.6+)
rmse = mean_squared_error(y_test, pred, squared=False)

# New (correct)
from sklearn.metrics import root_mean_squared_error
rmse = root_mean_squared_error(y_test, pred)
```

---

### 3. Catplot Colour Inconsistency
**Where:** Task 4, categorical barplots
**Cause:** `hue=cat` was set on some plots and not others, producing multicoloured bars on some charts and single-colour bars on others.
**Explanation:** When `hue` is set, seaborn assigns a different colour to each category value. Without `hue`, all bars default to a single blue.
**Fix:** Decide on one consistent approach — either always pass `hue=cat` for colour, or omit it for simplicity (since the x-axis already distinguishes categories).

---

### 4. Jupyter Widget Rendering Difference
**Where:** Task 9, inspecting `rscv.best_estimator_[1]`
**Cause:** JupyterLab renders scikit-learn estimator objects as interactive collapsible widgets; classic Jupyter renders them as plain text.
**Explanation:** Both show the same `XGBRegressor` object — it's purely a display difference between frontend versions.

---

## Summary

| Task | Key Outcome |
|---|---|
| T1 | Dataset loaded, inspected — 3,666 movies, 18 columns, some NaN in several features |
| T2 | 75/25 split → 2,749 train / 917 test rows |
| T3 | `budget` is the strongest predictor of revenue |
| T4 | Action & Adventure genres have highest mean revenues |
| T5 | Features separated into numerical, categorical, and boolean groups |
| T6 | ColumnTransformer pipeline handles all feature types correctly |
| T7 | Full regression pipeline created and inspected |
| T8 | 60-iteration RandomizedSearchCV completed across 9 hyperparameters |
| T9 | Best model identified — RMSE and R² agree on the same candidate |
| T10 | Test set performance in line with CV — model generalises well |
