# Credit Card Fraud Detection

An end-to-end machine-learning project for detecting fraudulent credit-card transactions in a severely imbalanced dataset. The project compares Logistic Regression, Random Forest, and XGBoost; explores SMOTE, class weighting, decision-threshold tuning, ROC-AUC, PR-AUC, feature importance, and grid-search hyperparameter tuning.

## Project Overview

Fraud detection is an imbalanced binary-classification problem:

- `Class = 0`: legitimate transaction
- `Class = 1`: fraudulent transaction

The dataset contains only **492 fraudulent transactions out of 284,807 records**, so fraud represents approximately **0.173%** of the data. Because of this imbalance, overall accuracy is not a useful primary metric.

The project focuses on:

- Detecting as many fraudulent transactions as possible
- Controlling false-positive alerts
- Comparing resampling and cost-sensitive learning
- Selecting a decision threshold based on the precision-recall trade-off
- Evaluating models with fraud-class precision, recall, F1-score, ROC-AUC, and PR-AUC

## Dataset

Expected input file:

```text
creditcard.csv
```

Dataset shape:

```text
284,807 rows × 31 columns
```

Features:

- `Time`: seconds elapsed since the first recorded transaction
- `Amount`: transaction amount
- `V1` through `V28`: anonymized transformed numerical features
- `Class`: target variable

Class distribution:

| Class | Meaning | Count |
|---:|---|---:|
| 0 | Legitimate | 284,315 |
| 1 | Fraudulent | 492 |

No missing values were found in the notebook.

The dataset is excluded from Git through `.gitignore`.

## Project Workflow

```text
Load transaction data
        ↓
Inspect shape, data types, missing values, and class imbalance
        ↓
Scale Amount and Time
        ↓
Create train/test split
        ↓
Train baseline Logistic Regression
        ↓
Apply SMOTE only to training data
        ↓
Evaluate threshold trade-offs
        ↓
Train Random Forest
        ↓
Inspect feature importance
        ↓
Train XGBoost with SMOTE
        ↓
Train cost-sensitive XGBoost without SMOTE
        ↓
Tune hyperparameters with GridSearchCV
        ↓
Evaluate fraud precision, recall, F1, ROC-AUC, and PR-AUC
        ↓
Save the selected XGBoost model
```

## Preprocessing

The notebook standardizes `Amount` and `Time`:

```python
scaler = StandardScaler()

df["scaled_amount"] = scaler.fit_transform(df[["Amount"]])
df["scaled_time"] = scaler.fit_transform(df[["Time"]])

df = df.drop(["Amount", "Time"], axis=1)
```

`V1` through `V28` are already transformed numerical features.

The notebook then creates an 80/20 train/test split:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Important correction

The scaler is currently fitted before the train/test split, which leaks information from the test set into preprocessing. A corrected implementation should:

1. Split the data first.
2. Fit the scaler only on `X_train`.
3. Transform training, validation, and test data with that fitted scaler.
4. Store the scaler together with the model.

A `Pipeline` or `ColumnTransformer` is recommended.

The split should also use:

```python
stratify=y
```

to preserve the rare fraud ratio.

## Models and Recorded Results

### 1. Baseline Logistic Regression

Recorded confusion matrix:

```text
[[56854,    10],
 [   39,    59]]
```

Fraud-class metrics:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.86 | 0.60 | 0.71 |

The model produces few false positives but misses many fraud cases.

### 2. Logistic Regression with SMOTE

SMOTE is applied only to the training set:

```python
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)
```

Resampled training distribution:

```text
Legitimate: 227,451
Fraudulent: 227,451
```

At the default threshold:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.06 | 0.93 | 0.11 |

SMOTE strongly improves recall but produces many false positives.

At threshold `0.9`:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.20 | 0.87 | 0.32 |

### 3. Random Forest with SMOTE

Configuration:

```python
RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    n_jobs=-1,
    random_state=42
)
```

At the default threshold:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.41 | 0.88 | 0.56 |

At threshold `0.9`:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.88 | 0.74 | 0.81 |

Additional recorded metrics:

```text
ROC-AUC: 0.9856
PR-AUC:  0.8399
```

Top recorded features:

```text
V14, V4, V10, V17, V12, V11, V16, V3, V7, V2
```

### 4. XGBoost with SMOTE

Configuration:

```python
XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=1,
    random_state=42,
    n_jobs=-1
)
```

Fraud-class metrics:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.51 | 0.87 | 0.64 |

### 5. Cost-Sensitive XGBoost Without SMOTE

The class-weight ratio is calculated from the training labels:

```python
scale_pos_weight = (
    len(y_train[y_train == 0]) /
    len(y_train[y_train == 1])
)
```

Recorded confusion matrix:

```text
[[56855,     9],
 [   15,    83]]
```

Fraud-class metrics at threshold `0.5`:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.90 | 0.85 | 0.87 |

Recorded ranking metrics:

```text
ROC-AUC: 0.9849
PR-AUC:  0.8809
```

This was the strongest recorded precision-recall balance among the manually configured models.

## Threshold Comparison for XGBoost

| Threshold | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 0.3 | 0.84 | 0.86 | 0.85 |
| 0.5 | 0.90 | 0.85 | 0.87 |
| 0.7 | 0.91 | 0.83 | 0.87 |

A lower threshold increases fraud recall, while a higher threshold generally increases precision and reduces false positives.

The correct production threshold should be selected using:

- A separate validation set
- Fraud investigation capacity
- Cost of a missed fraud
- Cost of a false alert
- Business risk tolerance

## Hyperparameter Tuning

The notebook uses `GridSearchCV` with fraud-class F1 scoring:

```python
param_grid = {
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 200],
    "reg_alpha": [0, 0.1],
    "reg_lambda": [1, 5]
}
```

Search configuration:

```python
GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring="f1",
    cv=3,
    verbose=1,
    n_jobs=-1
)
```

Best parameters:

```text
learning_rate: 0.1
max_depth: 5
n_estimators: 200
reg_alpha: 0.1
reg_lambda: 1
```

Recorded test metrics for the tuned estimator at threshold `0.5`:

| Precision | Recall | F1-score |
|---:|---:|---:|
| 0.89 | 0.84 | 0.86 |

The tuned model was serialized as:

```text
fraud_xgboost_model.pkl
```

## Why Accuracy Is Misleading

A model that predicts every transaction as legitimate would achieve approximately:

```text
99.83% accuracy
```

while detecting no fraud.

More meaningful metrics are:

- **Recall:** fraction of real fraud cases detected
- **Precision:** fraction of fraud alerts that are actually fraud
- **F1-score:** harmonic mean of precision and recall
- **PR-AUC / Average Precision:** ranking quality for the rare positive class
- **ROC-AUC:** overall class-ranking ability
- **Confusion matrix:** counts of false positives and false negatives

For this project, PR-AUC is especially important because the positive class is extremely rare.

## Project Structure

```text
credit-card-fraud-detection/
├── Fraud_Detection.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

The notebook may generate:

```text
fraud_model.pkl
fraud_xgboost_model.pkl
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd credit-card-fraud-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place `creditcard.csv` in the project directory and launch Jupyter:

```bash
jupyter notebook
```

Run `Fraud_Detection.ipynb` from top to bottom.

## Key Concepts Demonstrated

- Imbalanced binary classification
- Exploratory data analysis
- Standardization
- Logistic Regression
- SMOTE oversampling
- Random Forest
- XGBoost
- Cost-sensitive learning
- Decision-threshold tuning
- Confusion-matrix interpretation
- Precision, recall, and F1-score
- ROC and Precision-Recall curves
- ROC-AUC and PR-AUC
- Feature importance
- Cross-validation
- Grid search
- Model serialization

## Important Limitations

- `StandardScaler` is fitted before splitting, causing preprocessing leakage.
- The train/test split is not stratified.
- Several thresholds are compared directly on the test set.
- The test set is used repeatedly for model comparison.
- The serialized XGBoost model does not include the fitted scaler or feature-order logic.
- The notebook saves both a Logistic Regression model and an XGBoost model without a unified preprocessing pipeline.
- No independent validation set is used for threshold selection.
- No calibration analysis is performed.
- No business-cost matrix is defined.
- No temporal split is used, although fraud patterns can change over time.
- Feature importance is model-specific and does not prove causation.
- The anonymized PCA features limit business interpretation.
- No drift monitoring or production inference pipeline is included.

## Recommended Improvements

- Split before preprocessing and use `stratify=y`.
- Put preprocessing and the model in a reproducible pipeline.
- Use a validation set or nested cross-validation for threshold selection.
- Keep the test set untouched until the final model is selected.
- Compare class weighting, SMOTE, and undersampling under identical cross-validation.
- Optimize a business-aware metric or expected monetary cost.
- Add probability calibration using Platt scaling or isotonic regression.
- Plot threshold versus precision, recall, F1, and expected cost.
- Save the preprocessing objects, feature order, model, and threshold together.
- Add SHAP values for local and global explanations.
- Evaluate stability across time-based splits.
- Add drift detection and periodic retraining for deployment.
- Add an inference script or API with input validation and logging.


## A defensible summary from the recorded notebook is:

> Developed an imbalanced fraud-detection pipeline using Logistic Regression, SMOTE, Random Forest, and cost-sensitive XGBoost; the strongest recorded XGBoost configuration achieved 0.90 fraud precision, 0.85 recall, 0.87 F1-score, and 0.881 PR-AUC on the held-out split.

These are notebook results and should be revalidated after correcting preprocessing and threshold-selection leakage.
