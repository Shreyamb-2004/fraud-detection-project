# Online Payment Fraud Detection Using Machine Learning

## Project Overview

This project uses machine learning to identify potentially fraudulent
financial transactions. It analyzes transaction details such as
transaction type, amount, and account balances, then trains and
evaluates classification models to distinguish fraudulent transactions
from legitimate ones.

The work is implemented in a Jupyter Notebook using Python. It includes
data inspection, exploratory data analysis (EDA), preprocessing, model
comparison, hyperparameter tuning, evaluation, and saving a trained
Random Forest pipeline.

## Dataset

The notebook loads a CSV dataset named `AIML Dataset.csv`.

The dataset contains **6,362,620 transactions** and 11 original columns:

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `step`                              Time step associated with the
                                      transaction

  `type`                              Transaction type

  `amount`                            Transaction amount

  `nameOrig`                          Identifier of the transaction
                                      originator

  `oldbalanceOrg`                     Originator's balance before the
                                      transaction

  `newbalanceOrig`                    Originator's balance after the
                                      transaction

  `nameDest`                          Identifier of the transaction
                                      recipient

  `oldbalanceDest`                    Recipient's balance before the
                                      transaction

  `newbalanceDest`                    Recipient's balance after the
                                      transaction

  `isFraud`                           Target label: 1 for fraud, 0 for
                                      non-fraud

  `isFlaggedFraud`                    Existing flag indicating a
                                      transaction flagged as fraud
  -----------------------------------------------------------------------

The notebook reports 8,213 fraudulent transactions (approximately
**0.13%** of the dataset), demonstrating a substantial class imbalance.
It also checks for missing values; the recorded output shows no null
values.

> **Dataset note:** The CSV is not included in this repository. Obtain
> the dataset separately and place it in the project data folder. Do not
> commit sensitive or restricted data to a public repository.

## Project Workflow

1.  **Import libraries** -- Uses Pandas, NumPy, Matplotlib, Seaborn, and
    machine-learning utilities.
2.  **Load and inspect data** -- Reads the CSV and examines sample
    records, column names, data types, dimensions, class counts, and
    missing values.
3.  **Exploratory data analysis** -- Examines transaction amounts, fraud
    distribution, fraud rates by transaction type, sender/recipient
    activity, and relationships between numerical variables.
    Visualizations include charts for transaction and fraud patterns.
4.  **Prepare model features** -- Uses `type` as the categorical feature
    and transaction amount and balance fields as numerical features. The
    target is `isFraud`.
5.  **Preprocess data** -- Applies `StandardScaler` to numerical columns
    and `OneHotEncoder` to the transaction type using a
    `ColumnTransformer`.
6.  **Split the data** -- Uses a stratified train/test split with 70%
    training data and 30% testing data.
7.  **Train and compare classifiers** -- Evaluates Logistic Regression,
    Decision Tree, Random Forest, AdaBoost, and XGBoost.
8.  **Tune hyperparameters** -- Uses `RandomizedSearchCV` with 3-fold
    cross-validation and average precision (`average_precision`, or
    PR-AUC) as the scoring metric.
9.  **Evaluate models** -- Compares accuracy, precision, recall,
    F1-score, ROC-AUC, and PR-AUC.
10. **Save a model pipeline** -- Fits a Random Forest
    preprocessing-and-classification pipeline and saves it as
    `fraud_random_forest.pkl` using Joblib. The notebook also examines
    Random Forest feature importance.

## Machine Learning Models

The notebook compares these five classification algorithms:

-   Logistic Regression
-   Decision Tree
-   Random Forest
-   AdaBoost
-   XGBoost

Because fraudulent transactions are rare, accuracy alone is not
sufficient to judge a model. Precision, recall, F1-score, ROC-AUC, and
especially PR-AUC are also considered.

## Reported Model Results

The notebook's tuned-model comparison produced the following test-set
metrics:

  -------------------------------------------------------------------------------
  Model          Accuracy   Precision     Recall   F1-score    ROC-AUC     PR-AUC
  ------------ ---------- ----------- ---------- ---------- ---------- ----------
  Logistic         0.9991      0.9059     0.3791     0.5345     0.9841     0.5617
  Regression                                                           

  Decision         0.9997      0.9194     0.8190     0.8663     0.9862     0.9088
  Tree                                                                 

  Random           0.9996      0.7909     0.8965     0.8404     0.9989     0.9436
  Forest                                                               

  AdaBoost         0.9987      0.0000     0.0000     0.0000     0.9833     0.2796

  XGBoost          0.9997      0.9559     0.7658     0.8504     0.9986     0.9401
  -------------------------------------------------------------------------------

In this reported comparison, **Random Forest has the highest PR-AUC
(0.9436) and recall (0.8965)**, while XGBoost has the highest precision
(0.9559). The Decision Tree has the highest F1-score (0.8663) and a
marginally higher accuracy (0.9997; tied with XGBoost to four decimal
places).

The notebook also reports a separately fitted Random Forest pipeline
with: - Accuracy shown as 1.00 in the classification report (rounded by
the report). - Fraud-class precision: 0.79 - Fraud-class recall: 0.89 -
Fraud-class F1-score: 0.84 - PR-AUC: approximately 0.942

These values are notebook outputs, not a guarantee of performance on new
or live transactions.

## Feature Importance

The notebook's Random Forest feature-importance output identifies the
following leading features:

  Feature              Importance
  ------------------ ------------
  `oldbalanceOrg`          0.3465
  `amount`                 0.1937
  `newbalanceOrig`         0.1909
  `type_TRANSFER`          0.0829
  `newbalanceDest`         0.0518

These values represent the feature-importance scores reported by the
fitted Random Forest model.

## Technologies Used

-   **Python**
-   **Jupyter Notebook**
-   **Pandas** -- data loading and manipulation
-   **NumPy** -- numerical operations
-   **Matplotlib** and **Seaborn** -- data visualization
-   **Scikit-learn** -- preprocessing, model training, tuning, and
    evaluation
-   **XGBoost** -- gradient-boosting classifier
-   **SciPy** -- parameter distributions used during hyperparameter
    search
-   **Joblib** -- saving the trained model pipeline

## Getting Started

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create and activate a virtual environment (recommended)

Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

``` bash
python -m venv venv
source venv/bin/activate
```

### 3. Install the required packages

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost scipy joblib jupyter
```

### 4. Add the dataset

Create a `data` folder in the project directory and place
`AIML Dataset.csv` inside it.

Update the notebook's `pd.read_csv(...)` path to match your local file
location. For example:

``` python
df = pd.read_csv("data/AIML Dataset.csv")
```

Avoid using a machine-specific absolute path so that the notebook can
run on another computer.

### 5. Run the notebook

Start Jupyter Notebook:

``` bash
jupyter notebook
```

Open the project notebook and run the cells from top to bottom. Model
training and hyperparameter tuning may take considerable time and memory
because the dataset contains more than six million rows.

## Model Output

The notebook saves the fitted Random Forest pipeline as:

``` text
fraud_random_forest.pkl
```

The saved pipeline includes the preprocessing steps and classifier. It
can be loaded later with Joblib:

``` python
import joblib

model = joblib.load("fraud_random_forest.pkl")
```

For predictions, provide input data with the same feature columns used
by the pipeline:

``` python
import pandas as pd

sample_transaction = pd.DataFrame([{
    "type": "TRANSFER",
    "amount": 5000.0,
    "oldbalanceOrg": 7000.0,
    "newbalanceOrig": 2000.0,
    "oldbalanceDest": 1000.0,
    "newbalanceDest": 6000.0
}])

prediction = model.predict(sample_transaction)
fraud_probability = model.predict_proba(sample_transaction)[:, 1]

print("Predicted class:", prediction[0])
print("Fraud probability:", fraud_probability[0])
```

A predicted class of `1` indicates that the model classifies the
transaction as fraudulent; `0` indicates non-fraudulent. The probability
is a model score and should not be treated as certainty.

## Repository Structure

A suggested structure for organizing the project is:

``` text
fraud-detection-project/
│
├── data/
│   └── AIML Dataset.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── fraud_random_forest.pkl
├── README.md
└── requirements.txt
```

Adjust the notebook filename and folder names to match the files in your
repository.

## Limitations and Future Improvements

-   The dataset is highly imbalanced, so model selection should consider
    fraud-class precision and recall rather than accuracy alone.
-   The reported results are based on the notebook's train/test split
    and should be validated on separate, representative data before
    real-world use.
-   The notebook's saved pipeline expects the six model input columns
    shown above; keep the prediction input schema consistent.
-   A production fraud-detection system would need additional
    monitoring, threshold selection, drift checks, security controls,
    and human review of suspicious transactions.
-   The model should be tested for data leakage and temporal
    generalization before deployment.

## Disclaimer

This project is for educational and academic purposes. It is a
machine-learning demonstration and is not a certified financial security
or fraud-prevention system.
