"""Configuration, model registry, and benchmark metadata from the training notebook."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = BASE_DIR / "notebook"
FRONTEND_DIR = BASE_DIR / "frontend"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"

TRANSACTION_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

MODEL_FILES = {
    "random_forest": {
        "id": "random_forest",
        "name": "Random Forest (Recommended)",
        "filename": "fraud_random_forest.pkl",
        "path": NOTEBOOK_DIR / "fraud_random_forest.pkl",
        "algorithm": "RandomForestClassifier",
        "is_default": True,
        "description": (
            "Primary production pipeline (132 trees, balanced class weights, "
            "StandardScaler + OneHotEncoder). Highest PR-AUC and ROC-AUC in notebook evaluation."
        ),
        "metrics": {
            "accuracy": 0.9996,
            "precision": 0.7909,
            "recall": 0.8965,
            "f1_score": 0.8404,
            "roc_auc": 0.9989,
            "pr_auc": 0.9436,
        },
    },
    "logistic_regression": {
        "id": "logistic_regression",
        "name": "Logistic Regression",
        "filename": "fraud_detection_model.pkl",
        "path": NOTEBOOK_DIR / "fraud_detection_model.pkl",
        "algorithm": "LogisticRegression",
        "is_default": False,
        "description": (
            "Tuned linear baseline pipeline (C=0.9847, StandardScaler + OneHotEncoder). "
            "High precision (0.9059) with lower recall (0.3791) on non-linear fraud patterns."
        ),
        "metrics": {
            "accuracy": 0.9991,
            "precision": 0.9059,
            "recall": 0.3791,
            "f1_score": 0.5345,
            "roc_auc": 0.9841,
            "pr_auc": 0.5617,
        },
    },
}

NOTEBOOK_BENCHMARKS = [
    {
        "model": "Random Forest",
        "accuracy": 0.9996,
        "precision": 0.7909,
        "recall": 0.8965,
        "f1_score": 0.8404,
        "roc_auc": 0.9989,
        "pr_auc": 0.9436,
        "deployed": True,
    },
    {
        "model": "XGBoost",
        "accuracy": 0.9997,
        "precision": 0.9559,
        "recall": 0.7658,
        "f1_score": 0.8504,
        "roc_auc": 0.9986,
        "pr_auc": 0.9401,
        "deployed": False,
    },
    {
        "model": "Decision Tree",
        "accuracy": 0.9997,
        "precision": 0.9194,
        "recall": 0.8190,
        "f1_score": 0.8663,
        "roc_auc": 0.9862,
        "pr_auc": 0.9088,
        "deployed": False,
    },
    {
        "model": "Logistic Regression",
        "accuracy": 0.9991,
        "precision": 0.9059,
        "recall": 0.3791,
        "f1_score": 0.5345,
        "roc_auc": 0.9841,
        "pr_auc": 0.5617,
        "deployed": True,
    },
    {
        "model": "AdaBoost",
        "accuracy": 0.9987,
        "precision": 0.0000,
        "recall": 0.0000,
        "f1_score": 0.0000,
        "roc_auc": 0.9833,
        "pr_auc": 0.2796,
        "deployed": False,
    },
]

FEATURE_IMPORTANCES = [
    {"feature": "oldbalanceOrg", "label": "Origin Old Balance", "importance": 0.3465},
    {"feature": "amount", "label": "Transaction Amount", "importance": 0.1937},
    {"feature": "newbalanceOrig", "label": "Origin New Balance", "importance": 0.1909},
    {"feature": "type_TRANSFER", "label": "Type: TRANSFER", "importance": 0.0829},
    {"feature": "newbalanceDest", "label": "Dest New Balance", "importance": 0.0518},
    {"feature": "type_PAYMENT", "label": "Type: PAYMENT", "importance": 0.0459},
    {"feature": "type_CASH_OUT", "label": "Type: CASH_OUT", "importance": 0.0441},
    {"feature": "oldbalanceDest", "label": "Dest Old Balance", "importance": 0.0440},
    {"feature": "type_DEBIT", "label": "Type: DEBIT", "importance": 0.0002},
]

DATASET_SUMMARY = {
    "total_records": 6362620,
    "train_records": 4453834,
    "test_records": 1908786,
    "legit_records": 6354407,
    "fraud_records": 8213,
    "fraud_rate_percent": 0.13,
    "flagged_fraud_rules": 16,
    "zero_after_transfer_count": 1188074,
}

SAMPLE_PRESETS = [
    {
        "id": "fraud_transfer_drain",
        "label": "Account Drain Transfer (High Risk)",
        "category": "Suspected Fraud",
        "description": "Full origin balance emptied via TRANSFER with zero destination balance update.",
        "transaction": {
            "type": "TRANSFER",
            "amount": 181.00,
            "oldbalanceOrg": 181.00,
            "newbalanceOrig": 0.00,
            "oldbalanceDest": 0.00,
            "newbalanceDest": 0.00,
        },
    },
    {
        "id": "fraud_cash_out_drain",
        "label": "Fraudulent Cash-Out (High Risk)",
        "category": "Suspected Fraud",
        "description": "Origin balance drained to zero during CASH_OUT with destination balance anomaly.",
        "transaction": {
            "type": "CASH_OUT",
            "amount": 181.00,
            "oldbalanceOrg": 181.00,
            "newbalanceOrig": 0.00,
            "oldbalanceDest": 21182.00,
            "newbalanceDest": 0.00,
        },
    },
    {
        "id": "fraud_large_transfer",
        "label": "Large Uncredited Transfer (High Risk)",
        "category": "Suspected Fraud",
        "description": "High-value TRANSFER depleting origin account completely without crediting destination.",
        "transaction": {
            "type": "TRANSFER",
            "amount": 350000.00,
            "oldbalanceOrg": 350000.00,
            "newbalanceOrig": 0.00,
            "oldbalanceDest": 0.00,
            "newbalanceDest": 0.00,
        },
    },
    {
        "id": "legit_payment",
        "label": "Routine Merchant Payment (Low Risk)",
        "category": "Legitimate",
        "description": "Standard merchant PAYMENT with consistent origin balance deduction.",
        "transaction": {
            "type": "PAYMENT",
            "amount": 9839.64,
            "oldbalanceOrg": 170136.00,
            "newbalanceOrig": 160296.36,
            "oldbalanceDest": 0.00,
            "newbalanceDest": 0.00,
        },
    },
    {
        "id": "legit_cash_in",
        "label": "Standard Cash Deposit (Low Risk)",
        "category": "Legitimate",
        "description": "Normal CASH_IN transaction increasing origin account balance.",
        "transaction": {
            "type": "CASH_IN",
            "amount": 45000.00,
            "oldbalanceOrg": 12000.00,
            "newbalanceOrig": 57000.00,
            "oldbalanceDest": 250000.00,
            "newbalanceDest": 205000.00,
        },
    },
]
