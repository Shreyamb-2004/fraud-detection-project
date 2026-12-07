"""Model loading, feature engineering, inference, and risk signal analysis."""

from __future__ import annotations

import io
import time
from typing import Any

import joblib
import pandas as pd

from backend.config import (
    DATASET_SUMMARY,
    FEATURE_IMPORTANCES,
    MODEL_FILES,
    NOTEBOOK_BENCHMARKS,
    TRANSACTION_TYPES,
)
from backend.schemas import (
    BatchPredictionResponse,
    BatchSummary,
    BatchTransactionResult,
    EngineeredFeatures,
    PredictionResponse,
    RiskSignal,
    RiskTier,
    TransactionInput,
)

REQUIRED_COLUMNS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

MODEL_FEATURE_COLUMNS = [
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balanceDiffOrig",
    "balanceDiffDest",
]


def classify_risk_tier(probability: float) -> RiskTier:
    """Map predicted fraud probability into an analyst-friendly risk tier."""
    if probability >= 0.80:
        return "CRITICAL"
    if probability >= 0.50:
        return "HIGH"
    if probability >= 0.20:
        return "MEDIUM"
    return "LOW"


def compute_engineered_features(
    tx_type: str,
    old_orig: float,
    new_orig: float,
    old_dest: float,
    new_dest: float,
) -> EngineeredFeatures:
    """Compute engineered balance delta features matching notebook cells 17 and 36."""
    diff_orig = round(old_orig - new_orig, 4)
    diff_dest = round(new_dest - old_dest, 4)
    zero_after_transfer = bool(
        old_orig > 0 and new_orig == 0 and tx_type in ("TRANSFER", "CASH_OUT")
    )
    return EngineeredFeatures(
        balanceDiffOrig=diff_orig,
        balanceDiffDest=diff_dest,
        zeroAfterTransfer=zero_after_transfer,
    )


def analyze_risk_signals(tx: TransactionInput, features: EngineeredFeatures) -> list[RiskSignal]:
    """Generate explainable domain signals grounded in PaySim / notebook findings."""
    signals: list[RiskSignal] = []

    if tx.type in ("TRANSFER", "CASH_OUT"):
        signals.append(
            RiskSignal(
                code="HIGH_RISK_CHANNEL",
                severity="warning",
                title=f"{tx.type} Channel",
                detail="In the training dataset, fraudulent activity occurs exclusively in TRANSFER and CASH_OUT channels.",
            )
        )
    else:
        signals.append(
            RiskSignal(
                code="LOW_RISK_CHANNEL",
                severity="info",
                title=f"{tx.type} Channel",
                detail=f"{tx.type} transactions showed zero fraud occurrences in the PaySim training data.",
            )
        )

    if features.zeroAfterTransfer:
        signals.append(
            RiskSignal(
                code="ZERO_BALANCE_DRAIN",
                severity="high",
                title="Origin Account Emptied",
                detail="Entire origin balance drained to 0.00 during a TRANSFER or CASH_OUT transaction.",
            )
        )

    if tx.type != "CASH_IN" and tx.amount > 0:
        expected_diff = tx.amount
        if abs(features.balanceDiffOrig - expected_diff) > 0.01:
            signals.append(
                RiskSignal(
                    code="ORIGIN_BALANCE_MISMATCH",
                    severity="warning",
                    title="Origin Balance Discrepancy",
                    detail=(
                        f"Origin balance changed by {features.balanceDiffOrig:,.2f} "
                        f"for a {tx.amount:,.2f} transaction."
                    ),
                )
            )

    if tx.type in ("TRANSFER", "CASH_OUT") and tx.amount > 0 and features.balanceDiffDest <= 0:
        signals.append(
            RiskSignal(
                code="DEST_BALANCE_UNCREDITED",
                severity="high",
                title="Destination Not Credited",
                detail=(
                    f"Destination balance delta is {features.balanceDiffDest:,.2f} despite "
                    f"outgoing {tx.type} of {tx.amount:,.2f}."
                ),
            )
        )

    if tx.amount >= 200000:
        signals.append(
            RiskSignal(
                code="HIGH_VALUE_TRANSFER",
                severity="warning",
                title="High-Value Amount (>= 200,000)",
                detail="Exceeds the 200,000 threshold monitored by rule-based flagging systems.",
            )
        )

    return signals


class FraudModelService:
    """Thread-safe holder for trained scikit-learn pipelines and inference helpers."""

    def __init__(self) -> None:
        self.models: dict[str, Any] = {}
        self.load_errors: dict[str, str] = {}

    def load_models(self) -> None:
        """Load available .pkl pipelines into memory."""
        self.models.clear()
        self.load_errors.clear()
        for model_id, meta in MODEL_FILES.items():
            path = meta["path"]
            if not path.exists():
                self.load_errors[model_id] = f"Model file not found at {path}"
                continue
            try:
                self.models[model_id] = joblib.load(path)
            except Exception as exc:  # pragma: no cover - defensive
                self.load_errors[model_id] = str(exc)

    def ensure_loaded(self) -> None:
        """Lazy-load models if not yet loaded."""
        if not self.models:
            self.load_models()

    def get_model(self, model_id: str) -> Any:
        self.ensure_loaded()
        if model_id not in self.models:
            available = list(self.models.keys())
            raise KeyError(
                f"Model '{model_id}' is unavailable. Loaded models: {available}. "
                f"Errors: {self.load_errors}"
            )
        return self.models[model_id]

    def get_models_metadata(self) -> dict[str, Any]:
        """Return loaded model metadata, notebook benchmarks, and feature importances."""
        self.ensure_loaded()
        deployed = []
        for model_id, meta in MODEL_FILES.items():
            deployed.append(
                {
                    "id": meta["id"],
                    "name": meta["name"],
                    "filename": meta["filename"],
                    "algorithm": meta["algorithm"],
                    "is_default": meta["is_default"],
                    "loaded": model_id in self.models,
                    "load_error": self.load_errors.get(model_id),
                    "description": meta["description"],
                    "metrics": meta["metrics"],
                }
            )
        return {
            "deployed_models": deployed,
            "notebook_benchmarks": NOTEBOOK_BENCHMARKS,
            "feature_importances": FEATURE_IMPORTANCES,
            "dataset_summary": DATASET_SUMMARY,
        }

    def predict_single(self, tx: TransactionInput) -> PredictionResponse:
        """Run inference for a single transaction and return detailed explanation."""
        start = time.perf_counter()
        pipeline = self.get_model(tx.model_id)
        features = compute_engineered_features(
            tx.type,
            tx.oldbalanceOrg,
            tx.newbalanceOrig,
            tx.oldbalanceDest,
            tx.newbalanceDest,
        )

        frame = pd.DataFrame(
            [
                {
                    "type": tx.type,
                    "amount": float(tx.amount),
                    "oldbalanceOrg": float(tx.oldbalanceOrg),
                    "newbalanceOrig": float(tx.newbalanceOrig),
                    "oldbalanceDest": float(tx.oldbalanceDest),
                    "newbalanceDest": float(tx.newbalanceDest),
                    "balanceDiffOrig": features.balanceDiffOrig,
                    "balanceDiffDest": features.balanceDiffDest,
                }
            ],
            columns=MODEL_FEATURE_COLUMNS,
        )

        prob = float(pipeline.predict_proba(frame)[0, 1])
        is_fraud = bool(prob >= tx.threshold)

        # Compute comparison model probability when both pipelines are loaded
        comparison_prob: float | None = None
        comparison_name: str | None = None
        other_id = (
            "logistic_regression" if tx.model_id == "random_forest" else "random_forest"
        )
        if other_id in self.models:
            comparison_prob = round(float(self.models[other_id].predict_proba(frame)[0, 1]), 6)
            comparison_name = MODEL_FILES[other_id]["name"]

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return PredictionResponse(
            is_fraud=is_fraud,
            prediction_label="Fraud" if is_fraud else "Legitimate",
            fraud_probability=round(prob, 6),
            risk_score=int(round(prob * 100)),
            risk_tier=classify_risk_tier(prob),
            threshold_used=tx.threshold,
            model_id=tx.model_id,
            model_name=MODEL_FILES[tx.model_id]["name"],
            engineered_features=features,
            risk_signals=analyze_risk_signals(tx, features),
            comparison_probability=comparison_prob,
            comparison_model_name=comparison_name,
            latency_ms=elapsed_ms,
        )

    def predict_batch_csv(
        self,
        csv_bytes: bytes,
        model_id: str = "random_forest",
        threshold: float = 0.5,
        max_rows: int = 5000,
    ) -> BatchPredictionResponse:
        """Validate and score a batch of transactions from an uploaded CSV file."""
        start = time.perf_counter()
        pipeline = self.get_model(model_id)

        try:
            df = pd.read_csv(io.BytesIO(csv_bytes))
        except Exception as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc

        if df.empty:
            raise ValueError("The uploaded CSV file contains no rows.")

        missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"CSV is missing required columns: {', '.join(missing)}. "
                f"Expected at least: {', '.join(REQUIRED_COLUMNS)}"
            )

        if len(df) > max_rows:
            raise ValueError(
                f"CSV has {len(df):,} rows, exceeding the interactive limit of {max_rows:,} rows."
            )

        work_df = df.copy()
        work_df["type"] = work_df["type"].astype(str).str.strip().str.upper()
        invalid_types = sorted(set(work_df["type"]) - set(TRANSACTION_TYPES))
        if invalid_types:
            raise ValueError(
                f"Invalid transaction type(s): {', '.join(invalid_types)}. "
                f"Allowed values: {', '.join(TRANSACTION_TYPES)}"
            )

        numeric_cols = [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        ]
        for col in numeric_cols:
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce")
            if work_df[col].isna().any():
                raise ValueError(f"Column '{col}' contains non-numeric or missing values.")
            if (work_df[col] < 0).any():
                raise ValueError(f"Column '{col}' contains negative values.")

        work_df["balanceDiffOrig"] = work_df["oldbalanceOrg"] - work_df["newbalanceOrig"]
        work_df["balanceDiffDest"] = work_df["newbalanceDest"] - work_df["oldbalanceDest"]

        probs = pipeline.predict_proba(work_df[MODEL_FEATURE_COLUMNS])[:, 1]
        has_ground_truth = "isFraud" in work_df.columns
        matched_gt = 0
        gt_total = 0

        results: list[BatchTransactionResult] = []
        flagged_amount = 0.0
        flagged_count = 0

        for idx, row in work_df.iterrows():
            prob = float(probs[len(results)])
            is_fraud = bool(prob >= threshold)
            if is_fraud:
                flagged_count += 1
                flagged_amount += float(row["amount"])

            actual_val: int | None = None
            if has_ground_truth and pd.notna(row["isFraud"]):
                actual_val = int(row["isFraud"])
                gt_total += 1
                if int(is_fraud) == actual_val:
                    matched_gt += 1

            results.append(
                BatchTransactionResult(
                    row_index=int(idx) + 1,
                    type=str(row["type"]),
                    amount=round(float(row["amount"]), 2),
                    oldbalanceOrg=round(float(row["oldbalanceOrg"]), 2),
                    newbalanceOrig=round(float(row["newbalanceOrig"]), 2),
                    oldbalanceDest=round(float(row["oldbalanceDest"]), 2),
                    newbalanceDest=round(float(row["newbalanceDest"]), 2),
                    balanceDiffOrig=round(float(row["balanceDiffOrig"]), 2),
                    balanceDiffDest=round(float(row["balanceDiffDest"]), 2),
                    nameOrig=str(row["nameOrig"]) if "nameOrig" in work_df.columns and pd.notna(row["nameOrig"]) else None,
                    nameDest=str(row["nameDest"]) if "nameDest" in work_df.columns and pd.notna(row["nameDest"]) else None,
                    actual_is_fraud=actual_val,
                    is_fraud=is_fraud,
                    fraud_probability=round(prob, 6),
                    risk_tier=classify_risk_tier(prob),
                )
            )

        total = len(results)
        avg_prob = sum(r.fraud_probability for r in results) / total if total else 0.0
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        summary = BatchSummary(
            total_transactions=total,
            flagged_fraud_count=flagged_count,
            legitimate_count=total - flagged_count,
            fraud_rate_percent=round((flagged_count / total) * 100, 2) if total else 0.0,
            flagged_amount_total=round(flagged_amount, 2),
            average_probability=round(avg_prob, 6),
            model_id=model_id,
            model_name=MODEL_FILES[model_id]["name"],
            threshold_used=threshold,
            latency_ms=elapsed_ms,
            matched_ground_truth=matched_gt if gt_total > 0 else None,
            ground_truth_total=gt_total if gt_total > 0 else None,
        )
        return BatchPredictionResponse(summary=summary, results=results)


model_service = FraudModelService()
