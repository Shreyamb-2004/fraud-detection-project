"""Pydantic request and response schemas for the Fraud Detection API."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

TransactionType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
ModelId = Literal["random_forest", "logistic_regression"]
RiskTier = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class TransactionInput(BaseModel):
    """Input payload for scoring a single financial transaction."""

    type: TransactionType = Field(..., description="PaySim transaction channel.")
    amount: float = Field(..., ge=0, description="Transaction amount (>= 0).")
    oldbalanceOrg: float = Field(..., ge=0, description="Origin account balance before transaction.")
    newbalanceOrig: float = Field(..., ge=0, description="Origin account balance after transaction.")
    oldbalanceDest: float = Field(..., ge=0, description="Destination account balance before transaction.")
    newbalanceDest: float = Field(..., ge=0, description="Destination account balance after transaction.")
    model_id: ModelId = Field(
        default="random_forest",
        description="Deployed model pipeline to run inference with.",
    )
    threshold: float = Field(
        default=0.5,
        ge=0.05,
        le=0.95,
        description="Probability threshold above which a transaction is classified as fraud.",
    )

    @model_validator(mode="after")
    def validate_finite_numbers(self) -> "TransactionInput":
        numeric_fields = (
            self.amount,
            self.oldbalanceOrg,
            self.newbalanceOrig,
            self.oldbalanceDest,
            self.newbalanceDest,
        )
        if any(v != v for v in numeric_fields):  # NaN check
            raise ValueError("Numeric transaction fields must not be NaN.")
        return self


class RiskSignal(BaseModel):
    """Human-readable risk indicator derived from transaction structure."""

    code: str
    severity: Literal["info", "warning", "high"]
    title: str
    detail: str


class EngineeredFeatures(BaseModel):
    """Derived features computed identically to notebook preprocessing."""

    balanceDiffOrig: float
    balanceDiffDest: float
    zeroAfterTransfer: bool


class PredictionResponse(BaseModel):
    """Single-transaction fraud prediction output."""

    is_fraud: bool
    prediction_label: Literal["Fraud", "Legitimate"]
    fraud_probability: float
    risk_score: int
    risk_tier: RiskTier
    threshold_used: float
    model_id: str
    model_name: str
    engineered_features: EngineeredFeatures
    risk_signals: list[RiskSignal]
    comparison_probability: Optional[float] = None
    comparison_model_name: Optional[str] = None
    latency_ms: float


class BatchTransactionResult(BaseModel):
    """Prediction row returned from batch CSV screening."""

    row_index: int
    type: str
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    balanceDiffOrig: float
    balanceDiffDest: float
    nameOrig: Optional[str] = None
    nameDest: Optional[str] = None
    actual_is_fraud: Optional[int] = None
    is_fraud: bool
    fraud_probability: float
    risk_tier: RiskTier


class BatchSummary(BaseModel):
    """Aggregate summary statistics for a batch CSV run."""

    total_transactions: int
    flagged_fraud_count: int
    legitimate_count: int
    fraud_rate_percent: float
    flagged_amount_total: float
    average_probability: float
    model_id: str
    model_name: str
    threshold_used: float
    latency_ms: float
    matched_ground_truth: Optional[int] = None
    ground_truth_total: Optional[int] = None


class BatchPredictionResponse(BaseModel):
    """Complete response for batch CSV screening."""

    summary: BatchSummary
    results: list[BatchTransactionResult]
