"""Unit and integration tests for backend model inference and FastAPI endpoints."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import app
from backend.config import SAMPLE_DATA_DIR
from backend.model_service import compute_engineered_features, model_service
from backend.schemas import TransactionInput


class TestModelService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        model_service.load_models()

    def test_models_loaded(self) -> None:
        self.assertIn("random_forest", model_service.models)
        self.assertIn("logistic_regression", model_service.models)

    def test_engineered_features(self) -> None:
        feats = compute_engineered_features("TRANSFER", 181.0, 0.0, 0.0, 0.0)
        self.assertEqual(feats.balanceDiffOrig, 181.0)
        self.assertEqual(feats.balanceDiffDest, 0.0)
        self.assertTrue(feats.zeroAfterTransfer)

        payment_feats = compute_engineered_features("PAYMENT", 181.0, 0.0, 0.0, 0.0)
        self.assertFalse(payment_feats.zeroAfterTransfer)

    def test_predict_fraud_and_legit(self) -> None:
        fraud_tx = TransactionInput(
            type="TRANSFER",
            amount=181.0,
            oldbalanceOrg=181.0,
            newbalanceOrig=0.0,
            oldbalanceDest=0.0,
            newbalanceDest=0.0,
            model_id="random_forest",
            threshold=0.5,
        )
        res_fraud = model_service.predict_single(fraud_tx)
        self.assertTrue(res_fraud.is_fraud)
        self.assertGreater(res_fraud.fraud_probability, 0.8)
        self.assertEqual(res_fraud.risk_tier, "CRITICAL")
        self.assertIsNotNone(res_fraud.comparison_probability)

        legit_tx = TransactionInput(
            type="PAYMENT",
            amount=9839.64,
            oldbalanceOrg=170136.0,
            newbalanceOrig=160296.36,
            oldbalanceDest=0.0,
            newbalanceDest=0.0,
            model_id="random_forest",
            threshold=0.5,
        )
        res_legit = model_service.predict_single(legit_tx)
        self.assertFalse(res_legit.is_fraud)
        self.assertLess(res_legit.fraud_probability, 0.1)
        self.assertEqual(res_legit.risk_tier, "LOW")

    def test_batch_csv_scoring(self) -> None:
        csv_path = SAMPLE_DATA_DIR / "sample_transactions.csv"
        csv_bytes = csv_path.read_bytes()
        batch_res = model_service.predict_batch_csv(csv_bytes, model_id="random_forest", threshold=0.5)
        self.assertEqual(batch_res.summary.total_transactions, 12)
        self.assertGreaterEqual(batch_res.summary.flagged_fraud_count, 4)
        self.assertEqual(batch_res.summary.ground_truth_total, 12)


class TestApiEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)

    def test_health_and_metadata(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        models = self.client.get("/api/models")
        self.assertEqual(models.status_code, 200)
        data = models.json()
        self.assertEqual(len(data["deployed_models"]), 2)
        self.assertEqual(len(data["notebook_benchmarks"]), 5)

        samples = self.client.get("/api/samples")
        self.assertEqual(samples.status_code, 200)
        self.assertGreaterEqual(len(samples.json()["presets"]), 5)

    def test_frontend_served_at_root(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Online Payment Fraud Detection", resp.text)

    def test_predict_endpoint_validation_and_inference(self) -> None:
        resp = self.client.post(
            "/api/predict",
            json={
                "type": "CASH_OUT",
                "amount": 181.0,
                "oldbalanceOrg": 181.0,
                "newbalanceOrig": 0.0,
                "oldbalanceDest": 21182.0,
                "newbalanceDest": 0.0,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["is_fraud"])
        self.assertEqual(body["prediction_label"], "Fraud")

        bad = self.client.post(
            "/api/predict",
            json={
                "type": "INVALID_TYPE",
                "amount": -5,
                "oldbalanceOrg": 0,
                "newbalanceOrig": 0,
                "oldbalanceDest": 0,
                "newbalanceDest": 0,
            },
        )
        self.assertEqual(bad.status_code, 422)

    def test_batch_upload_endpoint(self) -> None:
        csv_path = Path(SAMPLE_DATA_DIR) / "sample_transactions.csv"
        with csv_path.open("rb") as fh:
            resp = self.client.post(
                "/api/predict/batch",
                files={"file": ("sample_transactions.csv", fh, "text/csv")},
                data={"model_id": "random_forest", "threshold": "0.5"},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["summary"]["total_transactions"], 12)
        self.assertEqual(len(body["results"]), 12)


if __name__ == "__main__":
    unittest.main()
