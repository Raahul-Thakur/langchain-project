"""Model training and risk scoring pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import settings
from app.models.schemas import RiskScoreResult
from app.scoring.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ModelArtifacts:
    pipeline: Pipeline
    feature_names: list[str]
    model_version: str = "baseline_lr_v1"


class FraudRiskScorer:
    """Trains and scores transactions with a baseline logistic regression model."""

    def __init__(self) -> None:
        self.engineer = FeatureEngineer()
        self.artifacts: ModelArtifacts | None = None

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=800, class_weight="balanced", random_state=42)),
            ]
        )

    def train(self, transactions: pd.DataFrame, target_col: str = "is_fraud_label") -> dict[str, float]:
        if target_col not in transactions.columns:
            raise ValueError(f"Missing target column: {target_col}")

        features = self.engineer.get_feature_matrix(transactions)
        target = transactions[target_col].astype(int)
        x_train, x_test, y_train, y_test = train_test_split(
            features, target, test_size=0.25, random_state=42, stratify=target
        )

        pipeline = self._build_pipeline()
        pipeline.fit(x_train, y_train)
        preds = pipeline.predict(x_test)
        precision = float(precision_score(y_test, preds, zero_division=0))
        recall = float(recall_score(y_test, preds, zero_division=0))

        self.artifacts = ModelArtifacts(
            pipeline=pipeline,
            feature_names=list(features.columns),
        )
        logger.info("Model trained | precision=%.4f recall=%.4f", precision, recall)
        return {"precision": precision, "recall": recall}

    def ensure_trained(self, transactions: pd.DataFrame) -> None:
        if self.artifacts is None:
            self.train(transactions)

    def score(self, transactions: pd.DataFrame) -> list[RiskScoreResult]:
        if self.artifacts is None:
            raise RuntimeError("Model not trained. Call train() before score().")

        matrix = self.engineer.get_feature_matrix(transactions)
        probs = self.artifacts.pipeline.predict_proba(matrix)[:, 1]

        results: list[RiskScoreResult] = []
        for txn_id, prob in zip(transactions["transaction_id"].astype(str), probs):
            results.append(
                RiskScoreResult(
                    transaction_id=txn_id,
                    risk_score=float(np.clip(prob, 0.0, 1.0)),
                    high_risk_flag=bool(prob >= settings.high_risk_threshold),
                    model_version=self.artifacts.model_version,
                )
            )
        return results

    def model_coefficients(self) -> dict[str, float]:
        if self.artifacts is None:
            raise RuntimeError("Model artifacts unavailable.")
        clf = self.artifacts.pipeline.named_steps["clf"]
        coefs = clf.coef_[0]
        return {name: float(value) for name, value in zip(self.artifacts.feature_names, coefs)}

    def predict_score_single(self, transaction: pd.DataFrame) -> RiskScoreResult:
        return self.score(transaction)[0]


def build_synthetic_training_data(size: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    user_count = max(100, size // 4)
    users = [f"U{u:05d}" for u in range(user_count)]
    categories = ["electronics", "gaming", "travel", "digital_goods", "retail", "grocery", "utilities"]
    countries = ["US", "CA", "GB", "DE", "IN", "BR"]

    rows: list[dict[str, Any]] = []
    base_ts = pd.Timestamp("2025-01-01T00:00:00Z")
    for i in range(size):
        user = users[rng.integers(0, len(users))]
        amount = float(np.exp(rng.normal(3.5, 1.1)))
        user_country = countries[rng.integers(0, len(countries))]
        txn_country = countries[rng.integers(0, len(countries))]
        merchant_category = categories[rng.integers(0, len(categories))]
        device_trust = float(np.clip(rng.beta(2.5, 1.8), 0, 1))
        chargeback_hist = int(rng.poisson(0.7))
        account_age = int(rng.integers(1, 1200))
        txn_lat = float(rng.uniform(-70, 70))
        txn_lon = float(rng.uniform(-170, 170))
        home_lat = float(txn_lat + rng.normal(0, 10))
        home_lon = float(txn_lon + rng.normal(0, 10))

        fraud_logit = (
            0.0035 * amount
            + 0.7 * (1 if txn_country != user_country else 0)
            + 1.2 * (1 - device_trust)
            + 0.35 * chargeback_hist
            + (0.6 if merchant_category in {"electronics", "gaming", "digital_goods"} else 0.0)
            - 0.0009 * account_age
            - 2.6
        )
        fraud_prob = 1.0 / (1.0 + np.exp(-fraud_logit))
        label = int(rng.random() < fraud_prob)

        rows.append(
            {
                "transaction_id": f"TXN{i:06d}",
                "user_id": user,
                "timestamp": base_ts + pd.Timedelta(minutes=int(rng.integers(0, 90 * 24 * 60))),
                "amount": amount,
                "currency": "USD",
                "merchant_id": f"M{rng.integers(1, 240):04d}",
                "merchant_category": merchant_category,
                "user_country": user_country,
                "transaction_country": txn_country,
                "user_home_lat": home_lat,
                "user_home_lon": home_lon,
                "transaction_lat": txn_lat,
                "transaction_lon": txn_lon,
                "device_trust_score": device_trust,
                "chargeback_history_count": chargeback_hist,
                "account_age_days": account_age,
                "is_fraud_label": label,
            }
        )

    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
