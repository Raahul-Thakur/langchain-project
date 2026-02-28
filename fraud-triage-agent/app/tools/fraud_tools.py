"""Internal metric tools for the QA agent."""

from __future__ import annotations

import pandas as pd


class FraudTools:
    """Utility functions that expose computed fraud metrics for agent responses."""

    @staticmethod
    def compare_to_user_history(transactions: pd.DataFrame, user_id: str, amount: float) -> dict[str, float]:
        hist = transactions[transactions["user_id"] == user_id]
        if hist.empty:
            return {
                "user_txn_count": 0.0,
                "user_avg_amount": 0.0,
                "user_median_amount": 0.0,
                "amount_vs_avg_ratio": 0.0,
            }
        user_avg = float(hist["amount"].mean())
        return {
            "user_txn_count": float(len(hist)),
            "user_avg_amount": user_avg,
            "user_median_amount": float(hist["amount"].median()),
            "amount_vs_avg_ratio": float(amount / user_avg) if user_avg > 0 else 0.0,
        }

    @staticmethod
    def velocity_snapshot(transactions: pd.DataFrame, user_id: str, as_of: pd.Timestamp) -> dict[str, float]:
        user_df = transactions[transactions["user_id"] == user_id].copy()
        if user_df.empty:
            return {"txn_last_1h": 0.0, "txn_last_24h": 0.0}
        user_df["timestamp"] = pd.to_datetime(user_df["timestamp"], utc=True)
        last_1h = user_df[(user_df["timestamp"] <= as_of) & (user_df["timestamp"] >= as_of - pd.Timedelta(hours=1))]
        last_24h = user_df[(user_df["timestamp"] <= as_of) & (user_df["timestamp"] >= as_of - pd.Timedelta(hours=24))]
        return {"txn_last_1h": float(len(last_1h)), "txn_last_24h": float(len(last_24h))}

    @staticmethod
    def first_party_fraud_likelihood(chargeback_history: int, behavior_deviation_z: float) -> str:
        if chargeback_history >= 3 and behavior_deviation_z < 2.0:
            return "moderate"
        if chargeback_history >= 1 and behavior_deviation_z < 1.5:
            return "low_to_moderate"
        if behavior_deviation_z >= 2.5:
            return "low"
        return "unknown"
