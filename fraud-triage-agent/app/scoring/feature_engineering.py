"""Feature engineering for fraud scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd


MERCHANT_RISK_MAP = {
    "electronics": 0.72,
    "gaming": 0.67,
    "travel": 0.61,
    "digital_goods": 0.64,
    "retail": 0.32,
    "grocery": 0.15,
    "utilities": 0.22,
}


def _haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    r = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return r * c


class FeatureEngineer:
    """Build vectorized fraud features from transaction data."""

    feature_columns: list[str] = [
        "amount",
        "amount_log",
        "velocity_score_1h",
        "user_avg_amount_5",
        "user_std_amount_5",
        "behavior_deviation_z",
        "geo_distance_km",
        "geo_mismatch",
        "device_risk",
        "merchant_risk",
        "chargeback_history_count",
        "account_age_days",
    ]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        required = {
            "transaction_id",
            "user_id",
            "timestamp",
            "amount",
            "user_country",
            "transaction_country",
            "user_home_lat",
            "user_home_lon",
            "transaction_lat",
            "transaction_lon",
            "device_trust_score",
            "merchant_category",
            "chargeback_history_count",
            "account_age_days",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df = frame.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

        df["amount_log"] = np.log1p(df["amount"].clip(lower=0))

        user_groups = df.groupby("user_id", group_keys=False)
        df["prev_timestamp"] = user_groups["timestamp"].shift(1)
        seconds_since_prev = (df["timestamp"] - df["prev_timestamp"]).dt.total_seconds().fillna(999999.0)
        df["velocity_score_1h"] = np.clip(3600.0 / (seconds_since_prev + 1.0), 0.0, 30.0)

        rolling_mean = user_groups["amount"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        rolling_std = user_groups["amount"].transform(lambda s: s.shift(1).rolling(5, min_periods=2).std())
        df["user_avg_amount_5"] = rolling_mean.fillna(df["amount"].median())
        df["user_std_amount_5"] = rolling_std.fillna(df["amount"].std(ddof=0) or 1.0).replace(0, 1.0)
        df["behavior_deviation_z"] = np.abs(df["amount"] - df["user_avg_amount_5"]) / df["user_std_amount_5"]

        df["geo_distance_km"] = _haversine_km(
            df["user_home_lat"],
            df["user_home_lon"],
            df["transaction_lat"],
            df["transaction_lon"],
        )
        df["geo_mismatch"] = (df["user_country"] != df["transaction_country"]).astype(float)
        df["device_risk"] = 1.0 - df["device_trust_score"].clip(0, 1)
        df["merchant_risk"] = df["merchant_category"].map(MERCHANT_RISK_MAP).fillna(0.45)

        return df

    def get_feature_matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        engineered = self.transform(frame)
        return engineered[self.feature_columns]
