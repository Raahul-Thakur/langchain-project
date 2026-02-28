from __future__ import annotations

import pandas as pd

from app.scoring.feature_engineering import FeatureEngineer


def test_feature_engineering_generates_expected_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "transaction_id": "T1",
                "user_id": "U1",
                "timestamp": "2025-01-01T10:00:00Z",
                "amount": 100.0,
                "currency": "USD",
                "merchant_id": "M1",
                "merchant_category": "electronics",
                "user_country": "US",
                "transaction_country": "US",
                "user_home_lat": 40.0,
                "user_home_lon": -73.0,
                "transaction_lat": 40.1,
                "transaction_lon": -73.1,
                "device_trust_score": 0.8,
                "chargeback_history_count": 0,
                "account_age_days": 400,
            },
            {
                "transaction_id": "T2",
                "user_id": "U1",
                "timestamp": "2025-01-01T10:10:00Z",
                "amount": 250.0,
                "currency": "USD",
                "merchant_id": "M2",
                "merchant_category": "gaming",
                "user_country": "US",
                "transaction_country": "CA",
                "user_home_lat": 40.0,
                "user_home_lon": -73.0,
                "transaction_lat": 45.4,
                "transaction_lon": -75.7,
                "device_trust_score": 0.3,
                "chargeback_history_count": 1,
                "account_age_days": 400,
            },
        ]
    )

    engineer = FeatureEngineer()
    features = engineer.get_feature_matrix(df)

    assert set(engineer.feature_columns).issubset(set(features.columns))
    assert features["velocity_score_1h"].iloc[1] > 0
    assert features["geo_mismatch"].iloc[1] == 1.0
