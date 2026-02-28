from __future__ import annotations

import pandas as pd

from app.explanations.engine import RiskExplanationEngine
from app.scoring.model import FraudRiskScorer, build_synthetic_training_data


def test_explanation_contains_ranked_factors() -> None:
    data = build_synthetic_training_data(size=400)
    scorer = FraudRiskScorer()
    scorer.train(data)

    single = data.head(1)
    feature_row = scorer.engineer.get_feature_matrix(single).iloc[0]
    explanation = RiskExplanationEngine().explain(
        transaction_id=str(single.iloc[0]["transaction_id"]),
        feature_row=feature_row,
        coefficients=scorer.model_coefficients(),
    )

    assert explanation.transaction_id == str(single.iloc[0]["transaction_id"])
    assert len(explanation.top_factors) > 0
    contributions = [abs(x.contribution) for x in explanation.top_factors]
    assert contributions == sorted(contributions, reverse=True)
