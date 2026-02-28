from __future__ import annotations

from app.scoring.model import FraudRiskScorer, build_synthetic_training_data


def test_scoring_pipeline_outputs_valid_probabilities() -> None:
    data = build_synthetic_training_data(size=600)
    scorer = FraudRiskScorer()
    scorer.train(data)

    sample = data.sample(10, random_state=1).reset_index(drop=True)
    results = scorer.score(sample)

    assert len(results) == 10
    assert all(0.0 <= r.risk_score <= 1.0 for r in results)
