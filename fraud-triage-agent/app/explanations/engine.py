"""Model explanation engine using coefficient-based contributions."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from app.models.schemas import ExplanationFactor, ExplanationResult


_FACTOR_TEXT = {
    "amount": "Transaction amount is high compared with typical approved traffic.",
    "amount_log": "Log-scaled amount indicates magnitude outlier.",
    "velocity_score_1h": "Recent transaction velocity is elevated.",
    "user_avg_amount_5": "User rolling average suggests behavior shift.",
    "user_std_amount_5": "Low historical variance can amplify this deviation.",
    "behavior_deviation_z": "Transaction deviates materially from user history.",
    "geo_distance_km": "Transaction occurred far from the user home location.",
    "geo_mismatch": "Country mismatch between user profile and transaction.",
    "device_risk": "Device trust characteristics indicate elevated risk.",
    "merchant_risk": "Merchant category has higher historical fraud tendency.",
    "chargeback_history_count": "Prior chargeback history contributes to risk.",
    "account_age_days": "Younger account tenure is associated with higher risk.",
}


class RiskExplanationEngine:
    """Create structured top-factor explanations for a scored transaction."""

    def explain(
        self,
        transaction_id: str,
        feature_row: pd.Series,
        coefficients: dict[str, float],
        top_k: int = 5,
    ) -> ExplanationResult:
        factors: list[ExplanationFactor] = []
        for feature, value in feature_row.to_dict().items():
            coef = coefficients.get(feature, 0.0)
            contribution = float(coef * float(value))
            if contribution == 0:
                continue
            factors.append(
                ExplanationFactor(
                    feature=feature,
                    value=float(value),
                    contribution=contribution,
                    direction="increase" if contribution > 0 else "decrease",
                    description=_FACTOR_TEXT.get(feature, "Model-derived feature contribution."),
                )
            )

        factors = sorted(factors, key=lambda x: abs(x.contribution), reverse=True)[:top_k]
        return ExplanationResult(
            transaction_id=transaction_id,
            top_factors=factors,
            disclaimer=(
                "Explanations are approximate model-factor contributions for decision support; "
                "they are not causal proof and must be reviewed by an investigator."
            ),
        )

    @staticmethod
    def explanation_consistency(explanations: Iterable[ExplanationResult]) -> float:
        explanations_list = list(explanations)
        if len(explanations_list) < 2:
            return 1.0
        top_sets = [set(f.feature for f in e.top_factors[:3]) for e in explanations_list]
        base = top_sets[0]
        overlaps = [len(base.intersection(s)) / max(1, len(base.union(s))) for s in top_sets[1:]]
        return float(sum(overlaps) / len(overlaps))
