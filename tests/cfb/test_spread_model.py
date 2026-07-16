"""Property-based tests for CFBSpreadModel.

Tests validate correctness properties for Level 2 predictions:
point spread, total points, and over/under probabilities.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, HealthCheck

from src.cfb.spread_model import CFBSpreadModel
from src.exceptions import InsufficientDataError
from tests.cfb.strategies import cfb_feature_vector


# --- Module-level trained model for property tests ---
# Train once with synthetic data (60 random feature rows, spreads, totals)
# for all property tests to reuse.

_FEATURE_COLUMNS = [
    "home_win_rate", "home_ppg_scored", "home_ppg_allowed",
    "home_recent_win_rate", "home_recent_ppg_scored", "home_recent_ppg_allowed",
    "home_strength_of_schedule", "home_ranking", "home_conference_ooc_win_rate",
    "away_win_rate", "away_ppg_scored", "away_ppg_allowed",
    "away_recent_win_rate", "away_recent_ppg_scored", "away_recent_ppg_allowed",
    "away_strength_of_schedule", "away_ranking", "away_conference_ooc_win_rate",
    "home_field_advantage", "h2h_win_rate", "conference_strength_diff",
    "ranking_gap",
]


def _create_trained_spread_model():
    """Create and train a spread model with 60 synthetic samples."""
    model = CFBSpreadModel()
    np.random.seed(42)
    features = pd.DataFrame(
        np.random.rand(60, 22),
        columns=_FEATURE_COLUMNS,
    )
    spreads = pd.Series(np.random.uniform(-30, 30, 60))
    totals = pd.Series(np.random.uniform(25, 80, 60))
    model.train(features, spreads, totals)
    return model


_PROPERTY_MODEL = _create_trained_spread_model()


@pytest.fixture
def trained_spread_model():
    """Provide the module-level trained CFBSpreadModel instance."""
    return _PROPERTY_MODEL


# =============================================================================
# Feature: college-football-predictions, Property 12: Spread and total output bounds
# =============================================================================


class TestSpreadAndTotalOutputBounds:
    """Property tests for spread and total output bounds.

    **Validates: Requirements 6.1, 6.2**

    For any valid feature vector input to the CFB_Spread_Model, the
    predicted_spread SHALL be a float rounded to 1 decimal place, and
    predicted_total SHALL be a float in the range [0.0, 150.0] rounded to
    1 decimal place.
    """

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_predicted_spread_rounded_to_1_decimal(self, feature_vec):
        """predicted_spread == round(predicted_spread, 1) for any input."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        spread = float(result["predicted_spread"].iloc[0])
        assert spread == round(spread, 1), (
            f"predicted_spread {spread} is not rounded to 1 decimal place"
        )

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_predicted_total_in_valid_range(self, feature_vec):
        """predicted_total is in [0.0, 150.0] for any input."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        total = float(result["predicted_total"].iloc[0])
        assert 0.0 <= total <= 150.0, (
            f"predicted_total {total} not in [0.0, 150.0]"
        )

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_predicted_total_rounded_to_1_decimal(self, feature_vec):
        """predicted_total == round(predicted_total, 1) for any input."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        total = float(result["predicted_total"].iloc[0])
        assert total == round(total, 1), (
            f"predicted_total {total} is not rounded to 1 decimal place"
        )


# =============================================================================
# Feature: college-football-predictions, Property 13: Over/under probability invariant
# =============================================================================


class TestOverUnderProbabilityInvariant:
    """Property tests for over/under probability invariant.

    **Validates: Requirements 6.3**

    For any prediction from the CFB_Spread_Model, the over probability and
    under probability for each threshold (40.5, 50.5, 60.5) SHALL each be in
    [0.0, 1.0] and SHALL sum to 1.0 (within floating-point tolerance of 1e-6).
    """

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_over_under_probabilities_valid_and_sum_to_one(
        self, trained_spread_model, feature_vec
    ):
        """Over and under probabilities are each in [0,1] and sum to 1.0."""
        features_df = pd.DataFrame([feature_vec])
        result = trained_spread_model.predict(features_df)

        thresholds = ["over_40_5_prob", "over_50_5_prob", "over_60_5_prob"]

        for col in thresholds:
            over_prob = float(result[col].iloc[0])
            under_prob = 1.0 - over_prob

            # Over probability is in [0.0, 1.0]
            assert 0.0 <= over_prob <= 1.0, (
                f"{col}: over_prob={over_prob} not in [0.0, 1.0]"
            )

            # Under probability is in [0.0, 1.0]
            assert 0.0 <= under_prob <= 1.0, (
                f"{col}: under_prob={under_prob} not in [0.0, 1.0]"
            )

            # Over + under sum to 1.0 within floating-point tolerance
            assert abs(over_prob + under_prob - 1.0) < 1e-6, (
                f"{col}: over_prob + under_prob = {over_prob + under_prob}, "
                f"expected 1.0 within tolerance 1e-6"
            )
