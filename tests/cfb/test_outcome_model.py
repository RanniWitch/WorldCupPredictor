"""Unit tests for CFBOutcomeModel.

Tests cover the core functionality of the XGBoost binary classifier
for college football win/loss prediction.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings

from src.cfb.outcome_model import CFBOutcomeModel
from src.exceptions import (
    FeatureComputationError,
    InsufficientDataError,
    NotFittedError,
)
from tests.cfb.strategies import cfb_feature_vector


@pytest.fixture
def model():
    """Create a fresh CFBOutcomeModel instance."""
    return CFBOutcomeModel()


@pytest.fixture
def trained_model():
    """Create a trained CFBOutcomeModel instance."""
    model = CFBOutcomeModel()
    np.random.seed(42)
    features = pd.DataFrame(
        np.random.rand(60, 5), columns=["a", "b", "c", "d", "e"]
    )
    labels = pd.Series(np.random.randint(0, 2, 60))
    model.train(features, labels)
    return model


class TestInit:
    """Tests for CFBOutcomeModel initialization."""

    def test_min_training_samples_constant(self, model):
        assert model.MIN_TRAINING_SAMPLES == 50

    def test_initial_state_not_fitted(self, model):
        assert model._is_fitted is False

    def test_model_is_xgb_classifier(self, model):
        from xgboost import XGBClassifier

        assert isinstance(model._model, XGBClassifier)

    def test_model_objective(self, model):
        params = model._model.get_params()
        assert params["objective"] == "binary:logistic"

    def test_model_eval_metric(self, model):
        params = model._model.get_params()
        assert params["eval_metric"] == "logloss"


class TestTrain:
    """Tests for the train method."""

    def test_raises_insufficient_data_below_50(self, model):
        features = pd.DataFrame(np.random.rand(49, 5), columns=list("abcde"))
        labels = pd.Series(np.random.randint(0, 2, 49))
        with pytest.raises(InsufficientDataError) as exc_info:
            model.train(features, labels)
        assert "49" in str(exc_info.value)
        assert "50" in str(exc_info.value)

    def test_raises_insufficient_data_zero_samples(self, model):
        features = pd.DataFrame(columns=list("abcde"))
        labels = pd.Series(dtype=int)
        with pytest.raises(InsufficientDataError):
            model.train(features, labels)

    def test_successful_training_at_exactly_50(self, model):
        np.random.seed(42)
        features = pd.DataFrame(np.random.rand(50, 5), columns=list("abcde"))
        labels = pd.Series(np.random.randint(0, 2, 50))
        model.train(features, labels)
        assert model._is_fitted is True

    def test_successful_training_above_50(self, model):
        np.random.seed(42)
        features = pd.DataFrame(np.random.rand(100, 5), columns=list("abcde"))
        labels = pd.Series(np.random.randint(0, 2, 100))
        model.train(features, labels)
        assert model._is_fitted is True

    def test_training_with_sample_weights(self, model):
        np.random.seed(42)
        features = pd.DataFrame(np.random.rand(60, 5), columns=list("abcde"))
        labels = pd.Series(np.random.randint(0, 2, 60))
        weights = np.array([2.0 if i < 20 else 1.0 for i in range(60)])
        model.train(features, labels, sample_weights=weights)
        assert model._is_fitted is True

    def test_training_without_sample_weights(self, model):
        np.random.seed(42)
        features = pd.DataFrame(np.random.rand(60, 5), columns=list("abcde"))
        labels = pd.Series(np.random.randint(0, 2, 60))
        model.train(features, labels, sample_weights=None)
        assert model._is_fitted is True


class TestPredict:
    """Tests for the predict method."""

    def test_raises_not_fitted_before_train(self, model):
        features = pd.DataFrame(np.random.rand(3, 5), columns=list("abcde"))
        with pytest.raises(NotFittedError):
            model.predict(features)

    def test_raises_feature_error_for_none(self, trained_model):
        with pytest.raises(FeatureComputationError):
            trained_model.predict(None)

    def test_raises_feature_error_for_empty_df(self, trained_model):
        with pytest.raises(FeatureComputationError):
            trained_model.predict(pd.DataFrame())

    def test_returns_dataframe_with_correct_columns(self, trained_model):
        features = pd.DataFrame(
            np.random.rand(5, 5), columns=["a", "b", "c", "d", "e"]
        )
        result = trained_model.predict(features)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["home_win_prob", "away_win_prob"]

    def test_returns_correct_number_of_rows(self, trained_model):
        features = pd.DataFrame(
            np.random.rand(10, 5), columns=["a", "b", "c", "d", "e"]
        )
        result = trained_model.predict(features)
        assert len(result) == 10

    def test_probabilities_sum_to_one(self, trained_model):
        features = pd.DataFrame(
            np.random.rand(20, 5), columns=["a", "b", "c", "d", "e"]
        )
        result = trained_model.predict(features)
        sums = result["home_win_prob"] + result["away_win_prob"]
        assert all(abs(s - 1.0) < 1e-6 for s in sums)

    def test_probabilities_in_valid_range(self, trained_model):
        features = pd.DataFrame(
            np.random.rand(20, 5), columns=["a", "b", "c", "d", "e"]
        )
        result = trained_model.predict(features)
        assert (result["home_win_prob"] >= 0.0).all()
        assert (result["home_win_prob"] <= 1.0).all()
        assert (result["away_win_prob"] >= 0.0).all()
        assert (result["away_win_prob"] <= 1.0).all()

    def test_probabilities_rounded_to_4_decimals(self, trained_model):
        features = pd.DataFrame(
            np.random.rand(10, 5), columns=["a", "b", "c", "d", "e"]
        )
        result = trained_model.predict(features)
        for val in result["home_win_prob"]:
            # Check that value matches its 4-decimal rounded form within fp tolerance
            assert abs(val - round(val, 4)) < 1e-10
        for val in result["away_win_prob"]:
            assert abs(val - round(val, 4)) < 1e-10


class TestComputeSampleWeights:
    """Tests for the static compute_sample_weights method."""

    def test_current_season_gets_weight_2(self):
        seasons = pd.Series([2023, 2023, 2023])
        weights = CFBOutcomeModel.compute_sample_weights(seasons, 2023)
        assert np.array_equal(weights, np.array([2.0, 2.0, 2.0]))

    def test_older_seasons_get_weight_1(self):
        seasons = pd.Series([2021, 2020, 2019])
        weights = CFBOutcomeModel.compute_sample_weights(seasons, 2023)
        assert np.array_equal(weights, np.array([1.0, 1.0, 1.0]))

    def test_mixed_seasons(self):
        seasons = pd.Series([2023, 2022, 2023, 2021, 2023])
        weights = CFBOutcomeModel.compute_sample_weights(seasons, 2023)
        expected = np.array([2.0, 1.0, 2.0, 1.0, 2.0])
        assert np.array_equal(weights, expected)

    def test_returns_numpy_array(self):
        seasons = pd.Series([2023, 2022])
        weights = CFBOutcomeModel.compute_sample_weights(seasons, 2023)
        assert isinstance(weights, np.ndarray)


# =============================================================================
# Property-Based Tests
# =============================================================================

from hypothesis import given, settings
from hypothesis import strategies as st

from src.cfb.spread_model import CFBSpreadModel


# Feature: college-football-predictions, Property 11: Minimum training samples enforcement
class TestMinimumTrainingSamplesEnforcement:
    """Property tests for minimum training samples enforcement.

    **Validates: Requirements 5.4, 5.5**

    For any training dataset with fewer than 50 samples, the CFB_Outcome_Model
    and CFB_Spread_Model SHALL raise InsufficientDataError.
    """

    @given(n_samples=st.integers(min_value=0, max_value=49))
    @settings(max_examples=100)
    def test_outcome_model_raises_insufficient_data_below_50(self, n_samples):
        """CFBOutcomeModel.train raises InsufficientDataError for < 50 samples."""
        model = CFBOutcomeModel()
        features = pd.DataFrame(
            np.random.rand(n_samples, 5), columns=["a", "b", "c", "d", "e"]
        )
        labels = pd.Series(np.random.randint(0, 2, n_samples)) if n_samples > 0 else pd.Series(dtype=int)

        with pytest.raises(InsufficientDataError):
            model.train(features, labels)

    @given(n_samples=st.integers(min_value=0, max_value=49))
    @settings(max_examples=100)
    def test_spread_model_raises_insufficient_data_below_50(self, n_samples):
        """CFBSpreadModel.train raises InsufficientDataError for < 50 samples."""
        model = CFBSpreadModel()
        features = pd.DataFrame(
            np.random.rand(n_samples, 5), columns=["a", "b", "c", "d", "e"]
        )
        spreads = pd.Series(np.random.randn(n_samples)) if n_samples > 0 else pd.Series(dtype=float)
        totals = pd.Series(np.random.uniform(20, 80, n_samples)) if n_samples > 0 else pd.Series(dtype=float)

        with pytest.raises(InsufficientDataError):
            model.train(features, spreads, totals)

    def test_outcome_model_does_not_raise_at_boundary_50(self):
        """CFBOutcomeModel.train does NOT raise InsufficientDataError at exactly 50 samples."""
        np.random.seed(123)
        model = CFBOutcomeModel()
        features = pd.DataFrame(
            np.random.rand(50, 5), columns=["a", "b", "c", "d", "e"]
        )
        labels = pd.Series(np.random.randint(0, 2, 50))

        # Should not raise
        model.train(features, labels)
        assert model._is_fitted is True

    def test_spread_model_does_not_raise_at_boundary_50(self):
        """CFBSpreadModel.train does NOT raise InsufficientDataError at exactly 50 samples."""
        np.random.seed(123)
        model = CFBSpreadModel()
        features = pd.DataFrame(
            np.random.rand(50, 5), columns=["a", "b", "c", "d", "e"]
        )
        spreads = pd.Series(np.random.randn(50))
        totals = pd.Series(np.random.uniform(20, 80, 50))

        # Should not raise
        model.train(features, spreads, totals)
        assert model._is_fitted is True



# --- Module-level trained model for property tests ---
# Train once with synthetic data (60 samples) for all property tests to reuse.

def _create_trained_model_for_properties():
    """Create and train a model with synthetic data for property tests."""
    model = CFBOutcomeModel()
    np.random.seed(123)
    # 60 samples with 22 features matching the cfb_feature_vector schema
    feature_columns = [
        "home_win_rate", "home_ppg_scored", "home_ppg_allowed",
        "home_recent_win_rate", "home_recent_ppg_scored", "home_recent_ppg_allowed",
        "home_strength_of_schedule", "home_ranking", "home_conference_ooc_win_rate",
        "away_win_rate", "away_ppg_scored", "away_ppg_allowed",
        "away_recent_win_rate", "away_recent_ppg_scored", "away_recent_ppg_allowed",
        "away_strength_of_schedule", "away_ranking", "away_conference_ooc_win_rate",
        "home_field_advantage", "h2h_win_rate", "conference_strength_diff",
        "ranking_gap",
    ]
    features = pd.DataFrame(
        np.random.rand(60, 22), columns=feature_columns
    )
    labels = pd.Series(np.random.randint(0, 2, 60))
    model.train(features, labels)
    return model


_PROPERTY_MODEL = _create_trained_model_for_properties()


# Feature: college-football-predictions, Property 10: Win/loss probability invariant
class TestWinLossProbabilityInvariant:
    """Property tests for win/loss probability invariant.

    **Validates: Requirements 5.1, 5.2**

    For any valid feature vector input to the CFB_Outcome_Model, the predicted
    home_win_prob and away_win_prob SHALL each be in the range [0.0, 1.0] and
    SHALL sum to exactly 1.0 (within floating-point tolerance of 1e-6), with
    values rounded to 4 decimal places.
    """

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_home_win_prob_in_range(self, feature_vec):
        """home_win_prob is in [0, 1] for any valid feature vector."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        home_prob = result["home_win_prob"].iloc[0]
        assert 0.0 <= home_prob <= 1.0, (
            f"home_win_prob {home_prob} not in [0, 1]"
        )

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_away_win_prob_in_range(self, feature_vec):
        """away_win_prob is in [0, 1] for any valid feature vector."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        away_prob = result["away_win_prob"].iloc[0]
        assert 0.0 <= away_prob <= 1.0, (
            f"away_win_prob {away_prob} not in [0, 1]"
        )

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_probabilities_sum_to_one(self, feature_vec):
        """home_win_prob + away_win_prob == 1.0 within tolerance 1e-6."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        home_prob = result["home_win_prob"].iloc[0]
        away_prob = result["away_win_prob"].iloc[0]
        total = home_prob + away_prob
        assert abs(total - 1.0) < 1e-6, (
            f"Probabilities sum to {total}, expected 1.0 (tolerance 1e-6)"
        )

    @given(feature_vec=cfb_feature_vector())
    @settings(max_examples=100)
    def test_probabilities_rounded_to_4_decimal_places(self, feature_vec):
        """Both probabilities are rounded to 4 decimal places."""
        features_df = pd.DataFrame([feature_vec])
        result = _PROPERTY_MODEL.predict(features_df)
        home_prob = result["home_win_prob"].iloc[0]
        away_prob = result["away_win_prob"].iloc[0]
        # A value rounded to 4 decimals should equal itself when rounded again
        assert abs(home_prob - round(home_prob, 4)) < 1e-10, (
            f"home_win_prob {home_prob} not rounded to 4 decimal places"
        )
        assert abs(away_prob - round(away_prob, 4)) < 1e-10, (
            f"away_win_prob {away_prob} not rounded to 4 decimal places"
        )
