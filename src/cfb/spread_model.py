"""CFB Spread Model - Gradient-boosted regression for spread and total predictions.

This module implements Level 2 predictions: point spread and total points
with over/under probabilities for college football games.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from xgboost import XGBRegressor

from src.exceptions import InsufficientDataError, NotFittedError


class CFBSpreadModel:
    """Gradient-boosted regression for spread and total predictions.

    Uses two separate XGBRegressor models: one for predicting the point spread
    and one for predicting total points. Over/under probabilities are computed
    using a normal CDF based on the residual standard deviation from training.

    Attributes:
        MIN_TRAINING_SAMPLES: Minimum number of training samples required (50).
    """

    MIN_TRAINING_SAMPLES = 50

    # Over/under probability thresholds
    _THRESHOLDS = [40.5, 50.5, 60.5]

    def __init__(self) -> None:
        """Initialize the spread model with two XGBRegressor instances."""
        self._spread_model = XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            objective="reg:squarederror",
            random_state=42,
        )
        self._total_model = XGBRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            objective="reg:squarederror",
            random_state=42,
        )
        self._is_fitted: bool = False
        self._residual_std: float = 10.0  # Default; updated after training

    def train(
        self,
        features: pd.DataFrame,
        spreads: pd.Series,
        totals: pd.Series,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        """Train regression models for spread and total.

        Args:
            features: DataFrame of matchup features (one row per game).
            spreads: Series of actual point spreads (home_score - away_score).
            totals: Series of actual total points (home_score + away_score).
            sample_weights: Optional array of sample weights. Use recency
                weighting (2.0 for most recent season, 1.0 for older).

        Raises:
            InsufficientDataError: If fewer than 50 samples are provided.
        """
        n_samples = len(features)
        if n_samples < self.MIN_TRAINING_SAMPLES:
            raise InsufficientDataError(
                f"CFBSpreadModel requires at least {self.MIN_TRAINING_SAMPLES} "
                f"training samples, got {n_samples}."
            )

        # Train spread model
        self._spread_model.fit(
            features,
            spreads,
            sample_weight=sample_weights,
        )

        # Train total model
        self._total_model.fit(
            features,
            totals,
            sample_weight=sample_weights,
        )

        # Compute residual standard deviation from training predictions
        # Used for over/under probability estimation
        predicted_totals = self._total_model.predict(features)
        residuals = totals.values - predicted_totals
        self._residual_std = max(float(np.std(residuals)), 1.0)

        self._is_fitted = True

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict spread, total, and over/under probabilities.

        Args:
            features: DataFrame of matchup features (one row per game to predict).

        Returns:
            DataFrame with columns:
                - predicted_spread: float, rounded to 1 decimal place.
                  Positive means home team favored, negative means away favored.
                - predicted_total: float in [0, 150], rounded to 1 decimal place.
                - over_40_5_prob: float in [0, 1], probability total > 40.5
                - over_50_5_prob: float in [0, 1], probability total > 50.5
                - over_60_5_prob: float in [0, 1], probability total > 60.5

        Raises:
            NotFittedError: If predict is called before train.
        """
        if not self._is_fitted:
            raise NotFittedError(
                "CFBSpreadModel must be trained before making predictions. "
                "Call train() first."
            )

        # Predict raw values (XGBoost returns float32; cast to float64 for precision)
        raw_spreads = self._spread_model.predict(features).astype(np.float64)
        raw_totals = self._total_model.predict(features).astype(np.float64)

        # Round spread to 1 decimal place
        predicted_spread = np.round(raw_spreads, 1)

        # Clamp total to [0, 150] and round to 1 decimal place
        predicted_total = np.clip(raw_totals, 0.0, 150.0)
        predicted_total = np.round(predicted_total, 1)

        # Compute over/under probabilities using normal CDF
        # P(total > threshold) = 1 - CDF((threshold - predicted_total) / std)
        # Equivalently: CDF((predicted_total - threshold) / std)
        over_probs = {}
        for threshold in self._THRESHOLDS:
            z_scores = (predicted_total - threshold) / self._residual_std
            probs = norm.cdf(z_scores)
            # Clip to [0, 1] for safety (norm.cdf should already be in range)
            probs = np.clip(probs, 0.0, 1.0)
            col_name = f"over_{str(threshold).replace('.', '_')}_prob"
            over_probs[col_name] = probs

        # Build result DataFrame
        result = pd.DataFrame(
            {
                "predicted_spread": predicted_spread,
                "predicted_total": predicted_total,
                "over_40_5_prob": over_probs["over_40_5_prob"],
                "over_50_5_prob": over_probs["over_50_5_prob"],
                "over_60_5_prob": over_probs["over_60_5_prob"],
            },
            index=features.index,
        )

        return result
