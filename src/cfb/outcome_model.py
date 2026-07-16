"""CFB Outcome Model - XGBoost binary classifier for win/loss prediction.

This module implements Level 1 predictions: binary win/loss outcome with
probabilities for college football games.
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.exceptions import (
    FeatureComputationError,
    InsufficientDataError,
    NotFittedError,
)


class CFBOutcomeModel:
    """XGBoost binary classifier for CFB win/loss prediction.

    Predicts the probability of a home team win vs. away team win for
    college football games. Uses binary classification with no draw class.

    Attributes:
        MIN_TRAINING_SAMPLES: Minimum number of training samples required (50).
    """

    MIN_TRAINING_SAMPLES = 50

    def __init__(self):
        """Initialize the outcome model with XGBClassifier configuration."""
        self._model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
        )
        self._is_fitted: bool = False

    def train(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        """Train the binary classifier on historical CFB game results.

        Labels should be encoded as: 1 = home win, 0 = away win.

        Args:
            features: DataFrame of matchup feature vectors.
            labels: Series of binary labels (1=home win, 0=away win).
            sample_weights: Optional array of sample weights. Typically 2.0
                for current season games, 1.0 for older seasons.

        Raises:
            InsufficientDataError: If fewer than 50 training samples provided.
        """
        if len(features) < self.MIN_TRAINING_SAMPLES:
            raise InsufficientDataError(
                f"Insufficient training data: {len(features)} samples provided, "
                f"minimum {self.MIN_TRAINING_SAMPLES} required."
            )

        self._model.fit(
            features,
            labels,
            sample_weight=sample_weights,
        )
        self._is_fitted = True

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict home win and away win probabilities.

        Args:
            features: DataFrame of matchup feature vectors to predict on.

        Returns:
            DataFrame with columns:
                - home_win_prob: float in [0, 1], rounded to 4 decimal places
                - away_win_prob: float in [0, 1], rounded to 4 decimal places
            Probabilities sum to 1.0 per row.

        Raises:
            NotFittedError: If predict is called before train.
            FeatureComputationError: If features DataFrame is None or empty.
        """
        if not self._is_fitted:
            raise NotFittedError(
                "CFBOutcomeModel has not been trained. Call train() first."
            )

        if features is None or features.empty:
            raise FeatureComputationError(
                "Features unavailable: received None or empty DataFrame for prediction."
            )

        # predict_proba returns array of shape (n_samples, 2)
        # Column 0 = P(class 0) = away win, Column 1 = P(class 1) = home win
        probabilities = self._model.predict_proba(features).astype(np.float64)

        home_win_prob = np.round(probabilities[:, 1], 4)
        away_win_prob = np.round(1.0 - home_win_prob, 4)

        return pd.DataFrame(
            {
                "home_win_prob": home_win_prob,
                "away_win_prob": away_win_prob,
            }
        )

    @staticmethod
    def compute_sample_weights(
        seasons: pd.Series, current_season: int
    ) -> np.ndarray:
        """Compute recency-weighted sample weights for training.

        Assigns 2.0 to games from the current season and 1.0 to games
        from all prior seasons.

        Args:
            seasons: Series of season years for each training sample.
            current_season: The most recent season year to weight at 2.0.

        Returns:
            NumPy array of sample weights.
        """
        weights = np.where(seasons == current_season, 2.0, 1.0)
        return weights
