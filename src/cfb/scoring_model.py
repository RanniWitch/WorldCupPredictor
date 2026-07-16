"""CFB Scoring Model - Half-by-half scoring distribution model.

This module implements Level 3 predictions: half-by-half scoring breakdowns
with confidence intervals for college football games. It uses historical
first-half to second-half scoring ratios per team, with conference-average
and 50/50 fallbacks for teams with insufficient data.
"""

import logging
import math

import numpy as np
import pandas as pd

from src.cfb.team_mapping import CONFERENCES
from src.exceptions import InsufficientDataError, NotFittedError

logger = logging.getLogger(__name__)


class CFBScoringModel:
    """Half-by-half scoring distribution model.

    Uses historical first-half/total scoring ratios per team to predict
    how each team's total score distributes across game halves. Falls back
    to conference averages or a default 50/50 split when team-specific data
    is insufficient.

    Attributes:
        MIN_TRAINING_SAMPLES: Minimum total training rows required (30).
        MIN_TEAM_HALF_GAMES: Minimum games needed for team-specific ratio (10).
        DEFAULT_HALF_RATIO: Fallback ratio when all data is insufficient (0.5).
    """

    MIN_TRAINING_SAMPLES = 30
    MIN_TEAM_HALF_GAMES = 10
    DEFAULT_HALF_RATIO = 0.5  # 50/50 split fallback

    def __init__(self) -> None:
        """Initialize the scoring model with configuration defaults."""
        self._is_fitted: bool = False
        # Per-team: dict mapping team_id -> (mean_ratio, std_ratio, n_games)
        self._team_ratios: dict[str, tuple[float, float, int]] = {}
        # Per-conference: dict mapping conference -> (mean_ratio, std_ratio, n_games)
        self._conference_ratios: dict[str, tuple[float, float, int]] = {}

    def train(self, matches_df: pd.DataFrame) -> None:
        """Fit half-scoring distributions from historical data.

        Computes per-team first_half_ratio = first_half_score / total_score
        from historical data. Also computes per-conference average ratios
        for fallback use.

        Args:
            matches_df: DataFrame with columns: home_team_id, away_team_id,
                home_first_half, away_first_half, home_second_half,
                away_second_half, game_date, season.

        Raises:
            InsufficientDataError: If fewer than 30 samples with half data.
        """
        n_samples = len(matches_df)
        if n_samples < self.MIN_TRAINING_SAMPLES:
            raise InsufficientDataError(
                f"CFBScoringModel requires at least {self.MIN_TRAINING_SAMPLES} "
                f"training samples with half-by-half data, got {n_samples}."
            )

        # Compute per-team ratios from both home and away perspectives
        team_ratios_data: dict[str, list[float]] = {}

        for _, row in matches_df.iterrows():
            home_team = row["home_team_id"]
            away_team = row["away_team_id"]

            home_first = row["home_first_half"]
            home_second = row["home_second_half"]
            away_first = row["away_first_half"]
            away_second = row["away_second_half"]

            home_total = home_first + home_second
            away_total = away_first + away_second

            # Only compute ratio when total > 0 (avoid division by zero)
            if home_total > 0:
                home_ratio = home_first / home_total
                team_ratios_data.setdefault(home_team, []).append(home_ratio)

            if away_total > 0:
                away_ratio = away_first / away_total
                team_ratios_data.setdefault(away_team, []).append(away_ratio)

        # Store per-team stats: (mean, std, n_games)
        self._team_ratios = {}
        for team_id, ratios in team_ratios_data.items():
            arr = np.array(ratios)
            self._team_ratios[team_id] = (
                float(np.mean(arr)),
                float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                len(arr),
            )

        # Compute per-conference average ratios
        conference_ratios_data: dict[str, list[float]] = {}
        for team_id, ratios in team_ratios_data.items():
            conference = CONFERENCES.get(team_id)
            if conference:
                conference_ratios_data.setdefault(conference, []).extend(ratios)

        self._conference_ratios = {}
        for conference, ratios in conference_ratios_data.items():
            arr = np.array(ratios)
            self._conference_ratios[conference] = (
                float(np.mean(arr)),
                float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                len(arr),
            )

        self._is_fitted = True

    def _get_team_ratio(self, team_id: str) -> tuple[float, float]:
        """Get the first-half ratio and std for a team, with fallbacks.

        Fallback order:
        1. Team-specific ratio (if >= MIN_TEAM_HALF_GAMES games)
        2. Conference-average ratio (if conference has >= MIN_TEAM_HALF_GAMES games)
        3. DEFAULT_HALF_RATIO (0.5) with std 0.0

        Args:
            team_id: Canonical team identifier.

        Returns:
            Tuple of (mean_ratio, std_ratio).
        """
        # Try team-specific ratio
        if team_id in self._team_ratios:
            mean, std, n_games = self._team_ratios[team_id]
            if n_games >= self.MIN_TEAM_HALF_GAMES:
                return mean, std

        # Try conference-average ratio
        conference = CONFERENCES.get(team_id)
        if conference and conference in self._conference_ratios:
            mean, std, n_games = self._conference_ratios[conference]
            if n_games >= self.MIN_TEAM_HALF_GAMES:
                return mean, std

        # Default 50/50 fallback
        return self.DEFAULT_HALF_RATIO, 0.0

    def predict(
        self,
        home_team_id: str,
        away_team_id: str,
        predicted_total: float,
        predicted_spread: float,
    ) -> dict | None:
        """Predict half-by-half scores with confidence intervals.

        Args:
            home_team_id: Canonical home team identifier.
            away_team_id: Canonical away team identifier.
            predicted_total: Predicted total points from spread model.
            predicted_spread: Predicted point spread from spread model
                (positive = home favored).

        Returns:
            Dict with predicted half scores and 80% confidence intervals,
            or None if predicted_total is unavailable.

            Keys:
                - predicted_home_first_half: int
                - predicted_away_first_half: int
                - predicted_home_second_half: int
                - predicted_away_second_half: int
                - home_first_half_ci: tuple[int, int] (80% CI)
                - away_first_half_ci: tuple[int, int]
                - home_second_half_ci: tuple[int, int]
                - away_second_half_ci: tuple[int, int]

        Raises:
            NotFittedError: If predict is called before train.
        """
        if not self._is_fitted:
            raise NotFittedError(
                "CFBScoringModel must be trained before making predictions. "
                "Call train() first."
            )

        # Skip prediction if total is unavailable
        if predicted_total is None or (
            isinstance(predicted_total, float) and math.isnan(predicted_total)
        ):
            logger.warning(
                "Predicted total is unavailable for %s vs %s. "
                "Skipping half-by-half prediction.",
                home_team_id,
                away_team_id,
            )
            return None

        # Compute each team's predicted total from spread model outputs
        # predicted_home_total = (predicted_total + predicted_spread) / 2
        # predicted_away_total = (predicted_total - predicted_spread) / 2
        predicted_home_total = (predicted_total + predicted_spread) / 2.0
        predicted_away_total = (predicted_total - predicted_spread) / 2.0

        # Ensure non-negative totals
        predicted_home_total = max(predicted_home_total, 0.0)
        predicted_away_total = max(predicted_away_total, 0.0)

        # Get half ratios for each team
        home_ratio, home_std = self._get_team_ratio(home_team_id)
        away_ratio, away_std = self._get_team_ratio(away_team_id)

        # Compute first-half and second-half predictions
        # first_half = round(team_total * ratio)
        # second_half = team_total - first_half (ensures exact sum)
        home_first_half = round(predicted_home_total * home_ratio)
        home_second_half = round(predicted_home_total) - home_first_half

        away_first_half = round(predicted_away_total * away_ratio)
        away_second_half = round(predicted_away_total) - away_first_half

        # Ensure non-negative half scores
        home_first_half = max(home_first_half, 0)
        home_second_half = max(home_second_half, 0)
        away_first_half = max(away_first_half, 0)
        away_second_half = max(away_second_half, 0)

        # Compute 80% confidence intervals
        # 80% CI uses z = 1.2816 (from norm.ppf(0.9))
        z_80 = 1.2816

        home_first_half_ci = self._compute_ci(
            predicted_home_total, home_ratio, home_std, z_80
        )
        home_second_half_ci = self._compute_second_half_ci(
            predicted_home_total, home_first_half_ci
        )

        away_first_half_ci = self._compute_ci(
            predicted_away_total, away_ratio, away_std, z_80
        )
        away_second_half_ci = self._compute_second_half_ci(
            predicted_away_total, away_first_half_ci
        )

        return {
            "predicted_home_first_half": home_first_half,
            "predicted_away_first_half": away_first_half,
            "predicted_home_second_half": home_second_half,
            "predicted_away_second_half": away_second_half,
            "home_first_half_ci": home_first_half_ci,
            "away_first_half_ci": away_first_half_ci,
            "home_second_half_ci": home_second_half_ci,
            "away_second_half_ci": away_second_half_ci,
        }

    def _compute_ci(
        self,
        team_total: float,
        ratio: float,
        std: float,
        z: float,
    ) -> tuple[int, int]:
        """Compute confidence interval for a first-half score.

        Args:
            team_total: Predicted total points for the team.
            ratio: Mean first-half ratio.
            std: Standard deviation of first-half ratio.
            z: Z-score for the desired confidence level.

        Returns:
            Tuple of (lower_bound, upper_bound) as non-negative integers.
        """
        point_estimate = team_total * ratio
        # CI is based on the ratio std applied to the total
        margin = team_total * std * z

        lower = max(0, int(math.floor(point_estimate - margin)))
        upper = max(0, int(math.ceil(point_estimate + margin)))

        # Ensure lower <= point_estimate <= upper
        rounded_point = round(point_estimate)
        lower = min(lower, rounded_point)
        upper = max(upper, rounded_point)

        return (lower, upper)

    def _compute_second_half_ci(
        self,
        team_total: float,
        first_half_ci: tuple[int, int],
    ) -> tuple[int, int]:
        """Compute second-half CI from total and first-half CI.

        Since second_half = total - first_half, the CI is inverted:
        lower_second = total - upper_first
        upper_second = total - lower_first

        Args:
            team_total: Predicted total points for the team.
            first_half_ci: First-half confidence interval (lower, upper).

        Returns:
            Tuple of (lower_bound, upper_bound) as non-negative integers.
        """
        rounded_total = round(team_total)
        lower = max(0, rounded_total - first_half_ci[1])
        upper = max(0, rounded_total - first_half_ci[0])

        return (lower, upper)
