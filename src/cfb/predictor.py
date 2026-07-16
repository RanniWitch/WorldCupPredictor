"""CFB Predictor - Orchestrates the full college football prediction pipeline.

This module provides the CFBPredictor class which coordinates data collection,
feature computation, model training, and multilevel predictions through a single
`run(season, week)` entry point.

The pipeline flow:
1. Validate inputs (season, week)
2. Load or fetch game data (cache first, then API, then scraper)
3. Compute team features and Elo ratings
4. Build matchup features for target week games
5. Train all three models with recency-weighted sample weights
6. Produce predictions at all three levels
7. Return sorted DataFrame with CFB_PREDICTION_COLUMNS
"""

import logging

import numpy as np
import pandas as pd

from src.cfb.api_client import CFBAPIClient
from src.cfb.constants import (
    CFB_PREDICTION_COLUMNS,
    MAX_SEASON,
    MAX_WEEK,
    MIN_SEASON,
    MIN_WEEK,
)
from src.cfb.data_pipeline import CFBDataPipeline
from src.cfb.feature_engine import CFBFeatureEngine
from src.cfb.outcome_model import CFBOutcomeModel
from src.cfb.scoring_model import CFBScoringModel
from src.cfb.spread_model import CFBSpreadModel
from src.cfb.web_scraper import CFBWebScraper
from src.exceptions import NoTrainingDataError

logger = logging.getLogger(__name__)


class CFBPredictor:
    """Orchestrates the full CFB prediction pipeline.

    Coordinates data collection from API and web scraping, feature engineering,
    model training with recency weighting, and multilevel predictions (outcome,
    spread/total, and half-by-half scoring).

    Usage:
        predictor = CFBPredictor(api_key="your-api-key")
        predictions = predictor.run(season=2024, week=5)
    """

    def __init__(self, api_key: str):
        """Initialize the predictor with all sub-components.

        Args:
            api_key: Bearer token for the CollegeFootballData.com API.
        """
        self._api_client = CFBAPIClient(api_key)
        self._web_scraper = CFBWebScraper()
        self._data_pipeline = CFBDataPipeline()
        self._feature_engine = CFBFeatureEngine()
        self._outcome_model = CFBOutcomeModel()
        self._spread_model = CFBSpreadModel()
        self._scoring_model = CFBScoringModel()

    def run(self, season: int, week: int) -> pd.DataFrame:
        """Execute the full prediction pipeline for a season/week.

        Args:
            season: 4-digit year (2000-2100).
            week: Integer week number (1-16).

        Returns:
            DataFrame with CFB_PREDICTION_COLUMNS, sorted by game_date
            in ascending order. Returns empty DataFrame with correct columns
            if no games are scheduled for the specified week.

        Raises:
            ValueError: If season or week is outside valid range.
            NoTrainingDataError: If no training data from any source.
        """
        self._validate_inputs(season, week)

        # Step 1: Load or fetch game data
        matches_df = self._load_data(season)

        # Step 2: Check for games in the target week
        week_games = matches_df[matches_df["week"] == week]
        if week_games.empty:
            logger.info(
                "No games found for season %d, week %d. Returning empty DataFrame.",
                season,
                week,
            )
            return pd.DataFrame(columns=CFB_PREDICTION_COLUMNS)

        # Step 3: Split into training data (games before target week) and target games
        training_df = matches_df[
            (matches_df["season"] < season)
            | ((matches_df["season"] == season) & (matches_df["week"] < week))
        ]

        # Step 4: Compute features
        rankings_df = self._fetch_rankings(season, week)
        team_features = self._feature_engine.compute_team_features(
            training_df, rankings_df
        )

        # Step 5: Build training features and labels
        training_features, training_labels, training_spreads, training_totals = (
            self._build_training_data(training_df, team_features)
        )

        # Step 6: Compute sample weights (2.0 for current season, 1.0 for older)
        sample_weights = np.where(
            training_df.loc[training_features.index, "season"] == season, 2.0, 1.0
        )

        # Step 7: Train models
        self._outcome_model.train(
            training_features, training_labels, sample_weights
        )
        self._spread_model.train(
            training_features, training_spreads, training_totals, sample_weights
        )

        # Train scoring model on half-by-half data if available
        self._train_scoring_model(training_df)

        # Step 8: Build matchup features for target week games and predict
        predictions = self._predict_week_games(
            week_games, team_features, training_df
        )

        return predictions

    def _validate_inputs(self, season: int, week: int) -> None:
        """Validate season and week parameters.

        Args:
            season: The season year to validate.
            week: The week number to validate.

        Raises:
            ValueError: If season or week is outside accepted bounds.
        """
        if not (MIN_SEASON <= season <= MAX_SEASON):
            raise ValueError(
                f"Season must be between {MIN_SEASON} and {MAX_SEASON}, "
                f"got {season}."
            )
        if not (MIN_WEEK <= week <= MAX_WEEK):
            raise ValueError(
                f"Week must be between {MIN_WEEK} and {MAX_WEEK}, got {week}."
            )

    def _load_data(self, season: int) -> pd.DataFrame:
        """Load or fetch game data with cache-first strategy and graceful degradation.

        Checks the cache first. If stale or missing, tries API then scraper.
        If one source fails, proceeds with the other. Raises NoTrainingDataError
        if no data is available from any source.

        Args:
            season: The season year to load data for.

        Returns:
            Validated DataFrame with CFB_MATCH_COLUMNS schema.

        Raises:
            NoTrainingDataError: If no data from any source.
        """
        # Check cache first
        cached_data = self._data_pipeline.load_cached("game_results", season)
        if cached_data is not None and not cached_data.empty:
            logger.info(
                "Using cached data for season %d (%d records).",
                season,
                len(cached_data),
            )
            return cached_data

        # Cache miss or stale - fetch from external sources
        api_df = pd.DataFrame()
        scraped_df = pd.DataFrame()

        # Try API
        try:
            api_games = self._api_client.get_games(season)
            api_df = self._data_pipeline.parse_api_response(api_games, season)
            logger.info(
                "Fetched %d games from API for season %d.",
                len(api_df),
                season,
            )
        except Exception as e:
            logger.warning(
                "API data source failed for season %d: %s. "
                "Proceeding with other sources.",
                season,
                str(e),
            )

        # Try web scraper
        try:
            scrape_urls = self._get_scrape_urls(season)
            if scrape_urls:
                raw_scraped = self._web_scraper.scrape_multiple(scrape_urls)
                scraped_df = self._data_pipeline.parse_scraped_data(raw_scraped)
                logger.info(
                    "Scraped %d games for season %d.",
                    len(scraped_df),
                    season,
                )
        except Exception as e:
            logger.warning(
                "Web scraper data source failed for season %d: %s. "
                "Proceeding with other sources.",
                season,
                str(e),
            )

        # Check if we have data from at least one source
        if api_df.empty and scraped_df.empty:
            raise NoTrainingDataError(
                f"No training data available for season {season} from any source "
                "(API and web scraper both failed or returned no data)."
            )

        # Combine and validate
        combined_df = self._data_pipeline.combine_sources(api_df, scraped_df)
        validated_df = self._data_pipeline.validate(combined_df)

        if validated_df.empty:
            raise NoTrainingDataError(
                f"No valid training data remains for season {season} "
                "after validation (all records were excluded)."
            )

        # Cache the validated data
        self._data_pipeline.save_cache(validated_df, "game_results", season)

        return validated_df

    def _fetch_rankings(self, season: int, week: int) -> pd.DataFrame:
        """Fetch rankings data, returning empty DataFrame on failure.

        Args:
            season: The season year.
            week: The week number.

        Returns:
            DataFrame with rankings data, or empty DataFrame if unavailable.
        """
        try:
            rankings_list = self._api_client.get_rankings(season, week)
            if rankings_list:
                return pd.DataFrame(rankings_list)
        except Exception as e:
            logger.warning(
                "Failed to fetch rankings for season %d, week %d: %s",
                season,
                week,
                str(e),
            )
        return pd.DataFrame()

    def _build_training_data(
        self,
        training_df: pd.DataFrame,
        team_features: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """Build feature matrices and labels from training matches.

        Computes matchup features for each historical game that has valid
        team features available for both teams.

        Args:
            training_df: DataFrame of historical matches for training.
            team_features: DataFrame of computed team features indexed by team_id.

        Returns:
            Tuple of (features_df, labels, spreads, totals) aligned by index.
        """
        feature_rows = []
        labels = []
        spreads = []
        totals = []
        valid_indices = []

        for idx, game in training_df.iterrows():
            home_id = game["home_team_id"]
            away_id = game["away_team_id"]

            # Skip games where we can't compute features
            if home_id not in team_features.index:
                continue
            if away_id not in team_features.index:
                continue

            try:
                matchup_features = self._feature_engine.compute_matchup_features(
                    home_id, away_id, team_features, training_df
                )
                feature_rows.append(matchup_features.iloc[0])
                valid_indices.append(idx)

                # Labels and targets
                home_score = game["home_score"]
                away_score = game["away_score"]
                labels.append(1 if home_score > away_score else 0)
                spreads.append(home_score - away_score)
                totals.append(home_score + away_score)
            except Exception as e:
                logger.warning(
                    "Skipping training game %s vs %s: %s",
                    home_id,
                    away_id,
                    str(e),
                )
                continue

        if not feature_rows:
            return (
                pd.DataFrame(),
                pd.Series(dtype=int),
                pd.Series(dtype=float),
                pd.Series(dtype=float),
            )

        features_df = pd.DataFrame(feature_rows, index=valid_indices)
        return (
            features_df,
            pd.Series(labels, index=valid_indices, dtype=int),
            pd.Series(spreads, index=valid_indices, dtype=float),
            pd.Series(totals, index=valid_indices, dtype=float),
        )

    def _train_scoring_model(self, training_df: pd.DataFrame) -> None:
        """Train the scoring model if half-by-half data is available.

        Attempts to train the scoring model. If half-by-half columns are
        not present or data is insufficient, logs a warning and continues.

        Args:
            training_df: DataFrame of historical matches.
        """
        half_cols = [
            "home_first_half",
            "away_first_half",
            "home_second_half",
            "away_second_half",
        ]

        # Check if half-by-half columns exist
        if not all(col in training_df.columns for col in half_cols):
            logger.warning(
                "Half-by-half scoring data not available in training data. "
                "Level 3 predictions will use default ratios."
            )
            # Create minimal training data with default 50/50 splits to fit the model
            self._fit_scoring_model_with_defaults(training_df)
            return

        # Filter to rows with valid half data
        half_data = training_df.dropna(subset=half_cols)
        if len(half_data) < CFBScoringModel.MIN_TRAINING_SAMPLES:
            logger.warning(
                "Insufficient half-by-half data (%d records, need %d). "
                "Level 3 predictions will use default ratios.",
                len(half_data),
                CFBScoringModel.MIN_TRAINING_SAMPLES,
            )
            self._fit_scoring_model_with_defaults(training_df)
            return

        try:
            self._scoring_model.train(half_data)
        except Exception as e:
            logger.warning(
                "Failed to train scoring model: %s. Using default ratios.",
                str(e),
            )
            self._fit_scoring_model_with_defaults(training_df)

    def _fit_scoring_model_with_defaults(self, training_df: pd.DataFrame) -> None:
        """Fit the scoring model with synthetic half data based on final scores.

        When actual half-by-half data isn't available, creates synthetic data
        using a 50/50 first-half/second-half split from actual game totals.

        Args:
            training_df: DataFrame with at least home_score and away_score.
        """
        if training_df.empty or len(training_df) < CFBScoringModel.MIN_TRAINING_SAMPLES:
            return

        # Synthesize half-by-half data using 50/50 default split
        synthetic = training_df[["home_team_id", "away_team_id", "home_score", "away_score"]].copy()
        synthetic = synthetic.dropna(subset=["home_score", "away_score"])

        if len(synthetic) < CFBScoringModel.MIN_TRAINING_SAMPLES:
            return

        synthetic["home_first_half"] = (synthetic["home_score"] * 0.5).round().astype(int)
        synthetic["home_second_half"] = (
            synthetic["home_score"] - synthetic["home_first_half"]
        ).astype(int)
        synthetic["away_first_half"] = (synthetic["away_score"] * 0.5).round().astype(int)
        synthetic["away_second_half"] = (
            synthetic["away_score"] - synthetic["away_first_half"]
        ).astype(int)

        # Add required columns
        if "game_date" in training_df.columns:
            synthetic["game_date"] = training_df["game_date"].values[: len(synthetic)]
        else:
            synthetic["game_date"] = "2000-01-01"

        if "season" in training_df.columns:
            synthetic["season"] = training_df["season"].values[: len(synthetic)]
        else:
            synthetic["season"] = 2000

        try:
            self._scoring_model.train(synthetic)
        except Exception as e:
            logger.warning(
                "Failed to train scoring model with synthetic data: %s", str(e)
            )

    def _predict_week_games(
        self,
        week_games: pd.DataFrame,
        team_features: pd.DataFrame,
        training_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate predictions for all games in the target week.

        Builds matchup features for each game, runs all three model levels,
        and assembles the output DataFrame.

        Args:
            week_games: DataFrame of games to predict (target week).
            team_features: Computed team features indexed by team_id.
            training_df: Historical training matches (for matchup feature computation).

        Returns:
            DataFrame with CFB_PREDICTION_COLUMNS, sorted by game_date.
        """
        predictions = []

        for _, game in week_games.iterrows():
            home_id = game["home_team_id"]
            away_id = game["away_team_id"]
            game_date = game.get("game_date", "")

            # Skip if we can't compute features for either team
            try:
                matchup_features = self._feature_engine.compute_matchup_features(
                    home_id, away_id, team_features, training_df
                )
            except Exception as e:
                logger.warning(
                    "Skipping prediction for %s vs %s: %s",
                    home_id,
                    away_id,
                    str(e),
                )
                continue

            # Level 1: Win/loss outcome
            try:
                outcome_preds = self._outcome_model.predict(matchup_features)
                home_win_prob = outcome_preds["home_win_prob"].iloc[0]
                away_win_prob = outcome_preds["away_win_prob"].iloc[0]
            except Exception as e:
                logger.warning(
                    "Outcome prediction failed for %s vs %s: %s",
                    home_id,
                    away_id,
                    str(e),
                )
                continue

            # Level 2: Spread and total
            try:
                spread_preds = self._spread_model.predict(matchup_features)
                predicted_spread = spread_preds["predicted_spread"].iloc[0]
                predicted_total = spread_preds["predicted_total"].iloc[0]
                over_40_5 = spread_preds["over_40_5_prob"].iloc[0]
                over_50_5 = spread_preds["over_50_5_prob"].iloc[0]
                over_60_5 = spread_preds["over_60_5_prob"].iloc[0]
            except Exception as e:
                logger.warning(
                    "Spread prediction failed for %s vs %s: %s",
                    home_id,
                    away_id,
                    str(e),
                )
                continue

            # Level 3: Half-by-half scoring
            try:
                scoring_preds = self._scoring_model.predict(
                    home_id, away_id, predicted_total, predicted_spread
                )
                if scoring_preds is not None:
                    home_first_half = scoring_preds["predicted_home_first_half"]
                    away_first_half = scoring_preds["predicted_away_first_half"]
                    home_second_half = scoring_preds["predicted_home_second_half"]
                    away_second_half = scoring_preds["predicted_away_second_half"]
                else:
                    # Fallback to 50/50 split if scoring model can't predict
                    home_total = max(0, (predicted_total + predicted_spread) / 2.0)
                    away_total = max(0, (predicted_total - predicted_spread) / 2.0)
                    home_first_half = round(home_total * 0.5)
                    home_second_half = round(home_total) - home_first_half
                    away_first_half = round(away_total * 0.5)
                    away_second_half = round(away_total) - away_first_half
            except Exception as e:
                logger.warning(
                    "Scoring prediction failed for %s vs %s: %s. "
                    "Using default 50/50 split.",
                    home_id,
                    away_id,
                    str(e),
                )
                home_total = max(0, (predicted_total + predicted_spread) / 2.0)
                away_total = max(0, (predicted_total - predicted_spread) / 2.0)
                home_first_half = round(home_total * 0.5)
                home_second_half = round(home_total) - home_first_half
                away_first_half = round(away_total * 0.5)
                away_second_half = round(away_total) - away_first_half

            predictions.append({
                "home_team": home_id,
                "away_team": away_id,
                "game_date": game_date,
                "home_win_prob": home_win_prob,
                "away_win_prob": away_win_prob,
                "predicted_spread": predicted_spread,
                "predicted_total": predicted_total,
                "over_40_5_prob": over_40_5,
                "over_50_5_prob": over_50_5,
                "over_60_5_prob": over_60_5,
                "predicted_home_first_half": int(home_first_half),
                "predicted_away_first_half": int(away_first_half),
                "predicted_home_second_half": int(home_second_half),
                "predicted_away_second_half": int(away_second_half),
            })

        if not predictions:
            return pd.DataFrame(columns=CFB_PREDICTION_COLUMNS)

        result = pd.DataFrame(predictions, columns=CFB_PREDICTION_COLUMNS)
        result = result.sort_values("game_date", ascending=True).reset_index(drop=True)

        return result

    def _get_scrape_urls(self, season: int) -> list[tuple[str, str]]:
        """Get scraping target URLs for a given season.

        Returns a list of (url, category) tuples for the web scraper.
        This can be extended to include more data sources as needed.

        Args:
            season: The season year.

        Returns:
            List of (url, category) tuples.
        """
        # Default scraping targets - can be configured externally
        return [
            (
                f"https://www.sports-reference.com/cfb/years/{season}-schedule.html",
                "game_results",
            ),
        ]
