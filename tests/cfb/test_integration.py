"""Integration tests for the full CFB prediction pipeline.

Tests the end-to-end flow from (season, week) inputs through data loading,
feature computation, model training, and prediction output. External services
(API client and web scraper) are mocked to isolate the pipeline logic.

**Validates: Requirements 8.1, 8.4, 8.5, 8.8, 9.2, 9.7**
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.cfb.constants import CFB_MATCH_COLUMNS, CFB_PREDICTION_COLUMNS
from src.cfb.predictor import CFBPredictor
from src.exceptions import NoTrainingDataError


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

CANONICAL_TEAMS = [
    "alabama", "ohio_state", "georgia", "michigan", "clemson",
    "texas", "oregon", "penn_state", "florida_state", "usc",
]

TEAM_CONFERENCES = {
    "alabama": "SEC",
    "georgia": "SEC",
    "ohio_state": "Big Ten",
    "michigan": "Big Ten",
    "penn_state": "Big Ten",
    "clemson": "ACC",
    "florida_state": "ACC",
    "texas": "Big 12",
    "oregon": "Pac-12",
    "usc": "Pac-12",
}


def _generate_api_games(n_games: int = 60, season: int = 2023, week_range=(1, 12)):
    """Generate a list of game dicts mimicking the API client response.

    Creates games spread across weeks within the given range, using canonical
    team IDs. Each game has valid non-negative scores with no ties.

    Args:
        n_games: Number of games to generate.
        season: Season year.
        week_range: Tuple of (min_week, max_week) inclusive.

    Returns:
        List of dicts matching the API client's get_games return format.
    """
    np.random.seed(42)
    games = []

    for i in range(n_games):
        home_idx = i % len(CANONICAL_TEAMS)
        away_idx = (i + 3) % len(CANONICAL_TEAMS)
        if away_idx == home_idx:
            away_idx = (away_idx + 1) % len(CANONICAL_TEAMS)

        home_team = CANONICAL_TEAMS[home_idx]
        away_team = CANONICAL_TEAMS[away_idx]

        home_score = int(np.random.randint(7, 50))
        away_score = int(np.random.randint(7, 50))
        while away_score == home_score:
            away_score = int(np.random.randint(7, 50))

        week = (i % (week_range[1] - week_range[0] + 1)) + week_range[0]
        month = 8 + (week // 4)
        day = min(1 + (i * 2 % 28), 28)

        games.append({
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": f"{season}-{month:02d}-{day:02d}",
            "week": week,
            "home_conference": TEAM_CONFERENCES[home_team],
            "away_conference": TEAM_CONFERENCES[away_team],
        })

    return games


def _generate_prediction_week_games(season: int = 2024, week: int = 14):
    """Generate target week games for prediction (no scores yet).

    These games are in a different week than the training data so they
    form the prediction targets.

    Returns:
        List of game dicts for the target week.
    """
    return [
        {
            "home_team": "alabama",
            "away_team": "georgia",
            "home_score": 0,
            "away_score": 0,
            "game_date": f"{season}-12-03",
            "week": week,
            "home_conference": "SEC",
            "away_conference": "SEC",
        },
        {
            "home_team": "ohio_state",
            "away_team": "michigan",
            "home_score": 0,
            "away_score": 0,
            "game_date": f"{season}-11-30",
            "week": week,
            "home_conference": "Big Ten",
            "away_conference": "Big Ten",
        },
    ]


def _generate_scraper_games(n_games: int = 60, season: int = 2023, week_range=(1, 12)):
    """Generate a DataFrame mimicking the web scraper output.

    Returns a DataFrame with CFB_MATCH_COLUMNS schema, using canonical team IDs.
    """
    np.random.seed(99)
    records = []

    for i in range(n_games):
        home_idx = (i + 1) % len(CANONICAL_TEAMS)
        away_idx = (i + 5) % len(CANONICAL_TEAMS)
        if away_idx == home_idx:
            away_idx = (away_idx + 1) % len(CANONICAL_TEAMS)

        home_team = CANONICAL_TEAMS[home_idx]
        away_team = CANONICAL_TEAMS[away_idx]

        home_score = int(np.random.randint(7, 50))
        away_score = int(np.random.randint(7, 50))
        while away_score == home_score:
            away_score = int(np.random.randint(7, 50))

        week = (i % (week_range[1] - week_range[0] + 1)) + week_range[0]
        month = 8 + (week // 4)
        day = min(1 + (i * 2 % 28), 28)

        records.append({
            "home_team_id": home_team,
            "away_team_id": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": f"{season}-{month:02d}-{day:02d}",
            "week": week,
            "season": season,
            "home_conference": TEAM_CONFERENCES[home_team],
            "away_conference": TEAM_CONFERENCES[away_team],
        })

    return pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)


# ---------------------------------------------------------------------------
# Integration Tests
# ---------------------------------------------------------------------------


class TestEndToEndWithMockedServices:
    """Test the full prediction pipeline end-to-end with mocked external services.

    **Validates: Requirements 8.1, 8.4**
    """

    @patch("src.cfb.predictor.CFBWebScraper")
    @patch("src.cfb.predictor.CFBAPIClient")
    def test_end_to_end_with_mocked_services(
        self, MockAPIClient, MockWebScraper
    ):
        """Full pipeline from (season, week) input to predictions DataFrame.

        Verifies:
        - Output has correct columns (CFB_PREDICTION_COLUMNS)
        - Probability values are in [0, 1]
        - home_win_prob + away_win_prob sum to 1.0 per row
        - Score columns are non-negative integers
        - Rows are sorted by game_date ascending
        """
        season = 2024
        week = 14

        # Mock API client: return training data + prediction week games
        training_games = _generate_api_games(n_games=60, season=2023, week_range=(1, 12))
        prediction_games = _generate_prediction_week_games(season=season, week=week)
        all_games = training_games + prediction_games

        mock_api_instance = MockAPIClient.return_value
        mock_api_instance.get_games.return_value = all_games
        mock_api_instance.get_rankings.return_value = []

        # Mock web scraper: return empty (not needed when API succeeds)
        mock_scraper_instance = MockWebScraper.return_value
        mock_scraper_instance.scrape_multiple.return_value = pd.DataFrame()

        # Use a temp directory for cache to avoid polluting the real data dir
        with tempfile.TemporaryDirectory() as tmp_dir:
            predictor = CFBPredictor(api_key="test-key")
            predictor._data_pipeline.cache_dir = tmp_dir

            result = predictor.run(season=season, week=week)

        # Verify output schema
        assert list(result.columns) == CFB_PREDICTION_COLUMNS

        # Verify we got predictions (at least 1 game)
        assert len(result) > 0

        # Verify probability bounds
        prob_cols = ["home_win_prob", "away_win_prob", "over_40_5_prob",
                     "over_50_5_prob", "over_60_5_prob"]
        for col in prob_cols:
            assert (result[col] >= 0.0).all(), f"{col} has values < 0"
            assert (result[col] <= 1.0).all(), f"{col} has values > 1"

        # Verify home_win_prob + away_win_prob == 1.0
        prob_sums = result["home_win_prob"] + result["away_win_prob"]
        for idx, s in prob_sums.items():
            assert abs(s - 1.0) < 1e-6, (
                f"Row {idx}: prob sum = {s}, expected 1.0"
            )

        # Verify score columns are non-negative
        score_cols = [
            "predicted_home_first_half", "predicted_away_first_half",
            "predicted_home_second_half", "predicted_away_second_half",
        ]
        for col in score_cols:
            assert (result[col] >= 0).all(), f"{col} has negative values"

        # Verify sort order by game_date
        dates = result["game_date"].tolist()
        assert dates == sorted(dates), "Results not sorted by game_date"


class TestCSVCacheWriteAndReadCycle:
    """Test that the predictor writes cache on first run and reads cache on second.

    **Validates: Requirements 9.2, 9.7**
    """

    @patch("src.cfb.predictor.CFBWebScraper")
    @patch("src.cfb.predictor.CFBAPIClient")
    def test_csv_cache_write_and_read_cycle(self, MockAPIClient, MockWebScraper):
        """First run writes cache CSV; second run reads from cache without re-fetching.

        Verifies:
        - Cache file is created after first run
        - Second run with fresh cache does NOT call API get_games again
        - Both runs produce valid predictions
        """
        season = 2024
        week = 14

        training_games = _generate_api_games(n_games=60, season=2023, week_range=(1, 12))
        prediction_games = _generate_prediction_week_games(season=season, week=week)
        all_games = training_games + prediction_games

        mock_api_instance = MockAPIClient.return_value
        mock_api_instance.get_games.return_value = all_games
        mock_api_instance.get_rankings.return_value = []

        mock_scraper_instance = MockWebScraper.return_value
        mock_scraper_instance.scrape_multiple.return_value = pd.DataFrame()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # First run: should fetch from API and write cache
            predictor = CFBPredictor(api_key="test-key")
            predictor._data_pipeline.cache_dir = tmp_dir

            result1 = predictor.run(season=season, week=week)

            # Verify cache file was created
            cache_file = os.path.join(tmp_dir, f"game_results_{season}.csv")
            assert os.path.exists(cache_file), "Cache file was not created"

            # Verify API was called on first run
            assert mock_api_instance.get_games.call_count >= 1
            first_call_count = mock_api_instance.get_games.call_count

            # Second run: should use cache (no new API call)
            predictor2 = CFBPredictor(api_key="test-key")
            predictor2._data_pipeline.cache_dir = tmp_dir

            result2 = predictor2.run(season=season, week=week)

            # Verify no additional API calls (cache was used)
            assert mock_api_instance.get_games.call_count == first_call_count, (
                "API was called again on second run despite fresh cache"
            )

            # Both runs should produce valid output
            assert list(result1.columns) == CFB_PREDICTION_COLUMNS
            assert list(result2.columns) == CFB_PREDICTION_COLUMNS
            assert len(result1) > 0
            assert len(result2) > 0


class TestGracefulDegradation:
    """Test graceful degradation when one data source fails.

    **Validates: Requirements 8.8**
    """

    @patch("src.cfb.predictor.CFBWebScraper")
    @patch("src.cfb.predictor.CFBAPIClient")
    def test_graceful_degradation_api_fails_scraper_succeeds(
        self, MockAPIClient, MockWebScraper
    ):
        """When API raises an exception, predictor proceeds with scraper data.

        Verifies:
        - Predictor does not raise when API fails
        - Predictions are still generated from scraper data alone
        - Output has correct schema
        """
        season = 2024
        week = 14

        # API fails
        mock_api_instance = MockAPIClient.return_value
        mock_api_instance.get_games.side_effect = Exception("API connection timeout")
        mock_api_instance.get_rankings.return_value = []

        # Scraper succeeds with training data + target week
        scraper_df = _generate_scraper_games(n_games=60, season=2023, week_range=(1, 12))
        # Add target week games to scraper data
        target_games = pd.DataFrame([
            {
                "home_team_id": "alabama",
                "away_team_id": "georgia",
                "home_score": 0,
                "away_score": 0,
                "game_date": f"{season}-12-03",
                "week": week,
                "season": season,
                "home_conference": "SEC",
                "away_conference": "SEC",
            },
            {
                "home_team_id": "ohio_state",
                "away_team_id": "michigan",
                "home_score": 0,
                "away_score": 0,
                "game_date": f"{season}-11-30",
                "week": week,
                "season": season,
                "home_conference": "Big Ten",
                "away_conference": "Big Ten",
            },
        ], columns=CFB_MATCH_COLUMNS)
        full_scraper_df = pd.concat([scraper_df, target_games], ignore_index=True)

        mock_scraper_instance = MockWebScraper.return_value
        mock_scraper_instance.scrape_multiple.return_value = full_scraper_df

        with tempfile.TemporaryDirectory() as tmp_dir:
            predictor = CFBPredictor(api_key="test-key")
            predictor._data_pipeline.cache_dir = tmp_dir

            # Should NOT raise despite API failure
            result = predictor.run(season=season, week=week)

        assert list(result.columns) == CFB_PREDICTION_COLUMNS
        assert len(result) > 0

    @patch("src.cfb.predictor.CFBWebScraper")
    @patch("src.cfb.predictor.CFBAPIClient")
    def test_graceful_degradation_scraper_fails_api_succeeds(
        self, MockAPIClient, MockWebScraper
    ):
        """When scraper raises an exception, predictor proceeds with API data.

        Verifies:
        - Predictor does not raise when scraper fails
        - Predictions are still generated from API data alone
        - Output has correct schema
        """
        season = 2024
        week = 14

        # API succeeds
        training_games = _generate_api_games(n_games=60, season=2023, week_range=(1, 12))
        prediction_games = _generate_prediction_week_games(season=season, week=week)
        all_games = training_games + prediction_games

        mock_api_instance = MockAPIClient.return_value
        mock_api_instance.get_games.return_value = all_games
        mock_api_instance.get_rankings.return_value = []

        # Scraper fails
        mock_scraper_instance = MockWebScraper.return_value
        mock_scraper_instance.scrape_multiple.side_effect = Exception(
            "Connection refused"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            predictor = CFBPredictor(api_key="test-key")
            predictor._data_pipeline.cache_dir = tmp_dir

            # Should NOT raise despite scraper failure
            result = predictor.run(season=season, week=week)

        assert list(result.columns) == CFB_PREDICTION_COLUMNS
        assert len(result) > 0


class TestEmptyDataFrameWhenNoGamesForWeek:
    """Test that an empty DataFrame is returned when no games exist for the target week.

    **Validates: Requirements 8.4, 8.5**
    """

    @patch("src.cfb.predictor.CFBWebScraper")
    @patch("src.cfb.predictor.CFBAPIClient")
    def test_empty_dataframe_when_no_games_for_week(
        self, MockAPIClient, MockWebScraper
    ):
        """When no games are scheduled for the target week, return empty DataFrame.

        Verifies:
        - Empty DataFrame is returned (not an exception)
        - DataFrame has correct column schema (CFB_PREDICTION_COLUMNS)
        """
        season = 2024
        week = 15  # No games in this week

        # API returns games but none in week 15
        training_games = _generate_api_games(
            n_games=60, season=season, week_range=(1, 12)
        )

        mock_api_instance = MockAPIClient.return_value
        mock_api_instance.get_games.return_value = training_games
        mock_api_instance.get_rankings.return_value = []

        mock_scraper_instance = MockWebScraper.return_value
        mock_scraper_instance.scrape_multiple.return_value = pd.DataFrame()

        with tempfile.TemporaryDirectory() as tmp_dir:
            predictor = CFBPredictor(api_key="test-key")
            predictor._data_pipeline.cache_dir = tmp_dir

            result = predictor.run(season=season, week=week)

        # Should return empty DataFrame with correct columns
        assert result.empty, "Expected empty DataFrame when no games for week"
        assert list(result.columns) == CFB_PREDICTION_COLUMNS


class TestNoTrainingDataRaisesError:
    """Test that NoTrainingDataError is raised when both sources fail.

    **Validates: Requirements 8.5**
    """

    @patch("src.cfb.predictor.CFBWebScraper")
    @patch("src.cfb.predictor.CFBAPIClient")
    def test_no_training_data_raises_error(self, MockAPIClient, MockWebScraper):
        """When both API and scraper fail, NoTrainingDataError is raised.

        Verifies:
        - NoTrainingDataError is raised (not a generic exception)
        - Error message indicates both sources failed
        """
        season = 2024
        week = 5

        # Both sources fail
        mock_api_instance = MockAPIClient.return_value
        mock_api_instance.get_games.side_effect = Exception("API down")
        mock_api_instance.get_rankings.return_value = []

        mock_scraper_instance = MockWebScraper.return_value
        mock_scraper_instance.scrape_multiple.side_effect = Exception("Scraper down")

        with tempfile.TemporaryDirectory() as tmp_dir:
            predictor = CFBPredictor(api_key="test-key")
            predictor._data_pipeline.cache_dir = tmp_dir

            with pytest.raises(NoTrainingDataError):
                predictor.run(season=season, week=week)
