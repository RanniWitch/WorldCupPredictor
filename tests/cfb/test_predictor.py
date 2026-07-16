"""Property-based tests for CFB Predictor orchestrator.

# Feature: college-football-predictions, Property 17: Prediction output schema and sort order

Tests verify that for any successful prediction run, the output DataFrame:
1. Contains exactly the columns defined in CFB_PREDICTION_COLUMNS
2. All probability values are in [0.0, 1.0]
3. home_win_prob + away_win_prob == 1.0 per row (within 1e-6)
4. All score columns are non-negative
5. Rows are sorted by game_date in ascending order

**Validates: Requirements 8.2, 8.3**
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.cfb.constants import CFB_MATCH_COLUMNS, CFB_PREDICTION_COLUMNS
from src.cfb.predictor import CFBPredictor


# Canonical team IDs matching the team_mapping module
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
    "texas": "SEC",
    "oregon": "Big Ten",
    "usc": "Big Ten",
}


def _build_training_matches_df(n_games: int = 60, season: int = 2023) -> pd.DataFrame:
    """Build a synthetic validated matches DataFrame for training.

    Uses canonical team IDs and produces a DataFrame matching the
    CFB_MATCH_COLUMNS schema. All records are valid (non-negative scores,
    recognized teams).

    Args:
        n_games: Number of training games to generate.
        season: Season year for training data.

    Returns:
        DataFrame with CFB_MATCH_COLUMNS schema.
    """
    np.random.seed(42)
    records = []

    for i in range(n_games):
        home_idx = i % len(CANONICAL_TEAMS)
        away_idx = (i + 3) % len(CANONICAL_TEAMS)
        if away_idx == home_idx:
            away_idx = (away_idx + 1) % len(CANONICAL_TEAMS)

        home_team = CANONICAL_TEAMS[home_idx]
        away_team = CANONICAL_TEAMS[away_idx]

        home_score = int(np.random.randint(7, 50))
        away_score = int(np.random.randint(7, 50))
        # Ensure no ties (CFB doesn't have ties)
        while away_score == home_score:
            away_score = int(np.random.randint(7, 50))

        # Spread across weeks 1-12
        week = (i % 12) + 1
        month = 8 + (week // 4)
        day = min(1 + (i * 2 % 28), 28)
        game_date = f"{season}-{month:02d}-{day:02d}"

        records.append({
            "home_team_id": home_team,
            "away_team_id": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": game_date,
            "week": week,
            "season": season,
            "home_conference": TEAM_CONFERENCES[home_team],
            "away_conference": TEAM_CONFERENCES[away_team],
        })

    return pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)


def _build_prediction_week_df(
    n_games: int = 3, season: int = 2024, week: int = 14
) -> pd.DataFrame:
    """Build synthetic target week games DataFrame.

    Games are intentionally placed on different dates to test sort order.

    Args:
        n_games: Number of games in the target week.
        season: Season year.
        week: Target week number.

    Returns:
        DataFrame with CFB_MATCH_COLUMNS schema.
    """
    matchups = [
        ("alabama", "georgia", "SEC", "SEC", f"{season}-12-03"),
        ("ohio_state", "michigan", "Big Ten", "Big Ten", f"{season}-11-30"),
        ("texas", "oregon", "SEC", "Big Ten", f"{season}-12-01"),
        ("clemson", "florida_state", "ACC", "ACC", f"{season}-12-02"),
        ("penn_state", "usc", "Big Ten", "Big Ten", f"{season}-11-29"),
    ]

    records = []
    for i in range(min(n_games, len(matchups))):
        home, away, home_conf, away_conf, date = matchups[i]
        records.append({
            "home_team_id": home,
            "away_team_id": away,
            "home_score": 0,
            "away_score": 0,
            "game_date": date,
            "week": week,
            "season": season,
            "home_conference": home_conf,
            "away_conference": away_conf,
        })

    return pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)


def _run_predictor(n_prediction_games: int) -> pd.DataFrame:
    """Run the full predictor pipeline with mocked data loading.

    Mocks _load_data to return pre-built valid training data combined
    with target week games, bypassing the API/scraper/pipeline validation.
    Also mocks _fetch_rankings and _get_scrape_urls to avoid external calls.

    Args:
        n_prediction_games: Number of games in the prediction week (1-5).

    Returns:
        Prediction result DataFrame.
    """
    season = 2024
    week = 14

    training_df = _build_training_matches_df(n_games=60, season=2023)
    prediction_df = _build_prediction_week_df(
        n_games=n_prediction_games, season=season, week=week
    )

    # Combine training and prediction week data (simulating what _load_data returns)
    combined_df = pd.concat([training_df, prediction_df], ignore_index=True)

    predictor = CFBPredictor(api_key="test-key")

    # Mock _load_data to return our pre-built DataFrame
    predictor._load_data = MagicMock(return_value=combined_df)
    # Mock _fetch_rankings to return empty DataFrame
    predictor._fetch_rankings = MagicMock(return_value=pd.DataFrame())

    result = predictor.run(season=season, week=week)
    return result


class TestPredictionOutputSchemaAndSortOrder:
    """Property 17: Prediction output schema and sort order.

    For any successful prediction run, the output DataFrame SHALL contain
    exactly the columns defined in CFB_PREDICTION_COLUMNS, all probability
    values SHALL be in [0.0, 1.0], home_win_prob + away_win_prob SHALL equal
    1.0 per row, all score columns SHALL be non-negative, and rows SHALL be
    sorted by game_date in ascending order.
    """

    # Feature: college-football-predictions, Property 17: Prediction output schema and sort order

    @settings(max_examples=5, deadline=120000)
    @given(
        n_prediction_games=st.integers(min_value=1, max_value=5),
    )
    def test_output_has_exactly_cfb_prediction_columns(self, n_prediction_games):
        """Output DataFrame has exactly the columns in CFB_PREDICTION_COLUMNS.

        **Validates: Requirements 8.2**
        """
        result = _run_predictor(n_prediction_games)

        # Verify column set matches exactly
        assert list(result.columns) == CFB_PREDICTION_COLUMNS, (
            f"Expected columns {CFB_PREDICTION_COLUMNS}, "
            f"got {list(result.columns)}"
        )

    @settings(max_examples=5, deadline=120000)
    @given(
        n_prediction_games=st.integers(min_value=1, max_value=5),
    )
    def test_probability_values_in_valid_range(self, n_prediction_games):
        """All probability columns have values in [0.0, 1.0].

        **Validates: Requirements 8.2**
        """
        result = _run_predictor(n_prediction_games)

        if result.empty:
            return  # Empty results are valid (no games predicted)

        prob_columns = [
            "home_win_prob", "away_win_prob",
            "over_40_5_prob", "over_50_5_prob", "over_60_5_prob",
        ]

        for col in prob_columns:
            values = result[col].astype(float)
            assert (values >= 0.0).all(), (
                f"Column {col} has values below 0.0: "
                f"{values[values < 0.0].tolist()}"
            )
            assert (values <= 1.0).all(), (
                f"Column {col} has values above 1.0: "
                f"{values[values > 1.0].tolist()}"
            )

    @settings(max_examples=5, deadline=120000)
    @given(
        n_prediction_games=st.integers(min_value=1, max_value=5),
    )
    def test_win_probabilities_sum_to_one(self, n_prediction_games):
        """home_win_prob + away_win_prob == 1.0 per row (within 1e-6).

        **Validates: Requirements 8.2**
        """
        result = _run_predictor(n_prediction_games)

        if result.empty:
            return

        prob_sums = (
            result["home_win_prob"].astype(float)
            + result["away_win_prob"].astype(float)
        )
        for idx, prob_sum in prob_sums.items():
            assert abs(prob_sum - 1.0) < 1e-6, (
                f"Row {idx}: home_win_prob + away_win_prob = {prob_sum}, "
                f"expected 1.0 (within 1e-6)"
            )

    @settings(max_examples=5, deadline=120000)
    @given(
        n_prediction_games=st.integers(min_value=1, max_value=5),
    )
    def test_score_columns_non_negative(self, n_prediction_games):
        """All predicted score columns are non-negative.

        **Validates: Requirements 8.2**
        """
        result = _run_predictor(n_prediction_games)

        if result.empty:
            return

        score_columns = [
            "predicted_home_first_half",
            "predicted_away_first_half",
            "predicted_home_second_half",
            "predicted_away_second_half",
        ]

        for col in score_columns:
            values = result[col].astype(int)
            assert (values >= 0).all(), (
                f"Column {col} has negative values: "
                f"{values[values < 0].tolist()}"
            )

    @settings(max_examples=5, deadline=120000)
    @given(
        n_prediction_games=st.integers(min_value=2, max_value=5),
    )
    def test_rows_sorted_by_game_date_ascending(self, n_prediction_games):
        """Rows are sorted by game_date in ascending order.

        **Validates: Requirements 8.3**
        """
        result = _run_predictor(n_prediction_games)

        if len(result) < 2:
            return  # Cannot verify sort order with fewer than 2 rows

        dates = result["game_date"].tolist()
        assert dates == sorted(dates), (
            f"Rows not sorted by game_date ascending. "
            f"Got: {dates}, expected: {sorted(dates)}"
        )

    def test_empty_week_returns_empty_dataframe_with_correct_columns(self):
        """Empty week returns empty DataFrame with CFB_PREDICTION_COLUMNS.

        **Validates: Requirements 8.2**
        """
        season = 2024
        week = 14

        # Only training data, no games in week 14
        training_df = _build_training_matches_df(n_games=60, season=2023)

        predictor = CFBPredictor(api_key="test-key")
        predictor._load_data = MagicMock(return_value=training_df)
        predictor._fetch_rankings = MagicMock(return_value=pd.DataFrame())

        result = predictor.run(season=season, week=week)

        assert result.empty
        assert list(result.columns) == CFB_PREDICTION_COLUMNS
