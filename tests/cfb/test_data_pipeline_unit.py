"""Unit tests for CFBDataPipeline class."""

import os
import shutil
import time

import pandas as pd
import pytest

from src.cfb.constants import CFB_MATCH_COLUMNS
from src.cfb.data_pipeline import CFBDataPipeline, _is_valid_score


@pytest.fixture
def pipeline(tmp_path):
    """Create a pipeline with a temporary cache directory."""
    cache_dir = str(tmp_path / "cache")
    return CFBDataPipeline(cache_dir=cache_dir, cache_ttl_hours=24)


@pytest.fixture
def valid_games():
    """Sample valid API response games."""
    return [
        {
            "home_team": "alabama",
            "away_team": "georgia",
            "home_score": 28,
            "away_score": 24,
            "game_date": "2023-10-14",
            "week": 7,
            "home_conference": "SEC",
            "away_conference": "SEC",
        },
        {
            "home_team": "ohio_state",
            "away_team": "michigan",
            "home_score": 21,
            "away_score": 30,
            "game_date": "2023-11-25",
            "week": 13,
            "home_conference": "Big Ten",
            "away_conference": "Big Ten",
        },
    ]


class TestIsValidScore:
    """Tests for the _is_valid_score helper function."""

    def test_valid_integer(self):
        assert _is_valid_score(28) is True

    def test_valid_zero(self):
        assert _is_valid_score(0) is True

    def test_valid_max(self):
        assert _is_valid_score(250) is True

    def test_valid_float_integer(self):
        # 28.0 is a valid integer representation
        assert _is_valid_score(28.0) is True

    def test_invalid_float(self):
        assert _is_valid_score(3.5) is False

    def test_negative(self):
        assert _is_valid_score(-1) is False

    def test_over_max(self):
        assert _is_valid_score(251) is False

    def test_none(self):
        assert _is_valid_score(None) is False

    def test_nan(self):
        import numpy as np
        assert _is_valid_score(float("nan")) is False
        assert _is_valid_score(np.nan) is False

    def test_string_integer(self):
        assert _is_valid_score("28") is True

    def test_string_float(self):
        assert _is_valid_score("3.5") is False

    def test_string_non_numeric(self):
        assert _is_valid_score("abc") is False


class TestParseApiResponse:
    """Tests for parse_api_response method."""

    def test_valid_games(self, pipeline, valid_games):
        df = pipeline.parse_api_response(valid_games, 2023)
        assert len(df) == 2
        assert list(df.columns) == CFB_MATCH_COLUMNS
        assert df["season"].iloc[0] == 2023
        assert df["home_team_id"].iloc[0] == "alabama"

    def test_empty_games(self, pipeline):
        df = pipeline.parse_api_response([], 2023)
        assert df.empty
        assert list(df.columns) == CFB_MATCH_COLUMNS

    def test_preserves_scores(self, pipeline, valid_games):
        df = pipeline.parse_api_response(valid_games, 2023)
        assert df["home_score"].iloc[0] == 28
        assert df["away_score"].iloc[0] == 24


class TestParseScrapedData:
    """Tests for parse_scraped_data method."""

    def test_normalizes_team_names(self, pipeline):
        scraped = pd.DataFrame(
            {
                "home_team_id": ["Alabama", "Ohio State"],
                "away_team_id": ["Georgia", "Michigan"],
                "home_score": [28, 21],
                "away_score": [24, 30],
                "game_date": ["2023-10-14", "2023-11-25"],
                "week": [7, 13],
                "season": [2023, 2023],
                "home_conference": ["SEC", "Big Ten"],
                "away_conference": ["SEC", "Big Ten"],
            }
        )
        result = pipeline.parse_scraped_data(scraped)
        assert result["home_team_id"].iloc[0] == "alabama"
        assert result["home_team_id"].iloc[1] == "ohio_state"
        assert result["away_team_id"].iloc[0] == "georgia"

    def test_empty_dataframe(self, pipeline):
        result = pipeline.parse_scraped_data(pd.DataFrame())
        assert result.empty
        assert list(result.columns) == CFB_MATCH_COLUMNS

    def test_none_input(self, pipeline):
        result = pipeline.parse_scraped_data(None)
        assert result.empty
        assert list(result.columns) == CFB_MATCH_COLUMNS


class TestCombineSources:
    """Tests for combine_sources method."""

    def test_deduplication_prefers_api(self, pipeline):
        api_df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [28],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        scraped_df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [27],  # Different score from scraper
                "away_score": [23],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        combined = pipeline.combine_sources(api_df, scraped_df)
        assert len(combined) == 1
        # API record (28) should be kept, not scraped (27)
        assert combined["home_score"].iloc[0] == 28

    def test_combines_non_overlapping(self, pipeline):
        api_df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [28],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        scraped_df = pd.DataFrame(
            {
                "home_team_id": ["ohio_state"],
                "away_team_id": ["michigan"],
                "home_score": [21],
                "away_score": [30],
                "game_date": ["2023-11-25"],
                "week": [13],
                "season": [2023],
                "home_conference": ["Big Ten"],
                "away_conference": ["Big Ten"],
            }
        )
        combined = pipeline.combine_sources(api_df, scraped_df)
        assert len(combined) == 2

    def test_both_empty(self, pipeline):
        empty = pd.DataFrame(columns=CFB_MATCH_COLUMNS)
        combined = pipeline.combine_sources(empty, empty)
        assert combined.empty
        assert list(combined.columns) == CFB_MATCH_COLUMNS


class TestValidate:
    """Tests for validate method."""

    def test_valid_records_pass(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["alabama", "ohio_state"],
                "away_team_id": ["georgia", "michigan"],
                "home_score": [28, 21],
                "away_score": [24, 30],
                "game_date": ["2023-10-14", "2023-11-25"],
                "week": [7, 13],
                "season": [2023, 2023],
                "home_conference": ["SEC", "Big Ten"],
                "away_conference": ["SEC", "Big Ten"],
            }
        )
        result = pipeline.validate(df)
        assert len(result) == 2

    def test_null_score_excluded(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [None],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        result = pipeline.validate(df)
        assert len(result) == 0

    def test_score_over_250_excluded(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [300],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        result = pipeline.validate(df)
        assert len(result) == 0

    def test_negative_score_excluded(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [-1],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        result = pipeline.validate(df)
        assert len(result) == 0

    def test_non_integer_score_excluded(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["alabama"],
                "away_team_id": ["georgia"],
                "home_score": [3.5],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["SEC"],
                "away_conference": ["SEC"],
            }
        )
        result = pipeline.validate(df)
        assert len(result) == 0

    def test_unrecognized_team_excluded(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["unknown_team_xyz"],
                "away_team_id": ["georgia"],
                "home_score": [14],
                "away_score": [24],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["X"],
                "away_conference": ["SEC"],
            }
        )
        result = pipeline.validate(df)
        assert len(result) == 0

    def test_empty_df_returns_correct_schema(self, pipeline):
        df = pd.DataFrame(columns=CFB_MATCH_COLUMNS)
        result = pipeline.validate(df)
        assert result.empty
        assert list(result.columns) == CFB_MATCH_COLUMNS

    def test_all_excluded_returns_correct_schema(self, pipeline):
        df = pd.DataFrame(
            {
                "home_team_id": ["bad_team"],
                "away_team_id": ["worse_team"],
                "home_score": [10],
                "away_score": [20],
                "game_date": ["2023-10-14"],
                "week": [7],
                "season": [2023],
                "home_conference": ["X"],
                "away_conference": ["Y"],
            }
        )
        result = pipeline.validate(df)
        assert result.empty
        assert list(result.columns) == CFB_MATCH_COLUMNS


class TestCache:
    """Tests for load_cached and save_cache methods."""

    def test_save_and_load(self, pipeline, valid_games):
        df = pipeline.parse_api_response(valid_games, 2023)
        pipeline.save_cache(df, "game_results", 2023)
        cached = pipeline.load_cached("game_results", 2023)
        assert cached is not None
        assert len(cached) == 2

    def test_non_existent_returns_none(self, pipeline):
        result = pipeline.load_cached("game_results", 2020)
        assert result is None

    def test_stale_cache_returns_none(self, pipeline, valid_games, tmp_path):
        # Create pipeline with 0-hour TTL (always stale)
        p = CFBDataPipeline(cache_dir=str(tmp_path / "stale"), cache_ttl_hours=0)
        df = p.parse_api_response(valid_games, 2023)
        p.save_cache(df, "game_results", 2023)
        # Even just-written file is "stale" with 0 TTL
        result = p.load_cached("game_results", 2023)
        assert result is None

    def test_corrupted_cache_deleted(self, pipeline, tmp_path):
        # Write corrupted content
        cache_dir = str(tmp_path / "cache")
        os.makedirs(cache_dir, exist_ok=True)
        filepath = os.path.join(cache_dir, "corrupted_2023.csv")
        with open(filepath, "wb") as f:
            f.write(b"\xef\xbb\xbf" + b"\xff\xfe" * 1000)
        result = pipeline.load_cached("corrupted", 2023)
        assert result is None
        assert not os.path.exists(filepath)

    def test_cache_filename_format(self, pipeline, valid_games):
        df = pipeline.parse_api_response(valid_games, 2023)
        pipeline.save_cache(df, "game_results", 2023)
        expected_path = os.path.join(pipeline.cache_dir, "game_results_2023.csv")
        assert os.path.exists(expected_path)
