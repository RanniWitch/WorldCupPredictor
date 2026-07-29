"""CFB Data Pipeline: normalization, validation, deduplication, and caching.

This module provides the CFBDataPipeline class which handles:
- Parsing API responses into normalized DataFrames
- Normalizing scraped data using team name mapping
- Combining and deduplicating data from multiple sources (API preferred)
- Validating records (excluding invalid scores, unrecognized teams)
- Caching results as CSV files with a configurable TTL
"""

import logging
import os
import time

import numpy as np
import pandas as pd

from src.cfb.constants import CFB_MATCH_COLUMNS, MAX_SCORE
from src.cfb.team_mapping import CANONICAL_TEAMS, normalize_team_name

logger = logging.getLogger(__name__)


def _is_valid_score(value) -> bool:
    """Check if a score value is a valid non-negative integer <= MAX_SCORE.

    Handles pandas numeric types (int64, float64), Python int/float, and strings.
    Returns True only if the value represents a non-negative integer <= 250.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False

    try:
        if isinstance(value, (int, np.integer)):
            return 0 <= int(value) <= MAX_SCORE
        if isinstance(value, (float, np.floating)):
            # Check it's a whole number (e.g., 28.0 is OK, 28.5 is not)
            if value != int(value):
                return False
            return 0 <= int(value) <= MAX_SCORE
        if isinstance(value, str):
            float_val = float(value)
            if float_val != int(float_val):
                return False
            return 0 <= int(float_val) <= MAX_SCORE
    except (TypeError, ValueError, OverflowError):
        return False

    return False


class CFBDataPipeline:
    """Normalizes, validates, deduplicates, and caches CFB data."""

    def __init__(self, cache_dir: str = "data/cfb/", cache_ttl_hours: int = 24):
        """Initialize the data pipeline.

        Args:
            cache_dir: Directory path for cached CSV files.
            cache_ttl_hours: Hours before cached data is considered stale.
        """
        self.cache_dir = cache_dir
        self.cache_ttl_hours = cache_ttl_hours
        os.makedirs(self.cache_dir, exist_ok=True)

    def parse_api_response(self, games: list[dict], season: int) -> pd.DataFrame:
        """Parse API response into normalized DataFrame.

        Extracts game data from the API response list of dicts and produces
        a DataFrame with the standard CFB_MATCH_COLUMNS schema.

        Args:
            games: List of game dicts from the CFB API client.
            season: The season year for these games.

        Returns:
            DataFrame with CFB_MATCH_COLUMNS columns.
        """
        if not games:
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        records = []
        for game in games:
            home_name = game.get("home_team", "")
            away_name = game.get("away_team", "")

            # Normalize team names to canonical IDs
            home_id = normalize_team_name(home_name) if home_name else None
            away_id = normalize_team_name(away_name) if away_name else None

            # Extract game_date - handle ISO datetime strings from the API
            raw_date = game.get("game_date", "")
            if raw_date and "T" in str(raw_date):
                # API returns "2024-09-07T00:00:00.000Z" format
                game_date = str(raw_date).split("T")[0]
            else:
                game_date = str(raw_date) if raw_date else ""

            record = {
                "home_team_id": home_id,
                "away_team_id": away_id,
                "home_score": game.get("home_score"),
                "away_score": game.get("away_score"),
                "game_date": game_date,
                "week": game.get("week"),
                "season": season,
                "home_conference": game.get("home_conference", ""),
                "away_conference": game.get("away_conference", ""),
            }
            records.append(record)

        df = pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)
        return df

    def parse_scraped_data(self, scraped_df: pd.DataFrame) -> pd.DataFrame:
        """Normalize scraped data using team name mapping.

        Applies normalize_team_name to home and away team columns to convert
        raw scraped team names into canonical identifiers.

        Args:
            scraped_df: Raw scraped DataFrame with team names.

        Returns:
            DataFrame with CFB_MATCH_COLUMNS and normalized team IDs.
        """
        if scraped_df is None or scraped_df.empty:
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        df = scraped_df.copy()

        # Normalize team names using the team mapping
        if "home_team_id" in df.columns:
            df["home_team_id"] = df["home_team_id"].apply(
                lambda x: normalize_team_name(str(x)) if pd.notna(x) else None
            )
        if "away_team_id" in df.columns:
            df["away_team_id"] = df["away_team_id"].apply(
                lambda x: normalize_team_name(str(x)) if pd.notna(x) else None
            )

        # Ensure all required columns exist
        for col in CFB_MATCH_COLUMNS:
            if col not in df.columns:
                df[col] = None

        return df[CFB_MATCH_COLUMNS]

    def combine_sources(
        self, api_df: pd.DataFrame, scraped_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Deduplicate and merge data from API and scraper.

        Concatenates API data on top of scraped data, then drops duplicates
        keeping the first occurrence (API record) when matching on
        home_team_id, away_team_id, and game_date.

        Args:
            api_df: DataFrame from parse_api_response.
            scraped_df: DataFrame from parse_scraped_data.

        Returns:
            Combined DataFrame with duplicates removed (API preferred).
        """
        if api_df.empty and scraped_df.empty:
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        # API on top so keep="first" retains API records
        combined = pd.concat([api_df, scraped_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["home_team_id", "away_team_id", "game_date"], keep="first"
        )
        return combined.reset_index(drop=True)

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate records and exclude invalid ones.

        Exclusion criteria:
        - Null scores (home_score or away_score is null/NaN)
        - Non-integer scores (float with decimal, string, etc.)
        - Scores exceeding MAX_SCORE (250) or negative scores
        - Unrecognized team names (not in CANONICAL_TEAMS)

        Logs a warning for each excluded record.

        Args:
            df: DataFrame to validate.

        Returns:
            Validated DataFrame with only valid records.
            Returns empty DataFrame with correct schema if all excluded.
        """
        if df.empty:
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        valid_mask = pd.Series([True] * len(df), index=df.index)

        # Check null scores
        null_home = df["home_score"].isna()
        null_away = df["away_score"].isna()
        null_scores = null_home | null_away
        for idx in df[null_scores].index:
            row = df.loc[idx]
            logger.warning(
                "Excluding record with null score: game_date=%s, "
                "home_team_id=%s, away_team_id=%s",
                row.get("game_date"),
                row.get("home_team_id"),
                row.get("away_team_id"),
            )
        valid_mask &= ~null_scores

        # Check non-integer scores and out-of-range scores
        for score_col in ["home_score", "away_score"]:
            for idx in df[valid_mask].index:
                score = df.at[idx, score_col]
                if pd.isna(score):
                    # Should not reach here due to null check above, but safeguard
                    valid_mask.at[idx] = False
                    continue
                if not _is_valid_score(score):
                    logger.warning(
                        "Excluding record with invalid score: "
                        "game_date=%s, home_team_id=%s, away_team_id=%s, "
                        "%s=%s",
                        df.at[idx, "game_date"],
                        df.at[idx, "home_team_id"],
                        df.at[idx, "away_team_id"],
                        score_col,
                        score,
                    )
                    valid_mask.at[idx] = False

        # Check unrecognized teams
        for idx in df[valid_mask].index:
            home_team = df.at[idx, "home_team_id"]
            away_team = df.at[idx, "away_team_id"]

            if home_team not in CANONICAL_TEAMS:
                logger.warning(
                    "Excluding record with unrecognized home team: "
                    "game_date=%s, home_team_id=%s, away_team_id=%s",
                    df.at[idx, "game_date"],
                    home_team,
                    away_team,
                )
                valid_mask.at[idx] = False
                continue

            if away_team not in CANONICAL_TEAMS:
                logger.warning(
                    "Excluding record with unrecognized away team: "
                    "game_date=%s, home_team_id=%s, away_team_id=%s",
                    df.at[idx, "game_date"],
                    home_team,
                    away_team,
                )
                valid_mask.at[idx] = False

        result = df[valid_mask].reset_index(drop=True)

        if result.empty:
            logger.warning("No valid records remain after validation.")
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        return result

    def load_cached(self, category: str, season: int) -> pd.DataFrame | None:
        """Load cached data if fresh (< cache_ttl_hours old).

        Checks for a cached CSV file matching the category and season.
        Returns the cached DataFrame if the file modification time is within
        the TTL, otherwise returns None.

        Handles corrupted cache files by deleting them and returning None.

        Args:
            category: Data category (e.g., "game_results", "team_statistics").
            season: The season year.

        Returns:
            Cached DataFrame if fresh and valid, None otherwise.
        """
        filepath = os.path.join(self.cache_dir, f"{category}_{season}.csv")

        if not os.path.exists(filepath):
            return None

        # Check file age (TTL)
        file_mtime = os.path.getmtime(filepath)
        current_time = time.time()
        age_hours = (current_time - file_mtime) / 3600

        if age_hours >= self.cache_ttl_hours:
            logger.info(
                "Cache file %s is stale (%.1f hours old, TTL=%d hours).",
                filepath,
                age_hours,
                self.cache_ttl_hours,
            )
            return None

        # Attempt to read the cached file
        try:
            df = pd.read_csv(filepath)
            # Verify the file has valid schema (at least the expected columns)
            if not set(CFB_MATCH_COLUMNS).issubset(set(df.columns)):
                raise ValueError(
                    f"Expected columns {CFB_MATCH_COLUMNS}, "
                    f"got {df.columns.tolist()}"
                )
            return df
        except Exception as e:
            logger.warning(
                "Corrupted cache file %s: %s. Deleting and returning None.",
                filepath,
                str(e),
            )
            try:
                os.remove(filepath)
            except OSError as rm_err:
                logger.warning("Failed to delete corrupted cache file: %s", rm_err)
            return None

    def save_cache(self, df: pd.DataFrame, category: str, season: int) -> None:
        """Persist DataFrame as CSV in the cache directory.

        Saves the DataFrame to a CSV file named {category}_{season}.csv
        in the configured cache directory.

        Args:
            df: DataFrame to persist.
            category: Data category (e.g., "game_results", "team_statistics").
            season: The season year.
        """
        os.makedirs(self.cache_dir, exist_ok=True)
        filepath = os.path.join(self.cache_dir, f"{category}_{season}.csv")
        df.to_csv(filepath, index=False)
        logger.info("Saved cache file: %s (%d records).", filepath, len(df))
