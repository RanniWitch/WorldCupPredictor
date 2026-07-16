"""Property-based tests for CFB Data Pipeline.

Uses Hypothesis to verify correctness properties of the CFBDataPipeline class.
"""

import pandas as pd
import numpy as np
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.cfb.constants import CFB_MATCH_COLUMNS, MAX_SCORE
from src.cfb.data_pipeline import CFBDataPipeline
from src.cfb.team_mapping import CANONICAL_TEAMS
from tests.cfb.strategies import cfb_match_record, invalid_score


# Canonical team IDs used by the pipeline (lowercase with underscores)
CANONICAL_TEAM_IDS = [
    "alabama", "ohio_state", "georgia", "michigan", "clemson",
    "texas", "oregon", "penn_state", "florida_state", "usc",
]

CONFERENCES = ["SEC", "Big Ten", "ACC", "Big 12", "Pac-12"]


# --- Strategies for Property 1: Data validation excludes invalid records ---

# Strategy for valid canonical team names (full set)
_canonical_teams_list = sorted(CANONICAL_TEAMS)
_valid_team_st = st.sampled_from(_canonical_teams_list)

# Strategy for valid scores (non-negative integers <= 250)
_valid_score_st = st.integers(min_value=0, max_value=MAX_SCORE)

# Strategy for unrecognized team names
_unrecognized_team_st = st.text(
    alphabet=st.characters(whitelist_categories=("L",)),
    min_size=5,
    max_size=20,
).filter(lambda t: t.lower() not in CANONICAL_TEAMS)


@st.composite
def valid_cfb_record(draw):
    """Generate a single valid CFB match record using canonical team names and valid scores."""
    home_team = draw(_valid_team_st)
    away_team = draw(_valid_team_st.filter(lambda t: t != home_team))
    home_score = draw(_valid_score_st)
    away_score = draw(_valid_score_st)
    season = draw(st.integers(min_value=2000, max_value=2024))
    week = draw(st.integers(min_value=1, max_value=16))
    month = draw(st.integers(min_value=8, max_value=12))
    day = draw(st.integers(min_value=1, max_value=28))
    game_date = f"{season}-{month:02d}-{day:02d}"

    return {
        "home_team_id": home_team,
        "away_team_id": away_team,
        "home_score": home_score,
        "away_score": away_score,
        "game_date": game_date,
        "week": week,
        "season": season,
        "home_conference": "SEC",
        "away_conference": "Big Ten",
    }


@st.composite
def invalid_cfb_record(draw):
    """Generate a single invalid CFB match record.

    Randomly makes the record invalid via one of:
    - null home_score or away_score
    - negative score
    - score > 250
    - unrecognized home or away team name
    """
    home_team = draw(_valid_team_st)
    away_team = draw(_valid_team_st.filter(lambda t: t != home_team))
    home_score = draw(_valid_score_st)
    away_score = draw(_valid_score_st)
    season = draw(st.integers(min_value=2000, max_value=2024))
    week = draw(st.integers(min_value=1, max_value=16))
    month = draw(st.integers(min_value=8, max_value=12))
    day = draw(st.integers(min_value=1, max_value=28))
    game_date = f"{season}-{month:02d}-{day:02d}"

    # Choose which invalidation to apply
    invalidation = draw(st.sampled_from([
        "null_home_score",
        "null_away_score",
        "negative_home_score",
        "negative_away_score",
        "over_max_home_score",
        "over_max_away_score",
        "unrecognized_home_team",
        "unrecognized_away_team",
    ]))

    if invalidation == "null_home_score":
        home_score = None
    elif invalidation == "null_away_score":
        away_score = None
    elif invalidation == "negative_home_score":
        home_score = draw(st.integers(min_value=-1000, max_value=-1))
    elif invalidation == "negative_away_score":
        away_score = draw(st.integers(min_value=-1000, max_value=-1))
    elif invalidation == "over_max_home_score":
        home_score = draw(st.integers(min_value=251, max_value=1000))
    elif invalidation == "over_max_away_score":
        away_score = draw(st.integers(min_value=251, max_value=1000))
    elif invalidation == "unrecognized_home_team":
        home_team = draw(_unrecognized_team_st)
    elif invalidation == "unrecognized_away_team":
        away_team = draw(_unrecognized_team_st)

    return {
        "home_team_id": home_team,
        "away_team_id": away_team,
        "home_score": home_score,
        "away_score": away_score,
        "game_date": game_date,
        "week": week,
        "season": season,
        "home_conference": "SEC",
        "away_conference": "Big Ten",
    }


@st.composite
def mixed_cfb_dataframe(draw):
    """Generate a DataFrame with a mix of valid and invalid records.

    Returns a tuple of (dataframe, num_valid, num_invalid).
    """
    num_valid = draw(st.integers(min_value=0, max_value=10))
    num_invalid = draw(st.integers(min_value=0, max_value=10))
    assume(num_valid + num_invalid > 0)

    valid_records = [draw(valid_cfb_record()) for _ in range(num_valid)]
    invalid_records = [draw(invalid_cfb_record()) for _ in range(num_invalid)]

    all_records = valid_records + invalid_records
    # Shuffle to avoid positional bias
    indices = draw(st.permutations(list(range(len(all_records)))))
    shuffled = [all_records[i] for i in indices]

    df = pd.DataFrame(shuffled, columns=CFB_MATCH_COLUMNS)
    return df, num_valid, num_invalid


# Feature: college-football-predictions, Property 1: Data validation excludes invalid records
class TestDataValidationExcludesInvalidRecords:
    """Property 1: Data validation excludes invalid records.

    For any DataFrame of game records containing a mix of valid and invalid
    entries (null scores, negative scores, scores > 250, or unrecognized team
    names), the validate method SHALL return a DataFrame containing only records
    with non-negative integer scores <= 250 and recognized team names, and the
    count of excluded records SHALL equal the count of invalid records in the input.

    **Validates: Requirements 3.4, 3.5, 3.6**
    """

    @given(data=mixed_cfb_dataframe())
    @settings(max_examples=100)
    def test_no_invalid_records_in_output(self, data):
        """Assert that validate() output contains NO invalid records."""
        # Feature: college-football-predictions, Property 1: Data validation excludes invalid records
        df, num_valid, num_invalid = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop1a")
        result = pipeline.validate(df)

        for idx in range(len(result)):
            row = result.iloc[idx]

            # Scores must not be null
            assert pd.notna(row["home_score"]), (
                f"Row {idx} has null home_score in validated output"
            )
            assert pd.notna(row["away_score"]), (
                f"Row {idx} has null away_score in validated output"
            )

            # Scores must be non-negative integers <= 250
            home_s = row["home_score"]
            away_s = row["away_score"]
            assert int(home_s) == home_s, (
                f"Row {idx} home_score {home_s} is not an integer"
            )
            assert int(away_s) == away_s, (
                f"Row {idx} away_score {away_s} is not an integer"
            )
            assert 0 <= int(home_s) <= MAX_SCORE, (
                f"Row {idx} home_score {home_s} out of range [0, {MAX_SCORE}]"
            )
            assert 0 <= int(away_s) <= MAX_SCORE, (
                f"Row {idx} away_score {away_s} out of range [0, {MAX_SCORE}]"
            )

            # Teams must be recognized
            assert row["home_team_id"] in CANONICAL_TEAMS, (
                f"Row {idx} has unrecognized home_team_id: {row['home_team_id']}"
            )
            assert row["away_team_id"] in CANONICAL_TEAMS, (
                f"Row {idx} has unrecognized away_team_id: {row['away_team_id']}"
            )

    @given(data=mixed_cfb_dataframe())
    @settings(max_examples=100)
    def test_all_valid_records_preserved(self, data):
        """Assert that all valid records from input are preserved in output."""
        # Feature: college-football-predictions, Property 1: Data validation excludes invalid records
        df, num_valid, num_invalid = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop1b")
        result = pipeline.validate(df)

        assert len(result) == num_valid, (
            f"Expected {num_valid} valid records in output, got {len(result)}. "
            f"Input had {num_valid} valid and {num_invalid} invalid records."
        )

    @given(data=mixed_cfb_dataframe())
    @settings(max_examples=100)
    def test_excluded_count_equals_invalid_count(self, data):
        """Assert the count of excluded records equals the count of invalid records."""
        # Feature: college-football-predictions, Property 1: Data validation excludes invalid records
        df, num_valid, num_invalid = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop1c")
        result = pipeline.validate(df)

        excluded_count = len(df) - len(result)
        assert excluded_count == num_invalid, (
            f"Expected {num_invalid} excluded records, got {excluded_count}. "
            f"Input had {len(df)} total records ({num_valid} valid, {num_invalid} invalid)."
        )

    @given(data=mixed_cfb_dataframe())
    @settings(max_examples=100)
    def test_output_has_correct_schema(self, data):
        """Assert the output has CFB_MATCH_COLUMNS schema."""
        # Feature: college-football-predictions, Property 1: Data validation excludes invalid records
        df, num_valid, num_invalid = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop1d")
        result = pipeline.validate(df)

        assert list(result.columns) == CFB_MATCH_COLUMNS, (
            f"Expected columns {CFB_MATCH_COLUMNS}, got {list(result.columns)}"
        )


@st.composite
def overlapping_dataframes(draw):
    """Generate two DataFrames (API and scraped) with overlapping records.

    Returns a tuple of (api_df, scraped_df, overlap_keys) where:
    - api_df and scraped_df share some records by (home_team_id, away_team_id, game_date)
    - Overlapping records have DIFFERENT non-key values (scores, conferences)
    - Each also has unique (non-overlapping) records
    """
    # Generate shared keys for overlapping records (at least 1)
    n_overlap = draw(st.integers(min_value=1, max_value=5))
    n_api_unique = draw(st.integers(min_value=0, max_value=5))
    n_scraped_unique = draw(st.integers(min_value=0, max_value=5))

    overlap_keys = []
    api_records = []
    scraped_records = []

    # Generate overlapping records with distinct keys
    used_keys = set()
    for _ in range(n_overlap):
        home = draw(st.sampled_from(CANONICAL_TEAM_IDS))
        away = draw(st.sampled_from([t for t in CANONICAL_TEAM_IDS if t != home]))
        season = draw(st.integers(min_value=2000, max_value=2024))
        month = draw(st.integers(min_value=8, max_value=12))
        day = draw(st.integers(min_value=1, max_value=28))
        game_date = f"{season}-{month:02d}-{day:02d}"

        key = (home, away, game_date)
        if key in used_keys:
            continue
        used_keys.add(key)
        overlap_keys.append(key)

        week = draw(st.integers(min_value=1, max_value=16))
        home_conf = draw(st.sampled_from(CONFERENCES))
        away_conf = draw(st.sampled_from(CONFERENCES))

        # API record
        api_home_score = draw(st.integers(min_value=0, max_value=100))
        api_away_score = draw(st.integers(min_value=0, max_value=100))
        api_records.append({
            "home_team_id": home,
            "away_team_id": away,
            "home_score": api_home_score,
            "away_score": api_away_score,
            "game_date": game_date,
            "week": week,
            "season": season,
            "home_conference": home_conf,
            "away_conference": away_conf,
        })

        # Scraped record with potentially different scores/conferences
        scraped_home_score = draw(st.integers(min_value=0, max_value=100))
        scraped_away_score = draw(st.integers(min_value=0, max_value=100))
        scraped_home_conf = draw(st.sampled_from(CONFERENCES))
        scraped_away_conf = draw(st.sampled_from(CONFERENCES))
        scraped_records.append({
            "home_team_id": home,
            "away_team_id": away,
            "home_score": scraped_home_score,
            "away_score": scraped_away_score,
            "game_date": game_date,
            "week": week,
            "season": season,
            "home_conference": scraped_home_conf,
            "away_conference": scraped_away_conf,
        })

    # Generate API-only unique records
    for _ in range(n_api_unique):
        home = draw(st.sampled_from(CANONICAL_TEAM_IDS))
        away = draw(st.sampled_from([t for t in CANONICAL_TEAM_IDS if t != home]))
        season = draw(st.integers(min_value=2000, max_value=2024))
        month = draw(st.integers(min_value=8, max_value=12))
        day = draw(st.integers(min_value=1, max_value=28))
        game_date = f"{season}-{month:02d}-{day:02d}"

        key = (home, away, game_date)
        if key in used_keys:
            continue
        used_keys.add(key)

        api_records.append({
            "home_team_id": home,
            "away_team_id": away,
            "home_score": draw(st.integers(min_value=0, max_value=100)),
            "away_score": draw(st.integers(min_value=0, max_value=100)),
            "game_date": game_date,
            "week": draw(st.integers(min_value=1, max_value=16)),
            "season": season,
            "home_conference": draw(st.sampled_from(CONFERENCES)),
            "away_conference": draw(st.sampled_from(CONFERENCES)),
        })

    # Generate scraped-only unique records
    for _ in range(n_scraped_unique):
        home = draw(st.sampled_from(CANONICAL_TEAM_IDS))
        away = draw(st.sampled_from([t for t in CANONICAL_TEAM_IDS if t != home]))
        season = draw(st.integers(min_value=2000, max_value=2024))
        month = draw(st.integers(min_value=8, max_value=12))
        day = draw(st.integers(min_value=1, max_value=28))
        game_date = f"{season}-{month:02d}-{day:02d}"

        key = (home, away, game_date)
        if key in used_keys:
            continue
        used_keys.add(key)

        scraped_records.append({
            "home_team_id": home,
            "away_team_id": away,
            "home_score": draw(st.integers(min_value=0, max_value=100)),
            "away_score": draw(st.integers(min_value=0, max_value=100)),
            "game_date": game_date,
            "week": draw(st.integers(min_value=1, max_value=16)),
            "season": season,
            "home_conference": draw(st.sampled_from(CONFERENCES)),
            "away_conference": draw(st.sampled_from(CONFERENCES)),
        })

    api_df = pd.DataFrame(api_records, columns=CFB_MATCH_COLUMNS)
    scraped_df = pd.DataFrame(scraped_records, columns=CFB_MATCH_COLUMNS)

    return api_df, scraped_df, overlap_keys


# Feature: college-football-predictions, Property 2: Deduplication prefers API records
class TestDeduplicationPrefersAPIRecords:
    """Property 2: Deduplication prefers API records.

    For any two DataFrames (one from API, one from scraper) containing overlapping
    records (matching on home_team_id, away_team_id, and game_date), the
    `combine_sources` method SHALL return a DataFrame with no duplicate key
    combinations, and for every overlapping record the retained values SHALL match
    the API source DataFrame.

    **Validates: Requirements 3.3**
    """

    @given(data=overlapping_dataframes())
    @settings(max_examples=100)
    def test_no_duplicate_key_combinations(self, data):
        """Combined result has no duplicate (home_team_id, away_team_id, game_date) tuples."""
        api_df, scraped_df, overlap_keys = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop2")

        result = pipeline.combine_sources(api_df, scraped_df)

        # Assert no duplicate keys
        key_cols = ["home_team_id", "away_team_id", "game_date"]
        duplicates = result.duplicated(subset=key_cols, keep=False)
        assert not duplicates.any(), (
            f"Found duplicate key combinations in combined result: "
            f"{result[duplicates][key_cols].to_dict()}"
        )

    @given(data=overlapping_dataframes())
    @settings(max_examples=100)
    def test_overlapping_records_match_api_values(self, data):
        """For every overlapping record, retained values match the API DataFrame."""
        api_df, scraped_df, overlap_keys = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop2")

        result = pipeline.combine_sources(api_df, scraped_df)

        # For each overlapping key, verify retained values match API source
        for home, away, game_date in overlap_keys:
            result_row = result[
                (result["home_team_id"] == home)
                & (result["away_team_id"] == away)
                & (result["game_date"] == game_date)
            ]
            assert len(result_row) == 1, (
                f"Expected exactly 1 row for key ({home}, {away}, {game_date}), "
                f"got {len(result_row)}"
            )

            api_row = api_df[
                (api_df["home_team_id"] == home)
                & (api_df["away_team_id"] == away)
                & (api_df["game_date"] == game_date)
            ]

            # Verify scores and conferences match the API source
            result_vals = result_row.iloc[0]
            api_vals = api_row.iloc[0]
            assert result_vals["home_score"] == api_vals["home_score"], (
                f"home_score mismatch for ({home}, {away}, {game_date}): "
                f"got {result_vals['home_score']}, expected {api_vals['home_score']}"
            )
            assert result_vals["away_score"] == api_vals["away_score"], (
                f"away_score mismatch for ({home}, {away}, {game_date}): "
                f"got {result_vals['away_score']}, expected {api_vals['away_score']}"
            )
            assert result_vals["home_conference"] == api_vals["home_conference"], (
                f"home_conference mismatch for ({home}, {away}, {game_date})"
            )
            assert result_vals["away_conference"] == api_vals["away_conference"], (
                f"away_conference mismatch for ({home}, {away}, {game_date})"
            )

    @given(data=overlapping_dataframes())
    @settings(max_examples=100)
    def test_all_unique_records_preserved(self, data):
        """All unique (non-overlapping) records from both sources are preserved."""
        api_df, scraped_df, overlap_keys = data
        pipeline = CFBDataPipeline(cache_dir="/tmp/test_cache_prop2")

        result = pipeline.combine_sources(api_df, scraped_df)

        overlap_key_set = set(overlap_keys)

        # Check all API-only records are in the result
        for _, row in api_df.iterrows():
            key = (row["home_team_id"], row["away_team_id"], row["game_date"])
            matched = result[
                (result["home_team_id"] == row["home_team_id"])
                & (result["away_team_id"] == row["away_team_id"])
                & (result["game_date"] == row["game_date"])
            ]
            assert len(matched) >= 1, (
                f"API record with key {key} not found in combined result"
            )

        # Check all scraped-only records are in the result
        for _, row in scraped_df.iterrows():
            key = (row["home_team_id"], row["away_team_id"], row["game_date"])
            if key in overlap_key_set:
                continue  # Overlapping records handled separately
            matched = result[
                (result["home_team_id"] == row["home_team_id"])
                & (result["away_team_id"] == row["away_team_id"])
                & (result["game_date"] == row["game_date"])
            ]
            assert len(matched) >= 1, (
                f"Scraped-only record with key {key} not found in combined result"
            )


# Feature: college-football-predictions, Property 4: Team name normalization round trip

from hypothesis import assume

from src.cfb.team_mapping import (
    TEAM_NAME_MAPPING,
    CANONICAL_TEAMS,
    normalize_team_name,
)


class TestTeamNameNormalizationRoundTrip:
    """Property 4: Team name normalization round trip.

    For any team name that exists in the team name mapping dictionary,
    normalizing that name through the CFB_Data_Pipeline SHALL produce the
    corresponding canonical team identifier, and the mapping SHALL be
    deterministic (same input always produces same output).

    **Validates: Requirements 3.2**
    """

    @given(name=st.sampled_from(sorted(TEAM_NAME_MAPPING.keys())))
    @settings(max_examples=100)
    def test_normalize_known_names_returns_canonical_team(self, name):
        """For any team name in TEAM_NAME_MAPPING, normalizing it produces
        a value in CANONICAL_TEAMS."""
        result = normalize_team_name(name)
        assert result is not None, f"normalize_team_name('{name}') returned None"
        assert result in CANONICAL_TEAMS, (
            f"normalize_team_name('{name}') = '{result}' is not in CANONICAL_TEAMS"
        )

    @given(name=st.sampled_from(sorted(TEAM_NAME_MAPPING.keys())))
    @settings(max_examples=100)
    def test_normalize_is_deterministic(self, name):
        """The mapping is deterministic: calling normalize_team_name twice
        with the same input always produces the same output."""
        result1 = normalize_team_name(name)
        result2 = normalize_team_name(name)
        assert result1 == result2, (
            f"Non-deterministic: normalize_team_name('{name}') returned "
            f"'{result1}' then '{result2}'"
        )

    @given(canonical=st.sampled_from(sorted(CANONICAL_TEAMS)))
    @settings(max_examples=100)
    def test_canonical_names_normalize_to_themselves(self, canonical):
        """Canonical team names normalize to themselves."""
        result = normalize_team_name(canonical)
        assert result == canonical, (
            f"Canonical name '{canonical}' normalized to '{result}' instead of itself"
        )

    @given(name=st.sampled_from(sorted(TEAM_NAME_MAPPING.keys())))
    @settings(max_examples=100)
    def test_normalize_is_case_insensitive(self, name):
        """Case-insensitive behavior: upper, lower, and mixed case variants
        produce the same result."""
        lower_result = normalize_team_name(name.lower())
        upper_result = normalize_team_name(name.upper())
        mixed_result = normalize_team_name(name.title())

        assert lower_result == upper_result, (
            f"Case sensitivity issue: lower('{name.lower()}') -> '{lower_result}', "
            f"upper('{name.upper()}') -> '{upper_result}'"
        )
        assert lower_result == mixed_result, (
            f"Case sensitivity issue: lower('{name.lower()}') -> '{lower_result}', "
            f"title('{name.title()}') -> '{mixed_result}'"
        )

    @given(
        name=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z")),
            min_size=1,
            max_size=50,
        )
    )
    @settings(max_examples=100)
    def test_unknown_names_return_none(self, name):
        """Unknown team names that are not in TEAM_NAME_MAPPING return None."""
        # Only test names that are NOT in the mapping (case-insensitive)
        assume(name.lower().strip() not in TEAM_NAME_MAPPING)

        result = normalize_team_name(name)
        assert result is None, (
            f"Unknown name '{name}' should return None but got '{result}'"
        )
