"""Property-based tests for CFB predictions endpoint.

Uses Hypothesis to verify universal correctness properties of the CFB API.
"""

from unittest.mock import patch, MagicMock

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)

# The 14 required fields in every CFB prediction object
REQUIRED_CFB_FIELDS = [
    "home_team",
    "away_team",
    "game_date",
    "home_win_prob",
    "away_win_prob",
    "predicted_spread",
    "predicted_total",
    "over_40_5_prob",
    "over_50_5_prob",
    "over_60_5_prob",
    "predicted_home_first_half",
    "predicted_away_first_half",
    "predicted_home_second_half",
    "predicted_away_second_half",
]


# --- Strategies ---


@st.composite
def cfb_prediction_dataframe_strategy(draw):
    """Generate a valid CFB predictions DataFrame with varying rows and values.

    Produces DataFrames matching the column schema expected by services_cfb.py
    when converting predictor output to CFBPrediction objects.
    """
    n_rows = draw(st.integers(min_value=1, max_value=15))

    home_teams = draw(st.lists(
        st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("L", "N", "Zs"))),
        min_size=n_rows, max_size=n_rows,
    ))
    away_teams = draw(st.lists(
        st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("L", "N", "Zs"))),
        min_size=n_rows, max_size=n_rows,
    ))
    game_dates = draw(st.lists(
        st.dates().map(lambda d: d.isoformat()),
        min_size=n_rows, max_size=n_rows,
    ))
    home_win_probs = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    away_win_probs = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    predicted_spreads = draw(st.lists(
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    predicted_totals = draw(st.lists(
        st.floats(min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    over_40_5_probs = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    over_50_5_probs = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    over_60_5_probs = draw(st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    predicted_home_first_halves = draw(st.lists(
        st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    predicted_away_first_halves = draw(st.lists(
        st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    predicted_home_second_halves = draw(st.lists(
        st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))
    predicted_away_second_halves = draw(st.lists(
        st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        min_size=n_rows, max_size=n_rows,
    ))

    df = pd.DataFrame({
        "home_team": home_teams,
        "away_team": away_teams,
        "game_date": game_dates,
        "home_win_prob": home_win_probs,
        "away_win_prob": away_win_probs,
        "predicted_spread": predicted_spreads,
        "predicted_total": predicted_totals,
        "over_40_5_prob": over_40_5_probs,
        "over_50_5_prob": over_50_5_probs,
        "over_60_5_prob": over_60_5_probs,
        "predicted_home_first_half": predicted_home_first_halves,
        "predicted_away_first_half": predicted_away_first_halves,
        "predicted_home_second_half": predicted_home_second_halves,
        "predicted_away_second_half": predicted_away_second_halves,
    })

    return df


# --- Property 3 Test ---


@pytest.mark.property
class TestCFBResponseSchemaCompleteness:
    """Property 3: Every prediction object contains all 14 required fields.

    For any valid DataFrame returned by CFBPredictor.run(), every prediction
    object in the serialized API response SHALL contain exactly the 14 fields:
    home_team, away_team, game_date, home_win_prob, away_win_prob,
    predicted_spread, predicted_total, over_40_5_prob, over_50_5_prob,
    over_60_5_prob, predicted_home_first_half, predicted_away_first_half,
    predicted_home_second_half, predicted_away_second_half.

    **Validates: Requirements 2.8**
    """

    @given(df=cfb_prediction_dataframe_strategy())
    @settings(max_examples=100, deadline=None)
    def test_schema_completeness_all_14_fields_present(self, df: pd.DataFrame):
        """Property 3: Every prediction object contains all 14 required fields.

        **Validates: Requirements 2.8**
        """
        # Clear the cache to avoid stale results between hypothesis examples
        from backend.services_cfb import _cache
        _cache.clear()

        with patch("backend.services_cfb.os.getenv", return_value="fake-cfb-api-key"), \
             patch("backend.services_cfb.CFBPredictor") as MockPredictor:
            mock_instance = MagicMock()
            mock_instance.run.return_value = df
            MockPredictor.return_value = mock_instance

            response = client.get("/api/cfb/predictions?season=2024&week=1")

        assert response.status_code == 200, (
            f"Expected 200, got {response.status_code}: {response.text}"
        )

        data = response.json()
        predictions = data["predictions"]

        # The number of predictions should match the DataFrame rows
        assert len(predictions) == len(df), (
            f"Expected {len(df)} predictions, got {len(predictions)}"
        )

        # Every prediction object must contain all 14 required fields
        for i, prediction in enumerate(predictions):
            prediction_keys = set(prediction.keys())
            required_keys = set(REQUIRED_CFB_FIELDS)

            missing = required_keys - prediction_keys
            assert not missing, (
                f"Prediction {i} is missing fields: {missing}"
            )

            # Verify each field has a non-null value
            for field in REQUIRED_CFB_FIELDS:
                assert prediction[field] is not None, (
                    f"Prediction {i} has null value for field '{field}'"
                )


# --- Property 2 Test ---


@pytest.mark.property
class TestCFBInvalidWeekValidation:
    """Property 2: Invalid week values produce 422 validation errors.

    For any integer value outside the range 1–16 (inclusive), a GET request
    to /api/cfb/predictions with that value as the week parameter SHALL
    return a 422 status code.

    **Validates: Requirements 2.4**
    """

    @given(
        week=st.one_of(st.integers(max_value=0), st.integers(min_value=17))
    )
    @settings(max_examples=100)
    def test_invalid_week_returns_422(self, week: int):
        """Property 2: Invalid week values produce 422 validation errors.

        **Validates: Requirements 2.4**
        """
        response = client.get(
            "/api/cfb/predictions",
            params={"season": 2024, "week": week},
        )
        assert response.status_code == 422, (
            f"Expected 422 for week={week}, got {response.status_code}"
        )
