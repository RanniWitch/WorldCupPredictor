"""Unit tests for CFB prediction output formatting.

Tests the CFBFormatter class methods for header, probability, spread,
half-score, and full prediction formatting.

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5
"""

import pandas as pd
import pytest

from src.cfb.formatter import CFBFormatter


@pytest.fixture
def formatter():
    """Create a CFBFormatter instance."""
    return CFBFormatter()


class TestFormatHeader:
    """Tests for format_header (Requirement 10.1)."""

    def test_header_basic(self):
        header = CFBFormatter.format_header(2024, 5, 12)
        assert header == "=== CFB Predictions: Season 2024, Week 5 (12 games) ==="

    def test_header_single_game(self):
        header = CFBFormatter.format_header(2023, 1, 1)
        assert header == "=== CFB Predictions: Season 2023, Week 1 (1 games) ==="

    def test_header_zero_games(self):
        header = CFBFormatter.format_header(2024, 16, 0)
        assert header == "=== CFB Predictions: Season 2024, Week 16 (0 games) ==="


class TestFormatProbability:
    """Tests for format_probability (Requirement 10.3)."""

    def test_probability_65_percent(self):
        assert CFBFormatter.format_probability(0.653) == "65.3%"

    def test_probability_100_percent(self):
        assert CFBFormatter.format_probability(1.0) == "100.0%"

    def test_probability_0_percent(self):
        assert CFBFormatter.format_probability(0.0) == "0.0%"

    def test_probability_50_percent(self):
        assert CFBFormatter.format_probability(0.5) == "50.0%"

    def test_probability_rounding(self):
        # 0.7777 * 100 = 77.77, rounds to 77.8
        assert CFBFormatter.format_probability(0.7777) == "77.8%"

    def test_probability_small_value(self):
        assert CFBFormatter.format_probability(0.001) == "0.1%"


class TestFormatSpread:
    """Tests for format_spread (Requirement 10.4)."""

    def test_positive_spread(self):
        assert CFBFormatter.format_spread(7.5) == "+7.5"

    def test_negative_spread(self):
        assert CFBFormatter.format_spread(-3.0) == "-3.0"

    def test_zero_spread(self):
        assert CFBFormatter.format_spread(0.0) == "+0.0"

    def test_large_positive_spread(self):
        assert CFBFormatter.format_spread(24.5) == "+24.5"

    def test_large_negative_spread(self):
        assert CFBFormatter.format_spread(-17.0) == "-17.0"

    def test_fractional_spread(self):
        assert CFBFormatter.format_spread(3.5) == "+3.5"


class TestFormatHalfScore:
    """Tests for format_half_score (Requirement 10.5)."""

    def test_score_with_ci(self):
        assert CFBFormatter.format_half_score(14, (10, 18)) == "14 (10-18)"

    def test_score_without_ci(self):
        assert CFBFormatter.format_half_score(14) == "14"

    def test_score_zero(self):
        assert CFBFormatter.format_half_score(0) == "0"

    def test_score_zero_with_ci(self):
        assert CFBFormatter.format_half_score(0, (0, 3)) == "0 (0-3)"

    def test_score_with_none_ci(self):
        assert CFBFormatter.format_half_score(21, None) == "21"

    def test_score_large_ci(self):
        assert CFBFormatter.format_half_score(28, (20, 35)) == "28 (20-35)"


class TestFormatTotal:
    """Tests for format_total."""

    def test_total_basic(self):
        assert CFBFormatter.format_total(52.5) == "52.5"

    def test_total_integer(self):
        assert CFBFormatter.format_total(45.0) == "45.0"

    def test_total_zero(self):
        assert CFBFormatter.format_total(0.0) == "0.0"


class TestFormatOverUnder:
    """Tests for format_over_under."""

    def test_over_under_basic(self):
        result = CFBFormatter.format_over_under(0.624, 50.5)
        assert result == "O 50.5: 62.4% / U 50.5: 37.6%"

    def test_over_under_high_probability(self):
        result = CFBFormatter.format_over_under(0.9, 40.5)
        assert result == "O 40.5: 90.0% / U 40.5: 10.0%"

    def test_over_under_even(self):
        result = CFBFormatter.format_over_under(0.5, 60.5)
        assert result == "O 60.5: 50.0% / U 60.5: 50.0%"


class TestFormatPredictions:
    """Tests for format_predictions (Requirements 10.1, 10.2)."""

    def test_format_empty_dataframe(self, formatter):
        df = pd.DataFrame(columns=[
            "home_team", "away_team", "game_date",
            "home_win_prob", "away_win_prob",
            "predicted_spread", "predicted_total",
            "over_40_5_prob", "over_50_5_prob", "over_60_5_prob",
            "predicted_home_first_half", "predicted_away_first_half",
            "predicted_home_second_half", "predicted_away_second_half",
        ])
        result = formatter.format_predictions(df, 2024, 5)
        assert "=== CFB Predictions: Season 2024, Week 5 (0 games) ===" in result
        assert "No predictions available." in result

    def test_format_single_game(self, formatter):
        df = pd.DataFrame([{
            "home_team": "Alabama",
            "away_team": "Auburn",
            "game_date": "2024-10-05",
            "home_win_prob": 0.72,
            "away_win_prob": 0.28,
            "predicted_spread": 7.5,
            "predicted_total": 52.5,
            "over_40_5_prob": 0.85,
            "over_50_5_prob": 0.60,
            "over_60_5_prob": 0.25,
            "predicted_home_first_half": 14,
            "predicted_away_first_half": 7,
            "predicted_home_second_half": 17,
            "predicted_away_second_half": 10,
        }])
        result = formatter.format_predictions(df, 2024, 5)

        # Header
        assert "=== CFB Predictions: Season 2024, Week 5 (1 games) ===" in result
        # Teams
        assert "Alabama vs Auburn" in result
        # Level 1
        assert "Level 1" in result
        assert "72.0%" in result
        assert "28.0%" in result
        # Level 2
        assert "Level 2" in result
        assert "+7.5" in result
        assert "52.5" in result
        # Level 3
        assert "Level 3" in result
        assert "1H 14" in result
        assert "2H 17" in result

    def test_format_game_with_confidence_intervals(self, formatter):
        df = pd.DataFrame([{
            "home_team": "Ohio State",
            "away_team": "Michigan",
            "game_date": "2024-11-30",
            "home_win_prob": 0.55,
            "away_win_prob": 0.45,
            "predicted_spread": 3.0,
            "predicted_total": 45.0,
            "over_40_5_prob": 0.65,
            "over_50_5_prob": 0.30,
            "over_60_5_prob": 0.10,
            "predicted_home_first_half": 10,
            "predicted_away_first_half": 7,
            "predicted_home_second_half": 14,
            "predicted_away_second_half": 14,
            "home_first_half_ci": (7, 14),
            "away_first_half_ci": (4, 10),
            "home_second_half_ci": (10, 18),
            "away_second_half_ci": (10, 18),
        }])
        result = formatter.format_predictions(df, 2024, 13)

        # Confidence intervals should appear
        assert "10 (7-14)" in result
        assert "7 (4-10)" in result
        assert "14 (10-18)" in result

    def test_format_negative_spread(self, formatter):
        df = pd.DataFrame([{
            "home_team": "Vanderbilt",
            "away_team": "Georgia",
            "game_date": "2024-09-28",
            "home_win_prob": 0.15,
            "away_win_prob": 0.85,
            "predicted_spread": -21.0,
            "predicted_total": 55.0,
            "over_40_5_prob": 0.92,
            "over_50_5_prob": 0.70,
            "over_60_5_prob": 0.35,
            "predicted_home_first_half": 7,
            "predicted_away_first_half": 17,
            "predicted_home_second_half": 7,
            "predicted_away_second_half": 21,
        }])
        result = formatter.format_predictions(df, 2024, 4)

        assert "-21.0" in result
        assert "Georgia wins" in result
        assert "85.0%" in result


# =============================================================================
# Property-Based Tests (Hypothesis)
# Feature: college-football-predictions, Property 21: Output formatting correctness
# =============================================================================

import re

from hypothesis import given, settings
from hypothesis import strategies as st


class TestPropertyOutputFormattingCorrectness:
    """Property-based tests for output formatting correctness.

    **Validates: Requirements 10.3, 10.4, 10.5**

    Property 21: For any probability value p in [0, 1], the formatted display
    SHALL be a string matching the pattern "X.X%" (percentage with 1 decimal).
    For any spread value, the formatted display SHALL use "+" prefix for positive
    values and "-" prefix for negative values. For any half-score prediction, the
    formatted display SHALL show the integer score followed by confidence interval
    in parentheses.
    """

    # Feature: college-football-predictions, Property 21: Output formatting correctness

    @given(prob=st.floats(min_value=0.0, max_value=1.0))
    @settings(max_examples=100)
    def test_format_probability_matches_percentage_pattern(self, prob: float):
        """For any probability in [0, 1], output matches 'X.X%' pattern."""
        result = CFBFormatter.format_probability(prob)
        # Pattern: one or more digits, a dot, exactly one digit, then '%'
        assert re.match(r"^\d+\.\d%$", result), (
            f"format_probability({prob}) = '{result}' does not match pattern 'X.X%'"
        )

    @given(prob=st.floats(min_value=0.0, max_value=1.0))
    @settings(max_examples=100)
    def test_format_probability_exactly_one_decimal(self, prob: float):
        """For any probability in [0, 1], the percentage has exactly 1 decimal place."""
        result = CFBFormatter.format_probability(prob)
        # Remove the '%' suffix and check decimal part
        numeric_part = result.rstrip("%")
        parts = numeric_part.split(".")
        assert len(parts) == 2, (
            f"format_probability({prob}) = '{result}' does not have exactly one decimal point"
        )
        assert len(parts[1]) == 1, (
            f"format_probability({prob}) = '{result}' has {len(parts[1])} decimal places, expected 1"
        )

    @given(spread=st.floats(min_value=0.0, max_value=100.0))
    @settings(max_examples=100)
    def test_format_spread_positive_starts_with_plus(self, spread: float):
        """For any positive (or zero) spread, formatted display starts with '+'."""
        result = CFBFormatter.format_spread(spread)
        assert result.startswith("+"), (
            f"format_spread({spread}) = '{result}' does not start with '+'"
        )

    @given(spread=st.floats(min_value=-100.0, max_value=-0.01))
    @settings(max_examples=100)
    def test_format_spread_negative_starts_with_minus(self, spread: float):
        """For any negative spread, formatted display starts with '-'."""
        result = CFBFormatter.format_spread(spread)
        assert result.startswith("-"), (
            f"format_spread({spread}) = '{result}' does not start with '-'"
        )

    @given(
        score=st.integers(min_value=0, max_value=100),
        lower=st.integers(min_value=0, max_value=50),
        upper=st.integers(min_value=0, max_value=100),
    )
    @settings(max_examples=100)
    def test_format_half_score_with_ci_matches_pattern(
        self, score: int, lower: int, upper: int
    ):
        """For any half-score with CI, output matches 'N (L-U)' pattern."""
        # Ensure lower <= upper for a valid CI
        ci = (min(lower, upper), max(lower, upper))
        result = CFBFormatter.format_half_score(score, ci)
        # Pattern: integer, space, '(', integer, '-', integer, ')'
        assert re.match(r"^\d+ \(\d+-\d+\)$", result), (
            f"format_half_score({score}, {ci}) = '{result}' does not match 'N (L-U)' pattern"
        )
