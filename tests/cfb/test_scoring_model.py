"""Property-based tests for CFBScoringModel.

Tests validate correctness properties of the half-by-half scoring model,
including fallback ratio logic.
"""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.cfb.scoring_model import CFBScoringModel
from src.cfb.team_mapping import CONFERENCES


# =============================================================================
# Property-Based Tests
# =============================================================================


# Feature: college-football-predictions, Property 15: Half-score fallback ratio
class TestHalfScoreFallbackRatio:
    """Property tests for half-score fallback ratio.

    **Validates: Requirements 7.5**

    For any team with fewer than 10 games with half-by-half data, the
    CFB_Scoring_Model SHALL use the conference-average first-half to
    second-half ratio; if the conference average is also based on fewer
    than 10 games, it SHALL use a 50/50 ratio.
    """

    def _build_training_data(
        self,
        team_id: str,
        team_games: int,
        conference_team_ids: list[str],
        conference_games_per_team: int,
        first_half_ratio: float = 0.6,
        conference_ratio: float = 0.45,
    ) -> pd.DataFrame:
        """Build deterministic training data for scoring model tests.

        Creates games where:
        - `team_id` has exactly `team_games` appearances (as home team)
        - Other teams in the same conference have `conference_games_per_team`
          appearances each
        - Remaining rows use a filler team from a different conference to
          ensure we meet the MIN_TRAINING_SAMPLES threshold (30)

        Args:
            team_id: The target team to test fallback for.
            team_games: Number of games the target team appears in.
            conference_team_ids: Other teams in the same conference.
            conference_games_per_team: Games per conference teammate.
            first_half_ratio: The first_half/total ratio for target team games.
            conference_ratio: The first_half/total ratio for conference games.

        Returns:
            DataFrame suitable for CFBScoringModel.train().
        """
        rows = []
        # Use a filler team from a different conference as away team
        filler_away = "notre_dame"  # Independent
        filler_home = "uconn"  # Independent

        # Target team's games (as home)
        total_score = 30  # fixed total for deterministic ratios
        for i in range(team_games):
            first_half = round(total_score * first_half_ratio)
            second_half = total_score - first_half
            rows.append({
                "home_team_id": team_id,
                "away_team_id": filler_away,
                "home_first_half": first_half,
                "away_first_half": 7,
                "home_second_half": second_half,
                "away_second_half": 7,
                "game_date": f"2023-09-{(i + 1):02d}",
                "season": 2023,
            })

        # Conference teammates' games
        for conf_team in conference_team_ids:
            conf_total = 40  # fixed total for conference teams
            for j in range(conference_games_per_team):
                first_half = round(conf_total * conference_ratio)
                second_half = conf_total - first_half
                rows.append({
                    "home_team_id": conf_team,
                    "away_team_id": filler_away,
                    "home_first_half": first_half,
                    "away_first_half": 10,
                    "home_second_half": second_half,
                    "away_second_half": 10,
                    "game_date": f"2023-10-{(j + 1):02d}",
                    "season": 2023,
                })

        # Pad with filler games to meet MIN_TRAINING_SAMPLES (30)
        current_count = len(rows)
        needed = max(0, CFBScoringModel.MIN_TRAINING_SAMPLES - current_count)
        for k in range(needed):
            rows.append({
                "home_team_id": filler_home,
                "away_team_id": filler_away,
                "home_first_half": 14,
                "away_first_half": 10,
                "home_second_half": 14,
                "away_second_half": 10,
                "game_date": f"2023-11-{(k + 1):02d}",
                "season": 2023,
            })

        return pd.DataFrame(rows)

    @given(
        predicted_total=st.floats(min_value=20.0, max_value=80.0),
        predicted_spread=st.floats(min_value=-20.0, max_value=20.0),
    )
    @settings(max_examples=100)
    def test_team_with_few_games_uses_conference_average(
        self, predicted_total, predicted_spread
    ):
        """When team has < 10 games but conference has >= 10, use conference ratio.

        Setup: alabama has 5 games (< MIN_TEAM_HALF_GAMES=10).
        Conference (SEC) has other teams with enough total games (>= 10).
        Expected: _get_team_ratio returns the conference average, not team-specific.
        """
        target_team = "alabama"  # SEC
        # Use other SEC teams to build conference average
        sec_teammates = ["georgia", "lsu", "florida", "tennessee"]

        # 5 games for target (below threshold of 10)
        # 3 games each for 4 SEC teammates => 12 conference-level data points >= 10
        model = CFBScoringModel()
        df = self._build_training_data(
            team_id=target_team,
            team_games=5,
            conference_team_ids=sec_teammates,
            conference_games_per_team=3,
            first_half_ratio=0.6,
            conference_ratio=0.45,
        )
        model.train(df)

        # Verify the fallback: _get_team_ratio should return conference average
        ratio, std = model._get_team_ratio(target_team)

        # The conference ratio should NOT be the team-specific ratio (0.6)
        # because target team has < 10 games.
        # Conference pool includes target's 5 games + teammates' 12 games = 17 total
        # The conference mean should be a blend, but definitely != team ratio alone
        assert ratio != pytest.approx(0.6, abs=0.01), (
            f"Expected conference average ratio, but got team-specific ratio {ratio}"
        )

        # Verify it equals the conference average stored in the model
        conference = CONFERENCES[target_team]
        conf_mean, conf_std, conf_n = model._conference_ratios[conference]
        assert conf_n >= CFBScoringModel.MIN_TEAM_HALF_GAMES
        assert ratio == pytest.approx(conf_mean, abs=1e-10)
        assert std == pytest.approx(conf_std, abs=1e-10)

    @given(
        predicted_total=st.floats(min_value=20.0, max_value=80.0),
        predicted_spread=st.floats(min_value=-20.0, max_value=20.0),
    )
    @settings(max_examples=100)
    def test_team_and_conference_both_insufficient_uses_default(
        self, predicted_total, predicted_spread
    ):
        """When both team AND conference have < 10 games, use DEFAULT_HALF_RATIO.

        Setup: alabama has 3 games, and other SEC teams have few games so
        conference total stays below 10. Expected: _get_team_ratio returns (0.5, 0.0).
        """
        target_team = "alabama"  # SEC
        # Use 1 SEC teammate with only 2 games => total SEC data = 3 + 2 = 5 < 10
        sec_teammates = ["georgia"]

        model = CFBScoringModel()
        df = self._build_training_data(
            team_id=target_team,
            team_games=3,
            conference_team_ids=sec_teammates,
            conference_games_per_team=2,
            first_half_ratio=0.7,
            conference_ratio=0.4,
        )
        model.train(df)

        # Verify: team has 3 games < 10, conference has 3+2=5 < 10
        # Should fall through to DEFAULT_HALF_RATIO
        ratio, std = model._get_team_ratio(target_team)

        assert ratio == CFBScoringModel.DEFAULT_HALF_RATIO, (
            f"Expected DEFAULT_HALF_RATIO ({CFBScoringModel.DEFAULT_HALF_RATIO}), "
            f"got {ratio}"
        )
        assert std == 0.0, f"Expected std=0.0 for default fallback, got {std}"

    @given(
        predicted_total=st.floats(min_value=20.0, max_value=80.0),
        predicted_spread=st.floats(min_value=-20.0, max_value=20.0),
    )
    @settings(max_examples=100)
    def test_team_with_sufficient_games_uses_team_specific_ratio(
        self, predicted_total, predicted_spread
    ):
        """When team has >= 10 games, use team-specific ratio (no fallback).

        Setup: alabama has 12 games (>= MIN_TEAM_HALF_GAMES=10).
        Expected: _get_team_ratio returns the team-specific ratio.
        """
        target_team = "alabama"  # SEC
        sec_teammates = ["georgia", "lsu"]

        model = CFBScoringModel()
        df = self._build_training_data(
            team_id=target_team,
            team_games=12,
            conference_team_ids=sec_teammates,
            conference_games_per_team=2,
            first_half_ratio=0.6,
            conference_ratio=0.45,
        )
        model.train(df)

        # Verify: team has 12 games >= 10, should use team-specific ratio
        ratio, std = model._get_team_ratio(target_team)

        # The team-specific ratio should be based on the target's games
        # first_half = round(30 * 0.6) = 18, total = 30, ratio = 18/30 = 0.6
        expected_team_ratio = round(30 * 0.6) / 30.0
        assert ratio == pytest.approx(expected_team_ratio, abs=1e-10), (
            f"Expected team-specific ratio {expected_team_ratio}, got {ratio}"
        )

        # Verify it's stored as team-specific in the model
        team_mean, team_std, team_n = model._team_ratios[target_team]
        assert team_n >= CFBScoringModel.MIN_TEAM_HALF_GAMES
        assert ratio == pytest.approx(team_mean, abs=1e-10)

    @given(
        predicted_total=st.floats(min_value=20.0, max_value=80.0),
        predicted_spread=st.floats(min_value=-20.0, max_value=20.0),
    )
    @settings(max_examples=100)
    def test_unknown_team_uses_default_ratio(
        self, predicted_total, predicted_spread
    ):
        """A team not present in training data at all should get DEFAULT_HALF_RATIO."""
        # Train with some SEC teams, then query a team that wasn't in training
        model = CFBScoringModel()
        sec_teammates = ["georgia", "lsu", "florida", "tennessee"]

        df = self._build_training_data(
            team_id="alabama",
            team_games=12,
            conference_team_ids=sec_teammates,
            conference_games_per_team=3,
            first_half_ratio=0.6,
            conference_ratio=0.45,
        )
        model.train(df)

        # Query a team that has no data and whose conference might not have
        # sufficient data (or the team doesn't exist in CONFERENCES)
        unknown_team = "nonexistent_team"
        ratio, std = model._get_team_ratio(unknown_team)

        assert ratio == CFBScoringModel.DEFAULT_HALF_RATIO
        assert std == 0.0

    @given(
        predicted_total=st.floats(min_value=20.0, max_value=80.0),
        predicted_spread=st.floats(min_value=-20.0, max_value=20.0),
    )
    @settings(max_examples=100)
    def test_fallback_ratio_affects_predictions(
        self, predicted_total, predicted_spread
    ):
        """Verify that fallback ratio is actually used in predict() output.

        When a team uses conference fallback, its first-half prediction should
        reflect the conference ratio, not its own sparse data.
        """
        target_team = "alabama"  # SEC, will have < 10 games
        sec_teammates = ["georgia", "lsu", "florida", "tennessee"]

        model = CFBScoringModel()
        df = self._build_training_data(
            team_id=target_team,
            team_games=5,  # < 10, triggers conference fallback
            conference_team_ids=sec_teammates,
            conference_games_per_team=3,  # 12 conference games >= 10
            first_half_ratio=0.6,
            conference_ratio=0.45,
        )
        model.train(df)

        # Get the conference ratio that will be used
        conf_ratio, _ = model._get_team_ratio(target_team)

        # Make a prediction with the target team as home
        result = model.predict(
            home_team_id=target_team,
            away_team_id="notre_dame",
            predicted_total=predicted_total,
            predicted_spread=predicted_spread,
        )

        if result is not None:
            # Calculate expected home team total
            home_total = max((predicted_total + predicted_spread) / 2.0, 0.0)
            expected_first_half = round(home_total * conf_ratio)
            expected_first_half = max(expected_first_half, 0)

            assert result["predicted_home_first_half"] == expected_first_half, (
                f"Expected first half {expected_first_half} using conference ratio "
                f"{conf_ratio}, got {result['predicted_home_first_half']}"
            )
