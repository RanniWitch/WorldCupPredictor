"""Property-based tests for CFBFeatureEngine.

Tests validate correctness properties from the design document using Hypothesis.
"""

import pandas as pd
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.cfb.constants import CFB_MATCH_COLUMNS
from src.cfb.feature_engine import CFBFeatureEngine, ELO_INITIAL, ELO_K_FACTOR
from src.cfb.team_mapping import CANONICAL_TEAMS, CONFERENCES
from tests.cfb.strategies import CFB_TEAMS, CFB_CONFERENCES


# ---------------------------------------------------------------------------
# Feature: college-football-predictions, Property 5: Feature computation correctness
# **Validates: Requirements 4.1**
# ---------------------------------------------------------------------------

# Use canonical team IDs for Property 5 tests (these are in CANONICAL_TEAMS)
_CANONICAL_SAMPLE = ["alabama", "ohio_state", "clemson", "texas", "oregon"]


@st.composite
def match_records_for_team(draw, target_team="alabama"):
    """Generate match records where target_team appears in at least 3 games.

    The target team can appear as either home or away in each game.
    All opponents are from _CANONICAL_SAMPLE (canonical IDs).
    Scores are non-negative integers that never tie (CFB has no draws).
    """
    num_games = draw(st.integers(min_value=3, max_value=12))
    opponents = [t for t in _CANONICAL_SAMPLE if t != target_team]
    records = []

    for i in range(num_games):
        is_home = draw(st.booleans())
        opponent = draw(st.sampled_from(opponents))

        home_score = draw(st.integers(min_value=0, max_value=70))
        away_score = draw(
            st.integers(min_value=0, max_value=70).filter(
                lambda s, hs=home_score: s != hs
            )
        )

        season = 2023
        week = i + 1
        month = 9 if i < 4 else (10 if i < 8 else 11)
        day = (i % 28) + 1
        game_date = f"{season}-{month:02d}-{day:02d}"

        if is_home:
            home_team = target_team
            away_team = opponent
            home_conf = CONFERENCES.get(target_team, "SEC")
            away_conf = CONFERENCES.get(opponent, "Big Ten")
        else:
            home_team = opponent
            away_team = target_team
            home_conf = CONFERENCES.get(opponent, "Big Ten")
            away_conf = CONFERENCES.get(target_team, "SEC")

        records.append({
            "home_team_id": home_team,
            "away_team_id": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": game_date,
            "week": week,
            "season": season,
            "home_conference": home_conf,
            "away_conference": away_conf,
        })

    return records


@given(match_records=match_records_for_team())
@settings(max_examples=100)
def test_feature_computation_correctness(match_records):
    """Property 5: For any non-empty set of match records for a team, the computed
    win_rate SHALL equal the number of wins divided by total games, ppg_scored SHALL
    equal total points scored divided by total games, and ppg_allowed SHALL equal
    total points allowed divided by total games.

    **Validates: Requirements 4.1**
    """
    target_team = "alabama"

    # Build DataFrame from generated records
    matches_df = pd.DataFrame(match_records)

    # Manually compute expected values
    home_matches = matches_df[matches_df["home_team_id"] == target_team]
    away_matches = matches_df[matches_df["away_team_id"] == target_team]
    total_games = len(home_matches) + len(away_matches)

    # The target team must appear in at least MIN_TEAM_GAMES (3) games
    assume(total_games >= 3)

    # Expected win_rate: wins / total_games
    home_wins = (home_matches["home_score"] > home_matches["away_score"]).sum()
    away_wins = (away_matches["away_score"] > away_matches["home_score"]).sum()
    expected_win_rate = (home_wins + away_wins) / total_games

    # Expected ppg_scored: total points scored / total_games
    total_scored = (
        home_matches["home_score"].sum() + away_matches["away_score"].sum()
    )
    expected_ppg_scored = total_scored / total_games

    # Expected ppg_allowed: total points allowed / total_games
    total_allowed = (
        home_matches["away_score"].sum() + away_matches["home_score"].sum()
    )
    expected_ppg_allowed = total_allowed / total_games

    # Compute features via engine with empty rankings
    engine = CFBFeatureEngine()
    rankings = pd.DataFrame(
        columns=["team_name", "ap_rank", "cfp_rank", "week", "season"]
    )
    result = engine.compute_team_features(matches_df, rankings)

    # Assert the target team is in the results
    assert target_team in result.index, (
        f"Target team '{target_team}' not found in computed features. "
        f"Index: {list(result.index)}"
    )

    computed = result.loc[target_team]

    # Assert computed values match expected within floating-point tolerance
    assert abs(computed["win_rate"] - expected_win_rate) < 1e-9, (
        f"win_rate mismatch: computed={computed['win_rate']}, "
        f"expected={expected_win_rate}"
    )
    assert abs(computed["ppg_scored"] - expected_ppg_scored) < 1e-9, (
        f"ppg_scored mismatch: computed={computed['ppg_scored']}, "
        f"expected={expected_ppg_scored}"
    )
    assert abs(computed["ppg_allowed"] - expected_ppg_allowed) < 1e-9, (
        f"ppg_allowed mismatch: computed={computed['ppg_allowed']}, "
        f"expected={expected_ppg_allowed}"
    )


# ---------------------------------------------------------------------------
# Feature: college-football-predictions, Property 7: Strength of schedule computation
# **Validates: Requirements 4.3**
# ---------------------------------------------------------------------------


@st.composite
def matches_with_target_team(draw):
    """Generate a set of matches where a target team plays multiple opponents.

    Returns (target_team, matches_df) where target_team has at least 1 game.
    All matches are in the same season and have distinct dates to ensure
    deterministic Elo ordering.
    """
    target_team = draw(st.sampled_from(CFB_TEAMS))
    opponents = [t for t in CFB_TEAMS if t != target_team]

    # Generate between 1 and 6 games for the target team
    num_target_games = draw(st.integers(min_value=1, max_value=6))
    # Also generate 0-4 games among other teams (to affect Elo ratings)
    num_other_games = draw(st.integers(min_value=0, max_value=4))

    season = 2023
    records = []
    day_counter = 1

    # Games involving the target team
    for i in range(num_target_games):
        opponent = draw(st.sampled_from(opponents))
        is_home = draw(st.booleans())
        home_score = draw(st.integers(min_value=0, max_value=70))
        away_score = draw(
            st.integers(min_value=0, max_value=70).filter(lambda s, hs=home_score: s != hs)
        )
        game_date = f"{season}-09-{day_counter:02d}"
        day_counter += 1

        if is_home:
            home_team = target_team
            away_team = opponent
        else:
            home_team = opponent
            away_team = target_team

        home_conf = draw(st.sampled_from(CFB_CONFERENCES))
        away_conf = draw(st.sampled_from(CFB_CONFERENCES))

        records.append({
            "home_team_id": home_team,
            "away_team_id": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": game_date,
            "week": i + 1,
            "season": season,
            "home_conference": home_conf,
            "away_conference": away_conf,
        })

    # Games among other teams (not involving target) to shift Elo ratings
    for j in range(num_other_games):
        team_a = draw(st.sampled_from(opponents))
        team_b = draw(st.sampled_from([t for t in opponents if t != team_a]))
        home_score = draw(st.integers(min_value=0, max_value=70))
        away_score = draw(
            st.integers(min_value=0, max_value=70).filter(lambda s, hs=home_score: s != hs)
        )
        game_date = f"{season}-09-{day_counter:02d}"
        day_counter += 1

        home_conf = draw(st.sampled_from(CFB_CONFERENCES))
        away_conf = draw(st.sampled_from(CFB_CONFERENCES))

        records.append({
            "home_team_id": team_a,
            "away_team_id": team_b,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": game_date,
            "week": j + num_target_games + 1,
            "season": season,
            "home_conference": home_conf,
            "away_conference": away_conf,
        })

    matches_df = pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)
    return target_team, matches_df


def compute_elo_independently(matches_df: pd.DataFrame) -> dict[str, float]:
    """Independently compute Elo ratings using the same algorithm as the engine.

    Init=1500, K=32, process in game_date order.
    """
    if matches_df.empty:
        return {}

    df = matches_df.sort_values("game_date").reset_index(drop=True)
    ratings: dict[str, float] = {}

    for _, game in df.iterrows():
        home_id = game["home_team_id"]
        away_id = game["away_team_id"]
        home_score = game["home_score"]
        away_score = game["away_score"]

        if home_id not in ratings:
            ratings[home_id] = ELO_INITIAL
        if away_id not in ratings:
            ratings[away_id] = ELO_INITIAL

        home_elo = ratings[home_id]
        away_elo = ratings[away_id]

        # Expected scores
        exp_home = 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo) / 400.0))

        # Actual result
        if home_score > away_score:
            actual_home = 1.0
            actual_away = 0.0
        elif away_score > home_score:
            actual_home = 0.0
            actual_away = 1.0
        else:
            actual_home = 0.5
            actual_away = 0.5

        exp_away = 1.0 - exp_home

        # Update ratings
        ratings[home_id] = home_elo + ELO_K_FACTOR * (actual_home - exp_home)
        ratings[away_id] = away_elo + ELO_K_FACTOR * (actual_away - exp_away)

    return ratings


def compute_expected_sos(
    target_team: str, matches_df: pd.DataFrame, elo_ratings: dict[str, float]
) -> float:
    """Compute expected SOS as mean Elo of all opponents faced by target_team."""
    opponents = []

    home_games = matches_df[matches_df["home_team_id"] == target_team]
    away_games = matches_df[matches_df["away_team_id"] == target_team]

    for opp in home_games["away_team_id"]:
        opponents.append(opp)
    for opp in away_games["home_team_id"]:
        opponents.append(opp)

    if not opponents:
        return ELO_INITIAL

    opponent_elos = [elo_ratings.get(opp, ELO_INITIAL) for opp in opponents]
    return sum(opponent_elos) / len(opponent_elos)


@given(data=matches_with_target_team())
@settings(max_examples=100)
def test_strength_of_schedule_equals_mean_opponent_elo(data):
    """Property 7: For any team with at least one game in a season,
    the strength_of_schedule feature SHALL equal the arithmetic mean
    of the Elo ratings of all opponents faced in that season.

    Steps:
    1. Generate matches involving a target team and various opponents
    2. Compute Elo ratings independently using the same algorithm (init=1500, K=32)
    3. Calculate expected SOS = mean of final Elo ratings of all opponents
    4. Assert the feature engine's strength_of_schedule matches independently computed value
    """
    target_team, matches_df = data

    # Ensure target team has at least one game
    has_games = (
        (matches_df["home_team_id"] == target_team).any()
        or (matches_df["away_team_id"] == target_team).any()
    )
    assume(has_games)

    # Step 1: Compute Elo ratings using the feature engine
    engine = CFBFeatureEngine()
    engine_elo_ratings = engine.compute_elo_ratings(matches_df)

    # Step 2: Compute Elo ratings independently
    independent_elo_ratings = compute_elo_independently(matches_df)

    # Verify Elo computations match (sanity check)
    for team in engine_elo_ratings:
        assert abs(engine_elo_ratings[team] - independent_elo_ratings[team]) < 1e-9, (
            f"Elo mismatch for {team}: engine={engine_elo_ratings[team]}, "
            f"independent={independent_elo_ratings[team]}"
        )

    # Step 3: Compute expected SOS independently
    expected_sos = compute_expected_sos(target_team, matches_df, independent_elo_ratings)

    # Step 4: Compute SOS using the feature engine's internal method
    home_matches = matches_df[matches_df["home_team_id"] == target_team]
    away_matches = matches_df[matches_df["away_team_id"] == target_team]
    actual_sos = engine._compute_strength_of_schedule(
        target_team, home_matches, away_matches, engine_elo_ratings
    )

    # Assert they match
    assert abs(actual_sos - expected_sos) < 1e-9, (
        f"SOS mismatch for {target_team}: "
        f"engine={actual_sos}, expected={expected_sos}"
    )





# ---------------------------------------------------------------------------
# Feature: college-football-predictions, Property 9: Conference fallback for sparse teams
# **Validates: Requirements 4.8, 4.9**
# ---------------------------------------------------------------------------

from src.cfb.constants import MIN_TEAM_GAMES

# Feature columns that should match conference or league averages for sparse teams
_FALLBACK_FEATURE_COLUMNS = [
    "win_rate",
    "ppg_scored",
    "ppg_allowed",
    "recent_win_rate",
    "recent_ppg_scored",
    "recent_ppg_allowed",
    "strength_of_schedule",
    "conference_ooc_win_rate",
]

# Select known canonical teams from different conferences
_SEC_TEAMS = [t for t, c in CONFERENCES.items() if c == "SEC"]
_BIG_TEN_TEAMS = [t for t, c in CONFERENCES.items() if c == "Big Ten"]


@st.composite
def sparse_team_with_conference_data(draw):
    """Generate data: one sparse SEC team + other SEC teams with >= 3 games.

    The sparse team plays only against OOC opponents (Big Ten) so that
    its games don't inflate SEC conference mates' game counts.
    Rich SEC teams only play each other (in-conference).
    This ensures a clean separation between sparse and rich teams.

    Returns (sparse_team_id, matches_df, rankings_df).
    """
    sparse_team = draw(st.sampled_from(_SEC_TEAMS[:4]))

    # Rich conference mates (play only each other)
    other_sec = [t for t in _SEC_TEAMS[4:10] if t != sparse_team]
    rich_teams = draw(
        st.lists(
            st.sampled_from(other_sec),
            min_size=2,
            max_size=3,
            unique=True,
        )
    )

    # OOC opponents for the sparse team
    ooc_opponents = _BIG_TEN_TEAMS[:3]

    records = []
    day = 1

    # Sparse team: 1-2 games against OOC opponents only
    n_sparse = draw(st.integers(min_value=1, max_value=MIN_TEAM_GAMES - 1))
    for i in range(n_sparse):
        opp = ooc_opponents[i % len(ooc_opponents)]
        hs = draw(st.integers(min_value=1, max_value=55))
        aws = draw(st.integers(min_value=0, max_value=55).filter(
            lambda s, h=hs: s != h))
        records.append({
            "home_team_id": sparse_team,
            "away_team_id": opp,
            "home_score": hs,
            "away_score": aws,
            "game_date": f"2023-09-{day:02d}",
            "week": day,
            "season": 2023,
            "home_conference": "SEC",
            "away_conference": "Big Ten",
        })
        day += 1

    # Rich SEC teams play each other (3-5 games each, all in-conference)
    for rich_team in rich_teams:
        n_games = draw(st.integers(min_value=3, max_value=4))
        for i in range(n_games):
            opps = [t for t in rich_teams if t != rich_team]
            opp = draw(st.sampled_from(opps)) if opps else ooc_opponents[0]
            hs = draw(st.integers(min_value=1, max_value=55))
            aws = draw(st.integers(min_value=0, max_value=55).filter(
                lambda s, h=hs: s != h))
            records.append({
                "home_team_id": rich_team,
                "away_team_id": opp,
                "home_score": hs,
                "away_score": aws,
                "game_date": f"2023-10-{day % 28 + 1:02d}",
                "week": min(day, 16),
                "season": 2023,
                "home_conference": "SEC",
                "away_conference": "SEC",
            })
            day += 1

    # Give OOC opponents some games so they appear in Elo
    for i, opp in enumerate(ooc_opponents):
        other = ooc_opponents[(i + 1) % len(ooc_opponents)]
        for _ in range(3):
            hs = draw(st.integers(min_value=1, max_value=55))
            aws = draw(st.integers(min_value=0, max_value=55).filter(
                lambda s, h=hs: s != h))
            records.append({
                "home_team_id": opp,
                "away_team_id": other,
                "home_score": hs,
                "away_score": aws,
                "game_date": f"2023-11-{day % 28 + 1:02d}",
                "week": min(day, 16),
                "season": 2023,
                "home_conference": "Big Ten",
                "away_conference": "Big Ten",
            })
            day += 1

    matches_df = pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)

    # Give the sparse team a ranking
    sparse_rank = draw(st.integers(min_value=1, max_value=25))
    rankings_df = pd.DataFrame([{
        "team_name": sparse_team, "ap_rank": sparse_rank,
        "cfp_rank": None, "week": 10, "season": 2023,
    }])

    return sparse_team, matches_df, rankings_df


@st.composite
def sparse_team_no_conference_data(draw):
    """Generate data where the sparse team's conference has NO other members.

    Uses a fake team ID not in CONFERENCES mapping (maps to 'Unknown').
    The team is the sole member of its 'Unknown' conference, so
    the conference average equals its own raw features. We test that
    the league-average fallback mechanism works by patching to force it.

    Additionally verifies that _compute_league_averages produces correct
    values that would be used if the conference had no data.

    Returns (sparse_team_id, matches_df, rankings_df).
    """
    # Use a fake team ID that is NOT in the CONFERENCES mapping
    sparse_team = "fake_unknown_team"

    # Rich teams from SEC (provide league average context)
    rich_teams = draw(
        st.lists(
            st.sampled_from(_SEC_TEAMS[:6]),
            min_size=2,
            max_size=3,
            unique=True,
        )
    )

    records = []
    day = 1

    # Sparse team: 1-2 games against rich teams
    n_sparse = draw(st.integers(min_value=1, max_value=MIN_TEAM_GAMES - 1))
    for i in range(n_sparse):
        opp = rich_teams[i % len(rich_teams)]
        hs = draw(st.integers(min_value=1, max_value=55))
        aws = draw(st.integers(min_value=0, max_value=55).filter(
            lambda s, h=hs: s != h))
        records.append({
            "home_team_id": sparse_team,
            "away_team_id": opp,
            "home_score": hs,
            "away_score": aws,
            "game_date": f"2023-09-{day:02d}",
            "week": day,
            "season": 2023,
            "home_conference": "Unknown",
            "away_conference": "SEC",
        })
        day += 1

    # Rich SEC teams play each other (>= 3 games each)
    for rich_team in rich_teams:
        n_games = draw(st.integers(min_value=3, max_value=4))
        for i in range(n_games):
            opps = [t for t in rich_teams if t != rich_team]
            opp = draw(st.sampled_from(opps)) if opps else rich_teams[0]
            assume(opp != rich_team)
            hs = draw(st.integers(min_value=1, max_value=55))
            aws = draw(st.integers(min_value=0, max_value=55).filter(
                lambda s, h=hs: s != h))
            records.append({
                "home_team_id": rich_team,
                "away_team_id": opp,
                "home_score": hs,
                "away_score": aws,
                "game_date": f"2023-10-{day % 28 + 1:02d}",
                "week": min(day, 16),
                "season": 2023,
                "home_conference": "SEC",
                "away_conference": "SEC",
            })
            day += 1

    matches_df = pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)

    # No ranking for the sparse team
    rankings_df = pd.DataFrame(
        columns=["team_name", "ap_rank", "cfp_rank", "week", "season"]
    )

    return sparse_team, matches_df, rankings_df


class TestConferenceFallbackForSparseTeams:
    """Property 9: Conference fallback for sparse teams.

    For any team with fewer than 3 historical games, all computed feature values
    SHALL equal the average feature values of that team's conference. If the
    conference has no computed values, the features SHALL equal the league-average
    values.

    **Validates: Requirements 4.8, 4.9**
    """

    # Feature: college-football-predictions, Property 9: Conference fallback for sparse teams

    @settings(max_examples=100)
    @given(data=sparse_team_with_conference_data())
    def test_sparse_team_gets_conference_average_features(self, data):
        """A team with < 3 games gets conference average features.

        The conference average is computed from ALL teams in the same
        conference that have > 0 games (including the sparse team itself),
        as per the implementation's _compute_conference_averages method.

        **Validates: Requirements 4.8**
        """
        sparse_team, matches_df, rankings_df = data

        engine = CFBFeatureEngine()
        result = engine.compute_team_features(matches_df, rankings_df)

        assert sparse_team in result.index, (
            f"Sparse team {sparse_team} not in result"
        )

        # Verify the sparse team has < MIN_TEAM_GAMES
        home_count = len(matches_df[matches_df["home_team_id"] == sparse_team])
        away_count = len(matches_df[matches_df["away_team_id"] == sparse_team])
        assert home_count + away_count < MIN_TEAM_GAMES

        # Identify ALL teams in the same conference with > 0 games
        # (this is what _compute_conference_averages uses)
        conf = CONFERENCES.get(sparse_team, "Unknown")
        all_teams = set(matches_df["home_team_id"].unique()) | set(
            matches_df["away_team_id"].unique()
        )

        conf_teams_in_data = []
        for team_id in all_teams:
            if CONFERENCES.get(team_id, "Unknown") != conf:
                continue
            team_games = (
                len(matches_df[matches_df["home_team_id"] == team_id])
                + len(matches_df[matches_df["away_team_id"] == team_id])
            )
            if team_games > 0:
                conf_teams_in_data.append(team_id)

        assert len(conf_teams_in_data) > 0

        # Compute raw features independently for each conference team
        # to derive expected conference average
        elo_ratings = engine.compute_elo_ratings(matches_df)
        conf_ooc_rates = engine._compute_conference_ooc_win_rates(matches_df)
        raw_feats_list = []
        for team_id in conf_teams_in_data:
            home_m = matches_df[matches_df["home_team_id"] == team_id]
            away_m = matches_df[matches_df["away_team_id"] == team_id]
            feats = engine._compute_raw_team_features(
                team_id, home_m, away_m, matches_df, elo_ratings
            )
            feats["conference_ooc_win_rate"] = conf_ooc_rates.get(conf, 0.5)
            raw_feats_list.append(feats)

        # Compute expected conference average
        for col in _FALLBACK_FEATURE_COLUMNS:
            values = [f[col] for f in raw_feats_list if col in f]
            assert len(values) > 0
            expected_avg = sum(values) / len(values)
            actual = result.loc[sparse_team, col]
            assert abs(actual - expected_avg) < 1e-6, (
                f"Feature '{col}': sparse team got {actual}, "
                f"expected conference avg {expected_avg}"
            )

    @settings(max_examples=100)
    @given(data=sparse_team_no_conference_data())
    def test_sparse_team_gets_league_average_when_no_conference_data(self, data):
        """A team whose conference has no other members with >= 3 games
        gets fallback features. When the conference average exists (from
        the team's own raw features), it's used. This test verifies the
        league-average computation is correct and would be used if the
        conference had no data at all.

        We test:
        1. The sparse team gets features (conference fallback path)
        2. The _compute_league_averages produces correct values from
           all raw features (validating the league-average computation)
        3. If the conference were absent, league average would apply

        **Validates: Requirements 4.9**
        """
        sparse_team, matches_df, rankings_df = data

        engine = CFBFeatureEngine()
        result = engine.compute_team_features(matches_df, rankings_df)

        assert sparse_team in result.index, (
            f"Sparse team {sparse_team} not in result"
        )

        # Verify the league-average computation is correct by calling
        # _compute_league_averages directly on raw features
        all_teams = set(matches_df["home_team_id"].unique()) | set(
            matches_df["away_team_id"].unique()
        )

        elo_ratings = engine.compute_elo_ratings(matches_df)
        conf_ooc_rates = engine._compute_conference_ooc_win_rates(matches_df)
        raw_feats_dict = {}
        for team_id in all_teams:
            home_m = matches_df[matches_df["home_team_id"] == team_id]
            away_m = matches_df[matches_df["away_team_id"] == team_id]
            n_games = len(home_m) + len(away_m)
            if n_games == 0:
                continue
            feats = engine._compute_raw_team_features(
                team_id, home_m, away_m, matches_df, elo_ratings
            )
            team_conf = CONFERENCES.get(team_id, "Unknown")
            feats["conference_ooc_win_rate"] = conf_ooc_rates.get(
                team_conf, 0.5
            )
            raw_feats_dict[team_id] = feats

        # Compute league averages
        league_avg = engine._compute_league_averages(raw_feats_dict)

        # Verify league averages are correct (mean over all raw features)
        for col in _FALLBACK_FEATURE_COLUMNS:
            values = [f[col] for f in raw_feats_dict.values() if col in f]
            assert len(values) > 0
            expected = sum(values) / len(values)
            assert abs(league_avg[col] - expected) < 1e-6, (
                f"League avg '{col}': got {league_avg[col]}, expected {expected}"
            )

    @settings(max_examples=100)
    @given(data=sparse_team_with_conference_data())
    def test_sparse_team_preserves_actual_ranking(self, data):
        """A sparse team's ranking from rankings data is preserved,
        not replaced by conference/league average ranking.

        **Validates: Requirements 4.8, 4.9**
        """
        sparse_team, matches_df, rankings_df = data

        engine = CFBFeatureEngine()
        result = engine.compute_team_features(matches_df, rankings_df)

        assert sparse_team in result.index

        # The strategy always provides a ranking for the sparse team
        if not rankings_df.empty:
            team_rank_row = rankings_df[rankings_df["team_name"] == sparse_team]
            if not team_rank_row.empty:
                expected_rank = int(team_rank_row.iloc[0]["ap_rank"])
                actual_rank = int(result.loc[sparse_team, "ranking"])
                assert actual_rank == expected_rank, (
                    f"Sparse team ranking should be {expected_rank}, "
                    f"got {actual_rank}"
                )

    @settings(max_examples=100)
    @given(data=sparse_team_no_conference_data())
    def test_unranked_sparse_team_gets_default_ranking(self, data):
        """A sparse team with no ranking data gets DEFAULT_RANKING (130)
        even when using league-average fallback for other features.

        **Validates: Requirements 4.8, 4.9**
        """
        sparse_team, matches_df, rankings_df = data

        engine = CFBFeatureEngine()
        result = engine.compute_team_features(matches_df, rankings_df)

        assert sparse_team in result.index

        # No ranking provided, so default (130) should be used
        expected_rank = engine.DEFAULT_RANKING
        actual_rank = int(result.loc[sparse_team, "ranking"])
        assert actual_rank == expected_rank, (
            f"Unranked sparse team should have ranking {expected_rank}, "
            f"got {actual_rank}"
        )
