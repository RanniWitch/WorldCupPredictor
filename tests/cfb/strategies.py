"""Custom Hypothesis strategies for CFB property-based tests."""

from hypothesis import strategies as st


# --- Constants for CFB strategies ---

CFB_TEAMS = [
    "Alabama", "Ohio State", "Georgia", "Michigan", "Clemson",
    "Texas", "Oregon", "Penn State", "Florida State", "USC",
]

CFB_CONFERENCES = ["SEC", "Big Ten", "ACC", "Big 12", "Pac-12"]


# --- CFB Match Record Strategy ---
# Generates a single valid CFB game record dict. Scores are non-negative
# integers (0-100 typical range), and NO draws (home_score != away_score).

@st.composite
def cfb_match_record(draw):
    """Generate a valid CFB game record dict.

    Keys: home_team_id, away_team_id, home_score, away_score, game_date,
    week, season, home_conference, away_conference.

    Scores are non-negative integers in [0, 100] and guaranteed to differ
    (no draws in college football).
    """
    home_team = draw(st.sampled_from(CFB_TEAMS))
    away_team = draw(
        st.sampled_from([t for t in CFB_TEAMS if t != home_team])
    )

    home_score = draw(st.integers(min_value=0, max_value=100))
    away_score = draw(
        st.integers(min_value=0, max_value=100).filter(lambda s: s != home_score)
    )

    season = draw(st.integers(min_value=2000, max_value=2024))
    week = draw(st.integers(min_value=1, max_value=16))
    month = draw(st.integers(min_value=8, max_value=12))
    day = draw(st.integers(min_value=1, max_value=28))
    game_date = f"{season}-{month:02d}-{day:02d}"

    home_conference = draw(st.sampled_from(CFB_CONFERENCES))
    away_conference = draw(st.sampled_from(CFB_CONFERENCES))

    return {
        "home_team_id": home_team,
        "away_team_id": away_team,
        "home_score": home_score,
        "away_score": away_score,
        "game_date": game_date,
        "week": week,
        "season": season,
        "home_conference": home_conference,
        "away_conference": away_conference,
    }


# --- CFB Match List Strategy ---
# Generates a list of cfb_match_record dicts (1-20 items).

cfb_match_list = st.lists(cfb_match_record(), min_size=1, max_size=20)


# --- CFB Half Score Record Strategy ---
# Generates a game record with half-by-half scoring data.

@st.composite
def cfb_half_score_record(draw):
    """Generate a CFB game record with half-by-half scoring data.

    Keys: home_team_id, away_team_id, home_first_half, away_first_half,
    home_second_half, away_second_half, game_date, season.

    Half scores are non-negative integers and sum to reasonable totals.
    """
    home_team = draw(st.sampled_from(CFB_TEAMS))
    away_team = draw(
        st.sampled_from([t for t in CFB_TEAMS if t != home_team])
    )

    # Half scores: non-negative integers summing to reasonable game totals
    home_first_half = draw(st.integers(min_value=0, max_value=42))
    home_second_half = draw(st.integers(min_value=0, max_value=42))
    away_first_half = draw(st.integers(min_value=0, max_value=42))
    away_second_half = draw(st.integers(min_value=0, max_value=42))

    season = draw(st.integers(min_value=2000, max_value=2024))
    month = draw(st.integers(min_value=8, max_value=12))
    day = draw(st.integers(min_value=1, max_value=28))
    game_date = f"{season}-{month:02d}-{day:02d}"

    return {
        "home_team_id": home_team,
        "away_team_id": away_team,
        "home_first_half": home_first_half,
        "away_first_half": away_first_half,
        "home_second_half": home_second_half,
        "away_second_half": away_second_half,
        "game_date": game_date,
        "season": season,
    }


# --- CFB Feature Vector Strategy ---
# Generates a valid matchup feature vector dict with all 22 features.

@st.composite
def cfb_feature_vector(draw):
    """Generate a valid matchup feature vector dict with all 22 features.

    Value ranges:
    - Probabilities/rates: [0.0, 1.0]
    - Points per game: [0.0, 70.0]
    - Rankings: [1, 130]
    - Strength of schedule (Elo-based): [800.0, 2000.0]
    - Home field advantage: [-0.5, 0.5]
    - Conference strength diff: [-1.0, 1.0]
    - Ranking gap: [-129, 129]
    """
    return {
        "home_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "home_ppg_scored": draw(st.floats(min_value=0.0, max_value=70.0)),
        "home_ppg_allowed": draw(st.floats(min_value=0.0, max_value=70.0)),
        "home_recent_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "home_recent_ppg_scored": draw(st.floats(min_value=0.0, max_value=70.0)),
        "home_recent_ppg_allowed": draw(st.floats(min_value=0.0, max_value=70.0)),
        "home_strength_of_schedule": draw(st.floats(min_value=800.0, max_value=2000.0)),
        "home_ranking": draw(st.integers(min_value=1, max_value=130)),
        "home_conference_ooc_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "away_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "away_ppg_scored": draw(st.floats(min_value=0.0, max_value=70.0)),
        "away_ppg_allowed": draw(st.floats(min_value=0.0, max_value=70.0)),
        "away_recent_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "away_recent_ppg_scored": draw(st.floats(min_value=0.0, max_value=70.0)),
        "away_recent_ppg_allowed": draw(st.floats(min_value=0.0, max_value=70.0)),
        "away_strength_of_schedule": draw(st.floats(min_value=800.0, max_value=2000.0)),
        "away_ranking": draw(st.integers(min_value=1, max_value=130)),
        "away_conference_ooc_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "home_field_advantage": draw(st.floats(min_value=-0.5, max_value=0.5)),
        "h2h_win_rate": draw(st.floats(min_value=0.0, max_value=1.0)),
        "conference_strength_diff": draw(st.floats(min_value=-1.0, max_value=1.0)),
        "ranking_gap": draw(st.integers(min_value=-129, max_value=129)),
    }


# --- Invalid Score Strategy ---
# Generates scores outside valid range: negative integers, floats, values > 250, None.

invalid_score = st.one_of(
    st.integers(min_value=-1000, max_value=-1),       # Negative integers
    st.floats(min_value=0.1, max_value=100.0).filter(
        lambda x: x != int(x)
    ),                                                  # Non-integer floats
    st.integers(min_value=251, max_value=1000),        # Values > 250
    st.none(),                                          # None values
)


# --- CFB API Response Strategy ---
# Generates mock API response list of dicts matching the API client output format.

@st.composite
def cfb_api_response(draw):
    """Generate a mock API response list of dicts matching CFB_API_Client output.

    Each dict has: home_team, away_team, home_score, away_score, game_date,
    week, home_conference, away_conference.
    """
    n_games = draw(st.integers(min_value=1, max_value=15))
    games = []

    for _ in range(n_games):
        home_team = draw(st.sampled_from(CFB_TEAMS))
        away_team = draw(
            st.sampled_from([t for t in CFB_TEAMS if t != home_team])
        )
        home_score = draw(st.integers(min_value=0, max_value=100))
        away_score = draw(
            st.integers(min_value=0, max_value=100).filter(lambda s: s != home_score)
        )
        season = draw(st.integers(min_value=2000, max_value=2024))
        week = draw(st.integers(min_value=1, max_value=16))
        month = draw(st.integers(min_value=8, max_value=12))
        day = draw(st.integers(min_value=1, max_value=28))
        game_date = f"{season}-{month:02d}-{day:02d}"

        games.append({
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_date": game_date,
            "week": week,
            "home_conference": draw(st.sampled_from(CFB_CONFERENCES)),
            "away_conference": draw(st.sampled_from(CFB_CONFERENCES)),
        })

    return games
