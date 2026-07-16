"""Shared constants for the CFB prediction module."""

# DataFrame column schemas
CFB_MATCH_COLUMNS = [
    "home_team_id",
    "away_team_id",
    "home_score",
    "away_score",
    "game_date",
    "week",
    "season",
    "home_conference",
    "away_conference",
]

CFB_PREDICTION_COLUMNS = [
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

# Valid score range
MAX_SCORE = 250

# Season and week bounds
MIN_SEASON = 2000
MAX_SEASON = 2100
MIN_WEEK = 1
MAX_WEEK = 16

# Feature engine defaults
DEFAULT_RANKING = 130
FORM_WINDOW = 5
MIN_VENUE_GAMES = 5
MIN_H2H_ENCOUNTERS = 2
MIN_TEAM_GAMES = 3

# Minimum training sample thresholds
MIN_OUTCOME_SAMPLES = 50
MIN_SPREAD_SAMPLES = 50
MIN_SCORING_SAMPLES = 30
MIN_TEAM_HALF_GAMES = 10
