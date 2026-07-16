"""Shared fixtures and configuration for CFB tests."""

import pytest
import pandas as pd
import numpy as np

from src.cfb.constants import CFB_MATCH_COLUMNS


@pytest.fixture
def sample_matches_df():
    """Return a DataFrame of 20+ valid CFB match records."""
    teams = [
        "Alabama", "Ohio State", "Georgia", "Michigan", "Clemson",
        "Texas", "Oregon", "Penn State", "Florida State", "USC",
    ]
    conferences = ["SEC", "Big Ten", "ACC", "Big 12", "Pac-12"]

    records = [
        {"home_team_id": "Alabama", "away_team_id": "Georgia", "home_score": 28, "away_score": 24, "game_date": "2023-09-02", "week": 1, "season": 2023, "home_conference": "SEC", "away_conference": "SEC"},
        {"home_team_id": "Ohio State", "away_team_id": "Michigan", "home_score": 21, "away_score": 30, "game_date": "2023-09-09", "week": 2, "season": 2023, "home_conference": "Big Ten", "away_conference": "Big Ten"},
        {"home_team_id": "Clemson", "away_team_id": "Florida State", "home_score": 17, "away_score": 34, "game_date": "2023-09-16", "week": 3, "season": 2023, "home_conference": "ACC", "away_conference": "ACC"},
        {"home_team_id": "Texas", "away_team_id": "USC", "home_score": 42, "away_score": 35, "game_date": "2023-09-23", "week": 4, "season": 2023, "home_conference": "Big 12", "away_conference": "Pac-12"},
        {"home_team_id": "Oregon", "away_team_id": "Penn State", "home_score": 31, "away_score": 14, "game_date": "2023-09-30", "week": 5, "season": 2023, "home_conference": "Pac-12", "away_conference": "Big Ten"},
        {"home_team_id": "Georgia", "away_team_id": "Alabama", "home_score": 35, "away_score": 28, "game_date": "2023-10-07", "week": 6, "season": 2023, "home_conference": "SEC", "away_conference": "SEC"},
        {"home_team_id": "Michigan", "away_team_id": "Ohio State", "home_score": 42, "away_score": 27, "game_date": "2023-10-14", "week": 7, "season": 2023, "home_conference": "Big Ten", "away_conference": "Big Ten"},
        {"home_team_id": "Florida State", "away_team_id": "Clemson", "home_score": 24, "away_score": 21, "game_date": "2023-10-21", "week": 8, "season": 2023, "home_conference": "ACC", "away_conference": "ACC"},
        {"home_team_id": "USC", "away_team_id": "Oregon", "home_score": 28, "away_score": 38, "game_date": "2023-10-28", "week": 9, "season": 2023, "home_conference": "Pac-12", "away_conference": "Pac-12"},
        {"home_team_id": "Penn State", "away_team_id": "Texas", "home_score": 20, "away_score": 24, "game_date": "2023-11-04", "week": 10, "season": 2023, "home_conference": "Big Ten", "away_conference": "Big 12"},
        {"home_team_id": "Alabama", "away_team_id": "Texas", "home_score": 45, "away_score": 31, "game_date": "2023-11-11", "week": 11, "season": 2023, "home_conference": "SEC", "away_conference": "Big 12"},
        {"home_team_id": "Ohio State", "away_team_id": "Penn State", "home_score": 35, "away_score": 17, "game_date": "2023-11-11", "week": 11, "season": 2023, "home_conference": "Big Ten", "away_conference": "Big Ten"},
        {"home_team_id": "Georgia", "away_team_id": "Florida State", "home_score": 27, "away_score": 10, "game_date": "2023-11-18", "week": 12, "season": 2023, "home_conference": "SEC", "away_conference": "ACC"},
        {"home_team_id": "Michigan", "away_team_id": "Oregon", "home_score": 31, "away_score": 28, "game_date": "2023-11-18", "week": 12, "season": 2023, "home_conference": "Big Ten", "away_conference": "Pac-12"},
        {"home_team_id": "Clemson", "away_team_id": "USC", "home_score": 38, "away_score": 21, "game_date": "2023-11-25", "week": 13, "season": 2023, "home_conference": "ACC", "away_conference": "Pac-12"},
        {"home_team_id": "Texas", "away_team_id": "Alabama", "home_score": 34, "away_score": 31, "game_date": "2023-11-25", "week": 13, "season": 2023, "home_conference": "Big 12", "away_conference": "SEC"},
        {"home_team_id": "Oregon", "away_team_id": "Michigan", "home_score": 21, "away_score": 24, "game_date": "2023-12-02", "week": 14, "season": 2023, "home_conference": "Pac-12", "away_conference": "Big Ten"},
        {"home_team_id": "Penn State", "away_team_id": "Georgia", "home_score": 14, "away_score": 28, "game_date": "2023-12-02", "week": 14, "season": 2023, "home_conference": "Big Ten", "away_conference": "SEC"},
        {"home_team_id": "USC", "away_team_id": "Clemson", "home_score": 35, "away_score": 24, "game_date": "2023-12-09", "week": 15, "season": 2023, "home_conference": "Pac-12", "away_conference": "ACC"},
        {"home_team_id": "Florida State", "away_team_id": "Ohio State", "home_score": 21, "away_score": 17, "game_date": "2023-12-09", "week": 15, "season": 2023, "home_conference": "ACC", "away_conference": "Big Ten"},
        {"home_team_id": "Alabama", "away_team_id": "Michigan", "home_score": 27, "away_score": 20, "game_date": "2023-12-16", "week": 16, "season": 2023, "home_conference": "SEC", "away_conference": "Big Ten"},
        {"home_team_id": "Georgia", "away_team_id": "Texas", "home_score": 33, "away_score": 28, "game_date": "2023-12-16", "week": 16, "season": 2023, "home_conference": "SEC", "away_conference": "Big 12"},
    ]

    return pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)


@pytest.fixture
def sample_rankings_df():
    """Return a DataFrame of rankings data for CFB teams."""
    records = [
        {"team_name": "Alabama", "ap_rank": 1, "cfp_rank": 1, "week": 10, "season": 2023},
        {"team_name": "Georgia", "ap_rank": 2, "cfp_rank": 2, "week": 10, "season": 2023},
        {"team_name": "Michigan", "ap_rank": 3, "cfp_rank": 3, "week": 10, "season": 2023},
        {"team_name": "Ohio State", "ap_rank": 4, "cfp_rank": 4, "week": 10, "season": 2023},
        {"team_name": "Florida State", "ap_rank": 5, "cfp_rank": 5, "week": 10, "season": 2023},
        {"team_name": "Oregon", "ap_rank": 6, "cfp_rank": 6, "week": 10, "season": 2023},
        {"team_name": "Texas", "ap_rank": 7, "cfp_rank": 7, "week": 10, "season": 2023},
        {"team_name": "Penn State", "ap_rank": 8, "cfp_rank": 8, "week": 10, "season": 2023},
        {"team_name": "Clemson", "ap_rank": 12, "cfp_rank": 11, "week": 10, "season": 2023},
        {"team_name": "USC", "ap_rank": 15, "cfp_rank": 14, "week": 10, "season": 2023},
    ]

    return pd.DataFrame(records)


@pytest.fixture
def sample_team_features_df():
    """Return a DataFrame of pre-computed team features."""
    records = [
        {
            "team_id": "Alabama",
            "win_rate": 0.75,
            "ppg_scored": 35.2,
            "ppg_allowed": 18.5,
            "recent_win_rate": 0.80,
            "recent_ppg_scored": 37.0,
            "recent_ppg_allowed": 17.0,
            "strength_of_schedule": 1520.0,
            "ranking": 1,
            "conference_ooc_win_rate": 0.72,
        },
        {
            "team_id": "Ohio State",
            "win_rate": 0.70,
            "ppg_scored": 38.5,
            "ppg_allowed": 20.1,
            "recent_win_rate": 0.60,
            "recent_ppg_scored": 35.0,
            "recent_ppg_allowed": 22.0,
            "strength_of_schedule": 1490.0,
            "ranking": 4,
            "conference_ooc_win_rate": 0.68,
        },
        {
            "team_id": "Georgia",
            "win_rate": 0.85,
            "ppg_scored": 33.8,
            "ppg_allowed": 14.2,
            "recent_win_rate": 1.00,
            "recent_ppg_scored": 34.5,
            "recent_ppg_allowed": 12.0,
            "strength_of_schedule": 1540.0,
            "ranking": 2,
            "conference_ooc_win_rate": 0.72,
        },
        {
            "team_id": "Michigan",
            "win_rate": 0.80,
            "ppg_scored": 31.0,
            "ppg_allowed": 15.8,
            "recent_win_rate": 0.80,
            "recent_ppg_scored": 33.0,
            "recent_ppg_allowed": 14.0,
            "strength_of_schedule": 1480.0,
            "ranking": 3,
            "conference_ooc_win_rate": 0.68,
        },
        {
            "team_id": "Clemson",
            "win_rate": 0.55,
            "ppg_scored": 28.5,
            "ppg_allowed": 22.0,
            "recent_win_rate": 0.60,
            "recent_ppg_scored": 30.0,
            "recent_ppg_allowed": 21.0,
            "strength_of_schedule": 1420.0,
            "ranking": 12,
            "conference_ooc_win_rate": 0.60,
        },
        {
            "team_id": "Texas",
            "win_rate": 0.70,
            "ppg_scored": 36.0,
            "ppg_allowed": 21.5,
            "recent_win_rate": 0.80,
            "recent_ppg_scored": 38.0,
            "recent_ppg_allowed": 20.0,
            "strength_of_schedule": 1450.0,
            "ranking": 7,
            "conference_ooc_win_rate": 0.65,
        },
        {
            "team_id": "Oregon",
            "win_rate": 0.65,
            "ppg_scored": 34.2,
            "ppg_allowed": 23.0,
            "recent_win_rate": 0.60,
            "recent_ppg_scored": 32.0,
            "recent_ppg_allowed": 25.0,
            "strength_of_schedule": 1430.0,
            "ranking": 6,
            "conference_ooc_win_rate": 0.58,
        },
        {
            "team_id": "Penn State",
            "win_rate": 0.60,
            "ppg_scored": 29.5,
            "ppg_allowed": 19.0,
            "recent_win_rate": 0.40,
            "recent_ppg_scored": 27.0,
            "recent_ppg_allowed": 21.0,
            "strength_of_schedule": 1470.0,
            "ranking": 8,
            "conference_ooc_win_rate": 0.68,
        },
        {
            "team_id": "Florida State",
            "win_rate": 0.65,
            "ppg_scored": 30.0,
            "ppg_allowed": 19.5,
            "recent_win_rate": 0.80,
            "recent_ppg_scored": 31.0,
            "recent_ppg_allowed": 18.0,
            "strength_of_schedule": 1410.0,
            "ranking": 5,
            "conference_ooc_win_rate": 0.60,
        },
        {
            "team_id": "USC",
            "win_rate": 0.50,
            "ppg_scored": 32.0,
            "ppg_allowed": 26.0,
            "recent_win_rate": 0.40,
            "recent_ppg_scored": 30.0,
            "recent_ppg_allowed": 28.0,
            "strength_of_schedule": 1400.0,
            "ranking": 15,
            "conference_ooc_win_rate": 0.58,
        },
    ]

    df = pd.DataFrame(records)
    df = df.set_index("team_id")
    return df


@pytest.fixture
def empty_matches_df():
    """Return an empty DataFrame with the correct CFB_MATCH_COLUMNS schema."""
    return pd.DataFrame(columns=CFB_MATCH_COLUMNS)
