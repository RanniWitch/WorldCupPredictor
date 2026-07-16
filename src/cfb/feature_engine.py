"""CFB Feature Engine: computes team and matchup features for prediction models.

This module provides the CFBFeatureEngine class which computes:
- Per-team features (win rate, PPG, recent form, strength of schedule, ranking)
- Matchup features (home/away team features, home field advantage, H2H, conference diff)
- Elo ratings for strength-of-schedule calculations

Features follow the schema defined in the design document and are used as inputs
to the CFB outcome, spread, and scoring models.
"""

import logging

import pandas as pd

from src.cfb.constants import (
    DEFAULT_RANKING,
    FORM_WINDOW,
    MIN_H2H_ENCOUNTERS,
    MIN_TEAM_GAMES,
    MIN_VENUE_GAMES,
)
from src.cfb.team_mapping import CONFERENCES
from src.exceptions import FeatureComputationError

logger = logging.getLogger(__name__)

# Elo rating system parameters
ELO_INITIAL = 1500
ELO_K_FACTOR = 32

# Team feature columns produced by compute_team_features
TEAM_FEATURE_COLUMNS = [
    "team_id",
    "win_rate",
    "ppg_scored",
    "ppg_allowed",
    "recent_win_rate",
    "recent_ppg_scored",
    "recent_ppg_allowed",
    "strength_of_schedule",
    "ranking",
    "conference_ooc_win_rate",
]


class CFBFeatureEngine:
    """Computes CFB-specific team and matchup features."""

    DEFAULT_RANKING = DEFAULT_RANKING
    FORM_WINDOW = FORM_WINDOW
    MIN_VENUE_GAMES = MIN_VENUE_GAMES
    MIN_H2H_ENCOUNTERS = MIN_H2H_ENCOUNTERS
    MIN_TEAM_GAMES = MIN_TEAM_GAMES

    def compute_team_features(
        self, matches_df: pd.DataFrame, rankings: pd.DataFrame
    ) -> pd.DataFrame:
        """Compute per-team features from historical match data.

        Calculates win_rate, ppg_scored, ppg_allowed, recent form (last 5),
        strength_of_schedule (mean Elo of opponents), ranking, and
        conference out-of-conference win rate.

        For teams with fewer than MIN_TEAM_GAMES (3) games, conference average
        features are used. If conference has no data, league averages are used.

        Args:
            matches_df: DataFrame with CFB_MATCH_COLUMNS schema.
            rankings: DataFrame with columns: team_name, ap_rank, cfp_rank,
                      week, season.

        Returns:
            DataFrame indexed by team_id with feature columns.
        """
        if matches_df.empty:
            return pd.DataFrame(columns=TEAM_FEATURE_COLUMNS).set_index("team_id")

        # Sort by game_date for form calculations
        matches_df = matches_df.copy()
        if "game_date" in matches_df.columns:
            matches_df = matches_df.sort_values("game_date").reset_index(drop=True)

        # Compute Elo ratings for strength-of-schedule
        elo_ratings = self.compute_elo_ratings(matches_df)

        # Build ranking lookup from rankings DataFrame
        ranking_lookup = self._build_ranking_lookup(rankings)

        # Collect all unique team IDs
        all_teams = set(matches_df["home_team_id"].unique()) | set(
            matches_df["away_team_id"].unique()
        )

        # Compute raw features for each team
        raw_features: dict[str, dict] = {}
        team_game_counts: dict[str, int] = {}

        for team_id in all_teams:
            home_matches = matches_df[matches_df["home_team_id"] == team_id]
            away_matches = matches_df[matches_df["away_team_id"] == team_id]
            total_games = len(home_matches) + len(away_matches)
            team_game_counts[team_id] = total_games

            if total_games == 0:
                continue

            features = self._compute_raw_team_features(
                team_id, home_matches, away_matches, matches_df, elo_ratings
            )
            features["ranking"] = ranking_lookup.get(team_id, self.DEFAULT_RANKING)
            raw_features[team_id] = features

        # Compute conference OOC win rates
        conf_ooc_win_rates = self._compute_conference_ooc_win_rates(matches_df)

        # Assign conference_ooc_win_rate to each team
        for team_id in raw_features:
            conf = CONFERENCES.get(team_id, "Unknown")
            raw_features[team_id]["conference_ooc_win_rate"] = conf_ooc_win_rates.get(
                conf, 0.5
            )

        # Compute league averages for fallback
        league_avg = self._compute_league_averages(raw_features)

        # Compute conference averages for fallback
        conf_averages = self._compute_conference_averages(raw_features)

        # Apply conference/league fallbacks for teams with < MIN_TEAM_GAMES
        final_features: list[dict] = []
        for team_id in all_teams:
            game_count = team_game_counts.get(team_id, 0)

            if game_count < self.MIN_TEAM_GAMES:
                # Use conference fallback
                conf = CONFERENCES.get(team_id, "Unknown")
                if conf in conf_averages:
                    features = conf_averages[conf].copy()
                    logger.warning(
                        "Team %s has fewer than %d games, using %s conference "
                        "average features.",
                        team_id,
                        self.MIN_TEAM_GAMES,
                        conf,
                    )
                else:
                    # League-average fallback
                    features = league_avg.copy()
                    logger.warning(
                        "Team %s has fewer than %d games and conference %s has "
                        "no data, using league-average features.",
                        team_id,
                        self.MIN_TEAM_GAMES,
                        conf,
                    )
                features["team_id"] = team_id
                # Preserve actual ranking if available
                features["ranking"] = ranking_lookup.get(
                    team_id, self.DEFAULT_RANKING
                )
                final_features.append(features)
            elif team_id in raw_features:
                features = raw_features[team_id].copy()
                features["team_id"] = team_id
                final_features.append(features)

        if not final_features:
            return pd.DataFrame(columns=TEAM_FEATURE_COLUMNS).set_index("team_id")

        result = pd.DataFrame(final_features)
        result = result.set_index("team_id")
        return result

    def compute_matchup_features(
        self,
        home_team_id: str,
        away_team_id: str,
        team_features: pd.DataFrame,
        matches_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build a single-row feature vector for a matchup.

        Includes all team features for both sides (prefixed home_/away_),
        plus home_field_advantage, h2h_win_rate, conference_strength_diff,
        and ranking_gap.

        Args:
            home_team_id: Canonical ID of the home team.
            away_team_id: Canonical ID of the away team.
            team_features: DataFrame from compute_team_features, indexed by team_id.
            matches_df: DataFrame with CFB_MATCH_COLUMNS schema.

        Returns:
            Single-row DataFrame with 22 matchup feature columns.

        Raises:
            FeatureComputationError: If features cannot be computed for either team.
        """
        # Validate that both teams have features
        if home_team_id not in team_features.index:
            raise FeatureComputationError(
                f"Cannot compute features for home team: {home_team_id}"
            )
        if away_team_id not in team_features.index:
            raise FeatureComputationError(
                f"Cannot compute features for away team: {away_team_id}"
            )

        home_f = team_features.loc[home_team_id]
        away_f = team_features.loc[away_team_id]

        # Compute matchup-specific features
        home_field_adv = self._compute_home_field_advantage(
            home_team_id, matches_df
        )
        h2h_wr = self._compute_h2h_win_rate(
            home_team_id, away_team_id, matches_df
        )
        conf_strength_diff = (
            home_f["conference_ooc_win_rate"] - away_f["conference_ooc_win_rate"]
        )
        ranking_gap = int(away_f["ranking"]) - int(home_f["ranking"])

        # Build feature vector with home features first, then away, then derived
        feature_cols = [
            "win_rate",
            "ppg_scored",
            "ppg_allowed",
            "recent_win_rate",
            "recent_ppg_scored",
            "recent_ppg_allowed",
            "strength_of_schedule",
            "ranking",
            "conference_ooc_win_rate",
        ]

        row = {}
        # Home team features first
        for col in feature_cols:
            row[f"home_{col}"] = home_f[col]
        # Away team features second
        for col in feature_cols:
            row[f"away_{col}"] = away_f[col]
        # Derived matchup features last
        row["home_field_advantage"] = home_field_adv
        row["h2h_win_rate"] = h2h_wr
        row["conference_strength_diff"] = conf_strength_diff
        row["ranking_gap"] = ranking_gap

        return pd.DataFrame([row])

    def compute_elo_ratings(self, matches_df: pd.DataFrame) -> dict[str, float]:
        """Compute Elo ratings from game results for strength-of-schedule.

        Uses standard Elo with initial rating 1500 and K-factor 32.
        Games are processed in chronological order (by game_date).

        Args:
            matches_df: DataFrame with CFB_MATCH_COLUMNS schema.

        Returns:
            Dictionary mapping team_id to current Elo rating.
        """
        if matches_df.empty:
            return {}

        # Sort by game date to process in order
        df = matches_df.copy()
        if "game_date" in df.columns:
            df = df.sort_values("game_date").reset_index(drop=True)

        ratings: dict[str, float] = {}

        for _, game in df.iterrows():
            home_id = game["home_team_id"]
            away_id = game["away_team_id"]
            home_score = game["home_score"]
            away_score = game["away_score"]

            # Initialize ratings if needed
            if home_id not in ratings:
                ratings[home_id] = ELO_INITIAL
            if away_id not in ratings:
                ratings[away_id] = ELO_INITIAL

            home_elo = ratings[home_id]
            away_elo = ratings[away_id]

            # Expected scores
            exp_home = 1.0 / (1.0 + 10.0 ** ((away_elo - home_elo) / 400.0))
            exp_away = 1.0 - exp_home

            # Actual result
            if home_score > away_score:
                actual_home = 1.0
                actual_away = 0.0
            elif away_score > home_score:
                actual_home = 0.0
                actual_away = 1.0
            else:
                # Draws shouldn't happen in CFB, but handle gracefully
                actual_home = 0.5
                actual_away = 0.5

            # Update ratings
            ratings[home_id] = home_elo + ELO_K_FACTOR * (actual_home - exp_home)
            ratings[away_id] = away_elo + ELO_K_FACTOR * (actual_away - exp_away)

        return ratings

    # -------------------------------------------------------------------------
    # Private helper methods
    # -------------------------------------------------------------------------

    def _compute_raw_team_features(
        self,
        team_id: str,
        home_matches: pd.DataFrame,
        away_matches: pd.DataFrame,
        matches_df: pd.DataFrame,
        elo_ratings: dict[str, float],
    ) -> dict:
        """Compute raw features for a single team.

        Calculates win_rate, ppg_scored, ppg_allowed, recent form,
        and strength_of_schedule.
        """
        total_games = len(home_matches) + len(away_matches)

        # Win rate
        home_wins = (
            home_matches["home_score"] > home_matches["away_score"]
        ).sum()
        away_wins = (
            away_matches["away_score"] > away_matches["home_score"]
        ).sum()
        win_rate = (home_wins + away_wins) / total_games

        # Points per game scored
        total_scored = (
            home_matches["home_score"].sum() + away_matches["away_score"].sum()
        )
        ppg_scored = total_scored / total_games

        # Points per game allowed
        total_allowed = (
            home_matches["away_score"].sum() + away_matches["home_score"].sum()
        )
        ppg_allowed = total_allowed / total_games

        # Recent form (last FORM_WINDOW games)
        recent_wr, recent_ppg_s, recent_ppg_a = self._compute_recent_form(
            team_id, matches_df
        )

        # Strength of schedule: mean Elo of opponents faced
        sos = self._compute_strength_of_schedule(
            team_id, home_matches, away_matches, elo_ratings
        )

        return {
            "win_rate": win_rate,
            "ppg_scored": ppg_scored,
            "ppg_allowed": ppg_allowed,
            "recent_win_rate": recent_wr,
            "recent_ppg_scored": recent_ppg_s,
            "recent_ppg_allowed": recent_ppg_a,
            "strength_of_schedule": sos,
        }

    def _compute_recent_form(
        self, team_id: str, matches_df: pd.DataFrame
    ) -> tuple[float, float, float]:
        """Compute recent form metrics from last FORM_WINDOW games.

        Returns (recent_win_rate, recent_ppg_scored, recent_ppg_allowed).
        Uses all available games if fewer than FORM_WINDOW exist.
        Games are sorted by game_date descending.
        """
        home = matches_df[matches_df["home_team_id"] == team_id].copy()
        away = matches_df[matches_df["away_team_id"] == team_id].copy()

        records = []
        for _, m in home.iterrows():
            records.append({
                "date": m.get("game_date", ""),
                "scored": m["home_score"],
                "allowed": m["away_score"],
                "won": m["home_score"] > m["away_score"],
            })
        for _, m in away.iterrows():
            records.append({
                "date": m.get("game_date", ""),
                "scored": m["away_score"],
                "allowed": m["home_score"],
                "won": m["away_score"] > m["home_score"],
            })

        if not records:
            return 0.0, 0.0, 0.0

        # Sort by date descending, take last min(N, FORM_WINDOW)
        records.sort(key=lambda x: str(x["date"]), reverse=True)
        recent = records[: self.FORM_WINDOW]

        wins = sum(1 for r in recent if r["won"])
        scored = sum(r["scored"] for r in recent)
        allowed = sum(r["allowed"] for r in recent)
        n = len(recent)

        return wins / n, scored / n, allowed / n

    def _compute_strength_of_schedule(
        self,
        team_id: str,
        home_matches: pd.DataFrame,
        away_matches: pd.DataFrame,
        elo_ratings: dict[str, float],
    ) -> float:
        """Compute strength of schedule as mean Elo of opponents faced."""
        opponents = []

        # Opponents when playing at home
        for opp in home_matches["away_team_id"]:
            opponents.append(opp)

        # Opponents when playing away
        for opp in away_matches["home_team_id"]:
            opponents.append(opp)

        if not opponents:
            return ELO_INITIAL

        opponent_elos = [
            elo_ratings.get(opp, ELO_INITIAL) for opp in opponents
        ]
        return sum(opponent_elos) / len(opponent_elos)

    def _build_ranking_lookup(self, rankings: pd.DataFrame) -> dict[str, int]:
        """Build a team_id -> ranking lookup from rankings DataFrame.

        Uses CFP ranking if available, otherwise AP ranking.
        Returns DEFAULT_RANKING for unranked teams.

        Args:
            rankings: DataFrame with columns: team_name, ap_rank, cfp_rank,
                      week, season.

        Returns:
            Dict mapping team_id (lowercase canonical) to ranking integer.
        """
        if rankings is None or rankings.empty:
            return {}

        lookup: dict[str, int] = {}

        for _, row in rankings.iterrows():
            team_name = str(row.get("team_name", "")).lower().strip()
            # Use team_name directly as it should match canonical IDs
            # or could be mapped through normalize
            ap_rank = row.get("ap_rank")
            cfp_rank = row.get("cfp_rank")

            # Prefer CFP ranking, fall back to AP
            rank = None
            if pd.notna(cfp_rank) and cfp_rank is not None:
                try:
                    rank = int(cfp_rank)
                except (ValueError, TypeError):
                    pass
            if rank is None and pd.notna(ap_rank) and ap_rank is not None:
                try:
                    rank = int(ap_rank)
                except (ValueError, TypeError):
                    pass

            if rank is not None and team_name:
                # Only store the best (lowest) rank for each team
                if team_name not in lookup or rank < lookup[team_name]:
                    lookup[team_name] = rank

        return lookup

    def _compute_conference_ooc_win_rates(
        self, matches_df: pd.DataFrame
    ) -> dict[str, float]:
        """Compute out-of-conference win rates for each conference.

        An out-of-conference game is one where home_conference != away_conference.
        For each conference, calculates wins / total OOC games.

        Returns:
            Dict mapping conference name to OOC win rate.
        """
        if matches_df.empty:
            return {}

        # Filter to OOC games only
        ooc_mask = matches_df["home_conference"] != matches_df["away_conference"]
        ooc_games = matches_df[ooc_mask]

        if ooc_games.empty:
            return {}

        conf_wins: dict[str, int] = {}
        conf_games: dict[str, int] = {}

        for _, game in ooc_games.iterrows():
            home_conf = game["home_conference"]
            away_conf = game["away_conference"]
            home_score = game["home_score"]
            away_score = game["away_score"]

            # Track home conference
            if home_conf:
                conf_games[home_conf] = conf_games.get(home_conf, 0) + 1
                if home_score > away_score:
                    conf_wins[home_conf] = conf_wins.get(home_conf, 0) + 1

            # Track away conference
            if away_conf:
                conf_games[away_conf] = conf_games.get(away_conf, 0) + 1
                if away_score > home_score:
                    conf_wins[away_conf] = conf_wins.get(away_conf, 0) + 1

        result = {}
        for conf, games in conf_games.items():
            if games > 0:
                result[conf] = conf_wins.get(conf, 0) / games

        return result

    def _compute_league_averages(self, raw_features: dict[str, dict]) -> dict:
        """Compute league-wide average features across all teams.

        Used as a fallback when both team and conference data are unavailable.
        """
        if not raw_features:
            return {
                "win_rate": 0.5,
                "ppg_scored": 25.0,
                "ppg_allowed": 25.0,
                "recent_win_rate": 0.5,
                "recent_ppg_scored": 25.0,
                "recent_ppg_allowed": 25.0,
                "strength_of_schedule": ELO_INITIAL,
                "ranking": self.DEFAULT_RANKING,
                "conference_ooc_win_rate": 0.5,
            }

        feature_keys = [
            "win_rate",
            "ppg_scored",
            "ppg_allowed",
            "recent_win_rate",
            "recent_ppg_scored",
            "recent_ppg_allowed",
            "strength_of_schedule",
            "conference_ooc_win_rate",
        ]

        averages: dict[str, float] = {}
        for key in feature_keys:
            values = [f[key] for f in raw_features.values() if key in f]
            if values:
                averages[key] = sum(values) / len(values)
            else:
                averages[key] = 0.5 if "rate" in key else 25.0

        averages["ranking"] = self.DEFAULT_RANKING
        return averages

    def _compute_conference_averages(
        self, raw_features: dict[str, dict]
    ) -> dict[str, dict]:
        """Compute per-conference average features.

        Groups teams by conference and averages their feature values.
        Only includes conferences that have at least one team with computed features.

        Returns:
            Dict mapping conference name to average feature dict.
        """
        conf_teams: dict[str, list[dict]] = {}

        for team_id, features in raw_features.items():
            conf = CONFERENCES.get(team_id, "Unknown")
            if conf not in conf_teams:
                conf_teams[conf] = []
            conf_teams[conf].append(features)

        conf_averages: dict[str, dict] = {}

        feature_keys = [
            "win_rate",
            "ppg_scored",
            "ppg_allowed",
            "recent_win_rate",
            "recent_ppg_scored",
            "recent_ppg_allowed",
            "strength_of_schedule",
            "conference_ooc_win_rate",
        ]

        for conf, team_list in conf_teams.items():
            if not team_list:
                continue
            avg: dict[str, float] = {}
            for key in feature_keys:
                values = [t[key] for t in team_list if key in t]
                if values:
                    avg[key] = sum(values) / len(values)
                else:
                    avg[key] = 0.5 if "rate" in key else 25.0
            avg["ranking"] = self.DEFAULT_RANKING
            conf_averages[conf] = avg

        return conf_averages

    def _compute_home_field_advantage(
        self, home_team_id: str, matches_df: pd.DataFrame
    ) -> float:
        """Compute home field advantage for a venue.

        Calculates the historical home win rate at the home team's venue
        minus 0.5. Returns 0.0 if fewer than MIN_VENUE_GAMES games have
        been played there.

        For simplicity, the "venue" is approximated as "games where
        home_team_id is the home team" (i.e., the home team's stadium).
        """
        if matches_df.empty:
            return 0.0

        # All games where this team played at home
        home_games = matches_df[matches_df["home_team_id"] == home_team_id]

        if len(home_games) < self.MIN_VENUE_GAMES:
            return 0.0

        home_wins = (home_games["home_score"] > home_games["away_score"]).sum()
        home_win_rate = home_wins / len(home_games)

        return home_win_rate - 0.5

    def _compute_h2h_win_rate(
        self,
        home_team_id: str,
        away_team_id: str,
        matches_df: pd.DataFrame,
    ) -> float:
        """Compute head-to-head win rate for home team vs away team.

        Considers the last 10 encounters between the two teams (in either
        direction). Returns 0.5 if fewer than MIN_H2H_ENCOUNTERS exist.

        The "win rate" is from the perspective of home_team_id.
        """
        if matches_df.empty:
            return 0.5

        # Find all encounters between the two teams
        h2h = matches_df[
            (
                (matches_df["home_team_id"] == home_team_id)
                & (matches_df["away_team_id"] == away_team_id)
            )
            | (
                (matches_df["home_team_id"] == away_team_id)
                & (matches_df["away_team_id"] == home_team_id)
            )
        ]

        if len(h2h) < self.MIN_H2H_ENCOUNTERS:
            return 0.5

        # Sort by date descending and take last 10
        if "game_date" in h2h.columns:
            h2h = h2h.sort_values("game_date", ascending=False)
        h2h = h2h.head(10)

        # Count wins for home_team_id
        wins = 0
        for _, match in h2h.iterrows():
            if (
                match["home_team_id"] == home_team_id
                and match["home_score"] > match["away_score"]
            ):
                wins += 1
            elif (
                match["away_team_id"] == home_team_id
                and match["away_score"] > match["home_score"]
            ):
                wins += 1

        return wins / len(h2h)
