"""CFB Prediction Output Formatter.

Formats prediction results for display at three levels:
- Level 1: Win/loss outcome with probability percentages
- Level 2: Point spread (+/- notation) and total with over/under odds
- Level 3: Half-by-half integer scores with confidence intervals

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5
"""

from __future__ import annotations

import pandas as pd


class CFBFormatter:
    """Formats CFB prediction results for display."""

    def format_predictions(
        self, predictions_df: pd.DataFrame, season: int, week: int
    ) -> str:
        """Format the full predictions DataFrame into a display string.

        Produces a formatted output with:
        - A header showing season, week, and game count
        - Per-game sections with Level 1, Level 2, and Level 3 predictions

        Args:
            predictions_df: DataFrame with CFB_PREDICTION_COLUMNS schema.
            season: The season year for the header.
            week: The week number for the header.

        Returns:
            Formatted string ready for display/printing.
        """
        game_count = len(predictions_df)
        lines: list[str] = []

        # Header
        lines.append(self.format_header(season, week, game_count))
        lines.append("")

        if predictions_df.empty:
            lines.append("No predictions available.")
            return "\n".join(lines)

        for idx, row in predictions_df.iterrows():
            lines.append(self._format_game(row))
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def format_header(season: int, week: int, game_count: int) -> str:
        """Format the prediction header line.

        Args:
            season: The season year.
            week: The week number.
            game_count: Number of games predicted.

        Returns:
            Formatted header string:
            "=== CFB Predictions: Season {season}, Week {week} ({n} games) ==="
        """
        return (
            f"=== CFB Predictions: Season {season}, Week {week} "
            f"({game_count} games) ==="
        )

    @staticmethod
    def format_probability(prob: float) -> str:
        """Format a probability as a percentage with 1 decimal place.

        Args:
            prob: Probability value in [0.0, 1.0].

        Returns:
            Formatted string like '65.3%'.
        """
        return f"{prob * 100:.1f}%"

    @staticmethod
    def format_spread(spread: float) -> str:
        """Format a point spread with +/- notation.

        Positive spread means home team is favored.
        Negative spread means away team is favored.

        Args:
            spread: The predicted spread value.

        Returns:
            Formatted string like '+7.5' or '-3.0'.
        """
        if spread >= 0:
            return f"+{spread:.1f}"
        else:
            return f"{spread:.1f}"

    @staticmethod
    def format_half_score(score: int, ci: tuple[int, int] | None = None) -> str:
        """Format a half score with optional confidence interval.

        Args:
            score: Predicted half score as an integer.
            ci: Optional (lower, upper) confidence interval bounds.

        Returns:
            Formatted string like '14 (10-18)' or just '14' if no CI.
        """
        if ci is not None:
            return f"{score} ({ci[0]}-{ci[1]})"
        return str(score)

    @staticmethod
    def format_total(total: float) -> str:
        """Format a predicted total points value.

        Args:
            total: The predicted total points.

        Returns:
            Formatted string with 1 decimal place.
        """
        return f"{total:.1f}"

    @staticmethod
    def format_over_under(over_prob: float, threshold: float) -> str:
        """Format over/under probability for a given threshold.

        Args:
            over_prob: Probability of going over the threshold.
            threshold: The point threshold (e.g., 40.5, 50.5, 60.5).

        Returns:
            Formatted string like 'O 50.5: 62.4% / U 50.5: 37.6%'.
        """
        under_prob = 1.0 - over_prob
        over_pct = f"{over_prob * 100:.1f}%"
        under_pct = f"{under_prob * 100:.1f}%"
        return f"O {threshold}: {over_pct} / U {threshold}: {under_pct}"

    def _format_game(self, row: pd.Series) -> str:
        """Format a single game prediction with all three levels.

        Args:
            row: A Series from the predictions DataFrame.

        Returns:
            Multi-line formatted string for one game.
        """
        home = row.get("home_team", "Unknown")
        away = row.get("away_team", "Unknown")
        game_date = row.get("game_date", "")

        lines: list[str] = []
        lines.append(f"{home} vs {away} ({game_date})")
        lines.append("-" * 40)

        # Level 1: Win/Loss with probabilities
        home_prob = row.get("home_win_prob", 0.0)
        away_prob = row.get("away_win_prob", 0.0)
        winner = home if home_prob > away_prob else away
        win_prob = max(home_prob, away_prob)
        lines.append(
            f"  Level 1 - Outcome: {winner} wins "
            f"({self.format_probability(win_prob)})"
        )
        lines.append(
            f"    {home}: {self.format_probability(home_prob)} | "
            f"{away}: {self.format_probability(away_prob)}"
        )

        # Level 2: Spread and Total
        spread = row.get("predicted_spread", 0.0)
        total = row.get("predicted_total", 0.0)
        lines.append(
            f"  Level 2 - Spread: {self.format_spread(spread)} | "
            f"Total: {self.format_total(total)}"
        )

        # Over/under odds for each threshold
        over_40_5 = row.get("over_40_5_prob", 0.5)
        over_50_5 = row.get("over_50_5_prob", 0.5)
        over_60_5 = row.get("over_60_5_prob", 0.5)
        lines.append(f"    {self.format_over_under(over_40_5, 40.5)}")
        lines.append(f"    {self.format_over_under(over_50_5, 50.5)}")
        lines.append(f"    {self.format_over_under(over_60_5, 60.5)}")

        # Level 3: Half-by-half scores
        home_1h = int(row.get("predicted_home_first_half", 0))
        away_1h = int(row.get("predicted_away_first_half", 0))
        home_2h = int(row.get("predicted_home_second_half", 0))
        away_2h = int(row.get("predicted_away_second_half", 0))

        # Check for confidence intervals (optional columns)
        home_1h_ci = self._extract_ci(row, "home_first_half_ci")
        away_1h_ci = self._extract_ci(row, "away_first_half_ci")
        home_2h_ci = self._extract_ci(row, "home_second_half_ci")
        away_2h_ci = self._extract_ci(row, "away_second_half_ci")

        lines.append("  Level 3 - Half-by-Half Scores:")
        lines.append(
            f"    {home}: 1H {self.format_half_score(home_1h, home_1h_ci)} | "
            f"2H {self.format_half_score(home_2h, home_2h_ci)}"
        )
        lines.append(
            f"    {away}: 1H {self.format_half_score(away_1h, away_1h_ci)} | "
            f"2H {self.format_half_score(away_2h, away_2h_ci)}"
        )

        return "\n".join(lines)

    @staticmethod
    def _extract_ci(
        row: pd.Series, column: str
    ) -> tuple[int, int] | None:
        """Extract confidence interval tuple from a row if present.

        Args:
            row: The DataFrame row.
            column: Name of the CI column.

        Returns:
            Tuple of (lower, upper) bounds or None if not present.
        """
        ci = row.get(column)
        if ci is not None and isinstance(ci, (list, tuple)) and len(ci) == 2:
            return (int(ci[0]), int(ci[1]))
        return None
