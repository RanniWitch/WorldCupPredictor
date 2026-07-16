"""Client for the CollegeFootballData.com API."""

import time
from datetime import datetime

import requests

from src.exceptions import APIError, AuthenticationError, RateLimitError


class CFBAPIClient:
    """Client for CollegeFootballData.com API.

    Provides methods to fetch game results, team statistics, and rankings
    for college football seasons. Handles authentication, rate limiting,
    and timeout errors.
    """

    def __init__(self, api_key: str, base_url: str = "https://api.collegefootballdata.com"):
        """Initialize the API client.

        Args:
            api_key: Bearer token for API authentication.
            base_url: Base URL for the API (default: CollegeFootballData.com).
        """
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        })
        self._timeout = 60
        self._max_retries = 3
        self._default_retry_wait = 60

    def _validate_season(self, season: int) -> None:
        """Validate that season is within the supported range.

        Args:
            season: The season year to validate.

        Raises:
            ValueError: If season is outside 2000 to current year.
        """
        current_year = datetime.now().year
        if not (2000 <= season <= current_year):
            raise ValueError(
                f"Season must be between 2000 and {current_year}, got {season}"
            )

    def _request(self, endpoint: str, params: dict | None = None) -> list[dict]:
        """Make an authenticated API request with retry logic.

        Args:
            endpoint: API endpoint path (e.g., "/games").
            params: Query parameters for the request.

        Returns:
            Parsed JSON response as a list of dicts.

        Raises:
            AuthenticationError: If API returns 401 or 403.
            RateLimitError: After 3 retry attempts exhausted on 429.
            APIError: If API is unreachable or times out.
        """
        url = f"{self._base_url}{endpoint}"
        retries = 0

        while True:
            try:
                response = self._session.get(
                    url, params=params, timeout=self._timeout
                )
            except requests.exceptions.Timeout:
                raise APIError(
                    status_code=0,
                    message=f"Request to {endpoint} timed out after {self._timeout}s",
                )
            except requests.exceptions.ConnectionError:
                raise APIError(
                    status_code=0,
                    message=f"Unable to connect to {url}",
                )
            except requests.exceptions.RequestException as e:
                raise APIError(
                    status_code=0,
                    message=f"Request to {endpoint} failed: {e}",
                )

            # Authentication errors - raise immediately, no retry
            if response.status_code in (401, 403):
                raise AuthenticationError(
                    status_code=response.status_code,
                    message="Invalid or expired API key",
                )

            # Rate limit - retry with backoff
            if response.status_code == 429:
                retries += 1
                if retries > self._max_retries:
                    raise RateLimitError(
                        status_code=429,
                        message=(
                            f"Rate limit exceeded for {endpoint}. "
                            f"Exhausted {self._max_retries} retry attempts."
                        ),
                    )
                retry_after = self._default_retry_wait
                if "Retry-After" in response.headers:
                    try:
                        retry_after = int(response.headers["Retry-After"])
                    except (ValueError, TypeError):
                        retry_after = self._default_retry_wait
                time.sleep(retry_after)
                continue

            # Other errors
            if response.status_code >= 400:
                raise APIError(
                    status_code=response.status_code,
                    message=f"API returned error for {endpoint}: {response.text}",
                )

            return response.json()

    def get_games(self, season: int) -> list[dict]:
        """Fetch all game results for a season (regular + postseason).

        Args:
            season: The season year (2000 to current year).

        Returns:
            List of dicts with: home_team, away_team, home_score,
            away_score, game_date, week, home_conference, away_conference.

        Raises:
            ValueError: If season outside 2000-current_year.
            AuthenticationError: If API key is invalid.
            RateLimitError: After 3 retry attempts exhausted.
            APIError: If API unreachable or timeout after 60s.
        """
        self._validate_season(season)

        # Fetch regular season games
        regular_games = self._request("/games", params={
            "year": season,
            "seasonType": "regular",
        })

        # Fetch postseason games
        postseason_games = self._request("/games", params={
            "year": season,
            "seasonType": "postseason",
        })

        all_games = regular_games + postseason_games

        results = []
        for game in all_games:
            results.append({
                "home_team": game.get("home_team"),
                "away_team": game.get("away_team"),
                "home_score": game.get("home_points"),
                "away_score": game.get("away_points"),
                "game_date": game.get("start_date", ""),
                "week": game.get("week"),
                "home_conference": game.get("home_conference"),
                "away_conference": game.get("away_conference"),
            })

        return results

    def get_team_stats(self, season: int) -> list[dict]:
        """Fetch per-team offensive/defensive statistics for a season.

        Args:
            season: The season year (2000 to current year).

        Returns:
            List of dicts with: team_id, team_name, conference,
            yards_per_game, points_per_game, turnover_margin,
            third_down_conversion_rate.

        Raises:
            ValueError: If season outside 2000-current_year.
            AuthenticationError: If API key is invalid.
            RateLimitError: After 3 retry attempts exhausted.
            APIError: If API unreachable or timeout after 60s.
        """
        self._validate_season(season)

        raw_stats = self._request("/stats/season", params={
            "year": season,
        })

        # Group stats by team
        team_stats: dict[str, dict] = {}
        for stat in raw_stats:
            team_name = stat.get("team")
            if team_name not in team_stats:
                team_stats[team_name] = {
                    "team_id": team_name,
                    "team_name": team_name,
                    "conference": stat.get("conference", ""),
                }

            stat_name = stat.get("statName", "")
            stat_value = stat.get("statValue")

            if stat_name == "yardsPerGame":
                team_stats[team_name]["yards_per_game"] = _safe_float(stat_value)
            elif stat_name == "pointsPerGame":
                team_stats[team_name]["points_per_game"] = _safe_float(stat_value)
            elif stat_name == "turnoverMargin":
                team_stats[team_name]["turnover_margin"] = _safe_float(stat_value)
            elif stat_name == "thirdDownConversionRate":
                team_stats[team_name]["third_down_conversion_rate"] = _safe_float(stat_value)

        return list(team_stats.values())

    def get_rankings(self, season: int, week: int) -> list[dict]:
        """Fetch AP and CFP rankings for a given week.

        Args:
            season: The season year (2000 to current year).
            week: The week number to fetch rankings for.

        Returns:
            List of dicts with: team_name, ap_rank, cfp_rank, week.

        Raises:
            ValueError: If season outside 2000-current_year.
            AuthenticationError: If API key is invalid.
            RateLimitError: After 3 retry attempts exhausted.
            APIError: If API unreachable or timeout after 60s.
        """
        self._validate_season(season)

        raw_rankings = self._request("/rankings", params={
            "year": season,
            "week": week,
        })

        # Parse rankings response - group by team, extract AP and CFP
        team_rankings: dict[str, dict] = {}

        for poll_data in raw_rankings:
            polls = poll_data.get("polls", [])
            for poll in polls:
                poll_name = poll.get("poll", "")
                ranks = poll.get("ranks", [])

                for entry in ranks:
                    team_name = entry.get("school", "")
                    rank = entry.get("rank")

                    if team_name not in team_rankings:
                        team_rankings[team_name] = {
                            "team_name": team_name,
                            "ap_rank": None,
                            "cfp_rank": None,
                            "week": week,
                        }

                    if "AP" in poll_name.upper():
                        team_rankings[team_name]["ap_rank"] = rank
                    elif "CFP" in poll_name.upper() or "PLAYOFF" in poll_name.upper():
                        team_rankings[team_name]["cfp_rank"] = rank

        return list(team_rankings.values())


def _safe_float(value) -> float:
    """Safely convert a value to float, defaulting to 0.0."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0
