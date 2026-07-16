"""Unit tests for CFBAPIClient."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.cfb.api_client import CFBAPIClient
from src.exceptions import APIError, AuthenticationError, RateLimitError


@pytest.fixture
def client():
    """Create a CFBAPIClient instance with a test API key."""
    return CFBAPIClient(api_key="test-api-key-123")


class TestSuccessfulDataRetrieval:
    """Tests for successful authentication and data retrieval (mocked)."""

    def test_successful_get_games(self, client):
        """Mock successful API response for get_games, verify list[dict] return."""
        mock_regular_response = MagicMock()
        mock_regular_response.status_code = 200
        mock_regular_response.json.return_value = [
            {
                "home_team": "Alabama",
                "away_team": "Georgia",
                "home_points": 28,
                "away_points": 24,
                "start_date": "2023-09-02",
                "week": 1,
                "home_conference": "SEC",
                "away_conference": "SEC",
            }
        ]

        mock_post_response = MagicMock()
        mock_post_response.status_code = 200
        mock_post_response.json.return_value = [
            {
                "home_team": "Michigan",
                "away_team": "Ohio State",
                "home_points": 35,
                "away_points": 21,
                "start_date": "2024-01-01",
                "week": 16,
                "home_conference": "Big Ten",
                "away_conference": "Big Ten",
            }
        ]

        with patch.object(
            client._session, "get", side_effect=[mock_regular_response, mock_post_response]
        ):
            result = client.get_games(2023)

        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(g, dict) for g in result)
        assert result[0]["home_team"] == "Alabama"
        assert result[0]["away_team"] == "Georgia"
        assert result[0]["home_score"] == 28
        assert result[0]["away_score"] == 24
        assert result[0]["game_date"] == "2023-09-02"
        assert result[0]["week"] == 1
        assert result[0]["home_conference"] == "SEC"
        assert result[1]["home_team"] == "Michigan"

    def test_successful_get_team_stats(self, client):
        """Mock successful stats response for get_team_stats."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {"team": "Alabama", "conference": "SEC", "statName": "yardsPerGame", "statValue": "450.5"},
            {"team": "Alabama", "conference": "SEC", "statName": "pointsPerGame", "statValue": "35.2"},
            {"team": "Alabama", "conference": "SEC", "statName": "turnoverMargin", "statValue": "1.5"},
            {"team": "Alabama", "conference": "SEC", "statName": "thirdDownConversionRate", "statValue": "0.42"},
        ]

        with patch.object(client._session, "get", return_value=mock_response):
            result = client.get_team_stats(2023)

        assert isinstance(result, list)
        assert len(result) == 1
        team = result[0]
        assert team["team_name"] == "Alabama"
        assert team["conference"] == "SEC"
        assert team["yards_per_game"] == 450.5
        assert team["points_per_game"] == 35.2
        assert team["turnover_margin"] == 1.5
        assert team["third_down_conversion_rate"] == 0.42

    def test_successful_get_rankings(self, client):
        """Mock successful rankings response for get_rankings."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "polls": [
                    {
                        "poll": "AP Top 25",
                        "ranks": [
                            {"school": "Alabama", "rank": 1},
                            {"school": "Georgia", "rank": 2},
                        ],
                    },
                    {
                        "poll": "CFP Rankings",
                        "ranks": [
                            {"school": "Alabama", "rank": 1},
                            {"school": "Georgia", "rank": 3},
                        ],
                    },
                ]
            }
        ]

        with patch.object(client._session, "get", return_value=mock_response):
            result = client.get_rankings(2023, week=10)

        assert isinstance(result, list)
        assert len(result) == 2
        alabama = next(t for t in result if t["team_name"] == "Alabama")
        assert alabama["ap_rank"] == 1
        assert alabama["cfp_rank"] == 1
        assert alabama["week"] == 10
        georgia = next(t for t in result if t["team_name"] == "Georgia")
        assert georgia["ap_rank"] == 2
        assert georgia["cfp_rank"] == 3


class TestRateLimitRetry:
    """Tests for rate limit retry logic with exhaustion."""

    @patch("src.cfb.api_client.time.sleep")
    def test_rate_limit_retry_with_header(self, mock_sleep, client):
        """Mock 429 with Retry-After header, then success on retry."""
        mock_429_response = MagicMock()
        mock_429_response.status_code = 429
        mock_429_response.headers = {"Retry-After": "5"}

        mock_success_response = MagicMock()
        mock_success_response.status_code = 200
        mock_success_response.json.return_value = [{"home_team": "Alabama"}]

        with patch.object(
            client._session, "get", side_effect=[mock_429_response, mock_success_response]
        ):
            result = client._request("/games", params={"year": 2023})

        assert result == [{"home_team": "Alabama"}]
        mock_sleep.assert_called_once_with(5)

    @patch("src.cfb.api_client.time.sleep")
    def test_rate_limit_retry_exhausted(self, mock_sleep, client):
        """Mock 429 three times, verify RateLimitError raised after exhaustion."""
        mock_429_response = MagicMock()
        mock_429_response.status_code = 429
        mock_429_response.headers = {"Retry-After": "1"}

        with patch.object(
            client._session, "get", return_value=mock_429_response
        ):
            with pytest.raises(RateLimitError) as exc_info:
                client._request("/games")

        assert exc_info.value.status_code == 429
        assert "Rate limit exceeded" in str(exc_info.value)
        assert mock_sleep.call_count == 3


class TestAuthenticationError:
    """Tests for authentication error raises immediately."""

    def test_auth_error_no_retry(self, client):
        """Mock 401 response, verify AuthenticationError raised immediately (no retry)."""
        mock_401_response = MagicMock()
        mock_401_response.status_code = 401

        with patch.object(client._session, "get", return_value=mock_401_response) as mock_get:
            with pytest.raises(AuthenticationError) as exc_info:
                client._request("/games")

        assert exc_info.value.status_code == 401
        assert "Invalid or expired API key" in str(exc_info.value)
        # Should only call get once - no retries for auth errors
        mock_get.assert_called_once()

    def test_auth_error_403(self, client):
        """Mock 403 response, verify AuthenticationError raised."""
        mock_403_response = MagicMock()
        mock_403_response.status_code = 403

        with patch.object(client._session, "get", return_value=mock_403_response):
            with pytest.raises(AuthenticationError) as exc_info:
                client._request("/games")

        assert exc_info.value.status_code == 403


class TestTimeoutHandling:
    """Tests for timeout handling."""

    def test_timeout_raises_api_error(self, client):
        """Mock Timeout exception, verify APIError raised with status_code=0."""
        with patch.object(
            client._session, "get", side_effect=requests.exceptions.Timeout("Connection timed out")
        ):
            with pytest.raises(APIError) as exc_info:
                client._request("/games")

        assert exc_info.value.status_code == 0
        assert "timed out" in str(exc_info.value)


class TestSeasonValidation:
    """Tests for season validation (ValueError for out-of-range years)."""

    def test_season_validation_too_low(self, client):
        """Test year 1999 raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            client.get_games(1999)

        assert "2000" in str(exc_info.value)

    def test_season_validation_too_high(self, client):
        """Test year beyond current year raises ValueError."""
        future_year = datetime.now().year + 1
        with pytest.raises(ValueError) as exc_info:
            client.get_games(future_year)

        assert str(datetime.now().year) in str(exc_info.value)

    def test_season_validation_valid(self, client):
        """Test valid year (2023) doesn't raise during validation."""
        # Just test that _validate_season doesn't raise for a valid year
        # (no exception means success)
        client._validate_season(2023)

    def test_season_validation_boundary_low(self, client):
        """Test year 2000 (lower boundary) doesn't raise."""
        client._validate_season(2000)

    def test_season_validation_boundary_high(self, client):
        """Test current year (upper boundary) doesn't raise."""
        current_year = datetime.now().year
        client._validate_season(current_year)
