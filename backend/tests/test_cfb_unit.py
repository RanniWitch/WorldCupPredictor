"""Unit tests for CFB predictions API endpoint edge cases.

Tests cover:
- 200 with empty list when predictor returns no games (Req 2.5)
- 503 when CFB_API_KEY is not set (Req 6.4)
- 503 when NoTrainingDataError is raised (Req 2.6)
- Cache prevents duplicate predictor invocations within 5 minutes (Req 2.7)
"""

import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from backend.main import app
import backend.services_cfb as services_cfb

client = TestClient(app)


class TestCFBEmptyPredictions:
    """Test: returns 200 with empty list when predictor returns no games.

    Validates: Requirements 2.5
    """

    @patch("backend.services_cfb.CFBPredictor")
    @patch("backend.services_cfb.os.getenv", return_value="fake-api-key")
    def test_empty_predictions_returns_200(self, mock_getenv, mock_predictor_cls):
        """When CFBPredictor.run returns an empty DataFrame, endpoint returns 200 with empty list."""
        # Clear cache to ensure fresh call
        services_cfb._cache.clear()

        mock_instance = MagicMock()
        mock_instance.run.return_value = pd.DataFrame()
        mock_predictor_cls.return_value = mock_instance

        response = client.get(
            "/api/cfb/predictions", params={"season": 2024, "week": 5}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["predictions"] == []


class TestCFBApiKeyMissing:
    """Test: returns 503 when CFB_API_KEY is not set.

    Validates: Requirements 6.4
    """

    @patch("backend.services_cfb.os.getenv", return_value=None)
    def test_missing_api_key_returns_503(self, mock_getenv):
        """When CFB_API_KEY is not set, endpoint returns 503 service unavailable."""
        # Clear cache to ensure the service logic runs
        services_cfb._cache.clear()

        response = client.get(
            "/api/cfb/predictions", params={"season": 2024, "week": 5}
        )

        assert response.status_code == 503
        data = response.json()
        assert "unavailable" in data["detail"].lower()


class TestCFBNoTrainingDataError:
    """Test: returns 503 when NoTrainingDataError is raised.

    Validates: Requirements 2.6
    """

    @patch("backend.services_cfb.CFBPredictor")
    @patch("backend.services_cfb.os.getenv", return_value="fake-api-key")
    def test_no_training_data_returns_503(self, mock_getenv, mock_predictor_cls):
        """When CFBPredictor.run raises NoTrainingDataError, endpoint returns 503."""
        from src.exceptions import NoTrainingDataError

        # Clear cache to ensure fresh call
        services_cfb._cache.clear()

        mock_instance = MagicMock()
        mock_instance.run.side_effect = NoTrainingDataError(
            "No training data available"
        )
        mock_predictor_cls.return_value = mock_instance

        response = client.get(
            "/api/cfb/predictions", params={"season": 2024, "week": 5}
        )

        assert response.status_code == 503
        data = response.json()
        assert "insufficient" in data["detail"].lower() or "data" in data["detail"].lower()


class TestCFBCachePreventsRedundantCalls:
    """Test: cache prevents duplicate predictor invocations within 5 minutes.

    Validates: Requirements 2.7
    """

    @patch("backend.services_cfb.CFBPredictor")
    @patch("backend.services_cfb.os.getenv", return_value="fake-api-key")
    def test_cache_prevents_duplicate_calls(self, mock_getenv, mock_predictor_cls):
        """Calling the endpoint twice with same params should invoke predictor only once."""
        # Clear cache to ensure fresh state
        services_cfb._cache.clear()

        mock_instance = MagicMock()
        mock_instance.run.return_value = pd.DataFrame()
        mock_predictor_cls.return_value = mock_instance

        # First call - should invoke predictor
        response1 = client.get(
            "/api/cfb/predictions", params={"season": 2024, "week": 8}
        )
        assert response1.status_code == 200

        # Second call with same params - should use cache
        response2 = client.get(
            "/api/cfb/predictions", params={"season": 2024, "week": 8}
        )
        assert response2.status_code == 200

        # Predictor should have been called only once
        mock_instance.run.assert_called_once_with(2024, 8)
