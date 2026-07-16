"""Unit tests for CFBWebScraper.

Tests cover category validation, robots.txt compliance, rate limiting,
retry logic on HTTP errors, timeout handling, and HTML parsing behavior.

Requirements: 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 2.10
"""

import time
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest
import requests

from src.cfb.web_scraper import CFBWebScraper
from src.cfb.constants import CFB_MATCH_COLUMNS


# --- Fixtures ---


@pytest.fixture
def scraper():
    """Return a CFBWebScraper instance with default settings."""
    return CFBWebScraper(request_delay=2.0, timeout=30)


@pytest.fixture
def fast_scraper():
    """Return a CFBWebScraper with minimal delay for testing rate limits."""
    return CFBWebScraper(request_delay=0.5, timeout=30)


@pytest.fixture
def valid_game_results_html():
    """HTML page with a valid game results table."""
    return """
    <html><body>
    <table>
        <tr><th>Home</th><th>Away</th><th>HScore</th><th>AScore</th><th>Date</th><th>Week</th><th>HConf</th><th>AConf</th></tr>
        <tr><td>Alabama</td><td>Georgia</td><td>28</td><td>24</td><td>2023-09-02</td><td>1</td><td>SEC</td><td>SEC</td></tr>
        <tr><td>Ohio State</td><td>Michigan</td><td>35</td><td>21</td><td>2023-09-09</td><td>2</td><td>Big Ten</td><td>Big Ten</td></tr>
    </table>
    </body></html>
    """


@pytest.fixture
def unrecognized_html():
    """HTML page without the expected table structure."""
    return """
    <html><body>
    <div>
        <p>No tables here, just paragraphs of text.</p>
        <span>Some other content</span>
    </div>
    </body></html>
    """


# --- Test: Category Validation ---


def test_invalid_category_raises_value_error(scraper):
    """Test that scrape() raises ValueError for invalid category."""
    with pytest.raises(ValueError, match="Invalid category 'invalid_category'"):
        scraper.scrape("http://example.com/data", "invalid_category")


def test_invalid_category_includes_supported_list(scraper):
    """Test that ValueError message lists supported categories."""
    with pytest.raises(ValueError, match="game_results.*team_statistics.*rankings"):
        scraper.scrape("http://example.com/data", "bad_cat")


# --- Test: robots.txt Compliance ---


@patch("src.cfb.web_scraper.RobotFileParser")
def test_robots_txt_disallowed(mock_rp_class, scraper):
    """Test that a disallowed URL is skipped and returns empty DataFrame."""
    # Configure mock robot parser to disallow the URL
    mock_rp_instance = MagicMock()
    mock_rp_instance.can_fetch.return_value = False
    mock_rp_class.return_value = mock_rp_instance

    url = "http://example.com/restricted"
    result = scraper.scrape_multiple([(url, "game_results")])

    assert result.empty
    mock_rp_instance.can_fetch.assert_called_with("CFBWebScraper", url)


# --- Test: Request Delay Between Same-Domain Requests ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
def test_request_delay_between_requests(mock_get, mock_sleep, fast_scraper):
    """Test that minimum delay is enforced between same-domain requests."""
    # Create a successful response mock
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.content = b"<html><body><p>No table</p></body></html>"
    mock_get.return_value = mock_response

    # First request sets the timestamp
    fast_scraper._last_request_time["example.com"] = time.time()

    # Call _fetch_page which should trigger rate limit wait
    fast_scraper._fetch_page("http://example.com/page1")

    # time.sleep should have been called to enforce the delay
    mock_sleep.assert_called()
    # The sleep duration should be close to the request_delay
    sleep_call_args = mock_sleep.call_args_list
    # At least one sleep call should be for rate limiting (> 0)
    assert any(call[0][0] > 0 for call in sleep_call_args)


# --- Test: Retry on HTTP 500 Error ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
def test_retry_on_http_500_error(mock_get, mock_sleep, scraper):
    """Test that HTTP 500 triggers retry and succeeds on subsequent attempt."""
    # First call: 500 error, second call: success
    error_response = MagicMock()
    error_response.status_code = 500

    success_response = MagicMock()
    success_response.status_code = 200
    success_response.content = b"<html><body><table><tr><th>H</th></tr></table></body></html>"

    mock_get.side_effect = [error_response, success_response]

    result = scraper._fetch_page("http://example.com/data")

    assert result is not None
    assert result.status_code == 200
    # Should have been called twice (original + 1 retry)
    assert mock_get.call_count == 2


# --- Test: Retry Exhausted Returns None ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
def test_retry_exhausted_returns_empty(mock_get, mock_sleep, scraper):
    """Test that after max retries on 500, _fetch_page returns None and scrape returns empty DataFrame."""
    error_response = MagicMock()
    error_response.status_code = 500

    # 3 consecutive 500 errors (initial + 2 retries)
    mock_get.side_effect = [error_response, error_response, error_response]

    result = scraper._fetch_page("http://example.com/data")

    assert result is None
    # 3 calls: original + 2 retries
    assert mock_get.call_count == 3

    # Now verify that scrape() returns empty DataFrame when _fetch_page returns None
    mock_get.side_effect = [error_response, error_response, error_response]
    df_result = scraper.scrape("http://example.com/data", "game_results")
    assert isinstance(df_result, pd.DataFrame)
    assert df_result.empty


# --- Test: Timeout Returns Empty DataFrame ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
def test_timeout_returns_empty_dataframe(mock_get, mock_sleep, scraper):
    """Test that a Timeout exception results in empty DataFrame."""
    mock_get.side_effect = requests.Timeout("Connection timed out")

    result = scraper.scrape("http://example.com/data", "game_results")

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert list(result.columns) == CFB_MATCH_COLUMNS


# --- Test: Empty Result on Unrecognized HTML Structure ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
def test_empty_result_on_unrecognized_html(mock_get, mock_sleep, scraper, unrecognized_html):
    """Test that HTML without expected table structure returns empty DataFrame."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.content = unrecognized_html.encode()
    mock_get.return_value = mock_response

    result = scraper.scrape("http://example.com/page", "game_results")

    assert isinstance(result, pd.DataFrame)
    assert result.empty
    assert list(result.columns) == CFB_MATCH_COLUMNS


# --- Test: Successful Game Results Scrape ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
def test_successful_game_results_scrape(mock_get, mock_sleep, scraper, valid_game_results_html):
    """Test that valid HTML with game results table produces correct DataFrame."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.content = valid_game_results_html.encode()
    mock_get.return_value = mock_response

    result = scraper.scrape("http://example.com/results", "game_results")

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    assert len(result) == 2
    assert result.iloc[0]["home_team_id"] == "Alabama"
    assert result.iloc[0]["away_team_id"] == "Georgia"
    assert result.iloc[0]["home_score"] == 28
    assert result.iloc[0]["away_score"] == 24
    assert result.iloc[0]["game_date"] == "2023-09-02"
    assert result.iloc[1]["home_team_id"] == "Ohio State"
    assert result.iloc[1]["away_team_id"] == "Michigan"


# --- Test: scrape_multiple Skips Disallowed URLs ---


@patch("src.cfb.web_scraper.time.sleep")
@patch.object(requests.Session, "get")
@patch.object(CFBWebScraper, "_check_robots_txt")
def test_scrape_multiple_skips_disallowed(mock_robots, mock_get, mock_sleep, scraper, valid_game_results_html):
    """Test scrape_multiple skips disallowed URLs and processes allowed ones."""
    # URL 1: disallowed, URL 2: allowed
    mock_robots.side_effect = [False, True]

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.content = valid_game_results_html.encode()
    mock_get.return_value = mock_response

    urls = [
        ("http://example.com/restricted", "game_results"),
        ("http://example.com/allowed", "game_results"),
    ]

    result = scraper.scrape_multiple(urls)

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
    # Only the allowed URL should have been scraped (2 rows from valid HTML)
    assert len(result) == 2
    # The session.get should only be called for the allowed URL
    assert mock_get.call_count == 1
