"""Web scraper for supplementary CFB statistics.

This module provides the CFBWebScraper class that extracts structured college
football data from public websites, respecting robots.txt directives and
implementing polite crawling with rate limiting and retry logic.
"""

import logging
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.cfb.constants import CFB_MATCH_COLUMNS

logger = logging.getLogger(__name__)


class CFBWebScraper:
    """Web scraper for supplementary CFB statistics.

    Extracts structured data from public CFB statistics websites,
    outputting normalized DataFrames that match the CFB_Data_Pipeline schema.

    Attributes:
        VALID_CATEGORIES: Tuple of accepted data category strings.
    """

    VALID_CATEGORIES = ("game_results", "team_statistics", "rankings")

    def __init__(self, request_delay: float = 2.0, timeout: int = 30):
        """Initialize the web scraper.

        Args:
            request_delay: Minimum seconds between consecutive requests
                to the same domain. Defaults to 2.0.
            timeout: Maximum seconds to wait for a response before
                aborting. Defaults to 30.
        """
        self._request_delay = request_delay
        self._timeout = timeout
        self._last_request_time: dict[str, float] = {}
        self._robot_parsers: dict[str, RobotFileParser] = {}
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": "CFBWebScraper/1.0 (College Football Data Collection)"
        })

    def _get_domain(self, url: str) -> str:
        """Extract the domain from a URL."""
        parsed = urlparse(url)
        return parsed.netloc

    def _check_robots_txt(self, url: str) -> bool:
        """Check if the URL is allowed by the site's robots.txt.

        Args:
            url: The URL to check.

        Returns:
            True if the URL is allowed (or robots.txt can't be fetched),
            False if disallowed.
        """
        domain = self._get_domain(url)
        if domain not in self._robot_parsers:
            parsed = urlparse(url)
            robots_url = f"{parsed.scheme}://{domain}/robots.txt"
            rp = RobotFileParser()
            rp.set_url(robots_url)
            try:
                rp.read()
            except Exception:
                # If we can't fetch robots.txt, assume allowed
                self._robot_parsers[domain] = None
                return True
            self._robot_parsers[domain] = rp

        rp = self._robot_parsers[domain]
        if rp is None:
            return True
        return rp.can_fetch("CFBWebScraper", url)

    def _respect_rate_limit(self, url: str) -> None:
        """Wait if necessary to respect the minimum request delay for a domain.

        Args:
            url: The URL about to be requested.
        """
        domain = self._get_domain(url)
        if domain in self._last_request_time:
            elapsed = time.time() - self._last_request_time[domain]
            if elapsed < self._request_delay:
                wait_time = self._request_delay - elapsed
                time.sleep(wait_time)
        self._last_request_time[domain] = time.time()

    def _fetch_page(self, url: str) -> requests.Response | None:
        """Fetch a page with retry logic on HTTP errors.

        Retries up to 2 times with a 5-second delay on 4xx/5xx errors.
        Aborts on timeout (30s).

        Args:
            url: The URL to fetch.

        Returns:
            The Response object if successful, or None if all retries fail.
        """
        max_retries = 2
        retry_delay = 5.0

        for attempt in range(max_retries + 1):
            try:
                self._respect_rate_limit(url)
                response = self._session.get(url, timeout=self._timeout)

                if response.status_code >= 400:
                    if attempt < max_retries:
                        logger.warning(
                            "HTTP %d error for %s, retrying in %ds (attempt %d/%d)",
                            response.status_code, url, retry_delay,
                            attempt + 1, max_retries,
                        )
                        time.sleep(retry_delay)
                        continue
                    else:
                        logger.error(
                            "HTTP %d error for %s after %d retries",
                            response.status_code, url, max_retries,
                        )
                        return None

                return response

            except requests.Timeout:
                logger.error(
                    "Timeout (%ds) fetching %s", self._timeout, url
                )
                return None
            except requests.RequestException as e:
                if attempt < max_retries:
                    logger.warning(
                        "Request error for %s: %s, retrying in %ds (attempt %d/%d)",
                        url, e, retry_delay, attempt + 1, max_retries,
                    )
                    time.sleep(retry_delay)
                    continue
                else:
                    logger.error(
                        "Request error for %s after %d retries: %s",
                        url, max_retries, e,
                    )
                    return None

        return None

    def _parse_game_results(self, soup: BeautifulSoup) -> pd.DataFrame:
        """Parse game results from HTML content.

        Looks for table rows containing game data with home team, away team,
        home score, away score, game date, and venue.

        Args:
            soup: Parsed BeautifulSoup object.

        Returns:
            DataFrame matching CFB_MATCH_COLUMNS schema, or empty DataFrame
            if HTML structure doesn't match expected format.
        """
        records = []

        # Try to find a data table with game results
        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows[1:]:  # Skip header row
                cells = row.find_all(["td", "th"])
                if len(cells) >= 6:
                    try:
                        record = {
                            "home_team_id": cells[0].get_text(strip=True),
                            "away_team_id": cells[1].get_text(strip=True),
                            "home_score": int(cells[2].get_text(strip=True)),
                            "away_score": int(cells[3].get_text(strip=True)),
                            "game_date": cells[4].get_text(strip=True),
                            "week": int(cells[5].get_text(strip=True)) if len(cells) > 5 else 0,
                            "season": 0,
                            "home_conference": cells[6].get_text(strip=True) if len(cells) > 6 else "",
                            "away_conference": cells[7].get_text(strip=True) if len(cells) > 7 else "",
                        }
                        records.append(record)
                    except (ValueError, IndexError):
                        continue

        if not records:
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        return pd.DataFrame(records, columns=CFB_MATCH_COLUMNS)

    def _parse_team_statistics(self, soup: BeautifulSoup) -> pd.DataFrame:
        """Parse team statistics from HTML content.

        Extracts per-team seasonal statistics including rushing yards,
        passing yards, points scored, and points allowed.

        Args:
            soup: Parsed BeautifulSoup object.

        Returns:
            DataFrame with team statistics columns, or empty DataFrame
            if HTML structure doesn't match expected format.
        """
        records = []
        stat_columns = [
            "team_id", "rushing_yards", "passing_yards",
            "points_scored", "points_allowed",
        ]

        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows[1:]:  # Skip header row
                cells = row.find_all(["td", "th"])
                if len(cells) >= 5:
                    try:
                        record = {
                            "team_id": cells[0].get_text(strip=True),
                            "rushing_yards": float(cells[1].get_text(strip=True)),
                            "passing_yards": float(cells[2].get_text(strip=True)),
                            "points_scored": float(cells[3].get_text(strip=True)),
                            "points_allowed": float(cells[4].get_text(strip=True)),
                        }
                        records.append(record)
                    except (ValueError, IndexError):
                        continue

        if not records:
            return pd.DataFrame(columns=stat_columns)

        return pd.DataFrame(records, columns=stat_columns)

    def _parse_rankings(self, soup: BeautifulSoup) -> pd.DataFrame:
        """Parse rankings data from HTML content.

        Extracts AP and CFP rankings for teams.

        Args:
            soup: Parsed BeautifulSoup object.

        Returns:
            DataFrame with ranking columns, or empty DataFrame if HTML
            structure doesn't match expected format.
        """
        records = []
        ranking_columns = ["team_id", "ap_rank", "cfp_rank", "week"]

        tables = soup.find_all("table")
        for table in tables:
            rows = table.find_all("tr")
            for row in rows[1:]:  # Skip header row
                cells = row.find_all(["td", "th"])
                if len(cells) >= 3:
                    try:
                        record = {
                            "team_id": cells[0].get_text(strip=True),
                            "ap_rank": int(cells[1].get_text(strip=True)) if cells[1].get_text(strip=True) else 0,
                            "cfp_rank": int(cells[2].get_text(strip=True)) if len(cells) > 2 and cells[2].get_text(strip=True) else 0,
                            "week": int(cells[3].get_text(strip=True)) if len(cells) > 3 and cells[3].get_text(strip=True) else 0,
                        }
                        records.append(record)
                    except (ValueError, IndexError):
                        continue

        if not records:
            return pd.DataFrame(columns=ranking_columns)

        return pd.DataFrame(records, columns=ranking_columns)

    def scrape(self, url: str, category: str) -> pd.DataFrame:
        """Scrape structured data from a URL.

        Args:
            url: Target URL to scrape.
            category: One of "game_results", "team_statistics", "rankings".

        Returns:
            DataFrame in normalized format matching the appropriate schema.
            Returns an empty DataFrame if the page cannot be fetched or
            the HTML structure doesn't match expected format.

        Raises:
            ValueError: If category not in VALID_CATEGORIES.
        """
        if category not in self.VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}'. "
                f"Supported categories: {self.VALID_CATEGORIES}"
            )

        response = self._fetch_page(url)
        if response is None:
            if category == "game_results":
                return pd.DataFrame(columns=CFB_MATCH_COLUMNS)
            elif category == "team_statistics":
                return pd.DataFrame(columns=[
                    "team_id", "rushing_yards", "passing_yards",
                    "points_scored", "points_allowed",
                ])
            else:  # rankings
                return pd.DataFrame(columns=["team_id", "ap_rank", "cfp_rank", "week"])

        try:
            soup = BeautifulSoup(response.content, "html.parser")
        except Exception as e:
            logger.warning("Failed to parse HTML from %s: %s", url, e)
            if category == "game_results":
                return pd.DataFrame(columns=CFB_MATCH_COLUMNS)
            elif category == "team_statistics":
                return pd.DataFrame(columns=[
                    "team_id", "rushing_yards", "passing_yards",
                    "points_scored", "points_allowed",
                ])
            else:
                return pd.DataFrame(columns=["team_id", "ap_rank", "cfp_rank", "week"])

        if category == "game_results":
            result = self._parse_game_results(soup)
        elif category == "team_statistics":
            result = self._parse_team_statistics(soup)
        else:  # rankings
            result = self._parse_rankings(soup)

        if result.empty:
            logger.warning(
                "No data extracted from %s - HTML structure may not match "
                "expected format for category '%s'",
                url, category,
            )

        return result

    def scrape_multiple(self, urls: list[tuple[str, str]]) -> pd.DataFrame:
        """Scrape multiple URLs, respecting rate limits and robots.txt.

        Args:
            urls: List of (url, category) tuples.

        Returns:
            Combined DataFrame of all successful scrapes. For game_results,
            returns a DataFrame with CFB_MATCH_COLUMNS schema. For mixed
            categories, returns concatenated results.
        """
        all_results: list[pd.DataFrame] = []

        for url, category in urls:
            # Validate category for each URL
            if category not in self.VALID_CATEGORIES:
                logger.warning(
                    "Skipping URL %s: invalid category '%s'", url, category
                )
                continue

            # Check robots.txt compliance
            if not self._check_robots_txt(url):
                logger.warning(
                    "Skipping URL %s: disallowed by robots.txt", url
                )
                continue

            # Scrape the page
            result = self.scrape(url, category)
            if not result.empty:
                all_results.append(result)

        if not all_results:
            return pd.DataFrame(columns=CFB_MATCH_COLUMNS)

        return pd.concat(all_results, ignore_index=True)
