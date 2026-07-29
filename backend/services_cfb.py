"""Service layer for CFB (College Football) predictions.

Provides cached access to the CFBPredictor pipeline, converting
DataFrame results into typed Pydantic response models.
"""

import os
import time
import logging

from fastapi import HTTPException

from src.cfb.predictor import CFBPredictor
from src.exceptions import NoTrainingDataError
from backend.schemas import CFBPrediction, CFBPredictionsResponse

logger = logging.getLogger(__name__)

# Simple in-memory cache to avoid redundant predictor runs
_cache: dict[str, tuple[float, object]] = {}
CACHE_TTL = 300  # 5 minutes


def _get_cached(key: str):
    """Return cached value if still valid, else None."""
    if key in _cache:
        ts, value = _cache[key]
        if time.time() - ts < CACHE_TTL:
            logger.debug("Cache hit for %s", key)
            return value
        del _cache[key]
    return None


def _set_cached(key: str, value: object):
    """Store a value in cache with current timestamp."""
    _cache[key] = (time.time(), value)


def get_cfb_predictions(season: int, week: int) -> CFBPredictionsResponse:
    """Fetch CFB predictions with caching.

    Returns cached result if available and fresh (< 5 min).
    Otherwise invokes CFBPredictor.run() and caches the result.

    Args:
        season: 4-digit year (2000-2100).
        week: Integer week number (1-16).

    Returns:
        CFBPredictionsResponse with predictions list.

    Raises:
        HTTPException(503): If CFB_API_KEY not set or NoTrainingDataError.
        HTTPException(502): For unexpected errors from the predictor.
    """
    api_key = os.getenv("CFB_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="CFB prediction service unavailable",
        )

    cache_key = f"cfb_predictions_{season}_{week}"
    cached = _get_cached(cache_key)
    if cached is not None:
        return cached

    try:
        predictor = CFBPredictor(api_key=api_key)
        df = predictor.run(season, week)
    except NoTrainingDataError:
        raise HTTPException(
            status_code=503,
            detail="Insufficient data for CFB predictions",
        )
    except Exception:
        logger.exception("Unexpected error running CFB predictor")
        raise HTTPException(
            status_code=502,
            detail="Invalid upstream response",
        )

    if df.empty:
        response = CFBPredictionsResponse(predictions=[])
    else:
        predictions = [
            CFBPrediction(
                home_team=row["home_team"],
                away_team=row["away_team"],
                game_date=str(row["game_date"]),
                home_win_prob=float(row["home_win_prob"]),
                away_win_prob=float(row["away_win_prob"]),
                predicted_spread=float(row["predicted_spread"]),
                predicted_total=float(row["predicted_total"]),
                over_40_5_prob=float(row["over_40_5_prob"]),
                over_50_5_prob=float(row["over_50_5_prob"]),
                over_60_5_prob=float(row["over_60_5_prob"]),
                predicted_home_first_half=float(row["predicted_home_first_half"]),
                predicted_away_first_half=float(row["predicted_away_first_half"]),
                predicted_home_second_half=float(row["predicted_home_second_half"]),
                predicted_away_second_half=float(row["predicted_away_second_half"]),
            )
            for _, row in df.iterrows()
        ]
        response = CFBPredictionsResponse(predictions=predictions)

    _set_cached(cache_key, response)
    return response
