"""CFB predictions route handler for the World Cup Predictor API."""

import logging

from fastapi import APIRouter, Query

from backend.schemas import CFBPredictionsResponse
from backend.services_cfb import get_cfb_predictions

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/cfb/predictions", response_model=CFBPredictionsResponse)
async def cfb_predictions(
    season: int = Query(..., ge=2000, le=2100),
    week: int = Query(..., ge=1, le=16),
) -> CFBPredictionsResponse:
    """Fetch CFB predictions for a given season and week.

    Args:
        season: 4-digit year (2000-2100).
        week: Integer week number (1-16).

    Returns:
        CFBPredictionsResponse with a list of game predictions.

    Raises:
        422: If season or week parameters are missing or out of range.
        503: If CFB_API_KEY is not set or insufficient training data.
        502: For unexpected upstream errors.
    """
    return get_cfb_predictions(season, week)
