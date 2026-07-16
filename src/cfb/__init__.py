"""College Football (CFB) prediction module.

This package implements multilevel AI predictions for NCAA college football games.
It produces predictions at three levels:
  - Level 1: Binary win/loss outcome with probabilities
  - Level 2: Point spread and total points with over/under probabilities
  - Level 3: Half-by-half scoring breakdowns with confidence intervals

The architecture mirrors the existing soccer prediction pipeline—API client,
data pipeline, feature engine, models, and predictor orchestrator—while adapting
to CFB-specific characteristics such as no draws, higher scoring, conference
structure, and half-by-half scoring data.

Usage:
    from src.cfb import CFBPredictor, CFBFormatter
    predictor = CFBPredictor(api_key="your-api-key")
    predictions = predictor.run(season=2024, week=5)

    formatter = CFBFormatter()
    print(formatter.format_predictions(predictions, season=2024, week=5))
"""

from src.cfb.formatter import CFBFormatter
from src.cfb.predictor import CFBPredictor
from src.exceptions import (
    APIError,
    AuthenticationError,
    FeatureComputationError,
    InsufficientDataError,
    NoTrainingDataError,
    RateLimitError,
)

__all__ = [
    "CFBPredictor",
    "CFBFormatter",
    "APIError",
    "AuthenticationError",
    "RateLimitError",
    "InsufficientDataError",
    "FeatureComputationError",
    "NoTrainingDataError",
]
