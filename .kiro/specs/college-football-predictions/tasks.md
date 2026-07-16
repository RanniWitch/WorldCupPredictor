# Implementation Plan: College Football Predictions

## Overview

This plan implements the multilevel CFB prediction system as a new `src/cfb/` module within the existing WorldCupPredictor project. The implementation follows the same architecture as the soccer pipeline: API client → data pipeline → feature engine → models → predictor orchestrator. Each component is built incrementally, with property-based tests validating correctness properties from the design.

## Tasks

- [x] 1. Set up CFB module structure and shared foundations
  - [x] 1.1 Create `src/cfb/` package directory with `__init__.py` and extend the exception hierarchy in `src/exceptions.py`
    - Create `src/cfb/__init__.py` with module docstring
    - Add `FeatureComputationError` to `src/exceptions.py` extending `WorldCupPredictorError`
    - Add constants file `src/cfb/constants.py` with shared constants (CFB_MATCH_COLUMNS, CFB_PREDICTION_COLUMNS, valid ranges)
    - _Requirements: 5.7, 8.2_

  - [x] 1.2 Create `tests/cfb/` test package with `__init__.py`, `conftest.py`, and custom Hypothesis strategies in `tests/cfb/strategies.py`
    - Create `tests/cfb/__init__.py`
    - Create `tests/cfb/conftest.py` with shared fixtures
    - Implement custom strategies: `cfb_match_record`, `cfb_match_list`, `cfb_half_score_record`, `cfb_feature_vector`, `invalid_score`, `cfb_api_response`
    - _Requirements: All (testing infrastructure)_

  - [x] 1.3 Create team name mapping dictionary in `src/cfb/team_mapping.py`
    - Define canonical team identifiers for all FBS teams
    - Include common alternate names and abbreviations
    - _Requirements: 3.2, 3.5_

- [x] 2. Implement CFB API Client
  - [x] 2.1 Implement `src/cfb/api_client.py` with the `CFBAPIClient` class
    - Implement `__init__` with API key and base URL configuration
    - Implement `get_games(season)` with season validation (2000 to current year)
    - Implement `get_team_stats(season)` for offensive/defensive statistics
    - Implement `get_rankings(season, week)` for AP and CFP rankings
    - Implement retry logic: wait for Retry-After header (default 60s), up to 3 retries
    - Implement authentication error handling (raise immediately, no retry)
    - Implement timeout handling (60s timeout, raise APIError)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.10_

  - [x] 2.2 Write unit tests for `CFBAPIClient` in `tests/cfb/test_api_client.py`
    - Test successful authentication and data retrieval (mocked)
    - Test rate limit retry logic with exhaustion
    - Test authentication error raises immediately
    - Test timeout handling
    - Test season validation (ValueError for out-of-range years)
    - _Requirements: 1.6, 1.7, 1.8, 1.9, 1.10_

- [x] 3. Implement CFB Web Scraper
  - [x] 3.1 Implement `src/cfb/web_scraper.py` with the `CFBWebScraper` class
    - Implement `__init__` with request_delay (2s) and timeout (30s)
    - Implement `scrape(url, category)` for single-page extraction
    - Implement `scrape_multiple(urls)` with rate limiting and robots.txt compliance
    - Implement category validation ("game_results", "team_statistics", "rankings")
    - Implement retry logic: up to 2 retries with 5s delay on HTTP errors
    - Handle timeout (30s), return empty DataFrame on parse failure
    - Output normalized DataFrames matching pipeline schema
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 2.10, 2.11_

  - [x] 3.2 Write unit tests for `CFBWebScraper` in `tests/cfb/test_web_scraper.py`
    - Test category validation (ValueError for invalid categories)
    - Test robots.txt compliance (skip disallowed URLs)
    - Test request delay between same-domain requests
    - Test retry on HTTP errors (4xx/5xx)
    - Test timeout handling (30s)
    - Test empty result on unrecognized HTML structure
    - _Requirements: 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 2.10_

- [x] 4. Implement CFB Data Pipeline
  - [x] 4.1 Implement `src/cfb/data_pipeline.py` with the `CFBDataPipeline` class
    - Implement `__init__` with cache_dir and cache_ttl_hours configuration
    - Implement `parse_api_response(games, season)` to produce normalized DataFrame
    - Implement `parse_scraped_data(scraped_df)` with team name normalization
    - Implement `combine_sources(api_df, scraped_df)` with deduplication (API preferred)
    - Implement `validate(df)` excluding null scores, non-integer scores, scores > 250, unrecognized teams
    - Implement `load_cached(category, season)` with 24-hour TTL check
    - Implement `save_cache(df, category, season)` persisting CSV to data/cfb/
    - Handle corrupted cache files (delete and re-fetch)
    - Return empty DataFrame with correct schema when all records excluded
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7_

  - [x] 4.2 Write property tests for data pipeline validation
    - **Property 1: Data validation excludes invalid records**
    - **Validates: Requirements 3.4, 3.5, 3.6**

  - [x] 4.3 Write property tests for data pipeline deduplication
    - **Property 2: Deduplication prefers API records**
    - **Validates: Requirements 3.3**

  - [x] 4.4 Write property tests for pipeline schema parsing
    - **Property 3: Pipeline parsing produces correct schema**
    - **Validates: Requirements 3.1, 1.3**

  - [x] 4.5 Write property tests for team name normalization
    - **Property 4: Team name normalization round trip**
    - **Validates: Requirements 3.2**

- [x] 5. Checkpoint - Ensure data layer tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 6. Implement CFB Feature Engine
  - [x] 6.1 Implement `src/cfb/feature_engine.py` with the `CFBFeatureEngine` class
    - Implement `compute_team_features(matches_df, rankings)` for per-team features
    - Implement `compute_matchup_features(home_team_id, away_team_id, team_features, matches_df)` for matchup feature vectors
    - Implement `compute_elo_ratings(matches_df)` for strength-of-schedule
    - Implement win_rate, ppg_scored, ppg_allowed calculations
    - Implement recent form (last 5 games window)
    - Implement strength-of-schedule as mean Elo of opponents
    - Implement home-field advantage (venue win rate - 0.5, min 5 games threshold)
    - Implement head-to-head win rate (last 10 encounters, min 2 threshold)
    - Implement conference strength differential
    - Implement ranking feature (default 130 for unranked)
    - Implement conference fallback for teams with < 3 games
    - Implement league-average fallback when conference has no data
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9_

  - [x] 6.2 Write property tests for feature computation correctness
    - **Property 5: Feature computation correctness**
    - **Validates: Requirements 4.1**

  - [x] 6.3 Write property tests for recent form window
    - **Property 6: Recent form window invariant**
    - **Validates: Requirements 4.2**

  - [x] 6.4 Write property tests for strength of schedule
    - **Property 7: Strength of schedule computation**
    - **Validates: Requirements 4.3**

  - [x] 6.5 Write property tests for home field advantage
    - **Property 8: Home field advantage with threshold**
    - **Validates: Requirements 4.4**

  - [x] 6.6 Write property tests for conference fallback
    - **Property 9: Conference fallback for sparse teams**
    - **Validates: Requirements 4.8, 4.9**

- [x] 7. Implement CFB Outcome Model (Level 1)
  - [x] 7.1 Implement `src/cfb/outcome_model.py` with the `CFBOutcomeModel` class
    - Implement `__init__` with XGBClassifier setup
    - Implement `train(features, labels, sample_weights)` with minimum 50 samples check
    - Implement `predict(features)` returning home_win_prob and away_win_prob
    - Ensure probabilities sum to 1.0 per row, rounded to 4 decimal places
    - Implement recency-weighted sample weights (2.0 for current season, 1.0 for older)
    - Raise InsufficientDataError when < 50 samples
    - Raise FeatureComputationError when features unavailable
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

  - [x] 7.2 Write property tests for win/loss probability invariant
    - **Property 10: Win/loss probability invariant**
    - **Validates: Requirements 5.1, 5.2**

  - [x] 7.3 Write property tests for minimum training samples enforcement
    - **Property 11: Minimum training samples enforcement (outcome model)**
    - **Validates: Requirements 5.4, 5.5**

- [x] 8. Implement CFB Spread Model (Level 2)
  - [x] 8.1 Implement `src/cfb/spread_model.py` with the `CFBSpreadModel` class
    - Implement `__init__` with XGBRegressor setup for spread and total
    - Implement `train(features, spreads, totals, sample_weights)` with minimum 50 samples check
    - Implement `predict(features)` returning predicted_spread, predicted_total, and over/under probabilities
    - Ensure spread rounded to 1 decimal place
    - Ensure total clamped to [0, 150] and rounded to 1 decimal place
    - Compute over/under probabilities for thresholds 40.5, 50.5, 60.5
    - Apply recency-weighted sample weights
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7_

  - [x] 8.2 Write property tests for spread and total output bounds
    - **Property 12: Spread and total output bounds**
    - **Validates: Requirements 6.1, 6.2**

  - [x] 8.3 Write property tests for over/under probability invariant
    - **Property 13: Over/under probability invariant**
    - **Validates: Requirements 6.3**

- [x] 9. Implement CFB Scoring Model (Level 3)
  - [x] 9.1 Implement `src/cfb/scoring_model.py` with the `CFBScoringModel` class
    - Implement `__init__` with configuration for min samples and fallback ratios
    - Implement `train(matches_df)` fitting half-scoring distributions from historical data
    - Implement `predict(home_team_id, away_team_id, predicted_total, predicted_spread)` returning half-by-half scores with confidence intervals
    - Ensure first-half + second-half equals total for each team
    - Implement conference-average fallback for teams with < 10 half-data games
    - Implement 50/50 default when conference data is also insufficient
    - Compute 80% confidence intervals as integer bounds
    - Raise InsufficientDataError when < 30 training samples
    - Skip prediction if spread model total unavailable (log warning)
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9_

  - [x] 9.2 Write property tests for half-score consistency invariant
    - **Property 14: Half-score consistency invariant**
    - **Validates: Requirements 7.1, 7.2, 7.3**

  - [x] 9.3 Write property tests for half-score fallback ratio
    - **Property 15: Half-score fallback ratio**
    - **Validates: Requirements 7.5**

  - [x] 9.4 Write property tests for confidence interval validity
    - **Property 16: Confidence interval validity**
    - **Validates: Requirements 7.6**

  - [x] 9.5 Write property tests for minimum training samples (scoring model)
    - **Property 11: Minimum training samples enforcement (scoring model)**
    - **Validates: Requirements 7.7, 7.8**

- [x] 10. Checkpoint - Ensure all model tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 11. Implement CFB Predictor Orchestrator
  - [x] 11.1 Implement `src/cfb/predictor.py` with the `CFBPredictor` class
    - Implement `__init__` instantiating all sub-components (api_client, web_scraper, data_pipeline, feature_engine, outcome_model, spread_model, scoring_model)
    - Implement `run(season, week)` orchestrating the full pipeline
    - Validate season (2000-2100) and week (1-16) inputs
    - Load or fetch game data via data pipeline (check cache first)
    - Compute features via feature engine
    - Train models with recency-weighted sample weights
    - Produce predictions at all three levels
    - Return DataFrame with CFB_PREDICTION_COLUMNS sorted by game_date
    - Handle graceful degradation (one source fails, proceed with other)
    - Raise NoTrainingDataError if no data from any source
    - Raise ValueError for invalid season/week
    - Return empty DataFrame when no games scheduled for the week
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8_

  - [x] 11.2 Write property tests for prediction output schema and sort order
    - **Property 17: Prediction output schema and sort order**
    - **Validates: Requirements 8.2, 8.3**

  - [x] 11.3 Write property tests for recency weight assignment
    - **Property 18: Recency weight assignment**
    - **Validates: Requirements 8.6, 5.6, 6.5**

  - [x] 11.4 Write property tests for season and week input validation
    - **Property 19: Season and week input validation**
    - **Validates: Requirements 8.7, 1.10**

  - [x] 11.5 Write property tests for cache freshness behavior
    - **Property 20: Cache freshness determines fetch behavior**
    - **Validates: Requirements 9.3, 9.4**

- [x] 12. Implement Prediction Output Formatting
  - [x] 12.1 Implement output formatting methods in `src/cfb/predictor.py` or `src/cfb/formatter.py`
    - Implement formatted header with season, week, and game count
    - Implement Level 1 display (win/loss with probability percentages, 1 decimal)
    - Implement Level 2 display (spread with +/- notation, total with over/under odds)
    - Implement Level 3 display (half-by-half integer scores with confidence intervals in parentheses)
    - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

  - [x] 12.2 Write property tests for output formatting correctness
    - **Property 21: Output formatting correctness**
    - **Validates: Requirements 10.3, 10.4, 10.5**

- [x] 13. Integration wiring and final validation
  - [x] 13.1 Wire CFB module into the project entry point
    - Update `src/cfb/__init__.py` to export public API (CFBPredictor, exceptions)
    - Ensure `data/cfb/` directory is created on first run
    - Add CFB-specific dependencies to `requirements.txt` if needed (beautifulsoup4 for scraping)
    - _Requirements: 8.1, 9.1_

  - [x] 13.2 Write integration tests for the full prediction pipeline
    - Test end-to-end flow with mocked external services
    - Test CSV cache read/write cycle
    - Test graceful degradation when one source fails
    - Test empty DataFrame return when no games for a week
    - _Requirements: 8.1, 8.4, 8.5, 8.8, 9.2, 9.7_

- [x] 14. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- The project already uses Hypothesis for property-based testing; CFB tests follow the same pattern
- All CFB code lives in `src/cfb/` to avoid polluting the existing soccer pipeline
- Shared exceptions in `src/exceptions.py` are reused where applicable

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3"] },
    { "id": 1, "tasks": ["2.1", "3.1"] },
    { "id": 2, "tasks": ["2.2", "3.2", "4.1"] },
    { "id": 3, "tasks": ["4.2", "4.3", "4.4", "4.5"] },
    { "id": 4, "tasks": ["6.1"] },
    { "id": 5, "tasks": ["6.2", "6.3", "6.4", "6.5", "6.6"] },
    { "id": 6, "tasks": ["7.1", "8.1"] },
    { "id": 7, "tasks": ["7.2", "7.3", "8.2", "8.3", "9.1"] },
    { "id": 8, "tasks": ["9.2", "9.3", "9.4", "9.5"] },
    { "id": 9, "tasks": ["11.1"] },
    { "id": 10, "tasks": ["11.2", "11.3", "11.4", "11.5", "12.1"] },
    { "id": 11, "tasks": ["12.2", "13.1"] },
    { "id": 12, "tasks": ["13.2"] }
  ]
}
```
