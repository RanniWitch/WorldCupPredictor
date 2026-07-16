# Design Document: College Football Predictions

## Overview

This design extends the existing WorldCupPredictor system to support multilevel AI predictions for NCAA college football (CFB). The architecture mirrors the current soccer prediction pipeline—API client → data pipeline → feature engine → models → predictor orchestrator—while adapting to CFB-specific characteristics:

- **No draws**: College football games always have a winner (overtime rules), so the outcome model is binary rather than 3-class.
- **Higher scoring**: CFB games average 50+ total points vs. ~2.5 goals in soccer, requiring different model calibration and thresholds.
- **Conference structure**: Teams belong to conferences with meaningful strength differentials, replacing FIFA rankings as the hierarchical strength signal.
- **Half-by-half scoring**: CFB tracks first-half and second-half scores, enabling a third prediction level not present in the soccer system.
- **Multiple data sources**: Combines a structured API (CollegeFootballData.com) with web scraping for supplementary statistics.

The system produces predictions at three levels:
1. **Level 1**: Binary win/loss outcome with probabilities
2. **Level 2**: Point spread and total points with over/under probabilities
3. **Level 3**: Half-by-half scoring breakdowns with confidence intervals

## Architecture

```mermaid
graph TD
    A[CFB_Predictor Orchestrator] --> B[CFB_Data_Pipeline]
    A --> F[CFB_Feature_Engine]
    A --> G[CFB_Outcome_Model]
    A --> H[CFB_Spread_Model]
    A --> I[CFB_Scoring_Model]
    
    B --> C[CFB_API_Client]
    B --> D[CFB_Web_Scraper]
    B --> E[CSV Cache - data/cfb/]
    
    C --> J[CollegeFootballData.com API]
    D --> K[Public CFB Statistics Sites]
    
    F --> B
    G --> F
    H --> F
    I --> H
    
    subgraph Data Layer
        C
        D
        E
        B
    end
    
    subgraph Feature Layer
        F
    end
    
    subgraph Model Layer
        G
        H
        I
    end
```

### Design Decisions

1. **Separate module namespace (`src/cfb/`)**: CFB components live in `src/cfb/` to avoid polluting the existing soccer pipeline. Shared base classes (e.g., exception hierarchy) are reused from `src/exceptions.py`.

2. **XGBoost for all models**: Consistent with the existing `PredictionModel` using XGBoost. The outcome model uses `XGBClassifier` (binary), the spread model uses `XGBRegressor`, and the scoring model uses historical ratio distributions with the spread model's total as input.

3. **CSV caching with 24-hour TTL**: Mirrors the existing `data/` directory pattern. Cached files include season and category in filenames for easy invalidation.

4. **Graceful degradation**: If one data source fails, the pipeline proceeds with the other. This follows the existing pattern where `load_historical_matches()` failures are handled with warnings rather than exceptions.

5. **Recency weighting**: Consistent with the existing system's approach of weighting recent data at 2.0x and older data at 1.0x.

## Components and Interfaces

### 1. CFB_API_Client (`src/cfb/api_client.py`)

```python
class CFBAPIClient:
    """Client for CollegeFootballData.com API."""
    
    def __init__(self, api_key: str, base_url: str = "https://api.collegefootballdata.com"):
        ...
    
    def get_games(self, season: int) -> list[dict]:
        """Fetch all game results for a season (regular + postseason).
        
        Returns list of dicts with: home_team, away_team, home_score, 
        away_score, game_date, week, home_conference, away_conference.
        
        Raises:
            ValueError: If season outside 2000-current_year.
            AuthenticationError: If API key is invalid.
            RateLimitError: After 3 retry attempts exhausted.
            APIError: If API unreachable or timeout after 60s.
        """
    
    def get_team_stats(self, season: int) -> list[dict]:
        """Fetch per-team offensive/defensive statistics for a season.
        
        Returns list of dicts with: team_id, team_name, conference,
        yards_per_game, points_per_game, turnover_margin, 
        third_down_conversion_rate.
        """
    
    def get_rankings(self, season: int, week: int) -> list[dict]:
        """Fetch AP and CFP rankings for a given week.
        
        Returns list of dicts with: team_name, ap_rank, cfp_rank, week.
        """
```

### 2. CFB_Web_Scraper (`src/cfb/web_scraper.py`)

```python
class CFBWebScraper:
    """Web scraper for supplementary CFB statistics."""
    
    VALID_CATEGORIES = ("game_results", "team_statistics", "rankings")
    
    def __init__(self, request_delay: float = 2.0, timeout: int = 30):
        ...
    
    def scrape(self, url: str, category: str) -> pd.DataFrame:
        """Scrape structured data from a URL.
        
        Args:
            url: Target URL to scrape.
            category: One of "game_results", "team_statistics", "rankings".
            
        Returns:
            DataFrame in normalized format matching CFB_Data_Pipeline schema.
            
        Raises:
            ValueError: If category not in VALID_CATEGORIES.
        """
    
    def scrape_multiple(self, urls: list[tuple[str, str]]) -> pd.DataFrame:
        """Scrape multiple URLs, respecting rate limits and robots.txt.
        
        Args:
            urls: List of (url, category) tuples.
            
        Returns:
            Combined DataFrame of all successful scrapes.
        """
```

### 3. CFB_Data_Pipeline (`src/cfb/data_pipeline.py`)

```python
# Schema columns for the CFB matches DataFrame
CFB_MATCH_COLUMNS = [
    "home_team_id", "away_team_id", "home_score", "away_score",
    "game_date", "week", "season", "home_conference", "away_conference"
]

class CFBDataPipeline:
    """Normalizes, validates, deduplicates, and caches CFB data."""
    
    def __init__(self, cache_dir: str = "data/cfb/", cache_ttl_hours: int = 24):
        ...
    
    def parse_api_response(self, games: list[dict], season: int) -> pd.DataFrame:
        """Parse API response into normalized DataFrame."""
    
    def parse_scraped_data(self, scraped_df: pd.DataFrame) -> pd.DataFrame:
        """Normalize scraped data using team name mapping."""
    
    def combine_sources(self, api_df: pd.DataFrame, scraped_df: pd.DataFrame) -> pd.DataFrame:
        """Deduplicate and merge data from API and scraper.
        
        Retains API record when duplicates found (matching on 
        home_team_id, away_team_id, game_date).
        """
    
    def validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate records: exclude null scores, unrecognized teams, 
        scores > 250 or non-integer. Returns validated DataFrame."""
    
    def load_cached(self, category: str, season: int) -> pd.DataFrame | None:
        """Load cached data if fresh (< 24 hours old)."""
    
    def save_cache(self, df: pd.DataFrame, category: str, season: int) -> None:
        """Persist DataFrame as CSV in data/cfb/."""
```

### 4. CFB_Feature_Engine (`src/cfb/feature_engine.py`)

```python
class CFBFeatureEngine:
    """Computes CFB-specific team and matchup features."""
    
    DEFAULT_RANKING = 130  # For unranked teams
    FORM_WINDOW = 5        # Recent games for form calculation
    MIN_VENUE_GAMES = 5    # Minimum games for venue-based home advantage
    MIN_H2H_ENCOUNTERS = 2 # Minimum encounters for head-to-head
    MIN_TEAM_GAMES = 3     # Below this, use conference defaults
    
    def compute_team_features(self, matches_df: pd.DataFrame, 
                               rankings: pd.DataFrame) -> pd.DataFrame:
        """Compute per-team features: win_rate, ppg_scored, ppg_allowed,
        recent_form (last 5), strength_of_schedule, ranking, 
        conference_strength."""
    
    def compute_matchup_features(self, home_team_id: str, away_team_id: str,
                                  team_features: pd.DataFrame,
                                  matches_df: pd.DataFrame) -> pd.DataFrame:
        """Build single-row feature vector for a matchup.
        
        Includes: all team features for both sides, home_field_advantage,
        h2h_win_rate, conference_strength_differential, ranking_gap.
        
        Raises:
            FeatureComputationError: If features cannot be computed.
        """
    
    def compute_elo_ratings(self, matches_df: pd.DataFrame) -> dict[str, float]:
        """Compute Elo ratings from game results for strength-of-schedule."""
```

### 5. CFB_Outcome_Model (`src/cfb/outcome_model.py`)

```python
class CFBOutcomeModel:
    """XGBoost binary classifier for CFB win/loss prediction."""
    
    MIN_TRAINING_SAMPLES = 50
    
    def __init__(self):
        self._model: XGBClassifier | None = None
        self._is_fitted: bool = False
    
    def train(self, features: pd.DataFrame, labels: pd.Series, 
              sample_weights: np.ndarray | None = None) -> None:
        """Train binary classifier. Labels: 1=home win, 0=away win.
        
        Raises:
            InsufficientDataError: If fewer than 50 samples.
        """
    
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict home_win_prob and away_win_prob.
        
        Returns DataFrame with columns:
            - home_win_prob: float in [0, 1], rounded to 4 decimals
            - away_win_prob: float in [0, 1], rounded to 4 decimals
        
        Probabilities sum to 1.0 per row.
        """
```

### 6. CFB_Spread_Model (`src/cfb/spread_model.py`)

```python
class CFBSpreadModel:
    """Gradient-boosted regression for spread and total predictions."""
    
    MIN_TRAINING_SAMPLES = 50
    
    def train(self, features: pd.DataFrame, spreads: pd.Series, 
              totals: pd.Series, sample_weights: np.ndarray | None = None) -> None:
        """Train regression models for spread and total.
        
        Raises:
            InsufficientDataError: If fewer than 50 samples.
        """
    
    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predict spread, total, and over/under probabilities.
        
        Returns DataFrame with columns:
            - predicted_spread: float, rounded to 1 decimal
            - predicted_total: float in [0, 150], rounded to 1 decimal
            - over_40_5_prob: float in [0, 1]
            - over_50_5_prob: float in [0, 1]
            - over_60_5_prob: float in [0, 1]
        """
```

### 7. CFB_Scoring_Model (`src/cfb/scoring_model.py`)

```python
class CFBScoringModel:
    """Half-by-half scoring distribution model."""
    
    MIN_TRAINING_SAMPLES = 30
    MIN_TEAM_HALF_GAMES = 10
    DEFAULT_HALF_RATIO = 0.5  # 50/50 split fallback
    
    def train(self, matches_df: pd.DataFrame) -> None:
        """Fit half-scoring distributions from historical data.
        
        Raises:
            InsufficientDataError: If fewer than 30 samples with half data.
        """
    
    def predict(self, home_team_id: str, away_team_id: str,
                predicted_total: float, predicted_spread: float) -> dict:
        """Predict half-by-half scores with confidence intervals.
        
        Returns dict with:
            - predicted_home_first_half: int
            - predicted_away_first_half: int
            - predicted_home_second_half: int
            - predicted_away_second_half: int
            - home_first_half_ci: tuple[int, int] (80% CI)
            - away_first_half_ci: tuple[int, int]
            - home_second_half_ci: tuple[int, int]
            - away_second_half_ci: tuple[int, int]
        """
```

### 8. CFB_Predictor (`src/cfb/predictor.py`)

```python
# Output DataFrame columns
CFB_PREDICTION_COLUMNS = [
    "home_team", "away_team", "game_date",
    "home_win_prob", "away_win_prob",
    "predicted_spread", "predicted_total",
    "over_40_5_prob", "over_50_5_prob", "over_60_5_prob",
    "predicted_home_first_half", "predicted_away_first_half",
    "predicted_home_second_half", "predicted_away_second_half",
]

class CFBPredictor:
    """Orchestrates the full CFB prediction pipeline."""
    
    def __init__(self, api_key: str):
        self._api_client = CFBAPIClient(api_key)
        self._web_scraper = CFBWebScraper()
        self._data_pipeline = CFBDataPipeline()
        self._feature_engine = CFBFeatureEngine()
        self._outcome_model = CFBOutcomeModel()
        self._spread_model = CFBSpreadModel()
        self._scoring_model = CFBScoringModel()
    
    def run(self, season: int, week: int) -> pd.DataFrame:
        """Execute full prediction pipeline for a season/week.
        
        Args:
            season: 4-digit year (2000-2100).
            week: Integer (1-16).
            
        Returns:
            DataFrame with CFB_PREDICTION_COLUMNS, sorted by game_date.
            
        Raises:
            ValueError: If season/week outside valid range.
            NoTrainingDataError: If no training data from any source.
        """
```

## Data Models

### Match Record Schema (CFB_Data_Pipeline output)

| Column | Type | Constraints |
|--------|------|-------------|
| home_team_id | str | Canonical team identifier |
| away_team_id | str | Canonical team identifier |
| home_score | int | >= 0, <= 250 |
| away_score | int | >= 0, <= 250 |
| game_date | str | ISO 8601 (YYYY-MM-DD) |
| week | int | 1-16 |
| season | int | 2000-current_year |
| home_conference | str | Conference name |
| away_conference | str | Conference name |

### Half-by-Half Match Record (for CFB_Scoring_Model)

| Column | Type | Constraints |
|--------|------|-------------|
| home_team_id | str | Canonical team identifier |
| away_team_id | str | Canonical team identifier |
| home_first_half | int | >= 0 |
| away_first_half | int | >= 0 |
| home_second_half | int | >= 0 |
| away_second_half | int | >= 0 |
| game_date | str | ISO 8601 |
| season | int | 2000-current_year |

### Team Features Schema (CFB_Feature_Engine output)

| Feature | Type | Description |
|---------|------|-------------|
| win_rate | float | Overall win rate (0-1) |
| ppg_scored | float | Points per game scored |
| ppg_allowed | float | Points per game allowed |
| recent_win_rate | float | Win rate over last 5 games |
| recent_ppg_scored | float | Avg points scored last 5 games |
| recent_ppg_allowed | float | Avg points allowed last 5 games |
| strength_of_schedule | float | Avg Elo of opponents faced |
| ranking | int | AP/CFP rank (130 for unranked) |
| conference_ooc_win_rate | float | Conference out-of-conference win rate |

### Matchup Features Schema (model input)

| Feature | Type | Description |
|---------|------|-------------|
| home_win_rate | float | Home team overall win rate |
| home_ppg_scored | float | Home team points per game |
| home_ppg_allowed | float | Home team points allowed |
| home_recent_win_rate | float | Home team recent form |
| home_recent_ppg_scored | float | Home recent scoring |
| home_recent_ppg_allowed | float | Home recent defense |
| home_strength_of_schedule | float | Home team SOS |
| home_ranking | int | Home team ranking |
| home_conference_ooc_win_rate | float | Home conference OOC WR |
| away_win_rate | float | Away team overall win rate |
| away_ppg_scored | float | Away team points per game |
| away_ppg_allowed | float | Away team points allowed |
| away_recent_win_rate | float | Away team recent form |
| away_recent_ppg_scored | float | Away recent scoring |
| away_recent_ppg_allowed | float | Away recent defense |
| away_strength_of_schedule | float | Away team SOS |
| away_ranking | int | Away team ranking |
| away_conference_ooc_win_rate | float | Away conference OOC WR |
| home_field_advantage | float | Venue historical home win rate - 0.5 |
| h2h_win_rate | float | Home team H2H win rate vs away |
| conference_strength_diff | float | Home conf OOC WR - Away conf OOC WR |
| ranking_gap | int | Away ranking - Home ranking |

### Prediction Output Schema (CFB_Predictor output)

| Column | Type | Constraints |
|--------|------|-------------|
| home_team | str | Team name |
| away_team | str | Team name |
| game_date | str | ISO 8601 |
| home_win_prob | float | [0, 1], sum with away = 1.0 |
| away_win_prob | float | [0, 1] |
| predicted_spread | float | Rounded to 1 decimal, +/- |
| predicted_total | float | [0, 150], rounded to 1 decimal |
| over_40_5_prob | float | [0, 1] |
| over_50_5_prob | float | [0, 1] |
| over_60_5_prob | float | [0, 1] |
| predicted_home_first_half | int | >= 0 |
| predicted_away_first_half | int | >= 0 |
| predicted_home_second_half | int | >= 0 |
| predicted_away_second_half | int | >= 0 |

### Cache File Naming Convention

```
data/cfb/
├── game_results_2023.csv
├── game_results_2024.csv
├── team_statistics_2024.csv
├── rankings_2024.csv
└── ...
```

Format: `{category}_{season}.csv`

### Exception Hierarchy Extension

```python
# New exceptions extending existing hierarchy
class FeatureComputationError(WorldCupPredictorError):
    """Raised when feature computation fails for a team/matchup."""

class NoTrainingDataError(WorldCupPredictorError):
    """Already exists - reused for CFB pipeline."""
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Data validation excludes invalid records

*For any* DataFrame of game records containing a mix of valid and invalid entries (null scores, negative scores, scores > 250, or unrecognized team names), the CFB_Data_Pipeline `validate` method SHALL return a DataFrame containing only records with non-negative integer scores <= 250 and recognized team names, and the count of excluded records SHALL equal the count of invalid records in the input.

**Validates: Requirements 3.4, 3.5, 3.6**

### Property 2: Deduplication prefers API records

*For any* two DataFrames (one from API, one from scraper) containing overlapping records (matching on home_team_id, away_team_id, and game_date), the `combine_sources` method SHALL return a DataFrame with no duplicate key combinations, and for every overlapping record the retained values SHALL match the API source DataFrame.

**Validates: Requirements 3.3**

### Property 3: Pipeline parsing produces correct schema

*For any* valid list of game result dicts from the API, the `parse_api_response` method SHALL produce a DataFrame with exactly the columns [home_team_id, away_team_id, home_score, away_score, game_date, week, season, home_conference, away_conference] and game_date values in ISO 8601 format.

**Validates: Requirements 3.1, 1.3**

### Property 4: Team name normalization round trip

*For any* team name that exists in the team name mapping dictionary, normalizing that name through the CFB_Data_Pipeline SHALL produce the corresponding canonical team identifier, and the mapping SHALL be deterministic (same input always produces same output).

**Validates: Requirements 3.2**

### Property 5: Feature computation correctness

*For any* non-empty set of match records for a team, the computed win_rate SHALL equal the number of wins divided by total games, ppg_scored SHALL equal total points scored divided by total games, and ppg_allowed SHALL equal total points allowed divided by total games.

**Validates: Requirements 4.1**

### Property 6: Recent form window invariant

*For any* team with N total games where N >= 1, the recent form metrics SHALL be computed from exactly min(N, 5) most recent games sorted by game_date descending.

**Validates: Requirements 4.2**

### Property 7: Strength of schedule computation

*For any* team with at least one game in a season, the strength_of_schedule feature SHALL equal the arithmetic mean of the Elo ratings of all opponents faced in that season.

**Validates: Requirements 4.3**

### Property 8: Home field advantage with threshold

*For any* venue, if fewer than 5 games have been played there then home_field_advantage SHALL be 0.0; otherwise it SHALL equal the venue's historical home win rate minus 0.5.

**Validates: Requirements 4.4**

### Property 9: Conference fallback for sparse teams

*For any* team with fewer than 3 historical games, all computed feature values SHALL equal the average feature values of that team's conference. If the conference has no computed values, the features SHALL equal the league-average values.

**Validates: Requirements 4.8, 4.9**

### Property 10: Win/loss probability invariant

*For any* valid feature vector input to the CFB_Outcome_Model, the predicted home_win_prob and away_win_prob SHALL each be in the range [0.0, 1.0] and SHALL sum to exactly 1.0 (within floating-point tolerance of 1e-6), with values rounded to 4 decimal places.

**Validates: Requirements 5.1, 5.2**

### Property 11: Minimum training samples enforcement

*For any* training dataset with fewer than 50 samples, the CFB_Outcome_Model and CFB_Spread_Model SHALL raise InsufficientDataError. *For any* training dataset with fewer than 30 half-by-half records, the CFB_Scoring_Model SHALL raise InsufficientDataError.

**Validates: Requirements 5.4, 5.5, 6.6, 6.7, 7.7, 7.8**

### Property 12: Spread and total output bounds

*For any* valid feature vector input to the CFB_Spread_Model, the predicted_spread SHALL be a float rounded to 1 decimal place, and predicted_total SHALL be a float in the range [0.0, 150.0] rounded to 1 decimal place.

**Validates: Requirements 6.1, 6.2**

### Property 13: Over/under probability invariant

*For any* prediction from the CFB_Spread_Model, the over probability and under probability for each threshold (40.5, 50.5, 60.5) SHALL each be in [0.0, 1.0] and SHALL sum to 1.0 (within floating-point tolerance of 1e-6).

**Validates: Requirements 6.3**

### Property 14: Half-score consistency invariant

*For any* prediction from the CFB_Scoring_Model, the predicted first-half score plus predicted second-half score SHALL equal the total predicted score from the CFB_Spread_Model for each team, and all half scores SHALL be non-negative integers.

**Validates: Requirements 7.1, 7.2, 7.3**

### Property 15: Half-score fallback ratio

*For any* team with fewer than 10 games with half-by-half data, the CFB_Scoring_Model SHALL use the conference-average first-half to second-half ratio; if the conference average is also based on fewer than 10 games, it SHALL use a 50/50 ratio.

**Validates: Requirements 7.5**

### Property 16: Confidence interval validity

*For any* half-score prediction from the CFB_Scoring_Model, the 80% confidence interval bounds SHALL be non-negative integers with lower bound <= predicted value <= upper bound.

**Validates: Requirements 7.6**

### Property 17: Prediction output schema and sort order

*For any* successful prediction run, the output DataFrame SHALL contain exactly the columns defined in CFB_PREDICTION_COLUMNS, all probability values SHALL be in [0.0, 1.0], home_win_prob + away_win_prob SHALL equal 1.0 per row, all score columns SHALL be non-negative, and rows SHALL be sorted by game_date in ascending order.

**Validates: Requirements 8.2, 8.3**

### Property 18: Recency weight assignment

*For any* set of training games spanning multiple seasons, when the predictor is invoked for season S, all games from season S SHALL receive sample weight 2.0 and all games from seasons prior to S SHALL receive sample weight 1.0.

**Validates: Requirements 8.6, 5.6, 6.5**

### Property 19: Season and week input validation

*For any* season value outside [2000, 2100] or week value outside [1, 16], the CFB_Predictor SHALL raise a ValueError. *For any* season value outside [2000, current_year], the CFB_API_Client SHALL raise a ValueError.

**Validates: Requirements 8.7, 1.10**

### Property 20: Cache freshness determines fetch behavior

*For any* cached CSV file, if the file's modification timestamp is less than 24 hours before the current time, the pipeline SHALL use the cached data without external requests; if the timestamp is 24 hours or more before the current time, the pipeline SHALL re-fetch from external sources.

**Validates: Requirements 9.3, 9.4**

### Property 21: Output formatting correctness

*For any* probability value p in [0, 1], the formatted display SHALL be a string matching the pattern "X.X%" (percentage with 1 decimal). *For any* spread value, the formatted display SHALL use "+" prefix for positive values and "-" prefix for negative values. *For any* half-score prediction, the formatted display SHALL show the integer score followed by confidence interval in parentheses.

**Validates: Requirements 10.3, 10.4, 10.5**

## Error Handling

### Error Categories and Responses

| Error | Source | Response | Retry? |
|-------|--------|----------|--------|
| `AuthenticationError` | CFB_API_Client | Raise immediately, include status code | No |
| `RateLimitError` | CFB_API_Client | Wait per Retry-After header (default 60s), retry up to 3x | Yes (3x) |
| `APIError` | CFB_API_Client | Raise with descriptive message | No |
| `ValueError` | CFB_API_Client, CFB_Predictor | Raise with valid range info | No |
| `ValueError` | CFB_Web_Scraper | Raise with valid categories | No |
| `InsufficientDataError` | All models | Raise with minimum and actual count | No |
| `FeatureComputationError` | CFB_Feature_Engine | Raise with team/matchup context | No |
| `NoTrainingDataError` | CFB_Predictor | Raise when no data from any source | No |

### Graceful Degradation Strategy

1. **Single source failure**: If API fails but scraper succeeds (or vice versa), proceed with available data and log a warning identifying the failed source.
2. **Cache corruption**: If cached CSV is unparseable, delete it and re-fetch. If re-fetch also fails, raise error.
3. **Stale cache fallback**: If cache is stale and re-fetch fails, use stale data with a warning.
4. **Partial feature computation**: If one team lacks sufficient history, use conference/league defaults rather than failing the entire prediction.
5. **Missing half-by-half data**: If spread model total is unavailable for a game, skip Level 3 prediction for that game and log a warning.

### Logging Strategy

- **INFO**: Successful data fetches, cache hits, training sample counts, prediction counts
- **WARNING**: Cache staleness, single source failure, stale data fallback, records excluded during validation, insufficient data for features (using defaults)
- **ERROR**: Complete pipeline failures, corrupted cache detected

## Testing Strategy

### Property-Based Testing (Hypothesis)

The project already uses Hypothesis for property-based testing (see `tests/strategies.py` and `pyproject.toml`). The CFB module will follow the same pattern.

**Library**: [Hypothesis](https://hypothesis.readthedocs.io/) (already in dev dependencies)

**Configuration**: Minimum 100 iterations per property test via `@settings(max_examples=100)`

**Test organization**: `tests/cfb/` directory mirroring `src/cfb/` structure:
- `tests/cfb/test_data_pipeline.py` — Properties 1-4
- `tests/cfb/test_feature_engine.py` — Properties 5-9
- `tests/cfb/test_outcome_model.py` — Properties 10-11
- `tests/cfb/test_spread_model.py` — Properties 12-13
- `tests/cfb/test_scoring_model.py` — Properties 14-16
- `tests/cfb/test_predictor.py` — Properties 17-20
- `tests/cfb/test_formatting.py` — Property 21

**Tag format**: Each property test includes a comment:
```python
# Feature: college-football-predictions, Property N: <property_text>
```

### Custom Strategies for CFB

New Hypothesis strategies needed in `tests/cfb/strategies.py`:
- `cfb_match_record` — generates valid CFB game records (scores 0-100+, no draws enforced)
- `cfb_match_list` — generates lists of CFB games with conference info
- `cfb_half_score_record` — generates games with half-by-half data
- `cfb_feature_vector` — generates valid matchup feature vectors
- `invalid_score` — generates scores outside valid range (negative, > 250, non-integer)
- `cfb_api_response` — generates mock API response structures

### Unit Tests (Example-Based)

Unit tests cover specific scenarios, edge cases, and integration behavior:
- API authentication flows (valid/invalid keys)
- Rate limit retry exhaustion
- Timeout handling
- robots.txt compliance
- Empty DataFrame returns on no valid records
- Graceful degradation when one source fails
- Cache file creation and deletion
- Output display formatting

### Integration Tests

- End-to-end pipeline with mocked external services
- CSV cache read/write cycle
- Full prediction flow from raw data to formatted output

