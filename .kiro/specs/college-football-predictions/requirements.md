# Requirements Document

## Introduction

This feature extends the existing WorldCupPredictor system to support multilevel AI predictions for NCAA college football (CFB). The system will gather historical data from free APIs and web scraping sources, compute CFB-specific features, and produce predictions at three levels: win/loss outcome, point spread and total points, and half-by-half scoring breakdowns. The architecture mirrors the existing soccer prediction pipeline while adapting to the unique characteristics of college football (no draws, higher scoring, different statistical profiles).

## Glossary

- **CFB_Data_Collector**: The module responsible for gathering college football data from APIs and web scraping sources
- **CFB_API_Client**: The client that interfaces with free college football data APIs (e.g., CollegeFootballData.com API)
- **CFB_Web_Scraper**: The component that crawls and extracts college football data from public websites
- **CFB_Data_Pipeline**: The module that parses, validates, and normalizes raw CFB data into structured DataFrames
- **CFB_Feature_Engine**: The component that computes college-football-specific team performance features from historical data
- **CFB_Outcome_Model**: The XGBoost binary classifier that predicts win/loss outcomes for CFB games
- **CFB_Spread_Model**: The regression model that predicts point spreads and total points for CFB games
- **CFB_Scoring_Model**: The model that predicts half-by-half scoring distributions for CFB games
- **CFB_Predictor**: The orchestrator that coordinates data collection, feature computation, and multilevel predictions
- **Conference**: An organizational grouping of college football teams (e.g., SEC, Big Ten, Big 12, ACC)
- **Point_Spread**: The predicted margin of victory between two teams
- **Total_Points**: The combined score of both teams in a game (also known as the over/under line)
- **AP_Ranking**: The Associated Press weekly ranking of the top 25 college football teams
- **CFP_Ranking**: The College Football Playoff committee ranking used for postseason selection
- **Elo_Rating**: A numerical rating representing a team's relative strength based on game results

## Requirements

### Requirement 1: CFB API Data Collection

**User Story:** As a developer, I want to collect college football data from a free API, so that I have structured historical game results and team statistics for model training.

#### Acceptance Criteria

1. WHEN a valid API key is configured, THE CFB_API_Client SHALL authenticate and connect to the college football data API
2. WHEN a season year between 2000 and the current year is specified, THE CFB_API_Client SHALL retrieve all regular-season and postseason game results for that season including home team, away team, home score, and away score
3. WHEN game results are retrieved, THE CFB_API_Client SHALL include the game date, week number, and Conference affiliations for both teams
4. WHEN requesting team statistics for a specified season, THE CFB_API_Client SHALL retrieve per-team offensive and defensive statistics including yards per game, points per game, turnover margin, and third-down conversion rate
5. WHEN requesting rankings data, THE CFB_API_Client SHALL retrieve AP_Ranking and CFP_Ranking values for ranked teams by week
6. IF the API returns a rate-limit response, THEN THE CFB_API_Client SHALL wait for the retry period specified in the response header, or 60 seconds if no retry period is specified, and retry the request up to 3 times
7. IF the API returns a rate-limit response and 3 retry attempts have been exhausted, THEN THE CFB_API_Client SHALL raise a RateLimitError indicating the endpoint and number of attempts made
8. IF the API returns an authentication error, THEN THE CFB_API_Client SHALL raise an AuthenticationError without retrying
9. IF the API is unreachable or times out after 60 seconds, THEN THE CFB_API_Client SHALL raise an APIError with a descriptive message
10. IF a season year outside the range of 2000 to the current year is specified, THEN THE CFB_API_Client SHALL raise a ValueError indicating the supported year range

### Requirement 2: CFB Web Scraping Data Collection

**User Story:** As a developer, I want to supplement API data with web-scraped college football statistics, so that I can fill data gaps and access additional statistical sources.

#### Acceptance Criteria

1. WHEN a target URL and data category are specified, THE CFB_Web_Scraper SHALL extract structured data from the web page, where valid data categories are "game_results", "team_statistics", and "rankings"
2. WHEN scraping game results, THE CFB_Web_Scraper SHALL extract home team, away team, home score, away score, game date, and venue, where scores are non-negative integers and game date is in ISO 8601 format (YYYY-MM-DD)
3. WHEN scraping team statistics pages, THE CFB_Web_Scraper SHALL extract per-team seasonal statistics including rushing yards, passing yards, points scored, and points allowed as numeric values
4. THE CFB_Web_Scraper SHALL respect robots.txt directives for each target domain
5. IF robots.txt disallows access to a target URL, THEN THE CFB_Web_Scraper SHALL skip that URL, log a warning indicating the URL was disallowed, and continue processing remaining URLs
6. THE CFB_Web_Scraper SHALL wait a minimum of 2 seconds between consecutive requests to the same domain
7. IF a web page returns an HTTP error status (4xx or 5xx), THEN THE CFB_Web_Scraper SHALL retry the request up to 2 times with a 5-second delay between attempts before logging the error and continuing to the next URL
8. IF the HTML structure of a scraped page does not match the expected format, THEN THE CFB_Web_Scraper SHALL log a parsing warning and return an empty result for that page
9. IF a web page does not respond within 30 seconds, THEN THE CFB_Web_Scraper SHALL abort the request, log a timeout error, and continue processing remaining URLs
10. IF an invalid data category is specified, THEN THE CFB_Web_Scraper SHALL raise a ValueError indicating the supported categories
11. WHEN scraping is complete, THE CFB_Web_Scraper SHALL output data in the same normalized format as the CFB_API_Client, matching the DataFrame schema defined in the CFB_Data_Pipeline

### Requirement 3: CFB Data Pipeline and Normalization

**User Story:** As a developer, I want a unified data pipeline that normalizes data from multiple sources, so that all downstream models receive consistent, clean inputs.

#### Acceptance Criteria

1. WHEN receiving data from the CFB_API_Client, THE CFB_Data_Pipeline SHALL parse the response into a DataFrame with columns: home_team_id, away_team_id, home_score, away_score, game_date, week, season, home_conference, away_conference, with game_date stored in ISO 8601 format (YYYY-MM-DD)
2. WHEN receiving data from the CFB_Web_Scraper, THE CFB_Data_Pipeline SHALL normalize team names to canonical identifiers using a team name mapping dictionary
3. WHEN combining data from multiple sources, THE CFB_Data_Pipeline SHALL deduplicate games by matching on home_team_id, away_team_id, and game_date, retaining the record from the CFB_API_Client when duplicates are found
4. IF a game record has missing or null score values, THEN THE CFB_Data_Pipeline SHALL exclude that record and log a warning containing the game_date, home_team_id, and away_team_id of the excluded record
5. IF a game record has an unrecognized team name that cannot be mapped to a canonical ID, THEN THE CFB_Data_Pipeline SHALL log the unrecognized name and exclude the record
6. IF a game record has a score value that is not a non-negative integer or exceeds 250, THEN THE CFB_Data_Pipeline SHALL exclude that record and log a warning
7. WHEN historical data is loaded, THE CFB_Data_Pipeline SHALL store the result as CSV files in the data/cfb/ directory for caching and offline use
8. IF all records are excluded during validation, THEN THE CFB_Data_Pipeline SHALL return an empty DataFrame with the correct column schema and log a warning indicating no valid records remain

### Requirement 4: CFB Feature Engineering

**User Story:** As a developer, I want college-football-specific features computed from historical data, so that the prediction models can capture CFB-relevant patterns.

#### Acceptance Criteria

1. WHEN computing features for a team, THE CFB_Feature_Engine SHALL calculate overall win rate, points per game scored, and points per game allowed from all games available in the data store for that team
2. WHEN computing features for a team, THE CFB_Feature_Engine SHALL calculate recent form metrics from the last 5 games including win rate, average points scored, and average points allowed, using all available games if fewer than 5 exist
3. WHEN computing features for a team, THE CFB_Feature_Engine SHALL calculate strength-of-schedule as the average Elo_Rating of all opponents faced in the current season
4. WHEN computing features for a matchup, THE CFB_Feature_Engine SHALL calculate home-field advantage as the difference between the venue's historical home win rate and 0.5, using all games played at that venue within the data store, and defaulting to 0.0 if fewer than 5 games exist for that venue
5. WHEN computing features for a matchup, THE CFB_Feature_Engine SHALL include the head-to-head win rate for the home team against the away team from the last 10 encounters, defaulting to 0.5 if fewer than 2 encounters exist
6. WHEN computing features for a team, THE CFB_Feature_Engine SHALL include the team's current AP_Ranking or CFP_Ranking as a numerical feature, using a default value of 130 for unranked teams
7. WHEN computing features for a matchup, THE CFB_Feature_Engine SHALL calculate a Conference strength differential as the difference between the home team's Conference out-of-conference win rate and the away team's Conference out-of-conference win rate for the current season
8. IF a team has fewer than 3 historical games, THEN THE CFB_Feature_Engine SHALL use the average feature values of the team's Conference as defaults
9. IF a team's Conference has no computed feature values available, THEN THE CFB_Feature_Engine SHALL use the overall league-average feature values as defaults

### Requirement 5: Level 1 Prediction - Win/Loss Outcome

**User Story:** As a user, I want to see win/loss predictions for college football games, so that I know which team is favored and with what confidence.

#### Acceptance Criteria

1. THE CFB_Outcome_Model SHALL predict a binary win/loss outcome for each game (no draw class)
2. WHEN predicting a game outcome, THE CFB_Outcome_Model SHALL output a home win probability and an away win probability that each fall within the range 0.0 to 1.0 and sum to 1.0, rounded to 4 decimal places
3. WHEN predicting a game outcome, THE CFB_Outcome_Model SHALL use XGBoost binary classification trained on historical CFB game results with features from the CFB_Feature_Engine
4. THE CFB_Outcome_Model SHALL require a minimum of 50 training samples (where one sample equals one historical game record) before producing predictions
5. IF fewer than 50 training samples are available, THEN THE CFB_Outcome_Model SHALL raise an InsufficientDataError
6. WHEN the model is trained, THE CFB_Outcome_Model SHALL apply recency-weighted sample weights assigning a weight of 2.0 to games from the most recent season and a weight of 1.0 to games from all prior seasons
7. IF the CFB_Feature_Engine fails to produce features for a requested matchup, THEN THE CFB_Outcome_Model SHALL raise a FeatureComputationError indicating which team or matchup could not be processed

### Requirement 6: Level 2 Prediction - Point Spread and Total Points

**User Story:** As a user, I want point spread and total points predictions, so that I can evaluate the expected margin and scoring volume of a game.

#### Acceptance Criteria

1. WHEN predicting a game, THE CFB_Spread_Model SHALL output a predicted point spread as a float rounded to one decimal place, where a positive value indicates the home team is favored and a negative value indicates the away team is favored
2. WHEN predicting a game, THE CFB_Spread_Model SHALL output a predicted total points value as a float rounded to one decimal place representing the expected combined score of both teams, within the range of 0.0 to 150.0
3. WHEN predicting a game, THE CFB_Spread_Model SHALL output over/under probabilities for total points thresholds at 40.5, 50.5, and 60.5 points, where each threshold's over probability and under probability sum to 1.0 and each probability is in the range 0.0 to 1.0
4. THE CFB_Spread_Model SHALL use gradient-boosted regression trained on historical final score margins and totals with features computed by the CFB_Feature_Engine
5. WHEN the model is trained, THE CFB_Spread_Model SHALL apply the same recency-weighted sample weights as the CFB_Outcome_Model, assigning a weight of 2.0 to the most recent season's games and 1.0 to all older seasons
6. THE CFB_Spread_Model SHALL require a minimum of 50 training samples before producing predictions
7. IF fewer than 50 training samples are available, THEN THE CFB_Spread_Model SHALL raise an InsufficientDataError

### Requirement 7: Level 3 Prediction - Half-by-Half Scoring

**User Story:** As a user, I want half-by-half scoring predictions, so that I can understand the expected scoring pace throughout the game.

#### Acceptance Criteria

1. WHEN predicting a game, THE CFB_Scoring_Model SHALL output predicted first-half scores for both the home team and the away team as non-negative integers
2. WHEN predicting a game, THE CFB_Scoring_Model SHALL output predicted second-half scores for both the home team and the away team as non-negative integers
3. WHEN predicting half scores, THE CFB_Scoring_Model SHALL ensure that predicted first-half score plus predicted second-half score equals the total predicted score from the CFB_Spread_Model for each team
4. THE CFB_Scoring_Model SHALL model the first-half to second-half scoring ratio using historical distributions per team from all available seasons in the training data
5. IF a team has fewer than 10 games with half-by-half data available, THEN THE CFB_Scoring_Model SHALL use the Conference-average half-scoring distribution as a fallback, and if Conference-average data is also based on fewer than 10 games, SHALL use a default 50/50 first-half to second-half scoring ratio
6. THE CFB_Scoring_Model SHALL output confidence intervals for each half-score prediction at the 80% level, expressed as integer lower and upper bounds
7. THE CFB_Scoring_Model SHALL require a minimum of 30 training samples with half-by-half scoring data before producing predictions
8. IF fewer than 30 training samples with half-by-half data are available, THEN THE CFB_Scoring_Model SHALL raise an InsufficientDataError
9. IF the predicted total from the CFB_Spread_Model is not available for a game, THEN THE CFB_Scoring_Model SHALL skip half-by-half prediction for that game and log a warning

### Requirement 8: CFB Prediction Orchestration

**User Story:** As a developer, I want a single orchestrator that runs the full CFB prediction pipeline, so that predictions are generated through one unified entry point.

#### Acceptance Criteria

1. WHEN the CFB_Predictor is invoked with a season (4-digit year between 2000 and 2100) and week (integer between 1 and 16 inclusive), THE CFB_Predictor SHALL load or fetch game data, compute features, train models, and produce predictions at all three levels (win/loss outcome, point spread and total, and half-by-half scoring)
2. WHEN predictions are generated, THE CFB_Predictor SHALL return a DataFrame containing columns for home_team, away_team, game_date, home_win_prob, away_win_prob, predicted_spread, predicted_total, over_40_5_prob, over_50_5_prob, over_60_5_prob, predicted_home_first_half, predicted_away_first_half, predicted_home_second_half, and predicted_away_second_half, where all probability columns contain values between 0.0 and 1.0, home_win_prob and away_win_prob sum to 1.0 per row, and all predicted score columns contain non-negative numeric values
3. THE CFB_Predictor SHALL sort prediction results by game_date in ascending order
4. IF no scheduled games are found for the specified week, THEN THE CFB_Predictor SHALL return an empty DataFrame with the correct column schema
5. IF no training data is available from either the CFB_API_Client or the CFB_Web_Scraper, THEN THE CFB_Predictor SHALL raise a NoTrainingDataError
6. WHEN combining API and scraped data for training, THE CFB_Predictor SHALL assign a weight of 2.0 to games from the season matching the requested season parameter and 1.0 to games from all prior seasons
7. IF the season or week parameter is outside the valid range, THEN THE CFB_Predictor SHALL raise a ValueError indicating the accepted bounds
8. IF one data source (CFB_API_Client or CFB_Web_Scraper) fails but the other returns sufficient training data, THEN THE CFB_Predictor SHALL proceed with the available data and log a warning identifying the failed source

### Requirement 9: Data Storage and Caching

**User Story:** As a developer, I want collected data to be stored locally, so that repeated runs do not require re-fetching all data from external sources.

#### Acceptance Criteria

1. WHEN game data is fetched from the API or scraped from the web, THE CFB_Data_Pipeline SHALL persist the normalized data as CSV files in the data/cfb/ directory
2. WHEN the CFB_Predictor is invoked, THE CFB_Data_Pipeline SHALL first check for cached CSV data before making external requests
3. IF cached data exists and its file modification timestamp is less than 24 hours before the current system time, THEN THE CFB_Data_Pipeline SHALL use the cached data without re-fetching
4. IF cached data exists and its file modification timestamp is 24 hours or more before the current system time, THEN THE CFB_Data_Pipeline SHALL re-fetch data from external sources and update the cache
5. THE CFB_Data_Pipeline SHALL store separate cache files for game results, team statistics, and rankings data, using filenames that include the data category and season year
6. IF a cached CSV file exists but cannot be parsed as valid CSV with the expected column schema, THEN THE CFB_Data_Pipeline SHALL log a warning, delete the corrupted file, and re-fetch the data from external sources
7. IF cached data is stale and the re-fetch from external sources fails, THEN THE CFB_Data_Pipeline SHALL fall back to the stale cached data and log a warning indicating that outdated data is being used

### Requirement 10: CFB Prediction Output Formatting

**User Story:** As a user, I want prediction results displayed in a clear, structured format, so that I can easily understand the multilevel predictions for each game.

#### Acceptance Criteria

1. WHEN displaying predictions, THE CFB_Predictor SHALL print a formatted header showing the season, week number, and count of games predicted
2. WHEN displaying a game prediction, THE CFB_Predictor SHALL show Level 1 (win/loss with probabilities), Level 2 (spread and total with over/under odds), and Level 3 (half-by-half predicted scores) in distinct labeled sections
3. WHEN displaying probabilities, THE CFB_Predictor SHALL format them as percentages with one decimal place
4. WHEN displaying point spreads, THE CFB_Predictor SHALL use standard notation with a plus or minus sign relative to the home team
5. WHEN displaying half-by-half scores, THE CFB_Predictor SHALL show predicted scores as integers with confidence intervals in parentheses
