import type { CFBPrediction } from '../types';
import './CFBPredictionCard.css';

export interface CFBPredictionCardProps {
  prediction: CFBPrediction;
}

/**
 * Formats a probability value (0.0–1.0) as a percentage string
 * rounded to 1 decimal place, e.g. "65.3%".
 */
export function formatProb(prob: number): string {
  return (prob * 100).toFixed(1) + '%';
}

/**
 * Formats a spread value with +/- notation.
 * Positive = home favored, negative = away favored.
 */
export function formatSpread(spread: number): string {
  if (spread > 0) return `+${spread.toFixed(1)}`;
  if (spread < 0) return spread.toFixed(1);
  return '0.0';
}

export function CFBPredictionCard({ prediction }: CFBPredictionCardProps) {
  const {
    home_team,
    away_team,
    game_date,
    home_win_prob,
    away_win_prob,
    predicted_spread,
    predicted_total,
    over_40_5_prob,
    over_50_5_prob,
    over_60_5_prob,
    predicted_home_first_half,
    predicted_away_first_half,
    predicted_home_second_half,
    predicted_away_second_half,
  } = prediction;

  const formattedDate = new Date(game_date).toLocaleDateString();
  const homeFavored = home_win_prob >= away_win_prob;
  const homeTotal = predicted_home_first_half + predicted_home_second_half;
  const awayTotal = predicted_away_first_half + predicted_away_second_half;

  return (
    <div className="cfb-prediction-card">
      {/* Header */}
      <div className="card-header">
        <div className="game-date">{formattedDate}</div>
        <div className="matchup">{home_team} vs {away_team}</div>
      </div>

      {/* Level 1: Win Probabilities */}
      <div className="win-probabilities">
        <div className="section-label">Win Probability</div>
        <div className="prob-bar-container">
          <span className="prob-label left">{formatProb(home_win_prob)}</span>
          <div className="prob-bar">
            <div
              className={`home-bar${homeFavored ? ' favored' : ''}`}
              style={{ width: `${home_win_prob * 100}%` }}
            />
            <div
              className={`away-bar${!homeFavored ? ' favored' : ''}`}
              style={{ width: `${away_win_prob * 100}%` }}
            />
          </div>
          <span className="prob-label right">{formatProb(away_win_prob)}</span>
        </div>
      </div>

      {/* Level 2: Spread & Total */}
      <div className="spread-total">
        <div className="section-label">Spread &amp; Total</div>
        <div className="spread-total-row">
          <div className="stat-item">
            <span className="stat-value">{formatSpread(predicted_spread)}</span>
            <span className="stat-label">Spread</span>
          </div>
          <div className="stat-item">
            <span className="stat-value">{predicted_total.toFixed(1)}</span>
            <span className="stat-label">Total</span>
          </div>
        </div>
        <div className="over-under-row">
          <div className="ou-item">
            <span className="ou-threshold">O 40.5</span>
            <span className="ou-prob">{formatProb(over_40_5_prob)}</span>
          </div>
          <div className="ou-item">
            <span className="ou-threshold">O 50.5</span>
            <span className="ou-prob">{formatProb(over_50_5_prob)}</span>
          </div>
          <div className="ou-item">
            <span className="ou-threshold">O 60.5</span>
            <span className="ou-prob">{formatProb(over_60_5_prob)}</span>
          </div>
        </div>
      </div>

      {/* Level 3: Half-by-half Score Table */}
      <div className="half-scores">
        <div className="section-label">Predicted Scores</div>
        <table className="scores-table">
          <thead>
            <tr>
              <th className="team-col">Team</th>
              <th>1H</th>
              <th>2H</th>
              <th className="total-col">Total</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td className="team-col">{home_team}</td>
              <td>{predicted_home_first_half}</td>
              <td>{predicted_home_second_half}</td>
              <td className="total-col">{homeTotal}</td>
            </tr>
            <tr>
              <td className="team-col">{away_team}</td>
              <td>{predicted_away_first_half}</td>
              <td>{predicted_away_second_half}</td>
              <td className="total-col">{awayTotal}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default CFBPredictionCard;
