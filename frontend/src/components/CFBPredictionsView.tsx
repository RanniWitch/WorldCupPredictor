import { useState, useEffect } from 'react';
import { fetchCFBPredictions } from '../api';
import { CFBPredictionCard } from './CFBPredictionCard';
import type { CFBPrediction } from '../types';
import './CFBPredictionsView.css';

const SEASONS = [2020, 2021, 2022, 2023, 2024, 2025];
const WEEKS = Array.from({ length: 16 }, (_, i) => i + 1);

export function CFBPredictionsView() {
  const [season, setSeason] = useState(2024);
  const [week, setWeek] = useState(1);
  const [predictions, setPredictions] = useState<CFBPrediction[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    async function loadPredictions() {
      setLoading(true);
      setError(null);

      try {
        const data = await fetchCFBPredictions(season, week);
        if (!cancelled) {
          setPredictions(data.predictions);
        }
      } catch (err) {
        if (!cancelled) {
          const message = err instanceof Error ? err.message : '';
          if (message.includes('503')) {
            setError('CFB predictions are temporarily unavailable');
          } else {
            setError('Failed to load predictions');
          }
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    loadPredictions();

    return () => {
      cancelled = true;
    };
  }, [season, week]);

  return (
    <div className="cfb-predictions-view">
      <div className="selectors-row">
        <label className="selector">
          <span className="selector-label">Season</span>
          <select
            value={season}
            onChange={(e) => setSeason(Number(e.target.value))}
          >
            {SEASONS.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        </label>

        <label className="selector">
          <span className="selector-label">Week</span>
          <select
            value={week}
            onChange={(e) => setWeek(Number(e.target.value))}
          >
            {WEEKS.map((w) => (
              <option key={w} value={w}>
                {w}
              </option>
            ))}
          </select>
        </label>
      </div>

      {loading && (
        <div className="loading-spinner" role="status">Loading...</div>
      )}

      {error && (
        <div className="error-message" role="alert">{error}</div>
      )}

      {!loading && !error && predictions.length === 0 && (
        <div className="no-games">No games scheduled for this week</div>
      )}

      {!loading && !error && predictions.length > 0 && (
        <div className="predictions-grid">
          {predictions.map((prediction) => (
            <CFBPredictionCard
              key={`${prediction.home_team}-${prediction.away_team}-${prediction.game_date}`}
              prediction={prediction}
            />
          ))}
        </div>
      )}
    </div>
  );
}

export default CFBPredictionsView;
