import { describe, it, expect } from 'vitest';
import fc from 'fast-check';
import { render, cleanup } from '@testing-library/react';
import { CFBPredictionCard, formatProb, formatSpread } from '../components/CFBPredictionCard';
import type { CFBPrediction } from '../types';

/**
 * Arbitrary generator for valid CFBPrediction objects.
 */
const cfbPredictionArb: fc.Arbitrary<CFBPrediction> = fc.record({
  home_team: fc.string({ minLength: 1, maxLength: 30 }).filter(s => s.trim().length > 0),
  away_team: fc.string({ minLength: 1, maxLength: 30 }).filter(s => s.trim().length > 0),
  game_date: fc.date({
    min: new Date('2020-01-01'),
    max: new Date('2030-12-31'),
  }).map(d => d.toISOString().split('T')[0]),
  home_win_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  away_win_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  predicted_spread: fc.double({ min: -50, max: 50, noNaN: true }),
  predicted_total: fc.double({ min: 0, max: 120, noNaN: true }),
  over_40_5_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  over_50_5_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  over_60_5_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  predicted_home_first_half: fc.integer({ min: 0, max: 63 }),
  predicted_away_first_half: fc.integer({ min: 0, max: 63 }),
  predicted_home_second_half: fc.integer({ min: 0, max: 63 }),
  predicted_away_second_half: fc.integer({ min: 0, max: 63 }),
});

/**
 * Property 4: CFBPredictionCard renders all prediction data
 * **Validates: Requirements 4.1, 4.2, 4.3, 4.4, 4.5**
 */
describe('Property 4: CFBPredictionCard renders all prediction data', () => {
  it('renders all prediction values in the DOM for any valid CFBPrediction', () => {
    fc.assert(
      fc.property(cfbPredictionArb, (prediction) => {
        const { container } = render(<CFBPredictionCard prediction={prediction} />);
        const content = container.textContent ?? '';

        // Requirement 4.1: team names and game date
        expect(content).toContain(prediction.home_team);
        expect(content).toContain(prediction.away_team);
        const formattedDate = new Date(prediction.game_date).toLocaleDateString();
        expect(content).toContain(formattedDate);

        // Requirement 4.2: win probabilities as percentages
        expect(content).toContain(formatProb(prediction.home_win_prob));
        expect(content).toContain(formatProb(prediction.away_win_prob));

        // Requirement 4.3: spread with +/- notation
        expect(content).toContain(formatSpread(prediction.predicted_spread));

        // Requirement 4.3: predicted total
        expect(content).toContain(prediction.predicted_total.toFixed(1));

        // Requirement 4.4: over/under probabilities
        expect(content).toContain(formatProb(prediction.over_40_5_prob));
        expect(content).toContain(formatProb(prediction.over_50_5_prob));
        expect(content).toContain(formatProb(prediction.over_60_5_prob));

        // Requirement 4.5: half-by-half integer scores
        expect(content).toContain(String(prediction.predicted_home_first_half));
        expect(content).toContain(String(prediction.predicted_away_first_half));
        expect(content).toContain(String(prediction.predicted_home_second_half));
        expect(content).toContain(String(prediction.predicted_away_second_half));

        cleanup();
      }),
      { numRuns: 100 }
    );
  });
});
