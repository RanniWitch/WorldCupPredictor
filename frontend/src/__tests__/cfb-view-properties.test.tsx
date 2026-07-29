import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fc from 'fast-check';
import { render, waitFor } from '@testing-library/react';
import { CFBPredictionsView } from '../components/CFBPredictionsView';
import type { CFBPrediction } from '../types';

// Mock the ../api module so we can control fetchCFBPredictions
vi.mock('../api', () => ({
  fetchCFBPredictions: vi.fn(),
}));

import { fetchCFBPredictions } from '../api';

const mockedFetchCFBPredictions = vi.mocked(fetchCFBPredictions);

// Arbitrary generator for a valid CFBPrediction object
const cfbPredictionArbitrary: fc.Arbitrary<CFBPrediction> = fc.record({
  home_team: fc.string({ minLength: 1, maxLength: 20 }).filter((s) => s.trim().length > 0),
  away_team: fc.string({ minLength: 1, maxLength: 20 }).filter((s) => s.trim().length > 0),
  game_date: fc.date({ min: new Date('2020-01-01'), max: new Date('2025-12-31') }).map(
    (d) => d.toISOString().split('T')[0]
  ),
  home_win_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  away_win_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  predicted_spread: fc.double({ min: -50, max: 50, noNaN: true }),
  predicted_total: fc.double({ min: 0, max: 120, noNaN: true }),
  over_40_5_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  over_50_5_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  over_60_5_prob: fc.double({ min: 0, max: 1, noNaN: true }),
  predicted_home_first_half: fc.integer({ min: 0, max: 50 }),
  predicted_away_first_half: fc.integer({ min: 0, max: 50 }),
  predicted_home_second_half: fc.integer({ min: 0, max: 50 }),
  predicted_away_second_half: fc.integer({ min: 0, max: 50 }),
});

/**
 * Property 5: Rendered card count matches prediction count
 * **Validates: Requirements 3.2**
 */
describe('Property 5: Rendered card count matches prediction count', () => {
  beforeEach(() => {
    mockedFetchCFBPredictions.mockReset();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders exactly as many CFBPredictionCards as there are predictions in the list', async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.array(cfbPredictionArbitrary, { minLength: 1, maxLength: 50 }),
        async (predictions) => {
          mockedFetchCFBPredictions.mockResolvedValue({ predictions });

          const { container, unmount } = render(<CFBPredictionsView />);

          await waitFor(() => {
            const cards = container.querySelectorAll('.cfb-prediction-card');
            expect(cards.length).toBe(predictions.length);
          });

          unmount();
        }
      ),
      { numRuns: 20 }
    );
  });
});
