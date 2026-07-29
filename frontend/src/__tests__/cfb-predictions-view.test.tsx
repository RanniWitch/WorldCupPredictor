import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import { CFBPredictionsView } from '../components/CFBPredictionsView';

vi.mock('../api', () => ({
  fetchCFBPredictions: vi.fn(),
}));

import { fetchCFBPredictions } from '../api';

const mockedFetch = vi.mocked(fetchCFBPredictions);

beforeEach(() => {
  mockedFetch.mockReset();
});

afterEach(() => {
  vi.restoreAllMocks();
});

/**
 * Unit tests for CFBPredictionsView states
 * Validates: Requirements 3.1, 3.3, 3.4, 3.5
 */
describe('CFBPredictionsView states', () => {
  it('shows loading indicator during fetch', () => {
    // Mock a never-resolving promise to keep loading state active
    mockedFetch.mockReturnValue(new Promise(() => {}));

    render(<CFBPredictionsView />);

    const loadingEl = screen.getByRole('status');
    expect(loadingEl).toBeInTheDocument();
    expect(loadingEl).toHaveTextContent('Loading...');
  });

  it('displays error message on API failure', async () => {
    mockedFetch.mockRejectedValue(new Error('Failed to fetch CFB predictions: 500'));

    render(<CFBPredictionsView />);

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
    });

    expect(screen.getByRole('alert')).toHaveTextContent('Failed to load predictions');
  });

  it('displays "temporarily unavailable" message on 503 error', async () => {
    mockedFetch.mockRejectedValue(new Error('Failed to fetch CFB predictions: 503'));

    render(<CFBPredictionsView />);

    await waitFor(() => {
      expect(screen.getByRole('alert')).toBeInTheDocument();
    });

    expect(screen.getByRole('alert')).toHaveTextContent('temporarily unavailable');
  });

  it('displays "No games scheduled" message for empty predictions', async () => {
    mockedFetch.mockResolvedValue({ predictions: [] });

    render(<CFBPredictionsView />);

    await waitFor(() => {
      expect(screen.getByText(/No games scheduled/)).toBeInTheDocument();
    });
  });

  it('renders season selector with options 2020-2025', () => {
    mockedFetch.mockReturnValue(new Promise(() => {}));

    render(<CFBPredictionsView />);

    const seasonSelect = screen.getAllByRole('combobox')[0];
    const options = Array.from(seasonSelect.querySelectorAll('option'));
    const values = options.map((opt) => Number(opt.getAttribute('value')));

    expect(values).toEqual([2020, 2021, 2022, 2023, 2024, 2025]);
  });

  it('renders week selector with options 1-16', () => {
    mockedFetch.mockReturnValue(new Promise(() => {}));

    render(<CFBPredictionsView />);

    const weekSelect = screen.getAllByRole('combobox')[1];
    const options = Array.from(weekSelect.querySelectorAll('option'));
    const values = options.map((opt) => Number(opt.getAttribute('value')));

    const expectedWeeks = Array.from({ length: 16 }, (_, i) => i + 1);
    expect(values).toEqual(expectedWeeks);
  });
});
