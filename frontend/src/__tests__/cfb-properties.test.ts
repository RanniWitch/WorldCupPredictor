import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import fc from 'fast-check';
import { fetchCFBPredictions } from '../api';

afterEach(() => {
  vi.restoreAllMocks();
});

/**
 * Property 6: fetchCFBPredictions constructs correct request URL
 * **Validates: Requirements 5.2**
 */
describe('Property 6: fetchCFBPredictions constructs correct request URL', () => {
  let fetchMock: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: () => Promise.resolve({ predictions: [] }),
    } as unknown as Response);
    vi.stubGlobal('fetch', fetchMock);
  });

  it('constructs URL with correct season and week query parameters for any valid inputs', async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.integer({ min: 2000, max: 2100 }),
        fc.integer({ min: 1, max: 16 }),
        async (season, week) => {
          fetchMock.mockClear();

          await fetchCFBPredictions(season, week);

          expect(fetchMock).toHaveBeenCalledTimes(1);

          const calledUrl = fetchMock.mock.calls[0][0];
          const expectedUrl = `http://localhost:8000/api/cfb/predictions?season=${season}&week=${week}`;

          expect(calledUrl).toBe(expectedUrl);
        }
      ),
      { numRuns: 100 }
    );
  });
});

/**
 * Property 7: fetchCFBPredictions throws on non-200 responses
 * **Validates: Requirements 5.4**
 */
describe('Property 7: fetchCFBPredictions throws on non-200 responses', () => {
  it('throws an Error whose message contains the status code for any non-ok HTTP status', async () => {
    await fc.assert(
      fc.asyncProperty(
        fc.integer({ min: 400, max: 599 }),
        async (statusCode) => {
          vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
            ok: false,
            status: statusCode,
          }));

          await expect(fetchCFBPredictions(2024, 1)).rejects.toThrow(
            new RegExp(String(statusCode))
          );

          vi.restoreAllMocks();
        }
      ),
      { numRuns: 100 }
    );
  });
});
