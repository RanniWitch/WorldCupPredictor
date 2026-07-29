import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import App from '../App';

// Mock child components that make API calls
vi.mock('../components/GroupStageView', () => ({
  GroupStageView: () => <div data-testid="group-stage-view">GroupStageView</div>,
}));

vi.mock('../components/KnockoutBracketView', () => ({
  KnockoutBracketView: () => <div data-testid="knockout-bracket-view">KnockoutBracketView</div>,
}));

vi.mock('../components/ArbitrageScanner', () => ({
  ArbitrageScanner: () => <div data-testid="arbitrage-scanner">ArbitrageScanner</div>,
}));

vi.mock('../components/HedgeBetCalculator', () => ({
  HedgeBetCalculator: () => <div data-testid="hedge-bet-calculator">HedgeBetCalculator</div>,
}));

vi.mock('../components/CFBPredictionsView', () => ({
  CFBPredictionsView: () => <div className="cfb-predictions-view" data-testid="cfb-predictions-view">CFBPredictionsView</div>,
}));

beforeEach(() => {
  vi.clearAllMocks();
});

afterEach(() => {
  vi.restoreAllMocks();
});

/**
 * Unit tests for sport selector navigation
 * Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5
 */
describe('Sport selector navigation', () => {
  it('renders both sport tabs', () => {
    render(<App />);

    const soccerTab = screen.getByRole('tab', { name: 'Soccer / World Cup' });
    const cfbTab = screen.getByRole('tab', { name: 'College Football' });

    expect(soccerTab).toBeInTheDocument();
    expect(cfbTab).toBeInTheDocument();
  });

  it('soccer tab is default active', () => {
    render(<App />);

    const soccerTab = screen.getByRole('tab', { name: 'Soccer / World Cup' });
    const cfbTab = screen.getByRole('tab', { name: 'College Football' });

    expect(soccerTab).toHaveAttribute('aria-selected', 'true');
    expect(soccerTab).toHaveClass('sport-tab--active');
    expect(cfbTab).toHaveAttribute('aria-selected', 'false');
    expect(cfbTab).not.toHaveClass('sport-tab--active');
  });

  it('clicking CFB tab shows CFBPredictionsView', async () => {
    const user = userEvent.setup();
    render(<App />);

    const cfbTab = screen.getByRole('tab', { name: 'College Football' });
    await user.click(cfbTab);

    // CFBPredictionsView should be rendered
    expect(screen.getByTestId('cfb-predictions-view')).toBeInTheDocument();

    // Soccer sub-navigation should NOT be rendered
    expect(screen.queryByRole('tablist', { name: 'Dashboard views' })).not.toBeInTheDocument();
  });

  it('soccer sub-navigation preserved when Soccer active', () => {
    render(<App />);

    // The app-tabs nav should be present with sub-navigation buttons
    const subNav = screen.getByRole('tablist', { name: 'Dashboard views' });
    expect(subNav).toBeInTheDocument();

    const groupStageTab = screen.getByRole('tab', { name: 'Group Stage' });
    const knockoutTab = screen.getByRole('tab', { name: 'Knockout Bracket' });
    const hedgeTab = screen.getByRole('tab', { name: 'Hedge Calculator' });
    const arbTab = screen.getByRole('tab', { name: 'Arb Scanner' });

    expect(groupStageTab).toBeInTheDocument();
    expect(knockoutTab).toBeInTheDocument();
    expect(hedgeTab).toBeInTheDocument();
    expect(arbTab).toBeInTheDocument();
  });

  it('active tab styling applied correctly', async () => {
    const user = userEvent.setup();
    render(<App />);

    const soccerTab = screen.getByRole('tab', { name: 'Soccer / World Cup' });
    const cfbTab = screen.getByRole('tab', { name: 'College Football' });

    // Initially soccer is active
    expect(soccerTab).toHaveClass('sport-tab--active');
    expect(cfbTab).not.toHaveClass('sport-tab--active');

    // Click CFB tab
    await user.click(cfbTab);

    // Now CFB should be active and soccer should not
    expect(cfbTab).toHaveClass('sport-tab--active');
    expect(soccerTab).not.toHaveClass('sport-tab--active');

    // Click soccer tab again
    await user.click(soccerTab);

    // Soccer should be active again
    expect(soccerTab).toHaveClass('sport-tab--active');
    expect(cfbTab).not.toHaveClass('sport-tab--active');
  });
});
