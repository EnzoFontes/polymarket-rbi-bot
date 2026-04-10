"""Tests for the backtest engine and standalone metric functions."""

from __future__ import annotations

import random

import pytest

from backtesting.engine import PredictionMarketBacktester
from backtesting.metrics import (
    brier_score,
    log_loss,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    win_rate,
)
from data.models import BacktestEntry


# ---------------------------------------------------------------------------
# PredictionMarketBacktester.run()
# ---------------------------------------------------------------------------


class TestBacktestEngine:
    """Simulation correctness for various predictor quality profiles."""

    def test_perfect_predictor_grows_bankroll(self) -> None:
        """A predictor with consistent high-confidence correct calls must profit."""
        entries = [
            BacktestEntry(estimated_prob=0.90, market_price=0.50, resolved_yes=True),
            BacktestEntry(estimated_prob=0.10, market_price=0.50, resolved_yes=False),
            BacktestEntry(estimated_prob=0.85, market_price=0.50, resolved_yes=True),
            BacktestEntry(estimated_prob=0.15, market_price=0.50, resolved_yes=False),
        ] * 5  # 20 entries
        engine = PredictionMarketBacktester(initial_bankroll=1000.0)
        result = engine.run(entries)
        assert result.final_bankroll > result.initial_bankroll
        assert result.win_rate > 0.80

    def test_random_predictor_places_no_trades(self) -> None:
        """50/50 probabilities matching market price -> EV=0 -> all skipped."""
        entries = [
            BacktestEntry(estimated_prob=0.50, market_price=0.50, resolved_yes=True),
            BacktestEntry(estimated_prob=0.50, market_price=0.50, resolved_yes=False),
        ] * 10
        engine = PredictionMarketBacktester()
        result = engine.run(entries)
        assert result.total_trades == 0

    def test_overconfident_predictor_does_trade(self) -> None:
        """Always predicting 0.95 on a 0.50 market triggers trades (high apparent EV)."""
        random.seed(42)
        entries = [
            BacktestEntry(
                estimated_prob=0.95,
                market_price=0.50,
                resolved_yes=random.random() > 0.5,
            )
            for _ in range(50)
        ]
        engine = PredictionMarketBacktester()
        result = engine.run(entries)
        assert result.total_trades > 0

    def test_empty_entries_returns_initial_bankroll(self) -> None:
        """No data in, no trades out; bankroll unchanged."""
        engine = PredictionMarketBacktester(initial_bankroll=500.0)
        result = engine.run([])
        assert result.total_trades == 0
        assert result.final_bankroll == pytest.approx(500.0)

    def test_bankroll_never_goes_negative(self) -> None:
        """Even catastrophic repeated losses must not drive bankroll below zero."""
        entries = [
            BacktestEntry(
                estimated_prob=0.95,
                market_price=0.10,
                resolved_yes=False,
            )
        ] * 50
        engine = PredictionMarketBacktester(initial_bankroll=100.0)
        result = engine.run(entries)
        assert result.final_bankroll >= 0.0

    def test_equity_curve_starts_at_initial_bankroll(self) -> None:
        """The first element of the equity curve must equal initial_bankroll."""
        entries = [
            BacktestEntry(estimated_prob=0.80, market_price=0.50, resolved_yes=True)
        ] * 3
        engine = PredictionMarketBacktester(initial_bankroll=1000.0)
        result = engine.run(entries)
        assert result.equity_curve[0] == pytest.approx(1000.0)

    def test_result_tracks_all_trade_fields(self) -> None:
        """Each trade dict must contain the required bookkeeping keys."""
        entries = [
            BacktestEntry(
                estimated_prob=0.80, market_price=0.50, resolved_yes=True
            )
        ]
        engine = PredictionMarketBacktester()
        result = engine.run(entries)
        required_keys = {"side", "bet", "cost", "shares", "won", "pnl", "bankroll_after"}
        for key in required_keys:
            assert key in result.trades[0], f"Missing key: {key}"

    def test_win_rate_reflects_actual_wins(self) -> None:
        """Win rate on three identical winning trades must be 1.0."""
        entries = [
            BacktestEntry(estimated_prob=0.90, market_price=0.50, resolved_yes=True)
        ] * 3
        engine = PredictionMarketBacktester()
        result = engine.run(entries)
        assert result.win_rate == pytest.approx(1.0)

    def test_custom_kelly_and_ev_params(self) -> None:
        """Custom ev_threshold=0.30 skips trades that default params would take."""
        entries = [
            BacktestEntry(estimated_prob=0.60, market_price=0.50, resolved_yes=True)
        ] * 10
        engine_strict = PredictionMarketBacktester(ev_threshold=0.30)
        result = engine_strict.run(entries)
        # EV = 0.10 < 0.30 -> all skipped
        assert result.total_trades == 0


# ---------------------------------------------------------------------------
# Standalone metric functions
# ---------------------------------------------------------------------------


class TestMetrics:
    """Unit tests for metrics.py standalone functions."""

    # --- brier_score ---

    def test_brier_score_perfect_predictions(self) -> None:
        """Correct certainty predictions score 0 (no error)."""
        preds = [(1.0, True), (0.0, False)]
        assert brier_score(preds) == pytest.approx(0.0)

    def test_brier_score_worst_predictions(self) -> None:
        """Maximally wrong predictions score 1.0."""
        preds = [(0.0, True), (1.0, False)]
        assert brier_score(preds) == pytest.approx(1.0)

    def test_brier_score_uniform_uncertainty(self) -> None:
        """50/50 predictions give MSE of 0.25 regardless of outcome."""
        preds = [(0.5, True), (0.5, False)]
        assert brier_score(preds) == pytest.approx(0.25)

    def test_brier_score_empty_returns_zero(self) -> None:
        assert brier_score([]) == 0.0

    # --- win_rate ---

    def test_win_rate_all_winners(self) -> None:
        trades = [{"pnl": 10}, {"pnl": 20}, {"pnl": 5}]
        assert win_rate(trades) == pytest.approx(1.0)

    def test_win_rate_all_losers(self) -> None:
        trades = [{"pnl": -10}, {"pnl": -20}]
        assert win_rate(trades) == pytest.approx(0.0)

    def test_win_rate_mixed(self) -> None:
        trades = [{"pnl": 10}, {"pnl": -5}, {"pnl": 20}, {"pnl": -3}]
        assert win_rate(trades) == pytest.approx(0.5)

    def test_win_rate_empty_returns_zero(self) -> None:
        assert win_rate([]) == 0.0

    # --- profit_factor ---

    def test_profit_factor_two_to_one(self) -> None:
        """Gross profit 100, gross loss 50 -> factor of 2.0."""
        trades = [{"pnl": 100}, {"pnl": -50}]
        assert profit_factor(trades) == pytest.approx(2.0)

    def test_profit_factor_no_losses_is_inf(self) -> None:
        trades = [{"pnl": 50}, {"pnl": 30}]
        assert profit_factor(trades) == float("inf")

    def test_profit_factor_no_wins_is_zero(self) -> None:
        trades = [{"pnl": -50}, {"pnl": -30}]
        assert profit_factor(trades) == pytest.approx(0.0)

    # --- max_drawdown ---

    def test_max_drawdown_standard_case(self) -> None:
        """Peak 110, trough 80 -> drawdown = 30/110."""
        curve = [100, 110, 90, 95, 80]
        dd = max_drawdown(curve)
        assert dd == pytest.approx(30 / 110, rel=0.01)

    def test_max_drawdown_monotone_growth_is_zero(self) -> None:
        """Strictly rising curve has no drawdown."""
        curve = [100, 105, 110, 120]
        assert max_drawdown(curve) == pytest.approx(0.0)

    def test_max_drawdown_empty_returns_zero(self) -> None:
        assert max_drawdown([]) == 0.0

    def test_max_drawdown_single_element(self) -> None:
        assert max_drawdown([1000.0]) == pytest.approx(0.0)

    def test_max_drawdown_full_loss(self) -> None:
        """Curve drops to zero -> max drawdown = 1.0."""
        curve = [100, 50, 0]
        assert max_drawdown(curve) == pytest.approx(1.0)

    # --- sharpe_ratio ---

    def test_sharpe_ratio_positive_for_consistent_gains(self) -> None:
        """Uniform positive returns -> positive Sharpe."""
        returns = [0.01] * 100
        # std=0 -> returns 0.0 (zero-volatility guard)
        # Use slightly varying returns instead
        import numpy as np

        rng = np.random.default_rng(0)
        returns = list(rng.normal(0.01, 0.001, 100))
        sr = sharpe_ratio(returns)
        assert sr > 0

    def test_sharpe_ratio_fewer_than_two_returns_zero(self) -> None:
        assert sharpe_ratio([]) == 0.0
        assert sharpe_ratio([0.05]) == 0.0

    def test_sharpe_ratio_zero_variance_returns_zero(self) -> None:
        """Identical returns have zero std dev -> guard returns 0."""
        assert sharpe_ratio([0.01, 0.01, 0.01]) == 0.0

    # --- log_loss ---

    def test_log_loss_near_perfect_predictions(self) -> None:
        """Very confident and correct predictions -> very low log loss."""
        preds = [(0.99, True), (0.01, False)]
        ll = log_loss(preds)
        assert ll < 0.1

    def test_log_loss_worst_case(self) -> None:
        """Maximally wrong predictions give high log loss."""
        preds = [(0.01, True), (0.99, False)]
        ll = log_loss(preds)
        assert ll > 4.0

    def test_log_loss_empty_returns_zero(self) -> None:
        assert log_loss([]) == 0.0

    def test_log_loss_uniform_50_50(self) -> None:
        """50/50 predictions give log_loss = ln(2) ≈ 0.693."""
        import math

        preds = [(0.5, True), (0.5, False)]
        ll = log_loss(preds)
        assert ll == pytest.approx(math.log(2), rel=0.01)
