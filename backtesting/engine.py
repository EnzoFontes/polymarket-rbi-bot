"""Prediction market backtester that simulates sequential betting with Kelly sizing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from loguru import logger

from data.models import BacktestEntry, BacktestResult


class PredictionMarketBacktester:
    """Backtests AI probability predictions against historical market resolutions.

    Args:
        initial_bankroll: Starting cash for the simulation.
        kelly_fraction: Fraction of full Kelly to bet (e.g. 0.25 = quarter Kelly).
        ev_threshold: Minimum expected value required to place a bet.
        max_position_pct: Maximum single position as a fraction of bankroll.
    """

    def __init__(
        self,
        initial_bankroll: float = 1000.0,
        kelly_fraction: float = 0.25,
        ev_threshold: float = 0.05,
        max_position_pct: float = 0.10,
    ) -> None:
        self.initial_bankroll = initial_bankroll
        self.kelly_fraction = kelly_fraction
        self.ev_threshold = ev_threshold
        self.max_position_pct = max_position_pct

    def _determine_side(self, estimated_prob: float, market_price: float) -> str:
        """Return trading side based on edge vs threshold.

        Args:
            estimated_prob: AI-estimated YES probability.
            market_price: Current market-implied YES probability.

        Returns:
            One of ``"buy_yes"``, ``"buy_no"``, or ``"skip"``.
        """
        ev_yes = estimated_prob - market_price
        ev_no = (1 - estimated_prob) - (1 - market_price)
        if ev_yes >= self.ev_threshold:
            return "buy_yes"
        elif ev_no >= self.ev_threshold:
            return "buy_no"
        return "skip"

    def _kelly_size(
        self,
        estimated_prob: float,
        market_price: float,
        side: str,
        bankroll: float,
    ) -> float:
        """Compute fractional Kelly bet size in dollars.

        Args:
            estimated_prob: AI-estimated YES probability.
            market_price: Current market-implied YES probability.
            side: ``"buy_yes"`` or ``"buy_no"``.
            bankroll: Current bankroll to size against.

        Returns:
            Dollar amount to bet, capped at ``max_position_pct * bankroll``.
        """
        if side == "buy_yes":
            p, c = estimated_prob, market_price
        elif side == "buy_no":
            p, c = 1 - estimated_prob, 1 - market_price
        else:
            return 0.0
        if c <= 0 or c >= 1:
            return 0.0
        kelly_raw = (p - c) / (1 - c)
        if kelly_raw <= 0:
            return 0.0
        kelly_q = kelly_raw * self.kelly_fraction
        max_bet = bankroll * self.max_position_pct
        return min(kelly_q * bankroll, max_bet)

    def run(self, entries: list[BacktestEntry]) -> BacktestResult:
        """Simulate sequential betting on historical market resolutions.

        Each entry must supply ``estimated_prob``, ``market_price``, and
        ``resolved_yes``. The simulation processes entries in order, updating
        the bankroll after each resolved bet.

        Args:
            entries: Ordered list of historical prediction entries to replay.

        Returns:
            Aggregated :class:`~data.models.BacktestResult` with equity curve
            and per-trade detail dicts.
        """
        bankroll = self.initial_bankroll
        equity_curve: list[float] = [bankroll]
        trades: list[dict] = []

        for entry in entries:
            side = self._determine_side(entry.estimated_prob, entry.market_price)
            if side == "skip":
                equity_curve.append(bankroll)
                continue

            bet = self._kelly_size(
                entry.estimated_prob, entry.market_price, side, bankroll
            )
            if bet < 1.0:
                equity_curve.append(bankroll)
                continue

            # Determine outcome
            if side == "buy_yes":
                cost_per_share = entry.market_price
                won = entry.resolved_yes
            else:  # buy_no
                cost_per_share = 1 - entry.market_price
                won = not entry.resolved_yes

            shares = bet / cost_per_share if cost_per_share > 0 else 0.0

            if won:
                # Each share pays $1 at resolution; profit = (1 - cost) * shares
                pnl = (1.0 - cost_per_share) * shares
            else:
                # Lose the entire bet amount
                pnl = -bet

            prev_bankroll = bankroll
            bankroll += pnl
            equity_curve.append(bankroll)

            log_ret = (
                math.log(bankroll / prev_bankroll)
                if bankroll > 0 and prev_bankroll > 0
                else 0.0
            )

            trades.append(
                {
                    "condition_id": entry.condition_id,
                    "side": side,
                    "bet": bet,
                    "cost": cost_per_share,
                    "shares": shares,
                    "won": won,
                    "pnl": pnl,
                    "log_return": log_ret,
                    "bankroll_after": bankroll,
                }
            )

            if bankroll <= 0:
                logger.warning("Bankroll depleted during backtest")
                break

        total = len(trades)
        wins = sum(1 for t in trades if t["won"])

        return BacktestResult(
            initial_bankroll=self.initial_bankroll,
            final_bankroll=bankroll,
            total_trades=total,
            win_rate=wins / total if total > 0 else 0.0,
            profit_factor=self._profit_factor(trades),
            sharpe_ratio=self._sharpe(equity_curve),
            max_drawdown=self._max_drawdown(equity_curve),
            equity_curve=equity_curve,
            trades=trades,
        )

    @staticmethod
    def _profit_factor(trades: list[dict]) -> float:
        """Compute gross profit / gross loss ratio.

        Args:
            trades: List of per-trade detail dicts containing ``"pnl"`` keys.

        Returns:
            Profit factor; ``inf`` if there are no losing trades.
        """
        gross_profit = sum(t["pnl"] for t in trades if t["pnl"] > 0)
        gross_loss = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
        return gross_profit / gross_loss if gross_loss > 0 else float("inf")

    @staticmethod
    def _sharpe(equity_curve: list[float], periods: int = 365) -> float:
        """Annualised Sharpe ratio from an equity curve.

        Args:
            equity_curve: Bankroll value at each step including the initial value.
            periods: Annualisation factor (365 for daily frequency).

        Returns:
            Annualised Sharpe ratio; 0.0 if insufficient data or zero std dev.
        """
        if len(equity_curve) < 2:
            return 0.0
        import numpy as np

        returns = [
            equity_curve[i] / equity_curve[i - 1] - 1
            for i in range(1, len(equity_curve))
            if equity_curve[i - 1] > 0
        ]
        if not returns:
            return 0.0
        arr = np.array(returns)
        mean_r = float(np.mean(arr))
        std_r = float(np.std(arr))
        if std_r == 0:
            return 0.0
        return float(mean_r / std_r * math.sqrt(periods))

    @staticmethod
    def _max_drawdown(equity_curve: list[float]) -> float:
        """Maximum peak-to-trough drawdown as a fraction.

        Args:
            equity_curve: Bankroll value at each step.

        Returns:
            Maximum drawdown fraction in [0, 1].
        """
        peak = equity_curve[0]
        max_dd = 0.0
        for value in equity_curve:
            if value > peak:
                peak = value
            dd = (peak - value) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
        return max_dd
