"""Parallel backtest runner for testing multiple parameter combinations."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from loguru import logger

from data.models import BacktestEntry, BacktestResult
from backtesting.engine import PredictionMarketBacktester


@dataclass
class BacktestConfig:
    """Configuration for a single backtest run.

    Attributes:
        name: Human-readable label used as the result dict key.
        initial_bankroll: Starting cash for the simulation.
        kelly_fraction: Fraction of full Kelly to bet.
        ev_threshold: Minimum expected value required to place a bet.
        max_position_pct: Maximum single position as a fraction of bankroll.
    """

    name: str
    initial_bankroll: float = 1000.0
    kelly_fraction: float = 0.25
    ev_threshold: float = 0.05
    max_position_pct: float = 0.10


class BacktestRunner:
    """Runs multiple backtests with different parameter configurations.

    Args:
        entries: Historical prediction entries shared across all runs.
    """

    def __init__(self, entries: list[BacktestEntry]) -> None:
        self.entries = entries

    def run_single(self, config: BacktestConfig) -> BacktestResult:
        """Run a single backtest with the given config.

        Args:
            config: Parameter set for this run.

        Returns:
            Aggregated :class:`~data.models.BacktestResult`.
        """
        engine = PredictionMarketBacktester(
            initial_bankroll=config.initial_bankroll,
            kelly_fraction=config.kelly_fraction,
            ev_threshold=config.ev_threshold,
            max_position_pct=config.max_position_pct,
        )
        return engine.run(self.entries)

    async def run_parallel(
        self, configs: list[BacktestConfig]
    ) -> dict[str, BacktestResult]:
        """Run multiple backtests concurrently using ``asyncio.to_thread``.

        CPU-bound work is dispatched to a thread pool so the event loop stays
        responsive. Results are gathered in completion order internally, then
        returned as a name-keyed dict.

        Args:
            configs: List of parameter configurations to evaluate.

        Returns:
            Dict mapping each config's ``name`` to its :class:`~data.models.BacktestResult`.
        """

        async def _run(cfg: BacktestConfig) -> tuple[str, BacktestResult]:
            result = await asyncio.to_thread(self.run_single, cfg)
            return cfg.name, result

        tasks = [_run(cfg) for cfg in configs]
        results_list: list[tuple[str, BacktestResult]] = await asyncio.gather(*tasks)

        results: dict[str, BacktestResult] = {}
        for name, result in results_list:
            results[name] = result
            logger.info(
                f"Backtest '{name}': {result.total_trades} trades, "
                f"Win rate={result.win_rate:.1%}, "
                f"Final=${result.final_bankroll:.2f}, "
                f"Sharpe={result.sharpe_ratio:.2f}, "
                f"MaxDD={result.max_drawdown:.1%}"
            )

        return results

    @staticmethod
    def default_configs() -> list[BacktestConfig]:
        """Generate a default parameter sweep over Kelly fractions and EV thresholds.

        Produces 12 configs: 3 Kelly values × 4 EV thresholds.

        Returns:
            List of :class:`BacktestConfig` covering a typical hyperparameter grid.
        """
        configs: list[BacktestConfig] = []
        for kelly in [0.125, 0.25, 0.375]:
            for ev in [0.03, 0.05, 0.07, 0.10]:
                configs.append(
                    BacktestConfig(
                        name=f"kelly_{kelly}_ev_{ev}",
                        kelly_fraction=kelly,
                        ev_threshold=ev,
                    )
                )
        return configs
