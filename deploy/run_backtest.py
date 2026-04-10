"""CLI entry point for running backtests against historical prediction data.

Usage::

    python -m deploy.run_backtest <entries.json>           # single default run
    python -m deploy.run_backtest <entries.json> --sweep   # full parameter sweep

The JSON file must contain a list of objects with the following keys:

    [
        {
            "estimated_prob": 0.70,
            "market_price": 0.50,
            "resolved_yes": true,
            "condition_id": "0xabc...",   // optional
            "timestamp": "2024-01-01"     // optional
        },
        ...
    ]
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from loguru import logger

from data.models import BacktestEntry
from backtesting.engine import PredictionMarketBacktester
from backtesting.runner import BacktestRunner, BacktestConfig


def load_entries_from_json(path: str) -> list[BacktestEntry]:
    """Deserialise a JSON file into a list of :class:`~data.models.BacktestEntry`.

    Args:
        path: Path to the JSON file on disk.

    Returns:
        Ordered list of :class:`~data.models.BacktestEntry` instances ready for
        replay by the backtesting engine.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If the file content is not valid JSON.
        KeyError: If a required field (``estimated_prob``, ``market_price``,
            ``resolved_yes``) is missing from an entry.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        BacktestEntry(
            estimated_prob=e["estimated_prob"],
            market_price=e["market_price"],
            resolved_yes=e["resolved_yes"],
            condition_id=e.get("condition_id", ""),
            timestamp=e.get("timestamp", ""),
        )
        for e in raw
    ]


async def main() -> None:
    """Parse CLI arguments and run the requested backtest mode."""
    if len(sys.argv) < 2:
        print("Usage: python -m deploy.run_backtest <entries.json> [--sweep]")
        print(
            "\nentries.json format: "
            '[{"estimated_prob": 0.7, "market_price": 0.5, "resolved_yes": true}, ...]'
        )
        return

    entries = load_entries_from_json(sys.argv[1])
    logger.info(f"Loaded {len(entries)} backtest entries")

    if "--sweep" in sys.argv:
        # Run all parameter combinations in parallel and rank by final bankroll
        runner = BacktestRunner(entries)
        configs = runner.default_configs()
        results = await runner.run_parallel(configs)

        print("\n=== Parameter Sweep Results ===")
        sorted_results = sorted(
            results.items(), key=lambda x: x[1].final_bankroll, reverse=True
        )
        for name, result in sorted_results:
            print(
                f"{name}: "
                f"Final=${result.final_bankroll:.2f} "
                f"Win={result.win_rate:.1%} "
                f"Sharpe={result.sharpe_ratio:.2f} "
                f"MaxDD={result.max_drawdown:.1%}"
            )
    else:
        # Single run with default parameters
        engine = PredictionMarketBacktester()
        result = engine.run(entries)

        print("\n=== Backtest Results ===")
        print(f"Initial: ${result.initial_bankroll:.2f}")
        print(f"Final:   ${result.final_bankroll:.2f}")
        print(f"Return:  {(result.final_bankroll / result.initial_bankroll - 1):.1%}")
        print(f"Trades:  {result.total_trades}")
        print(f"Win Rate:      {result.win_rate:.1%}")
        print(f"Profit Factor: {result.profit_factor:.2f}")
        print(f"Sharpe Ratio:  {result.sharpe_ratio:.2f}")
        print(f"Max Drawdown:  {result.max_drawdown:.1%}")


if __name__ == "__main__":
    asyncio.run(main())
