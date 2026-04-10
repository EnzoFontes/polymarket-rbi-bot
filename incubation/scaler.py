"""Performance-based position size scaling for the incubation phase."""

from __future__ import annotations

from loguru import logger

from config.settings import RiskConfig
from data.storage import Storage


class PositionScaler:
    """Scale position sizes based on track record and win-rate calibration.

    During early incubation the bot runs at half Kelly to limit exposure while
    the edge is being validated. Scaling increases as trade count and win rate
    cross defined thresholds.

    Args:
        config: Risk configuration containing the baseline Kelly fraction.
        storage: Async SQLite storage layer for reading historical P&L.
    """

    def __init__(self, config: RiskConfig, storage: Storage) -> None:
        self.config = config
        self.storage = storage

    async def get_scaling_factor(self) -> float:
        """Return a position-size multiplier based on recent performance.

        Scaling tiers:
        - ``< 50`` trades: ``0.5x`` (probationary — insufficient sample)
        - ``50–199`` trades with win rate ``> 0.50``: ``1.0x`` (standard)
        - ``50–199`` trades with win rate ``≤ 0.50``: ``0.75x`` (reduced)
        - ``≥ 200`` trades with win rate ``> 0.55``: ``1.5x`` (full scale)

        Returns:
            Scaling multiplier to apply to the base position size.
        """
        daily = await self.storage.get_daily_pnl(days=90)
        total_trades = sum(d.total_trades for d in daily)

        if total_trades < 50:
            logger.info(f"Probationary scaling (0.5x): {total_trades} trades")
            return 0.5

        total_wins = sum(d.win_count for d in daily)
        win_rate = total_wins / total_trades if total_trades > 0 else 0.0

        if total_trades >= 200 and win_rate > 0.55:
            logger.info(
                f"Full scaling (1.5x): {total_trades} trades, {win_rate:.1%} win rate"
            )
            return 1.5

        if win_rate > 0.50:
            logger.info(
                f"Standard scaling (1.0x): {total_trades} trades,"
                f" {win_rate:.1%} win rate"
            )
            return 1.0

        logger.info(
            f"Reduced scaling (0.75x): {total_trades} trades,"
            f" {win_rate:.1%} win rate"
        )
        return 0.75

    async def should_increase_kelly(self) -> tuple[bool, float]:
        """Recommend whether to increase the Kelly fraction based on performance.

        Only recommends an increase after a statistically meaningful sample
        (``≥ 200`` trades) with a strong win rate (``> 60%``). The recommended
        new fraction is capped at half Kelly (``0.50``) regardless of input.

        Returns:
            Tuple of ``(should_increase, recommended_kelly_fraction)``. When
            ``should_increase`` is ``False`` the current configured fraction is
            returned unchanged.
        """
        daily = await self.storage.get_daily_pnl(days=90)
        total_trades = sum(d.total_trades for d in daily)

        if total_trades < 100:
            return False, self.config.kelly_fraction

        total_wins = sum(d.win_count for d in daily)
        win_rate = total_wins / total_trades if total_trades > 0 else 0.0

        if win_rate > 0.60 and total_trades >= 200:
            new_kelly = min(self.config.kelly_fraction * 1.5, 0.50)
            return True, new_kelly

        return False, self.config.kelly_fraction
