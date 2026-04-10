"""Tracks open positions, updates mark prices, and computes P&L with log returns."""

from __future__ import annotations

import math
from datetime import date, datetime

from loguru import logger

from data.models import DailyPnL, PortfolioSummary, Position, Trade
from data.polymarket_client import PolymarketClient
from data.storage import Storage


class PositionTracker:
    """Tracks open positions, updates prices, and computes P&L.

    Args:
        storage: Async SQLite storage layer.
        client: Async Polymarket CLOB client for live price feeds.
    """

    def __init__(self, storage: Storage, client: PolymarketClient) -> None:
        self.storage = storage
        self.client = client

    # ------------------------------------------------------------------
    # Open / close positions
    # ------------------------------------------------------------------

    async def open_position(
        self,
        condition_id: str,
        token_id: str,
        side: str,
        entry_price: float,
        size: float,
        is_paper: bool = True,
    ) -> Position:
        """Record a new open position in the database.

        Args:
            condition_id: Market condition identifier.
            token_id: CLOB token ID being held.
            side: ``"buy_yes"`` or ``"buy_no"``.
            entry_price: Fill price per share (0–1).
            size: Number of shares purchased.
            is_paper: ``True`` for paper trading simulation.

        Returns:
            The persisted :class:`~data.models.Position` with its database ID.
        """
        position = Position(
            id=0,  # Overridden by DB auto-increment
            condition_id=condition_id,
            token_id=token_id,
            side=side,
            entry_price=entry_price,
            size=size,
            current_price=entry_price,
            unrealized_pnl=0.0,
            is_open=True,
            is_paper=is_paper,
        )
        position_id = await self.storage.save_position(position)

        # Recalculate bankroll atomically from ground truth
        cost = entry_price * size
        await self._recalculate_bankroll()

        logger.info(
            f"Opened position {position_id}: {side} {size:.4f} shares of "
            f"{condition_id[:16]}... @ ${entry_price:.4f} (cost=${cost:.2f})"
        )
        return Position(
            id=position_id,
            condition_id=condition_id,
            token_id=token_id,
            side=side,
            entry_price=entry_price,
            size=size,
            current_price=entry_price,
            unrealized_pnl=0.0,
            is_open=True,
            is_paper=is_paper,
        )

    async def close_position(self, position_id: int, exit_price: float) -> Trade:
        """Close a position and compute realized P&L with log return.

        Writes a :class:`~data.models.Trade` record to storage and marks the
        position as closed.

        Args:
            position_id: Database row ID of the position to close.
            exit_price: Fill price at close (0–1).

        Returns:
            The completed :class:`~data.models.Trade` record.

        Raises:
            ValueError: If the position does not exist or is already closed.
        """
        positions = await self.storage.get_open_positions()
        pos = next((p for p in positions if p.id == position_id), None)
        if not pos:
            raise ValueError(
                f"Position {position_id} not found or already closed"
            )

        pnl = (exit_price - pos.entry_price) * pos.size
        log_ret = (
            math.log(exit_price / pos.entry_price)
            if pos.entry_price > 0.0 and exit_price > 0.0
            else 0.0
        )
        now = datetime.now().isoformat()

        await self.storage.close_position(position_id, exit_price, pnl, now)

        trade = Trade(
            id=0,
            condition_id=pos.condition_id,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            size=pos.size,
            side=pos.side,
            pnl=pnl,
            log_return=log_ret,
            is_paper=pos.is_paper,
            opened_at=pos.opened_at,
            closed_at=now,
        )
        await self.storage.save_trade(trade)

        # Recalculate bankroll atomically from ground truth
        await self._recalculate_bankroll()

        logger.info(
            f"Closed position {position_id}: P&L=${pnl:.2f}, "
            f"log_return={log_ret:.4f}, bankroll=${new_bankroll:.2f}"
        )
        return trade

    # ------------------------------------------------------------------
    # Bankroll (atomic recalculation)
    # ------------------------------------------------------------------

    async def _recalculate_bankroll(self) -> float:
        """Recalculate bankroll from ground truth: initial - open costs + realized P&L.

        This prevents drift from concurrent updates or crashes mid-transaction.
        """
        from config.settings import Settings
        initial = Settings().bot.initial_bankroll

        # Sum all realized P&L from closed trades
        all_trades = await self.storage.get_trades(limit=10000)
        total_realized = sum(t.pnl for t in all_trades)

        # Sum cost of all open positions
        open_positions = await self.storage.get_open_positions()
        open_cost = sum(p.entry_price * p.size for p in open_positions)

        bankroll = initial + total_realized - open_cost

        # Daily stats
        today_str = date.today().isoformat()
        today_trades = [t for t in all_trades if t.closed_at.startswith(today_str)]
        wins = sum(1 for t in today_trades if t.pnl > 0)
        realized_today = sum(t.pnl for t in today_trades)

        await self.storage.update_daily_pnl(DailyPnL(
            date=today_str,
            realized_pnl=realized_today,
            unrealized_pnl=sum(p.unrealized_pnl for p in open_positions),
            total_trades=len(today_trades),
            win_count=wins,
            bankroll=bankroll,
        ))
        return bankroll

    # ------------------------------------------------------------------
    # Price updates
    # ------------------------------------------------------------------

    async def update_prices(self) -> list[Position]:
        """Update current prices and unrealized P&L for all open positions.

        Fetches the midpoint price from the CLOB for each open position.
        Falls back to the last known price on any API failure so the method
        never raises.

        Returns:
            List of :class:`~data.models.Position` instances with refreshed
            ``current_price`` and ``unrealized_pnl`` fields.
        """
        positions = await self.storage.get_open_positions()
        updated: list[Position] = []

        for pos in positions:
            try:
                midpoint_data = await self.client.get_midpoint(pos.token_id)
                current_price = float(midpoint_data.get("mid", pos.current_price))
            except Exception as exc:
                logger.debug(
                    f"Price fetch failed for {pos.token_id[:16]}...: {exc}"
                )
                current_price = pos.current_price

            # P&L per share = current_price - entry_price
            unrealized_pnl = (current_price - pos.entry_price) * pos.size

            await self.storage.update_position_price(
                pos.id, current_price, unrealized_pnl
            )
            updated.append(
                Position(
                    id=pos.id,
                    condition_id=pos.condition_id,
                    token_id=pos.token_id,
                    side=pos.side,
                    entry_price=pos.entry_price,
                    size=pos.size,
                    current_price=current_price,
                    unrealized_pnl=unrealized_pnl,
                    is_open=pos.is_open,
                    is_paper=pos.is_paper,
                    opened_at=pos.opened_at,
                )
            )

        return updated

    # ------------------------------------------------------------------
    # Portfolio summary
    # ------------------------------------------------------------------

    async def get_portfolio_summary(self) -> PortfolioSummary:
        """Generate a current portfolio state snapshot.

        Aggregates open positions, bankroll, total PnL, and daily PnL into
        a :class:`~data.models.PortfolioSummary`.

        Returns:
            :class:`~data.models.PortfolioSummary` reflecting the current state.
        """
        positions = await self.storage.get_open_positions()
        bankroll = await self.storage.get_bankroll()
        daily = await self.storage.get_daily_pnl(days=1)

        positions_value = sum(p.current_price * p.size for p in positions)
        unrealized = sum(p.unrealized_pnl for p in positions)
        cash_deployed = sum(p.entry_price * p.size for p in positions)

        realized_today = daily[0].realized_pnl if daily else 0.0
        total_trades = daily[0].total_trades if daily else 0
        wins = daily[0].win_count if daily else 0
        win_rate = wins / total_trades if total_trades > 0 else 0.0

        return PortfolioSummary(
            total_value=bankroll + unrealized,
            cash=bankroll - cash_deployed,
            positions_value=positions_value,
            unrealized_pnl=unrealized,
            realized_pnl_today=realized_today,
            open_positions=len(positions),
            total_trades=total_trades,
            win_rate=win_rate,
        )
