"""Bot health monitoring and market resolution detection."""

from __future__ import annotations

from datetime import datetime
from loguru import logger

from data.models import HealthStatus
from data.polymarket_client import PolymarketClient
from data.storage import Storage
from bot.position_tracker import PositionTracker


class BotMonitor:
    """Monitors bot health and detects resolved markets.

    Args:
        storage: Async SQLite storage layer.
        client: Async Polymarket CLOB client.
        position_tracker: Position tracker for auto-closing resolved positions.
    """

    def __init__(
        self,
        storage: Storage,
        client: PolymarketClient,
        position_tracker: PositionTracker | None = None,
    ) -> None:
        self.storage = storage
        self.client = client
        self.position_tracker = position_tracker

    async def health_check(self) -> HealthStatus:
        """Check bot health: API reachability, wallet balance, and open positions.

        Collects errors without raising so the caller always receives a
        :class:`~data.models.HealthStatus`, even in a degraded state.

        Returns:
            Current :class:`~data.models.HealthStatus` snapshot.
        """
        errors: list[str] = []
        api_reachable = False
        wallet_balance = 0.0

        # Verify API connectivity
        try:
            await self.client.get_markets()
            api_reachable = True
        except Exception as exc:
            errors.append(f"API unreachable: {exc}")

        # Fetch wallet balance
        try:
            balance_data = await self.client.get_balance()
            wallet_balance = float(balance_data.get("balance", 0))
        except Exception as exc:
            errors.append(f"Balance check failed: {exc}")

        positions = await self.storage.get_open_positions()

        return HealthStatus(
            api_reachable=api_reachable,
            wallet_balance=wallet_balance,
            open_positions=len(positions),
            last_scan_at=datetime.now().isoformat(),
            errors=errors,
        )

    async def performance_report(self, days: int = 7) -> str:
        """Generate an HTML-formatted performance summary for the given look-back window.

        Args:
            days: Number of past days to include in the daily P&L breakdown.

        Returns:
            HTML string suitable for sending via Telegram.
        """
        daily = await self.storage.get_daily_pnl(days=days)
        total_pnl = await self.storage.get_total_pnl()
        positions = await self.storage.get_open_positions()

        total_trades = sum(d.total_trades for d in daily)
        total_wins = sum(d.win_count for d in daily)
        win_rate = total_wins / total_trades if total_trades > 0 else 0.0

        lines = [
            f"<b>Performance Report ({days} days)</b>",
            f"Total P&L: <code>${total_pnl:+.2f}</code>",
            f"Trades: {total_trades} (Win rate: {win_rate:.1%})",
            f"Open positions: {len(positions)}",
        ]

        if daily:
            lines.append("\n<b>Recent Daily P&L:</b>")
            for d in daily[:7]:
                lines.append(
                    f"  {d.date}: <code>${d.realized_pnl:+.2f}</code>"
                    f" ({d.total_trades} trades)"
                )

        return "\n".join(lines)

    async def check_market_resolutions(self) -> list[dict]:
        """Detect resolved markets and auto-close positions.

        Queries the Polymarket API for each open position's market. When a
        market is resolved, the position is automatically closed:
        - YES wins: exit_price = 1.0 for buy_yes, 0.0 for buy_no
        - NO wins:  exit_price = 0.0 for buy_yes, 1.0 for buy_no

        Returns:
            List of dicts with keys ``"position"``, ``"market"``,
            ``"resolution"``, and ``"trade"`` (if auto-closed).
        """
        positions = await self.storage.get_open_positions()
        resolved: list[dict] = []

        for pos in positions:
            try:
                market = await self.client.get_market(pos.condition_id)

                # Only close when market has an actual outcome.
                # "closed" just means trading stopped — NOT that it resolved.
                outcome = market.get("outcome") or ""
                if not outcome or outcome in ("unknown", "none", "None"):
                    continue
                logger.info(
                    f"Market resolved: {pos.condition_id[:16]}... -> {outcome}"
                )

                result = {
                    "position": pos,
                    "market": market,
                    "resolution": outcome,
                }

                # Auto-close if position tracker is available
                if self.position_tracker:
                    # Binary market: winner pays $1, loser pays $0
                    if outcome.lower() in ("yes", "true", "1"):
                        exit_price = 1.0 if pos.side == "buy_yes" else 0.0
                    elif outcome.lower() in ("no", "false", "0"):
                        exit_price = 0.0 if pos.side == "buy_yes" else 1.0
                    else:
                        exit_price = pos.current_price  # Unknown resolution

                    trade = await self.position_tracker.close_position(
                        pos.id, exit_price
                    )
                    result["trade"] = trade
                    logger.info(
                        f"Auto-closed position {pos.id}: "
                        f"P&L=${trade.pnl:+.2f}"
                    )

                resolved.append(result)

            except Exception as exc:
                logger.error(
                    f"Resolution check failed for {pos.condition_id[:16]}...: {exc}"
                )

        return resolved
