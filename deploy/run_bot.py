"""Main entry point for the Polymarket RBI trading bot.

Initialises all components and launches concurrent asyncio tasks for:
- Market scanning and trade execution
- Order fill checking
- Position price updates
- Market resolution detection
- Telegram command interface
"""

from __future__ import annotations

import asyncio
import signal

from loguru import logger

from config.settings import Settings
from data.polymarket_client import PolymarketClient
from data.storage import Storage
from strategies.ai_strategy import AIAnalyzer
from bot.risk_manager import RiskManager
from bot.order_manager import OrderManager
from bot.position_tracker import PositionTracker
from bot.trader import Trader
from bot.telegram_bot import TelegramControl
from incubation.monitor import BotMonitor
from incubation.logger import setup_logging


async def scanner_loop(trader: Trader, interval: int) -> None:
    """Periodically run a full scan -> analyse -> size -> execute cycle.

    Args:
        trader: Main trading orchestrator.
        interval: Sleep duration in seconds between cycles.
    """
    while True:
        try:
            results = await trader.run_scan_cycle()
            logger.info(f"Scan complete: {len(results)} trades placed")
        except Exception as exc:
            logger.error(f"Scan cycle error: {exc}")
        await asyncio.sleep(interval)


async def fill_checker_loop(
    order_mgr: OrderManager,
    tracker: PositionTracker,
    interval: int = 30,
) -> None:
    """Periodically poll for GTC order fills and open matching positions.

    Args:
        order_mgr: GTC order lifecycle manager.
        tracker: Open position tracker and P&L calculator.
        interval: Sleep duration in seconds between fill checks.
    """
    while True:
        try:
            filled = await order_mgr.check_fills()
            for order in filled:
                await tracker.open_position(
                    condition_id=order.condition_id,
                    token_id=order.token_id,
                    side=order.side,
                    entry_price=order.price,
                    size=order.size,
                    is_paper=order.is_paper,
                )
        except Exception as exc:
            logger.error(f"Fill checker error: {exc}")
        await asyncio.sleep(interval)


async def price_updater_loop(tracker: PositionTracker, interval: int = 60) -> None:
    """Periodically refresh mark prices on all open positions.

    Args:
        tracker: Open position tracker.
        interval: Sleep duration in seconds between updates.
    """
    while True:
        try:
            await tracker.update_prices()
        except Exception as exc:
            logger.error(f"Price update error: {exc}")
        await asyncio.sleep(interval)


async def resolution_checker_loop(
    monitor: BotMonitor,
    telegram: TelegramControl | None = None,
    interval: int = 300,
) -> None:
    """Periodically check for resolved markets, auto-close positions, and alert.

    Args:
        monitor: Bot health and resolution monitor.
        telegram: Telegram control interface for pushing alerts (None if disabled).
        interval: Sleep duration in seconds between resolution checks.
    """
    while True:
        try:
            resolved = await monitor.check_market_resolutions()
            for r in resolved:
                trade = r.get("trade")
                pnl_str = f" P&L=${trade.pnl:+.2f}" if trade else ""
                msg = (
                    f"Market resolved: "
                    f"{r['position'].condition_id[:16]}..."
                    f" -> {r['resolution']}{pnl_str}"
                )
                logger.info(msg)
                if telegram:
                    await telegram.send_alert(msg)
        except Exception as exc:
            logger.error(f"Resolution check error: {exc}")
        await asyncio.sleep(interval)


async def _shutdown(
    trader: Trader,
    order_mgr: OrderManager,
    telegram: TelegramControl | None,
) -> None:
    """Graceful shutdown: pause trading and notify the operator via Telegram.

    Args:
        trader: Main trading orchestrator to pause.
        order_mgr: Order manager (reserved for future cancel-on-shutdown logic).
        telegram: Telegram interface for the shutdown alert (None if disabled).
    """
    logger.info("Shutting down...")
    trader.pause()
    if telegram:
        await telegram.send_alert("Bot shutting down...")


async def main() -> None:
    """Entry point: initialise all components and run the task group."""
    settings = Settings()
    setup_logging()

    logger.info(f"Starting Polymarket RBI Bot (mode={settings.bot.mode})")

    # Initialise storage and seed bankroll on first run
    storage = Storage()
    await storage.initialize()

    bankroll = await storage.get_bankroll()
    if bankroll <= 0:
        from datetime import date
        from data.models import DailyPnL

        await storage.update_daily_pnl(
            DailyPnL(
                date=date.today().isoformat(),
                realized_pnl=0,
                unrealized_pnl=0,
                total_trades=0,
                win_count=0,
                bankroll=settings.bot.initial_bankroll,
            )
        )
        logger.info(f"Initialized bankroll: ${settings.bot.initial_bankroll:.2f}")

    # Initialise all components
    client = PolymarketClient(settings.polymarket)
    analyzer = AIAnalyzer(settings.ai)
    risk_mgr = RiskManager(settings.risk, storage)
    order_mgr = OrderManager(client, storage, settings.risk)
    position_tracker = PositionTracker(storage, client)
    trader = Trader(
        client, storage, analyzer, risk_mgr, order_mgr, position_tracker, settings
    )
    monitor = BotMonitor(storage, client, position_tracker)

    telegram = None
    if settings.telegram.enabled:
        telegram = TelegramControl(
            settings.telegram,
            trader,
            storage,
            position_tracker,
            order_mgr,
            risk_mgr,
        )

    logger.info("All components initialized, launching tasks")

    # Register graceful shutdown signal handlers where supported (not Windows)
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(
                sig,
                lambda: asyncio.create_task(_shutdown(trader, order_mgr, telegram)),
            )
        except NotImplementedError:
            pass  # Windows does not support add_signal_handler

    # Launch all concurrent loops inside a TaskGroup so any unhandled exception
    # cancels the whole group cleanly.
    async with asyncio.TaskGroup() as tg:
        tg.create_task(
            scanner_loop(trader, settings.bot.scan_interval_seconds),
            name="scanner",
        )
        tg.create_task(
            fill_checker_loop(order_mgr, position_tracker),
            name="fill_checker",
        )
        tg.create_task(
            price_updater_loop(position_tracker),
            name="price_updater",
        )
        tg.create_task(
            resolution_checker_loop(monitor, telegram),
            name="resolution_checker",
        )
        if telegram:
            tg.create_task(telegram.start(), name="telegram")


if __name__ == "__main__":
    asyncio.run(main())
