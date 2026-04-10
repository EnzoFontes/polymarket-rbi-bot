"""Standalone monitoring and incubation runner.

Runs a continuous loop every 5 minutes that:
- Checks bot health (API, wallet balance, open positions)
- Logs a performance report for the last 7 days
- Evaluates position scaling recommendations
- Detects resolved markets
"""

from __future__ import annotations

import asyncio

from loguru import logger

from config.settings import Settings
from data.polymarket_client import PolymarketClient
from data.storage import Storage
from incubation.monitor import BotMonitor
from incubation.scaler import PositionScaler
from incubation.logger import setup_logging

_LOOP_INTERVAL_SECONDS = 300  # 5 minutes


async def main() -> None:
    """Initialise components and run the monitoring loop indefinitely."""
    settings = Settings()
    setup_logging()

    storage = Storage()
    await storage.initialize()

    client = PolymarketClient(settings.polymarket)
    monitor = BotMonitor(storage, client)
    scaler = PositionScaler(settings.risk, storage)

    logger.info("Starting monitoring loop")

    while True:
        try:
            # Health check
            health = await monitor.health_check()
            logger.info(
                f"Health: API={'OK' if health.api_reachable else 'DOWN'}, "
                f"Balance=${health.wallet_balance:.2f}, "
                f"Positions={health.open_positions}, "
                f"Errors={len(health.errors)}"
            )
            for err in health.errors:
                logger.error(f"Health issue: {err}")

            # Performance report
            report = await monitor.performance_report(days=7)
            logger.info(f"Report:\n{report}")

            # Scaling recommendation
            factor = await scaler.get_scaling_factor()
            logger.info(f"Current scaling factor: {factor}x")

            should_increase, recommended_kelly = await scaler.should_increase_kelly()
            if should_increase:
                logger.info(
                    f"Scaling recommendation: increase Kelly to {recommended_kelly:.2f}"
                )

            # Resolution check
            resolved = await monitor.check_market_resolutions()
            if resolved:
                logger.info(f"Found {len(resolved)} resolved markets")

        except Exception as exc:
            logger.error(f"Monitor error: {exc}")

        await asyncio.sleep(_LOOP_INTERVAL_SECONDS)


if __name__ == "__main__":
    asyncio.run(main())
