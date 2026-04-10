"""Market scanner: fetches active Polymarket markets from the Gamma API,
filters candidates by volume/liquidity/end date, and persists them to the database.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import httpx
from loguru import logger

from config.settings import BotConfig
from data.models import MarketData
from data.polymarket_client import PolymarketClient
from data.storage import Storage

GAMMA_API = "https://gamma-api.polymarket.com/markets"

# Price range — wider to catch high-edge markets where AI disagrees with market
MIN_PRICE = 0.05
MAX_PRICE = 0.95

# Only trade markets resolving within this many days
MAX_DAYS_TO_RESOLUTION = 14


class MarketScanner:
    """Fetches active markets from the Polymarket Gamma API, sorted by 24h
    volume descending, applies filters, and stores qualifying candidates.

    Filters:
    - Active and not closed
    - Meets volume/liquidity thresholds
    - Resolves within MAX_DAYS_TO_RESOLUTION days (short-term only)
    - YES price between MIN_PRICE and MAX_PRICE (skip near-certain markets)

    Args:
        client: Async CLOB client (used for orderbook data if needed).
        storage: Async SQLite storage layer for persisting results.
        config: Bot operational config supplying filter thresholds.
    """

    def __init__(
        self,
        client: PolymarketClient,
        storage: Storage,
        config: BotConfig,
    ) -> None:
        self.client = client
        self.storage = storage
        self.config = config

    async def scan(self) -> list[MarketData]:
        """Fetch top active markets by volume, filter, and store.

        Returns:
            List of ``MarketData`` instances that passed all filters.
        """
        params = {
            "closed": "false",
            "active": "true",
            "limit": 100,
            "order": "volume24hr",
            "ascending": "false",
        }

        all_markets: list[dict] = []
        async with httpx.AsyncClient(timeout=30.0) as http:
            for attempt in range(3):
                try:
                    resp = await http.get(GAMMA_API, params=params)
                    resp.raise_for_status()
                    all_markets = resp.json()
                    break
                except (httpx.HTTPError, httpx.ConnectError) as exc:
                    if attempt == 2:
                        raise
                    logger.warning(f"Gamma API attempt {attempt + 1}/3 failed: {exc}")
                    await asyncio.sleep(3 * (attempt + 1))

        logger.info(f"Fetched {len(all_markets)} active markets from Gamma API")

        now = datetime.now()
        max_end = now + timedelta(days=MAX_DAYS_TO_RESOLUTION)
        candidates: list[MarketData] = []
        skipped_date = 0
        skipped_price = 0

        for m in all_markets:
            volume = float(m.get("volume24hr", 0) or 0)
            liquidity = float(m.get("liquidity", 0) or 0)

            if volume < self.config.min_volume_24h:
                continue
            if liquidity < self.config.min_liquidity_usd:
                continue

            # Filter: must resolve within MAX_DAYS_TO_RESOLUTION days
            end_date_str = m.get("endDateIso", "")
            if end_date_str:
                try:
                    end_date = datetime.fromisoformat(
                        end_date_str.replace("Z", "+00:00")
                    ).replace(tzinfo=None)
                    if end_date > max_end:
                        skipped_date += 1
                        continue
                    if end_date < now:
                        continue  # Already expired
                except (ValueError, TypeError):
                    pass  # Can't parse date, allow through

            # Parse CLOB token IDs (strip quotes from Gamma API format)
            clob_ids = m.get("clobTokenIds", "")
            if isinstance(clob_ids, str):
                clob_ids = [
                    t.strip().strip('"').strip("'")
                    for t in clob_ids.strip("[]").split(",")
                    if t.strip()
                ]
            token_yes = clob_ids[0] if len(clob_ids) > 0 else ""
            token_no = clob_ids[1] if len(clob_ids) > 1 else ""

            # Parse outcome prices
            outcome_prices = m.get("outcomePrices", "")
            if isinstance(outcome_prices, str):
                outcome_prices = [
                    p.strip().strip('"')
                    for p in outcome_prices.strip("[]").split(",")
                    if p.strip()
                ]
            price_yes = float(outcome_prices[0]) if len(outcome_prices) > 0 else 0.0
            price_no = float(outcome_prices[1]) if len(outcome_prices) > 1 else 0.0

            # Filter: skip near-certain outcomes (price too close to 0 or 1)
            if price_yes < MIN_PRICE or price_yes > MAX_PRICE:
                skipped_price += 1
                continue

            market = MarketData(
                condition_id=m.get("conditionId", ""),
                question=m.get("question", ""),
                token_id_yes=token_yes,
                token_id_no=token_no,
                end_date=end_date_str,
                category=",".join(e.get("slug", "") for e in m.get("events", [])),
                volume_24h=volume,
                liquidity=liquidity,
                last_price_yes=price_yes,
                last_price_no=price_no,
            )

            await self.storage.upsert_market(market)
            candidates.append(market)

        logger.info(
            f"Found {len(candidates)} candidates "
            f"(skipped: {skipped_date} too far, {skipped_price} extreme price)"
        )
        return candidates
