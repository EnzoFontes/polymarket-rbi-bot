"""Main orchestrator for the full scan -> analyze -> size -> execute pipeline."""

from __future__ import annotations

import asyncio
from datetime import datetime

from loguru import logger

from config.settings import Settings
from data.models import AnalysisResult, MarketData
from data.polymarket_client import PolymarketClient
from data.storage import Storage
from data.downloader import MarketScanner
from strategies.ai_strategy import AIAnalyzer
from bot.risk_manager import RiskManager
from bot.order_manager import DuplicateOrderError, OrderManager, SlippageError
from bot.position_tracker import PositionTracker


class Trader:
    """Orchestrates the full trading pipeline: scan -> analyze -> size -> execute.

    Args:
        client: Async Polymarket CLOB client.
        storage: Async SQLite storage layer.
        analyzer: AI probability estimator (Ollama/OpenRouter/Anthropic).
        risk_mgr: EV / Kelly / portfolio risk controller.
        order_mgr: GTC order lifecycle manager.
        position_tracker: Open position tracker and P&L calculator.
        settings: Full application settings (risk, bot config, etc.).
    """

    def __init__(
        self,
        client: PolymarketClient,
        storage: Storage,
        analyzer: AIAnalyzer,
        risk_mgr: RiskManager,
        order_mgr: OrderManager,
        position_tracker: PositionTracker,
        settings: Settings,
    ) -> None:
        self.client = client
        self.storage = storage
        self.analyzer = analyzer
        self.risk_mgr = risk_mgr
        self.order_mgr = order_mgr
        self.position_tracker = position_tracker
        self.settings = settings
        self._paused: bool = False
        self._last_scan_at: str = ""

    # ------------------------------------------------------------------
    # State control
    # ------------------------------------------------------------------

    @property
    def paused(self) -> bool:
        """Whether the trading loop is paused."""
        return self._paused

    @property
    def last_scan_at(self) -> str:
        """ISO 8601 timestamp of the most recent scan cycle start."""
        return self._last_scan_at

    def pause(self) -> None:
        """Pause the trading loop. Ongoing scan cycles complete normally."""
        self._paused = True
        logger.info("Trading paused")

    def resume(self) -> None:
        """Resume the trading loop after a pause."""
        self._paused = False
        logger.info("Trading resumed")

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    async def run_scan_cycle(self) -> list[AnalysisResult]:
        """Execute one full scan cycle: fetch markets, analyse, and trade.

        Skips the cycle if the bot is paused or a daily loss halt is active.
        Per-market errors are caught and logged so a single bad market does
        not abort the entire cycle.

        Returns:
            List of :class:`~data.models.AnalysisResult` instances for which
            a trade was successfully placed.
        """
        if self._paused:
            logger.debug("Scan skipped — bot is paused")
            return []
        if self.risk_mgr.halt:
            logger.warning("Scan skipped — daily loss halt active")
            return []

        self._last_scan_at = datetime.now().isoformat()
        scanner = MarketScanner(self.client, self.storage, self.settings.bot)

        try:
            markets = await scanner.scan()
        except Exception as exc:
            logger.error(f"Market scan failed: {exc}")
            return []

        logger.info(f"Analyzing {len(markets)} market candidates")
        results: list[AnalysisResult] = []

        for i, market in enumerate(markets):
            try:
                result = await self._analyze_and_trade(market)
                if result is not None:
                    results.append(result)
            except Exception as exc:
                logger.error(
                    f"Error processing {market.condition_id[:16]}...: {exc}"
                )
                continue
            # Rate-limit delay between API calls (Gemini free: 15/min)
            if i < len(markets) - 1:
                await asyncio.sleep(5)

        logger.info(f"Scan cycle complete: {len(results)} trades placed")
        return results

    # ------------------------------------------------------------------
    # Per-market analysis
    # ------------------------------------------------------------------

    async def _analyze_and_trade(self, market: MarketData) -> AnalysisResult | None:
        """Analyze a single market and place a trade if it offers positive EV.

        Pipeline:
        1. Skip if an open position already exists for this market.
        2. Skip if the market was analyzed within the cooldown window.
        3. Get AI probability estimate.
        4. Determine the best side (buy_yes / buy_no / skip).
        5. Compute Kelly position size.
        6. Check portfolio limits.
        7. Place the order and open a paper position (if applicable).
        8. Persist the analysis result.

        Args:
            market: Market snapshot to analyze.

        Returns:
            :class:`~data.models.AnalysisResult` if a trade was placed,
            ``None`` otherwise.
        """
        # 1. Skip if position already open for this market (open OR closed)
        positions = await self.storage.get_open_positions()
        if any(p.condition_id == market.condition_id for p in positions):
            return None

        # 1b. Skip if a similar market is already open (keyword overlap)
        # Uses normalized keywords to catch related markets like
        # "US forces enter Iran" vs "Will the US invade Iran"
        if positions:
            import re
            filler = {
                "the", "a", "an", "by", "in", "on", "to", "of", "vs", "vs.",
                "will", "be", "?", "and", "or", "for", "at", "is", "it",
                "this", "that", "do", "does", "did", "has", "have", "had",
                "not", "no", "yes", "with", "from", "into", "than",
            }
            new_words = set(re.findall(r'\w+', market.question.lower())) - filler
            for pos in positions:
                existing_market = await self.storage.get_market(pos.condition_id)
                if not existing_market:
                    continue
                old_words = set(re.findall(r'\w+', existing_market.question.lower())) - filler
                overlap = new_words & old_words
                # Skip if 2+ meaningful words overlap and >30% overlap ratio
                overlap_ratio = len(overlap) / max(len(new_words), 1)
                if len(overlap) >= 2 and overlap_ratio > 0.30:
                    logger.info(
                        f"Skipping '{market.question[:50]}...' — similar to existing "
                        f"'{existing_market.question[:30]}...' (overlap: {overlap})"
                    )
                    return None

        # 2. Skip if analyzed recently (cooldown)
        last = await self.storage.get_last_analysis(market.condition_id)
        if last:
            last_time = datetime.fromisoformat(last.created_at)
            elapsed = (datetime.now() - last_time).total_seconds()
            if elapsed < self.settings.bot.analysis_cooldown_seconds:
                return None

        # 3. AI probability estimate
        estimate = await self.analyzer.estimate_probability(market)
        logger.info(
            f"AI: {market.question[:60]}... -> "
            f"P={estimate.probability:.2f} ({estimate.confidence})"
        )

        # 3b. Skip low confidence — AI is guessing, not worth the risk
        if estimate.confidence == "low":
            logger.info(f"Skipping '{market.question[:40]}...' — low confidence")
            # Still save analysis for dashboard visibility
            analysis = AnalysisResult(
                condition_id=market.condition_id,
                probability=estimate.probability,
                confidence=estimate.confidence,
                reasoning=estimate.reasoning,
                market_price=market.last_price_yes,
                ev=0.0, kelly_fraction=0.0,
                recommended_side="skip (low confidence)",
                recommended_size=0.0,
            )
            await self.storage.save_analysis(analysis)
            return None

        # 4. Determine trading side via EV
        side = self.risk_mgr.determine_side(
            estimate.probability, market.last_price_yes
        )
        if side == "skip":
            return None

        ev = self.risk_mgr.calculate_ev(
            estimate.probability, market.last_price_yes, side
        )

        # 5. Kelly position sizing
        bankroll = await self.storage.get_bankroll()
        if bankroll <= 0.0:
            bankroll = self.settings.bot.initial_bankroll

        bet_price = (
            market.last_price_yes if side == "buy_yes" else 1.0 - market.last_price_yes
        )

        bet_size = self.risk_mgr.kelly_size(
            estimate.probability, market.last_price_yes, side, bankroll
        )

        if bet_size < 1.0:  # Enforce minimum $1 bet
            return None

        # 6. Portfolio limits check
        if not await self.risk_mgr.check_portfolio_limits():
            return None

        # 7. Determine token ID and share count
        token_id = (
            market.token_id_yes if side == "buy_yes" else market.token_id_no
        )
        shares = bet_size / bet_price if bet_price > 0.0 else 0.0
        if shares <= 0.0:
            return None

        is_paper = self.settings.bot.mode == "paper"

        # Place order
        try:
            order = await self.order_mgr.place_order(
                condition_id=market.condition_id,
                token_id=token_id,
                side="buy",
                price=bet_price,
                size=shares,
                is_paper=is_paper,
            )
        except (DuplicateOrderError, SlippageError) as exc:
            logger.warning(f"Order rejected: {exc}")
            return None

        # Open position immediately for paper trades (filled at placement)
        if is_paper:
            await self.position_tracker.open_position(
                condition_id=market.condition_id,
                token_id=token_id,
                side=side,
                entry_price=bet_price,
                size=shares,
                is_paper=True,
            )

        # 8. Persist analysis result
        kelly_fraction = bet_size / bankroll if bankroll > 0.0 else 0.0
        analysis = AnalysisResult(
            condition_id=market.condition_id,
            probability=estimate.probability,
            confidence=estimate.confidence,
            reasoning=estimate.reasoning,
            market_price=market.last_price_yes,
            ev=ev,
            kelly_fraction=kelly_fraction,
            recommended_side=side,
            recommended_size=bet_size,
        )
        await self.storage.save_analysis(analysis)

        logger.info(
            f"Trade placed: {side} ${bet_size:.2f} on "
            f"{market.question[:40]}... "
            f"EV={ev:.1%} Kelly={kelly_fraction:.1%}"
        )
        return analysis
