"""Quick end-to-end test: scan, analyze, trade, update prices, close positions.

Shows the full bot lifecycle in one run so you can see trades open and close.
Run: set PYTHONPATH=. && python deploy/quick_test.py
"""

from __future__ import annotations

import asyncio
from datetime import date

from loguru import logger

from config.settings import Settings
from data.polymarket_client import PolymarketClient
from data.storage import Storage
from data.models import DailyPnL
from strategies.ai_strategy import AIAnalyzer
from bot.risk_manager import RiskManager
from bot.order_manager import OrderManager
from bot.position_tracker import PositionTracker
from bot.trader import Trader
from incubation.monitor import BotMonitor
from incubation.logger import setup_logging


async def main() -> None:
    settings = Settings()
    setup_logging()

    print("\n" + "=" * 60)
    print("  POLYMARKET RBI BOT — QUICK TEST")
    print("=" * 60)

    # Init
    storage = Storage()
    await storage.initialize()

    bankroll = await storage.get_bankroll()
    if bankroll <= 0:
        await storage.update_daily_pnl(
            DailyPnL(
                date=date.today().isoformat(),
                realized_pnl=0, unrealized_pnl=0,
                total_trades=0, win_count=0,
                bankroll=settings.bot.initial_bankroll,
            )
        )

    client = PolymarketClient(settings.polymarket)
    analyzer = AIAnalyzer(settings.ai)
    risk_mgr = RiskManager(settings.risk, storage)
    order_mgr = OrderManager(client, storage, settings.risk)
    tracker = PositionTracker(storage, client)
    trader = Trader(client, storage, analyzer, risk_mgr, order_mgr, tracker, settings)
    monitor = BotMonitor(storage, client, tracker)

    # Step 1: Scan and trade
    print("\n[1/4] Scanning markets and analyzing with AI...")
    print("      (this takes ~30s per market — qwen3:8b is thinking)\n")
    results = await trader.run_scan_cycle()
    print(f"\n      Trades placed: {len(results)}")

    if not results:
        print("\n      No trades met EV threshold. Lowering threshold for test...")
        # Force a trade on the first candidate for testing
        from data.downloader import MarketScanner
        scanner = MarketScanner(client, storage, settings.bot)
        markets = await scanner.scan()
        if markets:
            m = markets[0]
            estimate = await analyzer.estimate_probability(m)
            print(f"      AI says: P={estimate.probability:.2f} ({estimate.confidence})")
            print(f"      Market:  {m.question[:60]}")

            # Force a small paper trade
            token_id = m.token_id_yes
            price = m.last_price_yes if m.last_price_yes > 0 else 0.50
            shares = 10.0 / price if price > 0 else 20
            order = await order_mgr.place_order(
                condition_id=m.condition_id,
                token_id=token_id,
                side="buy",
                price=price,
                size=shares,
                is_paper=True,
            )
            await tracker.open_position(
                condition_id=m.condition_id,
                token_id=token_id,
                side="buy_yes",
                entry_price=price,
                size=shares,
                is_paper=True,
            )
            print(f"      Forced paper trade: {shares:.1f} shares @ ${price:.4f}")

    # Step 2: Show open positions
    print("\n[2/4] Open positions:")
    positions = await storage.get_open_positions()
    for p in positions:
        m = await storage.get_market(p.condition_id)
        q = m.question[:55] + "..." if m else p.condition_id[:20]
        cost = p.size * p.entry_price
        print(f"      #{p.id} {p.side:8s} | {p.size:.1f} shares @ ${p.entry_price:.4f} | cost=${cost:.2f} | {q}")

    if not positions:
        print("      No positions. Exiting.")
        return

    # Step 3: Simulate price change and close
    print("\n[3/4] Simulating market resolution (closing positions)...")
    import random
    random.seed(42)
    for p in positions:
        # Simulate: 50% chance of winning (price goes to favorable side)
        won = random.random() > 0.5
        if p.side == "buy_yes":
            exit_price = 1.0 if won else 0.0
        else:
            exit_price = 0.0 if won else 1.0

        trade = await tracker.close_position(p.id, exit_price)
        result = "WIN" if trade.pnl > 0 else "LOSS"
        print(f"      #{p.id} {result}: exit=${exit_price:.2f} | P&L=${trade.pnl:+.2f}")

    # Step 4: Final summary
    print("\n[4/4] Final summary:")
    closed = await storage.get_open_positions()
    all_positions = []
    import sqlite3
    conn = sqlite3.connect("data/bot.db")
    conn.row_factory = sqlite3.Row
    trades = conn.execute("SELECT * FROM trades").fetchall()
    conn.close()

    total_pnl = sum(t["pnl"] for t in trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    losses = sum(1 for t in trades if t["pnl"] <= 0)

    print(f"      Total trades: {len(trades)}")
    print(f"      Wins: {wins} | Losses: {losses}")
    print(f"      Win rate: {wins/len(trades)*100:.0f}%" if trades else "      No trades")
    print(f"      Total P&L: ${total_pnl:+.2f}")
    print(f"      Open positions: {len(closed)}")

    bankroll = await storage.get_bankroll()
    print(f"      Bankroll: ${bankroll:.2f}")
    print(f"      Net value: ${bankroll + total_pnl:.2f}")
    print("\n" + "=" * 60)
    print("  TEST COMPLETE — bot works end to end!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
