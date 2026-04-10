"""Async SQLite storage layer for the trading bot.

Uses aiosqlite with WAL journal mode for safe concurrent reads. All methods
are coroutines; callers must await them.
"""

from __future__ import annotations

import aiosqlite
from loguru import logger

from data.models import (
    AnalysisResult,
    DailyPnL,
    MarketData,
    OrderRecord,
    Position,
    Trade,
    _now,
)

# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS markets (
    condition_id    TEXT PRIMARY KEY,
    question        TEXT NOT NULL,
    token_id_yes    TEXT NOT NULL,
    token_id_no     TEXT NOT NULL,
    end_date        TEXT,
    category        TEXT,
    volume_24h      REAL DEFAULT 0,
    liquidity       REAL DEFAULT 0,
    last_price_yes  REAL DEFAULT 0,
    last_price_no   REAL DEFAULT 0,
    updated_at      TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS analyses (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    condition_id        TEXT NOT NULL,
    probability         REAL NOT NULL,
    confidence          TEXT NOT NULL,
    reasoning           TEXT,
    market_price        REAL,
    ev                  REAL,
    kelly_fraction      REAL,
    recommended_side    TEXT,
    recommended_size    REAL,
    created_at          TEXT DEFAULT (datetime('now')),
    FOREIGN KEY (condition_id) REFERENCES markets(condition_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id        TEXT PRIMARY KEY,
    condition_id    TEXT NOT NULL,
    token_id        TEXT NOT NULL,
    side            TEXT NOT NULL,
    price           REAL NOT NULL,
    size            REAL NOT NULL,
    status          TEXT DEFAULT 'pending',
    is_paper        INTEGER DEFAULT 1,
    created_at      TEXT DEFAULT (datetime('now')),
    filled_at       TEXT DEFAULT '',
    FOREIGN KEY (condition_id) REFERENCES markets(condition_id)
);

CREATE TABLE IF NOT EXISTS positions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    condition_id    TEXT NOT NULL,
    token_id        TEXT NOT NULL,
    side            TEXT NOT NULL,
    entry_price     REAL NOT NULL,
    size            REAL NOT NULL,
    current_price   REAL DEFAULT 0,
    unrealized_pnl  REAL DEFAULT 0,
    is_open         INTEGER DEFAULT 1,
    is_paper        INTEGER DEFAULT 1,
    opened_at       TEXT DEFAULT (datetime('now')),
    closed_at       TEXT DEFAULT '',
    exit_price      REAL DEFAULT 0,
    realized_pnl    REAL DEFAULT 0,
    FOREIGN KEY (condition_id) REFERENCES markets(condition_id)
);

CREATE TABLE IF NOT EXISTS trades (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    condition_id    TEXT NOT NULL,
    entry_price     REAL,
    exit_price      REAL,
    size            REAL,
    side            TEXT,
    pnl             REAL,
    log_return      REAL,
    is_paper        INTEGER DEFAULT 1,
    opened_at       TEXT DEFAULT '',
    closed_at       TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS daily_pnl (
    date            TEXT PRIMARY KEY,
    realized_pnl    REAL DEFAULT 0,
    unrealized_pnl  REAL DEFAULT 0,
    total_trades    INTEGER DEFAULT 0,
    win_count       INTEGER DEFAULT 0,
    bankroll        REAL DEFAULT 0
);
"""


class Storage:
    """Async SQLite storage for the trading bot.

    Uses WAL mode for concurrent read access. All methods are async and open
    their own short-lived connections so there are no shared connection state
    concerns.

    Args:
        db_path: Filesystem path to the SQLite database file.
    """

    def __init__(self, db_path: str = "data/bot.db") -> None:
        self.db_path = db_path

    async def initialize(self) -> None:
        """Create all tables if they do not already exist.

        Should be called once at bot startup before any other method.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL")
            await db.executescript(_CREATE_TABLES_SQL)
            await db.commit()
        logger.info(f"Database initialized at {self.db_path}")

    # ------------------------------------------------------------------
    # Markets
    # ------------------------------------------------------------------

    async def upsert_market(self, market: MarketData) -> None:
        """Insert or update a market snapshot.

        Args:
            market: ``MarketData`` instance to persist.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO markets (
                    condition_id, question, token_id_yes, token_id_no,
                    end_date, category, volume_24h, liquidity,
                    last_price_yes, last_price_no, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(condition_id) DO UPDATE SET
                    question        = excluded.question,
                    token_id_yes    = excluded.token_id_yes,
                    token_id_no     = excluded.token_id_no,
                    end_date        = excluded.end_date,
                    category        = excluded.category,
                    volume_24h      = excluded.volume_24h,
                    liquidity       = excluded.liquidity,
                    last_price_yes  = excluded.last_price_yes,
                    last_price_no   = excluded.last_price_no,
                    updated_at      = excluded.updated_at
                """,
                (
                    market.condition_id,
                    market.question,
                    market.token_id_yes,
                    market.token_id_no,
                    market.end_date,
                    market.category,
                    market.volume_24h,
                    market.liquidity,
                    market.last_price_yes,
                    market.last_price_no,
                    market.updated_at,
                ),
            )
            await db.commit()

    async def get_active_markets(self) -> list[MarketData]:
        """Return all stored markets ordered by 24h volume descending.

        Returns:
            List of ``MarketData`` instances.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM markets ORDER BY volume_24h DESC"
            ) as cursor:
                rows = await cursor.fetchall()
                return [MarketData(**dict(row)) for row in rows]

    async def get_market(self, condition_id: str) -> MarketData | None:
        """Fetch a single market by condition ID.

        Args:
            condition_id: Unique market condition identifier.

        Returns:
            ``MarketData`` instance, or ``None`` if not found.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM markets WHERE condition_id = ?",
                (condition_id,),
            ) as cursor:
                row = await cursor.fetchone()
                return MarketData(**dict(row)) if row else None

    # ------------------------------------------------------------------
    # Analyses
    # ------------------------------------------------------------------

    async def save_analysis(self, analysis: AnalysisResult) -> None:
        """Persist an analysis result.

        Args:
            analysis: ``AnalysisResult`` instance to store.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO analyses (
                    condition_id, probability, confidence, reasoning,
                    market_price, ev, kelly_fraction,
                    recommended_side, recommended_size, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis.condition_id,
                    analysis.probability,
                    analysis.confidence,
                    analysis.reasoning,
                    analysis.market_price,
                    analysis.ev,
                    analysis.kelly_fraction,
                    analysis.recommended_side,
                    analysis.recommended_size,
                    analysis.created_at,
                ),
            )
            await db.commit()

    async def get_last_analysis(
        self, condition_id: str
    ) -> AnalysisResult | None:
        """Fetch the most recent analysis for a market.

        Args:
            condition_id: Market condition identifier.

        Returns:
            Most recent ``AnalysisResult``, or ``None`` if none exists.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                """
                SELECT * FROM analyses
                WHERE condition_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (condition_id,),
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                d = dict(row)
                d.pop("id", None)
                return AnalysisResult(**d)

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    async def save_order(self, order: OrderRecord) -> None:
        """Persist a new order record.

        Args:
            order: ``OrderRecord`` instance to store.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO orders (
                    order_id, condition_id, token_id, side,
                    price, size, status, is_paper, created_at, filled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    order.condition_id,
                    order.token_id,
                    order.side,
                    order.price,
                    order.size,
                    order.status,
                    int(order.is_paper),
                    order.created_at,
                    order.filled_at,
                ),
            )
            await db.commit()

    async def get_open_orders(self) -> list[OrderRecord]:
        """Return all orders with status ``pending`` or ``open``.

        Returns:
            List of ``OrderRecord`` instances.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM orders WHERE status IN ('pending', 'open')"
            ) as cursor:
                rows = await cursor.fetchall()
                return [
                    OrderRecord(
                        **{**dict(row), "is_paper": bool(row["is_paper"])}
                    )
                    for row in rows
                ]

    async def update_order_status(
        self,
        order_id: str,
        status: str,
        filled_at: str = "",
    ) -> None:
        """Update the status and optional fill timestamp of an order.

        Args:
            order_id: Exchange-assigned order identifier.
            status: New status string (e.g. ``"filled"``, ``"cancelled"``).
            filled_at: ISO 8601 fill timestamp; leave empty if not filled.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE orders SET status = ?, filled_at = ? WHERE order_id = ?",
                (status, filled_at, order_id),
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    async def save_position(self, position: Position) -> int:
        """Persist a new open position.

        Args:
            position: ``Position`` instance to store. The ``id`` field is
                ignored; the database assigns a new auto-increment ID.

        Returns:
            Database-assigned integer row ID for the new position.
        """
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO positions (
                    condition_id, token_id, side, entry_price, size,
                    current_price, unrealized_pnl, is_open, is_paper, opened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    position.condition_id,
                    position.token_id,
                    position.side,
                    position.entry_price,
                    position.size,
                    position.current_price,
                    position.unrealized_pnl,
                    int(position.is_open),
                    int(position.is_paper),
                    position.opened_at,
                ),
            )
            await db.commit()
            return cursor.lastrowid  # type: ignore[return-value]

    async def get_open_positions(self) -> list[Position]:
        """Return all positions that are currently open.

        Returns:
            List of ``Position`` instances with ``is_open=True``.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM positions WHERE is_open = 1"
            ) as cursor:
                rows = await cursor.fetchall()
                return [
                    Position(
                        **{
                            **dict(row),
                            "is_open": bool(row["is_open"]),
                            "is_paper": bool(row["is_paper"]),
                        }
                    )
                    for row in rows
                ]

    async def close_position(
        self,
        position_id: int,
        exit_price: float,
        pnl: float,
        closed_at: str = "",
    ) -> None:
        """Mark a position as closed with its exit price and realized PnL.

        Args:
            position_id: Database row ID of the position to close.
            exit_price: Price at which the position was closed (0–1).
            pnl: Realized profit/loss in USD.
            closed_at: ISO 8601 close timestamp. Defaults to current time.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE positions
                SET is_open = 0, exit_price = ?, realized_pnl = ?, closed_at = ?
                WHERE id = ?
                """,
                (exit_price, pnl, closed_at or _now(), position_id),
            )
            await db.commit()

    async def update_position_price(
        self,
        position_id: int,
        current_price: float,
        unrealized_pnl: float,
    ) -> None:
        """Update the mark price and unrealized PnL for an open position.

        Args:
            position_id: Database row ID of the position.
            current_price: Latest mid-price of the outcome token (0–1).
            unrealized_pnl: Current mark-to-market profit/loss in USD.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE positions
                SET current_price = ?, unrealized_pnl = ?
                WHERE id = ?
                """,
                (current_price, unrealized_pnl, position_id),
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Trades
    # ------------------------------------------------------------------

    async def save_trade(self, trade: Trade) -> None:
        """Persist a completed round-trip trade record.

        Args:
            trade: ``Trade`` instance to store. The ``id`` field is ignored.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO trades (
                    condition_id, entry_price, exit_price, size, side,
                    pnl, log_return, is_paper, opened_at, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trade.condition_id,
                    trade.entry_price,
                    trade.exit_price,
                    trade.size,
                    trade.side,
                    trade.pnl,
                    trade.log_return,
                    int(trade.is_paper),
                    trade.opened_at,
                    trade.closed_at,
                ),
            )
            await db.commit()

    # ------------------------------------------------------------------
    # Daily PnL
    # ------------------------------------------------------------------

    async def get_daily_pnl(self, days: int = 30) -> list[DailyPnL]:
        """Return the most recent daily PnL records.

        Args:
            days: Maximum number of records to return (most recent first).

        Returns:
            List of ``DailyPnL`` instances ordered by date descending.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM daily_pnl ORDER BY date DESC LIMIT ?",
                (days,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [DailyPnL(**dict(row)) for row in rows]

    async def update_daily_pnl(self, pnl: DailyPnL) -> None:
        """Insert or update the daily PnL record for the given date.

        Args:
            pnl: ``DailyPnL`` instance whose ``date`` is used as the upsert key.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO daily_pnl (
                    date, realized_pnl, unrealized_pnl,
                    total_trades, win_count, bankroll
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    realized_pnl    = excluded.realized_pnl,
                    unrealized_pnl  = excluded.unrealized_pnl,
                    total_trades    = excluded.total_trades,
                    win_count       = excluded.win_count,
                    bankroll        = excluded.bankroll
                """,
                (
                    pnl.date,
                    pnl.realized_pnl,
                    pnl.unrealized_pnl,
                    pnl.total_trades,
                    pnl.win_count,
                    pnl.bankroll,
                ),
            )
            await db.commit()

    async def get_total_pnl(self) -> float:
        """Return the cumulative realized PnL across all recorded trades.

        Returns:
            Sum of ``pnl`` from the ``trades`` table; ``0.0`` if empty.
        """
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT COALESCE(SUM(pnl), 0) FROM trades"
            ) as cursor:
                row = await cursor.fetchone()
                return float(row[0])  # type: ignore[index]

    async def get_bankroll(self) -> float:
        """Return the bankroll from the most recent daily PnL entry.

        Returns:
            Bankroll value in USD; ``0.0`` if no daily PnL records exist.
        """
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT bankroll FROM daily_pnl ORDER BY date DESC LIMIT 1"
            ) as cursor:
                row = await cursor.fetchone()
                return float(row[0]) if row else 0.0  # type: ignore[index]
