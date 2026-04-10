"""Trade logging with loguru using rotating file handlers and structured JSON output."""

from __future__ import annotations

import json
from pathlib import Path

from loguru import logger

from data.models import AnalysisResult, OrderRecord, Trade


def setup_logging(log_dir: str = "logs") -> None:
    """Configure loguru with rotating file handlers for bot, trade, and error logs.

    Three sinks are registered:
    - ``bot.log``: General INFO-level messages with full context (rotates at 10 MB).
    - ``trades.log``: Structured JSON records for completed trades only (rotates at 10 MB).
    - ``errors.log``: ERROR-and-above messages (rotates at 5 MB).

    Args:
        log_dir: Directory path where log files will be written. Created if absent.
    """
    Path(log_dir).mkdir(exist_ok=True)

    # General bot log — human-readable, INFO and above
    logger.add(
        f"{log_dir}/bot.log",
        rotation="10 MB",
        retention="30 days",
        level="INFO",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | "
            "{name}:{function}:{line} | {message}"
        ),
    )

    # Trade-specific log — one JSON object per line, filtered by bound extra key
    logger.add(
        f"{log_dir}/trades.log",
        rotation="10 MB",
        retention="90 days",
        level="INFO",
        filter=lambda record: record["extra"].get("trade_log"),
        format="{message}",
    )

    # Error log — ERROR and above with full context
    logger.add(
        f"{log_dir}/errors.log",
        rotation="5 MB",
        retention="60 days",
        level="ERROR",
        format=(
            "{time:YYYY-MM-DD HH:mm:ss} | {level} | "
            "{name}:{function}:{line} | {message}"
        ),
    )


def log_trade(trade: Trade) -> None:
    """Write a completed trade as a structured JSON record to ``trades.log``.

    Args:
        trade: Closed :class:`~data.models.Trade` instance to persist.
    """
    entry = {
        "event": "trade_closed",
        "condition_id": trade.condition_id,
        "side": trade.side,
        "entry_price": trade.entry_price,
        "exit_price": trade.exit_price,
        "size": trade.size,
        "pnl": trade.pnl,
        "log_return": trade.log_return,
        "is_paper": trade.is_paper,
        "opened_at": trade.opened_at,
        "closed_at": trade.closed_at,
    }
    logger.bind(trade_log=True).info(json.dumps(entry))


def log_analysis(analysis: AnalysisResult) -> None:
    """Log a market analysis result at INFO level to the general bot log.

    Args:
        analysis: :class:`~data.models.AnalysisResult` produced by the AI strategy.
    """
    logger.info(
        f"Analysis: {analysis.condition_id[:16]}... | "
        f"P={analysis.probability:.2f} ({analysis.confidence}) | "
        f"EV={analysis.ev:.1%} | Side={analysis.recommended_side} | "
        f"Size=${analysis.recommended_size:.2f}"
    )


def log_order(order: OrderRecord) -> None:
    """Log an order placement at INFO level to the general bot log.

    Args:
        order: :class:`~data.models.OrderRecord` that was submitted to the exchange
            or recorded as a paper trade.
    """
    mode = "PAPER" if order.is_paper else "LIVE"
    logger.info(
        f"Order [{mode}]: {order.order_id[:16]}... | "
        f"{order.side} {order.size:.2f} @ ${order.price:.4f} | "
        f"Status={order.status}"
    )
