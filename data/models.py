"""Shared data models used across all modules.

Dataclasses are used for all internal structures. Pydantic BaseModel is reserved
exclusively for Claude API structured output parsing (ProbabilityEstimate).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, field_validator


def _now() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now().isoformat()


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------


@dataclass
class MarketData:
    """Raw market snapshot from the Polymarket CLOB API.

    Attributes:
        condition_id: Unique market condition identifier.
        question: Human-readable market question text.
        token_id_yes: CLOB token ID for the YES outcome.
        token_id_no: CLOB token ID for the NO outcome.
        end_date: Market resolution date (ISO 8601).
        category: Market category label (e.g. "politics", "crypto").
        volume_24h: 24-hour trading volume in USD.
        liquidity: Current on-book liquidity in USD.
        last_price_yes: Last traded price for YES token (0–1).
        last_price_no: Last traded price for NO token (0–1).
        updated_at: Timestamp of this snapshot.
    """

    condition_id: str
    question: str
    token_id_yes: str
    token_id_no: str
    end_date: str
    category: str
    volume_24h: float
    liquidity: float
    last_price_yes: float
    last_price_no: float
    updated_at: str = field(default_factory=_now)


# ---------------------------------------------------------------------------
# AI analysis output (Pydantic — Claude structured output)
# ---------------------------------------------------------------------------


class ProbabilityEstimate(BaseModel):
    """Claude's probability estimate for a market outcome.

    Used as the output_format schema for anthropic messages.parse().

    Attributes:
        probability: Estimated YES probability, clamped to [0.01, 0.99].
        confidence: Model's self-assessed confidence level.
        reasoning: Narrative explanation of the estimate.
        key_factors: Bullet-point factors that drove the estimate.
    """

    probability: float
    confidence: Literal["high", "medium", "low"]
    reasoning: str
    key_factors: list[str]

    @field_validator("probability")
    @classmethod
    def _clamp_probability(cls, v: float) -> float:
        if v < 0.01 or v > 0.99:
            raise ValueError(f"probability must be between 0.01 and 0.99, got {v}")
        return v


# ---------------------------------------------------------------------------
# Analysis result
# ---------------------------------------------------------------------------


@dataclass
class AnalysisResult:
    """Full analysis output combining AI estimate with EV and sizing.

    Attributes:
        condition_id: Market condition identifier.
        probability: Estimated YES probability from AI.
        confidence: AI confidence level.
        reasoning: Narrative from AI model.
        market_price: Current market mid-price for the recommended side.
        ev: Expected value of the trade (probability - market_price).
        kelly_fraction: Kelly criterion position size fraction.
        recommended_side: "YES" or "NO".
        recommended_size: Dollar size to trade after Kelly scaling.
        created_at: Timestamp this analysis was produced.
    """

    condition_id: str
    probability: float
    confidence: str
    reasoning: str
    market_price: float
    ev: float
    kelly_fraction: float
    recommended_side: str
    recommended_size: float
    created_at: str = field(default_factory=_now)


# ---------------------------------------------------------------------------
# Order tracking
# ---------------------------------------------------------------------------


@dataclass
class OrderRecord:
    """Record of a placed (or simulated) order.

    Attributes:
        order_id: Exchange-assigned or paper-trade order ID.
        condition_id: Market condition identifier.
        token_id: CLOB token ID being traded.
        side: "BUY" or "SELL".
        price: Limit price (0–1).
        size: Order size in USD.
        status: Current order status (pending/filled/cancelled/failed).
        is_paper: True if this is a paper trade simulation.
        created_at: Timestamp the order was submitted.
        filled_at: Timestamp the order was filled (empty if not filled).
    """

    order_id: str
    condition_id: str
    token_id: str
    side: str
    price: float
    size: float
    status: str = "pending"
    is_paper: bool = True
    created_at: str = field(default_factory=_now)
    filled_at: str = ""


# ---------------------------------------------------------------------------
# Position tracking
# ---------------------------------------------------------------------------


@dataclass
class Position:
    """An open or closed trading position.

    Attributes:
        id: Database row ID.
        condition_id: Market condition identifier.
        token_id: CLOB token ID held.
        side: "YES" or "NO".
        entry_price: Average entry price (0–1).
        size: Position size in USD.
        current_price: Latest mark price for unrealized PnL calculation.
        unrealized_pnl: Current mark-to-market profit/loss.
        is_open: True if position has not been closed.
        is_paper: True if this is a paper trade simulation.
        opened_at: Timestamp the position was opened.
        closed_at: Timestamp the position was closed (empty if still open).
        exit_price: Price at which the position was closed.
        realized_pnl: Locked-in profit/loss after closing.
    """

    id: int
    condition_id: str
    token_id: str
    side: str
    entry_price: float
    size: float
    current_price: float = 0.0
    unrealized_pnl: float = 0.0
    is_open: bool = True
    is_paper: bool = True
    opened_at: str = field(default_factory=_now)
    closed_at: str = ""
    exit_price: float = 0.0
    realized_pnl: float = 0.0


# ---------------------------------------------------------------------------
# Trade history
# ---------------------------------------------------------------------------


@dataclass
class Trade:
    """A completed round-trip trade (entry + exit).

    Attributes:
        id: Database row ID.
        condition_id: Market condition identifier.
        entry_price: Entry price (0–1).
        exit_price: Exit / resolution price (0–1).
        size: Trade size in USD.
        side: "YES" or "NO".
        pnl: Absolute profit/loss in USD.
        log_return: Natural log return: ln(exit_price / entry_price).
        is_paper: True if this was a paper trade.
        opened_at: Timestamp the trade was entered.
        closed_at: Timestamp the trade was closed / resolved.
    """

    id: int
    condition_id: str
    entry_price: float
    exit_price: float
    size: float
    side: str
    pnl: float
    log_return: float
    is_paper: bool = True
    opened_at: str = ""
    closed_at: str = field(default_factory=_now)


# ---------------------------------------------------------------------------
# Portfolio summary
# ---------------------------------------------------------------------------


@dataclass
class PortfolioSummary:
    """Aggregated portfolio state snapshot.

    Attributes:
        total_value: Cash + mark-to-market value of all positions.
        cash: Undeployed cash balance.
        positions_value: Mark-to-market value of open positions.
        unrealized_pnl: Total unrealized profit/loss across open positions.
        realized_pnl_today: Realized profit/loss since midnight UTC.
        open_positions: Count of currently open positions.
        total_trades: Cumulative completed trade count.
        win_rate: Fraction of profitable completed trades (0–1).
    """

    total_value: float
    cash: float
    positions_value: float
    unrealized_pnl: float
    realized_pnl_today: float
    open_positions: int
    total_trades: int
    win_rate: float


# ---------------------------------------------------------------------------
# Daily PnL record
# ---------------------------------------------------------------------------


@dataclass
class DailyPnL:
    """Daily profit/loss aggregation for performance reporting.

    Attributes:
        date: Date string in YYYY-MM-DD format.
        realized_pnl: Realized profit/loss for the day.
        unrealized_pnl: Unrealized profit/loss at end of day.
        total_trades: Number of trades completed on this day.
        win_count: Number of profitable trades on this day.
        bankroll: Bankroll value at end of day.
    """

    date: str
    realized_pnl: float
    unrealized_pnl: float
    total_trades: int
    win_count: int
    bankroll: float


# ---------------------------------------------------------------------------
# Health / diagnostics
# ---------------------------------------------------------------------------


@dataclass
class HealthStatus:
    """System health snapshot for monitoring and alerting.

    Attributes:
        api_reachable: True if the Polymarket CLOB API responded successfully.
        wallet_balance: Current USDC balance in the trading wallet.
        open_positions: Count of currently open positions.
        last_scan_at: Timestamp of the most recent market scan.
        errors: List of active error messages (empty if healthy).
    """

    api_reachable: bool
    wallet_balance: float
    open_positions: int
    last_scan_at: str
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Backtesting
# ---------------------------------------------------------------------------


@dataclass
class BacktestEntry:
    """A single data point for backtesting probability estimation accuracy.

    Attributes:
        estimated_prob: AI-estimated YES probability at signal time.
        market_price: Market's implied probability at signal time.
        resolved_yes: True if the market resolved YES.
        condition_id: Market condition identifier.
        timestamp: Timestamp of the signal.
    """

    estimated_prob: float
    market_price: float
    resolved_yes: bool
    condition_id: str = ""
    timestamp: str = ""


@dataclass
class BacktestResult:
    """Aggregated results from a completed backtest run.

    Attributes:
        initial_bankroll: Starting bankroll for the simulation.
        final_bankroll: Ending bankroll after all simulated trades.
        total_trades: Number of trades simulated.
        win_rate: Fraction of profitable trades (0–1).
        profit_factor: Gross profit divided by gross loss.
        sharpe_ratio: Annualised Sharpe ratio of log returns.
        max_drawdown: Maximum peak-to-trough drawdown fraction.
        equity_curve: Bankroll value after each trade.
        trades: List of per-trade detail dicts for further analysis.
    """

    initial_bankroll: float
    final_bankroll: float
    total_trades: int
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown: float
    equity_curve: list[float] = field(default_factory=list)
    trades: list[dict] = field(default_factory=list)
