"""Shared pytest fixtures for the Polymarket RBI Bot test suite."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock

from config.settings import RiskConfig
from data.models import MarketData, BacktestEntry, Position, DailyPnL


@pytest.fixture
def risk_config() -> RiskConfig:
    """Standard RiskConfig used across all risk manager tests."""
    return RiskConfig(
        kelly_fraction=0.25,
        ev_threshold=0.05,
        max_position_pct=0.10,
        max_total_exposure=0.50,
        max_positions=10,
        max_daily_loss_pct=0.05,
        max_slippage_pct=0.02,
    )


@pytest.fixture
def sample_market() -> MarketData:
    """A representative MarketData snapshot for Bitcoin vs $100K."""
    return MarketData(
        condition_id="0xabc123",
        question="Will Bitcoin exceed $100K by end of 2026?",
        token_id_yes="token_yes_123",
        token_id_no="token_no_456",
        end_date="2026-12-31",
        category="Crypto",
        volume_24h=50000.0,
        liquidity=100000.0,
        last_price_yes=0.65,
        last_price_no=0.35,
    )


@pytest.fixture
def mock_storage() -> AsyncMock:
    """AsyncMock storage with sensible defaults for an empty portfolio."""
    storage = AsyncMock()
    storage.get_open_positions.return_value = []
    storage.get_bankroll.return_value = 1000.0
    storage.get_daily_pnl.return_value = []
    storage.get_total_pnl.return_value = 0.0
    return storage
