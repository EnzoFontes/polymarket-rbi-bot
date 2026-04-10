"""Tests for RiskManager: EV calculation, Kelly sizing, Bayesian updating,
log return, and portfolio limit enforcement."""

from __future__ import annotations

import math
from unittest.mock import AsyncMock

import pytest

from bot.risk_manager import RiskManager
from config.settings import RiskConfig
from data.models import DailyPnL, Position


# ---------------------------------------------------------------------------
# calculate_ev
# ---------------------------------------------------------------------------


class TestCalculateEV:
    """Expected-value formula tests for both trading sides."""

    def test_positive_edge_buy_yes(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Claude 75%, market 65% -> EV = 0.10 for YES side."""
        rm = RiskManager(risk_config, mock_storage)
        ev = rm.calculate_ev(0.75, 0.65, "buy_yes")
        assert ev == pytest.approx(0.10)

    def test_positive_edge_buy_no(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Claude 40%, market 65% -> NO side EV = (1-0.40)-(1-0.65) = 0.25."""
        rm = RiskManager(risk_config, mock_storage)
        ev = rm.calculate_ev(0.40, 0.65, "buy_no")
        assert ev == pytest.approx(0.25)

    def test_zero_ev_at_market_price(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """When estimated probability equals market price, EV = 0."""
        rm = RiskManager(risk_config, mock_storage)
        ev = rm.calculate_ev(0.65, 0.65, "buy_yes")
        assert ev == pytest.approx(0.0)

    def test_negative_ev(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Claude 60% on a 65% market -> EV = -0.05."""
        rm = RiskManager(risk_config, mock_storage)
        ev = rm.calculate_ev(0.60, 0.65, "buy_yes")
        assert ev == pytest.approx(-0.05)

    def test_skip_side_returns_zero(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Unknown side string returns 0.0 regardless of inputs."""
        rm = RiskManager(risk_config, mock_storage)
        ev = rm.calculate_ev(0.50, 0.50, "skip")
        assert ev == 0.0

    def test_buy_no_symmetric_to_buy_yes(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """buy_no EV mirrors buy_yes EV for the complement probabilities."""
        rm = RiskManager(risk_config, mock_storage)
        # buy_yes: p=0.30, c=0.30 -> EV=0
        # buy_no: p=1-0.30=0.70, c=1-0.30=0.70 -> EV=0
        assert rm.calculate_ev(0.30, 0.30, "buy_no") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# determine_side
# ---------------------------------------------------------------------------


class TestDetermineSide:
    """Side selection routing based on EV threshold."""

    def test_buy_yes_with_sufficient_edge(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """EV = 0.10 > threshold 0.05 -> buy_yes."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.determine_side(0.75, 0.65) == "buy_yes"

    def test_buy_no_when_yes_overpriced(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """NO EV = 0.25 > threshold 0.05 -> buy_no."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.determine_side(0.40, 0.65) == "buy_no"

    def test_skip_when_edge_below_threshold(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """EV = 0.03 < threshold 0.05 -> skip."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.determine_side(0.68, 0.65) == "skip"

    def test_skip_on_perfectly_priced_market(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """No edge on either side at 50/50 -> skip."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.determine_side(0.50, 0.50) == "skip"

    def test_clearly_above_threshold_triggers_buy_yes(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """EV = 0.06 (> threshold 0.05) -> buy_yes.

        Note: 0.70 - 0.65 = 0.04999... in floating point (below threshold),
        so we use 0.71 - 0.65 = 0.06 which reliably clears the threshold.
        """
        rm = RiskManager(risk_config, mock_storage)
        assert rm.determine_side(0.71, 0.65) == "buy_yes"


# ---------------------------------------------------------------------------
# kelly_size
# ---------------------------------------------------------------------------


class TestKellySize:
    """Quarter-Kelly position sizing with cap enforcement."""

    def test_quarter_kelly_basic_calculation(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """p=0.75, c=0.65 -> raw=(0.10/0.35)=0.2857, quarter=0.0714, bet=$71.43."""
        rm = RiskManager(risk_config, mock_storage)
        size = rm.kelly_size(0.75, 0.65, "buy_yes", bankroll=1000.0)
        assert size == pytest.approx(71.43, rel=0.01)

    def test_kelly_capped_at_max_position_pct(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Very high edge -> uncapped Kelly would exceed max; result is capped."""
        rm = RiskManager(risk_config, mock_storage)
        size = rm.kelly_size(0.99, 0.10, "buy_yes", bankroll=10_000.0)
        max_allowed = 10_000.0 * risk_config.max_position_pct
        assert size <= max_allowed

    def test_kelly_zero_for_negative_ev(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Kelly raw < 0 -> no bet should be placed."""
        rm = RiskManager(risk_config, mock_storage)
        size = rm.kelly_size(0.60, 0.65, "buy_yes", bankroll=1000.0)
        assert size == 0.0

    def test_kelly_buy_no_positive(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """For buy_no: p=1-0.40=0.60, c=1-0.65=0.35 -> positive Kelly."""
        rm = RiskManager(risk_config, mock_storage)
        size = rm.kelly_size(0.40, 0.65, "buy_no", bankroll=1000.0)
        assert size > 0.0

    def test_kelly_skip_returns_zero(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """'skip' side always returns 0 without performing any calculation."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.kelly_size(0.50, 0.50, "skip", 1000.0) == 0.0

    def test_kelly_boundary_price_zero(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """c=0 is invalid (free shares) -> guard returns 0."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.kelly_size(0.50, 0.0, "buy_yes", 1000.0) == 0.0

    def test_kelly_boundary_price_one(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """c=1 means certainty already priced in -> division by zero guard returns 0."""
        rm = RiskManager(risk_config, mock_storage)
        assert rm.kelly_size(0.50, 1.0, "buy_yes", 1000.0) == 0.0

    def test_kelly_scales_with_bankroll(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Doubling the bankroll should double the bet size (below cap)."""
        rm = RiskManager(risk_config, mock_storage)
        size_1000 = rm.kelly_size(0.75, 0.65, "buy_yes", bankroll=1000.0)
        size_2000 = rm.kelly_size(0.75, 0.65, "buy_yes", bankroll=2000.0)
        assert size_2000 == pytest.approx(size_1000 * 2, rel=0.01)

    def test_kelly_buy_no_exact_value(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """p=0.60, c=0.35 -> raw=(0.60-0.35)/(1-0.35)=0.3846, quarter=0.0962, bet=$96.15."""
        rm = RiskManager(risk_config, mock_storage)
        # buy_no with estimated_prob=0.40, market_price=0.65
        # p = 1-0.40 = 0.60, c = 1-0.65 = 0.35
        # raw = (0.60-0.35)/(0.65) = 0.3846
        # quarter = 0.0962, bet = 96.15 (under 100 cap)
        size = rm.kelly_size(0.40, 0.65, "buy_no", bankroll=1000.0)
        assert size == pytest.approx(96.15, rel=0.01)


# ---------------------------------------------------------------------------
# bayesian_update
# ---------------------------------------------------------------------------


class TestBayesianUpdate:
    """Bayesian probability update via likelihood ratio."""

    def test_strong_evidence_raises_probability(self) -> None:
        """LR > 1 means evidence supports the hypothesis -> posterior > prior."""
        posterior = RiskManager.bayesian_update(0.50, 3.0)
        assert posterior > 0.50

    def test_weak_evidence_lowers_probability(self) -> None:
        """LR < 1 means evidence undermines the hypothesis -> posterior < prior."""
        posterior = RiskManager.bayesian_update(0.50, 0.33)
        assert posterior < 0.50

    def test_neutral_evidence_unchanged(self) -> None:
        """LR = 1 means no information -> posterior equals prior."""
        posterior = RiskManager.bayesian_update(0.50, 1.0)
        assert posterior == pytest.approx(0.50)

    def test_extreme_evidence_clamped_at_upper_bound(self) -> None:
        """Very strong evidence on a near-certain prior is clamped to 0.99."""
        posterior = RiskManager.bayesian_update(0.99, 100.0)
        assert posterior <= 0.99

    def test_extreme_evidence_clamped_at_lower_bound(self) -> None:
        """Very weak evidence on a near-zero prior is clamped to 0.01."""
        posterior = RiskManager.bayesian_update(0.01, 0.001)
        assert posterior >= 0.01

    def test_zero_or_negative_lr_returns_prior(self) -> None:
        """Non-positive likelihood ratio is undefined; prior is returned unchanged."""
        assert RiskManager.bayesian_update(0.60, 0.0) == 0.60
        assert RiskManager.bayesian_update(0.60, -1.0) == 0.60

    def test_high_prior_with_strong_evidence(self) -> None:
        """Prior 0.80, LR=5 -> numerator=4.0, denom=4.2 -> ~0.952, clamped to 0.952."""
        posterior = RiskManager.bayesian_update(0.80, 5.0)
        expected = (5.0 * 0.80) / (5.0 * 0.80 + 0.20)
        assert posterior == pytest.approx(expected, rel=0.001)


# ---------------------------------------------------------------------------
# log_return
# ---------------------------------------------------------------------------


class TestLogReturn:
    """Natural log return computation."""

    def test_doubling_gives_log_2(self) -> None:
        """Price doubles (0.50 -> 1.00) -> ln(2) ≈ 0.693."""
        assert RiskManager.log_return(0.50, 1.00) == pytest.approx(math.log(2))

    def test_halving_gives_negative_log_2(self) -> None:
        """Price halves (1.00 -> 0.50) -> ln(0.5) ≈ -0.693."""
        assert RiskManager.log_return(1.00, 0.50) == pytest.approx(math.log(0.5))

    def test_unchanged_price_gives_zero(self) -> None:
        """Same entry and exit price -> ln(1) = 0.0."""
        assert RiskManager.log_return(0.65, 0.65) == pytest.approx(0.0)

    def test_zero_entry_price_returns_zero(self) -> None:
        """Guard against division by zero for entry_price = 0."""
        assert RiskManager.log_return(0.0, 1.0) == 0.0

    def test_zero_exit_price_returns_zero(self) -> None:
        """Guard for exit_price = 0 (log of zero is undefined)."""
        assert RiskManager.log_return(1.0, 0.0) == 0.0

    def test_negative_price_returns_zero(self) -> None:
        """Negative prices are nonsensical; guard returns 0."""
        assert RiskManager.log_return(-0.5, 1.0) == 0.0


# ---------------------------------------------------------------------------
# check_portfolio_limits (async)
# ---------------------------------------------------------------------------


class TestPortfolioLimits:
    """Portfolio-wide risk gate enforcement."""

    @pytest.mark.asyncio
    async def test_allows_when_under_all_limits(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Empty portfolio, healthy bankroll, no daily loss -> permit trade."""
        mock_storage.get_open_positions.return_value = []
        mock_storage.get_bankroll.return_value = 1000.0
        mock_storage.get_daily_pnl.return_value = []
        rm = RiskManager(risk_config, mock_storage)
        assert await rm.check_portfolio_limits() is True

    @pytest.mark.asyncio
    async def test_blocks_at_max_positions(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """10 open positions at the limit -> reject new trade."""
        positions = [
            Position(
                id=i,
                condition_id=f"cond_{i}",
                token_id=f"tok_{i}",
                side="buy_yes",
                entry_price=0.50,
                size=10.0,
            )
            for i in range(10)
        ]
        mock_storage.get_open_positions.return_value = positions
        rm = RiskManager(risk_config, mock_storage)
        assert await rm.check_portfolio_limits() is False

    @pytest.mark.asyncio
    async def test_blocks_when_exposure_exceeds_limit(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Total exposure > 50% of bankroll -> reject new trade."""
        # Each position: size=200, entry_price=0.50 -> exposure = 100
        # 6 positions -> total exposure = 600 -> 600/1000 = 60% > 50%
        positions = [
            Position(
                id=i,
                condition_id=f"cond_{i}",
                token_id=f"tok_{i}",
                side="buy_yes",
                entry_price=0.50,
                size=200.0,
            )
            for i in range(6)
        ]
        mock_storage.get_open_positions.return_value = positions
        mock_storage.get_bankroll.return_value = 1000.0
        mock_storage.get_daily_pnl.return_value = []
        rm = RiskManager(risk_config, mock_storage)
        assert await rm.check_portfolio_limits() is False

    @pytest.mark.asyncio
    async def test_daily_loss_triggers_halt(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Daily loss > 5% of bankroll -> reject and set halt flag."""
        mock_storage.get_open_positions.return_value = []
        mock_storage.get_bankroll.return_value = 1000.0
        mock_storage.get_daily_pnl.return_value = [
            DailyPnL(
                date="2026-03-25",
                realized_pnl=-60.0,  # -6% > -5% threshold
                unrealized_pnl=0.0,
                total_trades=5,
                win_count=1,
                bankroll=940.0,
            )
        ]
        rm = RiskManager(risk_config, mock_storage)
        result = await rm.check_portfolio_limits()
        assert result is False
        assert rm.halt is True

    @pytest.mark.asyncio
    async def test_halt_flag_not_set_for_other_rejections(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Max positions rejection must NOT set the halt flag."""
        positions = [
            Position(
                id=i,
                condition_id=f"cond_{i}",
                token_id=f"tok_{i}",
                side="buy_yes",
                entry_price=0.50,
                size=10.0,
            )
            for i in range(10)
        ]
        mock_storage.get_open_positions.return_value = positions
        rm = RiskManager(risk_config, mock_storage)
        await rm.check_portfolio_limits()
        assert rm.halt is False

    @pytest.mark.asyncio
    async def test_daily_loss_exactly_at_threshold_is_allowed(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """Loss exactly equal to 5% limit: -50/1000 = -0.05; passes (not < -0.05)."""
        mock_storage.get_open_positions.return_value = []
        mock_storage.get_bankroll.return_value = 1000.0
        mock_storage.get_daily_pnl.return_value = [
            DailyPnL(
                date="2026-03-25",
                realized_pnl=-50.0,  # exactly -5%
                unrealized_pnl=0.0,
                total_trades=3,
                win_count=1,
                bankroll=950.0,
            )
        ]
        rm = RiskManager(risk_config, mock_storage)
        result = await rm.check_portfolio_limits()
        assert result is True
        assert rm.halt is False

    @pytest.mark.asyncio
    async def test_reset_halt_clears_flag(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """reset_halt() should clear a previously set halt flag."""
        mock_storage.get_open_positions.return_value = []
        mock_storage.get_bankroll.return_value = 1000.0
        mock_storage.get_daily_pnl.return_value = [
            DailyPnL(
                date="2026-03-25",
                realized_pnl=-60.0,
                unrealized_pnl=0.0,
                total_trades=5,
                win_count=1,
                bankroll=940.0,
            )
        ]
        rm = RiskManager(risk_config, mock_storage)
        await rm.check_portfolio_limits()
        assert rm.halt is True
        rm.reset_halt()
        assert rm.halt is False

    @pytest.mark.asyncio
    async def test_zero_bankroll_blocks_immediately(
        self, risk_config: RiskConfig, mock_storage: AsyncMock
    ) -> None:
        """A zero bankroll cannot support any exposure check -> reject."""
        mock_storage.get_open_positions.return_value = []
        mock_storage.get_bankroll.return_value = 0.0
        rm = RiskManager(risk_config, mock_storage)
        assert await rm.check_portfolio_limits() is False
