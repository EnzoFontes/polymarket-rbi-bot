"""Math engine for EV calculation, Kelly sizing, Bayesian updating, and portfolio risk controls."""

from __future__ import annotations

import math

from loguru import logger

from config.settings import RiskConfig
from data.storage import Storage


class RiskManager:
    """EV calculation, Kelly sizing, and portfolio risk controls.

    Args:
        config: Risk management parameters (kelly fraction, EV threshold, etc.).
        storage: Async SQLite storage for querying positions and PnL.
    """

    def __init__(self, config: RiskConfig, storage: Storage) -> None:
        self.config = config
        self.storage = storage
        self._halt: bool = False

    # ------------------------------------------------------------------
    # EV and side selection
    # ------------------------------------------------------------------

    def calculate_ev(
        self, estimated_prob: float, market_price: float, side: str
    ) -> float:
        """Calculate expected value of a binary market bet.

        For buy_yes: cost is market_price, win prob is estimated_prob.
            EV = estimated_prob - market_price

        For buy_no: cost is (1 - market_price), win prob is (1 - estimated_prob).
            EV = (1 - estimated_prob) - (1 - market_price)

        Args:
            estimated_prob: Claude's estimated YES probability (0–1).
            market_price: Current market YES price (0–1).
            side: ``"buy_yes"`` or ``"buy_no"``.

        Returns:
            Expected value as a fraction; positive means edge exists.
        """
        if side == "buy_yes":
            return estimated_prob - market_price
        elif side == "buy_no":
            return (1.0 - estimated_prob) - (1.0 - market_price)
        return 0.0

    def determine_side(self, estimated_prob: float, market_price_yes: float) -> str:
        """Determine which side to bet on, or skip if no positive EV.

        Computes EV for both sides and picks the one that clears the
        configured ``ev_threshold``. If neither clears it, returns ``"skip"``.

        Args:
            estimated_prob: Claude's estimated YES probability (0–1).
            market_price_yes: Current market YES price (0–1).

        Returns:
            ``"buy_yes"``, ``"buy_no"``, or ``"skip"``.
        """
        ev_yes = self.calculate_ev(estimated_prob, market_price_yes, "buy_yes")
        ev_no = self.calculate_ev(estimated_prob, market_price_yes, "buy_no")

        if ev_yes >= self.config.ev_threshold:
            return "buy_yes"
        elif ev_no >= self.config.ev_threshold:
            return "buy_no"
        return "skip"

    # ------------------------------------------------------------------
    # Kelly sizing
    # ------------------------------------------------------------------

    def kelly_size(
        self,
        estimated_prob: float,
        market_price: float,
        side: str,
        bankroll: float,
    ) -> float:
        """Quarter Kelly position sizing for binary markets.

        Kelly fraction: f* = (p - c) / (1 - c)
        where p = win probability, c = cost per share.

        For buy_yes: p = estimated_prob, c = market_price
        For buy_no: p = 1 - estimated_prob, c = 1 - market_price

        The raw fraction is scaled by ``config.kelly_fraction`` (0.25) and
        capped at ``config.max_position_pct * bankroll``.

        Args:
            estimated_prob: Claude's estimated YES probability (0–1).
            market_price: Current market YES price (0–1).
            side: ``"buy_yes"`` or ``"buy_no"``.
            bankroll: Total available capital in USD.

        Returns:
            Dollar amount to bet (>= 0). Returns 0.0 when Kelly is negative
            or inputs are invalid.
        """
        if side == "buy_yes":
            p, c = estimated_prob, market_price
        elif side == "buy_no":
            p, c = 1.0 - estimated_prob, 1.0 - market_price
        else:
            return 0.0

        if c <= 0.0 or c >= 1.0:
            return 0.0

        kelly_raw = (p - c) / (1.0 - c)
        if kelly_raw <= 0.0:
            return 0.0

        kelly_quarter = kelly_raw * self.config.kelly_fraction  # 0.25
        max_bet = bankroll * self.config.max_position_pct
        bet_amount = min(kelly_quarter * bankroll, max_bet)

        return round(max(bet_amount, 0.0), 2)

    # ------------------------------------------------------------------
    # Bayesian updating
    # ------------------------------------------------------------------

    @staticmethod
    def bayesian_update(prior: float, likelihood_ratio: float) -> float:
        """Update a probability estimate with new evidence via Bayes' rule.

        Posterior = (lr * prior) / (lr * prior + (1 - prior))
        where lr = P(E|H) / P(E|~H).

        Result is clamped to [0.01, 0.99] to avoid degenerate probabilities.

        Args:
            prior: Prior probability of the hypothesis (0–1).
            likelihood_ratio: Ratio P(E|H) / P(E|not-H); values > 1 push
                probability up, values < 1 push it down.

        Returns:
            Updated posterior probability in [0.01, 0.99].
        """
        if likelihood_ratio <= 0.0:
            return prior
        numerator = likelihood_ratio * prior
        denominator = numerator + (1.0 - prior)
        if denominator == 0.0:
            return prior
        return max(0.01, min(0.99, numerator / denominator))

    # ------------------------------------------------------------------
    # Log return
    # ------------------------------------------------------------------

    @staticmethod
    def log_return(entry_price: float, exit_price: float) -> float:
        """Compute the natural log return of a trade.

        log_return = ln(exit_price / entry_price)

        Args:
            entry_price: Price at which the position was opened (> 0).
            exit_price: Price at which the position was closed (> 0).

        Returns:
            Natural log return; 0.0 if either price is non-positive.
        """
        if entry_price <= 0.0 or exit_price <= 0.0:
            return 0.0
        return math.log(exit_price / entry_price)

    # ------------------------------------------------------------------
    # Portfolio risk controls
    # ------------------------------------------------------------------

    async def check_portfolio_limits(self) -> bool:
        """Check portfolio-wide risk constraints before allowing a new trade.

        Enforces three limits in order:
        1. Max open positions.
        2. Max total exposure as a fraction of bankroll.
        3. Daily loss halt.

        Sets ``self._halt = True`` permanently if the daily loss limit is
        breached (caller must invoke :meth:`reset_halt` at day rollover).

        Returns:
            ``True`` if a new trade is permitted, ``False`` otherwise.
        """
        positions = await self.storage.get_open_positions()

        # 1. Max positions check
        if len(positions) >= self.config.max_positions:
            logger.warning(f"Max positions ({self.config.max_positions}) reached")
            return False

        # 2. Total exposure check
        bankroll = await self.storage.get_bankroll()
        if bankroll <= 0.0:
            return False

        total_exposure = sum(p.size * p.entry_price for p in positions)
        if total_exposure / bankroll > self.config.max_total_exposure:
            logger.warning(
                f"Max exposure ({self.config.max_total_exposure:.0%}) exceeded: "
                f"current={total_exposure / bankroll:.0%}"
            )
            return False

        # 3. Daily loss halt check
        daily_pnl = await self.storage.get_daily_pnl(days=1)
        if daily_pnl:
            daily_loss = daily_pnl[0].realized_pnl
            if daily_loss / bankroll < -self.config.max_daily_loss_pct:
                logger.error(
                    f"Daily loss limit hit: {daily_loss:.2f} "
                    f"({daily_loss / bankroll:.1%} of bankroll)"
                )
                self._halt = True
                return False

        return True

    @property
    def halt(self) -> bool:
        """Whether the bot has been halted due to exceeding the daily loss limit."""
        return self._halt

    def reset_halt(self) -> None:
        """Reset the halt flag.

        Typically called at the start of a new trading day after the daily
        loss counter has been rolled over.
        """
        self._halt = False
        logger.info("Daily loss halt reset")
