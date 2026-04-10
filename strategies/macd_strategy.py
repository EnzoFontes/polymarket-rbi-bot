"""MACD Histogram (3/15/3) strategy for momentum confirmation."""

from __future__ import annotations

import numpy as np
from loguru import logger

from data.models import AnalysisResult, MarketData
from strategies.base_strategy import BaseStrategy


class MACDStrategy(BaseStrategy):
    """MACD Histogram strategy (3/15/3) for momentum confirmation.

    This is a secondary signal confirmer, not a primary signal source.
    It operates on price history arrays when available; without that history
    :meth:`analyze` returns a neutral placeholder.

    Attributes:
        fast: Fast EMA period (default 3).
        slow: Slow EMA period (default 15).
        signal: Signal line EMA period (default 3).
    """

    def __init__(
        self, fast: int = 3, slow: int = 15, signal: int = 3
    ) -> None:
        """Initialise MACD parameters.

        Args:
            fast: Fast EMA period.
            slow: Slow EMA period.
            signal: Signal line EMA period applied to the MACD line.
        """
        self.fast = fast
        self.slow = slow
        self.signal = signal

    @staticmethod
    def ema(data: np.ndarray, period: int) -> np.ndarray:
        """Compute Exponential Moving Average using the standard multiplier.

        Uses the standard smoothing factor ``alpha = 2 / (period + 1)``.
        The first value seeds the recursion (no warm-up burn-in).

        Args:
            data: 1-D price array (chronological order).
            period: EMA look-back period.

        Returns:
            EMA array of the same length as ``data``.
        """
        alpha = 2.0 / (period + 1)
        result = np.empty_like(data)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result

    def compute(
        self, prices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute MACD line, signal line, and histogram.

        Args:
            prices: 1-D price array (chronological order).

        Returns:
            Tuple of ``(macd_line, signal_line, histogram)``, each a 1-D
            array of the same length as ``prices``.
        """
        fast_ema = self.ema(prices, self.fast)
        slow_ema = self.ema(prices, self.slow)
        macd_line = fast_ema - slow_ema
        signal_line = self.ema(macd_line, self.signal)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    def get_signal(self, prices: np.ndarray) -> str:
        """Get a momentum signal from the MACD histogram.

        Requires at least ``slow + signal`` data points. Returns ``"neutral"``
        if the series is too short.

        Conditions:
        - **bullish**: histogram is positive *and* increasing bar-on-bar.
        - **bearish**: histogram is negative *and* decreasing bar-on-bar.
        - **neutral**: everything else.

        Args:
            prices: 1-D price array (chronological order).

        Returns:
            One of ``"bullish"``, ``"bearish"``, or ``"neutral"``.
        """
        min_required = self.slow + self.signal
        if len(prices) < min_required:
            logger.debug(
                f"MACD: need {min_required} prices, got {len(prices)} — neutral"
            )
            return "neutral"

        _, _, histogram = self.compute(prices)

        current = histogram[-1]
        previous = histogram[-2] if len(histogram) > 1 else 0.0

        if current > 0 and current > previous:
            return "bullish"
        if current < 0 and current < previous:
            return "bearish"
        return "neutral"

    async def analyze(self, market: MarketData) -> AnalysisResult:
        """Analyze market using MACD on price history.

        Price history is not carried inside :class:`~data.models.MarketData`
        (only the last tick is available). Until a price-history feed is
        integrated, this returns a neutral placeholder so the caller can still
        proceed with the AI estimate as the primary signal.

        Args:
            market: Current market snapshot.

        Returns:
            A neutral :class:`~data.models.AnalysisResult` with
            ``recommended_side="skip"`` and ``confidence="low"``.
        """
        logger.debug(
            f"MACD analyze called for {market.condition_id} — "
            "no price history available, returning neutral"
        )
        return AnalysisResult(
            condition_id=market.condition_id,
            probability=0.5,
            confidence="low",
            reasoning="MACD requires price history data not yet available",
            market_price=market.last_price_yes,
            ev=0.0,
            kelly_fraction=0.0,
            recommended_side="skip",
            recommended_size=0.0,
        )
