"""Cumulative Volume Delta (CVD) strategy for buy/sell pressure divergence."""

from __future__ import annotations

import numpy as np
from loguru import logger

from data.models import AnalysisResult, MarketData
from strategies.base_strategy import BaseStrategy


class CVDStrategy(BaseStrategy):
    """Cumulative Volume Delta strategy.

    Tracks the running difference between buy and sell volume. Divergences
    between CVD and price signal potential reversals and are used as a
    secondary signal confirmer alongside the AI primary signal.

    Attributes:
        lookback: Number of bars to consider when detecting divergence
            (default 20).
    """

    def __init__(self, lookback: int = 20) -> None:
        """Initialise CVD parameters.

        Args:
            lookback: Number of bars over which to measure divergence.
        """
        self.lookback = lookback

    @staticmethod
    def compute_cvd(
        buy_volumes: np.ndarray, sell_volumes: np.ndarray
    ) -> np.ndarray:
        """Compute Cumulative Volume Delta.

        CVD is the cumulative sum of ``buy_volume - sell_volume`` at each bar.
        A rising CVD alongside a falling price is a bullish divergence; a
        falling CVD alongside a rising price is a bearish divergence.

        Args:
            buy_volumes: 1-D array of buy volumes per bar.
            sell_volumes: 1-D array of sell volumes per bar, aligned with
                ``buy_volumes``.

        Returns:
            1-D CVD array of the same length as the input arrays.
        """
        delta = buy_volumes - sell_volumes
        return np.cumsum(delta)

    def detect_divergence(
        self, prices: np.ndarray, cvd: np.ndarray
    ) -> str:
        """Detect divergence between price and CVD over the lookback window.

        Compares the first-half mean vs. second-half mean for both price and
        CVD within the most recent ``lookback`` bars.

        - **Bullish divergence**: price falling while CVD rising (smart money
          absorbing supply).
        - **Bearish divergence**: price rising while CVD falling (distribution
          into strength).

        Returns ``"neutral"`` when either series is too short or no clear
        divergence is present.

        Args:
            prices: 1-D price array (chronological order).
            cvd: 1-D CVD array aligned with ``prices``.

        Returns:
            One of ``"bullish_divergence"``, ``"bearish_divergence"``, or
            ``"neutral"``.
        """
        if len(prices) < self.lookback or len(cvd) < self.lookback:
            return "neutral"

        recent_prices = prices[-self.lookback :]
        recent_cvd = cvd[-self.lookback :]

        mid = self.lookback // 2

        price_first_half = np.mean(recent_prices[:mid])
        price_second_half = np.mean(recent_prices[mid:])

        cvd_first_half = np.mean(recent_cvd[:mid])
        cvd_second_half = np.mean(recent_cvd[mid:])

        price_falling = price_second_half < price_first_half
        price_rising = price_second_half > price_first_half
        cvd_rising = cvd_second_half > cvd_first_half
        cvd_falling = cvd_second_half < cvd_first_half

        if price_falling and cvd_rising:
            return "bullish_divergence"
        if price_rising and cvd_falling:
            return "bearish_divergence"
        return "neutral"

    def get_signal(
        self,
        buy_volumes: np.ndarray,
        sell_volumes: np.ndarray,
        prices: np.ndarray,
    ) -> str:
        """Get the CVD signal combining divergence detection and raw trend.

        First attempts divergence detection. Falls back to a simple raw CVD
        trend comparison (first bar vs. last bar within the lookback window)
        when no divergence is found.

        Args:
            buy_volumes: 1-D array of buy volumes per bar.
            sell_volumes: 1-D array of sell volumes per bar.
            prices: 1-D price array aligned with the volume arrays.

        Returns:
            One of ``"bullish_divergence"``, ``"bearish_divergence"``,
            ``"bullish"``, ``"bearish"``, or ``"neutral"``.
        """
        if len(buy_volumes) < self.lookback:
            logger.debug(
                f"CVD: need {self.lookback} bars, got {len(buy_volumes)} — neutral"
            )
            return "neutral"

        cvd = self.compute_cvd(buy_volumes, sell_volumes)
        divergence = self.detect_divergence(prices, cvd)

        if divergence != "neutral":
            return divergence

        # Fallback: raw CVD trend over the lookback window
        recent = cvd[-self.lookback :]
        if recent[-1] > recent[0]:
            return "bullish"
        if recent[-1] < recent[0]:
            return "bearish"
        return "neutral"

    async def analyze(self, market: MarketData) -> AnalysisResult:
        """Analyze market using CVD. Requires volume history.

        Volume history is not carried inside :class:`~data.models.MarketData`.
        Until a volume-history feed is integrated, this returns a neutral
        placeholder so the caller can still proceed with the AI primary signal.

        Args:
            market: Current market snapshot.

        Returns:
            A neutral :class:`~data.models.AnalysisResult` with
            ``recommended_side="skip"`` and ``confidence="low"``.
        """
        logger.debug(
            f"CVD analyze called for {market.condition_id} — "
            "no volume history available, returning neutral"
        )
        return AnalysisResult(
            condition_id=market.condition_id,
            probability=0.5,
            confidence="low",
            reasoning="CVD requires volume history data not yet available",
            market_price=market.last_price_yes,
            ev=0.0,
            kelly_fraction=0.0,
            recommended_side="skip",
            recommended_size=0.0,
        )
