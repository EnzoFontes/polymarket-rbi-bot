"""RSI Mean Reversion + VWAP strategy for overbought/oversold signals."""

from __future__ import annotations

import numpy as np
from loguru import logger

from data.models import AnalysisResult, MarketData
from strategies.base_strategy import BaseStrategy


class RSIMeanReversionStrategy(BaseStrategy):
    """RSI Mean Reversion + VWAP strategy for overbought/oversold signals.

    Secondary signal confirmer for the AI brain. Requires price (and optionally
    volume) history arrays. Until those feeds are available, :meth:`analyze`
    returns a neutral placeholder.

    Attributes:
        period: RSI look-back period (default 14).
        overbought: RSI level above which the market is considered overbought
            (default 70.0).
        oversold: RSI level below which the market is considered oversold
            (default 30.0).
    """

    def __init__(
        self,
        period: int = 14,
        overbought: float = 70.0,
        oversold: float = 30.0,
    ) -> None:
        """Initialise RSI parameters.

        Args:
            period: RSI look-back period.
            overbought: Threshold above which the asset is considered
                overbought; signals a potential short/NO entry.
            oversold: Threshold below which the asset is considered
                oversold; signals a potential long/YES entry.
        """
        self.period = period
        self.overbought = overbought
        self.oversold = oversold

    @staticmethod
    def compute_rsi(prices: np.ndarray, period: int) -> np.ndarray:
        """Compute RSI from a price array using Wilder's smoothing.

        The first ``period - 1`` values in the returned array are ``NaN``
        because there is no valid average gain/loss yet.

        Args:
            prices: 1-D price array (chronological order).
            period: Look-back period.

        Returns:
            RSI array of length ``len(prices) - 1`` (one element per
            price-change bar), with leading ``NaN`` values.
        """
        deltas = np.diff(prices)
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)

        avg_gain = np.empty(len(deltas))
        avg_loss = np.empty(len(deltas))

        # Seed with NaN for the warm-up window
        avg_gain[: period - 1] = np.nan
        avg_loss[: period - 1] = np.nan

        # Initial simple average over the first window
        avg_gain[period - 1] = np.mean(gains[:period])
        avg_loss[period - 1] = np.mean(losses[:period])

        # Wilder's smoothed moving average for subsequent bars
        for i in range(period, len(deltas)):
            avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i]) / period
            avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i]) / period

        rs = avg_gain / np.where(avg_loss == 0, 1e-10, avg_loss)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        return rsi

    @staticmethod
    def compute_vwap(prices: np.ndarray, volumes: np.ndarray) -> np.ndarray:
        """Compute Volume-Weighted Average Price.

        Args:
            prices: 1-D price array (chronological order).
            volumes: 1-D volume array aligned with ``prices``.

        Returns:
            Cumulative VWAP array of the same length as ``prices``.
        """
        cumulative_pv = np.cumsum(prices * volumes)
        cumulative_vol = np.cumsum(volumes)
        return cumulative_pv / np.where(cumulative_vol == 0, 1e-10, cumulative_vol)

    def get_signal(self, prices: np.ndarray) -> str:
        """Get a mean-reversion signal from the latest RSI value.

        Requires at least ``period + 2`` price points to produce a valid RSI.
        Returns ``"neutral"`` if the series is too short or the last RSI is
        ``NaN``.

        Args:
            prices: 1-D price array (chronological order).

        Returns:
            One of ``"overbought"``, ``"oversold"``, or ``"neutral"``.
        """
        min_required = self.period + 2
        if len(prices) < min_required:
            logger.debug(
                f"RSI: need {min_required} prices, got {len(prices)} — neutral"
            )
            return "neutral"

        rsi = self.compute_rsi(prices, self.period)
        current_rsi = rsi[-1]

        if np.isnan(current_rsi):
            return "neutral"
        if current_rsi >= self.overbought:
            return "overbought"
        if current_rsi <= self.oversold:
            return "oversold"
        return "neutral"

    async def analyze(self, market: MarketData) -> AnalysisResult:
        """Analyze market using RSI. Requires price history.

        Price history is not carried inside :class:`~data.models.MarketData`.
        Until a price-history feed is integrated, this returns a neutral
        placeholder so the caller can still proceed with the AI primary signal.

        Args:
            market: Current market snapshot.

        Returns:
            A neutral :class:`~data.models.AnalysisResult` with
            ``recommended_side="skip"`` and ``confidence="low"``.
        """
        logger.debug(
            f"RSI analyze called for {market.condition_id} — "
            "no price history available, returning neutral"
        )
        return AnalysisResult(
            condition_id=market.condition_id,
            probability=0.5,
            confidence="low",
            reasoning="RSI requires price history data not yet available",
            market_price=market.last_price_yes,
            ev=0.0,
            kelly_fraction=0.0,
            recommended_side="skip",
            recommended_size=0.0,
        )
