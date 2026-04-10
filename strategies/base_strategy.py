"""Abstract base class for all trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

from data.models import AnalysisResult, MarketData


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    All concrete strategies must implement :meth:`analyze`, which receives a
    :class:`~data.models.MarketData` snapshot and returns a fully-populated
    :class:`~data.models.AnalysisResult`.

    Note: EV and Kelly sizing are intentionally left to ``RiskManager``.
    Strategies are only responsible for producing a probability estimate and a
    confidence level. The caller fills in ``ev``, ``kelly_fraction``,
    ``recommended_side``, and ``recommended_size``.
    """

    @abstractmethod
    async def analyze(self, market: MarketData) -> AnalysisResult:
        """Analyze a market and return a trade recommendation.

        Args:
            market: Current market snapshot.

        Returns:
            An :class:`~data.models.AnalysisResult` with at minimum
            ``probability``, ``confidence``, and ``reasoning`` set.
            ``ev``, ``kelly_fraction``, ``recommended_side``, and
            ``recommended_size`` may be placeholder values (``0.0`` /
            ``"pending"`` / ``"skip"``) when the caller is expected to
            fill them in.
        """
        ...
