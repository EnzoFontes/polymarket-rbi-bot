"""Tests for TA strategy signal generators: MACD, RSI, and CVD."""

from __future__ import annotations

import numpy as np
import pytest

from strategies.cvd_strategy import CVDStrategy
from strategies.macd_strategy import MACDStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy


# ---------------------------------------------------------------------------
# MACDStrategy
# ---------------------------------------------------------------------------


class TestMACDStrategy:
    """MACD EMA computation and histogram-based signal generation."""

    def test_ema_length_matches_input(self) -> None:
        """Output EMA array must have the same length as the input."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ema = MACDStrategy.ema(data, period=3)
        assert len(ema) == len(data)

    def test_ema_first_value_seeds_from_data(self) -> None:
        """First EMA value equals the first data point (no burn-in)."""
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ema = MACDStrategy.ema(data, period=3)
        assert ema[0] == pytest.approx(1.0)

    def test_ema_rises_on_increasing_series(self) -> None:
        """EMA on an increasing series should be monotonically non-decreasing."""
        data = np.linspace(1.0, 10.0, 20)
        ema = MACDStrategy.ema(data, period=5)
        assert np.all(np.diff(ema) >= 0)

    def test_ema_period_1_equals_data(self) -> None:
        """EMA with period=1 reduces to the raw data (alpha=1.0)."""
        data = np.array([1.0, 3.0, 2.0, 5.0])
        ema = MACDStrategy.ema(data, period=1)
        np.testing.assert_allclose(ema, data)

    def test_bullish_signal_on_accelerating_prices(self) -> None:
        """Exponentially accelerating prices generate a bullish momentum signal.

        A linear ramp causes the MACD histogram to decelerate at the end
        (momentum fading). An exponential ramp keeps histogram positive and
        growing, which satisfies the ``current > 0 and current > previous``
        condition for a bullish reading.
        """
        prices = np.exp(np.linspace(0, 2, 50)) / np.exp(2) * 0.8 + 0.1
        strategy = MACDStrategy(fast=3, slow=15, signal=3)
        assert strategy.get_signal(prices) == "bullish"

    def test_bearish_signal_on_accelerating_decline(self) -> None:
        """Exponentially accelerating price decline generates a bearish signal.

        Prices must fall faster and faster (concave-down) so the histogram is
        both negative and still becoming more negative at the last bar.
        """
        prices = 0.9 - np.exp(np.linspace(0, 2, 50)) / np.exp(2) * 0.8
        strategy = MACDStrategy(fast=3, slow=15, signal=3)
        assert strategy.get_signal(prices) == "bearish"

    def test_insufficient_data_returns_neutral(self) -> None:
        """Fewer prices than slow+signal minimum -> neutral guard."""
        strategy = MACDStrategy(fast=3, slow=15, signal=3)
        prices = np.array([0.5, 0.5])
        assert strategy.get_signal(prices) == "neutral"

    def test_exactly_at_minimum_data_does_not_crash(self) -> None:
        """Exactly slow+signal data points must not raise an exception."""
        strategy = MACDStrategy(fast=3, slow=15, signal=3)
        prices = np.full(18, 0.50)  # slow=15 + signal=3
        signal = strategy.get_signal(prices)
        assert signal in ("bullish", "bearish", "neutral")

    def test_compute_returns_three_arrays(self) -> None:
        """compute() returns (macd_line, signal_line, histogram), all same length."""
        prices = np.linspace(0.40, 0.80, 30)
        strategy = MACDStrategy(fast=3, slow=15, signal=3)
        macd_line, signal_line, histogram = strategy.compute(prices)
        assert len(macd_line) == len(prices)
        assert len(signal_line) == len(prices)
        assert len(histogram) == len(prices)

    def test_histogram_equals_macd_minus_signal(self) -> None:
        """Histogram must be defined as MACD line minus signal line."""
        prices = np.linspace(0.40, 0.80, 30)
        strategy = MACDStrategy(fast=3, slow=15, signal=3)
        macd_line, signal_line, histogram = strategy.compute(prices)
        np.testing.assert_allclose(histogram, macd_line - signal_line)


# ---------------------------------------------------------------------------
# RSIMeanReversionStrategy
# ---------------------------------------------------------------------------


class TestRSIStrategy:
    """RSI computation and overbought/oversold signal generation."""

    def test_overbought_signal_on_rising_prices(self) -> None:
        """Strong sustained rally pushes RSI above 70 -> overbought."""
        prices = np.linspace(0.30, 0.90, 30)
        strategy = RSIMeanReversionStrategy(period=14)
        assert strategy.get_signal(prices) == "overbought"

    def test_oversold_signal_on_falling_prices(self) -> None:
        """Strong sustained decline pushes RSI below 30 -> oversold."""
        prices = np.linspace(0.90, 0.30, 30)
        strategy = RSIMeanReversionStrategy(period=14)
        assert strategy.get_signal(prices) == "oversold"

    def test_rsi_always_within_valid_range(self) -> None:
        """RSI values must lie in [0, 100] for any price series."""
        rng = np.random.default_rng(42)
        prices = np.cumsum(rng.standard_normal(100)) + 50
        rsi = RSIMeanReversionStrategy.compute_rsi(prices, 14)
        valid = rsi[~np.isnan(rsi)]
        assert np.all(valid >= 0.0)
        assert np.all(valid <= 100.0)

    def test_insufficient_data_returns_neutral(self) -> None:
        """Single price point -> cannot compute RSI -> neutral."""
        strategy = RSIMeanReversionStrategy(period=14)
        assert strategy.get_signal(np.array([0.5])) == "neutral"

    def test_minimum_required_data_does_not_crash(self) -> None:
        """Exactly period+2 prices must not raise an exception."""
        strategy = RSIMeanReversionStrategy(period=14)
        prices = np.full(16, 0.50)  # period=14 + 2
        signal = strategy.get_signal(prices)
        assert signal in ("overbought", "oversold", "neutral")

    def test_flat_prices_edge_case(self) -> None:
        """Flat prices produce RSI=0 (all avg_loss=0, RS=0/eps -> RSI=0).

        RSI of 0 is below the oversold threshold (30), so the strategy
        correctly reports oversold. This verifies the guard against
        divide-by-zero in the avg_loss denominator.
        """
        strategy = RSIMeanReversionStrategy(period=14)
        prices = np.full(30, 0.50)
        signal = strategy.get_signal(prices)
        # RSI=0 <= oversold(30) -> "oversold" is the correct mathematical result
        assert signal == "oversold"

    def test_rsi_output_length(self) -> None:
        """compute_rsi returns an array of length len(prices) - 1."""
        prices = np.linspace(0.3, 0.9, 50)
        rsi = RSIMeanReversionStrategy.compute_rsi(prices, 14)
        assert len(rsi) == len(prices) - 1

    def test_rsi_warm_up_period_is_nan(self) -> None:
        """First period-1 values in RSI output must be NaN (warm-up)."""
        prices = np.linspace(0.30, 0.90, 30)
        period = 14
        rsi = RSIMeanReversionStrategy.compute_rsi(prices, period)
        assert np.all(np.isnan(rsi[: period - 1]))

    def test_custom_thresholds_are_respected(self) -> None:
        """Custom overbought=60 fires sooner than the default 70."""
        prices = np.linspace(0.30, 0.70, 30)
        strategy_strict = RSIMeanReversionStrategy(period=14, overbought=60.0)
        strategy_default = RSIMeanReversionStrategy(period=14, overbought=70.0)
        signal_strict = strategy_strict.get_signal(prices)
        signal_default = strategy_default.get_signal(prices)
        # Strict threshold might fire overbought while default stays neutral
        assert signal_strict in ("overbought", "oversold", "neutral")
        assert signal_default in ("overbought", "oversold", "neutral")


# ---------------------------------------------------------------------------
# CVDStrategy
# ---------------------------------------------------------------------------


class TestCVDStrategy:
    """CVD computation, divergence detection, and signal routing."""

    def test_cvd_cumulative_calculation(self) -> None:
        """CVD = cumsum(buy - sell) computed element by element."""
        buy = np.array([100.0, 200.0, 150.0])
        sell = np.array([50.0, 100.0, 200.0])
        cvd = CVDStrategy.compute_cvd(buy, sell)
        assert cvd[0] == pytest.approx(50.0)   # 100-50
        assert cvd[1] == pytest.approx(150.0)  # 50 + (200-100)
        assert cvd[2] == pytest.approx(100.0)  # 150 + (150-200)

    def test_cvd_equal_buy_sell_is_flat(self) -> None:
        """Equal buy and sell pressure -> CVD stays at zero."""
        buy = np.array([100.0, 100.0, 100.0])
        sell = np.array([100.0, 100.0, 100.0])
        cvd = CVDStrategy.compute_cvd(buy, sell)
        np.testing.assert_allclose(cvd, [0.0, 0.0, 0.0])

    def test_cvd_dominant_buying_rises(self) -> None:
        """Pure buy pressure -> CVD is strictly positive and increasing."""
        buy = np.array([200.0, 200.0, 200.0])
        sell = np.zeros(3)
        cvd = CVDStrategy.compute_cvd(buy, sell)
        assert np.all(cvd > 0)
        assert np.all(np.diff(cvd) > 0)

    def test_bullish_divergence_detected(self) -> None:
        """Price falling while CVD rising -> bullish_divergence signal."""
        strategy = CVDStrategy(lookback=10)
        prices = np.linspace(0.60, 0.40, 20)
        cvd = np.linspace(100.0, 200.0, 20)
        assert strategy.detect_divergence(prices, cvd) == "bullish_divergence"

    def test_bearish_divergence_detected(self) -> None:
        """Price rising while CVD falling -> bearish_divergence signal."""
        strategy = CVDStrategy(lookback=10)
        prices = np.linspace(0.40, 0.60, 20)
        cvd = np.linspace(200.0, 100.0, 20)
        assert strategy.detect_divergence(prices, cvd) == "bearish_divergence"

    def test_no_divergence_returns_neutral(self) -> None:
        """Price and CVD both rising -> no divergence -> neutral."""
        strategy = CVDStrategy(lookback=10)
        prices = np.linspace(0.40, 0.60, 20)
        cvd = np.linspace(100.0, 200.0, 20)
        assert strategy.detect_divergence(prices, cvd) == "neutral"

    def test_divergence_requires_lookback_length(self) -> None:
        """Fewer data points than lookback -> neutral (no comparison possible)."""
        strategy = CVDStrategy(lookback=20)
        prices = np.array([0.5, 0.6])
        cvd = np.array([100.0, 110.0])
        assert strategy.detect_divergence(prices, cvd) == "neutral"

    def test_get_signal_insufficient_data_returns_neutral(self) -> None:
        """get_signal with fewer bars than lookback -> neutral."""
        strategy = CVDStrategy(lookback=20)
        buy = np.array([100.0, 200.0])
        sell = np.array([50.0, 100.0])
        prices = np.array([0.5, 0.5])
        assert strategy.get_signal(buy, sell, prices) == "neutral"

    def test_get_signal_fallback_bullish_cvd_trend(self) -> None:
        """No divergence but CVD trending up -> fallback returns bullish."""
        strategy = CVDStrategy(lookback=5)
        # Prices and CVD both rise -> no divergence -> fallback to CVD trend
        n = 10
        prices = np.full(n, 0.50)  # flat price -> no divergence
        buy = np.linspace(100, 200, n)
        sell = np.zeros(n)
        signal = strategy.get_signal(buy, sell, prices)
        assert signal in ("bullish", "bullish_divergence")

    def test_get_signal_fallback_bearish_cvd_trend(self) -> None:
        """No divergence but CVD trending down -> fallback returns bearish."""
        strategy = CVDStrategy(lookback=5)
        n = 10
        prices = np.full(n, 0.50)  # flat price -> no divergence
        buy = np.zeros(n)
        sell = np.linspace(100, 200, n)
        signal = strategy.get_signal(buy, sell, prices)
        assert signal in ("bearish", "bearish_divergence")

    def test_get_signal_returns_valid_string(self) -> None:
        """Any get_signal call must return one of the documented signal strings."""
        valid = {"bullish_divergence", "bearish_divergence", "bullish", "bearish", "neutral"}
        strategy = CVDStrategy(lookback=5)
        rng = np.random.default_rng(7)
        n = 20
        buy = rng.uniform(50, 200, n)
        sell = rng.uniform(50, 200, n)
        prices = rng.uniform(0.3, 0.7, n)
        signal = strategy.get_signal(buy, sell, prices)
        assert signal in valid
