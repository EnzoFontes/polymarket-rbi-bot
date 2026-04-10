"""Standalone metric functions for evaluating prediction quality and trading performance."""

from __future__ import annotations

import math

import numpy as np


def sharpe_ratio(returns: list[float], periods: int = 365) -> float:
    """Compute the annualised Sharpe ratio.

    Args:
        returns: Sequence of period returns (e.g. daily profit / starting value).
        periods: Annualisation factor — 365 for daily, 252 for trading-day frequency.

    Returns:
        Annualised Sharpe ratio; 0.0 if fewer than 2 observations or zero std dev.
    """
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr))
    if std_r == 0:
        return 0.0
    return float(mean_r / std_r * math.sqrt(periods))


def max_drawdown(equity_curve: list[float]) -> float:
    """Maximum drawdown as a fraction in [0, 1].

    Args:
        equity_curve: Portfolio value at each time step, starting from the initial value.

    Returns:
        Maximum peak-to-trough drawdown fraction; 0.0 for an empty curve.
    """
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    max_dd = 0.0
    for value in equity_curve:
        if value > peak:
            peak = value
        dd = (peak - value) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
    return max_dd


def win_rate(trades: list[dict]) -> float:
    """Fraction of winning trades by positive P&L.

    Args:
        trades: List of trade dicts, each containing a ``"pnl"`` key.

    Returns:
        Win rate in [0, 1]; 0.0 for an empty list.
    """
    if not trades:
        return 0.0
    wins = sum(1 for t in trades if t.get("pnl", 0) > 0)
    return wins / len(trades)


def profit_factor(trades: list[dict]) -> float:
    """Gross profit divided by gross loss.

    Args:
        trades: List of trade dicts, each containing a ``"pnl"`` key.

    Returns:
        Profit factor; ``inf`` when there are no losing trades.
    """
    gross_profit = sum(t["pnl"] for t in trades if t.get("pnl", 0) > 0)
    gross_loss = abs(sum(t["pnl"] for t in trades if t.get("pnl", 0) < 0))
    return gross_profit / gross_loss if gross_loss > 0 else float("inf")


def brier_score(predictions: list[tuple[float, bool]]) -> float:
    """Brier score for probability calibration.

    Lower is better (0 = perfect). Defined as the mean squared error between
    predicted probabilities and binary outcomes.

    Args:
        predictions: List of ``(predicted_probability, actual_outcome)`` pairs.

    Returns:
        Mean squared error; 0.0 for an empty list.
    """
    if not predictions:
        return 0.0
    total = sum((p - float(o)) ** 2 for p, o in predictions)
    return total / len(predictions)


def calibration_curve(
    predictions: list[tuple[float, bool]], bins: int = 10
) -> dict:
    """Compute calibration curve: predicted probability vs actual frequency per bin.

    Populated bins only — empty bins are omitted from the output.

    Args:
        predictions: List of ``(predicted_probability, actual_outcome)`` pairs.
        bins: Number of equal-width probability bins between 0 and 1.

    Returns:
        Dict with keys ``"bin_centers"`` (list[float]), ``"actual_freq"``
        (list[float]), and ``"counts"`` (list[int]).
    """
    bin_edges = np.linspace(0, 1, bins + 1)
    bin_centers: list[float] = []
    actual_freqs: list[float] = []
    counts: list[int] = []

    for i in range(bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        in_bin = [(p, o) for p, o in predictions if lo <= p < hi]
        if not in_bin:
            continue
        center = (lo + hi) / 2
        freq = sum(float(o) for _, o in in_bin) / len(in_bin)
        bin_centers.append(center)
        actual_freqs.append(freq)
        counts.append(len(in_bin))

    return {"bin_centers": bin_centers, "actual_freq": actual_freqs, "counts": counts}


def expected_calibration_error(
    predictions: list[tuple[float, bool]], bins: int = 10
) -> float:
    """Expected Calibration Error (ECE).

    Weighted average of per-bin calibration errors, where the weight is the
    fraction of samples in each bin.

    Args:
        predictions: List of ``(predicted_probability, actual_outcome)`` pairs.
        bins: Number of equal-width bins for the calibration curve.

    Returns:
        ECE value in [0, 1]; 0.0 for an empty list or no populated bins.
    """
    cal = calibration_curve(predictions, bins)
    if not cal["counts"]:
        return 0.0
    total = sum(cal["counts"])
    ece = sum(
        cal["counts"][i] * abs(cal["bin_centers"][i] - cal["actual_freq"][i])
        for i in range(len(cal["counts"]))
    )
    return ece / total


def log_loss(predictions: list[tuple[float, bool]]) -> float:
    """Binary log loss (cross-entropy). Lower is better.

    Args:
        predictions: List of ``(predicted_probability, actual_outcome)`` pairs.

    Returns:
        Mean log loss per sample; 0.0 for an empty list.
    """
    if not predictions:
        return 0.0
    eps = 1e-15
    total = 0.0
    for p, o in predictions:
        p_clipped = max(eps, min(1 - eps, p))
        if o:
            total -= math.log(p_clipped)
        else:
            total -= math.log(1 - p_clipped)
    return total / len(predictions)
