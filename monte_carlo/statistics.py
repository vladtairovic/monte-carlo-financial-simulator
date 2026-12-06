"""Estatísticas amostrais e resumos das trajetórias."""

from dataclasses import dataclass

import numpy as np


PERCENTILES = (5, 20, 50, 80, 95)
SCENARIOS = ("Pessimista", "Intermediário", "Otimista")


@dataclass(frozen=True)
class LogStatistics:
    returns: np.ndarray
    mean: float
    variance: float
    std: float


def log_statistics(prices: np.ndarray) -> LogStatistics:
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1 or prices.size < 3 or not np.all(np.isfinite(prices) & (prices > 0)):
        raise ValueError("São necessários pelo menos três preços positivos e finitos.")
    returns = np.diff(np.log(prices))
    mean = float(returns.mean())
    variance = float(np.var(returns, ddof=1))
    return LogStatistics(returns, mean, variance, float(np.sqrt(variance)))


def percentiles(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    return np.percentile(values, PERCENTILES, axis=axis, method="linear")


def scenario_indices(final: np.ndarray, p20: float, p80: float) -> tuple[np.ndarray, ...]:
    return (
        np.flatnonzero(final < p20),
        np.flatnonzero((final >= p20) & (final <= p80)),
        np.flatnonzero(final > p80),
    )


@dataclass(frozen=True)
class Scenario:
    name: str
    count: int
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    median: float | None = None
    mean_return: float | None = None


def summarize_scenarios(final: np.ndarray, groups: tuple[np.ndarray, ...], p0: float) -> list[Scenario]:
    scenarios = []
    for name, indices in zip(SCENARIOS, groups, strict=True):
        if not indices.size:
            scenarios.append(Scenario(name, 0))
            continue
        values = final[indices]
        mean = float(values.mean())
        scenarios.append(Scenario(name, values.size, float(values.min()), float(values.max()),
                                  mean, float(np.median(values)), mean / p0 - 1))
    return scenarios


def event_counts(final: np.ndarray, p0: float, target: float) -> dict[str, int]:
    return {
        "up": int(np.count_nonzero(final > p0)),
        "down": int(np.count_nonzero(final < p0)),
        "equal": int(np.count_nonzero(final == p0)),
        "up10": int(np.count_nonzero(final > p0 * 1.10)),
        "down10": int(np.count_nonzero(final < p0 * 0.90)),
        "target": int(np.count_nonzero(final >= target)),
    }
