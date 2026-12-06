"""Simulação vetorizada e validação histórica de um ponto de corte."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from .statistics import log_statistics, percentiles


@dataclass(frozen=True)
class Simulation:
    paths: np.ndarray
    seconds: float

    @property
    def final(self) -> np.ndarray:
        return self.paths[:, -1]


def simulate(p0: float, mean: float, std: float, draws: int, days: int, seed: int) -> Simulation:
    if not np.all(np.isfinite([p0, mean, std])) or p0 <= 0 or std < 0:
        raise ValueError("Preço e parâmetros de simulação inválidos.")
    if draws < 1 or days < 1 or seed < 0:
        raise ValueError("Quantidade, horizonte ou semente inválidos.")

    start = perf_counter()
    paths = np.random.default_rng(seed).standard_normal((draws, days), dtype=np.float64)
    paths *= std
    paths += mean
    np.cumsum(paths, axis=1, out=paths)
    np.exp(paths, out=paths)
    paths *= p0
    return Simulation(paths, perf_counter() - start)


def representative_paths(final: np.ndarray, groups: tuple[np.ndarray, ...], limit: int = 100) -> tuple[np.ndarray, ...]:
    """Seleciona posições espaçadas nos quantis internos de cada cenário."""
    selected = []
    for indices, budget in zip(groups, (limit // 5, limit - 2 * (limit // 5), limit // 5), strict=True):
        if len(indices) > budget:
            order = indices[np.argsort(final[indices], kind="stable")]
            positions = np.linspace(0, len(order) - 1, budget).round().astype(int)
            indices = order[positions]
        selected.append(indices)
    return tuple(selected)


@dataclass(frozen=True)
class Backtest:
    cutoff: pd.Timestamp
    observed_date: pd.Timestamp
    initial: float
    observed: float
    lower: float
    median: float
    upper: float
    empirical_rank: float


def historical_validation(close: pd.Series, returns: int, days: int, draws: int, seed: int) -> Backtest:
    cutoff_position = len(close) - 1 - days
    if cutoff_position < returns:
        raise ValueError("Histórico insuficiente para a janela de calibração e observação.")
    training = close.iloc[cutoff_position - returns:cutoff_position + 1]
    observed = float(close.iloc[-1])
    initial = float(training.iloc[-1])
    stats = log_statistics(training.to_numpy())
    final = simulate(initial, stats.mean, stats.std, draws, days, seed).final
    lower, _, median, _, upper = percentiles(final)
    return Backtest(training.index[-1], close.index[-1], initial, observed,
                    float(lower), float(median), float(upper), float(np.mean(final <= observed)))
