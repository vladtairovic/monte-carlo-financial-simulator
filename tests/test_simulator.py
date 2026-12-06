import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from monte_carlo.charts import final_chart, history_chart, projection_chart, returns_chart
from monte_carlo.market_data import BACKUP, REQUIRED_CLOSES, MarketDataError, clean_closes, load_market, read_backup, save_backup
from monte_carlo.simulation import historical_validation, representative_paths, simulate
from monte_carlo.statistics import event_counts, log_statistics, percentiles, scenario_indices, summarize_scenarios


class StatisticsTests(unittest.TestCase):
    def test_log_returns_and_sample_statistics(self):
        prices = np.array([100.0, 110.0, 105.0, 120.0])
        expected = [math.log(current / previous) for previous, current in zip(prices[:-1], prices[1:])]
        mean = sum(expected) / len(expected)
        variance = sum((value - mean) ** 2 for value in expected) / (len(expected) - 1)
        stats = log_statistics(prices)
        np.testing.assert_allclose(stats.returns, expected, rtol=0, atol=1e-14)
        self.assertAlmostEqual(stats.mean, mean, places=14)
        self.assertAlmostEqual(stats.variance, variance, places=14)
        self.assertAlmostEqual(stats.std**2, stats.variance, places=14)
        with self.assertRaises(ValueError):
            log_statistics([100, 0, 100])

    def test_percentiles_scenarios_and_representative_paths(self):
        final = np.arange(1, 10_001, dtype=np.float64)
        q = percentiles(final)
        np.testing.assert_allclose(q, [500.95, 2000.8, 5000.5, 8000.2, 9500.05])
        self.assertTrue(np.all(np.diff(q) > 0))
        groups = scenario_indices(final, q[1], q[3])
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(len(final)))
        scenarios = summarize_scenarios(final, groups, 1000)
        self.assertEqual([scenario.count for scenario in scenarios], [2000, 6000, 2000])
        self.assertEqual((scenarios[0].minimum, scenarios[0].maximum), (1, 2000))
        self.assertEqual((scenarios[0].mean, scenarios[0].median), (1000.5, 1000.5))
        self.assertAlmostEqual(scenarios[0].mean_return, 0.0005)
        chosen = representative_paths(final, groups)
        self.assertEqual([len(group) for group in chosen], [20, 60, 20])
        for sample, group in zip(chosen, groups):
            self.assertTrue(np.isin(sample, group).all())

    def test_probability_partitions_and_price_thresholds(self):
        final = np.array([89.0, 90.0, 99.0, 100.0, 100.0, 110.0, 111.0])
        counts = event_counts(final, 100.0, 110.0)
        self.assertEqual(counts, {"up": 2, "down": 3, "equal": 2, "up10": 1, "down10": 1, "target": 2})
        self.assertEqual(sum(counts[key] for key in ("up", "down", "equal")), len(final))
        ties = np.full(100, 100.0)
        groups = scenario_indices(ties, 100, 100)
        self.assertEqual([len(group) for group in groups], [0, 100, 0])
        self.assertEqual(event_counts(ties, 100, 100)["equal"], 100)


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        today = pd.Timestamp.now(tz="UTC").normalize()
        cls.backup = read_backup(today)
        cls.close = cls.backup.close.iloc[-366:]
        cls.p0 = float(cls.close.iloc[-1])
        cls.stats = log_statistics(cls.close.to_numpy())

    def test_matrix_dimensions_seed_prefixes_and_recurrence(self):
        inputs = (self.p0, self.stats.mean, self.stats.std)
        first = simulate(*inputs, 10_000, 30, 42)
        same = simulate(*inputs, 10_000, 30, 42)
        other = simulate(*inputs, 100, 30, 43)
        np.testing.assert_array_equal(first.paths, same.paths)
        self.assertFalse(np.array_equal(other.paths, first.paths[:100]))
        for n in (100, 1000):
            np.testing.assert_array_equal(simulate(*inputs, n, 30, 42).paths, first.paths[:n])
        self.assertEqual(first.paths.shape, (10_000, 30))
        self.assertEqual(first.paths.dtype, np.float64)
        self.assertEqual(first.paths.nbytes, 2_400_000)
        self.assertTrue(np.all(first.paths > 0))
        self.assertGreater(first.seconds, 0)
        expected = []
        running = self.p0
        for shock in np.random.default_rng(42).standard_normal(30):
            running *= math.exp(self.stats.mean + self.stats.std * shock)
            expected.append(running)
        np.testing.assert_allclose(first.paths[0], expected, rtol=1e-13)

    def test_historical_validation_uses_only_calibration_dates(self):
        close = self.backup.close
        baseline = historical_validation(close, 365, 30, 10_000, 42)
        self.assertEqual((baseline.observed_date - baseline.cutoff).days, 30)
        self.assertEqual(baseline.initial, close.loc[baseline.cutoff])
        self.assertEqual(baseline.observed, close.iloc[-1])
        training = close.loc[:baseline.cutoff]
        self.assertEqual(len(training), 366)
        changed = close.copy()
        changed.loc[changed.index > baseline.cutoff] *= 3
        modified = historical_validation(changed, 365, 30, 10_000, 42)
        self.assertEqual((baseline.lower, baseline.median, baseline.upper),
                         (modified.lower, modified.median, modified.upper))
        self.assertEqual(modified.observed, baseline.observed * 3)

    def test_charts_use_full_histogram_and_limited_paths(self):
        result = simulate(self.p0, self.stats.mean, self.stats.std, 10_000, 30, 42)
        daily = percentiles(result.paths, axis=0)
        q = percentiles(result.final)
        np.testing.assert_array_equal(daily[:, -1], q)
        groups = scenario_indices(result.final, q[1], q[3])
        selected = representative_paths(result.final, groups)
        projection = projection_chart(self.close, result.paths, daily, selected)
        np.testing.assert_array_equal(projection.data[-1].y, np.r_[self.p0, daily[2]])
        self.assertEqual(sum(len(trace.y) // 32 for trace in projection.data[2:-2]), 100)
        final = final_chart(result.final, groups, q)
        self.assertEqual(sum(np.sum(trace.y) for trace in final.data), 10_000)
        for fig in (projection, final, returns_chart(self.stats), history_chart(self.close)):
            self.assertTrue(fig.layout.title.text and fig.layout.xaxis.title.text and fig.layout.yaxis.title.text)
            self.assertTrue(any(trace.hovertemplate for trace in fig.data))


class DataTests(unittest.TestCase):
    def test_cleaning_discards_invalid_duplicate_and_unfinished_data(self):
        today = pd.Timestamp("2026-12-06", tz="UTC")
        dates = pd.date_range(end=today, periods=REQUIRED_CLOSES + 1, freq="D")
        unsorted = pd.Index([*dates[::-1], "app-invalid-date", dates[-2], dates[-2]], name="Date")
        prices = [*np.arange(1000, 1000 + len(dates)), 10, -5, 777]
        close = clean_closes(unsorted, prices, today)
        self.assertEqual(len(close), REQUIRED_CLOSES)
        self.assertEqual(close.index.name, "date_utc")
        self.assertEqual(close.index[-1], dates[-2])
        self.assertEqual(close.iloc[-1], 777)
        self.assertTrue(close.index.is_monotonic_increasing)
        prices[100] = np.nan
        with self.assertRaises(MarketDataError):
            clean_closes(unsorted, prices, today)

    def test_real_csv_roundtrip_and_offline_fallback(self):
        today = pd.Timestamp.now(tz="UTC").normalize()
        backup = read_backup(today, BACKUP)
        self.assertEqual(len(backup.close), REQUIRED_CLOSES)
        self.assertEqual((backup.close.index[-1] - backup.close.index[0]).days, REQUIRED_CLOSES - 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            save_backup(backup, path)
            with patch("monte_carlo.market_data.refresh", side_effect=MarketDataError("Falha de teste")) as refresh:
                offline = load_market(today, offline=True, path=path)
                refresh.assert_not_called()
                fallback = load_market(today, path=path)
                refresh.assert_called_once()
                self.assertIn("backup local", fallback.note)
                with self.assertRaises(MarketDataError):
                    load_market(today, path=path.with_name("inexistente.csv"))
            pd.testing.assert_series_equal(offline.close, backup.close)
            pd.testing.assert_series_equal(fallback.close, backup.close)
            self.assertEqual(fallback.collected_at, backup.collected_at)


if __name__ == "__main__":
    unittest.main()
