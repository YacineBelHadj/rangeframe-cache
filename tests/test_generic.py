import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch

import pandas as pd

from rangeframe_cache import TimeSeriesCache, ValueCache, timeseries_cache


START = pd.Timestamp("2025-12-05T00:00Z")
END = pd.Timestamp("2025-12-09T00:00Z")


class GenericCacheTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "data.sqlite"

    def test_custom_bound_names_and_refresh_on_an_ordinary_function(self):
        calls = []

        @timeseries_cache(path=self.path, keys=["symbol"], timestamp="at",
                          start_arg="begin", end_arg="until", case_sensitive=True)
        def prices(symbol, begin, until):
            calls.append((symbol, begin, until))
            return pd.DataFrame({"symbol": symbol, "at": begin, "close": len(calls)})

        monday = pd.Timestamp("2025-12-08T00:00Z")
        prices("ABC", START, monday)
        history = prices("ABC", START, END)
        self.assertEqual(list(history.close), [1, 2])
        prices("ABC", START, END)
        prices("abc", START, END)
        prices("ABC", monday, END, force_cache_miss=True)
        self.assertEqual(calls, [
            (["ABC"], START, monday), (["ABC"], monday, END),
            (["abc"], START, END), (["ABC"], monday, END),
        ])
        self.assertEqual(list(prices.cache.read(symbol="ABC").close), [1, 4])
        self.assertEqual(list(prices.cache.read(symbol="abc").close), [3])

    def test_layout_is_checked_even_after_empty_first_fetch(self):
        cache = TimeSeriesCache(self.path, keys=["symbol"], timestamp="at")
        cache.load([{"symbol": "A"}], START, END, lambda *_: pd.DataFrame())
        for options in ({"case_sensitive": True}, {"timestamp": "other"}, {"keys": ["other"]}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "does not match"):
                TimeSeriesCache(self.path, **({"keys": ["symbol"], "timestamp": "at"} | options)).read()

    def test_existing_database_from_original_cache(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE observations (symbol NOT NULL COLLATE NOCASE, at INTEGER NOT NULL, "
                       "payload, PRIMARY KEY(symbol, at))")
            db.execute("INSERT INTO observations VALUES (?, ?, ?)", ("Abc", START.value, b"\x00scada-list-json:L[1]"))
            db.execute('CREATE TABLE coverage (series TEXT, start INTEGER, "end" INTEGER, '
                       'PRIMARY KEY(series, start, "end"))')
            db.execute("INSERT INTO coverage VALUES (?, ?, ?)", ('{"symbol": "abc"}', START.value, END.value))
        cache = TimeSeriesCache(self.path, keys=["symbol"], timestamp="at")
        rows = cache.load([{"symbol": "ABC"}], START, END, Mock(side_effect=AssertionError))
        self.assertEqual(rows.payload.tolist(), [[1]])
        cache.write(rows.assign(payload=3))
        self.assertEqual(cache.read().payload.tolist(), [3])

    def test_large_nullable_integers_and_mixed_timezone_offsets(self):
        cache = TimeSeriesCache(self.path, keys=["symbol"], timestamp="time")
        frame = pd.DataFrame({
            "symbol": ["A", "A"],
            "time": ["2025-10-26T02:30:00+02:00", "2025-10-26T02:30:00+01:00"],
            "volume": pd.array([2**60 + 1, None], dtype="Int64"),
        })
        cache.write(frame)
        actual = cache.read()
        self.assertEqual(int(actual.volume.iloc[0]), 2**60 + 1)
        self.assertTrue(pd.isna(actual.volume.iloc[1]))
        self.assertEqual(actual.time.iloc[1] - actual.time.iloc[0], pd.Timedelta(hours=1))

    def test_numeric_identity_and_key_named_start(self):
        calls = []
        cache = TimeSeriesCache(self.path, keys=["start"], timestamp="timestamp")

        def fetch(series, left, right):
            calls.append(series)
            return pd.DataFrame([{"start": row["start"], "timestamp": left} for row in series])

        cache.load([{"start": 2}], START, END, fetch)
        actual = cache.load([{"start": 2.0}], START, END, fetch)
        self.assertEqual(len(calls), 1)
        pd.testing.assert_frame_equal(actual, cache.read(filters={"start": 2}))

    def test_concurrent_writers_commit_rows_and_coverage(self):
        ready = Barrier(2)

        def write_symbol(symbol):
            cache = TimeSeriesCache(self.path, keys=["symbol"], timestamp="at")

            def fetch(series, left, right):
                ready.wait(timeout=10)
                return pd.DataFrame([{"symbol": symbol, "at": left}])

            return cache.load([{"symbol": symbol}], START, END, fetch)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(write_symbol, ["A", "B"]))
        cache = TimeSeriesCache(self.path, keys=["symbol"], timestamp="at")
        rows = cache.load([{"symbol": s} for s in ("B", "A")], START, END, Mock(side_effect=AssertionError))
        self.assertEqual(rows.symbol.tolist(), ["A", "B"])

    def test_value_cache_misses_and_round_trips(self):
        cache = ValueCache(self.path)
        with self.assertRaises(KeyError):
            cache.get("unknown")
        self.assertIsNone(cache.get("unknown", None))
        self.assertFalse(cache.delete("unknown"))
        self.assertFalse(self.path.exists())
        for value in (None, False, 0, "null", [None, 42], {"price": 0.1}, b"", b'{"a": 1}'):
            with self.subTest(value=value):
                cache.set("key", value)
                actual = ValueCache(self.path).get_or_fetch("key", Mock(side_effect=AssertionError))
                self.assertEqual(type(actual), type(value))
                self.assertEqual(actual, value)
        self.assertIsNone(cache.get("KEY", None))
        self.assertTrue(cache.delete("key"))
        self.assertFalse(cache.delete("key"))

    def test_expiry_retry_and_failed_update(self):
        cache = ValueCache(self.path)
        load = Mock(side_effect=[1, OSError("offline"), 2])
        with patch("rangeframe_cache.values.time.time", return_value=100):
            self.assertEqual(cache.get_or_fetch("version", load, ttl=10), 1)
        with patch("rangeframe_cache.values.time.time", return_value=109):
            self.assertEqual(cache.get_or_fetch("version", load, ttl=10), 1)
        with patch("rangeframe_cache.values.time.time", return_value=110):
            with self.assertRaises(OSError):
                cache.get_or_fetch("version", load)
            self.assertEqual(cache.get_or_fetch("version", load), 2)
        for value in ((1, 2), {1: "lossy key"}, float("nan"), object()):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                cache.set("version", value)
        for ttl in (0, -1, True, float("inf")):
            with self.subTest(ttl=ttl), self.assertRaises(ValueError):
                cache.set("version", None, ttl=ttl)
        self.assertEqual(cache.get("version"), 2)

    def test_both_caches_can_use_the_same_file(self):
        values = ValueCache(self.path)
        series = TimeSeriesCache(self.path, keys=["symbol"], timestamp="at")
        values.set("name", "ACME")
        self.assertTrue(series.read().empty)
        series.write(pd.DataFrame([{"symbol": "ACME", "at": START}]))
        self.assertEqual(values.get("name"), series.read().symbol.iloc[0])
