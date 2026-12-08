import inspect
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from rangeframe_cache import TimeSeriesCache, timeseries_cache


class TimeSeriesCacheTests(unittest.TestCase):
    def test_list_payload_survives_fetch_and_cache_hit(self):
        cache = TimeSeriesCache(**self.options)
        frame = pd.concat([self.frame] * 3, ignore_index=True)
        frame['time'] = pd.date_range('2026-01-01', periods=6, freq='10min', tz='UTC')
        values = [[1., 2.], [], [None, [3.]], 4., None, '[1, 2]']
        frame['reading'] = values
        original = frame.copy(deep=True)
        calls = []
        def fetch(*args):
            calls.append(args)
            return pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
        args = ([dict(turbine='a01', sensor='wind')],
                '2026-01-01T00:00Z', '2026-01-01T01:00Z', fetch)
        self.assertEqual(cache.load(*args).reading.tolist(), values)
        self.assertEqual(cache.load(*args).reading.tolist(), values)
        self.assertEqual(len(calls), 1)
        pd.testing.assert_frame_equal(frame, original)
        conflict = pd.concat([frame.iloc[[0]], frame.iloc[[0]]], ignore_index=True)
        conflict.at[1, 'reading'] = [99.]
        with self.assertRaisesRegex(ValueError, 'disagree'):
            cache.write(conflict)
        self.assertEqual(cache.read().reading.tolist(), values)

    def test_binary_payload_is_not_confused_with_encoded_lists(self):
        cache = TimeSeriesCache(**self.options)
        values = [b'\x00scada-list-json:L[1, 2]', b'ordinary bytes']
        cache.write(self.frame.assign(reading=values))
        self.assertEqual(cache.read().reading.tolist(), values)

    def test_empty_months_are_cached_and_refresh_still_fetches_each_month(self):
        cache = TimeSeriesCache(**self.options)
        calls = []
        def fetch(series, left, right):
            calls.append((left, right))
            return pd.DataFrame()
        args = ([dict(turbine="a01", sensor="wind")], "2024-02-01T00:00Z", "2024-04-01T00:00Z", fetch)
        self.assertTrue(cache.load(*args).empty)
        expected = [(pd.Timestamp("2024-02-01T00:00Z"), pd.Timestamp("2024-03-01T00:00Z")),
                    (pd.Timestamp("2024-03-01T00:00Z"), pd.Timestamp("2024-04-01T00:00Z"))]
        self.assertEqual(calls, expected)
        cache.load(*args)
        self.assertEqual(calls, expected)
        cache.load(*args, force_cache_miss=True)
        self.assertEqual(calls, expected * 2)

    def test_monthly_windows_commit_and_resume_after_failure(self):
        cache = TimeSeriesCache(**self.options)
        series = [dict(turbine="a01", sensor="wind")]
        start = pd.Timestamp("2024-01-31T12:00:00.000000001Z")
        end = pd.Timestamp("2024-03-02T06:00Z")
        february = pd.Timestamp("2024-02-01T00:00Z")
        march = pd.Timestamp("2024-03-01T00:00Z")
        calls = []
        def fetch(series, left, right):
            calls.append((left, right))
            if left == february:
                raise RuntimeError("server failed")
            return pd.DataFrame([dict(**series[0], time=left, reading=1.)])
        with self.assertRaisesRegex(RuntimeError, "server failed"):
            cache.load(series, start, end, fetch)
        self.assertEqual(calls, [(start, february), (february, march)])
        self.assertEqual(cache.read().time.tolist(), [start])
        calls.clear()
        def resume(series, left, right):
            calls.append((left, right))
            return pd.DataFrame([dict(**series[0], time=left, reading=2.)])
        result = cache.load(series, start, end, resume)
        self.assertEqual(calls, [(february, march), (march, end)])
        self.assertEqual(result.time.tolist(), [start, february, march])
        calls.clear()
        cache.load(series, start, end, resume)
        self.assertEqual(calls, [])

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "nested" / "signals.sqlite"
        self.options = dict(
            path=self.path, keys=("turbine", "sensor"),
            timestamp="time",
        )
        self.frame = pd.DataFrame({
            "turbine": ["a01", "a01"], "sensor": ["wind", "wind"],
            "time": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:20:00Z"]),
            "reading": [1.0, 3.0],
        })

    def test_decorator_uses_same_key_names_and_skips_fetch_on_hit(self):
        calls = []

        @timeseries_cache(path=self.path, keys=["turbine", "sensor"], timestamp="time")
        def fetch(turbine, sensor, start_timestamp, end_timestamp, *, timeout):
            """An ordinary flat fetching function."""
            calls.append((turbine, sensor, timeout))
            return self.frame

        args = (["a01"], ["wind"], "2026-01-01T00:00Z", "2026-01-01T01:00Z")
        first = fetch(*args, timeout=17)
        second = fetch(*args, timeout=99)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(calls, [(["a01"], ["wind"], 17)])
        self.assertEqual(fetch.__name__, "fetch")
        self.assertEqual(inspect.signature(fetch), inspect.signature(fetch.__wrapped__))
        pd.testing.assert_frame_equal(fetch.cache.read(), TimeSeriesCache(**self.options).read())
        self.assertEqual(len(fetch.cache.read()), 2)

    def test_direct_function_fetches_only_missing_key_combinations(self):
        calls = []

        def fetch(site, turbine, sensor, start_timestamp, end_timestamp, /, **options):
            calls.append((site, turbine, sensor, options))
            return pd.DataFrame([
                dict(turbine=unit, sensor=feature, time=start_timestamp, reading=4.0)
                for unit in turbine for feature in sensor
            ])

        cached = timeseries_cache(fetch, path=self.path, keys=["turbine", "sensor"], timestamp="time")
        begin, finish = pd.Timestamp("2026-01-01T00:00Z"), pd.Timestamp("2026-01-01T01:00Z")
        units, features = ["a01"], ["wind"]
        cached("farm", units, features, begin, finish, timeout=17)
        cached("farm", ["b01"], ["power"], begin, finish, timeout=17)
        requested = ("farm", ["a01", "b01"], ["wind", "power"], begin, finish)
        self.assertEqual(len(cached(*requested, timeout=17)), 4)
        missing = {(unit, feature) for _, batch_units, batch_features, _ in calls[2:]
                   for unit in batch_units for feature in batch_features}
        self.assertEqual(missing, {("a01", "power"), ("b01", "wind")})
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(site == "farm" and options == {"timeout": 17} for site, _, _, options in calls))
        cached(*requested, timeout=17)
        self.assertEqual(len(calls), 4)
        cached(*requested, timeout=17, force_cache_miss=True)
        self.assertEqual(len(calls), 5)
        self.assertEqual(units, ["a01"])
        self.assertEqual(features, ["wind"])
        self.assertEqual(inspect.signature(cached), inspect.signature(fetch))

    def test_overlapping_times_update_values_and_preserve_other_observations(self):
        cache = TimeSeriesCache(**self.options)
        cache.write(self.frame)
        update = self.frame.iloc[[0]].copy()
        update["time"] = update["time"].dt.tz_convert("Europe/Brussels")
        update["reading"] = 9.0
        cache.write(update)
        self.assertEqual(cache.read()["reading"].tolist(), [9.0, 3.0])
        self.assertEqual(str(update["time"].dt.tz), "Europe/Brussels")
        self.assertEqual(len(cache.read()), 2)
        update["reading"] = float("nan")
        cache.write(update)
        self.assertTrue(pd.isna(cache.read().iloc[0]["reading"]))

    def test_dimension_and_half_open_time_filters_keep_nanosecond_precision(self):
        cache = TimeSeriesCache(**self.options)
        frame = pd.DataFrame({
            "turbine": ["a01", "a01", "a01", "a02"],
            "sensor": ["wind", "wind", "wind", "wind"],
            "time": pd.to_datetime([
                "2026-01-01T00:00:00.000000001Z", "2026-01-01T00:00:00.000000002Z",
                "2026-01-01T00:00:00.000000003Z", "2026-01-01T00:00:00.000000002Z",
            ]),
            "reading": [1.0, 2.0, 3.0, 4.0],
        })
        cache.write(frame)
        result = cache.read(
            turbine=["a01"], sensor="wind",
            start="2026-01-01T01:00:00.000000002+01:00",
            end="2026-01-01T00:00:00.000000003Z",
        )
        self.assertEqual(result["reading"].tolist(), [2.0])
        self.assertEqual(result.iloc[0]["time"].nanosecond, 2)
        self.assertEqual(str(result["time"].dt.tz), "UTC")
        self.assertTrue(cache.read(turbine=[]).empty)
        self.assertTrue(cache.read(turbine="unknown").empty)

    def test_failed_fetch_or_invalid_frame_preserves_saved_data(self):
        cache = TimeSeriesCache(**self.options)
        cache.write(self.frame)
        before = cache.read()

        def failed_fetch():
            raise RuntimeError("API failed")

        with self.assertRaisesRegex(RuntimeError, "API failed"):
            cache.load([dict(turbine="a01", sensor="wind")],
                       "2026-01-01T00:00Z", "2026-01-01T01:00Z", lambda *args: failed_fetch())
        invalid = [
            self.frame.drop(columns="sensor"),
            self.frame.assign(turbine=None),
            self.frame.assign(time=self.frame["time"].dt.tz_localize(None)),
            self.frame.assign(time=pd.NaT),
        ]
        for frame in invalid:
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                cache.write(frame)
            pd.testing.assert_frame_equal(cache.read(), before)
        with self.assertRaisesRegex(TypeError, "DataFrame"):
            cache.load([dict(turbine="a01", sensor="wind")],
                       "2026-01-01T00:00Z", "2026-01-01T01:00Z", lambda *args: {"value": 1})
        pd.testing.assert_frame_equal(cache.read(), before)

    def test_write_is_atomic_if_a_value_cannot_be_stored(self):
        cache = TimeSeriesCache(**self.options)
        cache.write(self.frame)
        before = cache.read()
        frame = self.frame.copy()
        frame["reading"] = [99.0, {"unsupported": "SQLite value"}]
        with self.assertRaises(sqlite3.Error):
            cache.write(frame)
        pd.testing.assert_frame_equal(cache.read(), before)

    def test_reading_unwritten_cache_and_empty_fetch_create_no_database(self):
        cache = TimeSeriesCache(**self.options)
        self.assertTrue(cache.read().empty)
        empty = pd.DataFrame()
        cache.write(empty)
        self.assertFalse(self.path.exists())
        self.assertEqual(cache.read().columns.tolist(), list(cache.columns))

    def test_custom_sql_names_and_schema_mismatch(self):
        options = dict(
            path=self.path, keys=("sensor name",),
            timestamp="when",
        )
        cache = TimeSeriesCache(**options)
        frame = pd.DataFrame({
            "sensor name": ["wind'); DROP TABLE observations; --"],
            "when": pd.to_datetime(["2026-01-01T00:00Z"]), "select": [2.0],
        })
        cache.write(frame)
        self.assertEqual(cache.read()["select"].tolist(), [2.0])
        incompatible = TimeSeriesCache(**{**options, "keys": ("another sensor",)})
        with self.assertRaisesRegex(ValueError, "does not match"):
            incompatible.read()
        self.assertEqual(cache.read()["select"].tolist(), [2.0])

    def test_invalid_configuration_and_read_bounds(self):
        for changes in (
            {"timestamp": "sensor"}, {"keys": ("sensor", "SENSOR")},
            {"keys": "sensor"}, {"keys": []},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TimeSeriesCache(**{**self.options, **changes})
        cache = TimeSeriesCache(**self.options)
        for filters in (
            {"unknown": "value"}, {"start": "2026-01-01"}, {"start": pd.NaT},
            {"start": "2026-01-02T00:00Z", "end": "2026-01-01T00:00Z"},
        ):
            with self.subTest(filters=filters), self.assertRaises(ValueError):
                cache.read(**filters)

    def test_payload_columns_are_saved_without_domain_configuration(self):
        cache = TimeSeriesCache(**self.options)
        frame = self.frame.assign(data_group="scada", quality=["good", "bad"], year=2026)
        cache.write(frame)
        result = cache.read()
        self.assertEqual(result.columns.tolist(), frame.columns.tolist())
        self.assertEqual(result["quality"].tolist(), ["good", "bad"])
        self.assertEqual(result["data_group"].tolist(), ["scada", "scada"])
        update = frame.iloc[[0]].assign(reading=9.0, data_group="processed", quality="corrected")
        cache.write(update)
        self.assertEqual(len(cache.read()), 2)
        self.assertEqual(cache.read().iloc[0]["data_group"], "processed")
        self.assertEqual(cache.read().iloc[0]["quality"], "corrected")
        self.assertEqual(cache.read().iloc[0]["reading"], 9.0)

    def test_changed_schema_requires_a_fresh_cache(self):
        self.path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE observations (turbine, sensor, time INTEGER, reading, '
                       'PRIMARY KEY(turbine, time))')
        with self.assertRaisesRegex(ValueError, "fresh cache path"):
            TimeSeriesCache(**self.options).read()

    def test_insufficient_keys_do_not_silently_overwrite_conflicting_rows(self):
        cache = TimeSeriesCache(**self.options)
        frame = pd.concat([
            self.frame.assign(data_group="scada"),
            self.frame.assign(data_group="other", reading=99.0),
        ], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "include another identifying key"):
            cache.write(frame)
        self.assertFalse(self.path.exists())

    def test_fetches_only_missing_locations_metrics_and_time_ranges(self):
        cache = TimeSeriesCache(**self.options)
        calls = []

        def fetch(series, start, end):
            calls.append((series, start.hour, end.hour))
            return pd.DataFrame([
                {**filters, "time": timestamp, "reading": float(timestamp.hour)}
                for filters in series
                for timestamp in pd.date_range(start, end, freq="h", inclusive="left")
            ])

        a_wind = dict(turbine="a01", sensor="wind")
        b_wind = dict(turbine="b01", sensor="wind")
        a_power = dict(turbine="a01", sensor="power")
        cache.load([a_wind], "2026-01-01T01:00Z", "2026-01-01T03:00Z", fetch)
        result = cache.load([a_wind], "2026-01-01T00:00Z", "2026-01-01T04:00Z", fetch)
        self.assertEqual(len(result), 4)
        self.assertEqual([(left, right) for _, left, right in calls], [(1, 3), (0, 1), (3, 4)])
        expanded = [a_wind, b_wind, a_power]
        result = cache.load(expanded, "2026-01-01T00:00Z", "2026-01-01T04:00Z", fetch)
        self.assertEqual(calls[-1], ([b_wind, a_power], 0, 4))
        self.assertEqual(len(result), 12)
        self.assertEqual(len(calls), 4)
        # Reopening the SQLite file preserves both observations and coverage.
        TimeSeriesCache(**self.options).load(expanded, "2026-01-01T00:00Z", "2026-01-01T04:00Z", fetch)
        self.assertEqual(len(calls), 4)

    def test_fetches_interior_gap_without_treating_min_max_as_complete(self):
        cache = TimeSeriesCache(**self.options)
        series = [dict(turbine="a01", sensor="wind")]
        calls = []

        def fetch(series, start, end):
            calls.append((start.hour, end.hour))
            return pd.DataFrame([
                {**series[0], "time": timestamp, "reading": 1.0}
                for timestamp in pd.date_range(start, end, freq="h", inclusive="left")
            ])

        cache.load(series, "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch)
        cache.load(series, "2026-01-01T03:00Z", "2026-01-01T04:00Z", fetch)
        result = cache.load(series, "2026-01-01T00:00Z", "2026-01-01T04:00Z", fetch)
        self.assertEqual(calls, [(0, 1), (3, 4), (1, 3)])
        self.assertEqual(len(result), 4)

    def test_empty_intervals_are_cached_and_refresh_replaces_disappeared_values(self):
        cache = TimeSeriesCache(**self.options)
        series = [dict(turbine="a01", sensor="wind")]
        calls = []

        def fetch(*args):
            calls.append(args)
            return self.frame if len(calls) == 1 else pd.DataFrame()

        args = (series, "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch)
        self.assertEqual(len(cache.load(*args)), 2)
        self.assertTrue(cache.load(*args, force_cache_miss=True).empty)
        self.assertTrue(cache.load(*args).empty)
        self.assertEqual(len(calls), 2)

    def test_empty_first_interval_does_not_prevent_later_data(self):
        cache = TimeSeriesCache(**self.options)
        series = [dict(turbine="a01", sensor="wind")]
        calls = []

        def fetch(series, start, end):
            calls.append((start, end))
            if len(calls) == 1:
                return pd.DataFrame()
            return pd.DataFrame([{**series[0], "time": start, "reading": 4.0}])

        self.assertTrue(cache.load(series, "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch).empty)
        self.assertTrue(cache.load(series, "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch).empty)
        result = cache.load(series, "2026-01-01T00:00Z", "2026-01-01T02:00Z", fetch)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1][0], pd.Timestamp("2026-01-01T01:00Z"))
        self.assertEqual(result["reading"].tolist(), [4.0])

    def test_failed_write_does_not_mark_interval_covered(self):
        cache = TimeSeriesCache(**self.options)
        series = [dict(turbine="a01", sensor="wind")]
        invalid = self.frame.copy()
        invalid["reading"] = [1.0, {"invalid": "SQLite scalar"}]
        args = (series, "2026-01-01T00:00Z", "2026-01-01T01:00Z")
        with self.assertRaises(sqlite3.Error):
            cache.load(*args, lambda *args: invalid)
        calls = []

        def fetch(*args):
            calls.append(args)
            return self.frame

        self.assertEqual(len(cache.load(*args, fetch)), 2)
        self.assertEqual(len(calls), 1)

    def test_all_keys_are_required_and_identifiers_match_case_insensitively(self):
        cache = TimeSeriesCache(**self.options)
        calls = []

        def fetch(*args):
            calls.append(args)
            return self.frame.assign(turbine="A01")

        with self.assertRaisesRegex(ValueError, "all cache keys"):
            cache.load([dict(turbine="a01")], "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch)
        self.assertEqual(calls, [])
        cache.load([dict(turbine="a01", sensor="wind")], "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch)
        result = cache.load([dict(turbine="A01", sensor="WIND")],
                            "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch)
        self.assertEqual(len(result), 2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(cache.read(turbine="a01", sensor="wind")), 2)

    def test_coverage_case_matching_agrees_with_sqlite_nocase(self):
        cache = TimeSeriesCache(**self.options)
        calls = []

        def fetch(series, start, end):
            calls.append(series)
            return self.frame.assign(turbine=series[0]["turbine"])

        for location in ("straße", "STRASSE"):
            result = cache.load([dict(turbine=location, sensor="wind")],
                                "2026-01-01T00:00Z", "2026-01-01T01:00Z", fetch)
            self.assertEqual(len(result), 2)
        # SQLite NOCASE folds ASCII letters, not distinct Unicode identifiers.
        self.assertEqual(len(calls), 2)

    def test_source_overfetch_keeps_only_exact_requested_series_and_bounds(self):
        cache = TimeSeriesCache(**self.options)
        frame = pd.DataFrame([
            dict(turbine=turbine, sensor=sensor, time=timestamp, reading=1.0)
            for turbine in ("A01", "B01")
            for sensor in ("Wind", "POWER")
            for timestamp in pd.to_datetime([
                "2025-12-31T23:00Z", "2026-01-01T00:00Z", "2026-01-01T01:00Z",
            ])
        ])
        requested = [dict(turbine="a01", sensor="wind"), dict(turbine="b01", sensor="power")]
        cache.load(requested, "2026-01-01T00:00Z", "2026-01-01T01:00Z", lambda *_: frame)
        saved = cache.read()
        self.assertEqual(len(saved), 2)
        self.assertEqual(
            set(zip(saved.turbine.str.lower(), saved.sensor.str.lower())),
            {("a01", "wind"), ("b01", "power")},
        )
        self.assertTrue((saved.time == pd.Timestamp("2026-01-01T00:00Z")).all())
