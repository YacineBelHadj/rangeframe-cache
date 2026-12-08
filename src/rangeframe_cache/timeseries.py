"""Store time-series rows and track successfully fetched intervals in SQLite."""

import json
import logging
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from functools import wraps
from inspect import Parameter, signature
from itertools import product
from numbers import Integral, Real
from pathlib import Path
from string import ascii_lowercase, ascii_uppercase

import pandas as pd

logger = logging.getLogger(__name__)
# Match SQLite NOCASE exactly: it folds ASCII letters, not Unicode characters.
_NOCASE = str.maketrans(ascii_uppercase, ascii_lowercase)
# Keep previously stored list payloads readable.
_LIST_PREFIX = b"\x00scada-list-json:"


def _key_value(value):
    """Return a scalar with the same equality semantics in SQLite and coverage."""
    if isinstance(value, str) and value.strip() and "\0" not in value:
        return value
    if isinstance(value, Integral):
        value = int(value)
    elif isinstance(value, Real) and math.isfinite(value):
        value = float(value)
        if not value.is_integer():
            return value
        value = int(value)
    else:
        raise ValueError("Series keys must be nonempty strings or finite numbers")
    if not -(2**63) <= value < 2**63:
        raise ValueError("Integer series keys must fit in a signed 64-bit integer")
    return value


def _encode_payload(value):
    """Keep lists lossless in SQLite, escaping bytes that use our marker."""
    if isinstance(value, list):
        return _LIST_PREFIX + b"L" + json.dumps(value).encode("utf-8")
    if isinstance(value, bytes) and value.startswith(_LIST_PREFIX):
        return _LIST_PREFIX + b"B" + value
    return value


def _decode_payload(value):
    """Restore list payloads without interpreting ordinary text as JSON."""
    if isinstance(value, bytes) and value.startswith(_LIST_PREFIX):
        tagged = value[len(_LIST_PREFIX):]
        if tagged.startswith(b"L"):
            return json.loads(tagged[1:])
        if tagged.startswith(b"B"):
            return tagged[1:]
    return value


def _result_column(values):
    # pandas can otherwise round an SQLite INTEGER to float when the same
    # column contains a NULL or a REAL. Keep large integer values lossless.
    if any(type(v) is int and abs(v) > 2**53 for v in values):
        dtype = "Int64" if all(v is None or type(v) is int for v in values) else object
        return pd.Series(values, dtype=dtype)
    return pd.Series(values)


def _identifier(name):
    """Quote a column name for SQL; data values use separate SQL parameters.

    SQL placeholders cannot represent column names. Double quotes protect names
    containing spaces or reserved words, and embedded quotes must be doubled.
    """
    if not isinstance(name, str) or not name.strip() or "\0" in name:
        raise ValueError("Column names must be nonempty strings")
    return '"' + name.replace('"', '""') + '"'


def _timestamp(value):
    """Convert an aware datetime/string/Timestamp to integer UTC nanoseconds.

    Integer storage preserves subsecond precision and lets SQLite compare times.
    Reject naive timestamps rather than guessing the caller's timezone.
    """
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ValueError("Timestamps must be non-null and timezone-aware")
    return timestamp.tz_convert("UTC").value


def _batch_requests(series, keys):
    """Group missing series into fetch arguments without adding combinations.

    Input rows contain scalar key values. Output batches contain lists, ready
    for the original function's arguments. For example, missing A01/wind and
    A02/wind can share a call with locations=[A01, A02], metrics_ids=[wind].

    If A01/power is also missing, adding power to that same call would fetch
    A02/power too. Keep a separate batch unless that combination is also missing.
    Merging along a key is safe only when all other key lists agree.
    """
    batches = [{key: [row[key]] for key in keys} for row in series]
    for key in reversed(keys):
        grouped = {}
        for batch in batches:
            identity = tuple(tuple(sorted(batch[other], key=repr)) for other in keys if other != key)
            if identity not in grouped:
                grouped[identity] = batch.copy()
            else:
                grouped[identity][key] = list(dict.fromkeys([*grouped[identity][key], *batch[key]]))
        batches = list(grouped.values())
    return batches


def _requested_series(arguments, keys):
    """Expand the requested values for each key into individual series."""
    choices = []
    for key in keys:
        values = arguments[key]
        values = values if isinstance(values, (list, tuple)) else [values]
        if not values or any(value is None or isinstance(value, str) and not value.strip() for value in values):
            raise ValueError(f"{key} must contain nonempty values")
        choices.append(values)
    return [dict(zip(keys, values)) for values in product(*choices)]


def _missing_windows(requests, covered, start, end):
    """Group uncovered intervals and split them at UTC month boundaries."""
    gaps = defaultdict(list)
    for key, series in requests.items():
        cursor = start
        for left, right in sorted(covered.get(key, [])):
            if left > cursor:
                gaps[cursor, left].append(series)
            cursor = max(cursor, right)
        if cursor < end:
            gaps[cursor, end].append(series)

    windows = defaultdict(list)
    for (gap_start, gap_end), batch in gaps.items():
        window_start = gap_start
        last = pd.Timestamp(gap_end, tz="UTC")
        while window_start < gap_end:
            first = pd.Timestamp(window_start, tz="UTC")
            window_end = gap_end
            if (first.year, first.month) != (last.year, last.month):
                boundary = pd.Timestamp(year=first.year + (first.month == 12),
                                        month=first.month % 12 + 1, day=1, tz="UTC")
                window_end = boundary.value
            windows[window_start, window_end].extend(batch)
            window_start = window_end
    return dict(sorted(windows.items()))


class TimeSeriesCache:
    """Manage the SQLite observations and their successfully queried intervals.

    Args:
        path: SQLite file. Relative paths use the working directory. The parent
            directory and file are created when storing rows or fetched coverage.
        keys: Nonempty list/tuple of column names identifying one series, for
            example ["symbol", "venue"]. Key values must be non-null.
        timestamp: Column identifying observation time. Values must be aware.

    The SQLite primary key is (*keys, timestamp). Other returned columns are
    ordinary payload; no value-column or data-group configuration is required.
    By default, string keys ignore ASCII letter case, as SQLite NOCASE does.
    Use case_sensitive=True for identifiers where case carries meaning.

    The decorator exposes this object as decorated_function.cache. Most callers
    only need read(); load() and write() are available for explicit integration.
    Construction and reading a nonexistent cache do not create a database.
    """

    def __init__(self, path, *, keys, timestamp, case_sensitive=False):
        if not isinstance(keys, (list, tuple)) or not keys:
            raise ValueError("keys must be a nonempty list or tuple of column names")
        self.path = Path(path).expanduser()
        if str(self.path) == ":memory:":
            raise ValueError("Use an on-disk SQLite path")
        if not isinstance(case_sensitive, bool):
            raise TypeError("case_sensitive must be a bool")
        self.case_sensitive = case_sensitive
        self._collation = "BINARY" if case_sensitive else "NOCASE"
        self.keys = tuple(keys)
        self.timestamp = timestamp
        self.identity = (*self.keys, timestamp)
        for name in self.identity:
            _identifier(name)
        if len({name.casefold() for name in self.identity}) != len(self.identity):
            raise ValueError("Key and timestamp names must be distinct")

    @property
    def columns(self):
        """Return stored column names, or keys and timestamp before a schema exists.

        A cache can have coverage without observations after an empty first
        fetch. Payload columns become known when a response provides them.
        """
        if self.path.exists():
            with closing(sqlite3.connect(self.path, timeout=30)) as db:
                db.execute("BEGIN")
                self._check_schema(db)
                columns = db.execute("PRAGMA table_info(observations)").fetchall()
                if columns:
                    return tuple(column[1] for column in columns)
        return self.identity

    def _match_key(self, value):
        if isinstance(value, str) and not self.case_sensitive:
            return value.translate(_NOCASE)
        return value

    def _key_sql(self, key):
        """Apply the same case matching to SQL filters as to series coverage."""
        return _identifier(key) + " COLLATE " + self._collation

    def _check_schema(self, db):
        """Return whether observations exist, rejecting a mismatched schema.

        Existing primary-key columns and their order must match self.identity,
        and time must use INTEGER storage. This validates the current format;
        it performs no migration, renaming, or conversion of older databases.
        """
        # A first response can be empty, so record the layout independently of rows.
        has_layout = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rangeframe_layout'"
        ).fetchone()
        if has_layout:
            layout = db.execute("SELECT identity, collation FROM rangeframe_layout").fetchone()
            if layout != (json.dumps(self.identity), self._collation):
                raise ValueError("Cache layout does not match the keys, timestamp or case policy; use a fresh path")
        else:
            # Databases from the original SCADA module use NOCASE throughout.
            legacy = db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name IN ('observations', 'coverage')"
            ).fetchone()
            if legacy and self.case_sensitive:
                raise ValueError("Existing cache uses case-insensitive keys; use a fresh path")
        columns = db.execute("PRAGMA table_info(observations)").fetchall()
        if not columns:
            return False
        names = {column[1]: column[2].upper() for column in columns}
        primary = tuple(column[1] for column in sorted(columns, key=lambda column: column[5]) if column[5])
        if primary != self.identity or names.get(self.timestamp) != "INTEGER":
            raise ValueError("Cache schema does not match the keys and timestamp. Use a fresh cache path.")
        return True

    def _prepare(self, frame):
        """Validate and copy returned rows into a form SQLite can store.

        Nonempty frames require every key and the timestamp. Keep all payload
        columns, turn aware timestamps into UTC nanoseconds, and replace pandas
        nulls with Python None for SQL NULL. The input frame is not modified.

        Identical duplicate observations are collapsed. Different payloads for
        the same keys/time raise: choosing one would silently discard data.
        Empty responses may omit all columns because they contain no rows.
        """
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("timeseries_cache requires a pandas DataFrame result")
        for name in frame.columns:
            _identifier(name)
        if len({name.casefold() for name in frame.columns}) != len(frame.columns):
            raise ValueError("Returned DataFrame must have unique column names")
        missing = set(self.identity) - set(frame.columns)
        if missing and len(frame.index):
            raise ValueError(f"Returned DataFrame is missing cache columns: {sorted(missing)}")
        if frame.empty:
            return frame.reindex(columns=[*frame.columns, *sorted(missing)]).astype(object)
        if frame[list(self.keys)].isna().any().any():
            raise ValueError("Cache keys must not contain null values")
        rows = frame.copy()
        times = frame[self.timestamp]
        if isinstance(times.dtype, pd.DatetimeTZDtype) and not times.hasnans:
            rows[self.timestamp] = times.dt.as_unit("ns").array.asi8
        else:
            rows[self.timestamp] = [_timestamp(value) for value in times]
        rows = rows.astype(object).where(rows.notna(), None)
        for key in self.keys:
            rows[key] = pd.Series((_key_value(v) for v in rows[key]), index=rows.index, dtype=object)
        for name in rows.columns.difference(self.identity):
            rows[name] = pd.Series((_encode_payload(value) for value in rows[name]), index=rows.index, dtype=object)
        identity = rows[list(self.identity)].copy()
        for key in self.keys:
            identity[key] = pd.Series((self._match_key(v) for v in identity[key]), index=rows.index, dtype=object)
        duplicates = identity.duplicated(keep=False)
        if duplicates.any():
            compared = rows.loc[duplicates].copy()
            compared[list(self.identity)] = identity.loc[duplicates]
            if compared.drop_duplicates().duplicated(list(self.identity)).any():
                raise ValueError("Returned rows disagree for these keys and timestamp; include another identifying key")
            rows = rows.loc[~identity.duplicated(keep="last")]
        return rows

    def _ensure_schema(self, db, rows):
        """Create the observations table if possible and check returned columns.

        A response establishes columns when it supplies rows or payload headers.
        A completely empty DataFrame establishes coverage alone, leaving table
        creation until payload columns are known. Later writes cannot introduce
        new columns; changing keys or adding columns requires a fresh cache.
        """
        has_rows_table = self._check_schema(db)
        db.execute("CREATE TABLE IF NOT EXISTS rangeframe_layout "
                   "(id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL, collation TEXT NOT NULL)")
        db.execute("INSERT OR IGNORE INTO rangeframe_layout VALUES (1, ?, ?)",
                   (json.dumps(self.identity), self._collation))
        if not has_rows_table:
            # An empty response without payload columns does not establish a schema.
            if rows.empty and set(rows.columns) == set(self.identity):
                return False
            declarations = [
                _identifier(name) + (" INTEGER NOT NULL" if name == self.timestamp else
                                     " NOT NULL COLLATE " + self._collation if name in self.keys else "")
                for name in rows.columns
            ]
            primary = ", ".join(_identifier(name) for name in self.identity)
            db.execute(f"CREATE TABLE observations ({', '.join(declarations)}, PRIMARY KEY ({primary}))")
        existing = {column[1] for column in db.execute("PRAGMA table_info(observations)")}
        if not set(rows.columns) <= existing:
            raise ValueError("Returned columns changed. Use a fresh cache path.")
        return True

    def _insert_rows(self, db, rows):
        """Insert rows, updating supplied payload fields on primary-key conflicts.

        The caller owns the transaction. Bound parameters keep values out of
        SQL text. A payload NULL overwrites an existing value on an update.
        """
        columns = ", ".join(_identifier(name) for name in rows.columns)
        placeholders = ", ".join("?" for _ in rows.columns)
        keys = ", ".join(_identifier(name) for name in self.identity)
        payload = [name for name in rows.columns if name not in self.identity]
        updates = ", ".join(f"{_identifier(name)}=excluded.{_identifier(name)}" for name in payload)
        conflict = f"DO UPDATE SET {updates}" if updates else "DO NOTHING"
        db.executemany(f"INSERT INTO observations ({columns}) VALUES ({placeholders}) "
                       f"ON CONFLICT ({keys}) {conflict}", rows.itertuples(index=False, name=None))

    def write(self, frame):
        """Save a DataFrame atomically without recording fetched coverage.

        Existing observations with the same keys/time update their supplied
        payload fields. Empty frames do nothing. Invalid rows or an SQL failure
        leave previously stored observations unchanged.

        This stores rows already in memory. It cannot establish which continuous
        intervals were queried, so a later load() can still fetch these times.
        Use load() or the decorator to track coverage automatically.
        """
        rows = self._prepare(frame)
        if rows.empty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._ensure_schema(db, rows)
            self._insert_rows(db, rows)
        logger.info("Saved %d observations to %s", len(rows), self.path)

    def _where(self, filters, start, end):
        """Build a parameterized WHERE clause for keys and integer time bounds.

        Key filters accept scalars or lists/tuples. Omitted keys are unrestricted
        for reading; an empty filter list matches no rows. Bounds are half-open.
        """
        unknown = set(filters) - set(self.keys)
        if unknown:
            raise ValueError(f"Unknown cache keys: {sorted(unknown)}")
        conditions, parameters = [], []
        for key, values in filters.items():
            values = list(values) if isinstance(values, (list, tuple)) else [values]
            conditions.append(f"{self._key_sql(key)} IN ({', '.join('?' for _ in values)})")
            parameters.extend(_key_value(value) for value in values)
        for bound, operator in ((start, ">="), (end, "<")):
            if bound is not None:
                conditions.append(f"{_identifier(self.timestamp)} {operator} ?")
                parameters.append(bound)
        return " WHERE " + " AND ".join(conditions) if conditions else "", parameters

    def read(self, *, start=None, end=None, filters=None, **keys):
        """Read stored rows without fetching or authenticating.

        Args:
            start: Optional inclusive, timezone-aware lower bound.
            end: Optional exclusive, timezone-aware upper bound.
            filters: Optional mapping of key filters, including keys named start or end.
            **keys: Configured key names, each with a scalar or list/tuple filter.
                Omitted filters return all stored values for that key.

        Returns:
            A DataFrame with every stored column, sorted by keys and timestamp.
            Timestamps are reconstructed in UTC. An unwritten cache returns an
            empty frame with the known identity columns and creates no file.

        Example for keys=["symbol", "venue"]::

            cache.read(symbol=["ACME"], venue="XNAS",
                       start="2026-01-01T00:00:00Z", end="2026-02-01T00:00:00Z")

        This method uses start/end for filtering saved rows. The decorated fetch
        function uses start_timestamp/end_timestamp for its request arguments.
        """
        start = _timestamp(start) if start is not None else None
        end = _timestamp(end) if end is not None else None
        if start is not None and end is not None and start >= end:
            raise ValueError("start must be before end")
        if filters is not None:
            if keys.keys() & filters.keys():
                raise ValueError("Specify each key filter only once")
            keys = {**filters, **keys}
        where, parameters = self._where(keys, start, end)
        return self._read_rows(where, parameters)

    def _read_rows(self, where, parameters, series=None):
        """Read an exact selection in one snapshot, including sparse multi-key requests."""
        empty = pd.DataFrame(columns=self.identity)
        empty[self.timestamp] = pd.Series(dtype="datetime64[ns, UTC]")
        if not self.path.exists():
            return empty
        order = ", ".join(_identifier(name) for name in self.identity)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("BEGIN")
            if not self._check_schema(db):
                return empty
            source = "observations"
            if series is not None:
                # Drive indexed lookups from the requested tuples. Each tuple is unique.
                names = ", ".join(_identifier(key) for key in self.keys)
                fields = ", ".join(self._key_sql(key) for key in self.keys)
                placeholders = ", ".join("?" for _ in self.keys)
                db.execute(f"CREATE TEMP TABLE wanted ({fields})")
                db.executemany(f"INSERT INTO wanted VALUES ({placeholders})",
                               (tuple(row[k] for k in self.keys) for row in series))
                source = f"wanted CROSS JOIN observations USING ({names})"
            cursor = db.execute(f"SELECT observations.* FROM {source}{where} ORDER BY {order}", parameters)
            names = [col[0] for col in cursor.description]
            records = cursor.fetchall()
        columns = {}
        for name, values in zip(names, zip(*records) if records else [()] * len(names)):
            if name == self.timestamp:
                columns[name] = pd.to_datetime(list(values), unit="ns", utc=True)
            else:
                if name not in self.keys:
                    values = [_decode_payload(v) for v in values]
                columns[name] = _result_column(values)
        return pd.DataFrame(columns)

    def _series_key(self, series):
        """Identify a series in coverage using SQLite's key matching."""
        return json.dumps({key: self._match_key(value) for key, value in series.items()},
                          sort_keys=True, allow_nan=False)

    def _coverage(self, requests, start, end):
        """Read successfully queried intervals overlapping this request.

        No file or coverage table means no known intervals, as on first use or
        after write() alone. Observation timestamps never imply coverage.
        """
        coverage = defaultdict(list)
        if self.path.exists():
            with closing(sqlite3.connect(self.path, timeout=30)) as db:
                db.execute("BEGIN")
                self._check_schema(db)
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='coverage'").fetchone():
                    keys = list(requests)
                    for offset in range(0, len(keys), 500):
                        batch = keys[offset:offset + 500]
                        slots = ", ".join("?" for _ in batch)
                        rows = db.execute(f'SELECT series, start, "end" FROM coverage WHERE series IN ({slots}) '
                                          'AND "end">? AND start<?', (*batch, start, end))
                        for key, left, right in rows:
                            coverage[key].append((left, right))
        return coverage

    def _store_window(self, rows, batch, left, right):
        """Commit filtered observations and coverage together for one fetched window."""
        # Keep only the requested combinations and bounds if a source overfetches.
        rows = rows[(rows[self.timestamp] >= left) & (rows[self.timestamp] < right)]
        requested = {tuple(self._match_key(row[key]) for key in self.keys) for row in batch}
        identities = rows[list(self.keys)].itertuples(index=False, name=None)
        rows = rows.loc[[tuple(self._match_key(v) for v in identity) in requested for identity in identities]]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            # Replace just this portion, so a refresh also removes vanished rows.
            if self._ensure_schema(db, rows):
                for filters in batch:
                    where, parameters = self._where(filters, left, right)
                    db.execute(f"DELETE FROM observations{where}", parameters)
                self._insert_rows(db, rows)
            db.execute('CREATE TABLE IF NOT EXISTS coverage (series TEXT, start INTEGER, "end" INTEGER, '
                       'PRIMARY KEY(series, start, "end"))')
            # Merge touching/overlapping coverage in the same transaction.
            for row in batch:
                key = self._series_key(row)
                touching = 'WHERE series=? AND start<=? AND "end">=?'
                bounds = (key, right, left)
                low, high = db.execute(f'SELECT MIN(start), MAX("end") FROM coverage {touching}',
                                       bounds).fetchone()
                if low is not None:
                    db.execute(f"DELETE FROM coverage {touching}", bounds)
                db.execute("INSERT INTO coverage VALUES (?, ?, ?)",
                           (key, min(left, low) if low is not None else left,
                            max(right, high) if high is not None else right))
        logger.info("Committed %d observations and coverage for %d series", len(rows), len(batch))

    def load(self, series, start, end, fetch, *, force_cache_miss=False):
        """Fetch missing series in UTC calendar-month windows, committing each.

        Bounds are timezone-aware, start-inclusive and end-exclusive. ``fetch``
        receives series dicts and UTC bounds, and returns a DataFrame. Empty
        responses establish coverage; failed windows do not. Earlier successful
        windows remain cached for a subsequent normal run. ``force_cache_miss``
        deliberately refreshes all requested intervals, including cached windows.
        Return all requested observations without filling nulls or source gaps.
        """
        start, end = _timestamp(start), _timestamp(end)
        if start >= end:
            raise ValueError("start must be before end")
        requests = {}
        for row in series:
            if set(row) != set(self.keys):
                raise ValueError("Each series must specify all cache keys")
            row = {key: _key_value(row[key]) for key in self.keys}
            requests[self._series_key(row)] = row
        covered = {} if force_cache_miss else self._coverage(requests, start, end)
        windows = _missing_windows(requests, covered, start, end)
        logger.info(
            "Cache request: %d series, %d missing time windows | path=%s",
            len(requests), len(windows), self.path,
        )
        for (left, right), batch in windows.items():
            # Fetch and validate before touching saved rows.
            left_time, right_time = pd.Timestamp(left, tz="UTC"), pd.Timestamp(right, tz="UTC")
            logger.info("Fetching %d series from %s to %s", len(batch), left_time, right_time)
            try:
                rows = self._prepare(fetch(batch, left_time, right_time))
            except Exception:
                logger.error("Fetch failed for [%s, %s); completed windows remain cached", left_time, right_time)
                raise
            logger.info("Fetched %d observations; matching requested series", len(rows))
            self._store_window(rows, batch, left, right)
        where, parameters = self._where({}, start, end)
        result = self._read_rows(where, parameters, requests.values())
        logger.info("Returning %d observations from SQLite", len(result))
        return result


def timeseries_cache(fetch=None, *, path, keys, timestamp, start_arg="start_timestamp",
                     end_arg="end_timestamp", case_sensitive=False):
    """Decorate a DataFrame loader with incremental SQLite caching.

    Args:
        fetch: Function to wrap; supplied automatically with @timeseries_cache.
            Pass an existing callable explicitly to create a cached copy.
        path: SQLite filename, for example ".cache/signals.sqlite".
        keys: List/tuple of names shared by function arguments and DataFrame
            columns, for example ["symbol", "venue"].
        timestamp: Returned column identifying time, for example "timestamp".
        start_arg, end_arg: Names of the loader's inclusive and exclusive bounds.
        case_sensitive: Match string series keys exactly when True.

    The wrapped function accepts named start_timestamp/end_timestamp parameters
    and returns a pandas DataFrame with the keys, timestamp, and any payload.
    It must accept key lists and aware pandas Timestamps for the adjusted calls.
    Other arguments pass through unchanged and do not distinguish cached series.

    Missing intervals invoke the original function; a full hit skips it entirely.
    Pass force_cache_miss=True to refresh. Loaders that accept the flag receive it.

    Returns a function with the original name/docstring/signature and a .cache
    attribute exposing TimeSeriesCache. The source data and full requested result
    follow the validation, coverage, and refresh rules described by load().

    Example::

        cached_fetch = timeseries_cache(
            fetch_function, path=".cache/signals.sqlite",
            keys=["symbol", "venue"], timestamp="timestamp",
        )
        saved = cached_fetch.cache.read(symbol="ACME")
    """
    cache = TimeSeriesCache(path, keys=keys, timestamp=timestamp, case_sensitive=case_sensitive)
    parameters = (*cache.keys, start_arg, end_arg, "force_cache_miss")
    if len(set(parameters)) != len(parameters):
        raise ValueError("Series keys, time arguments and the refresh flag must have distinct names")

    def decorate(fetch):
        sig = signature(fetch)
        named = {name for name, param in sig.parameters.items()
                 if param.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)}
        missing = set(parameters[:-1]) - named
        if missing:
            raise ValueError(f"Loader is missing required parameters: {sorted(missing)}")
        accepts_refresh = ("force_cache_miss" in named or
                           any(p.kind == Parameter.VAR_KEYWORD for p in sig.parameters.values()))

        @wraps(fetch)
        def wrapped(*args, **kwargs):
            series_keys = cache.keys
            refresh = kwargs.get("force_cache_miss", False)
            if not accepts_refresh:
                kwargs.pop("force_cache_miss", None)
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            series = _requested_series(bound.arguments, series_keys)
            start = bound.arguments[start_arg]
            end = bound.arguments[end_arg]
            refresh = bound.arguments.get("force_cache_miss", refresh)

            def fetch_missing(missing_series, window_start, window_end):
                frames = []
                for batch in _batch_requests(missing_series, series_keys):
                    bound.arguments.update(batch)
                    bound.arguments[start_arg] = window_start
                    bound.arguments[end_arg] = window_end
                    frame = fetch(*bound.args, **bound.kwargs)
                    if not isinstance(frame, pd.DataFrame):
                        raise TypeError("timeseries_cache requires a pandas DataFrame result")
                    frames.append(frame)
                return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

            return cache.load(series=series, start=start, end=end, fetch=fetch_missing, force_cache_miss=refresh)

        wrapped.cache = cache
        return wrapped

    return decorate(fetch) if fetch is not None else decorate
