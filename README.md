# Rangeframe Cache

Cache a pandas loader by series and time range. If Friday's prices are already on disk and you request Friday through Monday, the loader fetches only the uncovered part. A successful response with zero rows counts as covered, so repeated requests for a market holiday can run offline.

The package also provides a key-value cache for API responses, metadata and bytes. Both caches use a local SQLite file and persist across Python sessions.

## Install

Install directly from GitHub with an account that has access to the repository.

```sh
python -m pip install git+https://github.com/YacineBelHadj/rangeframe-cache.git
```

To install from a local checkout, run this from the folder containing this README.

```sh
python -m pip install .
```

Requires Python 3.10+ and pandas 2.1+. To install in another environment, pass the path to this directory or the built `.whl` file to that environment's `python -m pip install`.

## Cache stock prices

This example runs offline with two sample daily closing prices. In an application, replace the body of `prices` with the call to your provider. The cache supplies lists of symbols and timezone-aware pandas timestamps to the loader.

```python
import pandas as pd
from rangeframe_cache import timeseries_cache

bars = pd.DataFrame({
    "symbol": ["ACME", "ACME"],
    "time": pd.to_datetime(["2025-12-05", "2025-12-08"], utc=True),
    "close": [100.0, 103.5],
})

@timeseries_cache(path=".cache/daily-prices.sqlite", keys=["symbol"],
                  timestamp="time", start_arg="start", end_arg="end")
def prices(symbol, start, end):
    print("Fetching", symbol, start.date(), end.date())
    return bars[bars.symbol.isin(symbol) & (bars.time >= start) & (bars.time < end)]

friday = "2025-12-05T00:00Z"
monday = "2025-12-08T00:00Z"
tuesday = "2025-12-09T00:00Z"

prices("ACME", friday, monday)          # Fetches Friday through Sunday.
week = prices("ACME", friday, tuesday)  # Fetches Monday and returns both closes.
prices("ACME", friday, tuesday)         # Fully cached.
print(week[["time", "close"]])
```

- **Read offline.** `prices.cache.read(symbol="ACME", start=friday, end=tuesday)` reads only saved rows.
- **Refresh revised prices.** `prices("ACME", monday, tuesday, force_cache_miss=True)` replaces Monday's rows. This also handles a provider withdrawing a record.
- **Choose the series identity.** A cache file holds one time-series dataset. Use a distinct file per provider or dataset. Put every dimension that changes the result, such as currency, venue or bar interval, in `keys` and return those columns. Extra arguments such as a timeout pass through to the loader. They do not participate in cache identity.
- **Choose key matching.** String keys ignore ASCII case by default. Pass `case_sensitive=True` when `"abc"` and `"ABC"` identify different series. Keys can also be finite numbers.

## Use an existing loader

Wrap an existing function with `timeseries_cache(loader, path=..., keys=..., timestamp=...)`. The default time parameter names are `start_timestamp` and `end_timestamp`. Key columns must have the same names as the loader's key parameters.

For a loader that takes a list of individual series instead of separate lists per dimension, use `TimeSeriesCache` directly. Given a function `fetch_measurements(series, start, end)` that returns a DataFrame, the integration looks like this.

```python
from rangeframe_cache import TimeSeriesCache

sensors = TimeSeriesCache(".cache/measurements.sqlite",
                          keys=["station", "sensor"], timestamp="observed_at")
rows = sensors.load(
    [{"station": "north", "sensor": "wind"}, {"station": "south", "sensor": "rain"}],
    "2025-12-01T00:00Z", "2025-12-08T00:00Z", fetch_measurements,
)
```

Each loader response must cover its complete request. Finish any provider pagination before returning and raise an exception on a failed or incomplete fetch. Ranges include the start and exclude the end. Missing ranges are split at UTC month boundaries. A successful window saves its rows and coverage in one transaction. If a later fetch fails, the next call resumes at the missing window.

Results use UTC timestamps with nanosecond precision. Every row must have a unique identity formed by its series keys and timestamp. Identical duplicates collapse. Conflicting duplicates raise an error. For trade-level data, include a trade ID when multiple trades share the same timestamp.

The first response with payload columns establishes the table schema. Payload columns support SQLite scalars, nulls and JSON-compatible lists. A changed set of columns that introduces new fields requires a fresh cache path. `sensors.write(frame)` upserts observations you already have. Only a successful loader response establishes coverage.

## Cache values without timestamps

```python
from rangeframe_cache import ValueCache

cache = ValueCache(".cache/metadata.sqlite")
cache.set("instrument:ACME", {"currency": "USD", "exchange": "XNAS"}, ttl=3600)
instrument = cache.get("instrument:ACME")

# Supply your own zero-argument loader. It runs only if the entry is missing or expired.
def load_categories():
    return ["equities", "bonds"]

categories = cache.get_or_fetch("categories", load_categories, ttl=3600)
cache.set("chart-thumbnail", b"sample bytes")
cache.delete("chart-thumbnail")
```

Keys are case-sensitive strings. Values can be JSON objects with string keys, lists, strings, finite numbers, booleans, `None`, or raw bytes. Omit `ttl` to keep an entry until you replace or delete it. `get(key)` raises `KeyError` on a miss. `get(key, default)` returns your fallback. Concurrent callers may both run a loader for the same miss. Each successful write is atomic.

## Origin and tests

The interval cache was extracted from the [SCADA modeling cache](https://github.com/YacineBelHadj/scada-modeling/blob/5e8a9d3ef8421824b6f00df82b05eaafe6c68b37/src/scada_modelling/timeseries_cache.py).

After installation, run `python -m unittest discover -s tests` from this directory.
