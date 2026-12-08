"""Persistent storage for named JSON values and byte strings."""

import json
import math
import sqlite3
import time
from contextlib import closing
from pathlib import Path


_MISSING = object()


def _encode(value):
    if isinstance(value, bytes):
        return value
    encoded = json.dumps(value, separators=(",", ":"), allow_nan=False)
    if json.loads(encoded) != value:
        raise TypeError("Use JSON types (including string object keys) or bytes")
    return encoded


def _check_key(key):
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a nonempty string")


def _check_ttl(ttl):
    if ttl is not None and (
        not isinstance(ttl, (int, float)) or isinstance(ttl, bool)
        or not math.isfinite(ttl) or ttl <= 0
    ):
        raise ValueError("ttl must be a positive finite number of seconds")


class ValueCache:
    """Cache JSON-compatible Python values or raw bytes by a case-sensitive string key.

    Optional TTLs are in seconds. Separate instances can share a database file.
    """

    def __init__(self, path):
        self.path = Path(path).expanduser()
        if str(self.path) == ":memory:":
            raise ValueError("Use an on-disk SQLite path")

    def set(self, key, value, *, ttl=None):
        """Insert or replace a value, optionally setting an expiry in seconds."""
        _check_key(key)
        _check_ttl(ttl)
        payload = _encode(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS cache_values "
                "(key TEXT PRIMARY KEY, payload NOT NULL, expires REAL)"
            )
            expires = None if ttl is None else time.time() + ttl
            db.execute(
                "INSERT INTO cache_values VALUES (?, ?, ?) ON CONFLICT(key) "
                "DO UPDATE SET payload=excluded.payload, expires=excluded.expires",
                (key, payload, expires),
            )

    def get(self, key, default=_MISSING):
        """Return a live value, or the supplied default. A miss otherwise raises KeyError."""
        _check_key(key)
        if self.path.is_file():
            with closing(sqlite3.connect(self.path, timeout=30)) as db:
                if self._has_table(db):
                    row = db.execute(
                        "SELECT payload FROM cache_values WHERE key=? "
                        "AND (expires IS NULL OR expires>?)", (key, time.time()),
                    ).fetchone()
                    if row is not None:
                        payload = row[0]
                        return payload if isinstance(payload, bytes) else json.loads(payload)
        if default is _MISSING:
            raise KeyError(key)
        return default

    def get_or_fetch(self, key, fetch, *, ttl=None):
        """Call a zero-argument loader on a miss. Only a successful result is saved."""
        _check_ttl(ttl)
        try:
            return self.get(key)
        except KeyError:
            pass
        value = fetch()
        self.set(key, value, ttl=ttl)
        return value

    def delete(self, key):
        """Remove the entry. Return True if an entry existed, including an expired one."""
        _check_key(key)
        if self.path.is_file():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                if self._has_table(db):
                    return db.execute("DELETE FROM cache_values WHERE key=?", (key,)).rowcount > 0
        return False

    @staticmethod
    def _has_table(db):
        return db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cache_values'"
        ).fetchone() is not None
