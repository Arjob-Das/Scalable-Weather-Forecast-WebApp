import os
import math
import sqlite3
import time
import datetime
import json
import tempfile
import uuid

ALLOWED_INSIGHT_TYPES = frozenset({
    "temperature",
    "humidity",
    "precipitation",
    "wind_radiation",
})

ORDERED_INSIGHT_TYPES = (
    "temperature",
    "humidity",
    "precipitation",
    "wind_radiation",
)


def normalize_insight_type(raw_type: str) -> str:
    """Normalize and validate an insight type string."""
    normalized = raw_type.replace("-", "_").lower().strip()
    if normalized not in ALLOWED_INSIGHT_TYPES:
        raise ValueError(
            f"Invalid insight type '{raw_type}'. Allowed: {sorted(ALLOWED_INSIGHT_TYPES)}"
        )
    return normalized


def get_configured_insight_types() -> list[str]:
    """Return normalized insight types configured for this pod via INSIGHT_TYPE."""
    raw = os.environ.get("INSIGHT_TYPE")
    if raw is None or not raw.strip():
        return list(ORDERED_INSIGHT_TYPES)
    return [normalize_insight_type(raw)]


def coord_key(lat: float, lon: float) -> str:
    """Canonical key for a (lat, lon) pair rounded to 2 decimals, normalizing -0.0."""
    r_lat = round(float(lat), 2) + 0.0
    r_lon = round(float(lon), 2) + 0.0
    return f"{r_lat}_{r_lon}"


def insight_cache_key(lat: float, lon: float, insight_type: str) -> str:
    """Canonical cache and lock key for a (lat, lon, insight_type) tuple."""
    return f"{coord_key(lat, lon)}_{normalize_insight_type(insight_type)}"


def utc_now() -> datetime.datetime:
    """Return timezone-naive UTC datetime without deprecated utcnow()."""
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

# Configurable thresholds via environment
CITY_OUTDATED_THRESHOLD_HOURS = float(
    os.environ.get("CITY_OUTDATED_THRESHOLD_HOURS", "48")
)
# Stale in_progress lock timeout (minutes) — if a pod crashes mid-work
STALE_LOCK_TIMEOUT_MINUTES = 15

POD_ID = os.environ.get("POD_ID", os.environ.get("HOSTNAME", "unknown"))

DB_DIR = os.environ.get("DB_DIR")
if not DB_DIR:
    # If not set, check if we are running locally and models/ai-service exists
    _BASE = os.path.dirname(os.path.abspath(__file__))
    _local_models_ai = os.path.abspath(
        os.path.join(_BASE, "..", "models", "ai-service"))
    if os.path.exists(_local_models_ai):
        DB_DIR = _local_models_ai
    else:
        DB_DIR = _BASE
DB_PATH = os.path.join(DB_DIR, "cache.db")

def _parse_created_at(created_at_str: str | None) -> datetime.datetime | None:
    """Parse an ISO/SQLite timestamp to naive UTC datetime, or None if malformed."""
    if not created_at_str or not isinstance(created_at_str, str):
        return None
    try:
        dt = datetime.datetime.fromisoformat(created_at_str.strip().replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _is_sqlite_lock_error(exc: Exception) -> bool:
    """Return True if a SQLite OperationalError indicates a locked or busy database."""
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg


def get_db_connection():
    # Set a generous 30-second busy timeout and normal sync per connection.
    # WAL journal mode is configured once in init_db() to avoid write-lock
    # contention on every connection open.
    for attempt in range(10):
        conn = None
        try:
            conn = sqlite3.connect(DB_PATH, timeout=30.0)
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn
        except sqlite3.OperationalError as e:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            if _is_sqlite_lock_error(e) and attempt < 9:
                time.sleep(0.5 + attempt * 0.5)
            else:
                raise e

def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    os.makedirs(os.path.join(DB_DIR, "finetuned"), exist_ok=True)
    for attempt in range(10):
        conn = None
        try:
            conn = get_db_connection()
            conn.execute("PRAGMA journal_mode=WAL;")
            c = conn.cursor()
            c.execute("""
                CREATE TABLE IF NOT EXISTS insights_cache (
                    key TEXT PRIMARY KEY,
                    response TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS system_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS city_training_state (
                    city_key  TEXT PRIMARY KEY,
                    lat       REAL,
                    lon       REAL,
                    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS city_processing_lock (
                    city_key      TEXT PRIMARY KEY,
                    status        TEXT NOT NULL DEFAULT 'pending',
                    pod_id        TEXT,
                    started_at    TIMESTAMP,
                    completed_at  TIMESTAMP,
                    updated_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.commit()
            return
        except sqlite3.OperationalError as e:
            if _is_sqlite_lock_error(e) and attempt < 9:
                print(f"[db] Database locked/busy during init_db, retrying in 1s (attempt {attempt+1}/10)...")
                time.sleep(1.0)
            else:
                raise e
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

def _city_key(lat: float, lon: float) -> str:
    """Canonical key for a (lat, lon) pair rounded to 2 decimal places."""
    return coord_key(lat, lon)


def _training_state_key(lat: float, lon: float, field_type: str | None = None) -> str:
    """Canonical key for city_training_state, optionally scoped by field_type."""
    if field_type is not None:
        return insight_cache_key(lat, lon, field_type)
    return coord_key(lat, lon)


def record_city_ml_fetched(lat: float, lon: float, field_type: str | None = None):
    """Record that ML predictions were successfully processed for this city (and optional field_type)."""
    key = _training_state_key(lat, lon, field_type)
    conn = None
    try:
        conn = get_db_connection()
        now_str = utc_now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            "INSERT OR REPLACE INTO city_training_state (city_key, lat, lon, fetched_at) VALUES (?, ?, ?, ?)",
            (key, lat, lon, now_str)
        )
        conn.commit()
    except Exception as e:
        print(f"[city_state] Failed to record ML fetch for ({lat}, {lon}, {field_type}): {e}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def is_city_ml_fetched_recently(
    lat: float,
    lon: float,
    ttl_hours: float = 24.0,
    field_type: str | None = None,
) -> bool:
    """Return True if ML predictions were processed for this city (and optional field_type) within ttl_hours."""
    key = _training_state_key(lat, lon, field_type)
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT fetched_at FROM city_training_state WHERE city_key = ?", (key,))
        row = c.fetchone()
        if row:
            fetched_at = _parse_created_at(row[0])
            if fetched_at is not None:
                age_seconds = (utc_now() - fetched_at).total_seconds()
                return age_seconds < ttl_hours * 3600
    except Exception as e:
        print(f"[city_state] Failed to check ML fetch state for ({lat}, {lon}, {field_type}): {e}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return False

def update_last_activity():
    conn = None
    try:
        conn = get_db_connection()
        conn.execute("BEGIN IMMEDIATE;")
        c = conn.cursor()
        now_str = str(time.time())
        c.execute("INSERT OR REPLACE INTO system_metadata (key, value) VALUES ('last_activity_time', ?)", (now_str,))
        conn.commit()
    except Exception as e:
        print(f"Error updating last activity: {e}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

def get_last_activity() -> float:
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT value FROM system_metadata WHERE key = 'last_activity_time'")
        row = c.fetchone()
        if row:
            return float(row[0])
    except Exception:
        pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return 0.0

def _ai_finetuned_path_from_key(key: str) -> str | None:
    parts = key.split("_")
    if len(parts) < 3:
        return None
    try:
        lat = float(parts[0])
        lon = float(parts[1])
    except ValueError:
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    insight_type = "_".join(parts[2:]).lower().strip()
    if insight_type not in ALLOWED_INSIGHT_TYPES:
        return None
    finetuned_dir = os.path.realpath(os.path.join(DB_DIR, "finetuned"))
    candidate = os.path.realpath(
        os.path.join(finetuned_dir, f"insights_{coord_key(lat, lon)}_{insight_type}.json")
    )
    if not candidate.startswith(finetuned_dir + os.sep):
        return None
    return candidate


def _decode_cache_row(response_str: str, created_at_str: str | None) -> dict | None:
    """Parse a SQLite insights_cache row, applying generating timeout rules."""
    data = json.loads(response_str)
    if not isinstance(data, dict):
        return None

    # Return generating state if it hasn't timed out (10 minutes)
    if data.get("status") == "generating":
        created_at = _parse_created_at(created_at_str)
        if created_at is None or (utc_now() - created_at).total_seconds() > 600:
            return None  # Stale or malformed generating placeholder, treat as cache miss
        return data

    # Cached WEATHER insights persist until forecast signature mismatch; reserve_cache_key()
    # additionally permits replacing entries older than 86400s when entered (miss/mismatch/direct reserve).
    data["cached"] = True
    data["generated_at"] = data.get("generated_at") or created_at_str
    return data


def get_cache(key: str) -> dict | None:
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("SELECT response, created_at FROM insights_cache WHERE key = ?", (key,))
        row = c.fetchone()
        if row:
            return _decode_cache_row(row[0], row[1])
    except Exception as e:
        print(f"Cache read error: {e}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    # Fallback to secondary file cache
    try:
        path = _ai_finetuned_path_from_key(key)
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if not isinstance(data, dict) or data.get("status") == "generating":
                return None

            generated_at_str = data.get("generated_at") or utc_now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[cache HIT] Secondary file cache hit for {key}")
            # Write it back to database without clobbering any concurrent reservation/write
            restore_conn = None
            try:
                restore_conn = get_db_connection()
                c = restore_conn.cursor()
                c.execute(
                    "INSERT OR IGNORE INTO insights_cache (key, response, created_at) VALUES (?, ?, ?)",
                    (key, json.dumps(data), generated_at_str)
                )
                inserted = c.rowcount
                restore_conn.commit()
                if inserted == 0:
                    c.execute("SELECT response, created_at FROM insights_cache WHERE key = ?", (key,))
                    existing_row = c.fetchone()
                    if existing_row:
                        return _decode_cache_row(existing_row[0], existing_row[1])
            except Exception as db_err:
                print(f"Failed to restore DB cache from file: {db_err}")
            finally:
                if restore_conn is not None:
                    try:
                        restore_conn.close()
                    except Exception:
                        pass

            data["cached"] = True
            return data
    except Exception as e:
        print(f"Secondary file cache read error for {key}: {e}")

    return None


def set_cache(key: str, data: dict, owner_token: str | None = None) -> bool:
    """
    Persist cached insights to SQLite and the secondary JSON file.

    When owner_token is provided, the SQLite update only succeeds if the
    existing row's owner_token matches, preventing slow/aborted pods from
    clobbering another pod's active reservation or fresher write.

    Returns True when the SQLite write commits, False on ownership mismatch or error.
    """
    now_str = utc_now().strftime("%Y-%m-%d %H:%M:%S")
    payload = dict(data)
    if not payload.get("generated_at"):
        payload["generated_at"] = now_str
    payload["updated_at"] = now_str
    serialized = json.dumps(payload)

    # Prepare secondary cache temp file before acquiring the SQLite write lock
    # so disk I/O stays off the lock while os.replace() executes atomically inside the transaction.
    secondary_path: str | None = None
    tmp_path: str | None = None
    try:
        candidate_path = _ai_finetuned_path_from_key(key)
        if candidate_path:
            target_dir = os.path.dirname(candidate_path)
            os.makedirs(target_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=target_dir, suffix=".tmp", prefix="insight_")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                    f.write("\n")
                secondary_path = candidate_path
            except Exception:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
                tmp_path = None
                raise
    except Exception as e:
        print(f"Secondary file cache write error for {key}: {e}")

    def _cleanup_tmp() -> None:
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    def _replace_secondary_file() -> None:
        nonlocal tmp_path
        if not (secondary_path and tmp_path):
            return
        # Intentional trade-off: replace while holding the SQLite write lock to prevent
        # a paused stale writer from overwriting a newer secondary JSON file after commit.
        # If conn.commit() fails, the next valid cache write refreshes the file.
        try:
            os.replace(tmp_path, secondary_path)
            print(f"[cache] Secondary cache file persisted (atomic): {secondary_path}")
        except Exception as e:
            print(f"Secondary file cache write error for {key}: {e}")
            _cleanup_tmp()
        finally:
            tmp_path = None

    conn = None
    try:
        conn = get_db_connection()
        conn.execute("BEGIN IMMEDIATE;")
        c = conn.cursor()
        if owner_token is not None:
            c.execute("SELECT response FROM insights_cache WHERE key = ?", (key,))
            row = c.fetchone()
            if row is None:
                conn.rollback()
                _cleanup_tmp()
                print(f"[cache] Skipping fenced set_cache for {key}: reservation missing")
                return False
            try:
                existing = json.loads(row[0])
            except Exception:
                existing = {}
            if not isinstance(existing, dict) or existing.get("owner_token") != owner_token:
                conn.rollback()
                _cleanup_tmp()
                print(f"[cache] Skipping fenced set_cache for {key}: owner_token mismatch")
                return False
            c.execute(
                "UPDATE insights_cache SET response = ?, created_at = ? WHERE key = ?",
                (serialized, now_str, key),
            )
        else:
            c.execute(
                "INSERT OR REPLACE INTO insights_cache (key, response, created_at) VALUES (?, ?, ?)",
                (key, serialized, now_str),
            )
        _replace_secondary_file()
        conn.commit()
    except Exception as e:
        print(f"Cache write error for {key}: {e}")
        _cleanup_tmp()
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    return True


def reserve_cache_key(
    key: str,
    reserved_by: str = "normal",
    owner_token: str | None = None,
    expected_sig: str | None = None,
) -> bool:
    """
    Atomically reserve a cache key in a single BEGIN IMMEDIATE transaction.

    Replaces an existing row when:
    - It is a stale/malformed 'generating' placeholder (> 600s old)
    - It is a completed entry that is expired (> 86400s old or invalid timestamp)
      OR has a forecast_signature != expected_sig (when expected_sig is provided)
    """
    token = owner_token or uuid.uuid4().hex
    placeholder = json.dumps(
        {"status": "generating", "by": reserved_by, "owner_token": token}
    )

    conn = None
    try:
        conn = get_db_connection()
        conn.execute("BEGIN IMMEDIATE;")
        c = conn.cursor()
        now = utc_now()
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")

        # Check existing row
        c.execute("SELECT response, created_at FROM insights_cache WHERE key = ?", (key,))
        row = c.fetchone()
        if row:
            response_str, created_at_str = row
            created_at = _parse_created_at(created_at_str)

            try:
                data = json.loads(response_str)
            except Exception:
                data = {}

            is_generating = isinstance(data, dict) and (data.get("status") == "generating")
            if is_generating:
                can_replace = (
                    created_at is None
                    or (now - created_at).total_seconds() > 600
                )
            else:
                is_expired = (
                    not isinstance(data, dict)
                    or created_at is None
                    or (now - created_at).total_seconds() > 86400
                )
                is_sig_mismatch = (
                    expected_sig is not None
                    and isinstance(data, dict)
                    and data.get("forecast_signature") != expected_sig
                )
                can_replace = is_expired or is_sig_mismatch

            if can_replace:
                c.execute(
                    "UPDATE insights_cache SET response = ?, created_at = ? WHERE key = ?",
                    (placeholder, now_str, key),
                )
                conn.commit()
                return True
            else:
                conn.rollback()
                return False
        else:
            # Key does not exist, insert generating placeholder
            c.execute(
                "INSERT INTO insights_cache (key, response, created_at) VALUES (?, ?, ?)",
                (key, placeholder, now_str),
            )
            conn.commit()
            return True
    except sqlite3.IntegrityError:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return False
    except Exception as e:
        print(f"Error reserving key {key}: {e}")
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def _remove_secondary_cache_file(key: str):
    """Best-effort deletion of the secondary JSON cache file for key."""
    try:
        path = _ai_finetuned_path_from_key(key)
        if path and os.path.exists(path):
            os.remove(path)
            print(f"[cache] Deleted secondary cache file: {path}")
    except Exception as e:
        print(f"Error deleting secondary cache file for {key}: {e}")


def delete_cache_key(key: str, owner_token: str | None = None) -> bool:
    """
    Delete a cache key, always removing the secondary JSON file BEFORE
    deleting the SQLite row so get_cache() cannot resurrect stale file data.

    When owner_token is provided, deletion only proceeds if the SQLite row's
    owner_token matches (protecting another pod's active reservation or result).
    """
    if owner_token is not None:
        conn = None
        try:
            conn = get_db_connection()
            conn.execute("BEGIN IMMEDIATE;")
            c = conn.cursor()
            c.execute("SELECT response FROM insights_cache WHERE key = ?", (key,))
            row = c.fetchone()
            if row is None:
                conn.rollback()
                return False
            try:
                existing = json.loads(row[0])
            except Exception:
                existing = {}
            if not isinstance(existing, dict) or existing.get("owner_token") != owner_token:
                conn.rollback()
                return False

            # Delete secondary file BEFORE deleting the SQLite row
            _remove_secondary_cache_file(key)
            c.execute("DELETE FROM insights_cache WHERE key = ?", (key,))
            conn.commit()
            return True
        except Exception as e:
            print(f"Error deleting key {key}: {e}")
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # Unconditional delete: remove secondary JSON file BEFORE SQLite row
    _remove_secondary_cache_file(key)

    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute("DELETE FROM insights_cache WHERE key = ?", (key,))
        conn.commit()
        return True
    except Exception as e:
        print(f"Error deleting key {key}: {e}")
        return False
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


# ------------------------------------------------------------------ #
# Distributed City Processing Lock
# ------------------------------------------------------------------ #


def try_claim_city(
    city_key: str,
    pod_id: str = None,
    force_reclaim: bool = False,
) -> bool:
    """
    Attempt to atomically claim a city for processing.

    Returns True if the lock was acquired, False if another pod owns it.

    Claimable when:
    - Row doesn't exist (new city)
    - status == 'pending'
    - status == 'completed_outdated'
    - status == 'completed' and (force_reclaim is True or older than CITY_OUTDATED_THRESHOLD_HOURS)
    - status == 'in_progress' but older than STALE_LOCK_TIMEOUT_MINUTES
      (crashed pod recovery)

    NOT claimable when:
    - status == 'in_progress' and fresh (another pod is working on it — even with force_reclaim=True)
    - status == 'completed' and within CITY_OUTDATED_THRESHOLD_HOURS (when force_reclaim=False)
    """
    if pod_id is None:
        pod_id = POD_ID
    now = utc_now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    conn = None
    try:
        conn = get_db_connection()
        conn.execute("BEGIN IMMEDIATE;")
        c = conn.cursor()

        c.execute(
            "SELECT status, pod_id, started_at, completed_at, updated_at FROM city_processing_lock WHERE city_key = ?",
            (city_key,)
        )
        row = c.fetchone()

        if row is None:
            # New city — claim it
            c.execute(
                "INSERT INTO city_processing_lock (city_key, status, pod_id, started_at, updated_at) "
                "VALUES (?, 'in_progress', ?, ?, ?)",
                (city_key, pod_id, now_str, now_str)
            )
            conn.commit()
            print(f"[city_lock] Claimed NEW city {city_key} (pod={pod_id})")
            return True

        status, existing_pod, started_at_str, completed_at_str, updated_at_str = row

        if status == "pending" or status == "completed_outdated":
            c.execute(
                "UPDATE city_processing_lock SET status='in_progress', pod_id=?, started_at=?, updated_at=? "
                "WHERE city_key=?",
                (pod_id, now_str, now_str, city_key)
            )
            conn.commit()
            print(f"[city_lock] Claimed {status} city {city_key} (pod={pod_id})")
            return True

        if status == "in_progress":
            # Check if the existing lock is stale using updated_at (heartbeat) or started_at
            last_touch_str = updated_at_str or started_at_str
            last_touch = _parse_created_at(last_touch_str)
            age_minutes = (now - last_touch).total_seconds() / 60.0 if last_touch is not None else None
            if last_touch is None or age_minutes > STALE_LOCK_TIMEOUT_MINUTES:
                c.execute(
                    "UPDATE city_processing_lock SET status='in_progress', pod_id=?, started_at=?, updated_at=? "
                    "WHERE city_key=?",
                    (pod_id, now_str, now_str, city_key)
                )
                conn.commit()
                reason = "missing/unparseable timestamp" if last_touch is None else f"{age_minutes:.1f}min"
                print(
                    f"[city_lock] Reclaimed STALE lock on {city_key} "
                    f"(was held by {existing_pod}, {reason}, pod={pod_id})"
                )
                return True
            conn.rollback()
            return False

        if status == "completed":
            completed_at = _parse_created_at(completed_at_str)
            age_hours = (now - completed_at).total_seconds() / 3600.0 if completed_at is not None else None
            if not force_reclaim and completed_at is not None and age_hours < CITY_OUTDATED_THRESHOLD_HOURS:
                conn.rollback()
                return False
            c.execute(
                "UPDATE city_processing_lock SET status='in_progress', pod_id=?, started_at=?, updated_at=? "
                "WHERE city_key=?",
                (pod_id, now_str, now_str, city_key)
            )
            conn.commit()
            if force_reclaim:
                reason = "force_reclaim"
            elif completed_at is None:
                reason = "missing/unparseable timestamp"
            else:
                reason = f"age={age_hours:.1f}h"
            print(
                f"[city_lock] Claimed completed city {city_key} "
                f"({reason}, pod={pod_id})"
            )
            return True

        conn.rollback()
        return False

    except sqlite3.IntegrityError:
        try:
            conn.rollback()
        except Exception:
            pass
        return False
    except Exception as e:
        print(f"[city_lock] Error claiming city {city_key}: {e}")
        try:
            conn.rollback()
        except Exception:
            pass
        return False
    finally:
        try:
            if conn:
                conn.close()
        except Exception:
            pass


def release_city(city_key: str, status: str = "completed", pod_id: str = None):
    """
    Release a city lock.

    Args:
        city_key: The city identifier
        status: Target status — 'completed' on success, 'pending' on error
        pod_id: When provided, only release if currently owned by this pod_id.
    """
    now_str = utc_now().strftime("%Y-%m-%d %H:%M:%S")
    conn = None
    try:
        conn = get_db_connection()
        if status == "completed":
            if pod_id is not None:
                conn.execute(
                    "UPDATE city_processing_lock SET status=?, completed_at=?, updated_at=? WHERE city_key=? AND pod_id=?",
                    (status, now_str, now_str, city_key, pod_id)
                )
            else:
                conn.execute(
                    "UPDATE city_processing_lock SET status=?, completed_at=?, updated_at=? WHERE city_key=?",
                    (status, now_str, now_str, city_key)
                )
        else:
            if pod_id is not None:
                conn.execute(
                    "UPDATE city_processing_lock SET status=?, pod_id=NULL, updated_at=? WHERE city_key=? AND pod_id=?",
                    (status, now_str, city_key, pod_id)
                )
            else:
                conn.execute(
                    "UPDATE city_processing_lock SET status=?, pod_id=NULL, updated_at=? WHERE city_key=?",
                    (status, now_str, city_key)
                )
        conn.commit()
        print(f"[city_lock] Released city {city_key} -> {status}")
    except Exception as e:
        print(f"[city_lock] Error releasing city {city_key}: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def heartbeat_city(city_key: str, pod_id: str = None):
    """
    Update updated_at timestamp for an in_progress city lock.
    Prevents stale-lock reclamation during long LLM insight generations.
    """
    if pod_id is None:
        pod_id = POD_ID
    now_str = utc_now().strftime("%Y-%m-%d %H:%M:%S")
    conn = None
    try:
        conn = get_db_connection()
        conn.execute(
            "UPDATE city_processing_lock SET updated_at=? WHERE city_key=? AND status='in_progress' AND pod_id=?",
            (now_str, city_key, pod_id)
        )
        conn.commit()
    except Exception as e:
        print(f"[city_lock] Error heartbeating city {city_key}: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def mark_outdated_cities(threshold_hours: float = None):
    """
    Scan completed cities and flip to completed_outdated if older than threshold.
    """
    if threshold_hours is None:
        threshold_hours = CITY_OUTDATED_THRESHOLD_HOURS
    cutoff = utc_now() - datetime.timedelta(hours=threshold_hours)
    cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M:%S")

    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute(
            "UPDATE city_processing_lock SET status='completed_outdated', updated_at=? "
            "WHERE status='completed' AND completed_at < ?",
            (utc_now().strftime("%Y-%m-%d %H:%M:%S"), cutoff_str)
        )
        count = c.rowcount
        conn.commit()
        if count > 0:
            print(f"[city_lock] Marked {count} cities as completed_outdated (threshold={threshold_hours}h)")
    except Exception as e:
        print(f"[city_lock] Error marking outdated cities: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def get_city_status(city_key: str) -> dict | None:
    """Return the current lock status for a city, or None if not tracked."""
    conn = None
    try:
        conn = get_db_connection()
        c = conn.cursor()
        c.execute(
            "SELECT status, pod_id, started_at, completed_at, updated_at "
            "FROM city_processing_lock WHERE city_key = ?",
            (city_key,)
        )
        row = c.fetchone()
        if row:
            return {
                "city_key": city_key,
                "status": row[0],
                "pod_id": row[1],
                "started_at": row[2],
                "completed_at": row[3],
                "updated_at": row[4],
            }
    except Exception as e:
        print(f"[city_lock] Error getting status for {city_key}: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass
    return None
