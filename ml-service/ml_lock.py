"""
ml_lock.py  —  Distributed city-level locking for ml-service
==============================================================

Provides a shared SQLite-based lock table so that multiple ml-service
pods (when scaled to >1 replica) coordinate which pod processes which
city.  Prevents duplicate fine-tuning / prediction work.

State machine:
    pending  →  in_progress  →  completed  →  completed_outdated  →  in_progress
                     ↓ (on error)
                  pending

Lock DB lives at {MODEL_DIR}/ml_lock.db on the shared hostPath volume.
"""

import os
import sqlite3
import time
import datetime

from config import MODEL_DIR, POD_ID as _CONFIG_POD_ID, utc_now

# ------------------------------------------------------------------ #
# Database path — same directory as model weights (shared hostPath)
# ------------------------------------------------------------------ #

LOCK_DB_PATH = os.path.join(MODEL_DIR, "ml_lock.db")

# Configurable thresholds via environment
CITY_OUTDATED_THRESHOLD_HOURS = float(
    os.environ.get("CITY_OUTDATED_THRESHOLD_HOURS", "48")
)
# Stale in_progress lock timeout (minutes) — if a pod crashes mid-work
STALE_LOCK_TIMEOUT_MINUTES = 15

POD_ID = os.environ.get("POD_ID", os.environ.get("HOSTNAME", None)) or _CONFIG_POD_ID


# ------------------------------------------------------------------ #
# Connection helper (WAL mode, retry on lock)
# ------------------------------------------------------------------ #

def _get_conn():
    """Open a SQLite connection with generous busy timeout."""
    for attempt in range(10):
        conn = None
        try:
            conn = sqlite3.connect(LOCK_DB_PATH, timeout=30.0)
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn
        except Exception as e:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            msg = str(e).lower()
            if isinstance(e, sqlite3.OperationalError) and ("locked" in msg or "busy" in msg) and attempt < 9:
                time.sleep(0.5 + attempt * 0.5)
            else:
                raise


# ------------------------------------------------------------------ #
# Initialisation
# ------------------------------------------------------------------ #

def init_lock_db():
    """Create the city_processing_lock table if it doesn't exist."""
    for attempt in range(10):
        conn = None
        try:
            conn = _get_conn()
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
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
            print(f"[ml_lock] Lock DB initialised at {LOCK_DB_PATH}")
            return
        except sqlite3.OperationalError as e:
            msg = str(e).lower()
            if ("locked" in msg or "busy" in msg) and attempt < 9:
                print(f"[ml_lock] DB locked/busy during init, retrying ({attempt+1}/10)...")
                time.sleep(1.0)
            else:
                raise
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass


# ------------------------------------------------------------------ #
# Lock operations
# ------------------------------------------------------------------ #

def _parse_lock_ts(ts_str: str | None) -> datetime.datetime | None:
    """Parse an ISO/SQLite timestamp to naive UTC datetime, or None if malformed."""
    if not ts_str or not isinstance(ts_str, str):
        return None
    try:
        dt = datetime.datetime.fromisoformat(ts_str.strip().replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def try_claim_city(city_key: str, pod_id: str = None, force_reclaim: bool = False) -> bool:
    """
    Attempt to atomically claim a city for processing.

    Returns True if the lock was acquired, False if another pod owns it.

    Claimable when:
    - Row doesn't exist (new city)
    - status == 'pending'
    - status == 'completed_outdated'
    - status == 'completed' and either force_reclaim=True or older than
      CITY_OUTDATED_THRESHOLD_HOURS
    - status == 'in_progress' but older than STALE_LOCK_TIMEOUT_MINUTES
      (crashed pod recovery)

    NOT claimable when:
    - status == 'in_progress' and fresh (another pod is working on it)
    - status == 'completed' and within CITY_OUTDATED_THRESHOLD_HOURS
      (when force_reclaim=False)
    """
    if pod_id is None:
        pod_id = POD_ID
    now = utc_now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    conn = None
    try:
        conn = _get_conn()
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
            print(f"[ml_lock] Claimed NEW city {city_key} (pod={pod_id})")
            return True

        status, existing_pod, started_at_str, completed_at_str, updated_at_str = row

        if status == "pending" or status == "completed_outdated":
            # Available for processing
            c.execute(
                "UPDATE city_processing_lock SET status='in_progress', pod_id=?, started_at=?, updated_at=? "
                "WHERE city_key=?",
                (pod_id, now_str, now_str, city_key)
            )
            conn.commit()
            print(f"[ml_lock] Claimed {status} city {city_key} (pod={pod_id})")
            return True

        if status == "in_progress":
            # Check if the existing lock is stale using updated_at (heartbeat) or started_at
            last_touch_str = updated_at_str or started_at_str
            last_touch = _parse_lock_ts(last_touch_str)
            age_minutes = (now - last_touch).total_seconds() / 60.0 if last_touch is not None else None
            if last_touch is None or age_minutes > STALE_LOCK_TIMEOUT_MINUTES:
                # Stale or malformed lock — reclaim
                c.execute(
                    "UPDATE city_processing_lock SET status='in_progress', pod_id=?, started_at=?, updated_at=? "
                    "WHERE city_key=?",
                    (pod_id, now_str, now_str, city_key)
                )
                conn.commit()
                reason = "missing/unparseable timestamp" if last_touch is None else f"{age_minutes:.1f}min"
                print(
                    f"[ml_lock] Reclaimed STALE lock on {city_key} "
                    f"(was held by {existing_pod}, {reason}, pod={pod_id})"
                )
                return True
            # Lock is fresh — skip
            conn.rollback()
            return False

        if status == "completed":
            # Check if it's within the freshness window (unless force_reclaim is requested)
            completed_at = _parse_lock_ts(completed_at_str)
            age_hours = (now - completed_at).total_seconds() / 3600.0 if completed_at is not None else None
            if not force_reclaim and completed_at is not None and age_hours < CITY_OUTDATED_THRESHOLD_HOURS:
                # Still fresh — skip
                conn.rollback()
                return False
            # Old enough (or force_reclaim / missing/unparseable timestamp) to re-process
            c.execute(
                "UPDATE city_processing_lock SET status='in_progress', pod_id=?, started_at=?, updated_at=? "
                "WHERE city_key=?",
                (pod_id, now_str, now_str, city_key)
            )
            conn.commit()
            if force_reclaim:
                reason = "force_reclaim"
            else:
                reason = "missing/unparseable timestamp" if completed_at is None else f"age={age_hours:.1f}h"
            label = "FORCE-RECLAIMED" if force_reclaim else "OUTDATED"
            print(
                f"[ml_lock] Claimed {label} completed city {city_key} "
                f"({reason}, pod={pod_id})"
            )
            return True

        # Unknown status — skip
        conn.rollback()
        return False

    except sqlite3.IntegrityError:
        if conn:
            try:
                conn.rollback()
            except Exception:
                pass
        return False
    except Exception as e:
        print(f"[ml_lock] Error claiming city {city_key}: {e}")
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


def release_city(city_key: str, status: str = "completed", pod_id: str = None):
    """
    Release a city lock.

    Args:
        city_key: The city identifier
        status: Target status — 'completed' on success, 'pending' on error
                to allow retry by another pod.
        pod_id: When provided, only release if currently owned by this pod_id.
    """
    now_str = utc_now().strftime("%Y-%m-%d %H:%M:%S")
    conn = None
    try:
        conn = _get_conn()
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
        print(f"[ml_lock] Released city {city_key} -> {status}")
    except Exception as e:
        print(f"[ml_lock] Error releasing city {city_key}: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def heartbeat_city(city_key: str, pod_id: str = None):
    """
    Update the updated_at timestamp for an in_progress city.

    This prevents stale-lock reclamation during long operations like
    fine-tuning or new-city retraining. Should be called periodically
    from long-running operations.
    """
    if pod_id is None:
        pod_id = POD_ID
    now_str = utc_now().strftime("%Y-%m-%d %H:%M:%S")
    conn = None
    try:
        conn = _get_conn()
        conn.execute(
            "UPDATE city_processing_lock SET updated_at=? "
            "WHERE city_key=? AND status='in_progress' AND pod_id=?",
            (now_str, city_key, pod_id)
        )
        conn.commit()
    except Exception as e:
        print(f"[ml_lock] Error heartbeating city {city_key}: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def mark_outdated_cities(threshold_hours: float = None):
    """
    Scan completed cities and flip to completed_outdated if they are older
    than threshold_hours.
    """
    if threshold_hours is None:
        threshold_hours = CITY_OUTDATED_THRESHOLD_HOURS
    cutoff = utc_now() - datetime.timedelta(hours=threshold_hours)
    cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M:%S")

    conn = None
    try:
        conn = _get_conn()
        c = conn.cursor()
        c.execute(
            "UPDATE city_processing_lock SET status='completed_outdated', updated_at=? "
            "WHERE status='completed' AND completed_at < ?",
            (utc_now().strftime("%Y-%m-%d %H:%M:%S"), cutoff_str)
        )
        count = c.rowcount
        conn.commit()
        if count > 0:
            print(f"[ml_lock] Marked {count} cities as completed_outdated (threshold={threshold_hours}h)")
    except Exception as e:
        print(f"[ml_lock] Error marking outdated cities: {e}")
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
        conn = _get_conn()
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
        print(f"[ml_lock] Error getting status for {city_key}: {e}")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass
    return None
