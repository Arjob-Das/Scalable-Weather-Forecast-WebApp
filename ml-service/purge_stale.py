"""
purge_stale.py  —  Auto-purge stale caches, models, and lock entries
=====================================================================

Designed to run as a Kubernetes CronJob (every 6 hours) or manually.
Cleans up artifacts older than PURGE_AGE_DAYS (default: 7 days).

What it purges:
  1. ml-service finetuned model files (.pth and .meta.json pairs)
  2. ml-service prediction cache files (.pred)
  3. ml-service history cache files (.hist)
  4. ai-service finetuned insight JSON files (deleted BEFORE SQLite rows)
  5. ai-service SQLite insights_cache & city_training_state rows
  6. city_processing_lock entries (both DBs)
  7. Orphaned *.tmp files older than 1 hour across model & insight dirs
  8. Flips completed → completed_outdated for entries between
     CITY_OUTDATED_THRESHOLD_HOURS and PURGE_AGE_DAYS

Environment variables:
  PURGE_AGE_DAYS                  — max age before deletion (default: 7)
  CITY_OUTDATED_THRESHOLD_HOURS   — age to mark as outdated (default: 48)
"""

import os
import sys
import time
import datetime
import sqlite3


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

# ------------------------------------------------------------------ #
# Configuration
# ------------------------------------------------------------------ #

PURGE_AGE_DAYS = int(os.environ.get("PURGE_AGE_DAYS", "7"))
CITY_OUTDATED_THRESHOLD_HOURS = float(
    os.environ.get("CITY_OUTDATED_THRESHOLD_HOURS", "48")
)
ORPHAN_TMP_AGE_SECONDS = 3600

# Paths — match the K8s volume mounts
ML_MODELS_DIR = os.environ.get("ML_MODELS_DIR", "/app/models")
AI_SHARED_DB_DIR = os.environ.get("AI_SHARED_DB_DIR", "/app/shared_db")

ML_FINETUNED_DIR = os.path.join(ML_MODELS_DIR, "finetuned")
ML_LOCK_DB_PATH = os.path.join(ML_MODELS_DIR, "ml_lock.db")
AI_CACHE_DB_PATH = os.path.join(AI_SHARED_DB_DIR, "cache.db")
AI_FINETUNED_DIR = os.path.join(AI_SHARED_DB_DIR, "finetuned")


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _get_sqlite_conn(db_path: str):
    """Open a SQLite connection with busy timeout and retry on locked/busy errors."""
    for attempt in range(10):
        conn = None
        try:
            conn = sqlite3.connect(db_path, timeout=30.0)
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


def _file_age_seconds(path: str) -> float:
    """Return the age of a file in seconds based on mtime."""
    return time.time() - os.path.getmtime(path)


def _record_error(errors: list | None, msg: str) -> None:
    print(f"[purge] {msg}")
    if errors is not None:
        errors.append(msg)


# ------------------------------------------------------------------ #
# Purge routines
# ------------------------------------------------------------------ #

def purge_ml_finetuned_models(errors: list | None = None) -> int:
    """Delete finetuned .pth and .meta.json pairs together when older than PURGE_AGE_DAYS."""
    count = 0
    if not os.path.isdir(ML_FINETUNED_DIR):
        print(f"[purge] ML finetuned dir not found: {ML_FINETUNED_DIR}")
        return count

    purge_age_seconds = PURGE_AGE_DAYS * 86400
    try:
        entries = os.listdir(ML_FINETUNED_DIR)
    except Exception as e:
        _record_error(errors, f"Error listing {ML_FINETUNED_DIR}: {e}")
        return count

    groups: dict[str, list[str]] = {}
    for fname in entries:
        stem = None
        if fname.endswith(".meta.json"):
            stem = fname[:-len(".meta.json")]
        elif fname.endswith(".pth.gz"):
            stem = fname[:-len(".pth.gz")]
        elif fname.endswith(".pth"):
            stem = fname[:-len(".pth")]
        if stem is not None:
            groups.setdefault(stem, []).append(fname)

    for stem, fnames in groups.items():
        existing_ages = []
        stat_failed = False
        for fname in fnames:
            fpath = os.path.join(ML_FINETUNED_DIR, fname)
            try:
                existing_ages.append(_file_age_seconds(fpath))
            except FileNotFoundError:
                continue
            except Exception as e:
                stat_failed = True
                _record_error(errors, f"Error stating {fpath}: {e}")

        if stat_failed or not existing_ages or min(existing_ages) <= purge_age_seconds:
            continue

        for fname in fnames:
            fpath = os.path.join(ML_FINETUNED_DIR, fname)
            try:
                os.remove(fpath)
                print(f"[purge] Deleted ML finetuned file: {fname}")
                count += 1
            except FileNotFoundError:
                continue
            except Exception as e:
                _record_error(errors, f"Error deleting {fpath}: {e}")

    return count


def purge_ml_prediction_caches(errors: list | None = None) -> int:
    """Delete .pred prediction cache files older than PURGE_AGE_DAYS."""
    count = 0
    if not os.path.isdir(ML_MODELS_DIR):
        return count

    purge_age_seconds = PURGE_AGE_DAYS * 86400
    try:
        entries = os.listdir(ML_MODELS_DIR)
    except Exception as e:
        _record_error(errors, f"Error listing {ML_MODELS_DIR}: {e}")
        return count

    for fname in entries:
        if not fname.endswith(".pred"):
            continue
        fpath = os.path.join(ML_MODELS_DIR, fname)
        try:
            if _file_age_seconds(fpath) > purge_age_seconds:
                os.remove(fpath)
                print(f"[purge] Deleted ML prediction cache: {fname}")
                count += 1
        except FileNotFoundError:
            continue
        except Exception as e:
            _record_error(errors, f"Error deleting {fpath}: {e}")
    return count


def purge_ml_history_files(errors: list | None = None) -> int:
    """Delete .hist history files older than PURGE_AGE_DAYS."""
    count = 0
    if not os.path.isdir(ML_MODELS_DIR):
        return count

    purge_age_seconds = PURGE_AGE_DAYS * 86400
    try:
        entries = os.listdir(ML_MODELS_DIR)
    except Exception as e:
        _record_error(errors, f"Error listing {ML_MODELS_DIR}: {e}")
        return count

    for fname in entries:
        if not fname.endswith(".hist"):
            continue
        fpath = os.path.join(ML_MODELS_DIR, fname)
        try:
            if _file_age_seconds(fpath) > purge_age_seconds:
                os.remove(fpath)
                print(f"[purge] Deleted ML history file: {fname}")
                count += 1
        except FileNotFoundError:
            continue
        except Exception as e:
            _record_error(errors, f"Error deleting {fpath}: {e}")
    return count


def purge_orphan_tmp_files(errors: list | None = None) -> int:
    """Delete orphaned *.tmp files older than ORPHAN_TMP_AGE_SECONDS across cache dirs."""
    count = 0
    for target_dir in (ML_MODELS_DIR, ML_FINETUNED_DIR, AI_FINETUNED_DIR):
        if not os.path.isdir(target_dir):
            continue
        try:
            entries = os.listdir(target_dir)
        except Exception as e:
            _record_error(errors, f"Error listing {target_dir} for tmp cleanup: {e}")
            continue

        for fname in entries:
            if not fname.endswith(".tmp"):
                continue
            fpath = os.path.join(target_dir, fname)
            try:
                if os.path.isfile(fpath) and _file_age_seconds(fpath) > ORPHAN_TMP_AGE_SECONDS:
                    os.remove(fpath)
                    print(f"[purge] Deleted orphaned tmp file: {fpath}")
                    count += 1
            except FileNotFoundError:
                continue
            except Exception as e:
                _record_error(errors, f"Error deleting orphaned tmp file {fpath}: {e}")
    return count


def purge_ai_insights_cache(errors: list | None = None) -> int:
    """Delete old rows from ai-service insights_cache SQLite table."""
    if not os.path.exists(AI_CACHE_DB_PATH):
        print(f"[purge] AI cache DB not found: {AI_CACHE_DB_PATH}")
        return 0

    cutoff = _utc_now() - datetime.timedelta(days=PURGE_AGE_DAYS)
    cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M:%S")

    conn = None
    try:
        conn = _get_sqlite_conn(AI_CACHE_DB_PATH)
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='insights_cache'")
        if not c.fetchone():
            return 0
        c.execute("DELETE FROM insights_cache WHERE created_at < ?", (cutoff_str,))
        count = c.rowcount
        conn.commit()
        if count > 0:
            print(f"[purge] Deleted {count} stale rows from ai-service insights_cache")
        return count
    except Exception as e:
        _record_error(errors, f"Error purging AI insights cache: {e}")
        return 0
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def purge_ai_training_state(errors: list | None = None) -> int:
    """Delete stale rows from ai-service city_training_state SQLite table."""
    if not os.path.exists(AI_CACHE_DB_PATH):
        return 0

    cutoff = _utc_now() - datetime.timedelta(days=PURGE_AGE_DAYS)
    cutoff_str = cutoff.strftime("%Y-%m-%d %H:%M:%S")

    conn = None
    try:
        conn = _get_sqlite_conn(AI_CACHE_DB_PATH)
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='city_training_state'")
        if not c.fetchone():
            return 0
        c.execute("DELETE FROM city_training_state WHERE fetched_at < ?", (cutoff_str,))
        count = c.rowcount
        conn.commit()
        if count > 0:
            print(f"[purge] Deleted {count} stale rows from ai-service city_training_state")
        return count
    except Exception as e:
        _record_error(errors, f"Error purging AI city_training_state: {e}")
        return 0
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def purge_ai_finetuned_files(errors: list | None = None) -> int:
    """Delete ai-service finetuned insight JSON files older than PURGE_AGE_DAYS."""
    count = 0
    if not os.path.isdir(AI_FINETUNED_DIR):
        print(f"[purge] AI finetuned dir not found: {AI_FINETUNED_DIR}")
        return count

    purge_age_seconds = PURGE_AGE_DAYS * 86400
    try:
        entries = os.listdir(AI_FINETUNED_DIR)
    except Exception as e:
        _record_error(errors, f"Error listing {AI_FINETUNED_DIR}: {e}")
        return count

    for fname in entries:
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(AI_FINETUNED_DIR, fname)
        try:
            if _file_age_seconds(fpath) > purge_age_seconds:
                os.remove(fpath)
                print(f"[purge] Deleted AI finetuned file: {fname}")
                count += 1
        except FileNotFoundError:
            continue
        except Exception as e:
            _record_error(errors, f"Error deleting {fpath}: {e}")
    return count


def purge_lock_entries(db_path: str, db_label: str, errors: list | None = None) -> tuple:
    """
    Clean up city_processing_lock entries:
    1. Delete completed/completed_outdated/pending entries older than PURGE_AGE_DAYS.
    2. Flip 'completed' → 'completed_outdated' for entries between
       CITY_OUTDATED_THRESHOLD_HOURS and PURGE_AGE_DAYS.
    3. Delete stale in_progress locks older than PURGE_AGE_DAYS.

    Returns (deleted_count, outdated_count).
    """
    if not os.path.exists(db_path):
        return (0, 0)

    now = _utc_now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")
    purge_cutoff = (now - datetime.timedelta(days=PURGE_AGE_DAYS)).strftime("%Y-%m-%d %H:%M:%S")
    outdated_cutoff = (now - datetime.timedelta(hours=CITY_OUTDATED_THRESHOLD_HOURS)).strftime("%Y-%m-%d %H:%M:%S")

    deleted = 0
    outdated = 0

    conn = None
    try:
        conn = _get_sqlite_conn(db_path)

        # Check if the table exists
        c = conn.cursor()
        c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='city_processing_lock'")
        if not c.fetchone():
            return (0, 0)

        # 1. Delete very old completed, completed_outdated, and pending entries
        c.execute(
            "DELETE FROM city_processing_lock "
            "WHERE status IN ('completed', 'completed_outdated', 'pending') "
            "AND COALESCE(completed_at, updated_at, started_at) < ?",
            (purge_cutoff,)
        )
        deleted = c.rowcount

        # 2. Flip completed → completed_outdated for stale but not ancient entries
        c.execute(
            "UPDATE city_processing_lock SET status='completed_outdated', updated_at=? "
            "WHERE status='completed' AND completed_at < ? AND completed_at >= ?",
            (now_str, outdated_cutoff, purge_cutoff)
        )
        outdated = c.rowcount

        # 3. Also delete stale in_progress locks (crashed pods) older than purge threshold
        c.execute(
            "DELETE FROM city_processing_lock WHERE status='in_progress' AND COALESCE(updated_at, started_at) < ?",
            (purge_cutoff,)
        )
        stale_locks = c.rowcount
        if stale_locks > 0:
            print(f"[purge] Deleted {stale_locks} stale in_progress locks from {db_label}")
            deleted += stale_locks

        conn.commit()

        if deleted > 0:
            print(f"[purge] Deleted {deleted} old lock entries from {db_label}")
        if outdated > 0:
            print(f"[purge] Marked {outdated} entries as completed_outdated in {db_label}")

    except Exception as e:
        _record_error(errors, f"Error purging lock entries from {db_label}: {e}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    return (deleted, outdated)


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    print(f"\n{'='*60}")
    print("  Scalable Weather App - Auto-Purge")
    print(f"  Time: {_utc_now().strftime('%Y-%m-%d %H:%M:%S')} UTC")
    print(f"  PURGE_AGE_DAYS: {PURGE_AGE_DAYS}")
    print(f"  CITY_OUTDATED_THRESHOLD_HOURS: {CITY_OUTDATED_THRESHOLD_HOURS}")
    print(f"{'='*60}\n")

    errors: list[str] = []
    totals = {
        "ml_finetuned_files": 0,
        "ml_prediction_caches": 0,
        "ml_history_files": 0,
        "orphan_tmp_files": 0,
        "ai_finetuned_files": 0,
        "ai_insight_rows": 0,
        "ai_training_state_rows": 0,
        "lock_entries_deleted": 0,
        "lock_entries_outdated": 0,
    }

    # 1. ML finetuned models (paired .pth + .meta.json)
    totals["ml_finetuned_files"] = purge_ml_finetuned_models(errors=errors)

    # 2. ML prediction caches
    totals["ml_prediction_caches"] = purge_ml_prediction_caches(errors=errors)

    # 3. ML history files
    totals["ml_history_files"] = purge_ml_history_files(errors=errors)

    # 4. Orphaned *.tmp files (> 1h old)
    totals["orphan_tmp_files"] = purge_orphan_tmp_files(errors=errors)

    # 5. AI finetuned files MUST be deleted BEFORE SQLite rows (prevents resurrection)
    ai_file_errors_before = len(errors)
    totals["ai_finetuned_files"] = purge_ai_finetuned_files(errors=errors)

    # 6. AI insights cache (SQLite) — skip if file purge hit errors to avoid resurrection
    if len(errors) == ai_file_errors_before:
        totals["ai_insight_rows"] = purge_ai_insights_cache(errors=errors)
    else:
        print(
            "[WARN] Skipping AI SQLite insights_cache purge because "
            "purge_ai_finetuned_files() reported errors (prevents cache resurrection)."
        )

    # 7. AI city_training_state (SQLite)
    totals["ai_training_state_rows"] = purge_ai_training_state(errors=errors)

    # 8. Lock entries — ML lock DB
    d, o = purge_lock_entries(ML_LOCK_DB_PATH, "ml_lock.db", errors=errors)
    totals["lock_entries_deleted"] += d
    totals["lock_entries_outdated"] += o

    # 9. Lock entries — AI cache DB
    d, o = purge_lock_entries(AI_CACHE_DB_PATH, "ai cache.db", errors=errors)
    totals["lock_entries_deleted"] += d
    totals["lock_entries_outdated"] += o

    # Summary
    print(f"\n{'='*60}")
    print("  Purge Summary")
    print(f"{'='*60}")
    total_actions = sum(totals.values())
    for key, val in totals.items():
        label = key.replace("_", " ").title()
        print(f"  {label}: {val}")
    print(f"  {'-'*40}")
    print(f"  Total actions: {total_actions}")
    if errors:
        print(f"  [ERROR] Purge completed with {len(errors)} error(s).")
        print(f"{'='*60}\n")
        sys.exit(1)
    if total_actions == 0:
        print("  [OK] Nothing to purge - all data is fresh.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
