"""Cross-pod NVML + POSIX flock GPU/CPU admission scheduler.

Design guarantees:
- NVML-only pre-flight probing (never imports `torch` or touches `torch.cuda.*`).
- Zero TOCTOU admission races via a bounded `admission.lock` (`LOCK_EX`) guard.
- Crash-safe slot leases via kernel-owned `fcntl.flock` file locks (instant
  release on `SIGKILL` with no reaper/timeout).
- Fail-closed fallback to CPU on missing/unwritable `lease_dir`, NVML errors,
  symlinks (`O_NOFOLLOW`), non-regular lock targets (e.g. FIFOs via `O_NONBLOCK`
  + `stat.S_ISREG`), lock timeouts, non-POSIX platforms, or `OSError`.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import datetime
import errno
import json
import math
import os
import re
import stat
import sys
import threading
import time
from typing import Any, Callable
import weakref

fcntl: Any
try:
    import fcntl as _fcntl

    fcntl = _fcntl
except ImportError:
    fcntl = None

_DEFAULT_VRAM_RESERVE_MB = 1024
_DEFAULT_ML_RESERVED_MB = 900
_DEFAULT_AI_SLOT_MB = 1500
_DEFAULT_MAX_UTIL_PCT = 85.0
_DEFAULT_ADMISSION_TIMEOUT_SEC = 10.0
_DEFAULT_LEASE_DIR = "/app/gpu_leases"
_DEFAULT_PREFER_DEVICE = "cpu"
_DEFAULT_CPU_DTYPE = "bfloat16"

_CUDA_CONTEXT_OVERHEAD_MB = 400.0
_MIN_ML_VRAM_MB = 600
_BYTES_PER_MIB = 1024 * 1024
_ADMISSION_POLL_INTERVAL_SEC = 0.02
_MAX_SLOT_META_BYTES = 16 * 1024
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)

_VALID_PREFER_DEVICES = frozenset({"cpu", "cuda", "cuda_if_idle"})
_DISABLED_CUDA_VISIBLE_VALUES = frozenset({"", "-1", "nodevfiles", "void"})
_CUDA_OOM_MARKER_RE = re.compile(r"\b(?:cuda|cublas|cudnn|hip|memorypool)\b")
_OOM_PHRASE_RE = re.compile(r"out of memory|\boom\b")
_CPU_ALLOCATOR_RE = re.compile(r"\b(?:defaultcpuallocator|cpu)\b")
_SLOT_FILENAME_RE = re.compile(r"^(ml_bg|ml_active|ai_bg|idle)_slot_\d+\.lock$")

# Conservative default matches the target 8 GB BiLSTM WeatherLSTM architecture
# (stacked BiLSTM + fc1 + LayerNorm + fc2, deployed with ml-service in CP-2+).
_DEFAULT_ML_MODEL_CONFIG: dict[str, Any] = {
    "input_dim": 17,
    "hidden_dim": 384,
    "num_layers": 5,
    "output_len": 7,
    "output_dim": 12,
    "seq_len": 30,
    "bidirectional": True,
}

_DEFAULT_MANAGER_LOCK = threading.Lock()
_DEFAULT_MANAGER: GpuSlotManager | None = None


@dataclass(frozen=True)
class NvmlGpuSnapshot:
    """Point-in-time GPU telemetry collected strictly via NVML."""

    available: bool
    device_index: int = 0
    name: str = ""
    total_mb: int = 0
    used_mb: int = 0
    free_mb: int = 0
    util_pct: float = 0.0
    error: str | None = None
    process_vram_mb: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class DeviceDecision:
    """Outcome of a scheduler device/slot admission check."""

    device: str
    reason: str
    slot_name: str | None = None
    reserved_mb: int = 0
    usable_vram_mb: int = 0
    nvml_free_mb: int = 0


def _parse_int_env(name: str, default: int, *, min_value: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    if min_value is not None and parsed < min_value:
        return default
    return parsed


def _parse_optional_positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None


def _parse_float_env(
    name: str,
    default: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    if not math.isfinite(parsed):
        return default
    if min_value is not None and parsed < min_value:
        return default
    if max_value is not None and parsed > max_value:
        return default
    return parsed


def _positive_int(value: object, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    try:
        if isinstance(value, float) and not math.isfinite(value):
            return default
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if parsed > 0 else default


def _utc_iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _current_pid_namespace() -> str | None:
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return None


def _is_lock_contention(exc: OSError) -> bool:
    return isinstance(exc, BlockingIOError) or exc.errno in (
        errno.EAGAIN,
        errno.EWOULDBLOCK,
    )


def _cuda_visible_devices_disabled() -> bool:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return False
    return raw.strip().lower() in _DISABLED_CUDA_VISIBLE_VALUES


def is_cuda_oom_error(
    exc: BaseException,
    torch_mod: Any = None,
    device_type: Any = "cuda",
) -> bool:
    """Return True only for CUDA allocator OOM errors (never CPU RAM OOM).

    Never imports `torch`; checks `sys.modules.get("torch")` when `torch_mod`
    is omitted. Handles PyTorch 2.4+ where `torch.cuda.OutOfMemoryError` is
    aliased to `torch.OutOfMemoryError`, as well as indexed device strings
    (`"cuda:0"`) and `torch.device`-like objects with a `.type` attribute.
    """
    dev_str = str(getattr(device_type, "type", device_type)).strip().lower()
    if dev_str != "cuda" and not dev_str.startswith("cuda:"):
        return False

    mod = sys.modules.get("torch") if torch_mod is None else torch_mod
    if mod is not None:
        cuda_mod = getattr(mod, "cuda", None)
        cuda_oom_cls = getattr(cuda_mod, "OutOfMemoryError", None) if cuda_mod is not None else None
        torch_oom_cls = getattr(mod, "OutOfMemoryError", None)

        # Only short-circuit unconditionally when torch.cuda.OutOfMemoryError is
        # a distinct subclass/type from torch.OutOfMemoryError (PyTorch < 2.4).
        # In PyTorch 2.4+, both names alias torch._C.OutOfMemoryError, so CPU
        # allocator errors must still be filtered by message below.
        if (
            isinstance(cuda_oom_cls, type)
            and issubclass(cuda_oom_cls, BaseException)
            and cuda_oom_cls is not torch_oom_cls
            and isinstance(exc, cuda_oom_cls)
        ):
            return True

        is_torch_oom = (
            isinstance(torch_oom_cls, type)
            and issubclass(torch_oom_cls, BaseException)
            and isinstance(exc, torch_oom_cls)
        )
    else:
        is_torch_oom = False

    if is_torch_oom or isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if not _OOM_PHRASE_RE.search(msg):
            return False
        if "defaultcpuallocator" in msg:
            return False
        if _CUDA_OOM_MARKER_RE.search(msg):
            return True
        if "tried to allocate" in msg and not _CPU_ALLOCATOR_RE.search(msg):
            return True

    return False


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write returned 0 bytes")
        view = view[written:]


def _read_bounded_fd(fd: int, max_bytes: int = _MAX_SLOT_META_BYTES) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    remaining = max_bytes
    while remaining > 0:
        chunk = os.read(fd, min(4096, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _open_regular_file(path: str, flags: int, mode: int = 0o666) -> int:
    """Open path with O_NOFOLLOW|O_NONBLOCK and verify the target is a regular file."""
    fd = os.open(path, flags | _O_NOFOLLOW | _O_NONBLOCK, mode)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"non-regular lock target: {path}")
    except Exception:
        _close_quietly(fd, unlock=False)
        raise
    return fd


def _close_quietly(fd: int, unlock: bool = False) -> None:
    if unlock and fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
    try:
        os.close(fd)
    except OSError:
        pass


def _fchmod_best_effort(fd: int, mode: int = 0o666) -> None:
    try:
        os.fchmod(fd, mode)
    except OSError:
        pass


def _collect_nvml_process_vram(
    pynvml_mod: Any,
    handle: Any,
    total_bytes: int,
) -> tuple[tuple[int, int], ...] | None:
    """Best-effort per-PID GPU memory map in MiB via NVML running-process APIs.

    Requires `nvmlDeviceGetComputeRunningProcesses` to succeed (returning `None`
    if compute process attribution is unavailable, empty, or contains unavailable
    `usedGpuMemory` sentinels such as `None` on WSL2/WDDM or
    `NVML_VALUE_NOT_AVAILABLE`).
    """
    compute_fn = getattr(pynvml_mod, "nvmlDeviceGetComputeRunningProcesses", None)
    if not callable(compute_fn):
        return None
    try:
        compute_procs = compute_fn(handle)
    except Exception:
        return None

    proc_lists: list[Any] = [compute_procs]
    graphics_fn = getattr(pynvml_mod, "nvmlDeviceGetGraphicsRunningProcesses", None)
    if callable(graphics_fn):
        try:
            proc_lists.append(graphics_fn(handle))
        except Exception:
            pass

    pid_vram_bytes: dict[int, int] = {}
    for procs in proc_lists:
        for proc in procs or ():
            pid = getattr(proc, "pid", None)
            used = getattr(proc, "usedGpuMemory", None)
            if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
                return None
            if (
                used is None
                or isinstance(used, bool)
                or not isinstance(used, int)
                or used < 0
                or (total_bytes > 0 and used > total_bytes)
            ):
                return None
            pid_vram_bytes[pid] = max(pid_vram_bytes.get(pid, 0), used)

    if not pid_vram_bytes:
        return None
    return tuple(sorted((pid, mem // _BYTES_PER_MIB) for pid, mem in pid_vram_bytes.items()))


def probe_gpu_nvml(
    device_index: int = 0,
    samples: int = 3,
    sample_interval_sec: float = 0.25,
) -> NvmlGpuSnapshot:
    """Query GPU memory and smoothed utilization strictly through NVML (`pynvml`).

    Never imports `torch` or invokes `torch.cuda.*`, avoiding creation of a
    persistent ~350-450 MiB CUDA context in processes that only probe or fall
    back to CPU.
    """
    initialized = False
    pynvml_mod: Any = None
    sample_count = max(1, int(samples))
    interval = max(0.0, float(sample_interval_sec))

    try:
        import pynvml as _pynvml

        pynvml_mod = _pynvml
        if pynvml_mod is None:
            raise ImportError("pynvml module unavailable")

        pynvml_mod.nvmlInit()
        initialized = True

        handle = pynvml_mod.nvmlDeviceGetHandleByIndex(int(device_index))
        raw_name = pynvml_mod.nvmlDeviceGetName(handle)
        name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)

        mem = pynvml_mod.nvmlDeviceGetMemoryInfo(handle)
        total_bytes = max(0, int(mem.total))
        total_mb = total_bytes // _BYTES_PER_MIB
        used_mb = int(mem.used) // _BYTES_PER_MIB
        free_mb = int(mem.free) // _BYTES_PER_MIB
        process_vram_mb = _collect_nvml_process_vram(pynvml_mod, handle, total_bytes)

        util_readings: list[float] = []
        for idx in range(sample_count):
            rates = pynvml_mod.nvmlDeviceGetUtilizationRates(handle)
            util_readings.append(float(rates.gpu))
            if idx < sample_count - 1 and interval > 0.0:
                time.sleep(interval)

        avg_util = sum(util_readings) / len(util_readings)
        return NvmlGpuSnapshot(
            available=True,
            device_index=int(device_index),
            name=name,
            total_mb=total_mb,
            used_mb=used_mb,
            free_mb=free_mb,
            util_pct=avg_util,
            error=None,
            process_vram_mb=process_vram_mb,
        )
    except Exception as exc:
        return NvmlGpuSnapshot(
            available=False,
            device_index=int(device_index),
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if initialized and pynvml_mod is not None:
            try:
                pynvml_mod.nvmlShutdown()
            except Exception:
                pass


def compute_vram_budget(
    total_vram_mb: int,
    reserve_mb: int | None = None,
    max_usable_override_mb: int | None = None,
) -> int:
    """Compute usable VRAM budget after desktop/driver reserve and optional cap."""
    total = max(0, int(total_vram_mb))

    override = (
        _parse_optional_positive_int_env("MAX_USABLE_VRAM_MB")
        if max_usable_override_mb is None
        else int(max_usable_override_mb)
    )
    if override is not None and override > 0:
        return min(total, override)

    reserve = (
        _parse_int_env("VRAM_RESERVE_MB", _DEFAULT_VRAM_RESERVE_MB, min_value=0)
        if reserve_mb is None
        else max(0, int(reserve_mb))
    )
    return max(0, total - reserve)


def estimate_ml_vram_mb(
    model_config_path: str | None = None,
    model_config: dict[str, Any] | None = None,
) -> int:
    """Estimate peak WeatherLSTM fine-tuning VRAM in MiB (floored at 600 MiB).

    Models the target BiLSTM (`WeatherLSTM`: stacked (Bi)LSTM + fc1 + LayerNorm
    + fc2, defaulting `bidirectional=True` when omitted, and honoring
    `bidirectional=False` when provided in `model_config` / `model_config.json`).
    Accounts for fp32 weights, gradients, AdamW first/second moments (16 B/param),
    activations and cuDNN workspace, plus ~400 MiB CUDA context overhead.
    """
    cfg: dict[str, Any] = dict(_DEFAULT_ML_MODEL_CONFIG)

    if model_config is not None:
        cfg.update(model_config)
    elif model_config_path:
        try:
            with open(model_config_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except (OSError, ValueError, TypeError):
            pass

    input_dim = _positive_int(cfg.get("input_dim"), int(_DEFAULT_ML_MODEL_CONFIG["input_dim"]))
    hidden_dim = _positive_int(cfg.get("hidden_dim"), int(_DEFAULT_ML_MODEL_CONFIG["hidden_dim"]))
    num_layers = _positive_int(cfg.get("num_layers"), int(_DEFAULT_ML_MODEL_CONFIG["num_layers"]))
    output_len = _positive_int(cfg.get("output_len"), int(_DEFAULT_ML_MODEL_CONFIG["output_len"]))
    output_dim = _positive_int(cfg.get("output_dim"), int(_DEFAULT_ML_MODEL_CONFIG["output_dim"]))
    seq_len = _positive_int(cfg.get("seq_len"), int(_DEFAULT_ML_MODEL_CONFIG["seq_len"]))
    batch_size = _positive_int(cfg.get("batch_size"), 32)
    bidirectional = bool(cfg.get("bidirectional", True))

    directions = 2 if bidirectional else 1
    lstm_out_dim = hidden_dim * directions

    # Mirror WeatherLSTM parameter structure: stacked (Bi)LSTM + fc1 + LayerNorm + fc2.
    lstm_params = directions * 4 * hidden_dim * (input_dim + hidden_dim + 2)
    if num_layers > 1:
        lstm_params += (
            (num_layers - 1)
            * directions
            * 4
            * hidden_dim
            * (lstm_out_dim + hidden_dim + 2)
        )
    fc1_params = (lstm_out_dim * 4) * hidden_dim + hidden_dim
    norm1_params = 2 * hidden_dim
    proj_dim = output_len * output_dim
    fc2_params = hidden_dim * proj_dim + proj_dim
    total_params = lstm_params + fc1_params + norm1_params + fc2_params

    # fp32 weights (4B) + grads (4B) + AdamW m/v moments (8B).
    state_mb = (total_params * 16.0) / _BYTES_PER_MIB
    # Forward/backward activations and cuDNN RNN reserve/workspace heuristic.
    activations_mb = (
        (total_params * 4.0)
        + (seq_len * batch_size * num_layers * directions * hidden_dim * 4.0 * 6.0)
    ) / _BYTES_PER_MIB

    estimated_mb = (state_mb + activations_mb + _CUDA_CONTEXT_OVERHEAD_MB) * 1.12
    return max(_MIN_ML_VRAM_MB, int(math.ceil(estimated_mb)))


class GpuSlotManager:
    """Manages a single process's persistent cross-pod GPU slot lease."""

    def __init__(
        self,
        lease_dir: str | None = None,
        prefer_device: str | None = None,
        pod_id: str | None = None,
        vram_reserve_mb: int | None = None,
        max_usable_vram_mb: int | None = None,
        ml_reserved_mb: int | None = None,
        ai_slot_mb: int | None = None,
        max_util_pct: float | None = None,
        probe_fn: Callable[..., NvmlGpuSnapshot] | None = None,
        device_index: int = 0,
        admission_timeout_sec: float | None = None,
    ) -> None:
        self._lock = threading.RLock()

        raw_prefer = (
            os.environ.get("PREFER_DEVICE", _DEFAULT_PREFER_DEVICE)
            if prefer_device is None
            else str(prefer_device)
        )
        normalized_prefer = raw_prefer.strip().lower()
        self.prefer_device = normalized_prefer if normalized_prefer in _VALID_PREFER_DEVICES else "cpu"
        self._invalid_prefer_device = (
            raw_prefer if normalized_prefer not in _VALID_PREFER_DEVICES else None
        )

        self.lease_dir = (
            os.environ.get("GPU_LEASE_DIR", _DEFAULT_LEASE_DIR)
            if lease_dir is None
            else str(lease_dir)
        )
        self.pod_id = (
            (os.environ.get("POD_ID") or os.environ.get("HOSTNAME") or f"pid-{os.getpid()}")
            if pod_id is None
            else str(pod_id)
        )
        self.vram_reserve_mb = (
            _parse_int_env("VRAM_RESERVE_MB", _DEFAULT_VRAM_RESERVE_MB, min_value=0)
            if vram_reserve_mb is None
            else max(0, int(vram_reserve_mb))
        )
        if max_usable_vram_mb is None:
            self.max_usable_vram_mb = _parse_optional_positive_int_env("MAX_USABLE_VRAM_MB")
        else:
            parsed_cap = int(max_usable_vram_mb)
            self.max_usable_vram_mb = parsed_cap if parsed_cap > 0 else None

        self.ml_reserved_mb = (
            _parse_int_env(
                "ML_BG_GPU_RESERVED_MB",
                _parse_int_env("ML_RESERVED_MB", _DEFAULT_ML_RESERVED_MB, min_value=0),
                min_value=0,
            )
            if ml_reserved_mb is None
            else max(0, int(ml_reserved_mb))
        )
        self.ai_slot_mb = (
            _parse_int_env(
                "AI_BG_VRAM_MB",
                _parse_int_env("AI_SLOT_MB", _DEFAULT_AI_SLOT_MB, min_value=0),
                min_value=0,
            )
            if ai_slot_mb is None
            else max(0, int(ai_slot_mb))
        )
        if max_util_pct is None:
            self.max_util_pct = _parse_float_env(
                "GPU_MAX_UTIL_PCT",
                _DEFAULT_MAX_UTIL_PCT,
                min_value=0.0,
                max_value=100.0,
            )
        else:
            parsed_util = float(max_util_pct)
            self.max_util_pct = (
                parsed_util if (math.isfinite(parsed_util) and 0.0 <= parsed_util <= 100.0) else _DEFAULT_MAX_UTIL_PCT
            )

        if admission_timeout_sec is None:
            self.admission_timeout_sec = _parse_float_env(
                "GPU_ADMISSION_TIMEOUT_SEC",
                _DEFAULT_ADMISSION_TIMEOUT_SEC,
                min_value=0.01,
                max_value=300.0,
            )
        else:
            parsed_timeout = float(admission_timeout_sec)
            self.admission_timeout_sec = (
                parsed_timeout
                if (math.isfinite(parsed_timeout) and parsed_timeout > 0.0)
                else _DEFAULT_ADMISSION_TIMEOUT_SEC
            )

        self.device_index = int(device_index)
        self._probe_fn: Callable[..., NvmlGpuSnapshot] = probe_gpu_nvml if probe_fn is None else probe_fn

        self._held_fd: int | None = None
        self._held_slot_name: str | None = None
        self._held_slot_path: str | None = None
        self._held_workload: str | None = None
        self._reserved_mb: int = 0
        self._usable_vram_mb: int = 0
        self._device: str = "cpu"
        self._fallback_reason: str | None = None
        self._oom_poisoned: bool = False

        weak_self = weakref.ref(self)

        def _cleanup() -> None:
            mgr = weak_self()
            if mgr is not None:
                mgr.release_slot(sync_cuda=True)

        self._atexit_cb = _cleanup
        self._atexit_registered = False

    def __enter__(self) -> GpuSlotManager:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release_slot(sync_cuda=False)

    def __del__(self) -> None:
        try:
            self.release_slot(sync_cuda=False)
        except Exception:
            pass

    def _deny(
        self,
        reason: str,
        *,
        usable_vram_mb: int = 0,
        nvml_free_mb: int = 0,
    ) -> DeviceDecision:
        self._device = "cpu"
        self._fallback_reason = reason
        self._usable_vram_mb = usable_vram_mb
        return DeviceDecision(
            device="cpu",
            reason=reason,
            slot_name=None,
            reserved_mb=0,
            usable_vram_mb=usable_vram_mb,
            nvml_free_mb=nvml_free_mb,
        )

    def _parse_slot_metadata_bytes(
        self,
        raw: bytes,
        filename: str,
    ) -> tuple[str, int, int | None, str | None]:
        default_workload = filename.split("_slot_", 1)[0]
        default_mb = self.ml_reserved_mb if default_workload in ("ml_bg", "ml_active") else self.ai_slot_mb
        try:
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict):
                workload = str(data.get("workload") or default_workload)
                reserved_mb = _positive_int(data.get("reserved_mb"), default_mb)
                raw_pid = data.get("pid")
                pid = (
                    raw_pid
                    if (isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0)
                    else None
                )
                raw_ns = data.get("pid_ns")
                pid_ns = raw_ns if isinstance(raw_ns, str) and raw_ns else None
                return workload, reserved_mb, pid, pid_ns
        except (UnicodeDecodeError, ValueError, TypeError):
            pass
        return default_workload, default_mb, None, None

    def _read_active_slot_metadata_fd(
        self,
        fd: int,
        filename: str,
    ) -> tuple[str, int, int | None, str | None]:
        try:
            raw = _read_bounded_fd(fd)
        except OSError:
            default_workload = filename.split("_slot_", 1)[0]
            default_mb = self.ml_reserved_mb if default_workload in ("ml_bg", "ml_active") else self.ai_slot_mb
            return default_workload, default_mb, None, None
        return self._parse_slot_metadata_bytes(raw, filename)

    def _read_active_slot_metadata(
        self,
        path: str,
        filename: str,
    ) -> tuple[str, int, int | None, str | None]:
        fd: int | None = None
        try:
            fd = _open_regular_file(path, os.O_RDONLY)
            return self._read_active_slot_metadata_fd(fd, filename)
        except OSError:
            default_workload = filename.split("_slot_", 1)[0]
            default_mb = self.ml_reserved_mb if default_workload in ("ml_bg", "ml_active") else self.ai_slot_mb
            return default_workload, default_mb, None, None
        finally:
            if fd is not None:
                _close_quietly(fd, unlock=False)

    def _acquire_admission_lock(self, adm_fd: int) -> bool:
        deadline = time.monotonic() + self.admission_timeout_sec
        while True:
            try:
                fcntl.flock(adm_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except OSError as exc:
                if not _is_lock_contention(exc):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                time.sleep(min(_ADMISSION_POLL_INTERVAL_SEC, remaining))

    def _scan_other_active_slots(self) -> tuple[int, int, bool, dict[int, int], bool]:
        """Inspect held peer slots without touching our own currently held slot."""
        committed_mb = 0
        active_count = 0
        ml_active = False
        peer_reserved_by_pid: dict[int, int] = {}
        has_unattributable_peers = False
        local_pid_ns = _current_pid_namespace()
        held_real = os.path.realpath(self._held_slot_path) if self._held_slot_path else None

        for entry in sorted(os.listdir(self.lease_dir)):
            if not _SLOT_FILENAME_RE.match(entry):
                continue
            full_path = os.path.join(self.lease_dir, entry)
            if held_real is not None and os.path.realpath(full_path) == held_real:
                continue

            try:
                fd = _open_regular_file(full_path, os.O_RDONLY)
            except FileNotFoundError:
                continue

            acquired_probe_lock = False
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired_probe_lock = True
            except OSError as exc:
                if _is_lock_contention(exc):
                    workload, reserved_mb, pid, pid_ns = self._read_active_slot_metadata_fd(fd, entry)
                    committed_mb += reserved_mb
                    active_count += 1
                    same_ns = (
                        pid is not None
                        and (
                            (local_pid_ns is not None and pid_ns == local_pid_ns)
                            or (not sys.platform.startswith("linux") and local_pid_ns is None and pid_ns is None)
                        )
                    )
                    if same_ns and pid is not None:
                        peer_reserved_by_pid[pid] = peer_reserved_by_pid.get(pid, 0) + reserved_mb
                    else:
                        has_unattributable_peers = True
                    if workload in ("ml_bg", "ml_active", "ml_retrain") or entry.startswith(
                        ("ml_bg_slot_", "ml_active_slot_")
                    ):
                        ml_active = True
                else:
                    raise
            finally:
                _close_quietly(fd, unlock=acquired_probe_lock)

        return committed_mb, active_count, ml_active, peer_reserved_by_pid, has_unattributable_peers

    def _try_claim_slot(self, slot_name: str, workload: str, reserved_mb: int) -> bool:
        slot_path = os.path.join(self.lease_dir, slot_name)
        held_real = os.path.realpath(self._held_slot_path) if self._held_slot_path else None
        if held_real is not None and os.path.realpath(slot_path) == held_real:
            return False

        # Never pass O_TRUNC before acquiring flock, so peer metadata stays intact.
        fd = _open_regular_file(slot_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            _close_quietly(fd, unlock=False)
            if _is_lock_contention(exc):
                return False
            raise

        payload_obj: dict[str, Any] = {
            "pod_id": self.pod_id,
            "workload": workload,
            "reserved_mb": reserved_mb,
            "pid": os.getpid(),
            "acquired_at": _utc_iso_now(),
        }
        pid_ns = _current_pid_namespace()
        if pid_ns is not None:
            payload_obj["pid_ns"] = pid_ns
        payload = json.dumps(payload_obj).encode("utf-8")

        try:
            _fchmod_best_effort(fd, 0o666)
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            _write_all(fd, payload)
        except Exception:
            _close_quietly(fd, unlock=True)
            raise

        self._held_fd = fd
        self._held_slot_name = slot_name
        self._held_slot_path = slot_path
        self._held_workload = workload
        self._reserved_mb = reserved_mb
        self._device = "cuda"
        self._fallback_reason = None
        if not self._atexit_registered:
            atexit.register(self._atexit_cb)
            self._atexit_registered = True
        return True

    def acquire_persistent_slot(
        self,
        workload: str,
        required_mb: int,
        samples: int = 3,
        sample_interval_sec: float = 0.25,
    ) -> DeviceDecision:
        """Attempt to acquire a persistent CUDA slot, failing closed to CPU."""
        workload_key = str(workload).strip().lower()
        raw_req_mb = int(required_mb)
        if raw_req_mb <= 0:
            if workload_key.startswith("ai_"):
                fallback_req = self.ai_slot_mb if self.ai_slot_mb > 0 else _DEFAULT_AI_SLOT_MB
            elif workload_key.startswith("ml_"):
                fallback_req = self.ml_reserved_mb if self.ml_reserved_mb > 0 else _DEFAULT_ML_RESERVED_MB
            else:
                fallback_req = 1
            req_mb = max(1, fallback_req)
        else:
            req_mb = raw_req_mb

        with self._lock:
            if self._oom_poisoned:
                return DeviceDecision(
                    device="cpu",
                    reason=self._fallback_reason or "cuda_oom",
                    slot_name=None,
                    reserved_mb=0,
                    usable_vram_mb=self._usable_vram_mb,
                    nvml_free_mb=0,
                )

            if self._invalid_prefer_device is not None:
                if self._held_fd is not None:
                    self.release_slot(sync_cuda=False)
                return self._deny(f"invalid_prefer_device:{self._invalid_prefer_device}")

            if self.prefer_device == "cpu":
                if self._held_fd is not None:
                    self.release_slot(sync_cuda=False)
                return self._deny("prefer_device_cpu")

            if _cuda_visible_devices_disabled():
                if self._held_fd is not None:
                    self.release_slot(sync_cuda=False)
                return self._deny("cuda_visible_devices_disabled")

            if fcntl is None:
                if self._held_fd is not None:
                    self.release_slot(sync_cuda=False)
                return self._deny("fcntl_unavailable")

            if self._held_fd is not None and self._held_slot_name is not None:
                if self._held_workload is not None and self._held_workload != workload_key:
                    return DeviceDecision(
                        device="cpu",
                        reason=f"slot_workload_mismatch:{self._held_workload}!={workload_key}",
                        slot_name=None,
                        reserved_mb=0,
                        usable_vram_mb=self._usable_vram_mb,
                        nvml_free_mb=0,
                    )
                return DeviceDecision(
                    device="cuda",
                    reason="slot_already_held",
                    slot_name=self._held_slot_name,
                    reserved_mb=self._reserved_mb,
                    usable_vram_mb=self._usable_vram_mb,
                    nvml_free_mb=0,
                )

            if not os.path.isdir(self.lease_dir):
                return self._deny(f"lease_dir_missing:{self.lease_dir}")

            admission_path = os.path.join(self.lease_dir, "admission.lock")
            adm_fd: int | None = None
            adm_locked = False
            usable_vram_mb = 0
            nvml_free_mb = 0
            try:
                adm_fd = _open_regular_file(admission_path, os.O_CREAT | os.O_RDWR, 0o666)
                adm_locked = self._acquire_admission_lock(adm_fd)
                if not adm_locked:
                    return self._deny("admission_lock_timeout")
                _fchmod_best_effort(adm_fd, 0o666)

                probe_samples = 1 if (self.prefer_device == "cuda" and workload_key == "ml_bg") else samples
                try:
                    snap = self._probe_fn(
                        device_index=self.device_index,
                        samples=probe_samples,
                        sample_interval_sec=sample_interval_sec,
                    )
                except Exception as exc:
                    return self._deny(f"nvml_probe_error:{type(exc).__name__}: {exc}")

                if not snap.available or snap.total_mb <= 0:
                    return self._deny(f"nvml_unavailable:{snap.error or 'no_gpu'}")

                if not math.isfinite(snap.util_pct) or snap.util_pct < 0.0:
                    return self._deny(f"invalid_nvml_util:{snap.util_pct}")

                usable_vram_mb = compute_vram_budget(
                    snap.total_mb,
                    reserve_mb=self.vram_reserve_mb,
                    max_usable_override_mb=0 if self.max_usable_vram_mb is None else self.max_usable_vram_mb,
                )
                self._usable_vram_mb = usable_vram_mb
                nvml_free_mb = max(0, int(snap.free_mb))
                nvml_used_mb = max(0, int(snap.used_mb))
                effective_reserve_mb = max(0, snap.total_mb - usable_vram_mb)
                free_headroom_mb = max(0, nvml_free_mb - effective_reserve_mb)

                (
                    committed_other_mb,
                    active_count,
                    ml_active,
                    peer_reserved_by_pid,
                    has_unattributable_peers,
                ) = self._scan_other_active_slots()

                if snap.process_vram_mb and not has_unattributable_peers:
                    actual_by_pid = dict(snap.process_vram_mb)
                    peer_actual_mb = sum(actual_by_pid.get(pid, 0) for pid in peer_reserved_by_pid)
                    external_est_mb = max(0, nvml_used_mb - peer_actual_mb)
                    effective_peer_mb = sum(
                        max(res_mb, actual_by_pid.get(pid, 0))
                        for pid, res_mb in peer_reserved_by_pid.items()
                    )
                else:
                    external_est_mb = max(0, nvml_used_mb - committed_other_mb)
                    effective_peer_mb = committed_other_mb

                if free_headroom_mb < req_mb:
                    return self._deny(
                        f"insufficient_free_vram:{free_headroom_mb}<{req_mb}",
                        usable_vram_mb=usable_vram_mb,
                        nvml_free_mb=nvml_free_mb,
                    )

                candidate_slots: list[str]
                if self.prefer_device == "cuda_if_idle":
                    if active_count > 0:
                        return self._deny(
                            f"gpu_slots_occupied:{active_count}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    if snap.util_pct > self.max_util_pct:
                        return self._deny(
                            f"gpu_util_high:{snap.util_pct:.1f}>{self.max_util_pct:.1f}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    projected_mb = external_est_mb + effective_peer_mb + req_mb
                    if projected_mb > usable_vram_mb:
                        return self._deny(
                            f"insufficient_vram_budget:{projected_mb}>{usable_vram_mb}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    candidate_slots = ["idle_slot_0.lock"]
                elif workload_key == "ml_bg":
                    projected_mb = external_est_mb + effective_peer_mb + req_mb
                    if projected_mb > usable_vram_mb:
                        return self._deny(
                            f"insufficient_vram_budget:{projected_mb}>{usable_vram_mb}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    candidate_slots = ["ml_bg_slot_0.lock"]
                elif workload_key in ("ml_retrain", "ml_active"):
                    if snap.util_pct > self.max_util_pct:
                        return self._deny(
                            f"util_exceeded:{snap.util_pct:.1f}>{self.max_util_pct:.1f}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    projected_mb = external_est_mb + effective_peer_mb + req_mb
                    if projected_mb > usable_vram_mb:
                        return self._deny(
                            f"insufficient_vram_budget:{projected_mb}>{usable_vram_mb}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    candidate_slots = ["ml_active_slot_0.lock"]
                elif workload_key in ("ai_bg", "ai_active"):
                    if snap.util_pct > self.max_util_pct:
                        return self._deny(
                            f"util_exceeded:{snap.util_pct:.1f}>{self.max_util_pct:.1f}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    if self.ai_slot_mb <= 0:
                        return self._deny(
                            "invalid_ai_slot_mb",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    max_ai_slots = max(0, (usable_vram_mb - self.ml_reserved_mb) // self.ai_slot_mb)
                    if max_ai_slots <= 0:
                        return self._deny(
                            f"no_ai_slots_for_vram_budget:{usable_vram_mb}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    ml_headroom_mb = 0 if ml_active else self.ml_reserved_mb
                    projected_mb = external_est_mb + effective_peer_mb + ml_headroom_mb + req_mb
                    if projected_mb > usable_vram_mb:
                        return self._deny(
                            f"insufficient_vram_budget:{projected_mb}>{usable_vram_mb}",
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )
                    candidate_slots = [f"ai_bg_slot_{idx}.lock" for idx in range(max_ai_slots)]
                else:
                    return self._deny(
                        f"unknown_workload:{workload_key}",
                        usable_vram_mb=usable_vram_mb,
                        nvml_free_mb=nvml_free_mb,
                    )

                for slot_name in candidate_slots:
                    if self._try_claim_slot(slot_name, workload_key, req_mb):
                        return DeviceDecision(
                            device="cuda",
                            reason="slot_acquired",
                            slot_name=slot_name,
                            reserved_mb=req_mb,
                            usable_vram_mb=usable_vram_mb,
                            nvml_free_mb=nvml_free_mb,
                        )

                return self._deny(
                    f"no_free_slots:{workload_key}",
                    usable_vram_mb=usable_vram_mb,
                    nvml_free_mb=nvml_free_mb,
                )
            except OSError as exc:
                return self._deny(
                    f"lease_dir_error:{type(exc).__name__}: {exc}",
                    usable_vram_mb=usable_vram_mb,
                    nvml_free_mb=nvml_free_mb,
                )
            finally:
                if adm_fd is not None:
                    _close_quietly(adm_fd, unlock=adm_locked)

    def release_slot(self, sync_cuda: bool = True) -> None:
        """Release any held GPU slot; never imports `torch` or initializes CUDA."""
        with self._lock:
            fd = self._held_fd
            if sync_cuda and fd is not None:
                torch_mod = sys.modules.get("torch")
                cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
                if cuda_mod is not None:
                    try:
                        if cuda_mod.is_initialized():
                            try:
                                cuda_mod.synchronize()
                            except Exception:
                                pass
                            try:
                                cuda_mod.empty_cache()
                            except Exception:
                                pass
                    except Exception:
                        pass

            self._held_fd = None
            self._held_slot_name = None
            self._held_slot_path = None
            self._held_workload = None
            self._reserved_mb = 0
            self._device = "cpu"

            try:
                if self._atexit_registered:
                    self._atexit_registered = False
                    atexit.unregister(self._atexit_cb)
            finally:
                if fd is not None:
                    _close_quietly(fd, unlock=True)

    def mark_oom_fallback(self, reason: str = "cuda_oom") -> None:
        """Poison this process onto CPU and release any currently held GPU slot."""
        with self._lock:
            self._oom_poisoned = True
            self._fallback_reason = reason
            self._device = "cpu"
            self.release_slot(sync_cuda=True)

    def status_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of scheduler state."""
        with self._lock:
            return {
                "device": self._device,
                "prefer_device": self.prefer_device,
                "gpu_slot": self._held_slot_name,
                "reserved_mb": self._reserved_mb,
                "usable_vram_mb": self._usable_vram_mb,
                "fallback_reason": self._fallback_reason,
                "oom_poisoned": self._oom_poisoned,
            }


def get_default_manager() -> GpuSlotManager:
    """Return the process-wide thread-safe singleton `GpuSlotManager`."""
    global _DEFAULT_MANAGER
    with _DEFAULT_MANAGER_LOCK:
        if _DEFAULT_MANAGER is None:
            _DEFAULT_MANAGER = GpuSlotManager()
        return _DEFAULT_MANAGER


def select_torch_cuda_dtype(torch_mod: Any = None) -> Any:
    """Select `bfloat16` when supported on CUDA, otherwise `float16`."""
    mod: Any = torch_mod
    if mod is None:
        import torch as _torch  # noqa: PLC0415

        mod = _torch

    try:
        if bool(mod.cuda.is_bf16_supported()):
            return mod.bfloat16
    except Exception:
        pass
    return mod.float16


def select_torch_cpu_dtype(torch_mod: Any = None, env_override: str | None = None) -> Any:
    """Select CPU torch dtype from `env_override` or `AI_CPU_DTYPE` (default `bfloat16`)."""
    mod: Any = torch_mod
    if mod is None:
        import torch as _torch  # noqa: PLC0415

        mod = _torch

    raw = (
        os.environ.get("AI_CPU_DTYPE", _DEFAULT_CPU_DTYPE)
        if env_override is None
        else env_override
    ).strip().lower() or _DEFAULT_CPU_DTYPE

    if raw in ("float32", "fp32"):
        return mod.float32
    if raw in ("float16", "fp16"):
        return mod.float16
    return mod.bfloat16
