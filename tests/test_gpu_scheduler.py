"""Unit and multi-process tests for shared.gpu_scheduler (TDD suite)."""

from __future__ import annotations

import errno
import fcntl
import gc
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import textwrap
import types
from typing import Any, Callable
import unittest
from unittest import mock

from shared import gpu_scheduler
from shared.gpu_scheduler import (
    GpuSlotManager,
    NvmlGpuSnapshot,
    compute_vram_budget,
    estimate_ml_vram_mb,
    get_default_manager,
    probe_gpu_nvml,
    select_torch_cpu_dtype,
    select_torch_cuda_dtype,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT_STR = str(REPO_ROOT)

_SCHEDULER_ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "VRAM_RESERVE_MB",
    "MAX_USABLE_VRAM_MB",
    "AI_BG_VRAM_MB",
    "AI_SLOT_MB",
    "ML_BG_GPU_RESERVED_MB",
    "ML_RESERVED_MB",
    "GPU_MAX_UTIL_PCT",
    "GPU_ADMISSION_TIMEOUT_SEC",
    "PREFER_DEVICE",
    "GPU_LEASE_DIR",
)


def _clean_scheduler_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _SCHEDULER_ENV_KEYS}


def _fake_probe(
    *,
    available: bool = True,
    total_mb: int = 8192,
    used_mb: int = 0,
    free_mb: int | None = None,
    util_pct: float = 10.0,
    error: str | None = None,
    name: str = "Mock RTX 4060 Laptop GPU",
    process_vram_mb: tuple[tuple[int, int], ...] | None = None,
) -> Callable[..., NvmlGpuSnapshot]:
    resolved_free = max(0, total_mb - used_mb) if free_mb is None else free_mb

    def _probe(
        device_index: int = 0,
        samples: int = 3,
        sample_interval_sec: float = 0.25,
    ) -> NvmlGpuSnapshot:
        return NvmlGpuSnapshot(
            available=available,
            device_index=device_index,
            name=name,
            total_mb=total_mb,
            used_mb=used_mb,
            free_mb=resolved_free,
            util_pct=util_pct,
            error=error,
            process_vram_mb=process_vram_mb,
        )

    return _probe


def _spawn_holder_script(
    lease_dir: str,
    workload: str,
    required_mb: int,
    pod_id: str,
    *,
    total_mb: int = 8192,
    used_mb: int = 0,
    util_pct: float = 15.0,
    hold: bool = True,
) -> subprocess.Popen[str]:
    script = textwrap.dedent(
        f"""
        import json, os, sys, time
        sys.path.insert(0, {REPO_ROOT_STR!r})
        from shared.gpu_scheduler import GpuSlotManager, NvmlGpuSnapshot

        def probe(device_index=0, samples=3, sample_interval_sec=0.25):
            total = {total_mb}
            used = {used_mb}
            return NvmlGpuSnapshot(
                available=True,
                device_index=device_index,
                name="Mock GPU",
                total_mb=total,
                used_mb=used,
                free_mb=max(0, total - used),
                util_pct={util_pct},
            )

        mgr = GpuSlotManager(
            lease_dir={lease_dir!r},
            prefer_device="cuda",
            pod_id={pod_id!r},
            probe_fn=probe,
        )
        decision = mgr.acquire_persistent_slot({workload!r}, required_mb={required_mb}, samples=1, sample_interval_sec=0.0)
        print(json.dumps({{
            "device": decision.device,
            "reason": decision.reason,
            "slot_name": decision.slot_name,
            "reserved_mb": decision.reserved_mb,
            "usable_vram_mb": decision.usable_vram_mb,
            "nvml_free_mb": decision.nvml_free_mb,
            "torch_loaded": "torch" in sys.modules,
            "pid": os.getpid(),
        }}), flush=True)
        if {hold!r} and decision.device == "cuda":
            time.sleep(30)
        """
    )
    return subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _read_first_json_line(proc: subprocess.Popen[str], timeout: float = 10.0) -> dict[str, Any]:
    assert proc.stdout is not None
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    if not ready:
        proc.kill()
        stderr = proc.stderr.read() if proc.stderr else ""
        raise AssertionError(f"Subprocess timed out waiting for output. stderr={stderr}")
    line = proc.stdout.readline()
    if not line:
        stderr = proc.stderr.read() if proc.stderr else ""
        raise AssertionError(f"Subprocess exited with no output (rc={proc.poll()}). stderr={stderr}")
    parsed: dict[str, Any] = json.loads(line)
    return parsed


class TestVramBudgetAndEstimation(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, _clean_scheduler_env(), clear=True)
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

    def test_compute_vram_budget_8gb_and_8188mb_defaults(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VRAM_RESERVE_MB", None)
            os.environ.pop("MAX_USABLE_VRAM_MB", None)
            self.assertEqual(compute_vram_budget(8192), 7168)
            self.assertEqual(compute_vram_budget(8188), 7164)

    def test_compute_vram_budget_non_8gb_scaling(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VRAM_RESERVE_MB", None)
            os.environ.pop("MAX_USABLE_VRAM_MB", None)
            self.assertEqual(compute_vram_budget(4096), 3072)
            self.assertEqual(compute_vram_budget(6144), 5120)
            self.assertEqual(compute_vram_budget(12288), 11264)
            self.assertEqual(compute_vram_budget(512), 0)

    def test_compute_vram_budget_explicit_zero_reserve(self) -> None:
        with mock.patch.dict(os.environ, {"VRAM_RESERVE_MB": "1024"}, clear=False):
            os.environ.pop("MAX_USABLE_VRAM_MB", None)
            self.assertEqual(compute_vram_budget(8192, reserve_mb=0), 8192)

    def test_compute_vram_budget_negative_env_falls_back_to_default(self) -> None:
        with mock.patch.dict(os.environ, {"VRAM_RESERVE_MB": "-500"}, clear=False):
            os.environ.pop("MAX_USABLE_VRAM_MB", None)
            self.assertEqual(compute_vram_budget(8192), 7168)

    def test_compute_vram_budget_max_usable_override_clamping(self) -> None:
        self.assertEqual(compute_vram_budget(8192, max_usable_override_mb=5000), 5000)
        self.assertEqual(compute_vram_budget(8192, max_usable_override_mb=12000), 8192)
        with mock.patch.dict(os.environ, {"MAX_USABLE_VRAM_MB": "4500"}, clear=False):
            self.assertEqual(compute_vram_budget(8192), 4500)
        with mock.patch.dict(os.environ, {"MAX_USABLE_VRAM_MB": "16000"}, clear=False):
            self.assertEqual(compute_vram_budget(8192), 8192)
        with mock.patch.dict(os.environ, {"MAX_USABLE_VRAM_MB": "0"}, clear=False):
            self.assertEqual(compute_vram_budget(8192), 7168)

    def test_estimate_ml_vram_mb_scales_with_architecture(self) -> None:
        small_mb = estimate_ml_vram_mb(
            model_config={
                "hidden_dim": 128,
                "num_layers": 3,
                "bidirectional": True,
                "input_dim": 17,
                "output_dim": 12,
                "output_len": 7,
            }
        )
        med_mb = estimate_ml_vram_mb(
            model_config={
                "hidden_dim": 384,
                "num_layers": 5,
                "bidirectional": True,
                "input_dim": 17,
                "output_dim": 12,
                "output_len": 7,
            }
        )
        large_mb = estimate_ml_vram_mb(
            model_config={
                "hidden_dim": 512,
                "num_layers": 8,
                "bidirectional": True,
                "input_dim": 17,
                "output_dim": 12,
                "output_len": 7,
            }
        )
        self.assertGreaterEqual(small_mb, 600)
        self.assertGreaterEqual(med_mb, 750)
        self.assertLessEqual(med_mb, 1150)
        self.assertGreater(large_mb, med_mb)
        self.assertGreater(med_mb, small_mb)

    def test_estimate_ml_vram_mb_reads_json_and_handles_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = os.path.join(tmpdir, "model_config.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "hidden_dim": 512,
                        "num_layers": 8,
                        "bidirectional": True,
                        "input_dim": 17,
                        "output_dim": 12,
                        "output_len": 7,
                    },
                    fh,
                )
            from_file = estimate_ml_vram_mb(model_config_path=cfg_path)
            from_dict = estimate_ml_vram_mb(
                model_config={
                    "hidden_dim": 512,
                    "num_layers": 8,
                    "bidirectional": True,
                    "input_dim": 17,
                    "output_dim": 12,
                    "output_len": 7,
                }
            )
            self.assertEqual(from_file, from_dict)

            missing = estimate_ml_vram_mb(model_config_path=os.path.join(tmpdir, "missing.json"))
            self.assertGreaterEqual(missing, 600)

    def test_estimate_ml_vram_mb_honors_unidirectional_false(self) -> None:
        uni_mb = estimate_ml_vram_mb(
            model_config={"hidden_dim": 384, "num_layers": 5, "bidirectional": False}
        )
        bi_mb = estimate_ml_vram_mb(
            model_config={"hidden_dim": 384, "num_layers": 5, "bidirectional": True}
        )
        self.assertGreaterEqual(uni_mb, 600)
        self.assertLess(uni_mb, bi_mb)


class TestNvmlProbingWithoutTorch(unittest.TestCase):
    def test_probe_gpu_nvml_samples_and_never_imports_torch(self) -> None:
        mem_info = types.SimpleNamespace(
            total=8192 * 1024 * 1024,
            used=1024 * 1024 * 1024,
            free=7168 * 1024 * 1024,
        )
        util_seq = [
            types.SimpleNamespace(gpu=0),
            types.SimpleNamespace(gpu=60),
            types.SimpleNamespace(gpu=90),
        ]
        compute_procs = [types.SimpleNamespace(pid=4242, usedGpuMemory=512 * 1024 * 1024)]
        fake_pynvml = types.SimpleNamespace(
            nvmlInit=mock.Mock(),
            nvmlShutdown=mock.Mock(),
            nvmlDeviceGetHandleByIndex=mock.Mock(return_value="HANDLE"),
            nvmlDeviceGetName=mock.Mock(return_value=b"NVIDIA RTX 4060"),
            nvmlDeviceGetMemoryInfo=mock.Mock(return_value=mem_info),
            nvmlDeviceGetUtilizationRates=mock.Mock(side_effect=util_seq),
            nvmlDeviceGetComputeRunningProcesses=mock.Mock(return_value=compute_procs),
        )
        had_torch = "torch" in sys.modules
        with (
            mock.patch.dict(sys.modules, {"pynvml": fake_pynvml}),
            mock.patch("shared.gpu_scheduler.time.sleep") as mock_sleep,
        ):
            snap = probe_gpu_nvml(device_index=0, samples=3, sample_interval_sec=0.25)
        self.assertTrue(snap.available)
        self.assertEqual(snap.name, "NVIDIA RTX 4060")
        self.assertEqual(snap.total_mb, 8192)
        self.assertEqual(snap.used_mb, 1024)
        self.assertEqual(snap.free_mb, 7168)
        self.assertAlmostEqual(snap.util_pct, 50.0, places=2)
        self.assertEqual(snap.process_vram_mb, ((4242, 512),))
        self.assertIsNone(snap.error)
        self.assertEqual(mock_sleep.call_count, 2)
        mock_sleep.assert_called_with(0.25)
        fake_pynvml.nvmlInit.assert_called_once()
        fake_pynvml.nvmlShutdown.assert_called_once()
        self.assertEqual("torch" in sys.modules, had_torch)

    def test_probe_gpu_nvml_import_error_fails_closed(self) -> None:
        with mock.patch.dict(sys.modules, {"pynvml": None}):
            snap = probe_gpu_nvml(device_index=0, samples=2, sample_interval_sec=0.0)
        self.assertFalse(snap.available)
        self.assertIsNotNone(snap.error)

    def test_probe_gpu_nvml_runtime_error_fails_closed(self) -> None:
        fake_pynvml = types.SimpleNamespace(
            nvmlInit=mock.Mock(),
            nvmlShutdown=mock.Mock(),
            nvmlDeviceGetHandleByIndex=mock.Mock(side_effect=RuntimeError("NVML Driver Not Loaded")),
        )
        with mock.patch.dict(sys.modules, {"pynvml": fake_pynvml}):
            snap = probe_gpu_nvml(device_index=0, samples=2, sample_interval_sec=0.0)
        self.assertFalse(snap.available)
        self.assertIn("NVML Driver Not Loaded", snap.error or "")
        fake_pynvml.nvmlShutdown.assert_called_once()

    def test_probe_gpu_nvml_ignores_unavailable_or_empty_process_vram(self) -> None:
        total_bytes = 8192 * 1024 * 1024
        mem_info = types.SimpleNamespace(
            total=total_bytes,
            used=2048 * 1024 * 1024,
            free=6144 * 1024 * 1024,
        )
        cases = [
            [],
            [types.SimpleNamespace(pid=1234, usedGpuMemory=None)],
            [types.SimpleNamespace(pid=1234, usedGpuMemory=(1 << 64) - 1)],
            [types.SimpleNamespace(pid=1234, usedGpuMemory=True)],
        ]
        for proc_list in cases:
            with self.subTest(proc_list=proc_list):
                fake_pynvml = types.SimpleNamespace(
                    nvmlInit=mock.Mock(),
                    nvmlShutdown=mock.Mock(),
                    nvmlDeviceGetHandleByIndex=mock.Mock(return_value="HANDLE"),
                    nvmlDeviceGetName=mock.Mock(return_value="Mock GPU"),
                    nvmlDeviceGetMemoryInfo=mock.Mock(return_value=mem_info),
                    nvmlDeviceGetUtilizationRates=mock.Mock(return_value=types.SimpleNamespace(gpu=10)),
                    nvmlDeviceGetComputeRunningProcesses=mock.Mock(return_value=proc_list),
                )
                with mock.patch.dict(sys.modules, {"pynvml": fake_pynvml}):
                    snap = probe_gpu_nvml(device_index=0, samples=1, sample_interval_sec=0.0)
                self.assertTrue(snap.available)
                self.assertIsNone(snap.process_vram_mb)

    def test_probe_gpu_nvml_returns_none_when_compute_query_fails_despite_graphics(self) -> None:
        total_bytes = 8192 * 1024 * 1024
        mem_info = types.SimpleNamespace(
            total=total_bytes,
            used=2048 * 1024 * 1024,
            free=6144 * 1024 * 1024,
        )
        fake_pynvml = types.SimpleNamespace(
            nvmlInit=mock.Mock(),
            nvmlShutdown=mock.Mock(),
            nvmlDeviceGetHandleByIndex=mock.Mock(return_value="HANDLE"),
            nvmlDeviceGetName=mock.Mock(return_value="Mock GPU"),
            nvmlDeviceGetMemoryInfo=mock.Mock(return_value=mem_info),
            nvmlDeviceGetUtilizationRates=mock.Mock(return_value=types.SimpleNamespace(gpu=10)),
            nvmlDeviceGetComputeRunningProcesses=mock.Mock(side_effect=RuntimeError("NVML_ERROR_NO_PERMISSION")),
            nvmlDeviceGetGraphicsRunningProcesses=mock.Mock(
                return_value=[types.SimpleNamespace(pid=200, usedGpuMemory=500 * 1024 * 1024)]
            ),
        )
        with mock.patch.dict(sys.modules, {"pynvml": fake_pynvml}):
            snap = probe_gpu_nvml(device_index=0, samples=1, sample_interval_sec=0.0)
        self.assertTrue(snap.available)
        self.assertIsNone(snap.process_vram_mb)


class TestGpuSlotManagerPolicies(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, _clean_scheduler_env(), clear=True)
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)
        self._tmpdir = tempfile.TemporaryDirectory()
        self.lease_dir = self._tmpdir.name

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_prefer_device_cpu_and_disabled_cuda_visible_devices(self) -> None:
        probe = mock.Mock(side_effect=_fake_probe())
        mgr_cpu = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cpu", probe_fn=probe)
        dec = mgr_cpu.acquire_persistent_slot("ai_bg", required_mb=2000, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec.device, "cpu")
        self.assertIsNone(dec.slot_name)
        probe.assert_not_called()

        for disabled_val in ("", "   ", "-1", "NoDevFiles", " nodevfiles ", "VOID"):
            with self.subTest(cuda_visible_devices=disabled_val):
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": disabled_val}, clear=False):
                    mgr_cuda = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=probe)
                    try:
                        dec2 = mgr_cuda.acquire_persistent_slot(
                            "ml_bg", required_mb=900, samples=1, sample_interval_sec=0.0
                        )
                    finally:
                        mgr_cuda.release_slot(sync_cuda=False)
                self.assertEqual(dec2.device, "cpu")
                self.assertEqual(dec2.reason, "cuda_visible_devices_disabled")
                probe.assert_not_called()

    def test_fail_closed_on_missing_lease_dir_and_nvml_error(self) -> None:
        missing_probe = mock.Mock(side_effect=_fake_probe())
        missing_dir = os.path.join(self.lease_dir, "does_not_exist")
        mgr_missing = GpuSlotManager(lease_dir=missing_dir, prefer_device="cuda", probe_fn=missing_probe)
        dec_missing = mgr_missing.acquire_persistent_slot("ai_bg", required_mb=2000, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_missing.device, "cpu")
        self.assertIn("lease_dir", dec_missing.reason.lower())
        missing_probe.assert_not_called()

        mgr_nvml = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(available=False, error="nvml unavailable"),
        )
        dec_nvml = mgr_nvml.acquire_persistent_slot("ml_bg", required_mb=900, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_nvml.device, "cpu")
        self.assertIn("nvml", dec_nvml.reason.lower())

    def test_fail_closed_on_unwritable_lease_dir(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("Running as root bypasses DAC permissions on read-only lease_dir")
        ro_dir = os.path.join(self.lease_dir, "readonly")
        os.mkdir(ro_dir, 0o555)
        try:
            ro_probe = mock.Mock(side_effect=_fake_probe())
            mgr_ro = GpuSlotManager(lease_dir=ro_dir, prefer_device="cuda", probe_fn=ro_probe)
            dec_ro = mgr_ro.acquire_persistent_slot("ai_bg", required_mb=2000, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_ro.device, "cpu")
            self.assertIn("lease_dir", dec_ro.reason.lower())
            ro_probe.assert_not_called()
        finally:
            os.chmod(ro_dir, 0o755)

    def test_nvml_probe_runs_inside_admission_lock_and_ml_bg_uses_single_sample(self) -> None:
        seen_samples: list[int] = []
        lock_held_during_probe: list[bool] = []
        admission_path = os.path.join(self.lease_dir, "admission.lock")

        def locking_check_probe(
            device_index: int = 0,
            samples: int = 3,
            sample_interval_sec: float = 0.25,
        ) -> NvmlGpuSnapshot:
            seen_samples.append(samples)
            if not os.path.exists(admission_path):
                lock_held_during_probe.append(False)
            else:
                fd = os.open(admission_path, os.O_RDONLY)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                        lock_held_during_probe.append(False)
                    except BlockingIOError:
                        lock_held_during_probe.append(True)
                finally:
                    os.close(fd)
            return NvmlGpuSnapshot(
                available=True,
                device_index=device_index,
                name="Mock GPU",
                total_mb=8192,
                used_mb=0,
                free_mb=8192,
                util_pct=10.0,
            )

        mgr_ml = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=locking_check_probe)
        try:
            dec_ml = mgr_ml.acquire_persistent_slot("ml_bg", required_mb=900, samples=3, sample_interval_sec=0.0)
            self.assertEqual(dec_ml.device, "cuda")
        finally:
            mgr_ml.release_slot(sync_cuda=False)

        mgr_ai = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=locking_check_probe)
        try:
            dec_ai = mgr_ai.acquire_persistent_slot("ai_bg", required_mb=2000, samples=3, sample_interval_sec=0.0)
            self.assertEqual(dec_ai.device, "cuda")
        finally:
            mgr_ai.release_slot(sync_cuda=False)

        self.assertEqual(lock_held_during_probe, [True, True])
        self.assertEqual(seen_samples, [1, 3])

    def test_cuda_if_idle_admitted_when_idle_and_denied_when_busy_or_occupied(self) -> None:
        mgr_idle = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda_if_idle",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=20.0, free_mb=7000),
        )
        try:
            dec = mgr_idle.acquire_persistent_slot("active", required_mb=1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cuda")
            self.assertEqual(dec.slot_name, "idle_slot_0.lock")
        finally:
            mgr_idle.release_slot(sync_cuda=False)

        mgr_busy = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda_if_idle",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=92.0, free_mb=7000),
        )
        dec_busy = mgr_busy.acquire_persistent_slot("active", required_mb=1500, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_busy.device, "cpu")
        self.assertIn("util", dec_busy.reason.lower())

        mgr_ai = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe(util_pct=10.0))
        try:
            dec_ai = mgr_ai.acquire_persistent_slot("ai_bg", required_mb=1800, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_ai.device, "cuda")

            mgr_idle2 = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda_if_idle",
                max_util_pct=85.0,
                probe_fn=_fake_probe(util_pct=5.0, free_mb=6000),
            )
            dec_occ = mgr_idle2.acquire_persistent_slot("active", required_mb=1000, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_occ.device, "cpu")
            self.assertIn("occupied", dec_occ.reason.lower())
        finally:
            mgr_ai.release_slot(sync_cuda=False)

    def test_ml_bg_not_starved_by_high_utilization_while_ai_bg_denied(self) -> None:
        mgr_ai = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=99.0, total_mb=8192, used_mb=0),
        )
        dec_ai = mgr_ai.acquire_persistent_slot("ai_bg", required_mb=2000, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_ai.device, "cpu")
        self.assertEqual(dec_ai.reason, "util_exceeded:99.0>85.0")

        mgr = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=99.0, total_mb=8192, used_mb=1800),
        )
        try:
            dec = mgr.acquire_persistent_slot("ml_bg", required_mb=900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cuda")
            self.assertEqual(dec.slot_name, "ml_bg_slot_0.lock")
        finally:
            mgr.release_slot(sync_cuda=False)

    def test_project_workloads_accepted_and_share_budget(self) -> None:
        mgr_ml_retrain = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=30.0, total_mb=8192, used_mb=0),
        )
        mgr_ml_active = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=30.0, total_mb=8192, used_mb=900),
        )
        mgr_ai_active = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=30.0, total_mb=8192, used_mb=900),
        )
        try:
            dec_retrain = mgr_ml_retrain.acquire_persistent_slot(
                "ml_retrain", required_mb=900, samples=1, sample_interval_sec=0.0
            )
            self.assertEqual(dec_retrain.device, "cuda")
            self.assertEqual(dec_retrain.slot_name, "ml_active_slot_0.lock")

            dec_ml_active = mgr_ml_active.acquire_persistent_slot(
                "ml_active", required_mb=900, samples=1, sample_interval_sec=0.0
            )
            self.assertEqual(dec_ml_active.device, "cpu")
            self.assertEqual(dec_ml_active.reason, "no_free_slots:ml_active")

            dec_ai_active = mgr_ai_active.acquire_persistent_slot(
                "ai_active", required_mb=2000, samples=1, sample_interval_sec=0.0
            )
            self.assertEqual(dec_ai_active.device, "cuda")
            self.assertEqual(dec_ai_active.slot_name, "ai_bg_slot_0.lock")
        finally:
            mgr_ml_retrain.release_slot(sync_cuda=False)
            mgr_ai_active.release_slot(sync_cuda=False)

        mgr_busy = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=90.0, total_mb=8192, used_mb=0),
        )
        self.assertEqual(
            mgr_busy.acquire_persistent_slot("ml_retrain", 900, samples=1, sample_interval_sec=0.0).reason,
            "util_exceeded:90.0>85.0",
        )
        self.assertEqual(
            mgr_busy.acquire_persistent_slot("ai_active", 2000, samples=1, sample_interval_sec=0.0).reason,
            "util_exceeded:90.0>85.0",
        )

        mgr_free = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            max_util_pct=85.0,
            probe_fn=_fake_probe(util_pct=20.0, total_mb=8192, used_mb=0),
        )
        try:
            dec_ok = mgr_free.acquire_persistent_slot("ml_active", 900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_ok.device, "cuda")
            self.assertEqual(dec_ok.slot_name, "ml_active_slot_0.lock")
        finally:
            mgr_free.release_slot(sync_cuda=False)

    def test_external_vram_subtraction_denies_third_ai_slot(self) -> None:
        ai1 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=2500, free_mb=5692),
        )
        ai2 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=4300, free_mb=3892),
        )
        ai3 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=6100, free_mb=3000),
        )
        try:
            self.assertEqual(
                ai1.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            self.assertEqual(
                ai2.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            dec3 = ai3.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec3.device, "cpu")
            self.assertIn("insufficient_vram_budget", dec3.reason)
        finally:
            ai1.release_slot(sync_cuda=False)
            ai2.release_slot(sync_cuda=False)

    def test_per_pid_nvml_attribution_prevents_unallocated_peer_overcommit(self) -> None:
        # External process holds 3000 MiB (PID 999999); peers hold leases but haven't allocated yet.
        ext_procs = ((999999, 3000),)
        ai1 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=3000, free_mb=5192, process_vram_mb=ext_procs),
        )
        ai2 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=3000, free_mb=5192, process_vram_mb=ext_procs),
        )
        ai3 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=3000, free_mb=5192, process_vram_mb=ext_procs),
        )
        try:
            self.assertEqual(
                ai1.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            self.assertEqual(
                ai2.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            # 3000 (external) + 3000 (2 unallocated peers) + 900 (ml headroom) + 1500 = 8400 > 7168 -> DENIED
            dec3 = ai3.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec3.device, "cpu")
            self.assertIn("insufficient_vram_budget", dec3.reason)
        finally:
            ai1.release_slot(sync_cuda=False)
            ai2.release_slot(sync_cuda=False)

    def test_per_pid_nvml_attribution_counts_over_allocating_peer_actual_vram(self) -> None:
        # Peer PID 100 reserves 1500 MiB but actually uses 5500 MiB; Peer PID 101 reserves 1500 MiB (0 used).
        # Effective peer commitment = max(1500, 5500) + max(1500, 0) = 7000 MiB.
        # Incoming ai_bg (1500) + ml_headroom (900) -> 7000 + 900 + 1500 = 9400 > 7168 -> DENIED.
        local_ns = gpu_scheduler._current_pid_namespace()
        fd1 = os.open(os.path.join(self.lease_dir, "ai_bg_slot_0.lock"), os.O_CREAT | os.O_RDWR, 0o666)
        fd2 = os.open(os.path.join(self.lease_dir, "ai_bg_slot_1.lock"), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd1, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
            p1: dict[str, Any] = {"pod_id": "p1", "workload": "ai_bg", "reserved_mb": 1500, "pid": 100}
            p2: dict[str, Any] = {"pod_id": "p2", "workload": "ai_bg", "reserved_mb": 1500, "pid": 101}
            if local_ns is not None:
                p1["pid_ns"] = local_ns
                p2["pid_ns"] = local_ns
            os.write(fd1, json.dumps(p1).encode("utf-8"))
            os.write(fd2, json.dumps(p2).encode("utf-8"))

            mgr = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda",
                probe_fn=_fake_probe(
                    total_mb=8192,
                    used_mb=5500,
                    free_mb=2692,
                    process_vram_mb=((100, 5500),),
                ),
            )
            dec = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cpu")
            self.assertIn("insufficient_vram_budget", dec.reason)
        finally:
            fcntl.flock(fd1, fcntl.LOCK_UN)
            fcntl.flock(fd2, fcntl.LOCK_UN)
            os.close(fd1)
            os.close(fd2)

    def test_empty_process_vram_and_cross_namespace_peers_do_not_double_count_or_collide(self) -> None:
        # Empty process_vram_mb=() (isolated PID namespace) must fall back to committed_other_mb
        # instead of treating peer VRAM as external and double-counting.
        ai1 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=0, free_mb=8192, process_vram_mb=()),
        )
        ai2 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=1500, free_mb=6692, process_vram_mb=()),
        )
        ai3 = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=3000, free_mb=5192, process_vram_mb=()),
        )
        try:
            self.assertEqual(
                ai1.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            self.assertEqual(
                ai2.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            self.assertEqual(
                ai3.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
        finally:
            ai1.release_slot(sync_cuda=False)
            ai2.release_slot(sync_cuda=False)
            ai3.release_slot(sync_cuda=False)

        # Cross-namespace peer with PID=1 must not subtract an unrelated local PID=1's VRAM.
        slot_path = os.path.join(self.lease_dir, "ai_bg_slot_0.lock")
        fd = os.open(slot_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(
                fd,
                json.dumps(
                    {
                        "pod_id": "remote-ns-pod",
                        "workload": "ai_bg",
                        "reserved_mb": 1500,
                        "pid": 1,
                        "pid_ns": "pid:[9999999999]",
                    }
                ).encode("utf-8"),
            )
            # Local PID 1 holds 5000 MiB external; peer holds 1500 MiB; nvml_used=6500 -> external >= 5000.
            mgr = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda",
                probe_fn=_fake_probe(
                    total_mb=8192,
                    used_mb=6500,
                    free_mb=3000,
                    process_vram_mb=((1, 5000),),
                ),
            )
            dec = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cpu")
            self.assertIn("insufficient_vram_budget", dec.reason)

            # On Linux, if /proc/self/ns/pid is unavailable (pid_ns=None), peer PID=1 must
            # also be treated as unattributable (never collide with local PID=1).
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(
                fd,
                json.dumps(
                    {
                        "pod_id": "no-ns-pod",
                        "workload": "ai_bg",
                        "reserved_mb": 1500,
                        "pid": 1,
                    }
                ).encode("utf-8"),
            )
            with (
                mock.patch("shared.gpu_scheduler._current_pid_namespace", return_value=None),
                mock.patch("shared.gpu_scheduler.sys.platform", "linux"),
            ):
                dec_no_ns = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_no_ns.device, "cpu")
            self.assertIn("insufficient_vram_budget", dec_no_ns.reason)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def test_max_usable_vram_override_consistent_with_free_headroom(self) -> None:
        mgr_high = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            vram_reserve_mb=1024,
            max_usable_vram_mb=7500,
            probe_fn=_fake_probe(total_mb=8192, used_mb=0, free_mb=8192),
        )
        try:
            dec = mgr_high.acquire_persistent_slot("ml_bg", required_mb=7400, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cuda")
            self.assertEqual(dec.usable_vram_mb, 7500)
        finally:
            mgr_high.release_slot(sync_cuda=False)

        mgr_low = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            vram_reserve_mb=1024,
            max_usable_vram_mb=5000,
            probe_fn=_fake_probe(total_mb=8192, used_mb=0, free_mb=8192),
        )
        dec_low = mgr_low.acquire_persistent_slot("ml_bg", required_mb=5100, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_low.device, "cpu")
        self.assertIn("insufficient_free_vram", dec_low.reason)

        # Explicit max_usable_vram_mb=0 must disable env MAX_USABLE_VRAM_MB cap.
        with mock.patch.dict(os.environ, {"MAX_USABLE_VRAM_MB": "5000"}, clear=False):
            mgr_uncapped = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda",
                vram_reserve_mb=1024,
                max_usable_vram_mb=0,
                probe_fn=_fake_probe(total_mb=8192, used_mb=0, free_mb=8192),
            )
            try:
                dec_uncapped = mgr_uncapped.acquire_persistent_slot(
                    "ml_bg", required_mb=6000, samples=1, sample_interval_sec=0.0
                )
                self.assertEqual(dec_uncapped.device, "cuda")
                self.assertEqual(dec_uncapped.usable_vram_mb, 7168)
            finally:
                mgr_uncapped.release_slot(sync_cuda=False)

    def test_ai_bg_reserves_headroom_for_ml_bg(self) -> None:
        ai1 = GpuSlotManager(
            lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe(total_mb=4096, used_mb=0)
        )
        ai2 = GpuSlotManager(
            lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe(total_mb=4096, used_mb=1800)
        )
        ml1 = GpuSlotManager(
            lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe(total_mb=4096, used_mb=1800)
        )
        try:
            self.assertEqual(
                ai1.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            self.assertEqual(
                ai2.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0).device,
                "cpu",
            )
            self.assertEqual(
                ml1.acquire_persistent_slot("ml_bg", 900, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
        finally:
            ai1.release_slot(sync_cuda=False)
            ml1.release_slot(sync_cuda=False)

    def test_ml_active_slot_prevents_ai_bg_double_reserving_ml_headroom(self) -> None:
        # On 4096 MiB (usable 3072), ml_active holds 900 MiB; ai_bg requesting 1800 MiB
        # should see projected = 900 + 0 + 1800 = 2700 <= 3072 (not 900 + 900 + 1800 = 3600).
        ml_act = GpuSlotManager(
            lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe(total_mb=4096, used_mb=0)
        )
        ai_bg = GpuSlotManager(
            lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe(total_mb=4096, used_mb=900)
        )
        try:
            self.assertEqual(
                ml_act.acquire_persistent_slot("ml_active", 900, samples=1, sample_interval_sec=0.0).device,
                "cuda",
            )
            dec_ai = ai_bg.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_ai.device, "cuda")
        finally:
            ml_act.release_slot(sync_cuda=False)
            ai_bg.release_slot(sync_cuda=False)

    def test_fail_closed_on_unexpected_oserror_during_peer_scan(self) -> None:
        peer_path = os.path.join(self.lease_dir, "ai_bg_slot_0.lock")
        with open(peer_path, "w", encoding="utf-8") as fh:
            fh.write("{}")

        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())

        real_open = os.open

        def fail_open(path: Any, flags: int, mode: int = 0o777) -> int:
            if os.path.realpath(path) == os.path.realpath(peer_path):
                raise PermissionError(errno.EACCES, "permission denied", path)
            return real_open(path, flags, mode)

        with mock.patch("shared.gpu_scheduler.os.open", side_effect=fail_open):
            dec_open = mgr.acquire_persistent_slot("ai_bg", 2000, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_open.device, "cpu")
        self.assertIn("lease_dir_error", dec_open.reason)

        real_flock = fcntl.flock
        calls = {"count": 0}

        def fail_flock_eacces(fd: int, op: int) -> None:
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError(errno.EACCES, "lock denied")
            real_flock(fd, op)

        with mock.patch("shared.gpu_scheduler.fcntl.flock", side_effect=fail_flock_eacces):
            dec_eacces = mgr.acquire_persistent_slot("ai_bg", 2000, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_eacces.device, "cpu")
        self.assertIn("lease_dir_error", dec_eacces.reason)

    def test_symlink_and_fifo_lock_files_fail_closed(self) -> None:
        target = os.path.join(self.lease_dir, "outside.txt")
        with open(target, "w", encoding="utf-8") as fh:
            fh.write("sentinel")
        adm_path = os.path.join(self.lease_dir, "admission.lock")
        os.symlink(target, adm_path)
        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        dec = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec.device, "cpu")
        self.assertIn("lease_dir_error", dec.reason)
        os.unlink(adm_path)

        # FIFO placed at admission.lock must fail closed immediately without hanging.
        os.mkfifo(adm_path)
        dec_fifo = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_fifo.device, "cpu")
        self.assertIn("lease_dir_error", dec_fifo.reason)
        os.unlink(adm_path)

        # Symlink slot file read via _read_active_slot_metadata must not follow symlink.
        sym_slot = os.path.join(self.lease_dir, "ai_bg_slot_0.lock")
        os.symlink(target, sym_slot)
        workload, reserved_mb, pid, pid_ns = mgr._read_active_slot_metadata(sym_slot, "ai_bg_slot_0.lock")
        self.assertEqual(workload, "ai_bg")
        self.assertEqual(reserved_mb, 1500)
        self.assertIsNone(pid)
        self.assertIsNone(pid_ns)

    def test_admission_lock_timeout_fails_closed_instead_of_deadlocking(self) -> None:
        admission_path = os.path.join(self.lease_dir, "admission.lock")
        holder_fd = os.open(admission_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(holder_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            mgr = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda",
                probe_fn=_fake_probe(),
                admission_timeout_sec=0.08,
            )
            dec = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cpu")
            self.assertEqual(dec.reason, "admission_lock_timeout")
        finally:
            fcntl.flock(holder_fd, fcntl.LOCK_UN)
            os.close(holder_fd)

    def test_nan_or_negative_util_and_invalid_env_thresholds_fail_safely(self) -> None:
        for bad_util in (float("nan"), float("inf"), -1.0):
            with self.subTest(bad_util=bad_util):
                mgr = GpuSlotManager(
                    lease_dir=self.lease_dir,
                    prefer_device="cuda",
                    probe_fn=_fake_probe(util_pct=bad_util),
                )
                dec = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
                self.assertEqual(dec.device, "cpu")
                self.assertIn("invalid_nvml_util", dec.reason)

        with mock.patch.dict(os.environ, {"GPU_MAX_UTIL_PCT": "inf", "VRAM_RESERVE_MB": "-100"}, clear=False):
            mgr_env = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda",
                probe_fn=_fake_probe(util_pct=90.0),
            )
            self.assertEqual(mgr_env.max_util_pct, 85.0)
            self.assertEqual(mgr_env.vram_reserve_mb, 1024)
            dec_env = mgr_env.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_env.device, "cpu")
            self.assertIn("util_exceeded", dec_env.reason)

    def test_held_slot_not_dropped_when_recalled_with_different_required_mb(self) -> None:
        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        try:
            dec1 = mgr.acquire_persistent_slot("ai_bg", required_mb=1800, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec1.device, "cuda")
            self.assertEqual(dec1.slot_name, "ai_bg_slot_0.lock")

            dec2 = mgr.acquire_persistent_slot("ai_bg", required_mb=2400, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec2.device, "cuda")
            self.assertEqual(dec2.reason, "slot_already_held")
            self.assertEqual(dec2.slot_name, "ai_bg_slot_0.lock")
            self.assertEqual(dec2.reserved_mb, 1800)

            peer = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
            try:
                peer_dec = peer.acquire_persistent_slot("ai_bg", required_mb=1800, samples=1, sample_interval_sec=0.0)
                self.assertEqual(peer_dec.slot_name, "ai_bg_slot_1.lock")
            finally:
                peer.release_slot(sync_cuda=False)
        finally:
            mgr.release_slot(sync_cuda=False)

    def test_wrong_workload_reentry_denied_while_holding_slot(self) -> None:
        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        try:
            dec1 = mgr.acquire_persistent_slot("ml_bg", required_mb=900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec1.device, "cuda")
            dec2 = mgr.acquire_persistent_slot("ai_bg", required_mb=1500, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec2.device, "cpu")
            self.assertIn("slot_workload_mismatch", dec2.reason)
            # Original slot remains intact and held.
            self.assertEqual(mgr.status_dict()["gpu_slot"], "ml_bg_slot_0.lock")
        finally:
            mgr.release_slot(sync_cuda=False)

    def test_corrupt_or_zero_peer_metadata_falls_back_to_default_mb(self) -> None:
        slot_path = os.path.join(self.lease_dir, "ai_bg_slot_0.lock")
        fd = os.open(slot_path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(fd, b'{"workload": "ai_bg", "reserved_mb": 0}')
            mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
            workload, reserved_mb, pid, pid_ns = mgr._read_active_slot_metadata(slot_path, "ai_bg_slot_0.lock")
            self.assertEqual(workload, "ai_bg")
            self.assertEqual(reserved_mb, 1500)
            self.assertIsNone(pid)
            self.assertIsNone(pid_ns)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def test_context_manager_and_gc_release_held_slot(self) -> None:
        with GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe()) as mgr:
            dec = mgr.acquire_persistent_slot("ml_bg", 900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cuda")
            self.assertEqual(dec.slot_name, "ml_bg_slot_0.lock")

        # Slot released on __exit__ -> immediately re-acquirable.
        mgr2: GpuSlotManager | None = GpuSlotManager(
            lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe()
        )
        assert mgr2 is not None
        dec2 = mgr2.acquire_persistent_slot("ml_bg", 900, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec2.device, "cuda")
        self.assertEqual(dec2.slot_name, "ml_bg_slot_0.lock")
        mgr2 = None
        gc.collect()

        # Slot released on GC (__del__) -> immediately re-acquirable.
        mgr3 = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        try:
            dec3 = mgr3.acquire_persistent_slot("ml_bg", 900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec3.device, "cuda")
            self.assertEqual(dec3.slot_name, "ml_bg_slot_0.lock")
        finally:
            mgr3.release_slot(sync_cuda=False)

    def test_non_positive_required_mb_cannot_bypass_free_vram_check(self) -> None:
        mgr_low_vram = GpuSlotManager(
            lease_dir=self.lease_dir,
            prefer_device="cuda",
            probe_fn=_fake_probe(total_mb=8192, used_mb=7000, free_mb=1192),
        )
        dec_zero = mgr_low_vram.acquire_persistent_slot("ai_bg", required_mb=0, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_zero.device, "cpu")
        self.assertIn("insufficient_free_vram", dec_zero.reason)

        dec_neg = mgr_low_vram.acquire_persistent_slot("ml_bg", required_mb=-100, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec_neg.device, "cpu")
        self.assertIn("insufficient_free_vram", dec_neg.reason)

        with mock.patch.dict(os.environ, {"AI_BG_VRAM_MB": "0"}, clear=False):
            mgr_zero_env = GpuSlotManager(
                lease_dir=self.lease_dir,
                prefer_device="cuda",
                probe_fn=_fake_probe(total_mb=8192, used_mb=7000, free_mb=1192),
            )
            dec_env = mgr_zero_env.acquire_persistent_slot("ai_bg", required_mb=0, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_env.device, "cpu")
            self.assertIn("insufficient_free_vram", dec_env.reason)

    def test_non_posix_missing_fcntl_fails_closed(self) -> None:
        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        with mock.patch.object(gpu_scheduler, "fcntl", None):
            dec = mgr.acquire_persistent_slot("ai_bg", 1500, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec.device, "cpu")
        self.assertEqual(dec.reason, "fcntl_unavailable")

    def test_atexit_callback_unregistered_on_release_slot(self) -> None:
        with (
            mock.patch("shared.gpu_scheduler.atexit.register") as mock_reg,
            mock.patch("shared.gpu_scheduler.atexit.unregister") as mock_unreg,
        ):
            mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
            dec = mgr.acquire_persistent_slot("ai_bg", required_mb=2000, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec.device, "cuda")
            self.assertEqual(mock_reg.call_count, 1)
            cb = mock_reg.call_args[0][0]
            mgr.release_slot(sync_cuda=False)
            mock_unreg.assert_called_once_with(cb)

        # Even if atexit.unregister raises, fd/flock must still be released cleanly.
        with mock.patch("shared.gpu_scheduler.atexit.unregister", side_effect=RuntimeError("boom")):
            mgr_err = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
            dec_err = mgr_err.acquire_persistent_slot("ml_bg", required_mb=900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_err.device, "cuda")
            with self.assertRaises(RuntimeError):
                mgr_err.release_slot(sync_cuda=False)

        peer = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        try:
            dec_peer = peer.acquire_persistent_slot("ml_bg", required_mb=900, samples=1, sample_interval_sec=0.0)
            self.assertEqual(dec_peer.device, "cuda")
            self.assertEqual(dec_peer.slot_name, "ml_bg_slot_0.lock")
        finally:
            peer.release_slot(sync_cuda=False)

    def test_non_8gb_gpu_slot_counts_and_max_usable_override(self) -> None:
        cases = [
            (4096, None, 1),
            (6144, None, 2),
            (8192, None, 3),
            (8188, None, 3),
            (12288, None, 5),
            (8192, 5000, 2),
        ]
        for total_mb, override_mb, expected_slots in cases:
            with tempfile.TemporaryDirectory() as td:
                managers: list[GpuSlotManager] = []
                try:
                    admitted = 0
                    for _ in range(expected_slots + 1):
                        m = GpuSlotManager(
                            lease_dir=td,
                            prefer_device="cuda",
                            max_usable_vram_mb=override_mb,
                            probe_fn=_fake_probe(total_mb=total_mb, used_mb=0),
                        )
                        dec = m.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
                        if dec.device == "cuda":
                            admitted += 1
                            managers.append(m)
                    self.assertEqual(
                        admitted,
                        expected_slots,
                        f"total_mb={total_mb}, override_mb={override_mb}",
                    )
                finally:
                    for m in managers:
                        m.release_slot(sync_cuda=False)

    def test_mark_oom_fallback_releases_slot_and_poisons_process(self) -> None:
        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        dec = mgr.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec.device, "cuda")
        self.assertEqual(dec.slot_name, "ai_bg_slot_0.lock")

        mgr.mark_oom_fallback(reason="cuda_oom")
        status = mgr.status_dict()
        self.assertEqual(
            set(status.keys()),
            {"device", "prefer_device", "gpu_slot", "reserved_mb", "usable_vram_mb", "fallback_reason", "oom_poisoned"},
        )
        self.assertEqual(status["device"], "cpu")
        self.assertIsNone(status["gpu_slot"])
        self.assertEqual(status["reserved_mb"], 0)
        self.assertTrue(status["oom_poisoned"])
        self.assertEqual(status["fallback_reason"], "cuda_oom")

        dec2 = mgr.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
        self.assertEqual(dec2.device, "cpu")
        self.assertEqual(dec2.reason, "cuda_oom")

        peer = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        try:
            peer_dec = peer.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
            self.assertEqual(peer_dec.device, "cuda")
            self.assertEqual(peer_dec.slot_name, "ai_bg_slot_0.lock")
        finally:
            peer.release_slot(sync_cuda=False)

    def test_release_slot_only_syncs_cuda_when_torch_already_initialized(self) -> None:
        fake_cuda = types.SimpleNamespace(
            is_initialized=mock.Mock(return_value=False),
            synchronize=mock.Mock(),
            empty_cache=mock.Mock(),
        )
        fake_torch = types.SimpleNamespace(cuda=fake_cuda)
        mgr = GpuSlotManager(lease_dir=self.lease_dir, prefer_device="cuda", probe_fn=_fake_probe())
        mgr.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            mgr.release_slot(sync_cuda=True)
        fake_cuda.synchronize.assert_not_called()
        fake_cuda.empty_cache.assert_not_called()

        fake_cuda.is_initialized.return_value = True
        mgr.acquire_persistent_slot("ai_bg", 1800, samples=1, sample_interval_sec=0.0)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            mgr.release_slot(sync_cuda=True)
        fake_cuda.synchronize.assert_called_once()
        fake_cuda.empty_cache.assert_called_once()

    def test_get_default_manager_singleton(self) -> None:
        m1 = get_default_manager()
        m2 = get_default_manager()
        self.assertIs(m1, m2)


def _cleanup_proc(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()


class TestMultiProcessFlockAndCrashSafety(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(os.environ, _clean_scheduler_env(), clear=True)
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)
        self._tmpdir = tempfile.TemporaryDirectory()
        self.lease_dir = self._tmpdir.name

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_multiprocess_slots_3_ai_plus_1_ml_denies_5th_without_torch(self) -> None:
        holders: list[subprocess.Popen[str]] = []
        try:
            for idx in range(3):
                p = _spawn_holder_script(self.lease_dir, "ai_bg", 1800, f"ai-{idx}")
                holders.append(p)
                info = _read_first_json_line(p)
                self.assertEqual(info["device"], "cuda", info)
                self.assertEqual(info["slot_name"], f"ai_bg_slot_{idx}.lock")
                self.assertFalse(info["torch_loaded"])

            p_ml = _spawn_holder_script(self.lease_dir, "ml_bg", 900, "ml-0", util_pct=96.0)
            holders.append(p_ml)
            info_ml = _read_first_json_line(p_ml)
            self.assertEqual(info_ml["device"], "cuda", info_ml)
            self.assertEqual(info_ml["slot_name"], "ml_bg_slot_0.lock")
            self.assertFalse(info_ml["torch_loaded"])

            with open(os.path.join(self.lease_dir, "ml_bg_slot_0.lock"), "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            self.assertEqual(meta["pod_id"], "ml-0")
            self.assertEqual(meta["workload"], "ml_bg")
            self.assertEqual(meta["reserved_mb"], 900)
            self.assertEqual(meta["pid"], info_ml["pid"])
            self.assertIn("acquired_at", meta)

            p_denied = _spawn_holder_script(self.lease_dir, "ai_bg", 1800, "ai-overflow", hold=False)
            holders.append(p_denied)
            info_denied = _read_first_json_line(p_denied)
            self.assertEqual(info_denied["device"], "cpu", info_denied)
            self.assertIsNone(info_denied["slot_name"])
            self.assertFalse(info_denied["torch_loaded"])
            p_denied.wait(timeout=5)
        finally:
            for p in holders:
                _cleanup_proc(p)

    def test_multiprocess_default_1500mb_allows_4_ai_plus_1_ml_on_8gb_gpu(self) -> None:
        holders: list[subprocess.Popen[str]] = []
        try:
            for idx in range(4):
                p = _spawn_holder_script(self.lease_dir, "ai_bg", 1500, f"ai-{idx}")
                holders.append(p)
                info = _read_first_json_line(p)
                self.assertEqual(info["device"], "cuda", info)
                self.assertEqual(info["slot_name"], f"ai_bg_slot_{idx}.lock")
                self.assertFalse(info["torch_loaded"])

            p_ml = _spawn_holder_script(self.lease_dir, "ml_bg", 900, "ml-0", util_pct=96.0)
            holders.append(p_ml)
            info_ml = _read_first_json_line(p_ml)
            self.assertEqual(info_ml["device"], "cuda", info_ml)
            self.assertEqual(info_ml["slot_name"], "ml_bg_slot_0.lock")
            self.assertFalse(info_ml["torch_loaded"])

            p_denied = _spawn_holder_script(self.lease_dir, "ai_bg", 1500, "ai-overflow", hold=False)
            holders.append(p_denied)
            info_denied = _read_first_json_line(p_denied)
            self.assertEqual(info_denied["device"], "cpu", info_denied)
            self.assertIsNone(info_denied["slot_name"])
            self.assertFalse(info_denied["torch_loaded"])
            p_denied.wait(timeout=5)
        finally:
            for p in holders:
                _cleanup_proc(p)

    def test_simultaneous_ai_bg_launch_no_toctou_overcommit(self) -> None:
        procs = [
            _spawn_holder_script(self.lease_dir, "ai_bg", 1800, f"race-{idx}")
            for idx in range(6)
        ]
        try:
            results = [_read_first_json_line(p) for p in procs]
            cuda_results = [r for r in results if r["device"] == "cuda"]
            cpu_results = [r for r in results if r["device"] == "cpu"]
            self.assertEqual(len(cuda_results), 3, results)
            self.assertEqual(len(cpu_results), 3, results)
            self.assertEqual(
                {r["slot_name"] for r in cuda_results},
                {"ai_bg_slot_0.lock", "ai_bg_slot_1.lock", "ai_bg_slot_2.lock"},
            )
            self.assertTrue(all(not r["torch_loaded"] for r in results))
        finally:
            for p in procs:
                _cleanup_proc(p)

    def test_sigkill_immediately_releases_flock_slot(self) -> None:
        p1 = _spawn_holder_script(self.lease_dir, "ml_bg", 900, "ml-crash")
        p2 = None
        try:
            info1 = _read_first_json_line(p1)
            self.assertEqual(info1["device"], "cuda", info1)
            self.assertEqual(info1["slot_name"], "ml_bg_slot_0.lock")

            os.kill(p1.pid, signal.SIGKILL)
            p1.wait(timeout=5)

            p2 = _spawn_holder_script(self.lease_dir, "ml_bg", 900, "ml-recover", hold=False)
            info2 = _read_first_json_line(p2)
            self.assertEqual(info2["device"], "cuda", info2)
            self.assertEqual(info2["slot_name"], "ml_bg_slot_0.lock")
            p2.wait(timeout=5)
        finally:
            _cleanup_proc(p1)
            _cleanup_proc(p2)


class TestIsCudaOomError(unittest.TestCase):
    def test_is_cuda_oom_error_distinguishes_cuda_from_cpu_and_non_oom(self) -> None:
        class FakeCudaOOM(Exception):
            pass

        class FakeTorchOOM(Exception):
            pass

        fake_torch = types.SimpleNamespace(
            OutOfMemoryError=FakeTorchOOM,
            cuda=types.SimpleNamespace(OutOfMemoryError=FakeCudaOOM),
        )

        self.assertTrue(gpu_scheduler.is_cuda_oom_error(FakeCudaOOM("generic"), torch_mod=fake_torch))
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(FakeCudaOOM("CUDA out of memory"), torch_mod=fake_torch, device_type="cpu")
        )
        self.assertTrue(
            gpu_scheduler.is_cuda_oom_error(
                FakeTorchOOM("CUDA out of memory. Tried to allocate 256 MiB"), torch_mod=fake_torch
            )
        )
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(FakeTorchOOM("DefaultCPUAllocator: out of memory"), torch_mod=fake_torch)
        )
        for msg in (
            "CUDA out of memory.",
            "cuBLAS out of memory",
            "cuDNN out of memory",
            "HIP out of memory",
            "Out of memory: tried to allocate 512 MiB",
            "MemoryPool out of memory",
        ):
            with self.subTest(msg=msg):
                self.assertTrue(gpu_scheduler.is_cuda_oom_error(RuntimeError(msg), torch_mod=fake_torch))
        self.assertFalse(gpu_scheduler.is_cuda_oom_error(RuntimeError("Out of memory"), torch_mod=fake_torch))
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(
                RuntimeError("CUDA error: device-side assert triggered"), torch_mod=fake_torch
            )
        )
        self.assertFalse(gpu_scheduler.is_cuda_oom_error(MemoryError("CUDA out of memory"), torch_mod=fake_torch))

    def test_is_cuda_oom_error_rejects_hip_substrings_and_cpu_tried_to_allocate(self) -> None:
        fake_torch = types.SimpleNamespace(OutOfMemoryError=None, cuda=None)
        for msg in (
            "ownership table out of memory",
            "chip buffer out of memory",
            "DefaultCPUAllocator: out of memory, tried to allocate 256 MiB",
            "CPU allocator out of memory: tried to allocate 128 MiB",
        ):
            with self.subTest(msg=msg):
                self.assertFalse(gpu_scheduler.is_cuda_oom_error(RuntimeError(msg), torch_mod=fake_torch))

    def test_is_cuda_oom_error_handles_pytorch_2x_aliased_oom_class(self) -> None:
        # PyTorch 2.4+ aliases torch.cuda.OutOfMemoryError to torch.OutOfMemoryError.
        class AliasedOOM(Exception):
            pass

        aliased_torch = types.SimpleNamespace(
            OutOfMemoryError=AliasedOOM,
            cuda=types.SimpleNamespace(OutOfMemoryError=AliasedOOM),
        )
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("DefaultCPUAllocator: not enough memory / out of memory"),
                torch_mod=aliased_torch,
            )
        )
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("DefaultCPUAllocator: out of memory allocating host buffer for cuda"),
                torch_mod=aliased_torch,
            )
        )
        self.assertTrue(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("CUDA out of memory. Tried to allocate 128 MiB"),
                torch_mod=aliased_torch,
            )
        )
        self.assertTrue(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("Simulated CUDA OOM during inference"),
                torch_mod=aliased_torch,
            )
        )
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("DefaultCPUAllocator: simulated CUDA OOM"),
                torch_mod=aliased_torch,
            )
        )
        # Indexed device strings ("cuda:0") and torch.device-like objects (.type="cuda").
        self.assertTrue(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("CUDA out of memory. Tried to allocate 128 MiB"),
                torch_mod=aliased_torch,
                device_type="cuda:0",
            )
        )
        self.assertTrue(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("CUDA out of memory. Tried to allocate 128 MiB"),
                torch_mod=aliased_torch,
                device_type=types.SimpleNamespace(type="cuda"),
            )
        )
        self.assertFalse(
            gpu_scheduler.is_cuda_oom_error(
                AliasedOOM("CUDA out of memory. Tried to allocate 128 MiB"),
                torch_mod=aliased_torch,
                device_type=types.SimpleNamespace(type="cpu"),
            )
        )


class TestDtypeSelection(unittest.TestCase):
    def test_select_torch_cuda_dtype(self) -> None:
        torch_bf16 = types.SimpleNamespace(
            bfloat16="BF16",
            float16="FP16",
            cuda=types.SimpleNamespace(is_bf16_supported=lambda: True),
        )
        torch_fp16 = types.SimpleNamespace(
            bfloat16="BF16",
            float16="FP16",
            cuda=types.SimpleNamespace(is_bf16_supported=lambda: False),
        )
        self.assertEqual(select_torch_cuda_dtype(torch_bf16), "BF16")
        self.assertEqual(select_torch_cuda_dtype(torch_fp16), "FP16")

    def test_select_torch_cpu_dtype(self) -> None:
        fake_torch = types.SimpleNamespace(
            bfloat16="BF16",
            float16="FP16",
            float32="FP32",
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("AI_CPU_DTYPE", None)
            self.assertEqual(select_torch_cpu_dtype(fake_torch), "BF16")
        with mock.patch.dict(os.environ, {"AI_CPU_DTYPE": "float32"}, clear=False):
            self.assertEqual(select_torch_cpu_dtype(fake_torch), "FP32")
        with mock.patch.dict(os.environ, {"AI_CPU_DTYPE": "bfloat16"}, clear=False):
            self.assertEqual(select_torch_cpu_dtype(fake_torch), "BF16")
        with mock.patch.dict(os.environ, {"AI_CPU_DTYPE": "float16"}, clear=False):
            self.assertEqual(select_torch_cpu_dtype(fake_torch), "FP16")
        self.assertEqual(select_torch_cpu_dtype(fake_torch, env_override="bfloat16"), "BF16")
        self.assertEqual(select_torch_cpu_dtype(fake_torch, env_override="float32"), "FP32")
        self.assertEqual(select_torch_cpu_dtype(fake_torch, env_override="unknown"), "BF16")


class TestTorchBaseDockerContract(unittest.TestCase):
    def test_torch_base_dockerfile_contract_and_gitignore(self) -> None:
        dockerfile = REPO_ROOT / "docker" / "torch-base" / "Dockerfile"
        gitkeep = REPO_ROOT / "docker" / "torch-base" / "pip_cache" / ".gitkeep"
        gitignore = REPO_ROOT / ".gitignore"

        self.assertTrue(dockerfile.is_file(), "docker/torch-base/Dockerfile missing")
        self.assertTrue(gitkeep.is_file(), "docker/torch-base/pip_cache/.gitkeep missing")

        content = dockerfile.read_text(encoding="utf-8")
        self.assertNotIn("AntiGravity", content)
        self.assertIn("# syntax=docker/dockerfile:1.4", content)
        self.assertIn("ARG TORCH_SPEC=torch>=2.16.0", content)
        self.assertIn("NVIDIA_ML_PY_SPEC", content)
        self.assertNotIn("http://", content)
        self.assertIn("https://download.pytorch.org/whl/cpu", content)
        self.assertIn("--mount=type=bind,source=docker/torch-base/pip_cache,target=/tmp/torch_pip_cache,readonly", content)
        self.assertIn("/tmp/torch_filtered_cache", content)
        self.assertIn("sysconfig", content)
        self.assertIn("chmod 0755", content)
        self.assertIn("chmod 0644", content)
        self.assertIn("shared/gpu_scheduler.py", content)
        self.assertIn("shared/__init__.py", content)
        self.assertIn("assert gpu_scheduler is shared.gpu_scheduler", content)

        gi_lines = gitignore.read_text(encoding="utf-8").splitlines()
        self.assertIn("docker/torch-base/pip_cache/*", gi_lines)
        self.assertIn("!docker/torch-base/pip_cache/.gitkeep", gi_lines)

    def test_torch_base_wheel_filter_and_url_validation_logic(self) -> None:
        dockerfile = (REPO_ROOT / "docker" / "torch-base" / "Dockerfile").read_text(encoding="utf-8")
        # Extract and execute the exact Python wheel-filtering snippet from the Dockerfile.
        marker = 'HAS_MATCHING_WHEEL="$(python3 -c \''
        start = dockerfile.index(marker) + len(marker)
        end = dockerfile.index("' /tmp/torch_pip_cache", start)
        py_snippet = dockerfile[start:end].replace("\\\n", "\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "src"
            src.mkdir()
            for name in (
                "Torch-2.16.0+cpu-cp312-cp312-linux_x86_64.whl",
                "Torch-2.16.0+cu128-cp312-cp312-linux_x86_64.whl",
                "torch-2.16.0+custom-cp312-cp312-linux_x86_64.whl",
                "torch-2.16.1+rocm6.2-cp312-cp312-linux_x86_64.whl",
                "nvidia_ml_py-12.560.30-py3-none-any.whl",
            ):
                (src / name).write_bytes(b"wheel")

            dst_cpu = Path(tmpdir) / "dst_cpu"
            dst_cpu.mkdir()
            out_cpu = subprocess.check_output(
                [sys.executable, "-c", py_snippet, str(src), str(dst_cpu), "false"],
                text=True,
            ).strip()
            self.assertEqual(out_cpu, "yes")
            self.assertEqual(
                sorted(p.name for p in dst_cpu.iterdir()),
                [
                    "Torch-2.16.0+cpu-cp312-cp312-linux_x86_64.whl",
                    "nvidia_ml_py-12.560.30-py3-none-any.whl",
                ],
            )

            dst_cuda = Path(tmpdir) / "dst_cuda"
            dst_cuda.mkdir()
            out_cuda = subprocess.check_output(
                [sys.executable, "-c", py_snippet, str(src), str(dst_cuda), "true"],
                text=True,
            ).strip()
            self.assertEqual(out_cuda, "yes")
            self.assertEqual(
                sorted(p.name for p in dst_cuda.iterdir()),
                [
                    "Torch-2.16.0+cu128-cp312-cp312-linux_x86_64.whl",
                    "nvidia_ml_py-12.560.30-py3-none-any.whl",
                ],
            )

        # Extract and execute the exact shell build-arg validator against bad combinations.
        val_start = dockerfile.index("set -eux;")
        val_end = dockerfile.index("mkdir -p /tmp/torch_filtered_cache;", val_start)
        shell_validator = dockerfile[val_start:val_end].replace("\\\n", "")

        bad_cases = [
            {"USE_CUDA": "false", "TORCH_VARIANT": "cpu", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/nightly/cu128", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "false", "TORCH_VARIANT": "cpu", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/rocm6.2", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cpu", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": ""},
            {"USE_CUDA": "True", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128/%2e%2e/cpu", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128?foo=bar", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128#frag", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/custom", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
            {"USE_CUDA": "false", "TORCH_VARIANT": "cpu", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cpu", "TORCH_SPEC": "--extra-index-url=http://evil.example/simple", "NVIDIA_ML_PY_SPEC": ""},
            {"USE_CUDA": "false", "TORCH_VARIANT": "cpu", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cpu", "TORCH_SPEC": "http://evil.example/torch-2.16.0+cpu.whl", "NVIDIA_ML_PY_SPEC": ""},
        ]
        for env_vals in bad_cases:
            with self.subTest(env_vals=env_vals):
                res = subprocess.run(["/bin/sh", "-c", shell_validator], env={**os.environ, **env_vals}, capture_output=True, text=True)
                self.assertNotEqual(res.returncode, 0, f"Expected failure for {env_vals}")

        good_cases = [
            {"USE_CUDA": "false", "TORCH_VARIANT": "cpu", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cpu", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": ""},
            {"USE_CUDA": "true", "TORCH_VARIANT": "cuda", "TORCH_INDEX_URL": "https://download.pytorch.org/whl/cu128", "TORCH_SPEC": "torch>=2.16.0", "NVIDIA_ML_PY_SPEC": "nvidia-ml-py>=12.535.0,<14.0.0"},
        ]
        for env_vals in good_cases:
            with self.subTest(good_env=env_vals):
                res = subprocess.run(["/bin/sh", "-c", shell_validator], env={**os.environ, **env_vals}, capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, f"Expected success for {env_vals}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
