"""TDD test suite for Track B: ml-service hybrid GPU/CPU integration & OOM fallback."""

from __future__ import annotations

import ast
import asyncio
import copy
import gc
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

_ML_SERVICE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_ML_SERVICE_DIR, ".."))

for _p in (_ML_SERVICE_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shared.gpu_scheduler import DeviceDecision, GpuSlotManager, NvmlGpuSnapshot
from model_arch import WeatherLSTM


_TINY_CONFIG = {
    "input_dim": 17,
    "hidden_dim": 16,
    "num_layers": 1,
    "output_len": 7,
    "output_dim": 12,
    "dropout": 0.0,
    "seq_len": 10,
    "bidirectional": False,
}

_DUMMY_SCALER = {
    "temp_mean": 15.0,
    "temp_std": 5.0,
    "temp_max": 20.0,
    "temp_max_std": 5.0,
    "temp_min": 10.0,
    "temp_min_std": 5.0,
    "humidity_mean": 60.0,
    "humidity_std": 15.0,
    "precipitation_mean": 2.0,
    "precipitation_std": 3.0,
    "wind_speed": 10.0,
    "wind_speed_std": 5.0,
    "shortwave_radiation": 15.0,
    "shortwave_radiation_std": 5.0,
    "dew_point": 8.0,
    "dew_point_std": 4.0,
    "snowfall": 0.0,
    "snowfall_std": 1.0,
    "wind_gusts": 18.0,
    "wind_gusts_std": 6.0,
    "soil_temp": 14.0,
    "soil_temp_std": 4.0,
    "soil_moisture": 0.25,
    "soil_moisture_std": 0.1,
}


def _make_tiny_model() -> WeatherLSTM:
    torch.manual_seed(42)
    m = WeatherLSTM(
        input_dim=_TINY_CONFIG["input_dim"],
        hidden_dim=_TINY_CONFIG["hidden_dim"],
        num_layers=_TINY_CONFIG["num_layers"],
        output_len=_TINY_CONFIG["output_len"],
        output_dim=_TINY_CONFIG["output_dim"],
        dropout=_TINY_CONFIG["dropout"],
        bidirectional=_TINY_CONFIG["bidirectional"],
    )
    m.eval()
    return m


def _make_dummy_weather_df(days: int = 50) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    rng = np.random.default_rng(7)
    base_temp = 15.0 + 3.0 * np.sin(np.linspace(0, 6.0, days))
    return pd.DataFrame(
        {
            "date": dates,
            "temp_mean": base_temp,
            "temp_max": base_temp + 4.0,
            "temp_min": base_temp - 4.0,
            "humidity_mean": np.clip(60.0 + rng.normal(0, 5, days), 20, 95),
            "precipitation": np.abs(rng.normal(1.0, 1.0, days)),
            "wind_speed": np.abs(10.0 + rng.normal(0, 2, days)),
            "shortwave_radiation": np.abs(15.0 + rng.normal(0, 2, days)),
            "dew_point": base_temp - 5.0,
            "snowfall": np.zeros(days),
            "wind_gusts": np.abs(18.0 + rng.normal(0, 3, days)),
            "soil_temp": base_temp - 1.0,
            "soil_moisture": np.full(days, 0.25),
        }
    )


def _make_dummy_forecast_df(pred_len: int = 7) -> pd.DataFrame:
    dates = pd.date_range("2025-03-01", periods=pred_len, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "temp_mean": np.full(pred_len, 16.0),
            "temp_max": np.full(pred_len, 21.0),
            "temp_min": np.full(pred_len, 11.0),
            "humidity_mean": np.full(pred_len, 55.0),
            "precipitation": np.full(pred_len, 1.0),
            "wind_speed": np.full(pred_len, 10.0),
            "shortwave_radiation": np.full(pred_len, 16.0),
            "dew_point": np.full(pred_len, 9.0),
            "snowfall": np.zeros(pred_len),
            "wind_gusts": np.full(pred_len, 16.0),
            "soil_temp": np.full(pred_len, 15.0),
            "soil_moisture": np.full(pred_len, 0.25),
        }
    )


def _all_params_on_cpu(module: torch.nn.Module) -> bool:
    return all(p.device.type == "cpu" for p in module.parameters())


def _all_params_finite(module: torch.nn.Module) -> bool:
    return all(
        torch.isfinite(v).all().item()
        for v in module.state_dict().values()
        if v.is_floating_point()
    )


class _SpyGpuManager:
    """Test double implementing the GpuSlotManager interface."""

    def __init__(self, device: str = "cuda", slot_name: str | None = "ml_bg_slot_0.lock"):
        self.device = device
        self.slot_name = slot_name if device == "cuda" else None
        self.prefer_device = "cuda" if device == "cuda" else "cpu"
        self.acquire_calls: list[tuple[str, int]] = []
        self.oom_calls: list[tuple[str, tuple]] = []
        self.release_calls: int = 0
        self.oom_poisoned: bool = False
        self.fallback_reason: str | None = None

    def acquire_persistent_slot(self, workload: str, required_mb: int, **_kwargs) -> DeviceDecision:
        self.acquire_calls.append((workload, required_mb))
        if self.oom_poisoned or self.device == "cpu":
            return DeviceDecision(
                device="cpu",
                reason=self.fallback_reason or "prefer_device_cpu",
                slot_name=None,
                reserved_mb=0,
                usable_vram_mb=7168,
                nvml_free_mb=7000,
            )
        return DeviceDecision(
            device="cuda",
            reason="slot_acquired",
            slot_name=self.slot_name,
            reserved_mb=required_mb,
            usable_vram_mb=7168,
            nvml_free_mb=7000,
        )

    def mark_oom_fallback(self, reason: str = "cuda_oom") -> None:
        # Capture sys.exc_info() to prove caller exited `except` block (D-8).
        self.oom_calls.append((reason, sys.exc_info()))
        self.oom_poisoned = True
        self.fallback_reason = reason
        self.device = "cpu"
        self.slot_name = None
        self.release_slot()

    def release_slot(self, sync_cuda: bool = True) -> None:
        self.release_calls += 1
        self.slot_name = None
        self.device = "cpu"

    def status_dict(self) -> dict:
        return {
            "device": self.device,
            "prefer_device": self.prefer_device,
            "gpu_slot": self.slot_name,
            "reserved_mb": 1200 if self.slot_name else 0,
            "usable_vram_mb": 7168,
            "fallback_reason": self.fallback_reason,
            "oom_poisoned": self.oom_poisoned,
        }


class TestModelGpuSelectionAndFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import model as ml_model

        cls.model_mod = ml_model

    def setUp(self) -> None:
        self._orig_global_model = self.model_mod.GLOBAL_MODEL
        self._orig_model_config = copy.deepcopy(self.model_mod.MODEL_CONFIG)
        self._orig_scaler = copy.deepcopy(self.model_mod.SCALER)

        self.model_mod.GLOBAL_MODEL = _make_tiny_model()
        self.model_mod.MODEL_CONFIG = dict(_TINY_CONFIG)
        self.model_mod.SCALER = copy.deepcopy(_DUMMY_SCALER)

    def tearDown(self) -> None:
        self.model_mod.GLOBAL_MODEL = self._orig_global_model
        self.model_mod.MODEL_CONFIG = self._orig_model_config
        self.model_mod.SCALER = self._orig_scaler

    def test_no_static_device_or_eager_cuda_in_model_module(self) -> None:
        """model.py must NOT define static DEVICE or eagerly query torch.cuda.is_available()."""
        self.assertFalse(
            hasattr(self.model_mod, "DEVICE"),
            "model.py must not define a static import-time DEVICE global",
        )
        self.assertFalse(
            hasattr(self.model_mod, "_is_cuda_oom_error"),
            "model.py must delegate CUDA OOM detection to gpu_scheduler.is_cuda_oom_error",
        )
        model_src_path = os.path.join(_ML_SERVICE_DIR, "model.py")
        with open(model_src_path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=model_src_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "is_available":
                self.fail("model.py must not call torch.cuda.is_available() directly")

    def test_importing_model_arch_never_touches_torch_cuda(self) -> None:
        """BLOCKER #1: importing model_arch in a fresh process must NEVER call torch.cuda.*."""
        arch_src_path = os.path.join(_ML_SERVICE_DIR, "model_arch.py")
        with open(arch_src_path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=arch_src_path)

        # AST check: top-level _DEFAULT_CONFIG assignment must be a static dict literal
        default_cfg_assigns = [
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_DEFAULT_CONFIG" for t in node.targets)
        ]
        self.assertEqual(len(default_cfg_assigns), 1)
        self.assertIsInstance(
            default_cfg_assigns[0].value,
            ast.Dict,
            "_DEFAULT_CONFIG in model_arch.py must be a pure static dict literal",
        )

        # Fresh subprocess check: poison torch.cuda.is_available and mem_get_info before import
        script = (
            "import sys, torch\n"
            f"sys.path.insert(0, {_ML_SERVICE_DIR!r})\n"
            "def _boom(*a, **kw):\n"
            "    raise AssertionError('torch.cuda touched during model_arch import!')\n"
            "torch.cuda.is_available = _boom\n"
            "torch.cuda.mem_get_info = _boom\n"
            "import model_arch\n"
            "expected = {\n"
            "    'input_dim': 17, 'hidden_dim': 128, 'num_layers': 3,\n"
            "    'output_len': 7, 'output_dim': 12, 'dropout': 0.3,\n"
            "    'seq_len': 30, 'bidirectional': True,\n"
            "}\n"
            "assert model_arch._DEFAULT_CONFIG == expected, model_arch._DEFAULT_CONFIG\n"
            "assert callable(model_arch.get_dynamic_model_config)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_resolve_runtime_device_prefer_cpu_never_touches_cuda(self) -> None:
        """PREFER_DEVICE=cpu resolves to CPU without calling torch.cuda.*."""
        with tempfile.TemporaryDirectory() as lease_dir:
            mgr = GpuSlotManager(lease_dir=lease_dir, prefer_device="cpu")
            with mock.patch.dict(os.environ, {"ML_SERVICE_ROLE": "active"}, clear=False), \
                 mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA touched!")):
                dev = self.model_mod.resolve_runtime_device(
                    background=False,
                    model_config=_TINY_CONFIG,
                    manager=mgr,
                )
            self.assertEqual(dev, torch.device("cpu"))
            self.assertEqual(mgr.status_dict()["device"], "cpu")
            self.assertEqual(mgr.status_dict()["fallback_reason"], "prefer_device_cpu")

    def test_resolve_runtime_device_workload_routing(self) -> None:
        """Background role requests workload='ml_bg'; active role requests 'ml_active'."""
        spy_bg = _SpyGpuManager(device="cuda", slot_name="ml_bg_slot_0.lock")
        with mock.patch.dict(os.environ, {"ML_SERVICE_ROLE": "background"}, clear=False):
            dev_bg = self.model_mod.resolve_runtime_device(
                background=True,
                model_config=_TINY_CONFIG,
                manager=spy_bg,
            )
        self.assertEqual(dev_bg.type, "cuda")
        self.assertEqual(spy_bg.acquire_calls[0][0], "ml_bg")
        self.assertGreaterEqual(spy_bg.acquire_calls[0][1], 600)

        spy_active = _SpyGpuManager(device="cpu")
        with mock.patch.dict(os.environ, {"ML_SERVICE_ROLE": "active"}, clear=False):
            dev_active = self.model_mod.resolve_runtime_device(
                background=True,
                model_config=_TINY_CONFIG,
                manager=spy_active,
            )
        self.assertEqual(dev_active.type, "cpu")
        self.assertEqual(spy_active.acquire_calls[0][0], "ml_active")

    def test_global_model_remains_strictly_on_cpu(self) -> None:
        """GLOBAL_MODEL must stay on CPU and unmutated when cloning or fine-tuning."""
        before_weights = {
            k: v.detach().cpu().clone()
            for k, v in self.model_mod.GLOBAL_MODEL.state_dict().items()
        }

        cloned_default = self.model_mod._clone_global_model()
        self.assertTrue(_all_params_on_cpu(cloned_default))
        self.assertIsNot(cloned_default, self.model_mod.GLOBAL_MODEL)

        arr = np.random.default_rng(0).normal(0, 0.5, size=(30, 17)).astype(np.float32)
        ft = self.model_mod.fine_tune_on_recent_data(
            arr_scaled=arr,
            seq_len=_TINY_CONFIG["seq_len"],
            pred_len=_TINY_CONFIG["output_len"],
            epochs=2,
            background=False,
            device=torch.device("cpu"),
        )
        self.assertTrue(_all_params_on_cpu(self.model_mod.GLOBAL_MODEL))
        self.assertTrue(_all_params_on_cpu(ft))
        self.assertTrue(_all_params_finite(ft))

        for k, prev in before_weights.items():
            self.assertTrue(
                torch.equal(self.model_mod.GLOBAL_MODEL.state_dict()[k], prev),
                f"GLOBAL_MODEL parameter '{k}' was mutated during fine-tuning",
            )

    def test_fine_tune_cuda_amp_bf16_disables_grad_scaler_and_syncs(self) -> None:
        """On CUDA, BF16 uses autocast(bfloat16) with GradScaler(enabled=False) and calls synchronize."""
        arr = np.random.default_rng(2).normal(0, 0.5, size=(30, 17)).astype(np.float32)
        scaler_enabled_flags: list[bool] = []
        autocast_dtypes: list = []

        orig_tensor_to = torch.Tensor.to
        orig_module_to = torch.nn.Module.to
        orig_grad_scaler = torch.amp.GradScaler

        def _redirect_tensor_to(t_self, *args, **kwargs):
            dev = args[0] if args else kwargs.get("device")
            if isinstance(dev, torch.device) and dev.type == "cuda":
                return orig_tensor_to(t_self, torch.device("cpu"))
            return orig_tensor_to(t_self, *args, **kwargs)

        def _redirect_module_to(m_self, *args, **kwargs):
            dev = args[0] if args else kwargs.get("device")
            if isinstance(dev, str):
                dev_type = torch.device(dev).type
            elif isinstance(dev, torch.device):
                dev_type = dev.type
            else:
                dev_type = None
            if dev_type == "cpu":
                cleanup_order.append("to_cpu")
            if dev_type == "cuda":
                return orig_module_to(m_self, torch.device("cpu"))
            return orig_module_to(m_self, *args, **kwargs)

        def _spy_grad_scaler(device_type, enabled=True, **kwargs):
            scaler_enabled_flags.append(bool(enabled))
            return orig_grad_scaler(device_type, enabled=False, **kwargs)

        def _spy_autocast(device_type, enabled=True, dtype=None, **kwargs):
            autocast_dtypes.append((device_type, enabled, dtype))
            return mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)

        cleanup_order: list[str] = []

        def _spy_sync():
            cleanup_order.append("sync")

        for expected_dtype, expected_scaler_enabled in (
            (torch.bfloat16, False),
            (torch.float16, True),
        ):
            scaler_enabled_flags.clear()
            autocast_dtypes.clear()
            cleanup_order.clear()
            with mock.patch.object(self.model_mod.gpu_scheduler, "select_torch_cuda_dtype", return_value=expected_dtype), \
                 mock.patch.object(torch.amp, "GradScaler", side_effect=_spy_grad_scaler), \
                 mock.patch.object(torch.amp, "autocast", side_effect=_spy_autocast), \
                 mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
                 mock.patch.object(torch.cuda, "synchronize", side_effect=_spy_sync) as mock_sync, \
                 mock.patch.object(torch.Tensor, "to", _redirect_tensor_to), \
                 mock.patch.object(torch.nn.Module, "to", _redirect_module_to):
                ft = self.model_mod.fine_tune_on_recent_data(
                    arr_scaled=arr,
                    seq_len=_TINY_CONFIG["seq_len"],
                    pred_len=_TINY_CONFIG["output_len"],
                    epochs=1,
                    background=False,
                    device=torch.device("cuda"),
                )
            self.assertEqual(scaler_enabled_flags, [expected_scaler_enabled])
            self.assertTrue(any(d == ("cuda", True, expected_dtype) for d in autocast_dtypes))
            mock_sync.assert_called_once()
            self.assertEqual(
                cleanup_order,
                ["sync", "to_cpu"],
                f"Expected torch.cuda.synchronize() BEFORE .to('cpu') in fine-tune cleanup, got {cleanup_order}",
            )
            self.assertTrue(_all_params_on_cpu(ft))
            self.assertTrue(_all_params_on_cpu(self.model_mod.GLOBAL_MODEL))

    def test_inference_cuda_syncs_before_to_cpu_and_cleans_up_on_exception(self) -> None:
        """MAJOR #12: _run_inference_on_device calls synchronize() BEFORE .to('cpu') in finally."""
        ft_model = _make_tiny_model()
        seq = np.random.default_rng(3).normal(0, 0.5, size=(_TINY_CONFIG["seq_len"], 17)).astype(np.float32)
        orig_tensor_to = torch.Tensor.to
        orig_module_to = torch.nn.Module.to

        for raise_error in (False, True):
            cleanup_order: list[str] = []

            def _redirect_tensor_to(t_self, *args, **kwargs):
                dev = args[0] if args else kwargs.get("device")
                if isinstance(dev, torch.device) and dev.type == "cuda":
                    return orig_tensor_to(t_self, torch.device("cpu"))
                return orig_tensor_to(t_self, *args, **kwargs)

            def _redirect_module_to(m_self, *args, **kwargs):
                dev = args[0] if args else kwargs.get("device")
                dev_type = torch.device(dev).type if isinstance(dev, (str, torch.device)) else None
                if dev_type == "cpu":
                    cleanup_order.append("to_cpu")
                if dev_type == "cuda":
                    return orig_module_to(m_self, torch.device("cpu"))
                return orig_module_to(m_self, *args, **kwargs)

            def _spy_sync():
                cleanup_order.append("sync")

            forward_patch = (
                mock.patch.object(ft_model, "forward", side_effect=ValueError("non-oom failure"))
                if raise_error
                else mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)
            )
            with mock.patch.object(self.model_mod.gpu_scheduler, "select_torch_cuda_dtype", return_value=torch.bfloat16), \
                 mock.patch.object(torch.amp, "autocast", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)), \
                 mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
                 mock.patch.object(torch.cuda, "synchronize", side_effect=_spy_sync), \
                 mock.patch.object(torch.Tensor, "to", _redirect_tensor_to), \
                 mock.patch.object(torch.nn.Module, "to", _redirect_module_to), \
                 forward_patch:
                if raise_error:
                    with self.assertRaises(ValueError):
                        self.model_mod._run_inference_on_device(ft_model, seq, torch.device("cuda"))
                else:
                    preds = self.model_mod._run_inference_on_device(ft_model, seq, torch.device("cuda"))
                    self.assertEqual(preds.shape, (_TINY_CONFIG["output_len"], 12))

            self.assertEqual(
                cleanup_order,
                ["sync", "to_cpu"],
                f"Expected synchronize() BEFORE .to('cpu') (raise_error={raise_error}), got {cleanup_order}",
            )

    def test_fine_tune_cuda_oom_retries_on_cpu_outside_traceback(self) -> None:
        """Simulated CUDA OOM in fine_tune_on_recent_data cleans up outside traceback and retries on CPU."""
        arr = np.random.default_rng(1).normal(0, 0.5, size=(30, 17)).astype(np.float32)
        spy_mgr = _SpyGpuManager(device="cuda", slot_name="ml_bg_slot_0.lock")
        devices_attempted: list[str] = []

        orig_runner = self.model_mod._run_fine_tune_on_device

        def _oom_on_cuda(*args, **kwargs):
            run_dev = kwargs.get("run_device")
            if run_dev is None:
                run_dev = args[-1]
            devices_attempted.append(run_dev.type)
            if run_dev.type == "cuda":
                raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM in fine-tuning")
            return orig_runner(*args, **kwargs)

        with mock.patch.object(self.model_mod, "_run_fine_tune_on_device", side_effect=_oom_on_cuda), \
             mock.patch.object(gc, "collect", wraps=gc.collect) as mock_gc:
            ft_model = self.model_mod.fine_tune_on_recent_data(
                arr_scaled=arr,
                seq_len=_TINY_CONFIG["seq_len"],
                pred_len=_TINY_CONFIG["output_len"],
                epochs=2,
                background=False,
                device=torch.device("cuda"),
                manager=spy_mgr,
            )

        self.assertEqual(devices_attempted, ["cuda", "cpu"])
        self.assertEqual(len(spy_mgr.oom_calls), 1)
        reason, exc_info_at_fallback = spy_mgr.oom_calls[0]
        self.assertEqual(reason, "cuda_oom")
        self.assertEqual(
            exc_info_at_fallback,
            (None, None, None),
            "mark_oom_fallback MUST be called outside the `except` block so traceback frames are cleared",
        )
        self.assertTrue(spy_mgr.oom_poisoned)
        self.assertGreaterEqual(mock_gc.call_count, 1)
        self.assertIsInstance(ft_model, WeatherLSTM)
        self.assertTrue(_all_params_on_cpu(ft_model))
        self.assertTrue(_all_params_finite(ft_model))
        self.assertTrue(_all_params_on_cpu(self.model_mod.GLOBAL_MODEL))

    def test_make_predictions_inference_oom_retries_on_cpu_and_completes_ml_lock(self) -> None:
        """Inference CUDA OOM after fine-tuning retries locally on CPU and still marks ml_lock completed."""
        spy_mgr = _SpyGpuManager(device="cuda", slot_name="ml_bg_slot_0.lock")
        df_hist = _make_dummy_weather_df(days=40)
        df_forecast = _make_dummy_forecast_df(pred_len=_TINY_CONFIG["output_len"])
        release_statuses: list[str] = []
        infer_devices: list[str] = []

        orig_infer = self.model_mod._run_inference_on_device

        def _oom_first_cuda_infer(ft_model, seq_array, run_device):
            infer_devices.append(run_device.type)
            if run_device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM during inference")
            return orig_infer(ft_model, seq_array, run_device)

        def _fake_fine_tune(*args, **kwargs):
            # Return a fresh CPU fine-tuned model (simulating fine-tuning completed and cached)
            return _make_tiny_model()

        def _record_release(ck, status="completed", pod_id=None):
            release_statuses.append(status)

        with tempfile.TemporaryDirectory() as tmpdir:
            ft_dir = os.path.join(tmpdir, "finetuned")
            os.makedirs(ft_dir, exist_ok=True)
            data_prefix = os.path.join(tmpdir, "data_10.0_20.0.csv")

            with mock.patch.object(self.model_mod, "FINETUNED_DIR", ft_dir), \
                 mock.patch.object(self.model_mod, "get_data_path", return_value=data_prefix), \
                 mock.patch.object(self.model_mod, "_is_known_city", return_value=True), \
                 mock.patch.object(self.model_mod, "scrape_last_30_days_daily_data", return_value=df_hist), \
                 mock.patch.object(self.model_mod, "fetch_daily_forecast", return_value=df_forecast.copy()), \
                 mock.patch.object(self.model_mod, "trigger_ai_insights") as mock_trigger_ai, \
                 mock.patch.object(self.model_mod, "fine_tune_on_recent_data", side_effect=_fake_fine_tune), \
                 mock.patch.object(self.model_mod, "_run_inference_on_device", side_effect=_oom_first_cuda_infer), \
                 mock.patch.object(self.model_mod.gpu_scheduler, "get_default_manager", return_value=spy_mgr), \
                 mock.patch.object(self.model_mod.ml_lock, "try_claim_city", return_value=True), \
                 mock.patch.object(self.model_mod.ml_lock, "heartbeat_city"), \
                 mock.patch.object(self.model_mod.ml_lock, "release_city", side_effect=_record_release):
                result_df = self.model_mod.make_predictions(10.0, 20.0, background=True, force_refresh=True)

        self.assertEqual(infer_devices, ["cuda", "cpu"])
        self.assertEqual(len(spy_mgr.oom_calls), 1)
        self.assertEqual(spy_mgr.oom_calls[0][1], (None, None, None))
        self.assertEqual(
            release_statuses,
            ["completed"],
            f"ml_lock must be released ONLY as 'completed', never 'pending'; got {release_statuses}",
        )
        self.assertEqual(len(result_df), _TINY_CONFIG["output_len"])
        self.assertIn("ml_pred", result_df.columns)
        self.assertTrue(np.isfinite(result_df["ml_pred"].to_numpy(dtype=float)).all())
        mock_trigger_ai.assert_called_once()

    def test_make_predictions_lock_held_inference_oom_retries_on_cpu(self) -> None:
        """make_predictions(..., lock_held=True) retries inference on CPU without touching ml_lock."""
        spy_mgr = _SpyGpuManager(device="cuda", slot_name="ml_bg_slot_0.lock")
        df_hist = _make_dummy_weather_df(days=40)
        df_forecast = _make_dummy_forecast_df(pred_len=_TINY_CONFIG["output_len"])
        infer_devices: list[str] = []
        orig_infer = self.model_mod._run_inference_on_device

        def _oom_first_cuda_infer(ft_model, seq_array, run_device):
            infer_devices.append(run_device.type)
            if run_device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM under lock_held=True")
            return orig_infer(ft_model, seq_array, run_device)

        with tempfile.TemporaryDirectory() as tmpdir:
            ft_dir = os.path.join(tmpdir, "finetuned")
            os.makedirs(ft_dir, exist_ok=True)
            data_prefix = os.path.join(tmpdir, "data_11.0_21.0.csv")

            with mock.patch.object(self.model_mod, "FINETUNED_DIR", ft_dir), \
                 mock.patch.object(self.model_mod, "get_data_path", return_value=data_prefix), \
                 mock.patch.object(self.model_mod, "_is_known_city", return_value=True), \
                 mock.patch.object(self.model_mod, "scrape_last_30_days_daily_data", return_value=df_hist), \
                 mock.patch.object(self.model_mod, "fetch_daily_forecast", return_value=df_forecast.copy()), \
                 mock.patch.object(self.model_mod, "trigger_ai_insights"), \
                 mock.patch.object(self.model_mod, "fine_tune_on_recent_data", return_value=_make_tiny_model()), \
                 mock.patch.object(self.model_mod, "_run_inference_on_device", side_effect=_oom_first_cuda_infer), \
                 mock.patch.object(self.model_mod.gpu_scheduler, "get_default_manager", return_value=spy_mgr), \
                 mock.patch.object(self.model_mod.ml_lock, "try_claim_city", side_effect=AssertionError("Should not claim when lock_held=True")), \
                 mock.patch.object(self.model_mod.ml_lock, "heartbeat_city"), \
                 mock.patch.object(self.model_mod.ml_lock, "release_city", side_effect=AssertionError("Should not release when lock_held=True")):
                result_df = self.model_mod.make_predictions(
                    11.0, 21.0, background=True, force_refresh=True, lock_held=True
                )

        self.assertEqual(infer_devices, ["cuda", "cpu"])
        self.assertEqual(len(spy_mgr.oom_calls), 1)
        self.assertEqual(spy_mgr.oom_calls[0][0], "cuda_oom")
        self.assertTrue(spy_mgr.oom_poisoned)
        self.assertEqual(len(result_df), _TINY_CONFIG["output_len"])

    def test_make_predictions_inference_oom_marks_fallback_even_if_to_cpu_throws(self) -> None:
        """MAJOR #8: mark_oom_fallback('cuda_oom') STILL runs if ft_model.to('cpu') raises."""
        spy_mgr = _SpyGpuManager(device="cuda", slot_name="ml_bg_slot_0.lock")
        df_hist = _make_dummy_weather_df(days=40)
        df_forecast = _make_dummy_forecast_df(pred_len=_TINY_CONFIG["output_len"])

        broken_model = _make_tiny_model()

        def _failing_to(*args, **kwargs):
            raise RuntimeError("Simulated device-to-host transfer error")

        with tempfile.TemporaryDirectory() as tmpdir:
            ft_dir = os.path.join(tmpdir, "finetuned")
            os.makedirs(ft_dir, exist_ok=True)
            data_prefix = os.path.join(tmpdir, "data_12.0_22.0.csv")

            with mock.patch.object(self.model_mod, "FINETUNED_DIR", ft_dir), \
                 mock.patch.object(self.model_mod, "get_data_path", return_value=data_prefix), \
                 mock.patch.object(self.model_mod, "_is_known_city", return_value=True), \
                 mock.patch.object(self.model_mod, "scrape_last_30_days_daily_data", return_value=df_hist), \
                 mock.patch.object(self.model_mod, "fetch_daily_forecast", return_value=df_forecast.copy()), \
                 mock.patch.object(self.model_mod, "trigger_ai_insights"), \
                 mock.patch.object(self.model_mod, "fine_tune_on_recent_data", return_value=broken_model), \
                 mock.patch.object(self.model_mod, "_run_inference_on_device", side_effect=torch.cuda.OutOfMemoryError("CUDA OOM")), \
                 mock.patch.object(broken_model, "to", side_effect=_failing_to), \
                 mock.patch.object(self.model_mod.gpu_scheduler, "get_default_manager", return_value=spy_mgr), \
                 mock.patch.object(self.model_mod.ml_lock, "try_claim_city", return_value=True), \
                 mock.patch.object(self.model_mod.ml_lock, "heartbeat_city"), \
                 mock.patch.object(self.model_mod.ml_lock, "release_city"):
                with self.assertRaises(RuntimeError):
                    self.model_mod.make_predictions(12.0, 22.0, background=True, force_refresh=True)

        self.assertEqual(len(spy_mgr.oom_calls), 1)
        self.assertEqual(spy_mgr.oom_calls[0][0], "cuda_oom")
        self.assertTrue(spy_mgr.oom_poisoned)
        self.assertIsNone(spy_mgr.slot_name)


class TestTrainCityGpuIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import train_city as tc

        cls.tc = tc

    def _setup_temp_retrain_env(self, tmpdir: str):
        pretrained_dir = os.path.join(tmpdir, "pretrained")
        model_dir = os.path.join(tmpdir, "models")
        os.makedirs(pretrained_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        cfg_path = os.path.join(pretrained_dir, "model_config.json")
        scaler_path = os.path.join(pretrained_dir, "scaler_params.json")
        model_path = os.path.join(pretrained_dir, "global_weather_model.pth")
        cities_path = os.path.join(pretrained_dir, "training_cities.json")

        with open(cfg_path, "w", encoding="utf-8") as fh:
            json.dump(_TINY_CONFIG, fh)
        with open(scaler_path, "w", encoding="utf-8") as fh:
            json.dump(_DUMMY_SCALER, fh)
        torch.save(_make_tiny_model().state_dict(), model_path)
        with open(cities_path, "w", encoding="utf-8") as fh:
            json.dump([], fh)

        def _resolve(filename: str) -> str:
            return os.path.join(pretrained_dir, filename)

        return pretrained_dir, model_dir, model_path, cities_path, _resolve

    def test_train_city_prefer_device_cpu_never_touches_cuda(self) -> None:
        """train_city honors PREFER_DEVICE=cpu, stays on CPU, never initializes CUDA, and releases slot."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pretrained_dir, model_dir, model_path, cities_path, resolve_fn = self._setup_temp_retrain_env(tmpdir)
            lease_dir = os.path.join(tmpdir, "leases")
            os.makedirs(lease_dir, exist_ok=True)
            probe_spy = mock.MagicMock(side_effect=AssertionError("NVML probe should not run for PREFER_DEVICE=cpu"))
            mgr = GpuSlotManager(lease_dir=lease_dir, prefer_device="cpu", probe_fn=probe_spy)
            df = _make_dummy_weather_df(days=50)

            with mock.patch.object(self.tc, "PRETRAINED_DIR", pretrained_dir), \
                 mock.patch.object(self.tc, "MODEL_DIR", model_dir), \
                 mock.patch.object(self.tc, "MODEL_PATH", model_path), \
                 mock.patch.object(self.tc, "CITIES_INDEX_PATH", cities_path), \
                 mock.patch.object(self.tc, "NEW_CITY_EPOCHS", 1), \
                 mock.patch.object(self.tc, "resolve_pretrained_file", side_effect=resolve_fn), \
                 mock.patch.object(self.tc, "fetch_city_data", return_value=df), \
                 mock.patch.object(self.tc.gpu_scheduler, "get_default_manager", return_value=mgr), \
                 mock.patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CUDA initialized!")), \
                 mock.patch.object(torch.cuda, "synchronize", side_effect=AssertionError("CUDA sync called on CPU!")), \
                 mock.patch.object(torch.amp, "GradScaler", side_effect=AssertionError("GradScaler called on CPU!")):
                self.tc.retrain_for_new_city(12.34, 56.78)

            probe_spy.assert_not_called()
            self.assertEqual(mgr.status_dict()["device"], "cpu")
            self.assertEqual(mgr.status_dict()["fallback_reason"], "prefer_device_cpu")
            self.assertTrue(os.path.exists(model_path))
            with open(cities_path, "r", encoding="utf-8") as fh:
                cities = json.load(fh)
            self.assertEqual(len(cities), 1)

    def test_train_city_moves_batches_to_device_on_cuda(self) -> None:
        """train_city acquires 'ml_retrain' slot and calls .to(device) on train & val batches."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pretrained_dir, model_dir, model_path, cities_path, resolve_fn = self._setup_temp_retrain_env(tmpdir)
            spy_mgr = _SpyGpuManager(device="cuda", slot_name="idle_slot_0.lock")
            df = _make_dummy_weather_df(days=50)

            moved_tensor_devices: list[str] = []
            orig_tensor_to = torch.Tensor.to

            def _tracking_tensor_to(tensor_self, *args, **kwargs):
                dev = args[0] if args else kwargs.get("device")
                if isinstance(dev, torch.device) and dev.type == "cuda":
                    moved_tensor_devices.append(dev.type)
                    # Redirect to CPU so test runs cleanly without requiring GPU allocation
                    return orig_tensor_to(tensor_self, torch.device("cpu"))
                return orig_tensor_to(tensor_self, *args, **kwargs)

            orig_module_to = torch.nn.Module.to

            def _tracking_module_to(mod_self, *args, **kwargs):
                dev = args[0] if args else kwargs.get("device")
                if isinstance(dev, torch.device) and dev.type == "cuda":
                    return orig_module_to(mod_self, torch.device("cpu"))
                return orig_module_to(mod_self, *args, **kwargs)

            # Disable AMP autocast/scaler side effects when redirecting CUDA -> CPU in this unit test
            with mock.patch.object(self.tc, "PRETRAINED_DIR", pretrained_dir), \
                 mock.patch.object(self.tc, "MODEL_DIR", model_dir), \
                 mock.patch.object(self.tc, "MODEL_PATH", model_path), \
                 mock.patch.object(self.tc, "CITIES_INDEX_PATH", cities_path), \
                 mock.patch.object(self.tc, "NEW_CITY_EPOCHS", 1), \
                 mock.patch.object(self.tc, "resolve_pretrained_file", side_effect=resolve_fn), \
                 mock.patch.object(self.tc, "fetch_city_data", return_value=df), \
                 mock.patch.object(self.tc.gpu_scheduler, "get_default_manager", return_value=spy_mgr), \
                 mock.patch.object(self.tc.gpu_scheduler, "select_torch_cuda_dtype", return_value=torch.bfloat16), \
                 mock.patch.object(torch.amp, "autocast", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)), \
                 mock.patch.object(torch.cuda, "synchronize"), \
                 mock.patch.object(torch.Tensor, "to", _tracking_tensor_to), \
                 mock.patch.object(torch.nn.Module, "to", _tracking_module_to):
                self.tc.retrain_for_new_city(12.34, 56.78)

            self.assertEqual(spy_mgr.acquire_calls[0][0], "ml_retrain")
            # At least 2 train tensors (bx, by) + 2 val tensors (bx, by) moved to CUDA
            self.assertGreaterEqual(
                len(moved_tensor_devices),
                4,
                f"Expected train and val batches (bx, by) moved to device; saw {len(moved_tensor_devices)}",
            )
            self.assertGreaterEqual(spy_mgr.release_calls, 1)

    def test_train_city_cuda_oom_retries_on_cpu_and_releases_slot(self) -> None:
        """train_city retries once on CPU after CUDA OOM outside traceback and releases slot."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pretrained_dir, model_dir, model_path, cities_path, resolve_fn = self._setup_temp_retrain_env(tmpdir)
            spy_mgr = _SpyGpuManager(device="cuda", slot_name="idle_slot_0.lock")
            df = _make_dummy_weather_df(days=50)
            devices_attempted: list[str] = []

            orig_loop = self.tc._run_retrain_loop

            def _oom_on_cuda(*args, **kwargs):
                dev = kwargs.get("device")
                devices_attempted.append(dev.type)
                if dev.type == "cuda":
                    raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM in train_city")
                return orig_loop(*args, **kwargs)

            with mock.patch.object(self.tc, "PRETRAINED_DIR", pretrained_dir), \
                 mock.patch.object(self.tc, "MODEL_DIR", model_dir), \
                 mock.patch.object(self.tc, "MODEL_PATH", model_path), \
                 mock.patch.object(self.tc, "CITIES_INDEX_PATH", cities_path), \
                 mock.patch.object(self.tc, "NEW_CITY_EPOCHS", 1), \
                 mock.patch.object(self.tc, "resolve_pretrained_file", side_effect=resolve_fn), \
                 mock.patch.object(self.tc, "fetch_city_data", return_value=df), \
                 mock.patch.object(self.tc, "_run_retrain_loop", side_effect=_oom_on_cuda), \
                 mock.patch.object(self.tc.gpu_scheduler, "get_default_manager", return_value=spy_mgr):
                self.tc.retrain_for_new_city(12.34, 56.78)

            self.assertEqual(devices_attempted, ["cuda", "cpu"])
            self.assertEqual(len(spy_mgr.oom_calls), 1)
            self.assertEqual(spy_mgr.oom_calls[0][0], "cuda_oom")
            self.assertEqual(spy_mgr.oom_calls[0][1], (None, None, None))
            self.assertGreaterEqual(spy_mgr.release_calls, 1)
            self.assertTrue(os.path.exists(model_path))

    def test_train_city_releases_slot_on_system_exit(self) -> None:
        """train_city MUST call manager.release_slot() in finally even on sys.exit(1)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pretrained_dir, model_dir, model_path, cities_path, resolve_fn = self._setup_temp_retrain_env(tmpdir)
            spy_mgr = _SpyGpuManager(device="cuda", slot_name="idle_slot_0.lock")
            df = _make_dummy_weather_df(days=50)

            def _raise_sys_exit(*args, **kwargs):
                sys.exit(1)

            with mock.patch.object(self.tc, "PRETRAINED_DIR", pretrained_dir), \
                 mock.patch.object(self.tc, "MODEL_DIR", model_dir), \
                 mock.patch.object(self.tc, "MODEL_PATH", model_path), \
                 mock.patch.object(self.tc, "CITIES_INDEX_PATH", cities_path), \
                 mock.patch.object(self.tc, "NEW_CITY_EPOCHS", 1), \
                 mock.patch.object(self.tc, "resolve_pretrained_file", side_effect=resolve_fn), \
                 mock.patch.object(self.tc, "fetch_city_data", return_value=df), \
                 mock.patch.object(self.tc, "_run_retrain_loop", side_effect=_raise_sys_exit), \
                 mock.patch.object(self.tc.gpu_scheduler, "get_default_manager", return_value=spy_mgr):
                with self.assertRaises(SystemExit) as ctx:
                    self.tc.retrain_for_new_city(12.34, 56.78)
                self.assertEqual(ctx.exception.code, 1)

            self.assertEqual(
                spy_mgr.release_calls,
                1,
                "manager.release_slot() MUST be called in finally when sys.exit(1) occurs",
            )

    def test_train_city_admitted_by_real_gpu_slot_manager_and_syncs_before_to_cpu(self) -> None:
        """Real GpuSlotManager with PREFER_DEVICE=cuda admits workload='ml_retrain' and releases cleanly."""
        self.assertFalse(
            hasattr(self.tc, "_is_cuda_oom_error"),
            "train_city.py must delegate CUDA OOM detection to gpu_scheduler.is_cuda_oom_error",
        )
        tc_src_path = os.path.join(_ML_SERVICE_DIR, "train_city.py")
        with open(tc_src_path, "r", encoding="utf-8") as fh:
            tc_src = fh.read()
        self.assertNotIn("(CPU, runs in container)", tc_src)
        self.assertIn("(runs in container with dynamic GPU/CPU fallback)", tc_src)

        with tempfile.TemporaryDirectory() as tmpdir:
            pretrained_dir, model_dir, model_path, cities_path, resolve_fn = self._setup_temp_retrain_env(tmpdir)
            lease_dir = os.path.join(tmpdir, "leases")
            os.makedirs(lease_dir, exist_ok=True)
            df = _make_dummy_weather_df(days=50)

            def _healthy_probe(device_index: int = 0, samples: int = 3, sample_interval_sec: float = 0.25):
                return NvmlGpuSnapshot(
                    available=True,
                    device_index=device_index,
                    name="Mock RTX 4060",
                    total_mb=8192,
                    used_mb=512,
                    free_mb=7680,
                    util_pct=12.0,
                )

            real_mgr = GpuSlotManager(
                lease_dir=lease_dir,
                prefer_device="cuda",
                pod_id="ml-retrain-test",
                probe_fn=_healthy_probe,
            )
            decisions: list[DeviceDecision] = []
            orig_acquire = real_mgr.acquire_persistent_slot

            def _spy_acquire(*args, **kwargs):
                dec = orig_acquire(*args, **kwargs)
                decisions.append(dec)
                return dec

            cleanup_order: list[str] = []
            orig_tensor_to = torch.Tensor.to
            orig_module_to = torch.nn.Module.to

            def _redirect_tensor_to(t_self, *args, **kwargs):
                dev = args[0] if args else kwargs.get("device")
                if isinstance(dev, torch.device) and dev.type == "cuda":
                    return orig_tensor_to(t_self, torch.device("cpu"))
                return orig_tensor_to(t_self, *args, **kwargs)

            def _redirect_module_to(m_self, *args, **kwargs):
                dev = args[0] if args else kwargs.get("device")
                dev_type = torch.device(dev).type if isinstance(dev, (str, torch.device)) else None
                if dev_type == "cpu":
                    cleanup_order.append("to_cpu")
                if dev_type == "cuda":
                    return orig_module_to(m_self, torch.device("cpu"))
                return orig_module_to(m_self, *args, **kwargs)

            def _spy_sync():
                cleanup_order.append("sync")

            with mock.patch.object(real_mgr, "acquire_persistent_slot", side_effect=_spy_acquire), \
                 mock.patch.object(self.tc, "PRETRAINED_DIR", pretrained_dir), \
                 mock.patch.object(self.tc, "MODEL_DIR", model_dir), \
                 mock.patch.object(self.tc, "MODEL_PATH", model_path), \
                 mock.patch.object(self.tc, "CITIES_INDEX_PATH", cities_path), \
                 mock.patch.object(self.tc, "NEW_CITY_EPOCHS", 1), \
                 mock.patch.object(self.tc, "resolve_pretrained_file", side_effect=resolve_fn), \
                 mock.patch.object(self.tc, "fetch_city_data", return_value=df), \
                 mock.patch.object(self.tc.gpu_scheduler, "get_default_manager", return_value=real_mgr), \
                 mock.patch.object(self.tc.gpu_scheduler, "select_torch_cuda_dtype", return_value=torch.bfloat16), \
                 mock.patch.object(torch.amp, "autocast", return_value=mock.MagicMock(__enter__=lambda s: None, __exit__=lambda s, *a: None)), \
                 mock.patch.object(torch.cuda, "is_initialized", return_value=True), \
                 mock.patch.object(torch.cuda, "synchronize", side_effect=_spy_sync), \
                 mock.patch.object(torch.Tensor, "to", _redirect_tensor_to), \
                 mock.patch.object(torch.nn.Module, "to", _redirect_module_to):
                self.tc.retrain_for_new_city(12.34, 56.78)

            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0].device, "cuda", f"Expected real GpuSlotManager to admit ml_retrain, got {decisions[0]}")
            self.assertEqual(decisions[0].reason, "slot_acquired")
            self.assertEqual(decisions[0].slot_name, "ml_active_slot_0.lock")
            # Slot released in finally after retrain completes
            self.assertIsNone(real_mgr.status_dict()["gpu_slot"])
            # synchronize() called BEFORE .to('cpu') in _run_retrain_loop
            self.assertGreaterEqual(len(cleanup_order), 2)
            self.assertEqual(cleanup_order[:2], ["sync", "to_cpu"])


class TestAppHealthGpuObservability(unittest.TestCase):
    def test_health_and_ready_return_gpu_status_without_touching_cuda(self) -> None:
        """GET /health and /ready return 'gpu' status dict with expected keys."""
        ml_dir_str = str(_ML_SERVICE_DIR)
        if sys.path[0] != ml_dir_str:
            sys.path.insert(0, ml_dir_str)
        sys.modules.pop("app", None)
        import app as app_mod
        import model as ml_model

        spy_mgr = _SpyGpuManager(device="cpu")
        expected_keys = {
            "device",
            "prefer_device",
            "gpu_slot",
            "reserved_mb",
            "usable_vram_mb",
            "fallback_reason",
            "oom_poisoned",
        }

        with mock.patch.object(ml_model.gpu_scheduler, "get_default_manager", return_value=spy_mgr), \
             mock.patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA touched!")):
            health_payload = asyncio.run(app_mod.health_check())
            ready_resp = asyncio.run(app_mod.readiness_check())

        self.assertIn("gpu", health_payload)
        self.assertTrue(expected_keys.issubset(health_payload["gpu"].keys()))
        self.assertEqual(health_payload["gpu"]["device"], "cpu")
        self.assertFalse(health_payload["gpu"]["oom_poisoned"])

        ready_payload = json.loads(ready_resp.body.decode("utf-8"))
        self.assertIn("gpu", ready_payload)
        self.assertTrue(expected_keys.issubset(ready_payload["gpu"].keys()))


class TestOpenMeteoFallbackContracts(unittest.TestCase):
    def test_train_city_fetch_city_data_falls_back_to_forecast_api(self) -> None:
        import train_city as tc

        mock_resp_500 = mock.Mock(status_code=500)
        mock_resp_200 = mock.Mock(
            status_code=200,
            json=mock.Mock(
                return_value={
                    "daily": {
                        "time": ["2025-01-01"],
                        "temperature_2m_mean": [15.0],
                        "temperature_2m_max": [20.0],
                        "temperature_2m_min": [10.0],
                        "relative_humidity_2m_mean": [50.0],
                        "precipitation_sum": [0.0],
                        "wind_speed_10m_max": [10.0],
                        "shortwave_radiation_sum": [150.0],
                        "dew_point_2m_mean": [5.0],
                        "snowfall_sum": [0.0],
                        "wind_gusts_10m_max": [18.0],
                        "soil_temperature_0_to_7cm_mean": [12.0],
                        "soil_moisture_0_to_7cm_mean": [0.25],
                    }
                }
            ),
            raise_for_status=mock.Mock(),
        )
        with mock.patch.object(tc.requests, "get", side_effect=[mock_resp_500, mock_resp_200]) as get_mock:
            df = tc.fetch_city_data(12.34, 56.78, days=5)
        self.assertEqual(len(df), 1)
        self.assertEqual(get_mock.call_count, 2)
        self.assertEqual(get_mock.call_args_list[0].args[0], tc.OPEN_METEO_ARCHIVE_URL)
        self.assertEqual(get_mock.call_args_list[1].args[0], tc.OPEN_METEO_FORECAST_URL)
        self.assertEqual(get_mock.call_args_list[1].kwargs["params"]["daily"], tc.OPEN_METEO_DAILY_PARAM)

    def test_scrape_data_imports_weather_http_retry_after_parser(self) -> None:
        import scrape_data as sd
        import weather_http as wh

        self.assertIs(sd._parse_retry_after, wh._parse_retry_after)
        self.assertEqual(sd.OPEN_METEO_ARCHIVE_URL, wh.OPEN_METEO_ARCHIVE_URL)
        self.assertEqual(sd.OPEN_METEO_DAILY_PARAM, wh.OPEN_METEO_DAILY_PARAM)


if __name__ == "__main__":
    unittest.main()
