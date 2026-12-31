"""TDD test suite for Track C: ai-service hybrid GPU/CPU integration & OOM fallback."""

from __future__ import annotations

import ast
import asyncio
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
import importlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import torch

_AI_SERVICE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_AI_SERVICE_DIR, ".."))
_SHARED_DIR = os.path.join(_REPO_ROOT, "shared")

for _p in (_AI_SERVICE_DIR, _SHARED_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gpu_scheduler


SAMPLE_ML_DATA = [
    {"ml_pred": 26.0, "temp_mean": 23.0},
    {"ml_pred": 27.0, "temp_mean": 24.0},
    {"ml_pred": 28.0, "temp_mean": 25.0},
]

LLM_GENERATED_INSIGHTS = {
    "summary": "Custom LLM summary for Tokyo with 27.0°C mean temperature.",
    "highlights": [
        "LLM highlight: temperatures run +3.0°C warmer than baseline.",
        "LLM highlight: sustained warm afternoons expected all week.",
    ],
    "recommendations": {
        "clothing": ["LLM clothing advice: breathable linen layers."],
        "activities": ["LLM activity advice: schedule runs before 9 AM."],
        "travel": ["LLM travel advice: carry cold water on commutes."],
        "custom_advice": ["LLM custom advice: pre-cool buildings before peak tariff."],
    },
}


def _fake_probe(
    *,
    available: bool = True,
    total_mb: int = 8192,
    used_mb: int = 512,
    free_mb: int | None = None,
    util_pct: float = 10.0,
    error: str | None = None,
):
    resolved_free = max(0, total_mb - used_mb) if free_mb is None else free_mb

    def _probe(device_index: int = 0, samples: int = 3, sample_interval_sec: float = 0.25):
        return gpu_scheduler.NvmlGpuSnapshot(
            available=available,
            device_index=device_index,
            name="Mock RTX 4060",
            total_mb=total_mb,
            used_mb=used_mb,
            free_mb=resolved_free,
            util_pct=util_pct,
            error=error,
        )

    return _probe


class _FakeTensor:
    """Device-tracking tensor stand-in that never initializes a real CUDA context."""

    def __init__(self, data, device: torch.device | str = "cpu"):
        self.data = data
        self.device = torch.device(device)

    @property
    def shape(self):
        if isinstance(self.data, list) and self.data and isinstance(self.data[0], list):
            return (len(self.data), len(self.data[0]))
        return (len(self.data),)

    def to(self, device):
        return _FakeTensor(self.data, device=torch.device(device))

    def __getitem__(self, idx):
        return self.data[idx]


class _FakeBatchEncoding(dict):
    """Minimal tokenizer output supporting .to(device) and dict unpacking."""

    def to(self, device):
        target = torch.device(device)
        return _FakeBatchEncoding(
            {k: v.to(target) if hasattr(v, "to") else v for k, v in self.items()}
        )


class _FakeTokenizer:
    eos_token_id = 151645

    def __init__(self, response_payload: dict | None = None):
        self.prompt_tokens = [10, 11, 12, 13]
        self.generated_tokens = [200, 201, 202]
        self.decoded_token_slices: list[list[int]] = []
        self.decode_kwargs: list[dict] = []
        self.response_json = json.dumps(response_payload or LLM_GENERATED_INSIGHTS)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<|im_start|>user\n" + messages[-1]["content"] + "\n<|im_start|>assistant\n"

    def __call__(self, text: str, return_tensors: str = "pt"):
        assert return_tensors == "pt"
        return _FakeBatchEncoding(
            {
                "input_ids": _FakeTensor([list(self.prompt_tokens)], device="cpu"),
                "attention_mask": _FakeTensor([[1] * len(self.prompt_tokens)], device="cpu"),
            }
        )

    def decode(self, token_ids, skip_special_tokens: bool = False):
        token_list = list(token_ids)
        self.decoded_token_slices.append(token_list)
        self.decode_kwargs.append({"skip_special_tokens": skip_special_tokens})
        if token_list == self.generated_tokens:
            return self.response_json
        return "UNEXPECTED_PROMPT_LEAK:" + json.dumps(token_list)


class _FakeCausalLM:
    """Fake CausalLM verifying device matching, dtype transitions, and traceback-free OOM recovery."""

    def __init__(
        self,
        dtype,
        *,
        oom_on_cuda_to: bool = False,
        fail_on_cpu_to: bool = False,
        oom_on_cuda_generate_count: int = 0,
        generated_tokens: list[int] | None = None,
    ):
        self.device = torch.device("cpu")
        self.dtype = dtype
        self.eval_called = False
        self.oom_on_cuda_to = oom_on_cuda_to
        self.fail_on_cpu_to = fail_on_cpu_to
        self.oom_on_cuda_generate_count = oom_on_cuda_generate_count
        self.generated_tokens = list(generated_tokens or [200, 201, 202])
        self.to_history: list[tuple[str, object, tuple]] = []
        self.to_raw_calls: list[tuple[object, object, tuple]] = []
        self.generate_calls: list[dict] = []

    def to(self, *args, **kwargs):
        device = kwargs.get("device")
        dtype = kwargs.get("dtype")
        for arg in args:
            if isinstance(arg, (torch.device, str)):
                device = arg
            elif isinstance(arg, torch.dtype):
                dtype = arg
        target_device = torch.device(device) if device is not None else self.device
        target_dtype = dtype if dtype is not None else self.dtype

        # Record sys.exc_info() at transition time to verify out-of-traceback recovery (D-8).
        self.to_history.append((target_device.type, target_dtype, sys.exc_info()))
        self.to_raw_calls.append(
            (torch.device(device).type if device is not None else None, dtype, sys.exc_info())
        )

        if target_device.type == "cuda" and self.oom_on_cuda_to:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory during model.to(cuda)")
        if device is not None and target_device.type == "cpu" and self.fail_on_cpu_to:
            raise RuntimeError("Simulated error during model.to(cpu)")

        self.device = target_device
        self.dtype = target_dtype
        return self

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, **kwargs):
        input_ids = kwargs["input_ids"]
        if input_ids.device != self.device:
            raise RuntimeError(
                f"Expected all tensors to be on the same device, "
                f"got model={self.device} and inputs={input_ids.device}"
            )
        self.generate_calls.append(
            {
                "device": self.device.type,
                "dtype": self.dtype,
                "max_new_tokens": kwargs.get("max_new_tokens"),
                "do_sample": kwargs.get("do_sample"),
                "temperature": kwargs.get("temperature"),
                "top_p": kwargs.get("top_p"),
                "repetition_penalty": kwargs.get("repetition_penalty"),
                "pad_token_id": kwargs.get("pad_token_id"),
            }
        )
        if self.device.type == "cuda" and self.oom_on_cuda_generate_count > 0:
            self.oom_on_cuda_generate_count -= 1
            raise torch.cuda.OutOfMemoryError("CUDA out of memory during generate()")

        full_seq = list(input_ids.data[0]) + list(self.generated_tokens)
        return _FakeTensor([full_seq], device=self.device)


def _make_fake_loaders(
    *,
    oom_on_cuda_to: bool = False,
    fail_on_cpu_to: bool = False,
    oom_on_from_pretrained_cuda: bool = False,
    oom_on_cuda_generate_count: int = 0,
):
    created_models: list[_FakeCausalLM] = []
    from_pretrained_calls: list[dict] = []
    fake_tokenizer = _FakeTokenizer()

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, model_name, torch_dtype=None, dtype=None, **kwargs):
            resolved_dtype = dtype if dtype is not None else torch_dtype
            from_pretrained_calls.append(
                {
                    "model_name": model_name,
                    "torch_dtype": resolved_dtype,
                    "dtype": resolved_dtype,
                    "kwargs": kwargs,
                }
            )
            if oom_on_from_pretrained_cuda and len(from_pretrained_calls) == 1:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory in from_pretrained")
            inst = _FakeCausalLM(
                dtype=resolved_dtype,
                oom_on_cuda_to=oom_on_cuda_to,
                fail_on_cpu_to=fail_on_cpu_to,
                oom_on_cuda_generate_count=oom_on_cuda_generate_count,
                generated_tokens=fake_tokenizer.generated_tokens,
            )
            created_models.append(inst)
            return inst

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            return fake_tokenizer

    return _FakeAutoModel, _FakeAutoTokenizer, created_models, from_pretrained_calls, fake_tokenizer


def _import_insights_generator():
    os.environ["AI_LAZY_LOAD_MODEL"] = "true"
    if "insights_generator" in sys.modules:
        return sys.modules["insights_generator"]
    return importlib.import_module("insights_generator")


class TestAiGpuFallback(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.lease_dir = self._tmpdir.name
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "AI_LAZY_LOAD_MODEL": "true",
                "GPU_LEASE_DIR": self.lease_dir,
                "AI_BG_VRAM_MB": "1500",
            },
            clear=False,
        )
        self._env_patch.start()
        self._orig_sys_path = list(sys.path)
        self._orig_modules = {
            name: sys.modules.get(name)
            for name in ("app", "db", "trigger_queue", "recommendations")
        }
        self._orig_runtime_state = None
        if "insights_generator" in sys.modules:
            ig = sys.modules["insights_generator"]
            self._orig_runtime_state = (
                ig._runtime.model,
                ig._runtime.tokenizer,
                ig._runtime.device,
                ig._runtime.dtype,
                ig._runtime.manager,
                ig._runtime.decision,
                ig._runtime.initialized,
            )
        self._managers_to_release: list[gpu_scheduler.GpuSlotManager] = []

    def tearDown(self):
        for mgr in self._managers_to_release:
            mgr.release_slot(sync_cuda=False)
        if self._orig_runtime_state is not None and "insights_generator" in sys.modules:
            ig = sys.modules["insights_generator"]
            (
                ig._runtime.model,
                ig._runtime.tokenizer,
                ig._runtime.device,
                ig._runtime.dtype,
                ig._runtime.manager,
                ig._runtime.decision,
                ig._runtime.initialized,
            ) = self._orig_runtime_state
            ig.model = ig._runtime.model
            ig.tokenizer = ig._runtime.tokenizer
        sys.path[:] = self._orig_sys_path
        for name, mod in self._orig_modules.items():
            if mod is not None:
                sys.modules[name] = mod
            else:
                sys.modules.pop(name, None)
        self._env_patch.stop()
        self._tmpdir.cleanup()

    def _new_manager(self, **kwargs) -> gpu_scheduler.GpuSlotManager:
        mgr = gpu_scheduler.GpuSlotManager(lease_dir=self.lease_dir, **kwargs)
        self._managers_to_release.append(mgr)
        return mgr

    def test_no_transformers_pipeline_used_and_direct_generate_decodes_only_new_tokens(self):
        """D-7: transformers.pipeline must be completely removed; direct model.generate slices new tokens."""
        src_path = os.path.join(_AI_SERVICE_DIR, "insights_generator.py")
        with open(src_path, "r", encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source, filename=src_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers":
                imported_names = [alias.name for alias in node.names]
                self.assertNotIn("pipeline", imported_names)
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotEqual(node.func.id, "pipeline")
                elif isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, "pipeline")

        ig = _import_insights_generator()
        self.assertFalse(hasattr(ig, "generator"))

        model_cls, tok_cls, models, _calls, fake_tok = _make_fake_loaders()
        mgr = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())

        ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)
        result = ig.generate_insights_llm("Tokyo", "temperature", SAMPLE_ML_DATA)

        self.assertEqual(result["summary"], LLM_GENERATED_INSIGHTS["summary"])
        self.assertEqual(result["highlights"], LLM_GENERATED_INSIGHTS["highlights"])
        self.assertEqual(result["recommendations"], LLM_GENERATED_INSIGHTS["recommendations"])

        self.assertEqual(len(models), 1)
        self.assertTrue(models[0].eval_called)
        self.assertEqual(len(models[0].generate_calls), 1)
        gen_call = models[0].generate_calls[0]
        self.assertEqual(gen_call["max_new_tokens"], 300)
        self.assertTrue(gen_call["do_sample"])
        self.assertAlmostEqual(gen_call["temperature"], 0.1)
        self.assertAlmostEqual(gen_call["top_p"], 0.9)
        self.assertAlmostEqual(gen_call["repetition_penalty"], 1.1)
        self.assertEqual(gen_call["pad_token_id"], fake_tok.eos_token_id)

        # Only newly generated tokens (not prompt tokens [10, 11, 12, 13]) were decoded
        self.assertEqual(fake_tok.decoded_token_slices, [fake_tok.generated_tokens])
        self.assertEqual(fake_tok.decode_kwargs, [{"skip_special_tokens": True}])

    def test_denied_gpu_slot_loads_cpu_dtype_and_never_touches_cuda(self):
        """D-1/D-3: CPU decision (active pod or 4th bg pod denied) never calls torch.cuda.*."""
        ig = _import_insights_generator()

        def _forbid_cuda(*_args, **_kwargs):
            raise AssertionError("torch.cuda must NEVER be touched when GPU slot is denied")

        with (
            mock.patch.object(torch.cuda, "is_bf16_supported", side_effect=_forbid_cuda),
            mock.patch.object(torch.cuda, "is_available", side_effect=_forbid_cuda),
            mock.patch.object(torch.cuda, "synchronize", side_effect=_forbid_cuda),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=_forbid_cuda),
        ):
            # Case A: Active pod (PREFER_DEVICE=cpu, CUDA_VISIBLE_DEVICES="") -> bfloat16 default
            with mock.patch.dict(
                os.environ,
                {"RUN_BACKGROUND_CRAWLER": "false", "CUDA_VISIBLE_DEVICES": "", "AI_CPU_DTYPE": ""},
                clear=False,
            ):
                model_cls, tok_cls, models, calls, _ = _make_fake_loaders()
                mgr_active = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())
                ig._init_model(manager=mgr_active, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                self.assertEqual(models[0].device.type, "cpu")
                self.assertEqual(models[0].dtype, torch.bfloat16)
                self.assertEqual(calls[0]["torch_dtype"], torch.bfloat16)
                status = ig.get_gpu_status()
                self.assertEqual(status["device"], "cpu")
                self.assertEqual(status["dtype"], "bfloat16")
                self.assertIsNone(status["gpu_slot"])

            # Case B: 4th bg pod denied when 3 ai_bg slots already held; honors AI_CPU_DTYPE=bfloat16
            holders = []
            try:
                for idx in range(3):
                    holder = self._new_manager(
                        prefer_device="cuda",
                        pod_id=f"ai-bg-{idx}",
                        probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                    )
                    dec = holder.acquire_persistent_slot("ai_bg", 1800)
                    self.assertEqual(dec.device, "cuda")
                    holders.append(holder)

                with mock.patch.dict(
                    os.environ,
                    {
                        "RUN_BACKGROUND_CRAWLER": "true",
                        "AI_CPU_DTYPE": "bfloat16",
                        "AI_BG_VRAM_MB": "1800",
                    },
                    clear=False,
                ):
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    model_cls, tok_cls, models, calls, _ = _make_fake_loaders()
                    mgr_4th = self._new_manager(
                        prefer_device="cuda",
                        pod_id="ai-bg-3",
                        probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                    )
                    ig._init_model(manager=mgr_4th, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                    self.assertEqual(models[0].device.type, "cpu")
                    self.assertEqual(models[0].dtype, torch.bfloat16)
                    self.assertEqual(calls[0]["torch_dtype"], torch.bfloat16)
                    status = ig.get_gpu_status()
                    self.assertEqual(status["device"], "cpu")
                    self.assertEqual(status["dtype"], "bfloat16")
                    self.assertIsNone(status["gpu_slot"])
                    self.assertIsNotNone(status["fallback_reason"])
            finally:
                for h in holders:
                    h.release_slot(sync_cuda=False)

    def test_granted_gpu_slot_selects_bfloat16_or_float16_by_capability(self):
        """D-7: Granted CUDA slot uses bfloat16 when supported and float16 otherwise."""
        ig = _import_insights_generator()

        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)

            # BF16 supported -> bfloat16
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                model_cls, tok_cls, models, calls, _ = _make_fake_loaders()
                mgr_bf16 = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-bf16",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr_bf16, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                self.assertEqual(models[0].device.type, "cuda")
                self.assertEqual(models[0].dtype, torch.bfloat16)
                self.assertEqual(calls[0]["torch_dtype"], torch.bfloat16)
                status = ig.get_gpu_status()
                self.assertEqual(status["device"], "cuda")
                self.assertEqual(status["dtype"], "bfloat16")
                self.assertEqual(status["gpu_slot"], "ai_bg_slot_0.lock")
                mgr_bf16.release_slot(sync_cuda=False)

            # BF16 unsupported -> float16
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False):
                model_cls, tok_cls, models, calls, _ = _make_fake_loaders()
                mgr_fp16 = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-fp16",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr_fp16, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                self.assertEqual(models[0].device.type, "cuda")
                self.assertEqual(models[0].dtype, torch.float16)
                self.assertEqual(calls[0]["torch_dtype"], torch.float16)
                status = ig.get_gpu_status()
                self.assertEqual(status["device"], "cuda")
                self.assertEqual(status["dtype"], "float16")
                self.assertEqual(status["gpu_slot"], "ai_bg_slot_0.lock")
                mgr_fp16.release_slot(sync_cuda=False)

    def test_runtime_cuda_oom_migrates_outside_traceback_releases_flock_and_retries_on_cpu(self):
        """D-8: CUDA OOM during generate() clears traceback, migrates to CPU, releases flock, and succeeds."""
        ig = _import_insights_generator()

        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800", "AI_CPU_DTYPE": "float32"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)

            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                model_cls, tok_cls, models, _calls, _ = _make_fake_loaders(
                    oom_on_cuda_generate_count=1
                )
                mgr = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-oom",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                slot_name = mgr.status_dict()["gpu_slot"]
                self.assertEqual(slot_name, "ai_bg_slot_0.lock")
                slot_path = os.path.join(self.lease_dir, slot_name)

                # Confirm flock is actively held before OOM
                if fcntl is not None:
                    probe_fd = os.open(slot_path, os.O_RDWR)
                    try:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    finally:
                        os.close(probe_fd)

                with mock.patch.object(
                    mgr, "mark_oom_fallback", wraps=mgr.mark_oom_fallback
                ) as spy_mark_oom:
                    result = ig.generate_insights_llm("Tokyo", "temperature", SAMPLE_ML_DATA)

                # Returned genuine LLM-generated output from CPU retry (NOT static fallback)
                self.assertEqual(result["summary"], LLM_GENERATED_INSIGHTS["summary"])
                self.assertEqual(result["highlights"], LLM_GENERATED_INSIGHTS["highlights"])
                self.assertEqual(result["recommendations"], LLM_GENERATED_INSIGHTS["recommendations"])

                # Two generate calls: first failed on cuda, second succeeded on cpu
                self.assertEqual(len(models[0].generate_calls), 2)
                self.assertEqual(models[0].generate_calls[0]["device"], "cuda")
                self.assertEqual(models[0].generate_calls[1]["device"], "cpu")
                self.assertEqual(models[0].generate_calls[1]["dtype"], torch.float32)

                # CPU migration happened OUTSIDE the except block (sys.exc_info() == (None, None, None))
                cpu_transitions = [t for t in models[0].to_history if t[0] == "cpu"]
                self.assertGreaterEqual(len(cpu_transitions), 1)
                self.assertEqual(cpu_transitions[-1][1], torch.float32)
                self.assertEqual(cpu_transitions[-1][2], (None, None, None))

                # mark_oom_fallback called and flock slot released
                spy_mark_oom.assert_called_once_with("cuda_oom")
                status = ig.get_gpu_status()
                self.assertEqual(status["device"], "cpu")
                self.assertEqual(status["dtype"], "float32")
                self.assertIsNone(status["gpu_slot"])
                self.assertTrue(status["oom_poisoned"])
                self.assertEqual(status["fallback_reason"], "cuda_oom")

                # Verify flock is truly released at the OS level
                if fcntl is not None:
                    verify_fd = os.open(slot_path, os.O_RDWR)
                    try:
                        fcntl.flock(verify_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(verify_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(verify_fd)

                # Subsequent calls must remain on CPU and never touch CUDA again
                result2 = ig.generate_insights_llm("Osaka", "temperature", SAMPLE_ML_DATA)
                self.assertEqual(result2["summary"], LLM_GENERATED_INSIGHTS["summary"])
                self.assertEqual(len(models[0].generate_calls), 3)
                self.assertEqual(models[0].generate_calls[2]["device"], "cpu")
                self.assertEqual(
                    mgr.acquire_persistent_slot("ai_bg", 1800).device,
                    "cpu",
                )

    def test_cuda_oom_during_initial_load_falls_back_cleanly_to_cpu(self):
        """CUDA OOM during model.to('cuda') or from_pretrained falls back cleanly without crashing."""
        ig = _import_insights_generator()

        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800", "AI_CPU_DTYPE": "float32"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)

            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                # Subcase 1: OOM during .to("cuda")
                model_cls, tok_cls, models, _calls, _ = _make_fake_loaders(oom_on_cuda_to=True)
                mgr = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-load-oom",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                with mock.patch.object(
                    mgr, "mark_oom_fallback", wraps=mgr.mark_oom_fallback
                ) as spy_mark:
                    ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                spy_mark.assert_called_once_with("cuda_load_oom")
                self.assertEqual(models[0].device.type, "cpu")
                self.assertEqual(models[0].dtype, torch.float32)
                cpu_transitions = [t for t in models[0].to_history if t[0] == "cpu"]
                self.assertEqual(cpu_transitions[-1][2], (None, None, None))
                status = ig.get_gpu_status()
                self.assertEqual(status["device"], "cpu")
                self.assertEqual(status["dtype"], "float32")
                self.assertTrue(status["oom_poisoned"])
                self.assertEqual(status["fallback_reason"], "cuda_load_oom")
                self.assertIsNone(status["gpu_slot"])

                # Subsequent inference runs cleanly on CPU
                res = ig.generate_insights_llm("Seoul", "temperature", SAMPLE_ML_DATA)
                self.assertEqual(res["summary"], LLM_GENERATED_INSIGHTS["summary"])
                self.assertEqual(models[0].generate_calls[0]["device"], "cpu")

                # Subcase 2: OOM inside from_pretrained itself -> reloads cleanly on CPU
                model_cls2, tok_cls2, models2, calls2, _ = _make_fake_loaders(
                    oom_on_from_pretrained_cuda=True
                )
                mgr2 = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-load-oom-2",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr2, model_cls=model_cls2, tokenizer_cls=tok_cls2, force=True)
                self.assertEqual(len(calls2), 2)
                self.assertEqual(calls2[0]["torch_dtype"], torch.bfloat16)
                self.assertEqual(calls2[1]["torch_dtype"], torch.float32)
                self.assertEqual(models2[0].device.type, "cpu")
                self.assertEqual(models2[0].dtype, torch.float32)
                self.assertTrue(mgr2.status_dict()["oom_poisoned"])

    def test_concurrent_requests_serialized_across_oom_transition(self):
        """llm_lock serializes concurrent FastAPI threads across OOM CPU migration."""
        ig = _import_insights_generator()

        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800", "AI_CPU_DTYPE": "float32"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                model_cls, tok_cls, models, _calls, _ = _make_fake_loaders(
                    oom_on_cuda_generate_count=1
                )
                mgr = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-concurrent",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                results: list[dict] = []
                errors: list[Exception] = []

                def _worker(city_name: str):
                    try:
                        results.append(
                            ig.generate_insights_llm(city_name, "temperature", SAMPLE_ML_DATA)
                        )
                    except Exception as exc:
                        errors.append(exc)

                threads = [
                    threading.Thread(target=_worker, args=(f"City{i}",)) for i in range(4)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10)

                self.assertEqual(errors, [])
                self.assertEqual(len(results), 4)
                for res in results:
                    self.assertEqual(res["summary"], LLM_GENERATED_INSIGHTS["summary"])
                # 1 failed cuda attempt + 4 successful cpu attempts = 5 total generate() calls
                self.assertEqual(len(models[0].generate_calls), 5)
                self.assertEqual(models[0].generate_calls[0]["device"], "cuda")
                self.assertTrue(
                    all(c["device"] == "cpu" for c in models[0].generate_calls[1:])
                )

    def test_app_health_endpoint_exposes_gpu_status(self):
        """app.py /health must include 'gpu' status dict with all required observability keys."""
        with tempfile.TemporaryDirectory() as db_tmpdir:
            with mock.patch.dict(
                os.environ,
                {
                    "AI_LAZY_LOAD_MODEL": "true",
                    "DB_DIR": db_tmpdir,
                    "RUN_BACKGROUND_CRAWLER": "false",
                    "PREFER_DEVICE": "cpu",
                    "AI_CPU_DTYPE": "",
                },
                clear=False,
            ):
                ig = _import_insights_generator()
                model_cls, tok_cls, _models, _calls, _ = _make_fake_loaders()
                mgr = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                # Ensure we load ai-service/app.py even if ml-service/app.py was imported earlier in the suite
                ai_dir_str = str(_AI_SERVICE_DIR)
                orig_sys_path = list(sys.path)
                orig_app_mod = sys.modules.get("app")
                orig_db_mod = sys.modules.get("db")
                orig_runtime = (ig._runtime.model, ig._runtime.tokenizer, ig._runtime.device, ig._runtime.dtype, ig._runtime.manager, ig._runtime.decision, ig._runtime.initialized)
                try:
                    if sys.path[0] != ai_dir_str:
                        sys.path.insert(0, ai_dir_str)
                    sys.modules.pop("app", None)
                    sys.modules.pop("db", None)
                    app_mod = importlib.import_module("app")

                    def _forbid_cuda(*_args, **_kwargs):
                        raise AssertionError("torch.cuda must NEVER be touched by /health")

                    with mock.patch.object(torch.cuda, "is_available", side_effect=_forbid_cuda), \
                         mock.patch.object(torch.cuda, "mem_get_info", side_effect=_forbid_cuda):
                        payload = asyncio.run(app_mod.health_check())
                finally:
                    sys.path[:] = orig_sys_path
                    if orig_app_mod is not None:
                        sys.modules["app"] = orig_app_mod
                    else:
                        sys.modules.pop("app", None)
                    if orig_db_mod is not None:
                        sys.modules["db"] = orig_db_mod
                    else:
                        sys.modules.pop("db", None)
                    (
                        ig._runtime.model,
                        ig._runtime.tokenizer,
                        ig._runtime.device,
                        ig._runtime.dtype,
                        ig._runtime.manager,
                        ig._runtime.decision,
                        ig._runtime.initialized,
                    ) = orig_runtime
                    ig.model = ig._runtime.model
                    ig.tokenizer = ig._runtime.tokenizer
                self.assertEqual(payload["status"], "ok")
                self.assertIn("gpu", payload)
                gpu_info = payload["gpu"]
                expected_keys = {
                    "device",
                    "prefer_device",
                    "gpu_slot",
                    "usable_vram_mb",
                    "fallback_reason",
                    "oom_poisoned",
                    "dtype",
                }
                self.assertTrue(expected_keys.issubset(gpu_info.keys()))
                self.assertEqual(gpu_info["device"], "cpu")
                self.assertEqual(gpu_info["prefer_device"], "cpu")
                self.assertIsNone(gpu_info["gpu_slot"])
                self.assertFalse(gpu_info["oom_poisoned"])
                self.assertEqual(gpu_info["dtype"], "bfloat16")

    def test_runtime_cuda_oom_runtime_error_and_non_oom_does_not_poison_gpu(self):
        """Allocator RuntimeError('CUDA out of memory') falls back; non-OOM errors keep GPU slot."""
        ig = _import_insights_generator()

        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800", "AI_CPU_DTYPE": "float32"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                model_cls, tok_cls, models, _calls, _ = _make_fake_loaders()
                mgr = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-rt-err",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

                # Non-OOM RuntimeError must NOT poison the GPU slot
                orig_generate = models[0].generate
                with mock.patch.object(
                    models[0], "generate", side_effect=RuntimeError("shape mismatch")
                ):
                    fallback_res = ig.generate_insights_llm("Paris", "temperature", SAMPLE_ML_DATA)
                self.assertIn("physical forecast baseline", fallback_res["summary"])
                self.assertFalse(mgr.status_dict()["oom_poisoned"])
                self.assertEqual(ig.get_gpu_status()["device"], "cuda")

                # CUDA OOM RuntimeError DOES migrate to CPU and retry cleanly
                def _oom_once(**kwargs):
                    if models[0].device.type == "cuda":
                        raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")
                    return orig_generate(**kwargs)

                with mock.patch.object(models[0], "generate", side_effect=_oom_once):
                    recovered = ig.generate_insights_llm("Paris", "temperature", SAMPLE_ML_DATA)
                self.assertEqual(recovered["summary"], LLM_GENERATED_INSIGHTS["summary"])
                self.assertTrue(mgr.status_dict()["oom_poisoned"])
                self.assertEqual(ig.get_gpu_status()["device"], "cpu")

    def test_gpu_scheduler_fallback_import_from_ai_service_alone(self):
        """Importing insights_generator with only ai-service on sys.path resolves ../shared/gpu_scheduler."""
        env = dict(os.environ)
        env["AI_LAZY_LOAD_MODEL"] = "true"
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import os, sys; sys.path.insert(0, {_AI_SERVICE_DIR!r}); "
                    "import insights_generator as ig; "
                    "s = ig.get_gpu_status(); "
                    "assert 'device' in s and 'dtype' in s, s; "
                    "assert ig.gpu_scheduler.__file__.endswith(os.path.join('shared', 'gpu_scheduler.py')), ig.gpu_scheduler.__file__"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_oom_recovery_moves_to_cpu_before_dtype_cast_and_poisons_even_if_to_cpu_throws(self):
        """MAJOR #8: .to(device=cpu) happens before .to(dtype=cpu_dtype), and mark_oom_fallback runs even if .to(cpu) raises."""
        ig = _import_insights_generator()

        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800", "AI_CPU_DTYPE": "float32"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                # 1. Verify separate .to(device=cpu) then .to(dtype=float32) on runtime OOM
                model_cls, tok_cls, models, _calls, _ = _make_fake_loaders(
                    oom_on_cuda_generate_count=1
                )
                mgr = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-order-rt",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)
                models[0].to_raw_calls.clear()
                res = ig.generate_insights_llm("Tokyo", "temperature", SAMPLE_ML_DATA)
                self.assertEqual(res["summary"], LLM_GENERATED_INSIGHTS["summary"])
                self.assertGreaterEqual(len(models[0].to_raw_calls), 2)
                self.assertEqual(models[0].to_raw_calls[0][:2], ("cpu", None))
                self.assertEqual(models[0].to_raw_calls[1][:2], (None, torch.float32))
                self.assertEqual(models[0].to_raw_calls[0][2], (None, None, None))

                # 2. Verify separate .to(device=cpu) then .to(dtype=float32) on initial-load OOM
                model_cls_l, tok_cls_l, models_l, _calls_l, _ = _make_fake_loaders(
                    oom_on_cuda_to=True
                )
                mgr_l = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-order-load",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr_l, model_cls=model_cls_l, tokenizer_cls=tok_cls_l, force=True)
                # Calls: [0] cuda load attempt (failed), [1] device=cpu, [2] dtype=float32
                self.assertGreaterEqual(len(models_l[0].to_raw_calls), 3)
                self.assertEqual(models_l[0].to_raw_calls[1][:2], ("cpu", None))
                self.assertEqual(models_l[0].to_raw_calls[2][:2], (None, torch.float32))

                # 3. Runtime OOM where model.to(cpu) raises: MUST still call mark_oom_fallback and release flock
                model_cls_rt, tok_cls_rt, models_rt, _calls_rt, _ = _make_fake_loaders(
                    oom_on_cuda_generate_count=1, fail_on_cpu_to=True
                )
                mgr_rt = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-to-cpu-fail-rt",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr_rt, model_cls=model_cls_rt, tokenizer_cls=tok_cls_rt, force=True)
                slot_path_rt = os.path.join(self.lease_dir, mgr_rt.status_dict()["gpu_slot"])
                with mock.patch.object(mgr_rt, "mark_oom_fallback", wraps=mgr_rt.mark_oom_fallback) as spy_rt:
                    # generate_insights_llm catches the migration error and returns deterministic fallback
                    fallback = ig.generate_insights_llm("Tokyo", "temperature", SAMPLE_ML_DATA)
                self.assertIn("physical forecast baseline", fallback["summary"])
                spy_rt.assert_called_once_with("cuda_oom")
                self.assertEqual(ig._runtime.device.type, "cpu")
                self.assertIsNone(ig._runtime.model)
                self.assertFalse(ig._runtime.initialized)
                self.assertTrue(mgr_rt.status_dict()["oom_poisoned"])
                self.assertIsNone(mgr_rt.status_dict()["gpu_slot"])
                if fcntl is not None:
                    fd = os.open(slot_path_rt, os.O_RDWR)
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    finally:
                        os.close(fd)

                # A subsequent call must re-initialize cleanly on CPU rather than hitting device mismatch
                reload_cls, reload_tok_cls, _reload_models, _reload_calls, _ = _make_fake_loaders()
                with mock.patch.object(ig, "AutoModelForCausalLM", reload_cls), \
                     mock.patch.object(ig, "AutoTokenizer", reload_tok_cls):
                    recovered_second = ig.generate_insights_llm("Tokyo", "temperature", SAMPLE_ML_DATA)
                self.assertEqual(recovered_second["summary"], LLM_GENERATED_INSIGHTS["summary"])
                self.assertEqual(ig._runtime.device.type, "cpu")
                self.assertTrue(ig._runtime.initialized)

                # 4. Initial-load OOM where model.to(cpu) raises: MUST still call mark_oom_fallback and release flock
                model_cls_init, tok_cls_init, _models_init, _calls_init, _ = _make_fake_loaders(
                    oom_on_cuda_to=True, fail_on_cpu_to=True
                )
                mgr_init = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-to-cpu-fail-init",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                with mock.patch.object(mgr_init, "mark_oom_fallback", wraps=mgr_init.mark_oom_fallback) as spy_init:
                    with self.assertRaises(RuntimeError):
                        ig._init_model(
                            manager=mgr_init,
                            model_cls=model_cls_init,
                            tokenizer_cls=tok_cls_init,
                            force=True,
                        )
                spy_init.assert_called_once_with("cuda_load_oom")
                self.assertEqual(ig._runtime.device.type, "cpu")
                self.assertIsNone(ig._runtime.model)
                self.assertFalse(ig._runtime.initialized)
                self.assertIsNone(ig._runtime.dtype)
                self.assertTrue(mgr_init.status_dict()["oom_poisoned"])
                self.assertIsNone(mgr_init.status_dict()["gpu_slot"])
                if fcntl is not None:
                    slot_path_init = os.path.join(self.lease_dir, "ai_bg_slot_0.lock")
                    fd2 = os.open(slot_path_init, os.O_RDWR)
                    try:
                        fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(fd2, fcntl.LOCK_UN)
                    finally:
                        os.close(fd2)

    def test_ai_bg_vram_mb_non_positive_falls_back_to_1500_and_run_bg_env_parity(self):
        """MAJOR #9, #10, #11: AI_BG_VRAM_MB<=0 falls back to 1500; RUN_BACKGROUND_CRAWLER matches == 'true'; centralized OOM helper."""
        ig = _import_insights_generator()
        self.assertFalse(hasattr(ig, "_is_truthy_env"))
        self.assertFalse(hasattr(ig, "_is_cuda_oom"))

        for bad_val in ("0", "-500", "notanint"):
            with mock.patch.dict(
                os.environ,
                {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": bad_val},
                clear=False,
            ):
                os.environ.pop("AI_SLOT_MB", None)
                model_cls, tok_cls, _models, _calls, _ = _make_fake_loaders()
                mgr = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())
                with mock.patch.object(
                    mgr, "acquire_persistent_slot", wraps=mgr.acquire_persistent_slot
                ) as spy_acq:
                    ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)
                spy_acq.assert_called_once_with(workload="ai_bg", required_mb=1500)

        # Fallback to positive AI_SLOT_MB when AI_BG_VRAM_MB is 0
        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "0", "AI_SLOT_MB": "2400"},
            clear=False,
        ):
            model_cls, tok_cls, _models, _calls, _ = _make_fake_loaders()
            mgr = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())
            with mock.patch.object(
                mgr, "acquire_persistent_slot", wraps=mgr.acquire_persistent_slot
            ) as spy_acq:
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)
            spy_acq.assert_called_once_with(workload="ai_bg", required_mb=2400)

        # RUN_BACKGROUND_CRAWLER parity with app.py / trigger_queue.py: only .lower() == 'true' is background
        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "1", "AI_BG_VRAM_MB": "1500"},
            clear=False,
        ):
            model_cls, tok_cls, _models, _calls, _ = _make_fake_loaders()
            mgr = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())
            with mock.patch.object(
                mgr, "acquire_persistent_slot", wraps=mgr.acquire_persistent_slot
            ) as spy_acq:
                ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)
            spy_acq.assert_called_once_with(workload="ai_active", required_mb=1500)

    def test_ensure_model_loaded_checks_initialized_under_llm_lock(self):
        """MINOR #14: _ensure_model_loaded() must acquire llm_lock before reading _runtime.initialized."""
        ig = _import_insights_generator()
        model_cls, tok_cls, _models, _calls, _ = _make_fake_loaders()
        mgr = self._new_manager(prefer_device="cpu", probe_fn=_fake_probe())
        ig._init_model(manager=mgr, model_cls=model_cls, tokenizer_cls=tok_cls, force=True)

        # Hold llm_lock in main thread and call _ensure_model_loaded() in a worker thread;
        # it must block until llm_lock is released (proving it acquires llm_lock even when initialized).
        entered = threading.Event()
        completed = threading.Event()

        def _worker():
            entered.set()
            ig._ensure_model_loaded()
            completed.set()

        ig.llm_lock.acquire()
        try:
            t = threading.Thread(target=_worker)
            t.start()
            self.assertTrue(entered.wait(timeout=2.0))
            self.assertFalse(
                completed.wait(timeout=0.15),
                "_ensure_model_loaded() returned without acquiring llm_lock!",
            )
        finally:
            ig.llm_lock.release()

        self.assertTrue(completed.wait(timeout=2.0))
        t.join(timeout=2.0)

    def test_from_pretrained_dtype_kwargs_tracks_transformers_version(self):
        """Uses `dtype=` on transformers >=4.56 and `torch_dtype=` on older/absent versions."""
        import types

        ig = _import_insights_generator()

        fake_new = types.ModuleType("transformers")
        fake_new.__version__ = "4.57.6"
        with mock.patch.dict(sys.modules, {"transformers": fake_new}):
            self.assertEqual(
                ig._from_pretrained_dtype_kwargs(torch.bfloat16),
                {"dtype": torch.bfloat16},
            )

        fake_old = types.ModuleType("transformers")
        fake_old.__version__ = "4.46.2"
        with mock.patch.dict(sys.modules, {"transformers": fake_old}):
            self.assertEqual(
                ig._from_pretrained_dtype_kwargs(torch.float32),
                {"torch_dtype": torch.float32},
            )

        fake_missing_ver = types.ModuleType("transformers")
        with mock.patch.dict(sys.modules, {"transformers": fake_missing_ver}):
            self.assertEqual(
                ig._from_pretrained_dtype_kwargs(torch.float16),
                {"torch_dtype": torch.float16},
            )

    def test_trigger_endpoint_scopes_single_insight_type_signature(self):
        """With INSIGHT_TYPE unset, a trigger for one type checks only that type's signature."""
        with tempfile.TemporaryDirectory() as db_tmpdir:
            orig_sys_path = list(sys.path)
            orig_app_mod = sys.modules.get("app")
            orig_db_mod = sys.modules.get("db")
            try:
                with mock.patch.dict(
                    os.environ,
                    {
                        "AI_LAZY_LOAD_MODEL": "true",
                        "DB_DIR": db_tmpdir,
                        "RUN_BACKGROUND_CRAWLER": "true",
                        "INSIGHT_TYPE": "",
                        "PREFER_DEVICE": "cpu",
                    },
                    clear=False,
                ):
                    ai_dir_str = str(_AI_SERVICE_DIR)
                    if sys.path[0] != ai_dir_str:
                        sys.path.insert(0, ai_dir_str)
                    sys.modules.pop("app", None)
                    sys.modules.pop("db", None)
                    sys.modules.pop("trigger_queue", None)
                    app_mod = importlib.import_module("app")
                    db_mod = importlib.import_module("db")

                    sig = "21.0,22.0"
                    key = db_mod.insight_cache_key(48.85, 2.35, "temperature")
                    db_mod.set_cache(key, {"forecast_signature": sig, "insights": {}})

                    req = app_mod.TriggerRequest(
                        city="Paris",
                        latitude=48.85,
                        longitude=2.35,
                        priority="high",
                        insight_type="temperature",
                        forecast_signature=sig,
                    )
                    res = app_mod.trigger_endpoint(req)
                    self.assertEqual(res, {"status": "ignored", "reason": "identical_signature"})
            finally:
                sys.path[:] = orig_sys_path
                if orig_app_mod is not None:
                    sys.modules["app"] = orig_app_mod
                else:
                    sys.modules.pop("app", None)
                if orig_db_mod is not None:
                    sys.modules["db"] = orig_db_mod
                else:
                    sys.modules.pop("db", None)

    def test_example_leakage_and_thermal_contradiction_guards(self):
        """Post-generation guards strip leaked few-shot city names and hot/cold contradictions."""
        ig = _import_insights_generator()
        fallback_recs = {
            "clothing": ["Wear insulated winter layers."],
            "activities": ["Limit prolonged exposure to freezing air."],
            "travel": ["Watch for icy roads."],
            "custom_advice": ["Protect exposed pipes."],
        }
        leaked = {
            "summary": "Austin is experiencing a warm spell at 33.4°C.",
            "highlights": ["Mean temperatures average 33.4°C."],
            "recommendations": {
                "clothing": ["Wear lightweight, breathable light-colored cotton or linen clothing."],
                "activities": ["Hydrate well."],
                "travel": ["Carry water."],
                "custom_advice": ["Set AC to 24°C."],
            },
        }
        guarded = ig._guard_parsed_insights(
            leaked,
            safe_city="Reykjavik",
            field_type="temperature",
            avg_val=-2.0,
            fallback_summary="Cold Reykjavik fallback",
            fallback_highlights=["Sub-freezing"],
            fallback_recs=fallback_recs,
        )
        self.assertEqual(guarded["summary"], "Cold Reykjavik fallback")
        self.assertEqual(guarded["recommendations"]["clothing"], fallback_recs["clothing"])

        contradictory = {
            "summary": "Reykjavik is cold at -2.0°C.",
            "highlights": ["Freezing temperatures expected."],
            "recommendations": {
                "clothing": ["Wear lightweight, breathable light-colored cotton or linen clothing."],
                "activities": ["Distinct activity advice."],
                "travel": ["Distinct travel advice."],
                "custom_advice": ["Distinct custom advice."],
            },
        }
        guarded_hot_cold = ig._guard_parsed_insights(
            contradictory,
            safe_city="Reykjavik",
            field_type="temperature",
            avg_val=-2.0,
            fallback_summary="Cold Reykjavik fallback",
            fallback_highlights=["Sub-freezing"],
            fallback_recs=fallback_recs,
        )
        self.assertEqual(guarded_hot_cold["summary"], contradictory["summary"])
        self.assertEqual(guarded_hot_cold["recommendations"], fallback_recs)

        # Contradiction only in non-clothing bucket (activities/custom_advice) still triggers guard
        contradictory_non_clothing = {
            "summary": "Reykjavik is cold at -2.0°C.",
            "highlights": ["Freezing temperatures expected."],
            "recommendations": {
                "clothing": ["Wear a warm wool sweater."],
                "activities": ["Watch for heat exhaustion during midday."],
                "travel": ["Distinct travel advice."],
                "custom_advice": ["Set AC to 24°C."],
            },
        }
        guarded_non_clothing = ig._guard_parsed_insights(
            contradictory_non_clothing,
            safe_city="Reykjavik",
            field_type="temperature",
            avg_val=-2.0,
            fallback_summary="Cold Reykjavik fallback",
            fallback_highlights=["Sub-freezing"],
            fallback_recs=fallback_recs,
        )
        self.assertEqual(guarded_non_clothing["recommendations"], fallback_recs)

        # Cold-day snow glare mentioning sunscreen/UV sunglasses is NOT a false positive
        valid_snow_glare = {
            "summary": "Reykjavik is bright and cold at -2.0°C.",
            "highlights": ["Sunny winter skies."],
            "recommendations": {
                "clothing": ["Wear a winter coat, sunscreen, and UV-blocking sunglasses for snow glare."],
                "activities": ["Enjoy crisp winter walks."],
                "travel": ["Watch for icy roads."],
                "custom_advice": ["Protect exposed pipes."],
            },
        }
        guarded_snow = ig._guard_parsed_insights(
            valid_snow_glare,
            safe_city="Reykjavik",
            field_type="temperature",
            avg_val=-2.0,
            fallback_summary="Cold Reykjavik fallback",
            fallback_highlights=["Sub-freezing"],
            fallback_recs=fallback_recs,
        )
        self.assertEqual(guarded_snow["recommendations"], valid_snow_glare["recommendations"])

        # Travel-bucket-only heat leak on a cold day still triggers guard
        travel_leak = {
            "summary": "Reykjavik is cold at -2.0°C.",
            "highlights": ["Freezing temperatures expected."],
            "recommendations": {
                "clothing": ["Wear a heavy winter coat."],
                "activities": ["Short outdoor walks."],
                "travel": ["Never leave passengers or pets in parked vehicles."],
                "custom_advice": ["Protect exposed pipes."],
            },
        }
        guarded_travel = ig._guard_parsed_insights(
            travel_leak,
            safe_city="Reykjavik",
            field_type="temperature",
            avg_val=-2.0,
            fallback_summary="Cold Reykjavik fallback",
            fallback_highlights=["Sub-freezing"],
            fallback_recs=fallback_recs,
        )
        self.assertEqual(guarded_travel["recommendations"], fallback_recs)

        # Hot-day branch (>= 28.0°C): "thermal shock" must NOT false-positive,
        # while actual cold-clothing advice MUST trigger replacement.
        hot_fallback = {
            "clothing": ["Wear breathable clothing."],
            "activities": ["Hydrate often."],
            "travel": ["Carry water."],
            "custom_advice": ["Irrigate crops early."],
        }
        valid_hot = {
            "summary": "Phoenix is hot at 39.0°C.",
            "highlights": ["Extreme heat."],
            "recommendations": {
                "clothing": ["Wear light clothing."],
                "activities": ["Avoid peak sun."],
                "travel": ["Check coolant."],
                "custom_advice": ["Irrigate crops in the evening to prevent thermal shock."],
            },
        }
        self.assertEqual(
            ig._guard_parsed_insights(
                valid_hot,
                safe_city="Phoenix",
                field_type="temperature",
                avg_val=39.0,
                fallback_summary="Hot fallback",
                fallback_highlights=["Heat"],
                fallback_recs=hot_fallback,
            )["recommendations"],
            valid_hot["recommendations"],
        )
        # Boundary 28.0°C with "thermal stress" also must NOT false-positive
        valid_hot_boundary = {
            "summary": "Phoenix is warm at 28.0°C.",
            "highlights": ["Warm day."],
            "recommendations": {
                "clothing": ["Wear light clothing."],
                "activities": ["Reduce thermal stress during midday."],
                "travel": ["Carry water."],
                "custom_advice": ["Standard irrigation."],
            },
        }
        self.assertEqual(
            ig._guard_parsed_insights(
                valid_hot_boundary,
                safe_city="Phoenix",
                field_type="temperature",
                avg_val=28.0,
                fallback_summary="Hot fallback",
                fallback_highlights=["Heat"],
                fallback_recs=hot_fallback,
            )["recommendations"],
            valid_hot_boundary["recommendations"],
        )
        # Hot-branch phrases from recommendations.py caught on cold day
        for phrase in ("watch for heatstroke", "do not leave pets in parked cars", "mitigate evaporative loss"):
            leak_case = {
                "summary": "Reykjavik is cold at -2.0°C.",
                "highlights": ["Freezing."],
                "recommendations": {
                    "clothing": ["Wear a winter coat."],
                    "activities": [phrase],
                    "travel": ["Watch for ice."],
                    "custom_advice": ["Protect pipes."],
                },
            }
            self.assertEqual(
                ig._guard_parsed_insights(
                    leak_case,
                    safe_city="Reykjavik",
                    field_type="temperature",
                    avg_val=-2.0,
                    fallback_summary="Cold Reykjavik fallback",
                    fallback_highlights=["Sub-freezing"],
                    fallback_recs=fallback_recs,
                )["recommendations"],
                fallback_recs,
            )
        contradictory_hot = {
            "summary": "Phoenix is hot at 39.0°C.",
            "highlights": ["Extreme heat."],
            "recommendations": {
                "clothing": ["Wear a thermal base layer and wool coat."],
                "activities": ["Avoid peak sun."],
                "travel": ["Check coolant."],
                "custom_advice": ["Distinct custom."],
            },
        }
        self.assertEqual(
            ig._guard_parsed_insights(
                contradictory_hot,
                safe_city="Phoenix",
                field_type="temperature",
                avg_val=39.0,
                fallback_summary="Hot fallback",
                fallback_highlights=["Heat"],
                fallback_recs=hot_fallback,
            )["recommendations"],
            hot_fallback,
        )

    def test_enqueue_task_dedups_per_insight_type_and_preserves_unscoped(self):
        """Back-to-back triggers for distinct insight types must not collide, nor wipe unscoped low tasks."""
        with tempfile.TemporaryDirectory() as db_tmpdir:
            with mock.patch.dict(os.environ, {"DB_DIR": db_tmpdir}, clear=False):
                if _AI_SERVICE_DIR not in sys.path:
                    sys.path.insert(0, _AI_SERVICE_DIR)
                sys.modules.pop("db", None)
                sys.modules.pop("trigger_queue", None)
                tq = importlib.import_module("trigger_queue")
                tq.triggered_tasks.clear()
                tq._recent_queue_keys.clear()

                for ft in ("temperature", "humidity", "precipitation", "wind_radiation"):
                    self.assertTrue(tq.enqueue_task("Paris", 48.85, 2.35, "high", insight_type=ft))
                self.assertEqual(len(tq.triggered_tasks), 4)
                # Duplicate of same (coord_key, insight_type, priority) is suppressed
                self.assertFalse(tq.enqueue_task("Paris", 48.85, 2.35, "high", insight_type="temperature"))

                # Whitespace-only insight_type is treated as unscoped (insight_types is None)
                self.assertTrue(tq.enqueue_task("Berlin", 52.52, 13.40, "low", insight_type="   "))
                self.assertTrue(tq.enqueue_task("Berlin", 52.52, 13.40, "high", insight_type="temperature"))
                berlin_tasks = [t for t in tq.triggered_tasks if t["city"] == "Berlin"]
                self.assertEqual(len(berlin_tasks), 2)
                self.assertTrue(any(t["insight_types"] is None for t in berlin_tasks))
                # Explicit None dedups against whitespace-only unscoped entry
                self.assertFalse(tq.enqueue_task("Berlin", 52.52, 13.40, "low", insight_type=None))
                # High priority promotes/replaces ONLY the matching low-priority scoped task
                self.assertTrue(tq.enqueue_task("Madrid", 40.42, -3.70, "low", insight_type="humidity"))
                self.assertTrue(tq.enqueue_task("Madrid", 40.42, -3.70, "low", insight_type="temperature"))
                self.assertTrue(tq.enqueue_task("Madrid", 40.42, -3.70, "high", insight_type="humidity"))
                madrid_tasks = [t for t in tq.triggered_tasks if t["city"] == "Madrid"]
                self.assertEqual(len(madrid_tasks), 2)
                humidity_task = next(t for t in madrid_tasks if t["insight_types"] == ["humidity"])
                temp_task = next(t for t in madrid_tasks if t["insight_types"] == ["temperature"])
                self.assertEqual(humidity_task["priority"], "high")
                self.assertEqual(temp_task["priority"], "low")
                self.assertLess(
                    tq.triggered_tasks.index(humidity_task),
                    tq.triggered_tasks.index(temp_task),
                )

    def test_load_oom_cpu_reload_failure_clears_stale_runtime(self):
        """If from_pretrained OOMs on CUDA and CPU reload fails, prior live runtime is cleared."""
        ig = _import_insights_generator()
        with mock.patch.dict(
            os.environ,
            {"RUN_BACKGROUND_CRAWLER": "true", "AI_BG_VRAM_MB": "1800", "AI_CPU_DTYPE": "float32"},
            clear=False,
        ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
                init_cls, init_tok_cls, _m, _c, _ = _make_fake_loaders()
                mgr1 = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-stale-clear-1",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                ig._init_model(manager=mgr1, model_cls=init_cls, tokenizer_cls=init_tok_cls, force=True)
                self.assertTrue(ig._runtime.initialized)

                calls = {"n": 0}

                class _FailBothModel:
                    @classmethod
                    def from_pretrained(cls, *args, **kwargs):
                        calls["n"] += 1
                        if calls["n"] == 1:
                            raise RuntimeError("CUDA out of memory in from_pretrained")
                        raise RuntimeError("CPU reload failed")

                mgr2 = self._new_manager(
                    prefer_device="cuda",
                    pod_id="ai-bg-stale-clear-2",
                    probe_fn=_fake_probe(total_mb=8192, used_mb=512),
                )
                with self.assertRaises(RuntimeError):
                    ig._init_model(manager=mgr2, model_cls=_FailBothModel, tokenizer_cls=init_tok_cls, force=True)
                self.assertIsNone(ig._runtime.model)
                self.assertIsNone(ig.model)
                self.assertFalse(ig._runtime.initialized)
                self.assertIsNone(ig._runtime.dtype)

    def test_get_forecast_signature_honors_ai_include_rad_signature(self):
        """AI_INCLUDE_RAD_SIGNATURE toggles the `|rad:` suffix for wind_radiation consistently."""
        ig = _import_insights_generator()
        rows = [{"ml_pred_wind_speed": 15.2, "ml_pred_shortwave_radiation": 18.4}]
        for truthy in ("true", "1", "yes", "on", " true "):
            with mock.patch.dict(os.environ, {"AI_INCLUDE_RAD_SIGNATURE": truthy}, clear=False):
                self.assertEqual(ig.get_forecast_signature("wind_radiation", rows), "15.2|rad:18.4")
        for falsy in ("false", "0", "no", "off", " FALSE "):
            with mock.patch.dict(os.environ, {"AI_INCLUDE_RAD_SIGNATURE": falsy}, clear=False):
                self.assertEqual(ig.get_forecast_signature("wind_radiation", rows), "15.2")

    def test_wind_radiation_recommendations_without_wind_speed(self):
        """Radiation-only wind_radiation avoids claiming calm wind when wind data is missing."""
        if _AI_SERVICE_DIR not in sys.path:
            sys.path.insert(0, _AI_SERVICE_DIR)
        import recommendations

        recs = recommendations.get_rich_recommendations(
            "wind_radiation", None, 0.0, "km/h", rad_avg=22.0, rad_diff=3.0
        )
        joined = " ".join(" ".join(v) for v in recs.values()).lower()
        self.assertNotIn("calm conditions", joined)
        self.assertIn("unavailable", joined)

        # Non-wind types with avg_val=None must not raise TypeError
        temp_recs = recommendations.get_rich_recommendations("temperature", None, 0.0, "°C")
        self.assertIn("unavailable", " ".join(temp_recs["custom_advice"]).lower())

    def test_ensure_model_loaded_respects_timeout(self):
        """_ensure_model_loaded returns None when llm_lock stays held past timeout."""
        ig = _import_insights_generator()
        ig.llm_lock.acquire()
        try:
            self.assertIsNone(ig._ensure_model_loaded(timeout=0.05))
        finally:
            ig.llm_lock.release()


if __name__ == "__main__":
    unittest.main()
