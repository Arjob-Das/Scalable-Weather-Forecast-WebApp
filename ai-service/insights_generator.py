from dataclasses import dataclass, field
import gc
import json
import math
import os
import re
import sys
import threading
import unicodedata
from typing import Any, Dict, List

import torch

# Configure Hugging Face home directory BEFORE importing transformers/huggingface_hub
os.environ.setdefault("HF_HOME", "/app/cache")

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:  # Allows unit tests in environments without transformers installed
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

try:
    import gpu_scheduler
except ImportError:
    try:
        from shared import gpu_scheduler
    except ImportError:
        _SHARED_DIR = os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared")
        )
        if _SHARED_DIR not in sys.path:
            sys.path.insert(0, _SHARED_DIR)
        import gpu_scheduler

from recommendations import get_rich_recommendations

# Lock to serialize LLM execution, device fallback transitions, and prevent CPU thrashing
llm_lock = threading.Lock()

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
_DEFAULT_AI_BG_VRAM_MB = 1500


@dataclass
class _LLMRuntime:
    model: Any = None
    tokenizer: Any = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    dtype: Any = None
    manager: Any = None
    decision: Any = None
    initialized: bool = False


_runtime = _LLMRuntime()
model: Any = None
tokenizer: Any = None


def _parse_positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if value > 0 else None


def _resolve_required_vram_mb() -> int:
    bg_mb = _parse_positive_int_env("AI_BG_VRAM_MB")
    if bg_mb is not None:
        return bg_mb
    slot_mb = _parse_positive_int_env("AI_SLOT_MB")
    if slot_mb is not None:
        return slot_mb
    return _DEFAULT_AI_BG_VRAM_MB


def _resolve_model_classes(model_cls=None, tokenizer_cls=None):
    resolved_model_cls = model_cls if model_cls is not None else AutoModelForCausalLM
    resolved_tokenizer_cls = tokenizer_cls if tokenizer_cls is not None else AutoTokenizer
    if resolved_model_cls is None or resolved_tokenizer_cls is None:
        from transformers import (  # noqa: PLC0415
            AutoModelForCausalLM as _AutoModelForCausalLM,
            AutoTokenizer as _AutoTokenizer,
        )

        if resolved_model_cls is None:
            resolved_model_cls = _AutoModelForCausalLM
        if resolved_tokenizer_cls is None:
            resolved_tokenizer_cls = _AutoTokenizer
    return resolved_model_cls, resolved_tokenizer_cls


def _from_pretrained_dtype_kwargs(target_dtype: Any) -> Dict[str, Any]:
    """Use `dtype=` on transformers >=4.56 (avoids deprecation warning) and `torch_dtype=` on older releases."""
    version_str: str | None = None
    try:
        import transformers  # noqa: PLC0415

        version_str = getattr(transformers, "__version__", None)
    except Exception:
        version_str = None

    if isinstance(version_str, str):
        match = re.match(r"^\s*(\d+)\.(\d+)", version_str)
        if match and (int(match.group(1)), int(match.group(2))) >= (4, 56):
            return {"dtype": target_dtype}
    return {"torch_dtype": target_dtype}


def _fallback_runtime_to_cpu(runtime: _LLMRuntime, reason: str = "cuda_oom") -> None:
    """Migrate an active model to CPU outside any except frame and poison GPU slot."""
    global model
    cpu_dtype = gpu_scheduler.select_torch_cpu_dtype(torch)
    cpu_device = torch.device("cpu")
    mgr = runtime.manager if runtime.manager is not None else gpu_scheduler.get_default_manager()
    migrated = runtime.model is None

    try:
        if runtime.model is not None:
            # Move device BEFORE casting dtype so no intermediate buffer allocates on CUDA under OOM.
            runtime.model = runtime.model.to(device=cpu_device)
            runtime.model = runtime.model.to(dtype=cpu_dtype)
            if hasattr(runtime.model, "eval"):
                runtime.model.eval()
            model = runtime.model
            migrated = True
    finally:
        if migrated:
            runtime.device = cpu_device
            runtime.dtype = cpu_dtype
        else:
            # Model may still be stranded on CUDA after migration failure; force clean CPU reload.
            runtime.model = None
            model = None
            runtime.initialized = False
            runtime.device = cpu_device
            runtime.dtype = None
        gc.collect()
        mgr.mark_oom_fallback(reason)


def _init_model_locked(
    manager=None,
    model_cls=None,
    tokenizer_cls=None,
    force: bool = False,
) -> _LLMRuntime:
    """Initialize LLM model and tokenizer according to scheduler decision (caller holds llm_lock)."""
    global model, tokenizer

    if _runtime.initialized and not force:
        return _runtime

    mgr = manager if manager is not None else gpu_scheduler.get_default_manager()
    run_bg = os.environ.get("RUN_BACKGROUND_CRAWLER", "false").lower() == "true"
    workload = "ai_bg" if run_bg else "ai_active"
    required_mb = _resolve_required_vram_mb()
    decision = mgr.acquire_persistent_slot(workload=workload, required_mb=required_mb)

    resolved_model_cls, resolved_tokenizer_cls = _resolve_model_classes(model_cls, tokenizer_cls)

    if decision.device == "cuda":
        target_dtype = gpu_scheduler.select_torch_cuda_dtype(torch)
        target_device = torch.device("cuda")
        print(
            f"Loading open LLM model ({model_name} on cuda in {target_dtype}, "
            f"slot={decision.slot_name})..."
        )
        loaded_model = None
        loaded_tokenizer = None
        load_oom = False
        try:
            loaded_tokenizer = resolved_tokenizer_cls.from_pretrained(model_name)
            loaded_model = resolved_model_cls.from_pretrained(
                model_name, **_from_pretrained_dtype_kwargs(target_dtype)
            )
            loaded_model = loaded_model.to(device=target_device, dtype=target_dtype)
            if hasattr(loaded_model, "eval"):
                loaded_model.eval()
        except Exception as exc:
            if gpu_scheduler.is_cuda_oom_error(exc, torch_mod=torch, device_type="cuda"):
                print(
                    f"[insights] CUDA OOM during initial model load ({exc}); "
                    "falling back cleanly to CPU."
                )
                load_oom = True
            else:
                mgr.release_slot(sync_cuda=True)
                raise

        if load_oom:
            # Strictly outside the except frame so traceback tensor references are released.
            cpu_dtype = gpu_scheduler.select_torch_cpu_dtype(torch)
            cpu_device = torch.device("cpu")
            migrated = loaded_model is None
            try:
                if loaded_model is not None:
                    # Move device BEFORE casting dtype so no intermediate buffer allocates on CUDA under OOM.
                    loaded_model = loaded_model.to(device=cpu_device)
                    loaded_model = loaded_model.to(dtype=cpu_dtype)
                    if hasattr(loaded_model, "eval"):
                        loaded_model.eval()
                    migrated = True
            finally:
                _runtime.manager = mgr
                if loaded_model is None or not migrated:
                    # Clear any prior live model so subsequent calls reload cleanly on CPU
                    # if the fallback CPU reload raises.
                    _runtime.model = None
                    model = None
                    _runtime.initialized = False
                    _runtime.device = cpu_device
                    _runtime.dtype = None
                else:
                    _runtime.device = cpu_device
                    _runtime.dtype = cpu_dtype
                gc.collect()
                mgr.mark_oom_fallback("cuda_load_oom")
            if loaded_model is None:
                loaded_model = resolved_model_cls.from_pretrained(
                    model_name, **_from_pretrained_dtype_kwargs(cpu_dtype)
                )
                loaded_model = loaded_model.to(device=cpu_device)
                loaded_model = loaded_model.to(dtype=cpu_dtype)
                if hasattr(loaded_model, "eval"):
                    loaded_model.eval()
            if loaded_tokenizer is None:
                loaded_tokenizer = resolved_tokenizer_cls.from_pretrained(model_name)
            active_device = cpu_device
            active_dtype = cpu_dtype
        else:
            active_device = target_device
            active_dtype = target_dtype
    else:
        # CPU path: never touch torch.cuda.*
        active_dtype = gpu_scheduler.select_torch_cpu_dtype(torch)
        active_device = torch.device("cpu")
        print(
            f"Loading open LLM model ({model_name} on cpu in {active_dtype}, "
            f"reason={decision.reason})..."
        )
        loaded_model = resolved_model_cls.from_pretrained(
            model_name, **_from_pretrained_dtype_kwargs(active_dtype)
        )
        loaded_model = loaded_model.to(active_device)
        if hasattr(loaded_model, "eval"):
            loaded_model.eval()
        loaded_tokenizer = resolved_tokenizer_cls.from_pretrained(model_name)

    _runtime.model = loaded_model
    _runtime.tokenizer = loaded_tokenizer
    _runtime.device = active_device
    _runtime.dtype = active_dtype
    _runtime.manager = mgr
    _runtime.decision = decision
    _runtime.initialized = True
    model = loaded_model
    tokenizer = loaded_tokenizer
    print(f"Model loaded successfully on {active_device} ({active_dtype}).")
    return _runtime


def _init_model(
    manager=None,
    model_cls=None,
    tokenizer_cls=None,
    force: bool = True,
) -> _LLMRuntime:
    """Thread-safe model initializer (eager at startup unless AI_LAZY_LOAD_MODEL=true)."""
    with llm_lock:
        return _init_model_locked(
            manager=manager,
            model_cls=model_cls,
            tokenizer_cls=tokenizer_cls,
            force=force,
        )


def _ensure_model_loaded(timeout: float | None = 120.0) -> _LLMRuntime | None:
    if timeout is None:
        acquired = llm_lock.acquire()
    else:
        acquired = llm_lock.acquire(timeout=timeout)
    if not acquired:
        return None
    try:
        if _runtime.initialized and _runtime.model is not None and _runtime.tokenizer is not None:
            return _runtime
        return _init_model_locked(force=False)
    finally:
        llm_lock.release()


def get_gpu_status() -> Dict[str, Any]:
    """Return JSON-serializable GPU scheduler telemetry combined with active model dtype."""
    mgr = _runtime.manager if _runtime.manager is not None else gpu_scheduler.get_default_manager()
    status = dict(mgr.status_dict())
    if _runtime.initialized and _runtime.device is not None:
        status["device"] = _runtime.device.type
    if _runtime.dtype is None:
        status["dtype"] = "uninitialized"
    else:
        status["dtype"] = str(_runtime.dtype).replace("torch.", "")
    return status


def _run_generate(
    active_model: Any,
    active_tokenizer: Any,
    formatted_prompt: str,
    active_device: torch.device,
) -> str:
    """Run direct model.generate() without transformers.pipeline and decode only new tokens."""
    inputs = None
    output_ids = None
    new_tokens = None
    try:
        inputs = active_tokenizer(formatted_prompt, return_tensors="pt")
        if hasattr(inputs, "to"):
            inputs = inputs.to(active_device)
        else:
            inputs = {
                k: v.to(active_device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        input_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            output_ids = active_model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.1,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=active_tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][input_len:]
        return active_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    finally:
        del inputs, output_ids, new_tokens


if os.environ.get("AI_LAZY_LOAD_MODEL", "false").lower() != "true":
    _init_model(force=True)

_RECOMMENDATION_KEYS = ("clothing", "activities", "travel", "custom_advice")
_ALLOWED_CITY_PUNCT = frozenset({" ", ",", ".", "-", "'", "\u2019", "_"})

# Fixed synthetic few-shot examples (schema & tone only — never leak target city or values)
_FEW_SHOT_EXAMPLES = {
    "temperature": (
        "- City: Austin\n"
        "- Weather variable: temperature\n"
        "- Weekly Average: 33.4°C\n"
        "- Physical Forecast Baseline: 29.8°C\n"
        "- ML vs. Physical Forecast Difference: +3.6°C",
        """{
  "summary": "Austin is experiencing a warm spell with average temperatures at 33.4°C, which is 3.6°C above the physical forecast baseline.",
  "highlights": [
    "Mean temperatures average 33.4°C compared to the 29.8°C physical forecast baseline.",
    "A +3.6°C ML vs. physical forecast difference signals elevated daytime heat stress."
  ],
  "recommendations": {
    "clothing": [
      "Wear lightweight, breathable light-colored cotton or linen clothing.",
      "Use sun protection including a hat and UV-blocking sunglasses outdoors."
    ],
    "activities": [
      "Schedule strenuous outdoor exercise for early morning or evening hours.",
      "Take regular hydration breaks and seek shaded or cooled indoor areas."
    ],
    "travel": [
      "Check vehicle cooling systems and tire pressure before long trips.",
      "Carry drinking water and never leave passengers or pets in parked vehicles."
    ],
    "custom_advice": [
      "Grid load management: Set thermostats to 24-26°C to reduce peak demand.",
      "Irrigate crops during evening hours to minimize evaporative water loss."
    ]
  }
}""",
    ),
    "humidity": (
        "- City: Miami\n"
        "- Weather variable: humidity\n"
        "- Weekly Average: 81.2%\n"
        "- Physical Forecast Baseline: 74.0%\n"
        "- ML vs. Physical Forecast Difference: +7.2%",
        """{
  "summary": "Miami is seeing elevated humidity averaging 81.2%, which is 7.2% above the physical forecast baseline.",
  "highlights": [
    "Relative humidity averages 81.2% across the 7-day window.",
    "A +7.2% ML vs. physical forecast difference increases perceived mugginess."
  ],
  "recommendations": {
    "clothing": [
      "Wear breathable, moisture-wicking fabrics to assist evaporative cooling.",
      "Keep dry spare layers available for extended outdoor tasks."
    ],
    "activities": [
      "Reduce outdoor workout intensity when muggy conditions feel oppressive.",
      "Increase fluid and electrolyte intake during physical exertion."
    ],
    "travel": [
      "Use vehicle defoggers and AC to prevent windshield condensation.",
      "Reduce speed if dense coastal mist or haze lowers visibility."
    ],
    "custom_advice": [
      "Operate indoor dehumidifiers and maintain ventilation to curb mildew risk.",
      "Inspect moisture-sensitive crops for early signs of fungal growth."
    ]
  }
}""",
    ),
    "precipitation": (
        "- City: Seattle\n"
        "- Weather variable: precipitation\n"
        "- Weekly Average: 6.4mm\n"
        "- Physical Forecast Baseline: 3.1mm\n"
        "- ML vs. Physical Forecast Difference: +3.3mm",
        """{
  "summary": "Seattle expects wet conditions averaging 6.4mm daily, exceeding the 3.1mm physical forecast baseline by 3.3mm.",
  "highlights": [
    "Daily precipitation averages 6.4mm over the forecast horizon.",
    "A +3.3mm ML vs. physical forecast difference indicates recurring rain periods."
  ],
  "recommendations": {
    "clothing": [
      "Wear a waterproof hooded jacket and water-resistant footwear.",
      "Carry a sturdy wind-resistant umbrella for commutes."
    ],
    "activities": [
      "Prepare indoor alternatives for scheduled outdoor events.",
      "Avoid muddy trails or low-lying paths near swollen streams."
    ],
    "travel": [
      "Increase following distance and reduce speed on wet roadways.",
      "Avoid driving through standing water in underpasses."
    ],
    "custom_advice": [
      "Clear storm drains and roof gutters to prevent localized waterlogging.",
      "Verify field drainage channels to protect crops from oversaturation."
    ]
  }
}""",
    ),
    "wind_radiation": (
        "- City: Chicago\n"
        "- Weather variable: wind_radiation\n"
        "- Weekly Average Wind Speed: 34.5km/h\n"
        "- Physical Forecast Baseline (Wind Speed): 24.0km/h\n"
        "- ML vs. Physical Forecast Difference (Wind Speed): +10.5km/h\n"
        "- Weekly Average Solar Radiation: 21.8MJ/m²\n"
        "- Physical Forecast Baseline (Solar Radiation): 18.5MJ/m²\n"
        "- ML vs. Physical Forecast Difference (Solar Radiation): +3.3MJ/m²",
        """{
  "summary": "Chicago is expecting brisk winds averaging 34.5km/h (+10.5km/h vs. the 24.0km/h physical forecast baseline) alongside strong solar radiation averaging 21.8MJ/m² (+3.3MJ/m² vs. baseline).",
  "highlights": [
    "Average wind speeds reach 34.5km/h across the 7-day period (+10.5km/h vs. physical baseline).",
    "Shortwave solar radiation averages 21.8MJ/m², supporting strong midday sun exposure and PV generation."
  ],
  "recommendations": {
    "clothing": [
      "Wear a fitted windbreaker and secure hats or loose accessories.",
      "Use UV-blocking sunglasses and SPF 30+ sunscreen to protect from windblown dust and strong midday sun."
    ],
    "activities": [
      "Avoid lingering beneath large aging trees or temporary structures.",
      "Limit direct sun exposure during peak midday irradiance and adjust exposed lakeshore plans."
    ],
    "travel": [
      "Keep a firm grip on the steering wheel on exposed highways and bridges.",
      "Use sun visors for glare and watch for blown debris on roadways."
    ],
    "custom_advice": [
      "Secure loose outdoor furniture, signage, and construction materials.",
      "Expect strong combined wind turbine and solar PV generation capacity across regional grids."
    ]
  }
}""",
    ),
}


def sanitize_city_name(city: Any, max_length: int = 100) -> str:
    """Sanitize city/location strings before interpolating them into LLM prompts."""
    if not isinstance(city, str):
        return "Unknown City"
    safe_chars: List[str] = []
    for ch in city:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M", "N") or ch in _ALLOWED_CITY_PUNCT:
            safe_chars.append(ch)
        else:
            safe_chars.append(" ")
    cleaned = re.sub(r"\s+", " ", "".join(safe_chars)).strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].strip()
    return cleaned or "Unknown City"


def _extract_finite_float(value: Any) -> float | None:
    """Parse a finite numeric float, returning None for None/bool/NaN/Inf/unparseable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _extract_finite_series(ml_data: List[Dict[str, Any]], key: str) -> List[float]:
    """Extract all finite float values for a key, excluding missing/non-finite entries."""
    vals: List[float] = []
    for item in ml_data:
        if not isinstance(item, dict):
            continue
        num = _extract_finite_float(item.get(key))
        if num is not None:
            vals.append(num)
    return vals


_LEAKED_EXAMPLE_CITIES = ("austin", "miami", "seattle", "chicago")
_HOT_CLOTHING_RE = re.compile(
    r"\b(?:linen|light-colored cotton|lightweight cotton|lightweight,\s*breathable|stay cool|heat exhaustion|heatstroke|peak mid-?day heat|thermostats to 2[4-6]|indoor cooling to 2[4-6]|set ac to|cooled indoor areas|vehicle cooling(?: systems)?|vehicle coolant|parked (?:vehicles|cars)|evaporative (?:water )?loss)\b",
    re.IGNORECASE,
)
_COLD_CLOTHING_RE = re.compile(
    r"\b(?:heavy winter|winter (?:coat|jacket|gear)|insulated (?:coat|jacket|gloves|boots)|parka|fleece|down jacket|thermal\s+(?:base|layer|layers|underwear|wear|socks|shirt|top|bottoms|pants|leggings|tights|gear)|wool coat|scarf|beanie)\b",
    re.IGNORECASE,
)


def _contains_leaked_example_city(text: str, target_city: str) -> bool:
    """Return True if text mentions a few-shot example city not matching the target city."""
    lowered_target = target_city.lower()
    for example_city in _LEAKED_EXAMPLE_CITIES:
        if example_city in lowered_target:
            continue
        if re.search(rf"\b{re.escape(example_city)}\b", text, re.IGNORECASE):
            return True
    return False


def _has_thermal_contradiction(
    field_type: str, avg_val: float | None, recommendations: Dict[str, List[str]]
) -> bool:
    """Detect obvious hot/cold advice contradictions across all recommendation buckets."""
    if field_type != "temperature" or avg_val is None:
        return False
    joined = " ".join(
        item for k in _RECOMMENDATION_KEYS for item in recommendations.get(k, [])
    )
    if avg_val <= 10.0 and _HOT_CLOTHING_RE.search(joined):
        return True
    if avg_val >= 28.0 and _COLD_CLOTHING_RE.search(joined):
        return True
    return False


def _guard_parsed_insights(
    parsed: Dict[str, Any],
    safe_city: str,
    field_type: str,
    avg_val: float | None,
    fallback_summary: str,
    fallback_highlights: List[str],
    fallback_recs: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Strip leaked few-shot example cities and thermal clothing contradictions."""
    summary = parsed["summary"]
    highlights = list(parsed["highlights"])
    recs = {k: list(v) for k, v in parsed["recommendations"].items()}

    if _contains_leaked_example_city(summary, safe_city) or any(
        _contains_leaked_example_city(h, safe_city) for h in highlights
    ):
        print(f"[insights] Replaced summary/highlights due to example-city leakage for {safe_city}")
        return {
            "summary": fallback_summary,
            "highlights": list(fallback_highlights),
            "recommendations": {k: list(fallback_recs[k]) for k in _RECOMMENDATION_KEYS},
        }

    for k in _RECOMMENDATION_KEYS:
        if any(_contains_leaked_example_city(item, safe_city) for item in recs[k]):
            recs[k] = list(fallback_recs[k])

    if _has_thermal_contradiction(field_type, avg_val, recs):
        print(f"[insights] Replaced recommendations due to thermal contradiction for {safe_city} ({avg_val:.1f}°C)")
        recs = {k: list(fallback_recs[k]) for k in _RECOMMENDATION_KEYS}

    return {
        "summary": summary,
        "highlights": highlights,
        "recommendations": recs,
    }


def _include_radiation_in_signature() -> bool:
    raw = os.environ.get("AI_INCLUDE_RAD_SIGNATURE", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_forecast_signature(type_name: str, ml_list: List[Dict[str, Any]]) -> str:
    if not isinstance(ml_list, list) or not ml_list:
        return ""
    normalized_type = type_name.replace("-", "_").lower().strip()

    if normalized_type == "wind_radiation":
        wind_vals = [
            f"{round(v, 2) + 0.0}"
            for v in _extract_finite_series(ml_list, "ml_pred_wind_speed")
        ]
        rad_vals = [
            f"{round(v, 2) + 0.0}"
            for v in _extract_finite_series(ml_list, "ml_pred_shortwave_radiation")
        ]
        if not wind_vals and not rad_vals:
            return ""
        if _include_radiation_in_signature() and rad_vals:
            return f"{','.join(wind_vals)}|rad:{','.join(rad_vals)}"
        return ",".join(wind_vals)

    keys_map = {
        "temperature": "ml_pred",
        "humidity": "ml_pred_humidity",
        "precipitation": "ml_pred_precipitation",
    }
    key = keys_map.get(normalized_type)
    if key is None:
        return ""
    vals = [f"{round(v, 2) + 0.0}" for v in _extract_finite_series(ml_list, key)]
    return ",".join(vals)


def clean_json_output(text: str) -> str:
    """Strip surrounding whitespace and markdown code fences without truncating JSON."""
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-len("```")].strip()
    return cleaned.strip()


def _decode_first_json_object(text: str) -> Dict[str, Any] | None:
    """Decode the first complete JSON object starting at the first '{', ignoring trailing prose."""
    first_brace = text.find("{")
    if first_brace == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text, first_brace)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _repair_truncated_json(text: str) -> Dict[str, Any] | None:
    """Recover truncated JSON using a string-aware LIFO nesting stack."""
    first_brace = text.find("{")
    if first_brace == -1:
        return None
    base = text[first_brace:]

    def _close_candidate(candidate: str) -> Dict[str, Any] | None:
        stack: List[str] = []
        in_string = False
        escape = False
        for ch in candidate:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    stack.append("}")
                elif ch == "[":
                    stack.append("]")
                elif ch in ("}", "]"):
                    if stack and stack[-1] == ch:
                        stack.pop()
                    else:
                        return None
        repaired = candidate
        if in_string:
            if escape:
                repaired = repaired[:-1]
            repaired += '"'
        closed = repaired + "".join(reversed(stack))
        try:
            obj, _ = json.JSONDecoder().raw_decode(closed, 0)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    # Normalize incomplete trailing escape/quote first so trailing punctuation checks work
    in_str = False
    esc = False
    for ch in base:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True

    cand = base
    if in_str:
        if esc:
            cand = cand[:-1]
        cand += '"'

    # Attempt 1: strip trailing commas and close in exact LIFO reverse order
    trimmed = cand.rstrip()
    while trimmed.endswith(","):
        trimmed = trimmed[:-1].rstrip()
    res = _close_candidate(trimmed)
    if res is not None:
        return res

    # Attempt 2: strip dangling object `"key":` or `"key"` left by mid-property truncation
    cand2 = re.sub(r',\s*"(?:\\.|[^"\\])*"\s*:\s*$', "", trimmed)
    cand2 = re.sub(r',\s*"(?:\\.|[^"\\])*"\s*$', "", cand2)
    cand2 = re.sub(r'\{\s*"(?:\\.|[^"\\])*"\s*:\s*$', "{", cand2)
    cand2 = re.sub(r'\{\s*"(?:\\.|[^"\\])*"\s*$', "{", cand2)
    cand2 = cand2.rstrip()
    while cand2.endswith(","):
        cand2 = cand2[:-1].rstrip()
    res = _close_candidate(cand2)
    if res is not None:
        return res

    # Attempt 3: back off to previous commas (handles truncated numbers/literals)
    backoff = trimmed
    for _ in range(5):
        last_comma = backoff.rfind(",")
        if last_comma == -1:
            break
        backoff = backoff[:last_comma].rstrip()
        res = _close_candidate(backoff)
        if res is not None:
            return res

    return None


def _unescape_json_string(raw: str) -> str:
    """Decode JSON string escapes safely."""
    try:
        return json.loads(f'"{raw}"')
    except Exception:
        return raw.replace('\\"', '"').replace("\\\\", "\\")


def _extract_json_string_field(text: str, field: str) -> str | None:
    """Extract a single JSON string property, respecting escaped quotes."""
    m = re.search(rf'"{re.escape(field)}"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if not m:
        return None
    val = _unescape_json_string(m.group(1)).strip()
    return val or None


def _extract_list(text: str, field: str) -> List[str]:
    """Extract quoted JSON strings from an array field without splitting on commas."""
    m = re.search(
        rf'"{re.escape(field)}"\s*:\s*\[((?:[^\]"]|"(?:\\.|[^"\\])*")*)(?:\]|$)',
        text,
    )
    if not m:
        return []
    array_body = m.group(1)
    items: List[str] = []
    for raw_item in re.findall(r'"((?:\\.|[^"\\])*)"', array_body):
        decoded = _unescape_json_string(raw_item).strip()
        if decoded:
            items.append(decoded)
    return items


def _coerce_str_list(value: Any) -> List[str]:
    """Coerce a string or list of strings into a clean non-empty list[str], rejecting invalid elements."""
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        result: List[str] = []
        for item in value:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    result.append(stripped)
        return result
    return []


def _validate_and_coerce_insights(
    parsed: Any,
    fallback_summary: str,
    fallback_highlights: List[str],
    fallback_recs: Dict[str, List[str]],
) -> Dict[str, Any] | None:
    """
    Enforce strict insights schema:
      - summary: non-empty str
      - highlights: non-empty list[str]
      - recommendations[k]: non-empty list[str] for every required key
    Falls back per invalid field to the provided fallback values.
    """
    if not isinstance(parsed, dict):
        return None

    raw_summary = parsed.get("summary")
    summary = raw_summary.strip() if isinstance(raw_summary, str) and raw_summary.strip() else None
    highlights = _coerce_str_list(parsed.get("highlights"))
    raw_recs = parsed.get("recommendations") if isinstance(parsed.get("recommendations"), dict) else {}
    coerced_recs = {k: _coerce_str_list(raw_recs.get(k)) for k in _RECOMMENDATION_KEYS}

    has_any_valid = bool(summary or highlights or any(coerced_recs.values()))
    if not has_any_valid:
        return None

    return {
        "summary": summary if summary else fallback_summary,
        "highlights": highlights if highlights else list(fallback_highlights),
        "recommendations": {
            k: coerced_recs[k] if coerced_recs[k] else list(fallback_recs[k])
            for k in _RECOMMENDATION_KEYS
        },
    }


def _parse_llm_response(
    raw_text: str,
    fallback_summary: str,
    fallback_highlights: List[str],
    fallback_recs: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Parse raw LLM text into a strictly validated insights object."""
    cleaned_result = clean_json_output(raw_text)

    parsed_data = _decode_first_json_object(cleaned_result)
    if parsed_data is None:
        print("Direct JSON parse failed. Attempting string-aware LIFO truncation repair.")
        parsed_data = _repair_truncated_json(cleaned_result)

    if parsed_data is None:
        print("LIFO JSON repair failed. Attempting regex recovery.")
        summary = _extract_json_string_field(cleaned_result, "summary")
        highlights = _extract_list(cleaned_result, "highlights")
        recs_extracted: Dict[str, List[str]] = {}
        for k in _RECOMMENDATION_KEYS:
            items = _extract_list(cleaned_result, k)
            if not items:
                single = _extract_json_string_field(cleaned_result, k)
                if single:
                    items = [single]
            recs_extracted[k] = items

        if summary or highlights or any(recs_extracted.values()):
            parsed_data = {
                "summary": summary,
                "highlights": highlights,
                "recommendations": recs_extracted,
            }

    validated = _validate_and_coerce_insights(
        parsed_data,
        fallback_summary=fallback_summary,
        fallback_highlights=fallback_highlights,
        fallback_recs=fallback_recs,
    )
    if validated is not None:
        return validated

    return {
        "summary": fallback_summary,
        "highlights": list(fallback_highlights),
        "recommendations": {k: list(fallback_recs[k]) for k in _RECOMMENDATION_KEYS},
    }


def _unavailable_response() -> Dict[str, Any]:
    return {
        "summary": "No forecast data was available for analysis.",
        "highlights": ["Data unavailable"],
        "recommendations": {
            "clothing": ["Bring standard seasonal clothing"],
            "activities": ["Check real-time weather details"],
            "travel": ["Standard caution"],
            "custom_advice": ["No specific sector suggestions available"],
        },
    }


def _build_fallback_copy(
    field_type: str,
    avg_val: float | None,
    api_avg: float | None,
    diff_val: float,
    unit: str,
    rad_avg: float | None = None,
    api_rad_avg: float | None = None,
    rad_diff: float | None = None,
) -> tuple[str, List[str]]:
    """Build consistent fallback summary and highlights using Physical Forecast Baseline terminology."""
    if field_type == "wind_radiation":
        if avg_val is not None and api_avg is not None and rad_avg is not None and api_rad_avg is not None and rad_diff is not None:
            summary = (
                f"The 7-day forecast indicates an average wind speed of {avg_val:.1f}km/h "
                f"(physical forecast baseline: {api_avg:.1f}km/h, ML vs. physical forecast difference: {diff_val:+.1f}km/h) "
                f"and average shortwave solar radiation of {rad_avg:.1f}MJ/m² "
                f"(physical forecast baseline: {api_rad_avg:.1f}MJ/m², ML vs. physical forecast difference: {rad_diff:+.1f}MJ/m²)."
            )
            highlights = [
                f"Wind speed averages {avg_val:.1f}km/h compared to a {api_avg:.1f}km/h physical forecast baseline ({diff_val:+.1f}km/h).",
                f"Shortwave solar radiation averages {rad_avg:.1f}MJ/m² compared to a {api_rad_avg:.1f}MJ/m² physical forecast baseline ({rad_diff:+.1f}MJ/m²).",
            ]
            return summary, highlights
        if avg_val is not None and api_avg is not None:
            summary = (
                f"The 7-day forecast indicates a weekly average wind speed of {avg_val:.1f}km/h, "
                f"compared to a physical forecast baseline of {api_avg:.1f}km/h "
                f"(ML vs. physical forecast difference: {diff_val:+.1f}km/h)."
            )
            highlights = [
                f"Physical forecast baseline suggests average wind speed of {api_avg:.1f}km/h.",
                f"AI prediction estimates average wind speed of {avg_val:.1f}km/h ({diff_val:+.1f}km/h vs. physical forecast baseline).",
            ]
            return summary, highlights
        if rad_avg is not None and api_rad_avg is not None and rad_diff is not None:
            summary = (
                f"The 7-day forecast indicates average shortwave solar radiation of {rad_avg:.1f}MJ/m², "
                f"compared to a physical forecast baseline of {api_rad_avg:.1f}MJ/m² "
                f"(ML vs. physical forecast difference: {rad_diff:+.1f}MJ/m²)."
            )
            highlights = [
                f"Physical forecast baseline suggests average solar radiation of {api_rad_avg:.1f}MJ/m².",
                f"AI prediction estimates average solar radiation of {rad_avg:.1f}MJ/m² ({rad_diff:+.1f}MJ/m² vs. physical forecast baseline).",
            ]
            return summary, highlights

    summary = (
        f"The 7-day weather forecast indicates a weekly average {field_type} of {avg_val:.1f}{unit}, "
        f"compared to a physical forecast baseline of {api_avg:.1f}{unit} "
        f"(ML vs. physical forecast difference: {diff_val:+.1f}{unit})."
    )
    highlights = [
        f"Physical forecast baseline suggests average {field_type} of {api_avg:.1f}{unit}.",
        f"AI prediction estimates average {field_type} of {avg_val:.1f}{unit} ({diff_val:+.1f}{unit} vs. physical forecast baseline).",
    ]
    return summary, highlights


def generate_insights_llm(city: str, field_type: str, ml_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(ml_data, list) or not ml_data:
        return _unavailable_response()

    safe_city = sanitize_city_name(city)
    field_type = field_type.replace("-", "_").lower().strip()

    rad_avg: float | None = None
    api_rad_avg: float | None = None
    rad_diff: float | None = None

    if field_type == "temperature":
        ml_vals = _extract_finite_series(ml_data, "ml_pred")
        api_vals = _extract_finite_series(ml_data, "temp_mean")
        unit = "°C"
    elif field_type == "humidity":
        ml_vals = _extract_finite_series(ml_data, "ml_pred_humidity")
        api_vals = _extract_finite_series(ml_data, "humidity_mean")
        unit = "%"
    elif field_type == "precipitation":
        ml_vals = _extract_finite_series(ml_data, "ml_pred_precipitation")
        api_vals = _extract_finite_series(ml_data, "precipitation")
        unit = "mm"
    else:  # wind_radiation
        ml_vals = _extract_finite_series(ml_data, "ml_pred_wind_speed")
        api_vals = _extract_finite_series(ml_data, "wind_speed")
        ml_rad_vals = _extract_finite_series(ml_data, "ml_pred_shortwave_radiation")
        api_rad_vals = _extract_finite_series(ml_data, "shortwave_radiation")
        unit = "km/h"
        if ml_rad_vals:
            rad_avg = sum(ml_rad_vals) / len(ml_rad_vals)
            api_rad_avg = (sum(api_rad_vals) / len(api_rad_vals)) if api_rad_vals else rad_avg
            rad_diff = rad_avg - api_rad_avg

    if field_type == "wind_radiation":
        if not ml_vals and rad_avg is None:
            return _unavailable_response()
        avg_val: float | None = (sum(ml_vals) / len(ml_vals)) if ml_vals else None
        api_avg: float | None = (
            ((sum(api_vals) / len(api_vals)) if api_vals else avg_val)
            if avg_val is not None
            else None
        )
        diff_val = (avg_val - api_avg) if (avg_val is not None and api_avg is not None) else 0.0
    else:
        if not ml_vals:
            return _unavailable_response()
        avg_val = sum(ml_vals) / len(ml_vals)
        api_avg = (sum(api_vals) / len(api_vals)) if api_vals else avg_val
        diff_val = avg_val - api_avg

    rich_recs = get_rich_recommendations(
        field_type,
        avg_val,
        diff_val,
        unit,
        rad_avg=rad_avg,
        rad_diff=rad_diff,
    )
    fallback_summary, fallback_highlights = _build_fallback_copy(
        field_type,
        avg_val,
        api_avg,
        diff_val,
        unit,
        rad_avg=rad_avg,
        api_rad_avg=api_rad_avg,
        rad_diff=rad_diff,
    )

    example_input, example_output = _FEW_SHOT_EXAMPLES.get(
        field_type, _FEW_SHOT_EXAMPLES["wind_radiation"]
    )

    if field_type == "wind_radiation":
        metric_lines = [
            f"- City: {safe_city}",
            f"- Weather variable: {field_type}",
        ]
        if avg_val is not None and api_avg is not None:
            metric_lines.extend([
                f"- Weekly Average Wind Speed: {avg_val:.1f}km/h",
                f"- Physical Forecast Baseline (Wind Speed): {api_avg:.1f}km/h",
                f"- ML vs. Physical Forecast Difference (Wind Speed): {diff_val:+.1f}km/h",
            ])
        if rad_avg is not None and api_rad_avg is not None and rad_diff is not None:
            metric_lines.extend([
                f"- Weekly Average Solar Radiation: {rad_avg:.1f}MJ/m²",
                f"- Physical Forecast Baseline (Solar Radiation): {api_rad_avg:.1f}MJ/m²",
                f"- ML vs. Physical Forecast Difference (Solar Radiation): {rad_diff:+.1f}MJ/m²",
            ])
        metrics_block = "\n".join(metric_lines)
    else:
        metrics_block = (
            f"- City: {safe_city}\n"
            f"- Weather variable: {field_type}\n"
            f"- Weekly Average: {avg_val:.1f}{unit}\n"
            f"- Physical Forecast Baseline: {api_avg:.1f}{unit}\n"
            f"- ML vs. Physical Forecast Difference: {diff_val:+.1f}{unit}"
        )

    prompt = f"""You are a professional weather forecaster and meteorologist. Write a detailed weather analysis and practical recommendations specifically tailored to the actual forecast values below (do NOT copy numbers or advice from the example when conditions differ):
{metrics_block}

Output your response STRICTLY as a single JSON object matching the schema shown in the example below. Do not output any markdown code block formatting or explanations outside the JSON.

Example Input:
{example_input}

Example Output (JSON only):
{example_output}

Response for {safe_city} (JSON only, no markdown blocks, no extra text):"""

    messages = [
        {
            "role": "system",
            "content": "You are a professional weather analyst. You output responses strictly in JSON format. Do not write markdown blocks or explanation outside the JSON.",
        },
        {"role": "user", "content": prompt},
    ]

    try:
        acquired = llm_lock.acquire(timeout=120.0)
        if not acquired:
            print(f"[insights] LLM lock timeout for {safe_city} ({field_type}), falling back to recommendations.")
            return {
                "summary": fallback_summary,
                "highlights": fallback_highlights,
                "recommendations": rich_recs,
            }
        try:
            if not (_runtime.initialized and _runtime.model is not None and _runtime.tokenizer is not None):
                runtime = _init_model_locked(force=False)
            else:
                runtime = _runtime

            formatted_prompt = runtime.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            oom_fallback = False
            result = ""
            try:
                result = _run_generate(
                    runtime.model,
                    runtime.tokenizer,
                    formatted_prompt,
                    runtime.device,
                )
            except Exception as exc:
                if gpu_scheduler.is_cuda_oom_error(exc, torch_mod=torch, device_type=runtime.device.type):
                    print(
                        f"[insights] CUDA OOM during generation for {safe_city} ({field_type}); "
                        "migrating to CPU and retrying once."
                    )
                    oom_fallback = True
                else:
                    raise

            if oom_fallback:
                # Strictly outside the except block so traceback references to CUDA tensors are freed.
                _fallback_runtime_to_cpu(runtime, reason="cuda_oom")
                if runtime.model is None or not runtime.initialized:
                    runtime = _init_model_locked(force=False)
                result = _run_generate(
                    runtime.model,
                    runtime.tokenizer,
                    formatted_prompt,
                    runtime.device,
                )
        finally:
            llm_lock.release()

        parsed = _parse_llm_response(result, fallback_summary, fallback_highlights, rich_recs)
        return _guard_parsed_insights(
            parsed,
            safe_city=safe_city,
            field_type=field_type,
            avg_val=avg_val,
            fallback_summary=fallback_summary,
            fallback_highlights=fallback_highlights,
            fallback_recs=rich_recs,
        )
    except Exception as e:
        print(f"LLM generation or JSON parsing failed for {safe_city} ({field_type}): {e}")

    return {
        "summary": fallback_summary,
        "highlights": fallback_highlights,
        "recommendations": rich_recs,
    }
