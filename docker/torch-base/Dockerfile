# syntax=docker/dockerfile:1.4
# ============================================================
# Shared PyTorch Base Image (CPU or CUDA)
# Build from repository root context:
#   docker build -f docker/torch-base/Dockerfile \
#     --build-arg USE_CUDA=false \
#     --build-arg TORCH_VARIANT=cpu \
#     -t scalable-weather-app/torch-base:cpu .
#   docker build -f docker/torch-base/Dockerfile \
#     --build-arg USE_CUDA=true \
#     --build-arg TORCH_VARIANT=cuda \
#     --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
#     -t scalable-weather-app/torch-base:cuda .
# ============================================================
FROM python:3.12-slim

ARG USE_CUDA=false
ARG TORCH_VARIANT=cpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_SPEC=torch>=2.16.0
ARG NVIDIA_ML_PY_SPEC=nvidia-ml-py>=12.535.0,<14.0.0

LABEL org.scalable-weather-app.torch-variant="${TORCH_VARIANT}"

RUN --mount=type=bind,source=docker/torch-base/pip_cache,target=/tmp/torch_pip_cache,readonly \
    set -eux; \
    python3 -c 'import re, sys; use_cuda, variant, url, torch_spec, nvml_spec = sys.argv[1:6]; \
assert use_cuda in ("true", "false"), f"USE_CUDA must be true or false, got {use_cuda!r}"; \
expected_variant = "cuda" if use_cuda == "true" else "cpu"; \
assert variant == expected_variant, f"USE_CUDA={use_cuda} requires TORCH_VARIANT={expected_variant}, got {variant!r}"; \
assert re.fullmatch(r"torch(?:[<>=!~][^\s]+)?", torch_spec) and "://" not in torch_spec, f"Invalid TORCH_SPEC: {torch_spec!r}"; \
assert (use_cuda != "true") or (re.fullmatch(r"nvidia-ml-py(?:[<>=!~][^\s]+)?", nvml_spec) and "://" not in nvml_spec), f"Invalid NVIDIA_ML_PY_SPEC: {nvml_spec!r}"; \
url_pat = r"https://download\.pytorch\.org/whl/(?:(?:nightly|test)/)?cu[0-9]+/?" if use_cuda == "true" else r"https://download\.pytorch\.org/whl/(?:(?:nightly|test)/)?cpu/?"; \
assert re.fullmatch(url_pat, url.lower()), f"Invalid TORCH_INDEX_URL for USE_CUDA={use_cuda}: {url!r}"' \
        "${USE_CUDA}" "${TORCH_VARIANT}" "${TORCH_INDEX_URL}" "${TORCH_SPEC}" "${NVIDIA_ML_PY_SPEC}"; \
    mkdir -p /tmp/torch_filtered_cache; \
    HAS_MATCHING_WHEEL="$(python3 -c 'import glob, os, re, shutil, sys; src, dst, want_cuda = sys.argv[1], sys.argv[2], sys.argv[3] == "true"; matched = False; \
torch_pat = re.compile(r"\+cu[0-9]+(?=[-._]|$)") if want_cuda else re.compile(r"\+cpu(?=[-._]|$)"); \
[shutil.copy2(p, os.path.join(dst, os.path.basename(p))) for p in glob.glob(os.path.join(src, "*.whl")) if not os.path.basename(p).lower().startswith("torch-")]; \
[((matched := True), shutil.copy2(p, os.path.join(dst, os.path.basename(p)))) for p in glob.glob(os.path.join(src, "*.whl")) if os.path.basename(p).lower().startswith("torch-") and torch_pat.search(os.path.basename(p).lower())]; \
print("yes" if matched else "no")' /tmp/torch_pip_cache /tmp/torch_filtered_cache "${USE_CUDA}")"; \
    if [ "${USE_CUDA}" = "true" ]; then \
        if [ "${HAS_MATCHING_WHEEL}" = "yes" ] && \
           pip install --no-cache-dir --no-index --find-links /tmp/torch_filtered_cache -- "${TORCH_SPEC}"; then \
            python3 -c "import torch; assert torch.version.cuda, 'Expected CUDA PyTorch wheel in pip_cache'"; \
        else \
            pip install --no-cache-dir --force-reinstall --index-url "${TORCH_INDEX_URL}" -- "${TORCH_SPEC}"; \
            python3 -c "import torch; assert torch.version.cuda, 'Expected CUDA PyTorch wheel'"; \
        fi; \
        pip install --no-cache-dir --no-index --find-links /tmp/torch_filtered_cache -- "${NVIDIA_ML_PY_SPEC}" || \
        pip install --no-cache-dir --find-links /tmp/torch_filtered_cache -- "${NVIDIA_ML_PY_SPEC}"; \
    else \
        if [ "${HAS_MATCHING_WHEEL}" = "yes" ] && \
           pip install --no-cache-dir --no-index --find-links /tmp/torch_filtered_cache -- "${TORCH_SPEC}"; then \
            python3 -c "import torch; assert not torch.version.cuda and not getattr(torch.version, 'hip', None) and not getattr(torch.version, 'xpu', None), 'Expected CPU-only PyTorch wheel in pip_cache'"; \
        else \
            pip install --no-cache-dir --force-reinstall --index-url "${TORCH_INDEX_URL}" -- "${TORCH_SPEC}"; \
            python3 -c "import torch; assert not torch.version.cuda and not getattr(torch.version, 'hip', None) and not getattr(torch.version, 'xpu', None), 'Expected CPU-only PyTorch wheel'"; \
        fi; \
    fi; \
    rm -rf /tmp/torch_filtered_cache

COPY shared/__init__.py shared/gpu_scheduler.py /tmp/shared_pkg/

RUN set -eux; \
    SITE_PACKAGES="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    mkdir -p "${SITE_PACKAGES}/shared"; \
    cp /tmp/shared_pkg/__init__.py "${SITE_PACKAGES}/shared/__init__.py"; \
    cp /tmp/shared_pkg/gpu_scheduler.py "${SITE_PACKAGES}/shared/gpu_scheduler.py"; \
    printf '%s\n' \
        '"""Top-level alias preserving a single shared.gpu_scheduler module instance."""' \
        'import sys as _sys' \
        'from shared import gpu_scheduler as _impl' \
        '_sys.modules[__name__] = _impl' \
        > "${SITE_PACKAGES}/gpu_scheduler.py"; \
    chmod 0755 "${SITE_PACKAGES}/shared"; \
    chmod 0644 "${SITE_PACKAGES}/shared/__init__.py" "${SITE_PACKAGES}/shared/gpu_scheduler.py" "${SITE_PACKAGES}/gpu_scheduler.py"; \
    python3 -c "import gpu_scheduler, shared.gpu_scheduler; assert gpu_scheduler is shared.gpu_scheduler"; \
    rm -rf /tmp/shared_pkg
