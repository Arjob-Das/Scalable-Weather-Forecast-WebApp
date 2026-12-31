#!/usr/bin/env python3
"""Render templated k8s/*.yaml manifests with deterministic CI values.

Substitutes all `__TOKEN__` placeholders used by deploy.sh / deploy.ps1 so
kubeconform and kubectl schema validation can run in CI without a live cluster.
Exits non-zero if any unreplaced `__TOKEN__` placeholder remains.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

CI_PLACEHOLDER_VALUES: dict[str, str] = {
    "__WORKSPACE_ROOT__": "/workspace",
    "__CORS_ALLOWED_ORIGINS__": "http://localhost:30000,http://127.0.0.1:30000",
    "__POSTGRES_CPU_LIMIT__": "500m",
    "__BACKEND_CPU_LIMIT__": "500m",
    "__ML_CPU_LIMIT__": "2000m",
    "__ML_BG_CPU_LIMIT__": "1000m",
    "__ML_TORCH_THREADS__": "2",
    "__ML_BG_TORCH_THREADS__": "1",
    "__AI_CPU_LIMIT__": "1500m",
    "__AI_MEM_LIMIT__": "1536Mi",
    "__AI_TORCH_THREADS__": "2",
    "__AI_BG_CPU_LIMIT__": "1000m",
    "__AI_BG_MEM_LIMIT__": "1536Mi",
    "__AI_BG_TORCH_THREADS__": "1",
}

UNREPLACED_TOKEN_RE = re.compile(r"__[A-Z0-9_]+__")


def render_manifest_text(text: str, replacements: dict[str, str] | None = None) -> tuple[str, list[str]]:
    """Substitute known placeholders and return (rendered_text, unreplaced_tokens)."""
    mapping = replacements if replacements is not None else CI_PLACEHOLDER_VALUES
    rendered = text
    for token, value in mapping.items():
        rendered = rendered.replace(token, value)
    leftover = sorted(set(UNREPLACED_TOKEN_RE.findall(rendered)))
    return rendered, leftover


def render_directory(src_dir: Path, out_dir: Path) -> list[Path]:
    """Render all *.yaml / *.yml manifests in src_dir into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests = sorted(list(src_dir.glob("*.yaml")) + list(src_dir.glob("*.yml")))
    if not manifests:
        raise FileNotFoundError(f"No Kubernetes manifests found in {src_dir}")

    rendered_paths: list[Path] = []
    errors: list[str] = []
    for manifest in manifests:
        raw = manifest.read_text(encoding="utf-8")
        rendered, leftover = render_manifest_text(raw)
        if leftover:
            errors.append(f"{manifest}: unreplaced placeholder(s): {', '.join(leftover)}")
        target = out_dir / manifest.name
        target.write_text(rendered, encoding="utf-8")
        rendered_paths.append(target)

    if errors:
        raise ValueError("\n".join(errors))
    return rendered_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render k8s manifests for CI validation.")
    parser.add_argument("--src", type=Path, default=Path("k8s"), help="Source k8s manifest directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for rendered manifests")
    args = parser.parse_args(argv)

    try:
        rendered = render_directory(args.src, args.out)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Rendered {len(rendered)} Kubernetes manifests to {args.out}:")
    for path in rendered:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
