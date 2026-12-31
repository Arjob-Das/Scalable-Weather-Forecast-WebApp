#!/usr/bin/env python3
"""Deterministic PR policy and artifact-hygiene checker.

Blocking checks:
  1. Disallowed model weights / large binary formats (.h5, .pt, .pth, .onnx,
     .parquet, .ckpt, .safetensors, .pkl, .joblib, .db, .sqlite, .exe, etc.)
     unless tracked as a valid Git LFS pointer.
  2. Accidental secret / credential files (.env, k8s/*secret*.yaml, *.pem, *.key).
  3. Newly added or modified files exceeding the raw size threshold (default 10 MiB)
     unless tracked via Git LFS.

Advisory checks (reported in PR comment & job summary, never block merge):
  - Flags sensitive infrastructure, container, workflow, lockfile, and ML changes.
  - Verifies Conventional Commit PR title format (recommended for Release Please).
  - Reminds contributor if no `Closes #<issue>` link is present in PR body.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess

LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"

BANNED_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".h5",
        ".hdf5",
        ".pt",
        ".pth",
        ".onnx",
        ".parquet",
        ".ckpt",
        ".safetensors",
        ".pkl",
        ".pickle",
        ".joblib",
        ".pb",
        ".tflite",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".exe",
        ".bin",
    }
)

SENSITIVE_PATH_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("Dockerfiles & Compose", re.compile(r"(^|/)Dockerfile(\.[^/]+)?$|^docker-compose.*\.ya?ml$")),
    ("Kubernetes Manifests", re.compile(r"^k8s/")),
    ("Deploy & Secret Scripts", re.compile(r"^(deploy\.(sh|ps1)|manage_api_keys\.py)$")),
    (
        "GitHub Workflows & Governance",
        re.compile(r"^\.github/|^release-please-config\.json$|^\.release-please-manifest\.json$"),
    ),
    (
        "Dependency Lockfiles & Manifests",
        re.compile(r"(^|/)(requirements.*\.txt|package(-lock)?\.json|pom\.xml|pyproject\.toml)$"),
    ),
    ("ML/AI Inference & Training Code", re.compile(r"^(ml-service|ai-service)/.*\.py$")),
]

SECRET_FILE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(^|/)\.env($|\.(?!example$))"),
    re.compile(r"^k8s/.*secret.*\.ya?ml$", re.IGNORECASE),
    re.compile(r"\.(pem|key|p12|pfx)$", re.IGNORECASE),
    re.compile(r"(^|/)(id_rsa|id_ed25519)$"),
]

CONVENTIONAL_TITLE_RE = re.compile(
    r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-zA-Z0-9._/-]+\))?!?: .+"
)

ISSUE_LINK_RE = re.compile(r"\b(close[sd]?|fix(e[sd])?|resolve[sd]?)\s+#\d+", re.IGNORECASE)


@dataclass
class PolicyReport:
    blocked_binaries: list[str] = field(default_factory=list)
    blocked_secrets: list[str] = field(default_factory=list)
    blocked_large_files: list[str] = field(default_factory=list)
    flagged_categories: dict[str, list[str]] = field(default_factory=dict)
    conventional_title_ok: bool | None = None
    issue_link_present: bool | None = None

    @property
    def has_blocking_issues(self) -> bool:
        return bool(self.blocked_binaries or self.blocked_secrets or self.blocked_large_files)


def is_git_lfs_pointer(file_path: Path) -> bool:
    """Return True if regular (non-symlink) file begins with the standard Git LFS pointer header."""
    if file_path.is_symlink():
        return False
    try:
        with file_path.open("rb") as fh:
            head = fh.read(128)
        return head.startswith(LFS_POINTER_HEADER)
    except OSError:
        return False


def get_changed_files(base_sha: str, head_sha: str, repo_root: Path) -> list[str]:
    """Return added, copied, modified, or renamed files on the PR branch (merge-base diff).

    Uses `-c core.quotePath=false` and `-z` NUL-delimited output so non-ASCII UTF-8
    paths, quotes, tabs, and backslashes are never escaped or wrapped in double quotes.
    """
    proc = subprocess.run(
        [
            "git",
            "-c",
            "core.quotePath=false",
            "diff",
            "--name-only",
            "-z",
            "--diff-filter=ACMR",
            f"{base_sha}...{head_sha}",
        ],
        cwd=repo_root,
        text=False,
        capture_output=True,
        check=True,
    )
    return [entry.decode("utf-8", errors="surrogateescape") for entry in proc.stdout.split(b"\x00") if entry]


def evaluate_policy(
    changed_files: list[str],
    repo_root: Path,
    max_file_bytes: int = 10 * 1024 * 1024,
    pr_title: str | None = None,
    pr_body: str | None = None,
) -> PolicyReport:
    report = PolicyReport()

    for rel_path in changed_files:
        norm = rel_path.replace("\\", "/")
        abs_path = repo_root / norm
        suffix = Path(norm).suffix.lower()
        is_regular_file = abs_path.is_file() and not abs_path.is_symlink()

        if any(pat.search(norm) for pat in SECRET_FILE_PATTERNS):
            report.blocked_secrets.append(norm)

        if suffix in BANNED_BINARY_EXTENSIONS:
            if not (is_regular_file and is_git_lfs_pointer(abs_path)):
                report.blocked_binaries.append(norm)

        if is_regular_file and not is_git_lfs_pointer(abs_path):
            size_bytes = abs_path.stat().st_size
            if size_bytes > max_file_bytes:
                size_mb = size_bytes / (1024 * 1024)
                report.blocked_large_files.append(f"{norm} ({size_mb:.1f} MiB)")

        for category, pattern in SENSITIVE_PATH_RULES:
            if pattern.search(norm):
                report.flagged_categories.setdefault(category, []).append(norm)

    if pr_title is not None:
        report.conventional_title_ok = bool(CONVENTIONAL_TITLE_RE.match(pr_title.strip()))

    if pr_body is not None:
        report.issue_link_present = bool(ISSUE_LINK_RE.search(pr_body))

    return report


def render_markdown(report: PolicyReport, pr_title: str | None = None) -> str:
    lines: list[str] = [
        "<!-- pr-policy-guardrails -->",
        "## Automated PR Policy & Artifact Guardrails",
        "",
    ]

    if report.has_blocking_issues:
        lines.append("### :x: Blocking Policy Violations")
        if report.blocked_binaries:
            lines.append(
                "- **Disallowed model weights / binary blobs** "
                "(attach to GitHub Releases or track with Git LFS instead):"
            )
            for item in report.blocked_binaries:
                lines.append(f"  - `{item}`")
        if report.blocked_secrets:
            lines.append("- **Disallowed secret / credential files**:")
            for item in report.blocked_secrets:
                lines.append(f"  - `{item}`")
        if report.blocked_large_files:
            lines.append("- **Files exceeding 10 MiB raw Git limit** (use Git LFS or release assets):")
            for item in report.blocked_large_files:
                lines.append(f"  - `{item}`")
        lines.append("")
    else:
        lines.append("### :white_check_mark: Artifact & Secret Hygiene Passed")
        lines.append(
            "No disallowed model weights (`.h5`, `.pt`, `.pth`, `.onnx`, `.parquet`, etc.), "
            "secret files, or oversized blobs detected."
        )
        lines.append("")

    if report.flagged_categories:
        lines.append("### :mag: Sensitive Paths Touched (Extra Review Recommended)")
        for category, paths in report.flagged_categories.items():
            preview = ", ".join(f"`{p}`" for p in paths[:8])
            if len(paths) > 8:
                preview += f", … (+{len(paths) - 8} more)"
            lines.append(f"- **{category}**: {preview}")
        lines.append("")

    advisories: list[str] = []
    if report.conventional_title_ok is False:
        advisories.append(
            f"- **PR Title**: `{pr_title}` does not match Conventional Commits "
            "(`feat:`, `fix:`, `feat!:`, `chore:`, `ci:`, `docs:`, etc.). "
            "Squash merges on `main` use Conventional Commits to drive Release Please changelogs."
        )
    if report.issue_link_present is False:
        advisories.append(
            "- **Linked Issue**: No `Closes #<issue>` / `Fixes #<issue>` reference detected in the PR description."
        )

    if advisories:
        lines.append("### :memo: Advisory Checks")
        lines.extend(advisories)
        lines.append("")

    lines.append(
        "_Deterministic policy check from `.github/workflows/pr-review.yml`. "
        "Only artifact/secret hygiene blocks merge; path flags and title/issue checks are advisory._"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic PR policy guardrails.")
    parser.add_argument("--base-sha", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--max-file-mb", type=float, default=10.0)
    parser.add_argument("--pr-title", default=None)
    parser.add_argument("--pr-body-file", type=Path, default=None)
    parser.add_argument("--report-md", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    pr_body: str | None = None
    if args.pr_body_file and args.pr_body_file.is_file():
        pr_body = args.pr_body_file.read_text(encoding="utf-8")
    changed = get_changed_files(args.base_sha, args.head_sha, args.repo_root)
    report = evaluate_policy(
        changed_files=changed,
        repo_root=args.repo_root,
        max_file_bytes=int(args.max_file_mb * 1024 * 1024),
        pr_title=args.pr_title,
        pr_body=pr_body,
    )

    md = render_markdown(report, pr_title=args.pr_title)
    if args.report_md:
        args.report_md.write_text(md, encoding="utf-8")
    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                {
                    "has_blocking_issues": report.has_blocking_issues,
                    "blocked_binaries": report.blocked_binaries,
                    "blocked_secrets": report.blocked_secrets,
                    "blocked_large_files": report.blocked_large_files,
                    "flagged_categories": report.flagged_categories,
                    "conventional_title_ok": report.conventional_title_ok,
                    "issue_link_present": report.issue_link_present,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(md)
    return 1 if report.has_blocking_issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
