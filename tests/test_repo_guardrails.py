"""Validation tests for K8s manifest rendering, PR guardrails, and GitHub governance configs."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_render_k8s_manifests_has_no_unreplaced_tokens(tmp_path: Path) -> None:
    renderer = _load_script("render_k8s_ci", ".github/scripts/render_k8s_ci.py")
    rendered_paths = renderer.render_directory(REPO_ROOT / "k8s", tmp_path)
    assert len(rendered_paths) >= 5

    for path in rendered_paths:
        docs = [d for d in yaml.safe_load_all(path.read_text(encoding="utf-8")) if d is not None]
        assert docs, f"Expected at least one K8s resource in {path.name}"
        for doc in docs:
            assert "apiVersion" in doc and "kind" in doc and "metadata" in doc


def test_pr_policy_blocks_raw_weights_and_secrets_but_allows_lfs(tmp_path: Path) -> None:
    checker = _load_script("check_pr_policy", ".github/scripts/check_pr_policy.py")

    raw_weight = tmp_path / "ml-service" / "bad_model.pth"
    raw_weight.parent.mkdir(parents=True)
    raw_weight.write_bytes(b"\x80\x02binary-weights")

    lfs_weight = tmp_path / "ml-service" / "tracked.h5"
    lfs_weight.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
        b"size 12345\n"
    )

    secret_file = tmp_path / ".env"
    secret_file.write_text("OPENWEATHER_API_KEY=leak\n", encoding="utf-8")

    dockerfile = tmp_path / "backend" / "Dockerfile"
    dockerfile.parent.mkdir(parents=True)
    dockerfile.write_text("FROM eclipse-temurin:21-jre-alpine\n", encoding="utf-8")

    report = checker.evaluate_policy(
        changed_files=[
            "ml-service/bad_model.pth",
            "ml-service/tracked.h5",
            ".env",
            "backend/Dockerfile",
        ],
        repo_root=tmp_path,
        pr_title="feat(ml): improve forecast pipeline",
        pr_body="Closes #42",
    )

    assert report.has_blocking_issues is True
    assert report.blocked_binaries == ["ml-service/bad_model.pth"]
    assert report.blocked_secrets == [".env"]
    assert "Dockerfiles & Compose" in report.flagged_categories
    assert report.conventional_title_ok is True
    assert report.issue_link_present is True


def test_pr_policy_blocks_non_ascii_paths_and_symlinked_lfs(tmp_path: Path) -> None:
    checker = _load_script("check_pr_policy", ".github/scripts/check_pr_policy.py")
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo,
            text=True,
            capture_output=True,
            check=True,
        )
        return proc.stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.com")

    lfs_pointer = repo / "real_lfs_pointer.txt"
    lfs_pointer.write_bytes(
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\n"
        b"size 12345\n"
    )
    git("add", "real_lfs_pointer.txt")
    git("commit", "-m", "chore: initial commit")
    base_sha = git("rev-parse", "HEAD")

    git("checkout", "-b", "pr-branch")
    utf8_weight = repo / "mödël.pth"
    utf8_weight.write_bytes(b"\x80\x02weights")

    utf8_env_dir = repo / "café"
    utf8_env_dir.mkdir()
    utf8_env = utf8_env_dir / ".env"
    utf8_env.write_text("OPENWEATHER_API_KEY=secret\n", encoding="utf-8")

    symlink_weight = repo / "bad.pth"
    symlink_weight.symlink_to(lfs_pointer)

    git("add", "mödël.pth", "café/.env", "bad.pth")
    git("commit", "-m", "test: add non-ascii and symlinked artifacts")
    head_sha = git("rev-parse", "HEAD")

    changed = checker.get_changed_files(base_sha, head_sha, repo)
    assert set(changed) == {"mödël.pth", "café/.env", "bad.pth"}

    report = checker.evaluate_policy(changed_files=changed, repo_root=repo)
    assert report.has_blocking_issues is True
    assert set(report.blocked_binaries) == {"mödël.pth", "bad.pth"}
    assert report.blocked_secrets == ["café/.env"]


def test_github_yaml_and_release_json_configs_are_valid() -> None:
    yaml_files = sorted(
        list((REPO_ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
        + list((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
        + [REPO_ROOT / ".github" / "dependabot.yml", REPO_ROOT / ".yamllint.yml", REPO_ROOT / "docker-compose.yml"]
    )
    assert len(yaml_files) >= 10
    for yf in yaml_files:
        parsed = yaml.safe_load(yf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"Expected mapping in {yf}"

    # Verify blank issues are disabled
    issue_cfg = yaml.safe_load((REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "config.yml").read_text(encoding="utf-8"))
    assert issue_cfg["blank_issues_enabled"] is False

    # Verify release-please JSON configs & model artifact manifest
    for json_rel in (
        "release-please-config.json",
        ".release-please-manifest.json",
        "ml-service/model-artifacts.manifest.json",
    ):
        parsed_json = json.loads((REPO_ROOT / json_rel).read_text(encoding="utf-8"))
        assert isinstance(parsed_json, dict)
