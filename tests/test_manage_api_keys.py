"""Deterministic unit tests for manage_api_keys.py (no cluster or real secrets)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import manage_api_keys


def test_load_dotenv_parses_comments_and_quotes(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        'OPENWEATHER_API_KEY="abc123"\n'
        "POSTGRES_USER='weather_admin'\n"
        "POSTGRES_DB = weatherdb\n"
        "MALFORMED_LINE\n",
        encoding="utf-8",
    )

    parsed = manage_api_keys._load_dotenv(str(env_file))
    assert parsed == {
        "OPENWEATHER_API_KEY": "abc123",
        "POSTGRES_USER": "weather_admin",
        "POSTGRES_DB": "weatherdb",
    }


def test_resolve_value_prefers_env_over_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "env_user")
    resolved = manage_api_keys._resolve_value("POSTGRES_USER", {"POSTGRES_USER": "file_user"}, "default_user")
    assert resolved == "env_user"


def test_cmd_init_env_and_clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_path = tmp_path / ".env"
    monkeypatch.setattr(manage_api_keys, "ENV_PATH", str(env_path))
    monkeypatch.setenv("OPENWEATHER_API_KEY", "test_key_only")
    for key in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "CORS_ALLOWED_ORIGINS"):
        monkeypatch.delenv(key, raising=False)

    rc = manage_api_keys.cmd_init_env(argparse.Namespace())
    assert rc == 0
    assert env_path.is_file()

    vals = manage_api_keys._load_dotenv(str(env_path))
    assert vals["OPENWEATHER_API_KEY"] == "test_key_only"
    assert vals["POSTGRES_DB"] == "weatherdb"
    assert vals["POSTGRES_USER"] == "postgres"
    assert vals["POSTGRES_PASSWORD"] and vals["POSTGRES_PASSWORD"] != "change_me_local_dev_only"

    rc_clean = manage_api_keys.cmd_clean_env(argparse.Namespace())
    assert rc_clean == 0
    assert not env_path.exists()


def test_cmd_apply_k8s_secret_pipes_json_over_stdin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "OPENWEATHER_API_KEY=mock_owm_key\nPOSTGRES_USER=pguser\nPOSTGRES_PASSWORD=super_secure_test_pass\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(manage_api_keys, "ENV_PATH", str(env_path))
    for key in ("OPENWEATHER_API_KEY", "POSTGRES_USER", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(key, raising=False)

    mock_proc = MagicMock(returncode=0, stderr="")
    with patch.object(manage_api_keys.subprocess, "run", return_value=mock_proc) as run_mock:
        rc = manage_api_keys.cmd_apply_k8s_secret(argparse.Namespace(namespace="test-ns"))

    assert rc == 0
    args, kwargs = run_mock.call_args
    assert args[0] == ["kubectl", "apply", "-f", "-"]
    # Secrets must NEVER appear on process argv
    assert "super_secure_test_pass" not in " ".join(args[0])

    manifest = json.loads(kwargs["input"])
    assert manifest["kind"] == "Secret"
    assert manifest["metadata"]["namespace"] == "test-ns"
    assert manifest["stringData"]["OPENWEATHER_API_KEY"] == "mock_owm_key"
    assert manifest["stringData"]["POSTGRES_PASSWORD"] == "super_secure_test_pass"
