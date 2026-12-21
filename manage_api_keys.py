"""
manage_api_keys.py — Safe secret management helper (no tracked-file mutation).
==============================================================================

Manages secrets via:
  1. Untracked `.env` files for Docker Compose and local development.
  2. Kubernetes Secrets (`weather-app-secrets`) piped over stdin to
     `kubectl apply -f -` (never passing secrets on CLI argv and never
     mutating Git-tracked files).

Usage:
    python manage_api_keys.py init-env
    python manage_api_keys.py apply-k8s-secret [--namespace scalable-weather-app]
    python manage_api_keys.py clean-env
"""

import argparse
import getpass
import json
import os
import secrets
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(ROOT_DIR, ".env")
DEFAULT_NAMESPACE = "scalable-weather-app"
SECRET_NAME = "weather-app-secrets"


def _load_dotenv(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    if not os.path.isfile(path):
        return values
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    return values


def _prompt_secret(prompt_text: str, allow_empty: bool = False) -> str:
    try:
        value = getpass.getpass(prompt_text)
    except Exception:
        value = input(prompt_text)
    value = value.strip()
    if not value and not allow_empty:
        print("ERROR: Value must not be empty.", file=sys.stderr)
        sys.exit(1)
    return value


def _resolve_value(env_key: str, dotenv_vals: dict[str, str], default: str | None = None) -> str | None:
    val = os.environ.get(env_key)
    if val is not None and val.strip():
        return val.strip()
    val = dotenv_vals.get(env_key)
    if val is not None and val.strip():
        return val.strip()
    return default


def cmd_init_env(_args: argparse.Namespace) -> int:
    existing = _load_dotenv(ENV_PATH)

    api_key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        api_key = _prompt_secret(
            "Enter OpenWeather API Key (leave blank to use Open-Meteo fallback): ",
            allow_empty=True,
        )

    db_user = _resolve_value("POSTGRES_USER", existing, "postgres") or "postgres"
    db_name = _resolve_value("POSTGRES_DB", existing, "weatherdb") or "weatherdb"
    db_pass = _resolve_value("POSTGRES_PASSWORD", existing)
    if not db_pass or db_pass == "change_me_local_dev_only":
        db_pass = secrets.token_urlsafe(18)
        print("Generated random local POSTGRES_PASSWORD in .env.")

    cors_origins = (
        _resolve_value(
            "CORS_ALLOWED_ORIGINS",
            existing,
            "http://localhost:*,http://127.0.0.1:*",
        )
        or "http://localhost:*,http://127.0.0.1:*"
    )

    lines = [
        "# Local development secrets (gitignored — never commit)",
        f"OPENWEATHER_API_KEY={api_key}",
        f"POSTGRES_DB={db_name}",
        f"POSTGRES_USER={db_user}",
        f"POSTGRES_PASSWORD={db_pass}",
        f"CORS_ALLOWED_ORIGINS={cors_origins}",
        "",
    ]

    with open(ENV_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))

    if os.name == "posix":
        os.chmod(ENV_PATH, 0o600)

    print(f"Wrote untracked local environment file: {ENV_PATH}")
    return 0


def cmd_apply_k8s_secret(args: argparse.Namespace) -> int:
    dotenv_vals = _load_dotenv(ENV_PATH)

    api_key = _resolve_value("OPENWEATHER_API_KEY", dotenv_vals)
    if api_key is None:
        api_key = _prompt_secret(
            "Enter OpenWeather API Key (leave blank to use Open-Meteo fallback): ",
            allow_empty=True,
        )

    db_user = _resolve_value("POSTGRES_USER", dotenv_vals, "postgres") or "postgres"
    db_pass = _resolve_value("POSTGRES_PASSWORD", dotenv_vals)
    if not db_pass or db_pass == "change_me_local_dev_only":
        db_pass = secrets.token_urlsafe(18)

    secret_manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {
            "name": SECRET_NAME,
            "namespace": args.namespace,
        },
        "type": "Opaque",
        "stringData": {
            "OPENWEATHER_API_KEY": api_key,
            "POSTGRES_USER": db_user,
            "POSTGRES_PASSWORD": db_pass,
        },
    }

    # Pipe JSON manifest over stdin so secret values never appear in process argv or disk files.
    proc = subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=json.dumps(secret_manifest),
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"ERROR applying Kubernetes Secret: {proc.stderr.strip()}", file=sys.stderr)
        return proc.returncode

    print(f"Kubernetes Secret '{SECRET_NAME}' applied in namespace '{args.namespace}'.")
    return 0


def cmd_clean_env(_args: argparse.Namespace) -> int:
    if os.path.isfile(ENV_PATH):
        os.remove(ENV_PATH)
        print(f"Removed {ENV_PATH}")
    else:
        print(f"No .env file found at {ENV_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manage .env and Kubernetes Secrets safely without modifying tracked files."
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("init-env", help="Create/update untracked local .env file")

    k8s_parser = sub.add_parser(
        "apply-k8s-secret",
        help="Create/update Kubernetes Secret weather-app-secrets via stdin",
    )
    k8s_parser.add_argument(
        "--namespace",
        default=DEFAULT_NAMESPACE,
        help=f"Target Kubernetes namespace (default: {DEFAULT_NAMESPACE})",
    )

    sub.add_parser("clean-env", help="Remove local untracked .env file")

    args = parser.parse_args()
    if args.command == "init-env":
        return cmd_init_env(args)
    if args.command == "apply-k8s-secret":
        return cmd_apply_k8s_secret(args)
    if args.command == "clean-env":
        return cmd_clean_env(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
