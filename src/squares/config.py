"""Zero-dependency environment and ``.env`` configuration loader for Squares in Squares.

Precedence order (highest to lowest):
1. Existing process environment variables (unless ``override=True``).
2. Key-value pairs loaded from ``<repo_root>/.env``.
3. Safe built-in defaults (never containing secrets or hardcoded machine paths).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

_DOTENV_LOADED = False


def load_dotenv(env_path: Path | None = None, override: bool = False) -> dict[str, str]:
    """Parse a ``.env`` file into ``os.environ`` and return the parsed mapping.

    Supports blank lines, ``#`` comments, optional ``export `` prefix, and
    single- or double-quoted values.
    """
    global _DOTENV_LOADED
    path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    parsed: dict[str, str] = {}
    if not path.is_file():
        if env_path is None:
            _DOTENV_LOADED = True
        return parsed

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        parsed[key] = value
        if override or key not in os.environ:
            os.environ[key] = value

    if env_path is None:
        _DOTENV_LOADED = True
    return parsed


def _ensure_loaded() -> None:
    if not _DOTENV_LOADED:
        load_dotenv()


def get_kaggle_token() -> str:
    """Return the Kaggle API token from env / ``.env``, or ``~/.kaggle/access_token``."""
    _ensure_loaded()
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if tok:
        return tok
    token_file = Path.home() / ".kaggle" / "access_token"
    if token_file.is_file():
        file_tok = token_file.read_text(encoding="utf-8").strip()
        if file_tok:
            return file_tok
    raise RuntimeError(
        "Kaggle API token not configured. Copy .env.example to .env and set "
        "KAGGLE_API_TOKEN, or create ~/.kaggle/access_token."
    )


def get_competition() -> str:
    """Return the configured Kaggle competition slug."""
    _ensure_loaded()
    return os.environ.get("KAGGLE_COMPETITION", "squares-in-squares").strip() or "squares-in-squares"


def get_default_workers() -> int:
    """Return the configured default worker count for parallel verification/solving."""
    _ensure_loaded()
    raw = os.environ.get("SQUARES_WORKERS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return min(24, os.cpu_count() or 4)


def get_cuda_device() -> str:
    """Return the configured ``CUDA_VISIBLE_DEVICES`` selector (defaults to ``"0"``)."""
    _ensure_loaded()
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() or "0"


def get_gpu_name_filter() -> str:
    """Return an optional substring guard required in GPU device 0's name."""
    _ensure_loaded()
    return os.environ.get("SQUARES_GPU_NAME_FILTER", "").strip()


def get_cuda_compat_include() -> str:
    """Return an optional extra include path passed as ``-I<path>`` to ``nvcc``."""
    _ensure_loaded()
    return os.environ.get("CUDA_COMPAT_INCLUDE", "").strip()
