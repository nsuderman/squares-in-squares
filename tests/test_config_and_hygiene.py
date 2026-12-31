"""Tests for .env configuration loading and repository secret/hygiene scanning."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from squares import config

ROOT = Path(__file__).resolve().parents[1]


def _load_check_secrets():
    spec = importlib.util.spec_from_file_location("check_secrets", ROOT / "scripts" / "check_secrets.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_secrets"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_load_dotenv_parses_quotes_comments_and_respects_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment line",
                "",
                "export TEST_SQ_FOO=bar # inline comment",
                'TEST_SQ_QUOTED="hello world"',
                "TEST_SQ_SINGLE='single val'",
                "TEST_SQ_PRESERVE=from_file",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_SQ_FOO", raising=False)
    monkeypatch.delenv("TEST_SQ_QUOTED", raising=False)
    monkeypatch.delenv("TEST_SQ_SINGLE", raising=False)
    monkeypatch.setenv("TEST_SQ_PRESERVE", "from_env")

    parsed = config.load_dotenv(env_file, override=False)
    assert parsed["TEST_SQ_FOO"] == "bar"
    assert parsed["TEST_SQ_QUOTED"] == "hello world"
    assert parsed["TEST_SQ_SINGLE"] == "single val"
    assert config.os.environ["TEST_SQ_FOO"] == "bar"
    assert config.os.environ["TEST_SQ_QUOTED"] == "hello world"
    assert config.os.environ["TEST_SQ_PRESERVE"] == "from_env"

    config.load_dotenv(env_file, override=True)
    assert config.os.environ["TEST_SQ_PRESERVE"] == "from_file"


def test_get_kaggle_token_prefers_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", "test_token_value")
    monkeypatch.setattr(config, "_DOTENV_LOADED", True)
    assert config.get_kaggle_token() == "test_token_value"


def test_check_secrets_catches_synthetic_leaks(tmp_path: Path) -> None:
    mod = _load_check_secrets()
    # Build synthetic strings dynamically so this test file itself stays clean under scanning.
    fake_ip = ".".join(["192", "168", "1", "42"])
    fake_tok = "ghp" + "_" + ("A" * 24)
    fake_home = "/" + "home" + "/alice/secret"

    bad_src = tmp_path / "leak.py"
    bad_src.write_text(f'HOST = "{fake_ip}"\nTOK = "{fake_tok}"\nDIR = "{fake_home}"\n', encoding="utf-8")
    dot_env = tmp_path / ".env"
    dot_env.write_text("SECRET=1\n", encoding="utf-8")

    findings = mod.scan_paths(tmp_path, [bad_src, dot_env])
    joined = "\n".join(findings)
    assert "ipv4_address" in joined
    assert "github_token" in joined
    assert "hardcoded_home_path" in joined
    assert "forbidden_filename" in joined


def test_repo_passes_secret_and_hygiene_scan() -> None:
    mod = _load_check_secrets()
    paths = mod.list_candidate_files(ROOT)
    assert len(paths) > 0
    findings = mod.scan_paths(ROOT, paths)
    assert findings == [], f"Unexpected hygiene findings: {findings[:10]}"
