#!/usr/bin/env python3
"""Repository secret, IP-address, personal-path, binary, and size hygiene scanner.

Scans all git-tracked files (via ``git ls-files``) or, before ``git init``,
walks the workspace while skipping gitignored/generated directories. Intended
for local pre-push hooks, ``scripts/sync_github.py``, and GitHub Actions CI.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB safety cap (GitHub warns at 50 MB)

FORBIDDEN_NAME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)\.env$"),
    re.compile(r"(^|/)\.env\.(?!example$).+"),
    re.compile(r"\.(pem|key|p12|pfx)$", re.IGNORECASE),
    re.compile(r"(^|/)id_(rsa|ed25519|ecdsa|dsa)(\.pub)?$"),
    re.compile(r"(^|/)(access_token|kaggle\.json)$"),
)

IPV4_RE = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
)

CONTENT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ipv4_address", IPV4_RE),
    ("github_token", re.compile(r"\b(gho|ghp|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("kaggle_token", re.compile(r"\bKGAT_[A-Za-z0-9]{16,}\b")),
    ("openai_like_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b")),
    ("private_key_block", re.compile(r"BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY")),
    ("bearer_literal", re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/=]{20,}")),
    ("hardcoded_home_path", re.compile(r"(?:/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+)")),
)

SKIP_WALK_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "data",
    "public_cache",
    "scratch",
    "logs",
    "target",
}


def list_candidate_files(root: Path) -> list[Path]:
    """Return git-tracked files if inside a git repo, else walk non-ignored source files."""
    if (root / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=False,
        )
        if res.returncode == 0:
            items = [p.decode("utf-8", errors="surrogateescape") for p in res.stdout.split(b"\x00") if p]
            return [root / p for p in items if (root / p).is_file()]

    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_WALK_DIRS for part in rel.parts):
            continue
        if rel.parts[0] == "submissions" and path.suffix == ".csv":
            continue
        if rel.parts[0] == "cuda" and path.suffix not in (".cu", ".md"):
            continue
        if rel.name == ".env" or rel.name == "sched.txt":
            continue
        files.append(path)
    return sorted(files)


def scan_text(rel_path: str, text: str) -> list[str]:
    """Scan a text string for sensitive patterns and return formatted findings."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule_name, pattern in CONTENT_RULES:
            match = pattern.search(line)
            if match:
                snippet = match.group(0)
                if len(snippet) > 40:
                    snippet = snippet[:20] + "..." + snippet[-8:]
                findings.append(f"{rel_path}:{lineno}: [{rule_name}] {snippet}")
    return findings


def scan_paths(root: Path, paths: list[Path]) -> list[str]:
    """Scan a list of file paths relative to ``root``."""
    findings: list[str] = []
    for path in paths:
        rel = path.relative_to(root).as_posix()
        for pat in FORBIDDEN_NAME_PATTERNS:
            if pat.search(rel):
                findings.append(f"{rel}: [forbidden_filename]")
                break

        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > MAX_FILE_BYTES:
            findings.append(f"{rel}: [oversized_file] {size / (1024 * 1024):.1f} MB > {MAX_FILE_BYTES / (1024 * 1024):.0f} MB")
            continue

        try:
            head = path.read_bytes()[:4]
        except OSError:
            continue
        if head == b"\x7fELF":
            findings.append(f"{rel}: [elf_binary] compiled executable should not be committed")
            continue

        # Skip huge data JSONs in solutions/best only for regex speed? No — they are numeric only,
        # but check them quickly by skipping files known to be pure numeric if requested; full scan is fast (~1s).
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        # Avoid self-matching regex example literals inside check_secrets.py itself
        if rel == "scripts/check_secrets.py":
            continue
        findings.extend(scan_text(rel, text))
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check repository for leaked secrets, IPs, paths, and binaries.")
    ap.add_argument("--root", type=Path, default=ROOT, help="Repository root to scan")
    args = ap.parse_args(argv)

    root = args.root.resolve()
    paths = list_candidate_files(root)
    findings = scan_paths(root, paths)
    if findings:
        print(f"SECRET/HYGIENE CHECK FAILED: {len(findings)} finding(s):", file=sys.stderr)
        for item in findings[:100]:
            print(f"  {item}", file=sys.stderr)
        if len(findings) > 100:
            print(f"  ... and {len(findings) - 100} more", file=sys.stderr)
        return 1
    print(f"SECRET/HYGIENE CHECK PASSED: {len(paths)} file(s) scanned, 0 findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
