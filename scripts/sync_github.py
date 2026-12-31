#!/usr/bin/env python3
"""Safe one-command GitHub synchronization helper.

1. Loads ``.env`` defaults (``GIT_REMOTE``, ``GIT_BRANCH``).
2. Runs ``scripts/check_secrets.py`` (aborts immediately on any finding).
3. Runs ``pytest -q`` (unless ``--skip-tests`` is passed).
4. Stages all non-ignored changes, re-checks tracked files for secrets/binaries,
   commits with a descriptive message (including the current certified score),
   and pushes to the configured remote/branch.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from squares.config import load_dotenv  # noqa: E402


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(ROOT), text=True, capture_output=False, check=check)


def current_score_suffix() -> str:
    manifest = ROOT / "solutions" / "best" / "manifest.json"
    if not manifest.is_file():
        return ""
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        score = float(data["total_score"])
        count = int(data["count"])
        return f" ({count}/1000 certified, score {score:.10f})"
    except Exception:
        return ""


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(description="Verify, commit, and push repository changes to GitHub.")
    ap.add_argument("--message", "-m", default=None, help="Custom git commit message")
    ap.add_argument("--remote", default=os.environ.get("GIT_REMOTE", "origin"))
    ap.add_argument("--branch", default=os.environ.get("GIT_BRANCH", "main"))
    ap.add_argument("--skip-tests", action="store_true", help="Skip pytest before committing")
    ap.add_argument("--dry-run", action="store_true", help="Run checks and show status without committing/pushing")
    args = ap.parse_args(argv)

    print("[1/4] Running secret & hygiene scan...", flush=True)
    res = run([sys.executable, "scripts/check_secrets.py"], check=False)
    if res.returncode != 0:
        return res.returncode

    if not args.skip_tests:
        print("[2/4] Running pytest...", flush=True)
        res = run([sys.executable, "-m", "pytest", "-q"], check=False)
        if res.returncode != 0:
            return res.returncode
    else:
        print("[2/4] Skipping pytest (--skip-tests).", flush=True)

    if args.dry_run:
        run(["git", "status", "--short"], check=False)
        print("DRY RUN complete — nothing committed or pushed.")
        return 0

    print("[3/4] Staging changes and re-running secret scan on tracked index...", flush=True)
    run(["git", "add", "-A"])
    res = run([sys.executable, "scripts/check_secrets.py"], check=False)
    if res.returncode != 0:
        return res.returncode

    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    if status:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        msg = args.message or f"Sync certified store and solver updates — {ts}{current_score_suffix()}"
        print(f"[4/4] Committing: {msg}", flush=True)
        run(["git", "commit", "-m", msg])
    else:
        print("[4/4] Working tree clean; checking if remote is behind...", flush=True)

    run(["git", "push", args.remote, args.branch])
    print(f"Synced cleanly to {args.remote}/{args.branch}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
