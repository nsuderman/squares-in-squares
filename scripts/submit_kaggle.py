#!/usr/bin/env python3
"""Safely submit a validated submission CSV to Kaggle squares-in-squares and optionally poll status."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from squares.config import get_competition
from squares.kaggle_api import get_token, list_submissions
from squares.store import BestStore, DEFAULT_STORE_DIR, PROJECT_ROOT

COMPETITION = get_competition()


def validate_csv(csv_path: Path, expected_rows: int = 500_500) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"Submission file not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["id", "n", "square_id", "x", "y", "angle"]:
            raise ValueError(f"Unexpected header: {header}")
        count = 0
        for row in reader:
            if len(row) != 6:
                raise ValueError(f"Bad row length at data row {count}: {row}")
            count += 1
    if count != expected_rows:
        raise ValueError(f"Row count mismatch: {count} != {expected_rows}")
    print(f"Validated {csv_path}: {count:,} data rows, exact header, {csv_path.stat().st_size:,} bytes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=PROJECT_ROOT / "submissions" / "latest.csv")
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE_DIR)
    ap.add_argument("--message", type=str, default=None)
    ap.add_argument("--confirm", action="store_true", help="Actually upload to Kaggle")
    ap.add_argument("--poll-seconds", type=int, default=0, help="Poll up to N seconds for final LB score")
    args = ap.parse_args()

    validate_csv(args.csv)
    store = BestStore(args.store)
    score = store.summary()["total_score"]
    msg = args.message or f"Certified store (local {score:.10f})"
    print(f"Store summary: {store.summary()['count']}/1000 certified, local_score={score:.10f}")
    print(f"Message: {msg}")

    if not args.confirm:
        print("DRY RUN (pass --confirm to submit to Kaggle).")
        return 0

    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = get_token()
    kaggle_bin = Path(sys.executable).parent / "kaggle"
    cmd = [str(kaggle_bin), "competitions", "submit", "-c", COMPETITION, "-f", str(args.csv), "-m", msg]
    print("Submitting:", " ".join(cmd[:6]), f"-m {msg!r}")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr)
    if res.returncode != 0:
        return res.returncode

    if args.poll_seconds > 0:
        deadline = time.time() + args.poll_seconds
        while time.time() < deadline:
            time.sleep(15)
            subs = list_submissions(COMPETITION)
            if subs:
                latest = subs[0]
                st = str(latest.get("status", ""))
                pub = latest.get("publicScore")
                print(f"[{time.strftime('%H:%M:%S')}] ref={latest.get('ref')} status={st} publicScore={pub}")
                if "complete" in st.lower() or "error" in st.lower():
                    return 0 if "complete" in st.lower() else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
