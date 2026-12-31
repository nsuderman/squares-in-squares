#!/usr/bin/env python3
"""Export solutions/best/ to a validated Kaggle submission CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

from squares.store import BestStore, DEFAULT_STORE_DIR, PROJECT_ROOT


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE_DIR)
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "submissions" / "latest.csv")
    ap.add_argument("--max-n", type=int, default=1000)
    args = ap.parse_args()

    store = BestStore(args.store)
    info = store.export_submission(args.out, max_n=args.max_n)
    expected_rows = args.max_n * (args.max_n + 1) // 2
    print(
        f"Exported {info['out_csv']}: rows={info['rows']} (expected={expected_rows}) "
        f"missing={len(info['missing_ns'])} total_score={info['total_score']:.10f}"
    )
    if info["rows"] != expected_rows:
        raise RuntimeError(f"Row count mismatch: {info['rows']} != {expected_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
