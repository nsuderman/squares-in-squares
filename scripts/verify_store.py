#!/usr/bin/env python3
"""Verify solutions/best/ or an arbitrary submission CSV using official_metric.py."""
from __future__ import annotations

import argparse
from pathlib import Path

from squares.store import BestStore, DEFAULT_STORE_DIR
from squares.verifier import verify_csv, verify_puzzle_rows


def _parse_ns(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, default=DEFAULT_STORE_DIR)
    ap.add_argument("--csv", type=Path, default=None, help="Verify a CSV instead of store")
    ap.add_argument("--ns", type=str, default=None, help="Comma/range list e.g. 1-20,50,100")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    target_ns = set(_parse_ns(args.ns)) if args.ns else None

    if args.csv is not None:
        res = verify_csv(args.csv, workers=args.workers, ns=target_ns)
        print(
            f"CSV {args.csv}: total_puzzles={res['total_puzzles']} feasible={res['feasible']} "
            f"infeasible={res['infeasible']} missing={res['missing']} total_score={res['total_score']:.10f}"
        )
        if res["infeasible"]:
            bad = [v for v in res["results"].values() if not v["feasible"]][:15]
            for b in bad:
                print(f"  FAIL n={b['n']}: {b['reason']}")
        return 0 if res["infeasible"] == 0 else 1

    store = BestStore(args.store)
    if target_ns is None:
        ns = sorted(int(k) for k in store.manifest.get("puzzles", {}).keys())
    else:
        ns = sorted(target_ns)

    bad = 0
    total = 0.0
    for n in ns:
        rec = store.load_puzzle(n)
        if rec is None:
            print(f"  MISSING n={n}")
            bad += 1
            continue
        rows = [
            {"n": str(n), "square_id": str(sq["square_id"]), "x": sq["x"], "y": sq["y"], "angle": sq["angle"]}
            for sq in rec["squares"]
        ]
        ok, sc, l_str, reason = verify_puzzle_rows(n, rows)
        if not ok or l_str is None:
            print(f"  FAIL n={n}: {reason}")
            bad += 1
        else:
            total += sc
            if l_str != rec["L_str"]:
                print(f"  DRIFT n={n}: stored={rec['L_str']} verified={l_str}")
                bad += 1
    print(f"Store {args.store}: checked={len(ns)} bad={bad} sum_score={total:.10f}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
