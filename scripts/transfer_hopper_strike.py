#!/usr/bin/env python3
"""Upgraded Delete-One Transfer + Wider-Move Hopper Frontier Strike.

Selects the Top 12 biggest-gap two-band / frontier puzzles (`n >= 300`,
`frac_L` in `[0.55, 0.97]`, `gap_score > 1e-4`, skipping pure integer `n+1`),
runs:
  - `squares-solver transfer --max-candidates 140 --hopper-seconds 45`
  - `squares-solver insert`
with immediate dual-route certification (`require_float64_roundtrip=True`,
`invalid == 0`) and Option 1 live `STATUS [████░░░░]` bar.
If any wins are accepted, runs `slp-polish` + `closure --polish-wins`, exports
`submissions/latest.csv`, and refreshes `scratch/gap_table.csv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from squares.store import BestStore, DEFAULT_STORE_DIR
from gpu_top50_campaign import (
    RUST_BIN,
    SCRATCH,
    TOP50_SCORE,
    _fmt_dur,
    _gpu_env,
    format_progress_bar,
)
from sync_and_harvest import refresh_gap_table


def _is_pure_integer_grid(store: BestStore, n: int) -> bool:
    if n < 1 or n > 1000:
        return True
    p = store.load_puzzle(n)
    l = float(p["L_str"])
    if abs(l - round(l)) > 1e-6:
        return False
    return all(abs(float(s["angle"])) < 1e-4 for s in p["squares"])


def _select_targets(store: BestStore, limit: int = 12) -> list[dict]:
    gap_csv = SCRATCH / "gap_table.csv"
    rows = []
    with gap_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            frac = float(r["frac_L"])
            gap_sc = float(r["gap_score"])
            if n >= 300 and 0.55 <= frac <= 0.97 and gap_sc > 1e-4:
                rows.append({
                    "n": n,
                    "L_ours": float(r["L_ours"]),
                    "L_board": float(r["L_board"]),
                    "gap_L": float(r["gap_L"]),
                    "gap_score": gap_sc,
                    "frac_L": frac,
                })
    rows.sort(key=lambda r: -r["gap_score"])
    picked = []
    for r in rows:
        if r["n"] < 1000 and not _is_pure_integer_grid(store, r["n"] + 1):
            picked.append(r)
            if len(picked) >= limit:
                break
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--max-candidates", type=int, default=140)
    ap.add_argument("--hopper-seconds", type=int, default=45)
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    start_score = store.summary()["total_score"]
    targets = _select_targets(store, limit=args.limit)
    t0 = time.time()

    print(
        f"================ TRANSFER + HOPPER STRIKE ({len(targets)} targets, "
        f"cands={args.max_candidates}, hopper={args.hopper_seconds}s, "
        f"start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )
    print("  targets:", [t["n"] for t in targets], flush=True)

    th_jsonl = SCRATCH / "th_wins.jsonl"
    total_accepted = 0
    won_ns: list[int] = []

    for idx, tgt in enumerate(targets, 1):
        n = tgt["n"]
        if th_jsonl.exists():
            th_jsonl.unlink()
        print(
            f"\n[{idx:2d}/{len(targets)}] n={n:4d} cur={tgt['L_ours']:.6f} board={tgt['L_board']:.6f} "
            f"(gap_L={tgt['gap_L']:.5f}, gap_sc={tgt['gap_score']:.6f}, frac={tgt['frac_L']:.3f})",
            flush=True,
        )

        # 1. Downward (n+1) -> n transfer + promoted wider-move hopper
        tr = subprocess.run(
            [
                str(RUST_BIN), "transfer",
                "--store", str(DEFAULT_STORE_DIR),
                "--n", str(n),
                "--max-candidates", str(args.max_candidates),
                "--hopper-seconds", str(args.hopper_seconds),
                "--threads", str(args.threads),
                "--out-jsonl", str(th_jsonl),
            ],
            env=_gpu_env(),
            capture_output=True,
            text=True,
        )
        for ln in (tr.stdout + "\n" + tr.stderr).splitlines():
            if ln.strip():
                print(f"  [xfer] {ln}", flush=True)

        # 2. Upward (n-1) -> n void-insertion transfer
        ins = subprocess.run(
            [
                str(RUST_BIN), "insert",
                "--store", str(DEFAULT_STORE_DIR),
                "--n", str(n),
                "--threads", str(args.threads),
                "--out-jsonl", str(th_jsonl),
            ],
            env=_gpu_env(),
            capture_output=True,
            text=True,
        )
        for ln in (ins.stdout + "\n" + ins.stderr).splitlines():
            if ln.strip():
                print(f"  [ins ] {ln}", flush=True)

        if th_jsonl.exists() and th_jsonl.stat().st_size > 0:
            rep = store.ingest_jsonl(th_jsonl, workers=16, require_float64_roundtrip=True)
            if rep["invalid"] > 0:
                raise RuntimeError(f"ABORT: transfer/insert invalid={rep['invalid']} on n={n}")
            if rep["accepted"] > 0:
                total_accepted += int(rep["accepted"])
                won_ns.append(n)
                print(
                    f"  *** WIN n={n}: accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} "
                    f"total={rep['total_score']:.10f} ***",
                    flush=True,
                )

        print(format_progress_bar(idx, len(targets), time.time() - t0, total_accepted, store.summary()["total_score"]), flush=True)

    if won_ns:
        won_ns = sorted(set(won_ns))
        pj = SCRATCH / "th_polish.jsonl"
        cj = SCRATCH / "th_closure.jsonl"
        for jf in (pj, cj):
            if jf.exists():
                jf.unlink()
        print(f"\n--- Post-win slp-polish on {won_ns} ---", flush=True)
        subprocess.run(
            [str(RUST_BIN), "slp-polish", "--store", str(DEFAULT_STORE_DIR), "--ns", ",".join(map(str, won_ns)), "--out-jsonl", str(pj), "--threads", str(args.threads)],
            env=_gpu_env(),
        )
        if pj.exists() and pj.stat().st_size > 0:
            pr = store.ingest_jsonl(pj, workers=16, require_float64_roundtrip=True)
            if pr["invalid"] > 0:
                raise RuntimeError(f"ABORT: th polish invalid={pr['invalid']}")
            total_accepted += int(pr["accepted"])
            print(f"[th polish] accepted={pr['accepted']} invalid=0 delta={pr['delta_score']:+.3e}", flush=True)

        print("\n--- Post-win closure --polish-wins ---", flush=True)
        subprocess.run(
            [str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(cj), "--polish-wins"],
            env=_gpu_env(),
        )
        if cj.exists() and cj.stat().st_size > 0:
            cr = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
            if cr["invalid"] > 0:
                raise RuntimeError(f"ABORT: th closure invalid={cr['invalid']}")
            total_accepted += int(cr["accepted"])
            print(f"[th closure] accepted={cr['accepted']} invalid=0 delta={cr['delta_score']:+.3e}", flush=True)

        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
        refresh_gap_table(store)

    end_score = store.summary()["total_score"]
    print(
        f"\nTRANSFER + HOPPER DONE in {_fmt_dur(time.time() - t0)} | accepted={total_accepted} "
        f"won={won_ns} delta_score={end_score - start_score:+.3e} "
        f"total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
