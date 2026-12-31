#!/usr/bin/env python3
"""Cycle 4: Multi-Step Parallel-Tempering Contact-LP Basin-Hopping (Rust hopper v3).

Runs 24 independent Metropolis Contact-LP basin-hopping chains on a geometric
T_basin ladder (1.5e-4 .. 8.0e-3) with 7 topological move types (including
ruin_repack, multi_void_jump, and band_flip).

Verification rule: Dual-route official_metric.py certification (`invalid == 0`)
on every accepted win. Auto-runs post-win slp-polish + closure --polish-wins.
"""
from __future__ import annotations

import argparse
import json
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
    load_gap_table,
)
from sync_and_harvest import refresh_gap_table


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str, default="229,266,303,305,327,401,449,585")
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=202640)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rows = {r["n"]: r for r in load_gap_table(store)}
    targets = [rows[int(x)] for x in args.targets.split(",") if x.strip()]
    t0 = time.time()
    start_score = store.summary()["total_score"]
    total_accepted = 0
    won_ns: list[int] = []

    print(
        f"================ RUST PT-HOPPER v3 CAMPAIGN ({len(targets)} targets x {args.seconds}s | "
        f"24 chains T=[1.5e-4..8.0e-3] | start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    h_jsonl = SCRATCH / "pth_wins.jsonl"
    for idx, r in enumerate(targets, 1):
        n = r["n"]
        if h_jsonl.exists():
            h_jsonl.unlink()
        print(
            f"\n[{idx:2d}/{len(targets)}] n={n:4d} cur={r['L_ours']:.6f} board={r['L_board']:.6f} (gap_L={r['gap_L']:.5f}, gap_sc={r['gap_score']:.6f})",
            flush=True,
        )
        res = subprocess.run(
            [
                str(RUST_BIN), "hopper",
                "--store", str(DEFAULT_STORE_DIR),
                "--n", str(n),
                "--seconds", str(args.seconds),
                "--threads", str(args.threads),
                "--seed", str(args.seed + n * 31),
                "--out-jsonl", str(h_jsonl),
            ],
            env=_gpu_env(),
            capture_output=True,
            text=True,
        )
        for ln in (res.stderr + "\n" + res.stdout).splitlines():
            if ln.strip():
                print(f"  {ln}", flush=True)

        if h_jsonl.exists() and h_jsonl.stat().st_size > 0:
            rep = store.ingest_jsonl(h_jsonl, workers=16, require_float64_roundtrip=True)
            if rep["invalid"] > 0:
                raise RuntimeError(f"ABORT: PT-hopper invalid={rep['invalid']} on n={n}")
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
        pj = SCRATCH / "pth_polish.jsonl"
        cj = SCRATCH / "pth_closure.jsonl"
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
                raise RuntimeError(f"ABORT: pth polish invalid={pr['invalid']}")
            total_accepted += int(pr["accepted"])
        print("\n--- Post-win closure --polish-wins ---", flush=True)
        subprocess.run(
            [str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(cj), "--polish-wins"],
            env=_gpu_env(),
        )
        if cj.exists() and cj.stat().st_size > 0:
            cr = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
            if cr["invalid"] > 0:
                raise RuntimeError(f"ABORT: pth closure invalid={cr['invalid']}")
            total_accepted += int(cr["accepted"])
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
        refresh_gap_table(store)

    end_score = store.summary()["total_score"]
    print(
        f"\nPT-HOPPER v3 DONE in {_fmt_dur(time.time() - t0)} | accepted={total_accepted} won={won_ns} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
