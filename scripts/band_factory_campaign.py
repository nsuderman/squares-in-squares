#!/usr/bin/env python3
"""Cycle 5 thin orchestrator: Rust Band-Factory + HiGHS IPM-SLP + Dual-Route Certifier."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from squares.store import BestStore, DEFAULT_STORE_DIR  # noqa: E402

TOP50 = 22.0321402157
SOLVER_BIN = ROOT / "rust" / "target" / "release" / "squares-solver"
STORE_DIR = DEFAULT_STORE_DIR
EXTRA_CSVS = ROOT / "public_cache" / "extra_csvs"
BEST_JSON = ROOT / "public_cache" / "jonathan1506" / "joegun-squares-packings" / "best.json"
STATUS_FILE = ROOT / "logs" / "band_factory_status.txt"
FLAGSHIP_GATE = [901, 842, 785, 730, 797, 979, 914, 685, 585, 851, 738, 632]


def status_bar(done: int, total: int, elapsed: float, wins: int, score: float) -> str:
    frac = done / max(1, total)
    filled = int(round(20 * frac))
    bar = "█" * filled + "░" * (20 - filled)
    em, es = divmod(int(elapsed), 60)
    eta = (elapsed / done * (total - done)) if done > 0 else 0.0
    hm, hs = divmod(int(eta), 60)
    gap = score - TOP50
    line = (
        f"STATUS [{bar}] {done:3d}/{total:3d} ({100*frac:5.1f}%) | "
        f"elapsed {em}m{es:02d}s | ETA {hm}m{hs:02d}s | wins {wins} | "
        f"score {score:.6f} (gap to Top50: {gap:+.6f})"
    )
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(line + "\n")
    return line


def current_score() -> float:
    return float(json.loads((STORE_DIR / "manifest.json").read_text())["total_score"])


def load_gap_targets() -> list[int]:
    man = json.loads((STORE_DIR / "manifest.json").read_text())
    best = json.loads(BEST_JSON.read_text())
    bmap = {i + 1: float(v) for i, v in enumerate(best)}
    rows = []
    for n in range(15, 1001):
        cur_l = float(man["puzzles"][str(n)]["L_str"])
        b_l = bmap.get(n)
        if b_l is None:
            continue
        if cur_l - b_l > 1e-5:
            rows.append(((cur_l - b_l) / math.sqrt(n), n))
    rows.sort(reverse=True)
    return [n for _, n in rows]


def run_cmd(cmd: list[str], label: str) -> None:
    print(f">>> [{label}] {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        cwd=str(ROOT),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")
    print(f"<<< [{label}] done in {time.time()-t0:.1f}s", flush=True)


def ingest_certified(jsonl_path: Path, workers: int) -> list[int]:
    if not jsonl_path.exists() or jsonl_path.stat().st_size == 0:
        return []
    before_man = json.loads((STORE_DIR / "manifest.json").read_text())["puzzles"]
    res = BestStore(STORE_DIR).ingest_jsonl(
        jsonl_path,
        workers=workers,
        require_float64_roundtrip=True,
    )
    print(
        f"CERTIFY {jsonl_path.name}: accepted={res.get('accepted',0)} "
        f"invalid={res.get('invalid',0)} skipped={res.get('skipped',0)} "
        f"delta={res.get('delta_score',0.0):+.3e} total={res.get('total_score',0.0):.10f}",
        flush=True,
    )
    if res.get("invalid", 0) > 0:
        print(f"WARNING: {res['invalid']} invalid candidates rejected!", flush=True)
    after_man = json.loads((STORE_DIR / "manifest.json").read_text())["puzzles"]
    won_ns = []
    for n_str, meta in after_man.items():
        if n_str not in before_man or float(meta["L_str"]) < float(before_man[n_str]["L_str"]) - 1e-12:
            won_ns.append(int(n_str))
    return sorted(won_ns)


def promote_winners(won_ns: list[int], threads: int, workers: int, hopper_secs: float) -> None:
    if not won_ns:
        return
    # 1. Bidirectional Closure cascade
    cl_jsonl = ROOT / "scratch" / "bf_closure.jsonl"
    cl_jsonl.unlink(missing_ok=True)
    run_cmd(
        [SOLVER_BIN, "closure", "--store", STORE_DIR, "--out-jsonl", cl_jsonl],
        "closure",
    )
    cl_wins = ingest_certified(cl_jsonl, workers)
    all_promote = sorted(set(won_ns) | set(cl_wins))

    # 2. Fresh-topology Rust hopper + polish on every winner
    hop_jsonl = ROOT / "scratch" / "bf_hopper.jsonl"
    hop_jsonl.unlink(missing_ok=True)
    for n in all_promote:
        run_cmd(
            [
                SOLVER_BIN,
                "hopper",
                "--store", STORE_DIR,
                "--n", str(n),
                "--seconds", str(hopper_secs),
                "--threads", str(threads),
                "--seed", str(5000 + n),
                "--out-jsonl", hop_jsonl,
            ],
            f"hopper-promote n={n}",
        )
    ingest_certified(hop_jsonl, workers)

    pol_jsonl = ROOT / "scratch" / "bf_polish.jsonl"
    pol_jsonl.unlink(missing_ok=True)
    run_cmd(
        [
            SOLVER_BIN,
            "slp-polish",
            "--store", STORE_DIR,
            "--ns", ",".join(str(x) for x in all_promote),
            "--threads", str(threads),
            "--out-jsonl", pol_jsonl,
        ],
        "slp-polish-winners",
    )
    ingest_certified(pol_jsonl, workers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "full"], default="gate")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--near-margin", type=float, default=0.030)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--stretch-synth", type=int, default=None)
    ap.add_argument("--hopper-secs", type=float, default=60.0)
    args = ap.parse_args()

    t0 = time.time()
    start_score = current_score()
    targets = FLAGSHIP_GATE if args.mode == "gate" else load_gap_targets()
    stretch = args.stretch_synth if args.stretch_synth is not None else (400 if args.mode == "gate" else 1500)
    print(
        f"================ CYCLE 5 BAND-FACTORY ({args.mode.upper()}) | targets={len(targets)} "
        f"| stretch_synth={stretch} | start={start_score:.10f} (gap Top50={start_score-TOP50:+.6f}) ================",
        flush=True,
    )
    print(status_bar(0, 3, time.time() - t0, 0, start_score), flush=True)

    raw_jsonl = ROOT / "scratch" / f"bf_raw_{args.mode}.jsonl"
    slp_jsonl = ROOT / "scratch" / f"bf_slp_{args.mode}.jsonl"
    raw_jsonl.unlink(missing_ok=True)
    slp_jsonl.unlink(missing_ok=True)

    cmd = [
        SOLVER_BIN,
        "band-factory",
        "--store", STORE_DIR,
        "--ns", ",".join(str(n) for n in targets),
        "--near-margin", str(args.near_margin),
        "--top-k", str(args.top_k),
        "--stretch-synth", str(stretch),
        "--threads", str(args.threads),
        "--out-jsonl", raw_jsonl,
    ]
    if EXTRA_CSVS.exists():
        cmd += ["--extra-csvs", EXTRA_CSVS]

    # Step 1: Run Band-Factory (whole-band surgery + strip synth + fixed 2-band Fault-DP)
    run_cmd(cmd, f"band-factory-{args.mode}")
    n_raw = sum(1 for _ in raw_jsonl.open()) if raw_jsonl.exists() else 0
    print(f"band-factory emitted {n_raw} candidates to {raw_jsonl.name}", flush=True)
    # Certify ONLY already-polished whole-band wins (wb_*) directly; route all raw dp* through slp-compact-jsonl first
    wb_jsonl = ROOT / "scratch" / f"bf_wb_{args.mode}.jsonl"
    wb_jsonl.unlink(missing_ok=True)
    wb_cnt = 0
    if raw_jsonl.exists() and n_raw > 0:
        with raw_jsonl.open() as fin, wb_jsonl.open("w") as fout:
            for line in fin:
                if line.strip():
                    rec = json.loads(line)
                    if str(rec.get("source", "")).startswith("wb_"):
                        fout.write(line)
                        wb_cnt += 1
    wins_1 = ingest_certified(wb_jsonl, args.workers) if wb_cnt > 0 else []
    print(status_bar(1, 3, time.time() - t0, len(wins_1), current_score()), flush=True)

    # Step 2: HiGHS IPM-SLP compaction on all emitted Fault-DP / Band-Factory candidates
    wins_2: list[int] = []
    if n_raw > 0:
        run_cmd(
            [
                SOLVER_BIN,
                "slp-compact-jsonl",
                "--store", STORE_DIR,
                "--in-jsonl", raw_jsonl,
                "--out-jsonl", slp_jsonl,
                "--top-k", str(max(args.top_k, 16)),
                "--threads", str(args.threads),
            ],
            f"slp-compact-{args.mode}",
        )
        wins_2 = ingest_certified(slp_jsonl, args.workers)
    all_wins = sorted(set(wins_1) | set(wins_2))
    print(status_bar(2, 3, time.time() - t0, len(all_wins), current_score()), flush=True)

    # Step 3: Promote any winners via closure + fresh-topology hopper + polish
    if all_wins:
        promote_winners(all_wins, args.threads, args.workers, args.hopper_secs)

    end_score = current_score()
    print(status_bar(3, 3, time.time() - t0, len(all_wins), end_score), flush=True)
    print(
        f"BAND-FACTORY {args.mode.upper()} DONE in {time.time()-t0:.1f}s | raw={n_raw} | "
        f"wins={len(all_wins)} {all_wins} | delta={end_score-start_score:+.3e} | "
        f"score={end_score:.10f} (gap Top50: {end_score-TOP50:+.6f})",
        flush=True,
    )
    if end_score < TOP50:
        print("TOP50_REACHED! Exporting submissions/latest.csv...", flush=True)
        run_cmd([ROOT / ".venv" / "bin" / "python", ROOT / "scripts" / "build_submission.py"], "export-sub")


if __name__ == "__main__":
    main()
