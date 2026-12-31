#!/usr/bin/env python3
"""Cycle 6 thin orchestrator: Rust Smooth Float64 ALM+L-BFGS Quench (fq-alm) + Dual-Route Certifier."""

from __future__ import annotations

import argparse
import json
import math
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
BEST_JSON = ROOT / "public_cache" / "jonathan1506" / "joegun-squares-packings" / "best.json"
STATUS_FILE = ROOT / "logs" / "fq_alm_status.txt"
GATE_TARGETS = [229, 266, 303, 305, 401, 449]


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


def load_full_targets(limit: int = 36) -> list[int]:
    man = json.loads((STORE_DIR / "manifest.json").read_text())
    best = json.loads(BEST_JSON.read_text())
    bmap = {i + 1: float(v) for i, v in enumerate(best)}
    rows = []
    for n in range(200, 651):
        cur_l = float(man["puzzles"][str(n)]["L_str"])
        b_l = bmap.get(n)
        if b_l is None:
            continue
        if cur_l - b_l > 1e-5:
            rows.append(((cur_l - b_l) / math.sqrt(n), n))
    rows.sort(reverse=True)
    return [n for _, n in rows[:limit]]


def run_cmd_capture(cmd: list[str], label: str) -> list[str]:
    lines: list[str] = []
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
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{label} failed with exit code {rc}")
    return lines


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
    after_man = json.loads((STORE_DIR / "manifest.json").read_text())["puzzles"]
    won = []
    for ns, meta in after_man.items():
        if ns not in before_man or float(meta["L_str"]) < float(before_man[ns]["L_str"]) - 1e-12:
            won.append(int(ns))
    return sorted(won)


def promote_winner(n: int, threads: int, workers: int, hopper_secs: float = 60.0) -> list[int]:
    cl_jsonl = ROOT / "scratch" / "fq_closure.jsonl"
    cl_jsonl.unlink(missing_ok=True)
    run_cmd_capture([SOLVER_BIN, "closure", "--store", STORE_DIR, "--out-jsonl", cl_jsonl], "closure")
    cl_wins = ingest_certified(cl_jsonl, workers)

    hop_jsonl = ROOT / "scratch" / "fq_hopper.jsonl"
    hop_jsonl.unlink(missing_ok=True)
    run_cmd_capture(
        [
            SOLVER_BIN, "hopper",
            "--store", STORE_DIR,
            "--n", str(n),
            "--seconds", str(hopper_secs),
            "--threads", str(threads),
            "--seed", str(6000 + n),
            "--out-jsonl", hop_jsonl,
        ],
        f"hopper-promote n={n}",
    )
    hop_wins = ingest_certified(hop_jsonl, workers)

    pol_jsonl = ROOT / "scratch" / "fq_polish.jsonl"
    pol_jsonl.unlink(missing_ok=True)
    all_ns = sorted({n, *cl_wins, *hop_wins})
    run_cmd_capture(
        [
            SOLVER_BIN, "slp-polish",
            "--store", STORE_DIR,
            "--ns", ",".join(str(x) for x in all_ns),
            "--threads", str(threads),
            "--out-jsonl", pol_jsonl,
        ],
        "slp-polish",
    )
    ingest_certified(pol_jsonl, workers)
    return all_ns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate", "full"], default="gate")
    ap.add_argument("--seconds-per-n", type=float, default=None)
    ap.add_argument("--limit", type=int, default=36)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    start_score = current_score()
    targets = GATE_TARGETS if args.mode == "gate" else load_full_targets(args.limit)
    secs = args.seconds_per_n if args.seconds_per_n is not None else (15.0 if args.mode == "gate" else 25.0)

    print(
        f"================ CYCLE 6 FQ-ALM ({args.mode.upper()}) | targets={len(targets)} x {secs:.0f}s "
        f"| start={start_score:.10f} (gap Top50={start_score-TOP50:+.6f}) ================",
        flush=True,
    )
    print(status_bar(0, len(targets), time.time() - t0, 0, start_score), flush=True)

    all_wins: list[int] = []
    for idx, n in enumerate(targets, 1):
        out_jsonl = ROOT / "scratch" / f"fq_alm_{args.mode}_{n}.jsonl"
        out_jsonl.unlink(missing_ok=True)
        run_cmd_capture(
            [
                SOLVER_BIN, "fq-alm",
                "--store", STORE_DIR,
                "--ns", str(n),
                "--seconds-per-n", str(secs),
                "--threads", str(args.threads),
                "--seed", str(args.seed + idx * 31),
                "--out-jsonl", out_jsonl,
            ],
            f"fq-alm n={n}",
        )
        won = ingest_certified(out_jsonl, args.workers)
        if won:
            for wn in won:
                all_wins.append(wn)
                promote_winner(wn, args.threads, args.workers, hopper_secs=60.0)
        sc = current_score()
        print(status_bar(idx, len(targets), time.time() - t0, len(all_wins), sc), flush=True)
        if sc < TOP50:
            print("TOP50_REACHED! Exporting submissions/latest.csv...", flush=True)
            run_cmd_capture([ROOT / ".venv" / "bin" / "python", ROOT / "scripts" / "build_submission.py"], "export-sub")
            return

    end_score = current_score()
    print(
        f"FQ-ALM {args.mode.upper()} DONE in {time.time()-t0:.1f}s | targets={len(targets)} | "
        f"wins={len(all_wins)} {all_wins} | delta={end_score-start_score:+.3e} | "
        f"score={end_score:.10f} (gap Top50: {end_score-TOP50:+.6f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
