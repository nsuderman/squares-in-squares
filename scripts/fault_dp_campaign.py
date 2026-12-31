#!/usr/bin/env python3
"""Multi-Gadget Fault-Line DP + Rectangular Contact-LP Stretcher Campaign.

Pipeline:
  1. Rust `fault-dp`: Harvest -> 2D Pareto -> Contact-LP Stretch -> Multi-Template Compose
  2. Rust `slp-compact-jsonl`: Seam-squeeze every raw win & near-miss with HiGHS IPM-SLP
  3. Dual-route official metric certification & ingest (`require_float64_roundtrip=True`, `invalid == 0`)
  4. Post-win snowball ONLY on improved puzzles: upgraded `hopper` (45s) -> `slp-polish` -> `closure --polish-wins`
  5. If Round 1 wins (`accepted > 0`), automatically run Round 2 (`near_margin=0.022`, `stretch_top=360`) + snowball.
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


def _refresh_gap_table(store: BestStore) -> None:
    best_json = PROJECT_ROOT / "public_cache" / "jonathan1506" / "joegun-squares-packings" / "best.json"
    out_csv = SCRATCH / "gap_table.csv"
    if not best_json.exists():
        return
    board = json.loads(best_json.read_text(encoding="utf-8"))
    manifest = store.load_manifest()
    puzzles = manifest["puzzles"]
    rows = []
    for n in range(1, 1001):
        meta = puzzles[str(n)]
        k = math.isqrt(n)
        rem = n - k * k
        l_ours = float(meta["L_str"])
        l_board = float(board.get(str(n), l_ours))
        s_ours = l_ours / math.sqrt(n) - 1.0
        s_board = l_board / math.sqrt(n) - 1.0
        l_next = float(puzzles[str(n + 1)]["L_str"]) if n < 1000 else l_ours + 1.0
        rows.append(
            {
                "n": n,
                "k": k,
                "rem": rem,
                "L_ours": l_ours,
                "L_board": l_board,
                "gap_L": l_ours - l_board,
                "score_ours": s_ours,
                "score_board": s_board,
                "gap_score": s_ours - s_board,
                "step_to_next": l_next - l_ours,
                "frac_L": l_ours - math.floor(l_ours),
                "source": meta.get("source", ""),
            }
        )
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _run_stream(cmd: list[str], prefix: str = "") -> tuple[int, list[str]]:
    lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        env=_gpu_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        s = line.rstrip("\n")
        lines.append(s)
        print(f"{prefix}{s}", flush=True)
    rc = proc.wait()
    return rc, lines


def _extract_ns(jsonl_path: Path) -> list[int]:
    ns: set[int] = set()
    if not jsonl_path.exists() or jsonl_path.stat().st_size == 0:
        return []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ns.add(int(json.loads(line)["n"]))
    return sorted(ns)


def run_snowball(store: BestStore, won_ns: list[int], threads: int, tag: str, hopper_secs: int = 45) -> int:
    if not won_ns:
        return 0
    accepted = 0
    print(f"\n--- [{tag}] Post-win snowball on {len(won_ns)} won puzzles: {won_ns} ---", flush=True)

    # 1. Upgraded Force-Guided Hopper (45s per won puzzle)
    hj = SCRATCH / f"{tag}_hopper.jsonl"
    if hj.exists():
        hj.unlink()
    t0 = time.time()
    for idx, n in enumerate(won_ns, 1):
        _run_stream(
            [
                str(RUST_BIN), "hopper",
                "--store", str(DEFAULT_STORE_DIR),
                "--n", str(n),
                "--seconds", str(hopper_secs),
                "--out-jsonl", str(hj),
                "--threads", str(threads),
            ],
            prefix="  ",
        )
        print(format_progress_bar(idx, len(won_ns), time.time() - t0, accepted, store.summary()["total_score"]), flush=True)
    if hj.exists() and hj.stat().st_size > 0:
        rep = store.ingest_jsonl(hj, workers=16, require_float64_roundtrip=True)
        if rep["invalid"] > 0:
            raise RuntimeError(f"ABORT: {tag} hopper invalid={rep['invalid']}")
        accepted += int(rep["accepted"])
        print(f"  [hopper ingest] accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}", flush=True)

    # 2. Deep SLP polish
    pj = SCRATCH / f"{tag}_polish.jsonl"
    if pj.exists():
        pj.unlink()
    _run_stream(
        [
            str(RUST_BIN), "slp-polish",
            "--store", str(DEFAULT_STORE_DIR),
            "--ns", ",".join(map(str, won_ns)),
            "--out-jsonl", str(pj),
            "--threads", str(threads),
        ],
        prefix="  ",
    )
    if pj.exists() and pj.stat().st_size > 0:
        rep = store.ingest_jsonl(pj, workers=16, require_float64_roundtrip=True)
        if rep["invalid"] > 0:
            raise RuntimeError(f"ABORT: {tag} polish invalid={rep['invalid']}")
        accepted += int(rep["accepted"])
        print(f"  [polish ingest] accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}", flush=True)

    # 3. Full bidirectional closure --polish-wins
    cj = SCRATCH / f"{tag}_closure.jsonl"
    if cj.exists():
        cj.unlink()
    _run_stream(
        [
            str(RUST_BIN), "closure",
            "--store", str(DEFAULT_STORE_DIR),
            "--out-jsonl", str(cj),
            "--polish-wins",
        ],
        prefix="  ",
    )
    if cj.exists() and cj.stat().st_size > 0:
        rep = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
        if rep["invalid"] > 0:
            raise RuntimeError(f"ABORT: {tag} closure invalid={rep['invalid']}")
        accepted += int(rep["accepted"])
        print(f"  [closure ingest] accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}", flush=True)

    return accepted


def run_round(
    store: BestStore,
    tag: str,
    near_margin: float,
    top_k: int,
    stretch_top: int,
    threads: int,
    extra_csvs: Path | None,
    hopper_secs: int,
) -> tuple[int, list[int]]:
    dp_out = SCRATCH / f"{tag}.jsonl"
    wins_out = SCRATCH / f"{tag}_wins.jsonl"
    for p in (dp_out, wins_out):
        if p.exists():
            p.unlink()

    t0 = time.time()
    print(
        f"\n================ {tag.upper()} (near_margin={near_margin}, top_k={top_k}, stretch_top={stretch_top}) ================",
        flush=True,
    )
    cmd = [
        str(RUST_BIN), "fault-dp",
        "--store", str(DEFAULT_STORE_DIR),
        "--near-margin", str(near_margin),
        "--top-k", str(top_k),
        "--stretch-top", str(stretch_top),
        "--threads", str(threads),
        "--out-jsonl", str(dp_out),
    ]
    if extra_csvs is not None and extra_csvs.exists():
        cmd.extend(["--extra-csvs", str(extra_csvs)])

    rc, _ = _run_stream(cmd, prefix="  ")
    if rc != 0:
        raise RuntimeError(f"fault-dp failed with rc={rc}")

    emitted_ns = _extract_ns(dp_out)
    print(f"  [{tag}] DP emitted candidates across {len(emitted_ns)} puzzles ({_fmt_dur(time.time() - t0)})", flush=True)
    if not emitted_ns:
        return 0, []

    print(f"\n--- [{tag}] HiGHS IPM-SLP seam-squeeze on {dp_out.name} ---", flush=True)
    rc2, _ = _run_stream(
        [
            str(RUST_BIN), "slp-compact-jsonl",
            "--store", str(DEFAULT_STORE_DIR),
            "--in-jsonl", str(dp_out),
            "--out-jsonl", str(wins_out),
            "--top-k", str(top_k),
            "--threads", str(threads),
        ],
        prefix="  ",
    )
    if rc2 != 0:
        raise RuntimeError(f"slp-compact-jsonl failed with rc={rc2}")

    accepted = 0
    won_ns = _extract_ns(wins_out)
    if wins_out.exists() and wins_out.stat().st_size > 0:
        rep = store.ingest_jsonl(wins_out, workers=16, require_float64_roundtrip=True)
        if rep["invalid"] > 0:
            raise RuntimeError(f"ABORT: {tag} invalid={rep['invalid']}")
        accepted += int(rep["accepted"])
        print(
            f"  [{tag} INGEST] accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f} "
            f"(gap Top50: {rep['total_score'] - TOP50_SCORE:+.6f})",
            flush=True,
        )
        if rep["accepted"] > 0:
            accepted += run_snowball(store, won_ns, threads, tag, hopper_secs=hopper_secs)

    return accepted, won_ns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--near-margin", type=float, default=0.016)
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--stretch-top", type=int, default=240)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--hopper-secs", type=int, default=45)
    ap.add_argument("--extra-csvs", type=str, default="public_cache/submissions_sync")
    ap.add_argument("--no-round2", action="store_true")
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    start_score = store.summary()["total_score"]
    extra_dir = (PROJECT_ROOT / args.extra_csvs) if args.extra_csvs else None
    t0 = time.time()

    print(
        f"================ FAULT-LINE DP + STRETCH CAMPAIGN (start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )
    acc1, won1 = run_round(
        store, "fault_dp_r1", args.near_margin, args.top_k, args.stretch_top,
        args.threads, extra_dir, args.hopper_secs,
    )
    print(format_progress_bar(1, 2 if (acc1 > 0 and not args.no_round2) else 1, time.time() - t0, acc1, store.summary()["total_score"]), flush=True)

    acc2 = 0
    won2: list[int] = []
    if acc1 > 0 and not args.no_round2:
        acc2, won2 = run_round(
            store, "fault_dp_r2", 0.022, args.top_k, 360,
            args.threads, extra_dir, args.hopper_secs,
        )
        print(format_progress_bar(2, 2, time.time() - t0, acc1 + acc2, store.summary()["total_score"]), flush=True)

    if acc1 + acc2 > 0:
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
        _refresh_gap_table(store)
        print("\n--- Running scripts/verify_store.py ---", flush=True)
        _run_stream([sys.executable, str(PROJECT_ROOT / "scripts" / "verify_store.py")], prefix="  ")

    end_score = store.summary()["total_score"]
    print(
        f"\nFAULT-DP CAMPAIGN DONE in {_fmt_dur(time.time() - t0)} | total_accepted={acc1 + acc2} "
        f"r1_won={won1} r2_won={won2} delta_score={end_score - start_score:+.3e} "
        f"total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
