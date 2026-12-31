#!/usr/bin/env python3
"""Cycle 14 thin orchestrator: Blackwell sm_120 GPU MODULE-FORGE + Rust rect-LP & stacked-box promoter."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.store import BestStore  # type: ignore

TOP50 = 22.0321402157

# (target_n, m, W_tgt, H_fixed, copies, u_cols, k_rows)
SPECS_14A = [
    (229, 40,  5.645, 7.822,  2, 10, 15),
    (229, 79,  5.645, 15.645, 1, 10, 15),
    (229, 94,  6.645, 15.645, 1, 9,  15),
    (585, 51,  6.688, 8.229,  3, 18, 24),
    (585, 77,  6.688, 12.344, 2, 18, 24),
    (585, 89,  7.688, 12.344, 2, 17, 24),
    (585, 153, 6.688, 24.688, 1, 18, 24),
    (685, 83,  6.672, 13.336, 2, 20, 26),
    (685, 96,  7.672, 13.336, 2, 19, 26),
    (401, 121, 6.526, 20.526, 1, 14, 20),
    (401, 141, 7.526, 20.526, 1, 13, 20),
    (797, 91,  6.717, 14.358, 2, 22, 28),
]


def load_manifest(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def ingest_file(store_dir: Path, jsonl_path: str, workers: int = 24) -> tuple[int, int, float]:
    if not os.path.exists(jsonl_path) or os.path.getsize(jsonl_path) == 0:
        return 0, 0, float(load_manifest(store_dir / "manifest.json")["total_score"])
    store = BestStore(str(store_dir))
    res = store.ingest_jsonl(jsonl_path, workers=workers, require_float64_roundtrip=True)
    return int(res.get("improved", 0)), int(res.get("invalid", 0)), float(load_manifest(store_dir / "manifest.json")["total_score"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1401)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    gpu_bin = str(ROOT / "cuda/gpu_module_forge")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    start_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 14 GPU MODULE-FORGE START | specs={len(SPECS_14A)} rounds={args.rounds} "
        f"keep={args.keep} reps/spec={args.rounds * 512} start_score={start_score:.10f} "
        f"(gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for idx, (tn, m, w_tgt, h_fix, copies, u_cols, k_rows) in enumerate(SPECS_14A, 1):
        bin_path = f"/tmp/c14_mod_{idx}.bin"
        out_jsonl = f"/tmp/c14_mod_{idx}.jsonl"
        for p in (bin_path, out_jsonl):
            if os.path.exists(p):
                os.remove(p)

        r_gpu = subprocess.run(
            [
                gpu_bin,
                "--m", str(m),
                "--w", str(w_tgt),
                "--h", str(h_fix),
                "--rounds", str(args.rounds),
                "--keep", str(args.keep),
                "--seed", str(args.seed + idx * 97),
                "--out", bin_path,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_gpu.returncode != 0:
            print(f"ERROR: gpu_module_forge failed on spec {idx} rc={r_gpu.returncode}", flush=True)
            return r_gpu.returncode

        r_prom = subprocess.run(
            [
                rust_bin,
                "rect-forge-promote",
                "--in-bin", bin_path,
                "--store", str(store_dir),
                "--target-n", str(tn),
                "--copies", str(copies),
                "--u-cols", str(u_cols),
                "--k-rows", str(k_rows),
                "--w-tgt", str(w_tgt),
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
                "--out-jsonl", out_jsonl,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_prom.returncode != 0:
            print(f"ERROR: rect-forge-promote failed on spec {idx} rc={r_prom.returncode}", flush=True)
            return r_prom.returncode

        bw, bi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += bw
        total_invalid += bi
        pct = 100.0 * idx / len(SPECS_14A)
        print(
            f"STATUS {fmt_bar(idx, len(SPECS_14A))} {pct:5.1f}% | {idx}/{len(SPECS_14A)} "
            f"elapsed={time.time() - t0:.1f}s wins={total_wins} invalid={total_invalid} "
            f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )
        if bi > 0:
            print(f"ABORT: invalid={bi} detected during official certification!", flush=True)
            return 2

    if total_wins > 0:
        print(f"\nSNOWBALL START (wins={total_wins}) -> closure + graft-milp", flush=True)
        cl_jsonl = "/tmp/c14_snowball_closure.jsonl"
        if os.path.exists(cl_jsonl):
            os.remove(cl_jsonl)
        subprocess.run([rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl], env=env, cwd=str(ROOT), check=True)
        cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
        total_wins += cw
        total_invalid += ci
        print(f"SNOWBALL CLOSURE | wins={cw} invalid={ci} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}", flush=True)
        if ci > 0:
            return 2

    delta = cur_score - start_score
    print(
        f"\nCYCLE 14 GPU MODULE-FORGE DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
