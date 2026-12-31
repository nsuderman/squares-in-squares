#!/usr/bin/env python3
"""Cycle 16 orchestrator: High-Angle Flex FORGE (de-novo SMLT seeds) -> GPU Soft-Melt (RTX 5060 Ti) -> Rust zero-inflation HiGHS SLP."""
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


def load_board(path: Path) -> dict[int, float]:
    with open(path) as f:
        bl = json.load(f)
    if isinstance(bl, list):
        if isinstance(bl[0], dict):
            return {int(d["n"]): float(d["L"]) for d in bl}
        return {i + 1: float(v) for i, v in enumerate(bl)}
    return {int(k): float(v) for k, v in bl.items()}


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
    ap.add_argument("--ns", default="229,239,266,303,305,327,401,449")
    ap.add_argument("--steps", type=int, default=120000)
    ap.add_argument("--max-slp", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1601)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--pub-best", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--snowball", action="store_true", default=True)
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    pub_best_path = ROOT / args.pub_best
    board = load_board(pub_best_path)
    manifest = load_manifest(store_dir / "manifest.json")
    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]

    gpu_bin = str(ROOT / "cuda/gpu_soft_melt")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    start_score = float(manifest["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    forge_wins = 0
    melt_wins = 0
    t0 = time.time()

    print(
        f"CYCLE 16 FORGE->GPU SOFT-MELT START | targets={targets} steps={args.steps} "
        f"max_slp={args.max_slp} rounds={args.rounds} keep={args.keep} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for idx, n in enumerate(targets, 1):
        cur_l = float(load_manifest(store_dir / "manifest.json")["puzzles"][str(n)]["L_str"])
        pub_l = board[n]
        l_tgt = pub_l if pub_l < cur_l - 1e-5 else cur_l - 0.001

        forge_jsonl = f"/tmp/c16_forge_{n}.jsonl"
        forge_bin = f"/tmp/c16_forge_{n}.bin"
        melt_bin = f"/tmp/c16_melt_{n}.bin"
        melt_jsonl = f"/tmp/c16_melt_{n}.jsonl"
        for p in (forge_jsonl, forge_bin, melt_bin, melt_jsonl):
            if os.path.exists(p):
                os.remove(p)

        t_n = time.time()
        r_forge = subprocess.run(
            [
                rust_bin,
                "forge",
                "--store", str(store_dir),
                "--pub-best", str(pub_best_path),
                "--ns", str(n),
                "--mode", "both",
                "--steps", str(args.steps),
                "--max-slp", str(args.max_slp),
                "--export-smlt", forge_bin,
                "--out-jsonl", forge_jsonl,
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_forge.returncode != 0:
            print(f"ERROR: forge failed on n={n} rc={r_forge.returncode}", flush=True)
            return r_forge.returncode

        r_gpu = subprocess.run(
            [
                gpu_bin,
                "--n", str(n),
                "--l-tgt", str(l_tgt),
                "--l-cur", str(cur_l),
                "--rounds", str(args.rounds),
                "--keep", str(args.keep),
                "--seed", str(args.seed + idx * 137),
                "--init-bin", forge_bin,
                "--out", melt_bin,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_gpu.returncode != 0:
            print(f"ERROR: gpu_soft_melt failed on n={n} rc={r_gpu.returncode}", flush=True)
            return r_gpu.returncode

        r_prom = subprocess.run(
            [
                rust_bin,
                "rect-forge-promote",
                "--in-bin", melt_bin,
                "--store", str(store_dir),
                "--target-n", str(n),
                "--copies", "1",
                "--u-cols", "0",
                "--k-rows", "0",
                "--w-tgt", str(l_tgt),
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
                "--skip-rect",
                "--out-jsonl", melt_jsonl,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_prom.returncode != 0:
            print(f"ERROR: rect-forge-promote --skip-rect failed on n={n} rc={r_prom.returncode}", flush=True)
            return r_prom.returncode

        fw, fi, cur_score = ingest_file(store_dir, forge_jsonl, workers=args.threads)
        mw, mi, cur_score = ingest_file(store_dir, melt_jsonl, workers=args.threads)
        forge_wins += fw
        melt_wins += mw
        total_wins += fw + mw
        total_invalid += fi + mi
        pct = 100.0 * idx / len(targets)
        print(
            f"STATUS {fmt_bar(idx, len(targets))} {pct:5.1f}% | {idx}/{len(targets)} n={n} "
            f"dt={time.time() - t_n:.1f}s elapsed={time.time() - t0:.1f}s "
            f"wins={total_wins} (forge={forge_wins}, melt={melt_wins}) invalid={total_invalid} "
            f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )
        if fi + mi > 0:
            print(f"ABORT: invalid={fi + mi} detected during official certification!", flush=True)
            return 2

    if args.snowball and total_wins > 0:
        print(f"\nSNOWBALL START (wins={total_wins}) -> closure + graft-milp", flush=True)
        cl_jsonl = "/tmp/c16_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c16_snowball_graft.jsonl"
        for p in (cl_jsonl, gm_jsonl):
            if os.path.exists(p):
                os.remove(p)
        subprocess.run([rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl], env=env, cwd=str(ROOT), check=True)
        cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
        total_wins += cw
        total_invalid += ci
        print(f"SNOWBALL CLOSURE | wins={cw} invalid={ci} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}", flush=True)
        if ci > 0:
            return 2
        subprocess.run(
            [
                rust_bin,
                "graft-milp",
                "--store", str(store_dir),
                "--ns", "200-1000",
                "--out-jsonl", gm_jsonl,
                "--threads", str(args.threads),
            ],
            env=env,
            cwd=str(ROOT),
            check=True,
        )
        gw, gi, cur_score = ingest_file(store_dir, gm_jsonl, workers=args.threads)
        total_wins += gw
        total_invalid += gi
        print(f"SNOWBALL GRAFT-MILP | wins={gw} invalid={gi} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}", flush=True)
        if gi > 0:
            return 2

    delta = cur_score - start_score
    print(
        f"\nCYCLE 16 FORGE->GPU SOFT-MELT DONE in {time.time() - t0:.1f}s | "
        f"wins={total_wins} (forge={forge_wins}, melt={melt_wins}) "
        f"invalid={total_invalid} delta_score={delta:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
