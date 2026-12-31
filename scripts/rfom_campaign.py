#!/usr/bin/env python3
"""Cycle 22 orchestrator: GPU ROOM FOR ONE MORE (n-1 / n-2 -> n void insertion + mega-cavity GPU melt -> HiGHS SLP)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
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
    jp = Path(jsonl_path)
    if not jp.exists() or jp.stat().st_size == 0:
        return 0, 0, float(load_manifest(store_dir / "manifest.json")["total_score"])
    store = BestStore(store_dir)
    res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
    return int(res.get("accepted", res.get("improved", 0))), int(res.get("invalid", 0)), float(load_manifest(store_dir / "manifest.json")["total_score"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--num-cavities", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2201)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--pub-best", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--snowball", action="store_true")
    ap.add_argument("--wave", action="store_true", help="Automatically enqueue n+1 when n wins")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    pub_best_path = ROOT / args.pub_best
    board = load_board(pub_best_path)
    manifest = load_manifest(store_dir / "manifest.json")
    init_targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    queue: deque[int] = deque(init_targets)
    queued_set: set[int] = set(init_targets)
    total_planned = len(init_targets)

    gpu_bin = str(ROOT / "cuda/gpu_cavity_forge")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    start_score = float(manifest["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    done = 0
    t0 = time.time()

    print(
        f"CYCLE 22 GPU ROOM-FOR-ONE-MORE START | targets={len(init_targets)} cavs={args.num_cavities} "
        f"rounds={args.rounds} keep={args.keep} reps/n={args.rounds * 512} wave={args.wave} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    while queue:
        n = queue.popleft()
        done += 1
        cur_l = float(load_manifest(store_dir / "manifest.json")["puzzles"][str(n)]["L_str"])
        l_tgt = cur_l - 0.0004

        cav_bin = f"/tmp/c22_cav_{n}.bin"
        modf_bin = f"/tmp/c22_out_{n}.bin"
        out_jsonl = f"/tmp/c22_out_{n}.jsonl"
        for p in (cav_bin, modf_bin, out_jsonl):
            if os.path.exists(p):
                os.remove(p)

        t_n = time.time()
        r_seed = subprocess.run(
            [
                rust_bin,
                "rfom-cavities",
                "--store", str(store_dir),
                "--pub-best", str(pub_best_path),
                "--n", str(n),
                "--num-cavities", str(args.num_cavities),
                "--out-bin", cav_bin,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_seed.returncode != 0:
            print(f"SKIP: rfom-cavities returned rc={r_seed.returncode} for n={n}", flush=True)
            continue

        r_gpu = subprocess.run(
            [
                gpu_bin,
                "--in", cav_bin,
                "--rounds", str(args.rounds),
                "--keep", str(args.keep),
                "--seed", str(args.seed + done * 193),
                "--out", modf_bin,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_gpu.returncode != 0:
            print(f"ERROR: gpu_cavity_forge failed on n={n} rc={r_gpu.returncode}", flush=True)
            return r_gpu.returncode

        r_prom = subprocess.run(
            [
                rust_bin,
                "rect-forge-promote",
                "--in-bin", modf_bin,
                "--store", str(store_dir),
                "--target-n", str(n),
                "--copies", "1",
                "--u-cols", "0",
                "--k-rows", "0",
                "--w-tgt", str(l_tgt),
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
                "--skip-rect",
                "--out-jsonl", out_jsonl,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_prom.returncode != 0:
            print(f"ERROR: rect-forge-promote --skip-rect failed on n={n} rc={r_prom.returncode}", flush=True)
            return r_prom.returncode

        bw, bi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += bw
        total_invalid += bi
        if bi > 0:
            print(f"ABORT: invalid={bi} detected during official certification!", flush=True)
            return 2

        if bw > 0:
            hop_jsonl = f"/tmp/c22_hop_{n}.jsonl"
            cl_jsonl = f"/tmp/c22_cl_{n}.jsonl"
            for p in (hop_jsonl, cl_jsonl):
                if os.path.exists(p):
                    os.remove(p)
            subprocess.run(
                [
                    rust_bin,
                    "hopper",
                    "--store", str(store_dir),
                    "--n", str(n),
                    "--seconds", "90",
                    "--out-jsonl", hop_jsonl,
                    "--threads", str(args.threads),
                    "--seed", str(args.seed + n),
                ],
                env=env,
                cwd=str(ROOT),
                check=True,
            )
            hw, hi, cur_score = ingest_file(store_dir, hop_jsonl, workers=args.threads)
            total_wins += hw
            total_invalid += hi
            if hi > 0:
                print(f"ABORT: invalid={hi} detected during hopper certification!", flush=True)
                return 2
            subprocess.run(
                [rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl],
                env=env,
                cwd=str(ROOT),
                check=True,
            )
            cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
            total_wins += cw
            total_invalid += ci
            if ci > 0:
                print(f"ABORT: invalid={ci} detected during closure certification!", flush=True)
                return 2
            print(
                f"WIN HARVEST n={n} | hop_wins={hw} cl_wins={cw} score={cur_score:.10f} "
                f"gap50={cur_score - TOP50:+.6f}",
                flush=True,
            )
            if args.wave and n + 1 <= 1000 and (n + 1) not in queued_set:
                queue.append(n + 1)
                queued_set.add(n + 1)
                total_planned += 1
                print(f"WAVE ENQUEUE: n={n + 1} (triggered by win at n={n})", flush=True)

        pct = 100.0 * done / max(1, total_planned)
        print(
            f"STATUS {fmt_bar(done, total_planned)} {pct:5.1f}% | {done}/{total_planned} n={n} "
            f"dt={time.time() - t_n:.1f}s elapsed={time.time() - t0:.1f}s "
            f"wins={total_wins} invalid={total_invalid} "
            f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )

    if args.snowball and total_wins > 0:
        print(f"\nSNOWBALL START (wins={total_wins}) -> closure + graft-milp", flush=True)
        cl_jsonl = "/tmp/c22_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c22_snowball_graft.jsonl"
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
        f"\nCYCLE 22 GPU RFOM DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
