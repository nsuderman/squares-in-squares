#!/usr/bin/env python3
"""Cycle 28B orchestrator: RTX 5060 Ti Blackwell GPU Batch-Melting of shear-forge v3 non-45° sawtooth-seam seeds."""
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
from squares.store import BestStore  # type: ignore

TOP50 = 22.0321402157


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
    return (
        int(res.get("accepted", res.get("improved", 0))),
        int(res.get("invalid", 0)),
        float(load_manifest(store_dir / "manifest.json")["total_score"]),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--keep", type=int, default=96)
    ap.add_argument("--max-seeds", type=int, default=512)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--snowball", action="store_true")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    gpu_bin = str(ROOT / "cuda/gpu_soft_melt")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    start_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 28B GPU SHEAR-MELT START | targets={len(targets)} max_seeds={args.max_seeds} "
        f"rounds={args.rounds} reps/n={args.rounds * 512} keep={args.keep} threads={args.threads} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for idx, n in enumerate(targets, 1):
        if n > 512:
            print(f"[skip] n={n} > MAX_M=512", flush=True)
            continue
        cur_l = float(load_manifest(store_dir / "manifest.json")["puzzles"][str(n)]["L_str"])
        l_tgt = max(math.sqrt(n) + 1e-4, cur_l - 0.004)
        smlt_bin = f"/tmp/c28_smlt_{n}.bin"
        modf_bin = f"/tmp/c28_modf_{n}.bin"
        out_jsonl = f"/tmp/c28_gpumelt_{n}.jsonl"
        dummy_jsonl = "/tmp/c28_dummy.jsonl"
        for p in (smlt_bin, modf_bin, out_jsonl, dummy_jsonl):
            if os.path.exists(p):
                os.remove(p)

        t_n = time.time()
        r_exp = subprocess.run(
            [
                rust_bin, "shear-forge",
                "--store", str(store_dir),
                "--ns", str(n),
                "--max-milp", "0",
                "--max-relax", str(args.max_seeds),
                "--export-smlt", smlt_bin,
                "--out-jsonl", dummy_jsonl,
                "--threads", str(args.threads),
            ],
            env=env, cwd=str(ROOT),
        )
        if r_exp.returncode != 0:
            print(f"ERROR: shear-forge export failed on n={n} rc={r_exp.returncode}", flush=True)
            return r_exp.returncode

        r_gpu = subprocess.run(
            [
                gpu_bin,
                "--n", str(n),
                "--l-tgt", str(l_tgt),
                "--l-cur", str(cur_l),
                "--rounds", str(args.rounds),
                "--keep", str(args.keep),
                "--seed", str(2800 + n),
                "--init-bin", smlt_bin,
                "--out", modf_bin,
            ],
            env=env, cwd=str(ROOT),
        )
        if r_gpu.returncode != 0:
            print(f"ERROR: gpu_soft_melt failed on n={n} rc={r_gpu.returncode}", flush=True)
            return r_gpu.returncode

        r_prom = subprocess.run(
            [
                rust_bin, "rect-forge-promote",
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
            env=env, cwd=str(ROOT),
        )
        if r_prom.returncode != 0:
            print(f"ERROR: rect-forge-promote failed on n={n} rc={r_prom.returncode}", flush=True)
            return r_prom.returncode

        mw, mi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += mw
        total_invalid += mi
        if mi > 0:
            print(f"ABORT: invalid={mi} detected during official certification!", flush=True)
            return 2

        if mw > 0:
            hop_jsonl = f"/tmp/c28b_hop_{n}.jsonl"
            pol_jsonl = f"/tmp/c28b_pol_{n}.jsonl"
            cl_jsonl = f"/tmp/c28b_cl_{n}.jsonl"
            for p in (hop_jsonl, pol_jsonl, cl_jsonl):
                if os.path.exists(p):
                    os.remove(p)
            subprocess.run(
                [
                    rust_bin, "hopper",
                    "--store", str(store_dir), "--n", str(n), "--seconds", "60",
                    "--out-jsonl", hop_jsonl, "--threads", str(args.threads), "--seed", str(2800 + n),
                ],
                env=env, cwd=str(ROOT), check=True,
            )
            hw, hi, cur_score = ingest_file(store_dir, hop_jsonl, workers=args.threads)
            total_wins += hw
            total_invalid += hi
            if hi > 0:
                return 2
            subprocess.run(
                [rust_bin, "slp-polish", "--store", str(store_dir), "--ns", str(n), "--out-jsonl", pol_jsonl],
                env=env, cwd=str(ROOT), check=True,
            )
            pw, pi, cur_score = ingest_file(store_dir, pol_jsonl, workers=args.threads)
            total_wins += pw
            total_invalid += pi
            if pi > 0:
                return 2
            subprocess.run(
                [rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl],
                env=env, cwd=str(ROOT), check=True,
            )
            cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
            total_wins += cw
            total_invalid += ci
            if ci > 0:
                return 2
            print(
                f"WIN HARVEST n={n} | melt={mw} hop={hw} pol={pw} cl={cw} "
                f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
                flush=True,
            )

        pct = 100.0 * idx / len(targets)
        print(
            f"STATUS {fmt_bar(idx, len(targets))} {pct:5.1f}% | {idx}/{len(targets)} n={n} "
            f"dt={time.time() - t_n:.1f}s elapsed={time.time() - t0:.1f}s "
            f"wins={total_wins} invalid={total_invalid} "
            f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )

    if args.snowball and total_wins > 0:
        print(f"\nSNOWBALL START (wins={total_wins}) -> closure + graft-milp", flush=True)
        cl_jsonl = "/tmp/c28b_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c28b_snowball_graft.jsonl"
        for p in (cl_jsonl, gm_jsonl):
            if os.path.exists(p):
                os.remove(p)
        subprocess.run([rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl], env=env, cwd=str(ROOT), check=True)
        cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
        total_wins += cw
        total_invalid += ci
        if ci > 0:
            return 2
        subprocess.run(
            [rust_bin, "graft-milp", "--store", str(store_dir), "--ns", "200-1000", "--out-jsonl", gm_jsonl, "--threads", str(args.threads)],
            env=env, cwd=str(ROOT), check=True,
        )
        gw, gi, cur_score = ingest_file(store_dir, gm_jsonl, workers=args.threads)
        total_wins += gw
        total_invalid += gi
        if gi > 0:
            return 2

    delta = cur_score - start_score
    print(
        f"\nCYCLE 28B GPU SHEAR-MELT DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
