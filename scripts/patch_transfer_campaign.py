#!/usr/bin/env python3
"""Cycle 24 orchestrator: Cross-Packing Geometric Patch Transfer -> full-box f64 L-BFGS -> HiGHS SLP -> snowball."""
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
    ap.add_argument("--library", default="scratch/patch_library.json")
    ap.add_argument("--ns", required=True)
    ap.add_argument("--top-k", type=int, default=48)
    ap.add_argument("--max-match-err", type=float, default=0.14)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--snowball", action="store_true")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    lib_path = ROOT / args.library
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")

    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    start_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 24 PATCH TRANSFER START | targets={len(targets)} top_k={args.top_k} "
        f"max_err={args.max_match_err} threads={args.threads} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for idx, n in enumerate(targets, 1):
        out_jsonl = f"/tmp/c24_ptx_{n}.jsonl"
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)
        t_n = time.time()
        r = subprocess.run(
            [
                rust_bin, "patch-transfer",
                "--library", str(lib_path),
                "--store", str(store_dir),
                "--n", str(n),
                "--top-k", str(args.top_k),
                "--max-match-err", str(args.max_match_err),
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
                "--out-jsonl", out_jsonl,
            ],
            env=env, cwd=str(ROOT),
        )
        if r.returncode != 0:
            print(f"ERROR: patch-transfer failed on n={n} rc={r.returncode}", flush=True)
            return r.returncode

        bw, bi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += bw
        total_invalid += bi
        if bi > 0:
            print(f"ABORT: invalid={bi} detected during official certification!", flush=True)
            return 2

        if bw > 0:
            hop_jsonl = f"/tmp/c24_hop_{n}.jsonl"
            pol_jsonl = f"/tmp/c24_pol_{n}.jsonl"
            cl_jsonl = f"/tmp/c24_cl_{n}.jsonl"
            for p in (hop_jsonl, pol_jsonl, cl_jsonl):
                if os.path.exists(p):
                    os.remove(p)
            subprocess.run(
                [
                    rust_bin, "hopper",
                    "--store", str(store_dir), "--n", str(n), "--seconds", "60",
                    "--out-jsonl", hop_jsonl, "--threads", str(args.threads), "--seed", str(2400 + n),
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
                f"WIN HARVEST n={n} | ptx={bw} hop={hw} pol={pw} cl={cw} "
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
        cl_jsonl = "/tmp/c24_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c24_snowball_graft.jsonl"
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
        f"\nCYCLE 24 PATCH TRANSFER DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
