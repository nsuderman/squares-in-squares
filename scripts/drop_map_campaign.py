#!/usr/bin/env python3
"""Cycle 28A orchestrator: Exhaustive n+1 -> n deletion map + multi-basin Force-Guided Hopper."""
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
    return (
        int(res.get("accepted", res.get("improved", 0))),
        int(res.get("invalid", 0)),
        float(load_manifest(store_dir / "manifest.json")["total_score"]),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--max-candidates", type=int, default=350)
    ap.add_argument("--hopper-seconds", type=float, default=75.0)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--all-below", type=int, default=460)
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--snowball", action="store_true")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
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
        f"CYCLE 28A DROP-MAP START | targets={len(targets)} max_cands={args.max_candidates} "
        f"hopper_s={args.hopper_seconds} all_below={args.all_below} threads={args.threads} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for idx, n in enumerate(targets, 1):
        out_jsonl = f"/tmp/c28_drop_{n}.jsonl"
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)
        cmd = [
            rust_bin, "transfer",
            "--store", str(store_dir),
            "--n", str(n),
            "--hopper-seconds", str(args.hopper_seconds),
            "--threads", str(args.threads),
            "--clearance", str(args.clearance),
            "--out-jsonl", out_jsonl,
        ]
        if n + 1 <= args.all_below:
            cmd.append("--all-removals")
        else:
            cmd.extend(["--max-candidates", str(args.max_candidates)])

        t_n = time.time()
        r = subprocess.run(cmd, env=env, cwd=str(ROOT))
        if r.returncode != 0:
            print(f"ERROR: transfer failed on n={n} rc={r.returncode}", flush=True)
            return r.returncode

        tw, ti, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += tw
        total_invalid += ti
        if ti > 0:
            print(f"ABORT: invalid={ti} detected during official certification!", flush=True)
            return 2

        if tw > 0:
            pol_jsonl = f"/tmp/c28_drop_pol_{n}.jsonl"
            cl_jsonl = f"/tmp/c28_drop_cl_{n}.jsonl"
            for p in (pol_jsonl, cl_jsonl):
                if os.path.exists(p):
                    os.remove(p)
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
                f"WIN HARVEST n={n} | drop={tw} pol={pw} cl={cw} "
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
        cl_jsonl = "/tmp/c28a_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c28a_snowball_graft.jsonl"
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
        f"\nCYCLE 28A DROP-MAP DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
