#!/usr/bin/env python3
"""Cycle 29 orchestrator: k -> k +/- s curved-band family-scale -> official certify -> per-win hopper/polish/closure."""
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
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"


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


def compute_gap_targets(store_dir: Path) -> list[int]:
    manifest = load_manifest(store_dir / "manifest.json")
    entries = manifest.get("entries", manifest.get("puzzles", manifest))
    with open(JOEGUN_BEST) as f:
        ref = json.load(f)
    gaps: list[tuple[float, int]] = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        ref_l = float(ref[n - 1])
        dscore = (cur_l - ref_l) / math.sqrt(n)
        if dscore > 1e-10:
            gaps.append((dscore, n))
    gaps.sort(reverse=True)
    return [n for _, n in gaps]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True, help="Comma-separated ns or 'gaps'")
    ap.add_argument("--max-relax", type=int, default=96)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--snowball", action="store_true")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")

    if args.ns.strip().lower() == "gaps":
        targets = compute_gap_targets(store_dir)
    else:
        targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]

    start_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 29 FAMILY-SCALE START | targets={len(targets)} passes={args.passes} "
        f"max_relax={args.max_relax} threads={args.threads} clearance={args.clearance} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for p_idx in range(1, args.passes + 1):
        pass_targets = compute_gap_targets(store_dir) if args.ns.strip().lower() == "gaps" else targets
        pass_wins = 0
        print(f"\n--- PASS {p_idx}/{args.passes} (targets={len(pass_targets)}) ---", flush=True)
        for idx, n in enumerate(pass_targets, 1):
            out_jsonl = f"/tmp/c29_fscale_{n}.jsonl"
            if os.path.exists(out_jsonl):
                os.remove(out_jsonl)
            t_n = time.time()
            r = subprocess.run(
                [
                    rust_bin, "family-scale",
                    "--store", str(store_dir),
                    "--ns", str(n),
                    "--max-relax", str(args.max_relax),
                    "--threads", str(args.threads),
                    "--clearance", str(args.clearance),
                    "--out-jsonl", out_jsonl,
                ],
                env=env, cwd=str(ROOT),
            )
            if r.returncode != 0:
                print(f"ERROR: family-scale failed on n={n} rc={r.returncode}", flush=True)
                return r.returncode

            sw, si, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
            total_wins += sw
            pass_wins += sw
            total_invalid += si
            if si > 0:
                print(f"ABORT: invalid={si} detected during official certification!", flush=True)
                return 2

            if sw > 0:
                hop_jsonl = f"/tmp/c29_hop_{n}.jsonl"
                pol_jsonl = f"/tmp/c29_pol_{n}.jsonl"
                cl_jsonl = f"/tmp/c29_cl_{n}.jsonl"
                for p in (hop_jsonl, pol_jsonl, cl_jsonl):
                    if os.path.exists(p):
                        os.remove(p)
                subprocess.run(
                    [
                        rust_bin, "hopper",
                        "--store", str(store_dir), "--n", str(n), "--seconds", "60",
                        "--out-jsonl", hop_jsonl, "--threads", str(args.threads), "--seed", str(2900 + n),
                    ],
                    env=env, cwd=str(ROOT), check=True,
                )
                hw, hi, cur_score = ingest_file(store_dir, hop_jsonl, workers=args.threads)
                total_wins += hw
                pass_wins += hw
                total_invalid += hi
                if hi > 0:
                    return 2
                subprocess.run(
                    [rust_bin, "slp-polish", "--store", str(store_dir), "--ns", str(n), "--out-jsonl", pol_jsonl],
                    env=env, cwd=str(ROOT), check=True,
                )
                pw, pi, cur_score = ingest_file(store_dir, pol_jsonl, workers=args.threads)
                total_wins += pw
                pass_wins += pw
                total_invalid += pi
                if pi > 0:
                    return 2
                subprocess.run(
                    [rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl],
                    env=env, cwd=str(ROOT), check=True,
                )
                cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
                total_wins += cw
                pass_wins += cw
                total_invalid += ci
                if ci > 0:
                    return 2
                print(
                    f"WIN HARVEST n={n} | fscale={sw} hop={hw} pol={pw} cl={cw} "
                    f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
                    flush=True,
                )

            pct = 100.0 * idx / max(1, len(pass_targets))
            print(
                f"STATUS {fmt_bar(idx, len(pass_targets))} {pct:5.1f}% | P{p_idx} {idx}/{len(pass_targets)} n={n} "
                f"dt={time.time() - t_n:.1f}s elapsed={time.time() - t0:.1f}s "
                f"wins={total_wins} invalid={total_invalid} "
                f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
                flush=True,
            )

        if pass_wins == 0:
            print(f"PASS {p_idx} produced 0 wins; stopping early.", flush=True)
            break

    if args.snowball and total_wins > 0:
        print(f"\nSNOWBALL START (wins={total_wins}) -> closure + graft-milp", flush=True)
        cl_jsonl = "/tmp/c29_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c29_snowball_graft.jsonl"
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
        f"\nCYCLE 29 FAMILY-SCALE DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
