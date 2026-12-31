#!/usr/bin/env python3
"""Cycle 23 orchestrator: Full-box unfrozen f64 RFOM-FULL (grow n-1->n, drop n+1->n, teleport n->n) + wave snowball."""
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
    ap.add_argument("--max-voids", type=int, default=40)
    ap.add_argument("--max-drops", type=int, default=32)
    ap.add_argument("--max-teleports", type=int, default=60)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--snowball", action="store_true")
    ap.add_argument("--wave", action="store_true", help="Enqueue n+1 and n-1 when n wins")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")

    init_targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    queue: deque[int] = deque(init_targets)
    queued_set: set[int] = set(init_targets)
    total_planned = len(init_targets)

    start_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    done = 0
    t0 = time.time()

    print(
        f"CYCLE 23 RFOM-FULL START | targets={len(init_targets)} voids={args.max_voids} "
        f"drops={args.max_drops} tele={args.max_teleports} threads={args.threads} wave={args.wave} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    while queue:
        n = queue.popleft()
        done += 1
        out_jsonl = f"/tmp/c23_rfom_{n}.jsonl"
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)

        t_n = time.time()
        r = subprocess.run(
            [
                rust_bin,
                "rfom-full",
                "--store", str(store_dir),
                "--n", str(n),
                "--max-voids", str(args.max_voids),
                "--max-drops", str(args.max_drops),
                "--max-teleports", str(args.max_teleports),
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
                "--out-jsonl", out_jsonl,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r.returncode != 0:
            print(f"ERROR: rfom-full failed on n={n} rc={r.returncode}", flush=True)
            return r.returncode

        bw, bi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += bw
        total_invalid += bi
        if bi > 0:
            print(f"ABORT: invalid={bi} detected during official certification!", flush=True)
            return 2

        if bw > 0:
            hop_jsonl = f"/tmp/c23_hop_{n}.jsonl"
            pol_jsonl = f"/tmp/c23_pol_{n}.jsonl"
            cl_jsonl = f"/tmp/c23_cl_{n}.jsonl"
            for p in (hop_jsonl, pol_jsonl, cl_jsonl):
                if os.path.exists(p):
                    os.remove(p)
            subprocess.run(
                [
                    rust_bin, "hopper",
                    "--store", str(store_dir), "--n", str(n), "--seconds", "60",
                    "--out-jsonl", hop_jsonl, "--threads", str(args.threads), "--seed", str(2300 + n),
                ],
                env=env, cwd=str(ROOT), check=True,
            )
            hw, hi, cur_score = ingest_file(store_dir, hop_jsonl, workers=args.threads)
            total_wins += hw
            total_invalid += hi
            if hi > 0:
                return 2
            subprocess.run(
                [
                    rust_bin, "slp-polish",
                    "--store", str(store_dir), "--ns", str(n), "--out-jsonl", pol_jsonl,
                ],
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
                f"WIN HARVEST n={n} | rfom={bw} hop={hw} pol={pw} cl={cw} "
                f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
                flush=True,
            )
            if args.wave:
                for nxt in (n + 1, n - 1):
                    if 2 <= nxt <= 1000 and nxt not in queued_set:
                        queue.append(nxt)
                        queued_set.add(nxt)
                        total_planned += 1
                        print(f"WAVE ENQUEUE: n={nxt} (triggered by win at n={n})", flush=True)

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
        cl_jsonl = "/tmp/c23_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c23_snowball_graft.jsonl"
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
        f"\nCYCLE 23 RFOM-FULL DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
