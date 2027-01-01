#!/usr/bin/env python3
"""Cycle 34 Engine 34B: `packer hop` jam-line row-breaker & cluster-move basin hopper -> `fq`."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_packer_hop_then_fq,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0299835458
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _worker(args: tuple[str, int, float, float, float, float, int, int, int, str, list[str], str, float]) -> dict:
    store_dir_s, n, dl_try, lp, temp, amp, iters, maxit, seed, fq_name, fq_args, work_dir_s, cur_l = args
    _, sqs = load_store_packing(Path(store_dir_s), n)
    target_s = cur_l - dl_try
    p_args = [
        "--iters", str(iters),
        "--maxit", str(maxit),
        "--temp", f"{temp:.3f}",
        "--amp", f"{amp:.3f}",
        "--linepen", f"{lp:.3f}",
        "--descend", "0.0005",
        "--seed", str(seed),
        "--quiet",
    ]
    tag = f"pk_{n}_{dl_try:.3f}_lp{lp:.2f}_{seed}_{os.getpid()}"
    res = run_packer_hop_then_fq(
        sqs, target_s, p_args, fq_args, Path(work_dir_s), tag,
        timeout_packer=120.0, timeout_fq=65.0,
    )
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": ""}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"dl{dl_try:.3f}_lp{lp:.2f}_t{temp:.2f}_{fq_name}",
    }


def select_targets(store_dir: Path, top: int, offset: int = 0) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    gaps = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        ds = (cur_l - float(ref[n - 1])) / math.sqrt(n)
        if ds > 1e-10:
            gaps.append((ds, n))
    gaps.sort(reverse=True)
    return [n for _, n in gaps[offset : offset + top]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--iters", type=int, default=250)
    ap.add_argument("--maxit", type=int, default=600)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = select_targets(store_dir, top=args.top, offset=args.offset)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 34 [34B] PACKER HOP START | offset={args.offset} targets={len(targets)} "
        f"iters={args.iters} maxit={args.maxit} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    configs = [
        (0.002, 0.05, 0.25, 0.8),
        (0.002, 0.15, 0.50, 1.3),
        (0.005, 0.05, 0.50, 0.8),
        (0.005, 0.15, 0.25, 1.3),
        (0.010, 0.05, 0.25, 1.3),
        (0.010, 0.15, 0.50, 0.8),
        (0.018, 0.05, 0.50, 1.3),
        (0.018, 0.15, 0.25, 0.8),
    ]
    with tempfile.TemporaryDirectory(prefix="pkhop34_") as tmp_dir:
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for n in batch:
                cur_l = float(entries[str(n)]["L_str"])
                for idx, (dl_try, lp, temp, amp) in enumerate(configs):
                    seed = 34500 + n * 43 + idx
                    if idx % 2 == 0:
                        fq_name = "soft14"
                        fq_args = [
                            "--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015",
                            "--seed", str(seed + 17), "--finish", "--deadline", "25",
                        ]
                    else:
                        fq_name = "lo1015"
                        fq_args = ["--loosen", "1.015", "--finish", "--deadline", "25"]
                    jobs.append((str(store_dir), n, dl_try, lp, temp, amp, args.iters, args.maxit, seed, fq_name, fq_args, tmp_dir, cur_l))

            best_cand: dict[int, tuple[float, str, list]] = {}
            ok_cnt = 0
            best_dl = 1.0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["dl"] is not None and r["dl"] < best_dl:
                            best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["tag"], r["sqs"])

            jp = Path(tmp_dir) / f"c34b_{b_start}.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c34b_pkhop_{tag}")
                print(f"  CANDIDATE n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)

            bw = 0
            if jp.exists() and jp.stat().st_size > 0:
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi_inv = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi_inv
                if bi_inv > 0:
                    print(f"ABORT: invalid={bi_inv}!", flush=True)
                    return 2
                if bw > 0:
                    cl_path = Path("/tmp/c34b_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run(
                        [RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)],
                        env=env, cwd=str(ROOT), check=True,
                    )
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        cw = int(cres.get("accepted", cres.get("improved", 0)))
                        bw += cw
                        total_wins += cw
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            done = min(len(targets), b_start + len(batch))
            pct = 100.0 * done / max(1, len(targets))
            print(
                f"STATUS {fmt_bar(done, len(targets))} {pct:5.1f}% | {done}/{len(targets)} "
                f"ok={ok_cnt}/{len(jobs)} best_dL={best_dl:+.3e} batch_wins={bw} "
                f"wins={total_wins} invalid={total_invalid} elapsed={time.time()-t0:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 34 [34B] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
