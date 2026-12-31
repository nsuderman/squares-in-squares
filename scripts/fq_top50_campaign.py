#!/usr/bin/env python3
"""Cycle 30 Engine 2A: `fq` multi-schedule homotopy & re-quench sweep (C1 ALM + rounded-square + soft-a0 + SQP)."""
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
from squares.fq_bridge import load_store_packing, run_fq_quench, write_jsonl_candidate  # type: ignore
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0298117254
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def compute_gap_targets(store_dir: Path, offset: int = 0, top: int = 60) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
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
    return [n for _, n in gaps[offset : offset + top]]


def _build_schedules(n: int, mode: str) -> list[tuple[str, list[str], float]]:
    if mode == "soft":
        return [
            ("soft_a08", ["--soft-a0", "0.08", "--soft-steps", "18", "--soft-kick", "0.012", "--seed", str(3101 + n), "--finish", "--deadline", "22"], 48.0),
            ("soft_a14", ["--soft-a0", "0.14", "--soft-steps", "20", "--soft-kick", "0.018", "--seed", str(3102 + n), "--finish", "--deadline", "25"], 52.0),
            ("soft_a22", ["--soft-a0", "0.22", "--soft-steps", "22", "--soft-kick", "0.025", "--seed", str(3103 + n), "--finish", "--deadline", "25"], 52.0),
        ]
    if mode == "fast":
        return [
            ("loosen102", ["--loosen", "1.02", "--finish", "--deadline", "22"], 45.0),
            ("loosen1035_k008", ["--loosen", "1.035", "--kick", "0.008", "--seed", str(3001 + n), "--finish", "--deadline", "25"], 50.0),
            ("round_r10", ["--round-r0", "0.10", "--round-steps", "18", "--round-kick", "0.015", "--round-compress", "--seed", str(3003 + n), "--finish", "--deadline", "30"], 60.0),
        ]
    return [
        ("loosen102", ["--loosen", "1.02", "--finish", "--deadline", "25"], 55.0),
        ("loosen1035_k008", ["--loosen", "1.035", "--kick", "0.008", "--seed", str(3001 + n), "--finish", "--deadline", "30"], 65.0),
        ("loosen105_k020_sqp", ["--loosen", "1.05", "--kick", "0.020", "--seed", str(3002 + n), "--sqp", "--finish", "--deadline", "30"], 65.0),
        ("round_r10", ["--round-r0", "0.10", "--round-steps", "18", "--round-kick", "0.015", "--round-compress", "--seed", str(3003 + n), "--finish", "--deadline", "35"], 75.0),
        ("round_r18", ["--round-r0", "0.18", "--round-steps", "22", "--round-kick", "0.025", "--round-compress", "--seed", str(3004 + n), "--finish", "--deadline", "35"], 75.0),
        ("soft_a12", ["--soft-a0", "0.12", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(3005 + n), "--finish", "--deadline", "30"], 65.0),
    ]


def _worker(args: tuple[str, int, str, list[str], float, str, float]) -> dict:
    store_dir_s, n, sname, fq_args, timeout, work_dir_s, cur_l = args
    _, sqs = load_store_packing(Path(store_dir_s), n)
    tag = f"fq2a_{n}_{sname}_{os.getpid()}"
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), tag, timeout=timeout)
    if res is None:
        return {"n": n, "sched": sname, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    keep = out_sqs if dl < -1e-11 else None
    return {"n": n, "sched": sname, "ok": True, "l_out": l_out, "dl": dl, "sqs": keep}


def certify_and_close(store_dir: Path, jsonl_path: Path, workers: int) -> tuple[int, int, float]:
    if not jsonl_path.exists() or jsonl_path.stat().st_size == 0:
        return 0, 0, float(load_manifest(store_dir)["total_score"])
    store = BestStore(store_dir)
    res = store.ingest_jsonl(jsonl_path, workers=workers, require_float64_roundtrip=True)
    wins = int(res.get("accepted", res.get("improved", 0)))
    inv = int(res.get("invalid", 0))
    score = float(load_manifest(store_dir)["total_score"])
    if inv > 0:
        return wins, inv, score
    if wins > 0:
        cl_path = Path("/tmp/c30_2a_closure.jsonl")
        if cl_path.exists():
            cl_path.unlink()
        env = os.environ.copy()
        env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
        subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
        if cl_path.exists() and cl_path.stat().st_size > 0:
            cres = store.ingest_jsonl(cl_path, workers=workers, require_float64_roundtrip=True)
            wins += int(cres.get("accepted", cres.get("improved", 0)))
            inv += int(cres.get("invalid", 0))
            score = float(load_manifest(store_dir)["total_score"])
    return wins, inv, score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="", help="Optional comma-separated ns")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--mode", choices=("full", "fast", "soft"), default="full")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    if args.ns.strip():
        targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    else:
        targets = compute_gap_targets(store_dir, offset=args.offset, top=args.top)

    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    sched_wins: dict[str, int] = {}
    t0 = time.time()

    print(
        f"CYCLE 30 [2A] FQ RE-QUENCH START | targets={len(targets)} mode={args.mode} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="fq2a_") as tmp_dir:
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for n in batch:
                cur_l = float(entries[str(n)]["L_str"])
                for sname, fq_args, to_s in _build_schedules(n, args.mode):
                    jobs.append((str(store_dir), n, sname, fq_args, to_s, tmp_dir, cur_l))

            best_cand: dict[int, tuple[float, str, list]] = {}
            ok_cnt = 0
            best_dl_batch = 1.0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_worker, j) for j in jobs]
                for fut in as_completed(futs):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["dl"] is not None and r["dl"] < best_dl_batch:
                            best_dl_batch = r["dl"]
                    if r["sqs"] is not None:
                        n = r["n"]
                        if n not in best_cand or r["l_out"] < best_cand[n][0]:
                            best_cand[n] = (r["l_out"], r["sched"], r["sqs"])

            cand_jsonl = Path(tmp_dir) / f"batch_{b_start}.jsonl"
            for n, (l_out, sname, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(cand_jsonl, n, sqs, f"fq2a_{sname}")
                sched_wins[sname] = sched_wins.get(sname, 0) + 1
                print(f"  CANDIDATE n={n:4d} [{sname}] dL={l_out - float(entries[str(n)]['L_str']):+.6e}", flush=True)

            bw, bi, cur_score = certify_and_close(store_dir, cand_jsonl, workers=args.workers)
            total_wins += bw
            total_invalid += bi
            if bi > 0:
                print(f"ABORT: invalid={bi} detected during official certification!", flush=True)
                return 2

            done = min(len(targets), b_start + len(batch))
            pct = 100.0 * done / max(1, len(targets))
            print(
                f"STATUS {fmt_bar(done, len(targets))} {pct:5.1f}% | {done}/{len(targets)} "
                f"ok={ok_cnt}/{len(jobs)} best_dL={best_dl_batch:+.3e} batch_wins={bw} "
                f"wins={total_wins} invalid={total_invalid} elapsed={time.time()-t0:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 30 [2A] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f} "
        f"sched_hits={sched_wins}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
