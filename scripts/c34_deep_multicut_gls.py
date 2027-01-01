#!/usr/bin/env python3
"""Cycle 34 Engine 34A: Deep Multi-Cut GLS Shrink-Teleport (`--cut-mode 0..3`, `--ring 0 --ms 12000`)."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_anneal_then_fq,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0299835458
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")

CUT_NAMES = {0: "2d", 1: "1d", 2: "slant", 3: "corner"}


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _worker(args: tuple[str, int, int, float, int, str, list[str], str, float, int]) -> dict:
    store_dir_s, n, cut_mode, shrink, seed, fq_name, fq_args, work_dir_s, cur_l, ms = args
    _, sqs = load_store_packing(Path(store_dir_s), n)
    a_args = [
        "--cut-mode", str(cut_mode),
        "--shrink", f"{shrink:.4f}",
        "--ms", str(ms),
        "--ng", "48", "--nl", "16",
        "--ring", "0",
        "--strike-iters", "4",
        "--relax", "10",
        "--seed", str(seed),
    ]
    tag = f"mcgls_{n}_m{cut_mode}_{shrink:.4f}_{seed}_{os.getpid()}"
    res = run_anneal_then_fq(
        sqs, "gls", a_args, fq_args, Path(work_dir_s), tag,
        timeout_anneal=max(45.0, ms / 1000.0 + 30.0),
        timeout_fq=65.0,
    )
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": "", "cm": cut_mode}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"cm{cut_mode}_{CUT_NAMES.get(cut_mode, 'x')}_sh{shrink:.3f}_{fq_name}",
        "cm": cut_mode,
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
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ms", type=int, default=12000)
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
    cm_wins: Counter[int] = Counter()
    t0 = time.time()

    print(
        f"CYCLE 34 [34A] DEEP MULTI-CUT GLS START | offset={args.offset} targets={len(targets)} "
        f"ms={args.ms} workers={args.workers} start_score={start_score:.10f} "
        f"(gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    shrinks = (0.003, 0.007, 0.012)
    with tempfile.TemporaryDirectory(prefix="mcgls34_") as tmp_dir:
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for n in batch:
                cur_l = float(entries[str(n)]["L_str"])
                j_idx = 0
                for cm in (0, 1, 2, 3):
                    for sh in shrinks:
                        seed = 34000 + n * 61 + j_idx
                        if j_idx % 2 == 0:
                            fq_name = "soft14"
                            fq_args = [
                                "--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015",
                                "--seed", str(seed + 13), "--finish", "--deadline", "25",
                            ]
                        else:
                            fq_name = "lo1015"
                            fq_args = ["--loosen", "1.015", "--finish", "--deadline", "25"]
                        jobs.append((str(store_dir), n, cm, sh, seed, fq_name, fq_args, tmp_dir, cur_l, args.ms))
                        j_idx += 1

            best_cand: dict[int, tuple[float, str, list, int]] = {}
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
                            best_cand[tn] = (r["l_out"], r["tag"], r["sqs"], r["cm"])

            jp = Path(tmp_dir) / f"c34a_{b_start}.jsonl"
            for tn, (l_out, tag, sqs, cm) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c34a_{tag}")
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
                for imp in res.get("improvements", []):
                    src = str(imp.get("source", ""))
                    for cm in (0, 1, 2, 3):
                        if f"cm{cm}_" in src:
                            cm_wins[cm] += 1
                            break
                if bw > 0:
                    cl_path = Path("/tmp/c34a_closure.jsonl")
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
            cm_s = " ".join(f"{CUT_NAMES[c]}={cm_wins[c]}" for c in (0, 1, 2, 3))
            print(
                f"STATUS {fmt_bar(done, len(targets))} {pct:5.1f}% | {done}/{len(targets)} "
                f"ok={ok_cnt}/{len(jobs)} best_dL={best_dl:+.3e} batch_wins={bw} "
                f"wins={total_wins} [{cm_s}] invalid={total_invalid} elapsed={time.time()-t0:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    cm_s = " ".join(f"{CUT_NAMES[c]}={cm_wins[c]}" for c in (0, 1, 2, 3))
    print(
        f"\nCYCLE 34 [34A] DONE in {time.time()-t0:.1f}s | wins={total_wins} [{cm_s}] "
        f"invalid={total_invalid} delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
