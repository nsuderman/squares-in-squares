#!/usr/bin/env python3
"""Cycle 41 Stage 1A: Untapped `fq` mode sweep on top gap puzzles.

Tests five previously unused `fq` flag bundles:
  1. `soft_comp_14`: `--soft-a0 0.14 --soft-compress --soft-p 1.5 --mu-max 1e4`
  2. `soft_comp_20`: `--soft-a0 0.20 --soft-compress --soft-p 1.5 --mu-max 1e4`
  3. `round_press`:  `--round-r0 0.12 --round-press --round-press-outer 15 --round-kick-peak 0.05`
  4. `shrink_hop`:   `--shrink --hops 8 --hop-sigma 0.025 --hop-k 5 --d0 2e-3 --dmin 1e-6`
  5. `cc_flip`:      `--cc-tol 1e-5 --flip-top 32 --loosen 1.002 --no-alm` (Top 20 only)

Every improving candidate (`dL < -1e-11`) is verified via `BestStore.ingest_jsonl`
with `require_float64_roundtrip=True` followed by `squares-solver closure`.
"""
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
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0290769087
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def select_targets(store_dir: Path, top: int) -> list[int]:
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
        ds = (cur_l - ref_l) / math.sqrt(n)
        if ds > 1e-10:
            gaps.append((ds, n))
    gaps.sort(reverse=True)
    return [n for _, n in gaps[:top]]


def build_modes(n: int, rank: int, seed_base: int) -> list[tuple[str, list[str], float]]:
    s = seed_base + n * 31
    modes: list[tuple[str, list[str], float]] = [
        (
            "soft_comp_14",
            [
                "--soft-a0", "0.14", "--soft-compress", "--soft-p", "1.5",
                "--soft-steps", "20", "--soft-kick", "0.015",
                "--mu-max", "1e4", "--seed", str(s),
                "--finish", "--deadline", "25",
            ],
            55.0,
        ),
        (
            "soft_comp_20",
            [
                "--soft-a0", "0.20", "--soft-compress", "--soft-p", "1.5",
                "--soft-steps", "24", "--soft-kick", "0.020",
                "--mu-max", "1e4", "--seed", str(s + 1),
                "--finish", "--deadline", "25",
            ],
            55.0,
        ),
        (
            "round_press",
            [
                "--round-r0", "0.12", "--round-steps", "16",
                "--round-press", "--round-press-outer", "15",
                "--round-kick", "0.025", "--round-kick-peak", "0.05",
                "--round-kick-w", "0.03", "--mu-max", "1e4",
                "--seed", str(s + 2), "--finish", "--deadline", "25",
            ],
            55.0,
        ),
        (
            "shrink_hop",
            [
                "--shrink", "--hops", "8", "--hop-sigma", "0.025",
                "--hop-k", "5", "--d0", "2e-3", "--dmin", "1e-6",
                "--seed", str(s + 3), "--finish", "--deadline", "25",
            ],
            55.0,
        ),
    ]
    if rank < 20:
        modes.append(
            (
                "cc_flip",
                [
                    "--cc-tol", "1e-5", "--flip-top", "32",
                    "--loosen", "1.002", "--no-alm",
                    "--finish", "--deadline", "20",
                ],
                45.0,
            )
        )
    return modes


def _worker(job: tuple[str, int, str, list[str], float, str, float]) -> dict:
    store_dir_s, n, mode_name, fq_args, timeout_s, work_dir_s, cur_l = job
    _, sqs = load_store_packing(Path(store_dir_s), n)
    tag = f"c41_{n}_{mode_name}_{os.getpid()}"
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), tag, timeout=timeout_s)
    if res is None:
        return {"n": n, "mode": mode_name, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "mode": mode_name,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
    }


def run_closure_and_ingest(store: BestStore, store_dir: Path, workers: int) -> tuple[int, int]:
    cl_path = Path("/tmp/c41_stage1a_closure.jsonl")
    if cl_path.exists():
        cl_path.unlink()
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
    subprocess.run(
        [RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)],
        env=env,
        cwd=str(ROOT),
        check=True,
    )
    cw, ci = 0, 0
    if cl_path.exists() and cl_path.stat().st_size > 0:
        cres = store.ingest_jsonl(cl_path, workers=workers, require_float64_roundtrip=True)
        cw = int(cres.get("accepted", cres.get("improved", 0)))
        ci = int(cres.get("invalid", 0))
        cl_path.unlink(missing_ok=True)
    return cw, ci


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 41 Stage 1A: untapped fq modes sweep")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=41000)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = select_targets(store_dir, args.top)
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])

    jobs = []
    for rank, n in enumerate(targets):
        cur_l = float(entries[str(n)]["L_str"])
        for mode_name, fq_args, timeout_s in build_modes(n, rank, args.seed):
            jobs.append((str(store_dir), n, mode_name, fq_args, timeout_s, "/tmp/c41_fq_work", cur_l))

    print(
        f"CYCLE 41 [STAGE 1A] UNTAPPED FQ START | targets={len(targets)} jobs={len(jobs)} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    t0 = time.time()
    ok_by_mode: dict[str, int] = {}
    tot_by_mode: dict[str, int] = {}
    wins_by_mode: dict[str, int] = {}
    best_dl_by_mode: dict[str, float] = {}
    best_cand: dict[int, tuple[float, str, list]] = {}
    ok_total = 0

    with tempfile.TemporaryDirectory(prefix="c41_fq_") as tmp_dir:
        jobs = [(j[0], j[1], j[2], j[3], j[4], tmp_dir, j[6]) for j in jobs]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker, j) for j in jobs]
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                m = r["mode"]
                tot_by_mode[m] = tot_by_mode.get(m, 0) + 1
                if r["ok"]:
                    ok_total += 1
                    ok_by_mode[m] = ok_by_mode.get(m, 0) + 1
                    dl = r["dl"]
                    if m not in best_dl_by_mode or dl < best_dl_by_mode[m]:
                        best_dl_by_mode[m] = dl
                    if r["sqs"] is not None:
                        wins_by_mode[m] = wins_by_mode.get(m, 0) + 1
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], m, r["sqs"])
                        print(
                            f"  HIT n={tn:4d} [{m}] dL={dl:+.6e}",
                            flush=True,
                        )
                if done % 30 == 0 or done == len(jobs):
                    print(
                        f"  PROGRESS {done}/{len(jobs)} ok={ok_total} hits={len(best_cand)} "
                        f"elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

        total_wins = 0
        total_invalid = 0
        if best_cand:
            jp = Path(tmp_dir) / "c41_1a_cands.jsonl"
            for tn, (l_out, mode_name, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c41_1a_{mode_name}")
            res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins = int(res.get("accepted", res.get("improved", 0)))
            total_invalid = int(res.get("invalid", 0))
            if total_invalid > 0:
                print(f"ABORT: invalid={total_invalid}!", flush=True)
                return 2
            if total_wins > 0:
                cw, ci = run_closure_and_ingest(store, store_dir, args.workers)
                total_wins += cw
                total_invalid += ci
                if ci > 0:
                    print(f"ABORT: closure invalid={ci}!", flush=True)
                    return 2

    end_score = float(load_manifest(store_dir)["total_score"])
    print("\nMODE SUMMARY:")
    for m in sorted(tot_by_mode):
        print(
            f"  {m:14s}: ok={ok_by_mode.get(m,0):2d}/{tot_by_mode[m]:2d} "
            f"raw_hits={wins_by_mode.get(m,0):2d} best_dL={best_dl_by_mode.get(m, 9.0):+.3e}",
            flush=True,
        )
    print(
        f"CYCLE 41 [STAGE 1A] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={end_score - start_score:+.6e} "
        f"score={end_score:.10f} gap50={end_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
