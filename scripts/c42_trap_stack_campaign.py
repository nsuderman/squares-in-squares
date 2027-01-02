#!/usr/bin/env python3
"""Cycle 42 Pillar B: Exact Finite-n Bui-McClenagan Curved Right-Trapezoid Stack Campaign.

Runs `squares-solver trap-stack` -> `fq` soft-polish (NO `--soft-compress`) ->
strict `BestStore.ingest_jsonl(..., require_float64_roundtrip=True)` -> post-win
`slp-creep` + `B3` cross-shell L-border clone + `closure` cascade.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c41_smooth_gls_campaign import (  # type: ignore
    TOP50_LIVE,
    load_manifest,
    post_win_cascade,
)
from squares.fq_bridge import run_fq_quench, write_jsonl_candidate  # type: ignore
from squares.store import BestStore  # type: ignore

RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
DEFAULT_TARGETS = (
    "401,442,485,530,577,626,677,730,785,842,901,962,"
    "229,851,797,585,685,738,914,979"
)


def _fq_worker(job: tuple[int, str, list[tuple[float, float, float]], float, int, str]) -> dict:
    n, source, sqs, cur_l, seed, work_dir_s = job
    fq_args = [
        "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed), "--finish", "--deadline", "30",
    ]
    tag = f"trap_{n}_{os.getpid()}_{seed % 10000}"
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), tag, timeout=60.0)
    if res is None:
        return {"n": n, "source": source, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "source": source,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 42 Pillar B: Bui-McClenagan trap-stack campaign")
    ap.add_argument("--ns", default=DEFAULT_TARGETS)
    ap.add_argument("--deltas", default="0.001,0.004,0.008")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42100)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 42 [PILLAR B] TRAP-STACK START | targets={len(targets)} deltas={args.deltas} "
        f"top_k={args.top_k} workers={args.workers} start_score={start_score:.10f} "
        f"(gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")

    with tempfile.TemporaryDirectory(prefix="c42_trap_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            ns_csv = ",".join(str(n) for n in batch)
            cand_jp = tmp_dir / f"trap_{b_start}.jsonl"
            cand_jp.unlink(missing_ok=True)
            print(f"\n--- BATCH {b_start // args.batch_size + 1}: ns={ns_csv} ---", flush=True)
            subprocess.run(
                [
                    RUST_BIN, "trap-stack",
                    "--store", str(store_dir), "--ns", ns_csv,
                    "--deltas", args.deltas,
                    "--top-k", str(args.top_k),
                    "--threads", str(args.workers),
                    "--out-jsonl", str(cand_jp),
                ],
                env=env, cwd=str(ROOT), check=True,
            )
            if not cand_jp.exists() or cand_jp.stat().st_size == 0:
                print(f"  BATCH {b_start // args.batch_size + 1}: 0 emitted candidates", flush=True)
                continue

            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for j_idx, line in enumerate(cand_jp.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tn = int(rec["n"])
                sqs = [(float(s["x"]), float(s["y"]), float(s["angle"])) for s in rec["squares"]]
                cur_l = float(entries[str(tn)]["L_str"])
                jobs.append((tn, rec["source"], sqs, cur_l, args.seed + tn * 23 + j_idx, str(tmp_dir)))

            ok_cnt = 0
            best_dl = 1e9
            best_cand: dict[int, tuple[float, str, list]] = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["dl"] < best_dl:
                            best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["source"], r["sqs"])
                        print(f"  HIT n={tn:4d} [{r['source']}] dL={r['dl']:+.6e}", flush=True)

            bw = 0
            if best_cand:
                win_jp = tmp_dir / f"trap_win_{b_start}.jsonl"
                win_jp.unlink(missing_ok=True)
                for tn, (l_out, src, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(win_jp, tn, sqs, f"c42_trap_{src}")
                res = store.ingest_jsonl(win_jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi
                if bi > 0:
                    print(f"ABORT: invalid={bi}!", flush=True)
                    return 2
                if bw > 0:
                    cw, ci = post_win_cascade(store, store_dir, sorted(best_cand.keys()), args.workers, tmp_dir)
                    bw += cw
                    total_wins += cw
                    total_invalid += ci
                    if ci > 0:
                        print(f"ABORT: cascade invalid={ci}!", flush=True)
                        return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            print(
                f"  BATCH DONE | fq_ok={ok_cnt}/{len(jobs)} best_dL={best_dl:+.3e} "
                f"batch_wins={bw} total_wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"\nCYCLE 42 [PILLAR B: TRAP-STACK] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
