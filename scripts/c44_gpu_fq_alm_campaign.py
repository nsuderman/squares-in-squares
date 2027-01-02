#!/usr/bin/env python3
"""Cycle 44 (Overnight Wave 3): Blackwell sm_120 GPU-0 Separating-Line PHR-ALM Campaign.

Wraps `cuda/gpu_fq_alm` (GPU 0 RTX 5060 Ti ONLY, hard hardware guard!) ->
parallel 24-worker CPU `fq` exact polish -> strict `BestStore.ingest_jsonl`
(`require_float64_roundtrip=True`) -> post-win `slp-creep` + `B3` cross-shell
clone + `closure` cascade.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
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
    select_targets,
)
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

GPU_BIN = str(ROOT / "cuda/gpu_fq_alm")


def write_gpu_input(path: Path, sqs: list[tuple[float, float, float]], reps: int, n_out: int, seed: int) -> float:
    min_x, min_y, _, _, s0 = bounding_box_and_side(sqs)
    n = len(sqs)
    with path.open("wb") as f:
        f.write(struct.pack("<iiifI", n, reps, n_out, float(s0), seed & 0xFFFFFFFF))
        for x, y, a in sqs:
            f.write(struct.pack("<fff", float(x - min_x), float(y - min_y), float(a)))
    return s0


def read_gpu_output(path: Path) -> list[tuple[float, float, int, float, list[tuple[float, float, float]]]]:
    data = path.read_bytes()
    n, kept = struct.unpack_from("<ii", data, 0)
    off = 8
    out = []
    for _ in range(kept):
        s_meas, max_ov, mode, a0 = struct.unpack_from("<ffif", data, off)
        off += 16
        sqs = []
        for _ in range(n):
            x, y, a = struct.unpack_from("<fff", data, off)
            off += 12
            sqs.append((float(x), float(y), float(a)))
        out.append((float(s_meas), float(max_ov), int(mode), float(a0), sqs))
    return out


def _fq_worker(job: tuple[int, str, list[tuple[float, float, float]], list[str], float, int, str]) -> dict:
    n, source, sqs, fq_args, cur_l, seed, work_dir_s = job
    tag = f"gfq_{n}_{os.getpid()}_{seed % 100000}"
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), tag, timeout=55.0)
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
    ap = argparse.ArgumentParser(description="Cycle 44: Blackwell sm_120 GPU separating-line PHR-ALM")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--reps", type=int, default=256)
    ap.add_argument("--n-out", type=int, default=12)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=44000)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = (
        [int(x.strip()) for x in args.ns.split(",") if x.strip()]
        if args.ns.strip()
        else select_targets(store_dir, args.top, args.offset)
    )
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")

    print(
        f"CYCLE 44 [GPU FQ-ALM] START | GPU=0(RTX5060Ti) targets={len(targets)} "
        f"reps={args.reps} n_out={args.n_out} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c44_gfq_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            print(f"\n--- BATCH {b_start // args.batch_size + 1}: ns={batch} ---", flush=True)

            fq_jobs = []
            for n in batch:
                cur_l, sqs = load_store_packing(store_dir, n)
                in_bin = tmp_dir / f"in_{n}.bin"
                out_bin = tmp_dir / f"out_{n}.bin"
                tg0 = time.time()
                s0 = write_gpu_input(in_bin, sqs, args.reps, args.n_out, args.seed + n * 131)
                proc = subprocess.run(
                    [GPU_BIN, str(in_bin), str(out_bin)],
                    env=env, capture_output=True, text=True, timeout=120,
                )
                dt_g = time.time() - tg0
                in_bin.unlink(missing_ok=True)
                if proc.returncode != 0 or not out_bin.exists():
                    print(f"  GPU FAIL n={n:4d} rc={proc.returncode} err={proc.stderr.strip()[:200]}", flush=True)
                    return 2
                surv = read_gpu_output(out_bin)
                out_bin.unlink(missing_ok=True)
                if surv:
                    bs, bov, bm, ba, _ = surv[0]
                    print(
                        f"  GPU n={n:4d} {dt_g:4.2f}s | kept={len(surv):2d} "
                        f"best_s={bs:.5f} (dS={bs-s0:+.5f}) ov={bov:.4f} m={bm} a0={ba:.2f}",
                        flush=True,
                    )
                else:
                    print(f"  GPU n={n:4d} {dt_g:4.2f}s | kept=0", flush=True)
                for idx, (s_meas, max_ov, mode, a0, cand_sqs) in enumerate(surv):
                    seed_i = args.seed + n * 47 + idx * 13
                    fq_args = ["--loosen", "1.003", "--mu-max", "1e4", "--finish", "--deadline", "25"]
                    fq_jobs.append((n, f"gfq_m{mode}_a{int(a0*100)}_i{idx}_rg", cand_sqs, fq_args, cur_l, seed_i, str(tmp_dir)))
                    if idx < 4:
                        fq_soft = [
                            "--soft-a0", "0.08", "--soft-steps", "16", "--soft-kick", "0.008",
                            "--loosen", "1.005", "--mu-max", "1e4",
                            "--seed", str(seed_i + 7), "--finish", "--deadline", "25",
                        ]
                        fq_jobs.append((n, f"gfq_m{mode}_a{int(a0*100)}_i{idx}_sf", cand_sqs, fq_soft, cur_l, seed_i + 7, str(tmp_dir)))

            if not fq_jobs:
                continue
            ok_cnt = 0
            best_dl = 1e9
            best_cand: dict[int, tuple[float, str, list]] = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in fq_jobs]):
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
                win_jp = tmp_dir / f"gfq_win_{b_start}.jsonl"
                win_jp.unlink(missing_ok=True)
                for tn, (l_out, src, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(win_jp, tn, sqs, f"c44_{src}")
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
                        return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            print(
                f"  BATCH DONE | fq_ok={ok_cnt}/{len(fq_jobs)} best_dL={best_dl:+.3e} "
                f"batch_wins={bw} total_wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"\nCYCLE 44 [GPU FQ-ALM] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
