#!/usr/bin/env python3
"""Cycle 32 Pillar C: RTX 5060 Ti (GPU 0 ONLY!) 512-replica rounded-square melt + CPU Q4 disk-to-square."""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# MANDATORY GPU 0 ONLY GUARD (NEVER touch GPU 1 RTX 3060)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from pillar_a_endzone_melt import find_endzone_hotspots  # type: ignore
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0301836386
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
GPU_BIN = str(ROOT / "cuda/gpu_endzone_melt")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def run_gpu_melt(
    sqs_norm: list[tuple[float, float, float]],
    L_init: float,
    cx: float,
    cy: float,
    rad: float,
    q4_lam: float,
    steps: int,
    seed: int,
    n_out: int,
    work_dir: Path,
    tag: str,
) -> tuple[list[tuple[float, float, float, list[tuple[float, float, float]]]], dict]:
    in_bin = work_dir / f"{tag}.in.bin"
    out_bin = work_dir / f"{tag}.out.bin"
    n = len(sqs_norm)
    with in_bin.open("wb") as f:
        f.write(struct.pack("<iifffffiI", n, n_out, float(L_init), float(cx), float(cy), float(rad), float(q4_lam), int(steps), int(seed)))
        for x, y, a in sqs_norm:
            if rad <= 0.0:
                mob = 1.0
            else:
                d = math.hypot(x - cx, y - cy)
                mob = max(0.0, 1.0 - d / rad)
            f.write(struct.pack("<ffff", float(x), float(y), float(a), float(mob)))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    r = subprocess.run([GPU_BIN, str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not out_bin.exists():
        return [], {"err": r.stderr.strip()[:200]}
    meta = {}
    try:
        meta = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    reps = []
    with out_bin.open("rb") as f:
        rn, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            sc, lf, ov = struct.unpack("<fff", f.read(12))
            buf = struct.unpack(f"<{3 * rn}f", f.read(12 * rn))
            sqs = [(buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]) for i in range(rn)]
            reps.append((sc, lf, ov, sqs))
    for p in (in_bin, out_bin):
        try:
            p.unlink()
        except OSError:
            pass
    return reps, meta


def _fq_promo_worker(args: tuple[list[tuple[float, float, float]], int, str, int, str, float]) -> dict:
    sqs, n, tag, seed, work_dir_s, cur_l = args
    fq_args = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "25"]
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"gpup_{n}_{os.getpid()}_{seed}", timeout=55.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None, "tag": tag}


def _scratch_worker(args: tuple[int, int, str, float]) -> dict:
    n, seed, work_dir_s, cur_l = args
    a_args = [
        "--n", str(n),
        "--phi0", "0.35",
        "--sweeps", "25000",
        "--r", "0:0.5,0.2:0.5,0.8:0,1:0",
        "--bp", "0:2,0.3:20,0.8:2500,1:8000",
        "--bias-lam", "0:0.35,0.6:0.15,1:0",
        "--seed", str(seed),
    ]
    fq_args = ["--loosen", "1.005", "--finish", "--deadline", "25"]
    res = run_anneal_then_fq(
        None, "sched", a_args, fq_args, Path(work_dir_s),
        f"scr_{n}_{seed}_{os.getpid()}",
        timeout_anneal=240.0, timeout_fq=55.0,
        max_mid_side=math.sqrt(n) * 1.12,
    )
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "seed": seed}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None, "seed": seed}


def select_targets(store_dir: Path, top: int) -> list[int]:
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
    return [n for _, n in gaps[:top]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = select_targets(store_dir, top=args.top)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 32 [C] GPU 0 RTX 5060 Ti MELT + CPU Q4 SCRATCH START | targets={len(targets)} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="gpuc32_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        # Part C1: GPU 0 512-replica rounded-square melt -> 24-core CPU fq promo
        for t_idx, n in enumerate(targets, 1):
            t_n = time.time()
            cur_l, sqs = load_store_packing(store_dir, n)
            min_x, min_y, _, _, L = bounding_box_and_side(sqs)
            sqs_norm = [(x - min_x, y - min_y, a) for x, y, a in sqs]
            hs = find_endzone_hotspots(sqs)

            runs = []
            if n <= 450:
                runs.append(("full", 0.5 * L, 0.5 * L, -1.0, 0.06, 3500))
                for hname, cx, cy in hs[:2]:
                    runs.append((hname, cx, cy, 7.5, 0.04, 3000))
            else:
                for hname, cx, cy in hs[:3]:
                    runs.append((hname, cx, cy, 7.5, 0.04, 3000))

            all_reps = []
            best_gpu_ov = math.inf
            gpu_name = "?"
            for ri, (hname, cx, cy, rad, q4_lam, steps) in enumerate(runs):
                reps, meta = run_gpu_melt(
                    sqs_norm, L, cx, cy, rad, q4_lam, steps,
                    seed=33000 + n * 19 + ri, n_out=8, work_dir=tmp_p, tag=f"g_{n}_{hname}"
                )
                if "gpu" in meta:
                    gpu_name = meta["gpu"]
                for sc, lf, ov, rsqs in reps:
                    if ov < best_gpu_ov:
                        best_gpu_ov = ov
                    all_reps.append((sc, hname, rsqs))

            all_reps.sort(key=lambda x: x[0])
            promo = all_reps[:16]
            pjobs = [
                (rsqs, n, f"gpu_{hname}", 33500 + n * 23 + k, tmp_dir, cur_l)
                for k, (_, hname, rsqs) in enumerate(promo)
            ]

            best_l = math.inf
            best_sqs = None
            best_tag = "none"
            ok_cnt = 0
            if pjobs:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(pjobs))) as ex:
                    for fut in as_completed([ex.submit(_fq_promo_worker, j) for j in pjobs]):
                        r = fut.result()
                        if r["ok"]:
                            ok_cnt += 1
                            if r["l_out"] < best_l:
                                best_l = r["l_out"]
                                best_sqs = r["sqs"]
                                best_tag = r["tag"]

            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = tmp_p / f"c1_win_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, f"c32_c1_{best_tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv} on n={n}!", flush=True)
                    return 2
                if w > 0:
                    cl_path = Path("/tmp/c32_c_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        cw = int(cres.get("accepted", cres.get("improved", 0)))
                        w += cw
                        total_wins += cw
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            dl_s = f"{best_l - cur_l:+.6f}" if math.isfinite(best_l) else "n/a"
            pct = 100.0 * t_idx / max(1, len(targets))
            print(
                f"STATUS {fmt_bar(t_idx, len(targets))} {pct:5.1f}% | C1 {t_idx}/{len(targets)} n={n:4d} "
                f"gpu='{gpu_name}' gov={best_gpu_ov:.4f} fq={ok_cnt}/{len(pjobs)} best_dL={dl_s} "
                f"win={w} wins={total_wins} dt={time.time()-t_n:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

        # Part C2: CPU Q4-biased from-scratch disk-to-square anneal on top 8 mid-size gaps
        mid_targets = [229, 303, 305, 401, 410, 449, 450, 366]
        print(f"\n--- PART C2: Q4-Biased From-Scratch Disk-to-Square on {mid_targets} ---", flush=True)
        for m_idx, n in enumerate(mid_targets, 1):
            cur_l, _ = load_store_packing(store_dir, n)
            sjobs = [(n, 34000 + n * 17 + k, tmp_dir, cur_l) for k in range(24)]
            best_l = math.inf
            best_sqs = None
            ok_cnt = 0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_scratch_worker, j) for j in sjobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["l_out"] < best_l:
                            best_l = r["l_out"]
                            best_sqs = r["sqs"]
            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = tmp_p / f"c2_win_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, "c32_c2_q4scratch")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    return 2
                cur_score = float(load_manifest(store_dir)["total_score"])
            dl_s = f"{best_l - cur_l:+.6f}" if math.isfinite(best_l) else "n/a"
            print(
                f"STATUS {fmt_bar(m_idx, len(mid_targets))} {100*m_idx/len(mid_targets):5.1f}% | C2 {m_idx}/{len(mid_targets)} n={n:4d} "
                f"ok={ok_cnt}/24 best_dL={dl_s} win={w} wins={total_wins} score={cur_score:.10f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 32 [C] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
