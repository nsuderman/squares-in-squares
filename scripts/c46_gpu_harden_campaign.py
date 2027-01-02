#!/usr/bin/env python3
"""Cycle 46 Track A: Blackwell GPU-0 Ostashev Soft-to-Rigid Re-Hardening Campaign.

Runs `cuda/gpu_harden` (RTX 5060 Ti ONLY, ~0.8-4s for 256 full 10,000-step trajectories!):
  - Pass 1 (single-seed, 256 replicas, n_out=12): 4 Ostashev modes (global hold-box,
    tilted hotspot melt, Md diagonal-mirror sym=1, ultra-soft deep compression).
  - Pass 2 (--batch, 16 topology-jump seeds x 8 reps = 128 replicas, n_out=8):
    8 (n+1)->n drop-1, 4 (n-1)->n insert-1, 4 (n+2)->n drop-2.
Polishes survivors on 24 CPU workers via `fq --soft-a0 0.08` (NO `--soft-compress`)
plus direct rigid `fq` on top 4 ultra-clean (`ov < 0.003`) survivors -> strict
`BestStore.ingest_jsonl(..., require_float64_roundtrip=True)` + `post_win_cascade`.
"""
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c45_master_slab_milp import load_oracle_map, pick_top_oracle_targets  # type: ignore
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0284803042
GPU_HARDEN_BIN = ROOT / "cuda/gpu_harden"


def norm_sqs_to_box(sqs: list[tuple[float, float, float]]) -> tuple[float, list[tuple[float, float, float]]]:
    mx, my, _, _, side = bounding_box_and_side(sqs)
    return float(side), [(float(x - mx), float(y - my), float(a)) for x, y, a in sqs]


def pick_drop_indices(sqs: list[tuple[float, float, float]], k: int = 8) -> list[int]:
    arr = np.array(sqs, dtype=np.float64)
    ang = np.mod(arr[:, 2], 0.5 * math.pi)
    tilted = (ang > 0.04) & (ang < 0.5 * math.pi - 0.04)
    diff = arr[:, None, :2] - arr[None, :, :2]
    d2 = (diff ** 2).sum(-1)
    np.fill_diagonal(d2, 99.0)
    close_cnt = (d2 < 1.35).sum(-1).astype(np.float64)
    min_d = np.sqrt(d2.min(-1))
    score = close_cnt * 10.0 - min_d + np.where(tilted, 25.0, 0.0)
    order = np.argsort(-score)
    picked: list[int] = []
    for idx in order:
        ii = int(idx)
        if not picked or all(math.hypot(arr[ii, 0] - arr[p, 0], arr[ii, 1] - arr[p, 1]) > 1.8 for p in picked):
            picked.append(ii)
            if len(picked) >= k:
                break
    for idx in order:
        if len(picked) >= k:
            break
        ii = int(idx)
        if ii not in picked:
            picked.append(ii)
    return picked


def build_topo_jump_seeds(store_dir: Path, n: int, cur_l: float) -> list[tuple[str, list[tuple[float, float, float]]]]:
    seeds: list[tuple[str, list[tuple[float, float, float]]]] = []

    # 8 x (n+1) -> n drop-1
    if (store_dir / f"n_{n + 1:04d}.json").exists():
        l_p1, sqs_p1 = load_store_packing(store_dir, n + 1)
        _, norm_p1 = norm_sqs_to_box(sqs_p1)
        sc = cur_l / max(l_p1, 1e-9)
        scaled = [(x * sc, y * sc, a) for x, y, a in norm_p1]
        for idx in pick_drop_indices(norm_p1, k=8):
            seeds.append((f"drop1_{idx}", [s for i, s in enumerate(scaled) if i != idx]))

    # 4 x (n-1) -> n insert-1 into largest free voids at tilted angles
    if n > 1 and (store_dir / f"n_{n - 1:04d}.json").exists():
        l_m1, sqs_m1 = load_store_packing(store_dir, n - 1)
        _, norm_m1 = norm_sqs_to_box(sqs_m1)
        sc = cur_l / max(l_m1, 1e-9)
        scaled = [(x * sc, y * sc, a) for x, y, a in norm_m1]
        arr = np.array([(x, y) for x, y, _ in scaled], dtype=np.float64)
        grid = np.linspace(0.6, max(0.7, cur_l - 0.6), 24)
        gx, gy = np.meshgrid(grid, grid, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        d2 = np.sum((pts[:, None, :] - arr[None, :, :]) ** 2, axis=-1)
        min_d = np.sqrt(d2.min(axis=-1))
        order = np.argsort(-min_d)
        voids: list[tuple[float, float]] = []
        for idx in order:
            px, py = float(pts[idx, 0]), float(pts[idx, 1])
            if not voids or all(math.hypot(px - vx, py - vy) > 2.2 for vx, vy in voids):
                voids.append((px, py))
                if len(voids) >= 4:
                    break
        ins_angs = [0.0, math.radians(22.0), math.radians(-22.0), math.radians(27.0)]
        for vi, (px, py) in enumerate(voids):
            seeds.append((f"ins1_{vi}", scaled + [(px, py, ins_angs[vi % len(ins_angs)])]))

    # 4 x (n+2) -> n drop-2
    if (store_dir / f"n_{n + 2:04d}.json").exists():
        l_p2, sqs_p2 = load_store_packing(store_dir, n + 2)
        _, norm_p2 = norm_sqs_to_box(sqs_p2)
        sc = cur_l / max(l_p2, 1e-9)
        scaled = [(x * sc, y * sc, a) for x, y, a in norm_p2]
        cand_idx = pick_drop_indices(norm_p2, k=6)
        pairs = [(cand_idx[0], cand_idx[1]), (cand_idx[0], cand_idx[2]), (cand_idx[1], cand_idx[3]), (cand_idx[2], cand_idx[4])]
        for pi, (a, b) in enumerate(pairs):
            if a < len(scaled) and b < len(scaled) and a != b:
                seeds.append((f"drop2_{a}_{b}", [s for i, s in enumerate(scaled) if i != a and i != b]))

    return seeds[:16]


def run_gpu_harden_single(n: int, s0: float, base_sqs: list[tuple[float, float, float]], n_reps: int, n_out: int, seed_u32: int, work_dir: Path) -> tuple[list[tuple[str, float, float, list[tuple[float, float, float]]]], float]:
    in_bin = work_dir / f"gh_s_{n}.in"
    out_bin = work_dir / f"gh_s_{n}.out"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiifI", n, n_reps, n_out, float(s0), seed_u32 & 0xFFFFFFFF))
        for x, y, a in base_sqs:
            f.write(struct.pack("<fff", float(x), float(y), float(a)))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    r = subprocess.run([str(GPU_HARDEN_BIN), str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=90.0)
    wall = time.time() - t0
    if r.returncode != 0 or not out_bin.exists():
        print(f"  WARN gpu_harden single n={n} rc={r.returncode} stderr={r.stderr.strip()}", flush=True)
        return [], wall
    surv = []
    with open(out_bin, "rb") as f:
        on, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            sm, ovm, md, r0 = struct.unpack("<ffif", f.read(16))
            raw = struct.unpack(f"<{on * 3}f", f.read(on * 12))
            sqs = [(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]) for i in range(on)]
            surv.append((f"p1_m{md}_r{r0:.2f}", float(sm), float(ovm), sqs))
    for p in (in_bin, out_bin):
        p.unlink(missing_ok=True)
    return surv, wall


def run_gpu_harden_batch(n: int, s0: float, seeds: list[tuple[str, list[tuple[float, float, float]]]], reps_per_seed: int, n_out: int, seed_u32: int, work_dir: Path) -> tuple[list[tuple[str, float, float, list[tuple[float, float, float]]]], float]:
    if not seeds:
        return [], 0.0
    in_bin = work_dir / f"gh_b_{n}.in"
    out_bin = work_dir / f"gh_b_{n}.out"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiiifI", n, len(seeds), reps_per_seed, n_out, float(s0), seed_u32 & 0xFFFFFFFF))
        for _, sqs in seeds:
            for x, y, a in sqs:
                f.write(struct.pack("<fff", float(x), float(y), float(a)))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    r = subprocess.run([str(GPU_HARDEN_BIN), "--batch", str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=90.0)
    wall = time.time() - t0
    if r.returncode != 0 or not out_bin.exists():
        print(f"  WARN gpu_harden batch n={n} rc={r.returncode} stderr={r.stderr.strip()}", flush=True)
        return [], wall
    surv = []
    with open(out_bin, "rb") as f:
        on, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            sm, ovm, sid, r0 = struct.unpack("<ffif", f.read(16))
            raw = struct.unpack(f"<{on * 3}f", f.read(on * 12))
            sqs = [(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]) for i in range(on)]
            stag = seeds[sid][0] if 0 <= sid < len(seeds) else f"s{sid}"
            surv.append((f"p2_{stag}_r{r0:.2f}", float(sm), float(ovm), sqs))
    for p in (in_bin, out_bin):
        p.unlink(missing_ok=True)
    return surv, wall


def _fq_worker(job: tuple[int, str, list[tuple[float, float, float]], float, bool, int, str]) -> dict:
    n, tag, sqs, cur_l, rigid, seed_i, work_dir_s = job
    if rigid:
        fq_args = ["--loosen", "1.004", "--mu-max", "1e4", "--finish", "--deadline", "20"]
    else:
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i), "--finish", "--deadline", "25",
        ]
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c46a_{n}_{seed_i}_{os.getpid()}", timeout=60.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 46 Track A: Blackwell GPU-0 Ostashev Re-Hardening Campaign")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-oracle", type=int, default=40)
    ap.add_argument("--reps-p1", type=int, default=256)
    ap.add_argument("--out-p1", type=int, default=12)
    ap.add_argument("--rps-p2", type=int, default=8)
    ap.add_argument("--out-p2", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = (
        [int(x.strip()) for x in args.ns.split(",") if x.strip()]
        if args.ns.strip()
        else pick_top_oracle_targets(store_dir, args.top_oracle)
    )
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 46 [TRACK A: GPU_HARDEN] START | targets={len(targets)} reps_p1={args.reps_p1} "
        f"rps_p2={args.rps_p2} workers={args.workers} start_score={start_score:.10f} "
        f"(gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c46_gh_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for bs in range(0, len(targets), args.batch_size):
            batch = targets[bs : bs + args.batch_size]
            print(f"\n--- BATCH {bs // args.batch_size + 1}: ns={batch} ---", flush=True)
            fq_jobs = []
            gpu_walls = []
            for n in batch:
                cur_l, sqs = load_store_packing(store_dir, n)
                _, norm_sqs = norm_sqs_to_box(sqs)
                surv1, w1 = run_gpu_harden_single(n, cur_l, norm_sqs, args.reps_p1, args.out_p1, 46100 + n * 17, tmp_dir)
                tseeds = build_topo_jump_seeds(store_dir, n, cur_l)
                surv2, w2 = run_gpu_harden_batch(n, cur_l, tseeds, args.rps_p2, args.out_p2, 46300 + n * 29, tmp_dir)
                gpu_walls.append(w1 + w2)
                s1_min = min((s[1] - cur_l for s in surv1), default=99.0)
                o1_min = min((s[2] for s in surv1), default=99.0)
                s2_min = min((s[1] - cur_l for s in surv2), default=99.0)
                o2_min = min((s[2] for s in surv2), default=99.0)
                print(
                    f"  GPU n={n:4d} p1=({len(surv1):2d},{w1:.2f}s,dS={s1_min:+.4f},ov={o1_min:.4f}) "
                    f"p2=({len(surv2):2d},{w2:.2f}s,seeds={len(tseeds):2d},dS={s2_min:+.4f},ov={o2_min:.4f})",
                    flush=True,
                )
                all_surv = surv1 + surv2
                for gi, (gtag, _, _, gsqs) in enumerate(all_surv):
                    fq_jobs.append((n, gtag, gsqs, cur_l, False, 46500 + n * 47 + gi * 7, str(tmp_dir)))
                clean = [x for x in all_surv if x[2] < 0.003]
                clean.sort(key=lambda x: x[1] * (1.0 + max(0.0, x[2])))
                for gi, (gtag, _, _, gsqs) in enumerate(clean[:4]):
                    fq_jobs.append((n, f"{gtag}_rg", gsqs, cur_l, True, 46800 + n * 61 + gi * 11, str(tmp_dir)))

            ok_cnt = 0
            best_dl = 1e9
            best_cand: dict[int, tuple[float, str, list]] = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in fq_jobs]):
                    fr = fut.result()
                    if fr["ok"]:
                        ok_cnt += 1
                        if fr["dl"] < best_dl:
                            best_dl = fr["dl"]
                    if fr["sqs"] is not None:
                        tn = fr["n"]
                        if tn not in best_cand or fr["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (fr["l_out"], fr["tag"], fr["sqs"])
                        print(f"  HIT n={tn:4d} [{fr['tag']}] L={fr['l_out']:.7f} dL={fr['dl']:+.6e}", flush=True)

            bw = 0
            if best_cand:
                jp = tmp_dir / f"c46a_win_{bs}.jsonl"
                jp.unlink(missing_ok=True)
                for tn, (_, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c46a_{tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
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

            avg_gw = sum(gpu_walls) / max(1, len(gpu_walls))
            print(
                f"  BATCH DONE | fq_ok={ok_cnt}/{len(fq_jobs)} avg_gpu={avg_gw:.2f}s "
                f"best_dL={best_dl:+.3e} wins={bw} total_wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"\nCYCLE 46 [TRACK A: GPU_HARDEN] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
