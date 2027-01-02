#!/usr/bin/env python3
"""Cycle 53 (Wave 12): Top-16 Remaining Gaps Exhaustive Neighbor Assault.

Targets the Top-16 gaps vs JoeGun (`gap_score > 0` from `scratch/gap_table.csv`)
powered by our 253 brand-new `22.02267` champion donors:
  - Prong 1: Exhaustive `n-1 -> n` void-insert (16 seeds) + `n-2 -> n` double-insert (6 seeds).
  - Prong 2: Exhaustive `n+1 -> n` stress/wall/seam drop-1 (16 seeds) + `n+2 -> n` drop-2 (6 seeds).
  - Dual healing: Direct CPU `fq` (`a0=0.08, 0.14`) + GPU-0 `cuda/gpu_harden --batch` -> `fq`.
  - Prong 3: Deep pair-swap GLS (`anneal gls --ms 30000 --ring 2 --ng 64 --nl 32 --pair-moves 20`)
             across 8 `(cut_mode, shrink)` schedules -> `fq` top 3 per puzzle.
Strictly ingests improvements (`require_float64_roundtrip=True, invalid == 0`) and
immediately triggers `post_win_cascade` + `c47_fresh_harvest.py` on any winners.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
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
import c41_disjoint_slab_constructor as c41  # type: ignore
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c46_gpu_harden_campaign import norm_sqs_to_box, run_gpu_harden_batch  # type: ignore
from squares.fq_bridge import (  # type: ignore
    ANNEAL_BIN,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

GLS_SCHED = [
    (0, 0.0015),
    (0, 0.0040),
    (2, 0.0020),
    (3, 0.0020),
    (4, 0.0020),
    (4, 0.0050),
    (5, 0.0020),
    (5, 0.0040),
]


def load_top_gaps(k: int = 16) -> list[int]:
    rows = []
    with (ROOT / "scratch/gap_table.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gs = float(r["gap_score"])
            if gs > 1e-8:
                rows.append((gs, int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def dominant_tilt_rad(arr: np.ndarray) -> float:
    d = np.mod(np.degrees(arr[:, 2]), 90.0)
    tm = np.minimum(d, 90.0 - d) >= 1.5
    if not np.any(tm):
        return math.radians(24.0)
    sub = arr[tm, 2]
    s4 = float(np.mean(np.sin(4.0 * sub)))
    c4 = float(np.mean(np.cos(4.0 * sub)))
    return 0.25 * math.atan2(s4, c4)


def arr_to_sqs(arr: np.ndarray) -> list[tuple[float, float, float]]:
    return [(float(r[0]), float(r[1]), float(r[2])) for r in arr]


def find_best_voids(arr: np.ndarray, L: float, dom_ang: float, grid_n: int = 48, n_voids: int = 12) -> list[tuple[float, float]]:
    xs = np.linspace(0.55, max(0.65, L - 0.55), grid_n)
    ys = np.linspace(0.55, max(0.65, L - 0.55), grid_n)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    d2 = np.sum((pts[:, None, :] - arr[None, :, :2]) ** 2, axis=-1)
    min_d = np.sqrt(d2.min(axis=-1))
    order = np.argsort(-min_d)
    voids: list[tuple[float, float]] = []
    for idx in order:
        px, py = float(pts[idx, 0]), float(pts[idx, 1])
        if not voids or all(math.hypot(px - vx, py - vy) > 1.35 for vx, vy in voids):
            voids.append((px, py))
            if len(voids) >= n_voids:
                break
    return voids


def score_overlap(arr: np.ndarray, L: float) -> float:
    pm = c41.pair_sat_overlap_matrix(arr, arr)
    np.fill_diagonal(pm, 0.0)
    he = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    wall = (
        np.maximum(0.0, he - arr[:, 0])
        + np.maximum(0.0, arr[:, 0] - (L - he))
        + np.maximum(0.0, he - arr[:, 1])
        + np.maximum(0.0, arr[:, 1] - (L - he))
    )
    return float(0.5 * np.sum(pm) + 10.0 * np.max(pm) + 4.0 * np.sum(wall))


def build_seeds_for_n(job: tuple[str, int]) -> dict:
    store_dir_s, n = job
    store_dir = Path(store_dir_s)
    cur_l, _ = load_store_packing(store_dir, n)
    seeds: list[tuple[str, float, float, list]] = []

    # Prong 1a: n-1 -> n void insert (both scaled to cur_L and native L_{n-1})
    if n > 1 and (store_dir / f"n_{n - 1:04d}.json").exists():
        l_m1, sqs_m1 = load_store_packing(store_dir, n - 1)
        l_m1, norm_m1 = norm_sqs_to_box(sqs_m1)
        base = np.array(norm_m1, dtype=np.float64)
        dom = dominant_tilt_rad(base)
        angs = [0.0, dom, -dom, math.radians(45.0)]
        ins_cands = []
        for sname, Lt in (("sc", cur_l), ("nat", l_m1)):
            sc = Lt / max(l_m1, 1e-9)
            b = base.copy()
            b[:, 0] *= sc
            b[:, 1] *= sc
            voids = find_best_voids(b, Lt, dom, grid_n=48, n_voids=12)
            # Test all void x 4 orientations using exact SAT against b
            cand_pts = np.array([(vx, vy, a) for vx, vy in voids for a in angs], dtype=np.float64)
            pm = c41.pair_sat_overlap_matrix(cand_pts, b)
            mx_ov = np.max(pm, axis=1)
            sm_ov = np.sum(pm, axis=1)
            order = np.argsort(sm_ov + 3.0 * mx_ov)
            for idx in order[:10]:
                pt = cand_pts[idx : idx + 1]
                full = np.vstack([b, pt])
                ov_s = float(sm_ov[idx] + 5.0 * mx_ov[idx])
                ins_cands.append((f"ins1_{sname}_{int(idx)}", ov_s, Lt, arr_to_sqs(full)))
        ins_cands.sort(key=lambda t: t[1])
        seeds.extend(ins_cands[:16])

    # Prong 1b: n-2 -> n greedy double insert
    if n > 2 and (store_dir / f"n_{n - 2:04d}.json").exists():
        l_m2, sqs_m2 = load_store_packing(store_dir, n - 2)
        l_m2, norm_m2 = norm_sqs_to_box(sqs_m2)
        base = np.array(norm_m2, dtype=np.float64)
        sc = cur_l / max(l_m2, 1e-9)
        base[:, 0] *= sc
        base[:, 1] *= sc
        dom = dominant_tilt_rad(base)
        angs = [0.0, dom, -dom]
        voids = find_best_voids(base, cur_l, dom, grid_n=44, n_voids=10)
        dbl = []
        for vi in range(min(6, len(voids))):
            vx1, vy1 = voids[vi]
            a1 = angs[vi % len(angs)]
            b1 = np.vstack([base, np.array([[vx1, vy1, a1]])])
            v2s = [v for v in voids[vi + 1 :] if math.hypot(v[0] - vx1, v[1] - vy1) > 1.5]
            if not v2s:
                continue
            cand2 = np.array([(vx2, vy2, a2) for vx2, vy2 in v2s[:4] for a2 in angs], dtype=np.float64)
            pm = c41.pair_sat_overlap_matrix(cand2, b1)
            bi = int(np.argmin(np.sum(pm, axis=1) + 3.0 * np.max(pm, axis=1)))
            full = np.vstack([b1, cand2[bi : bi + 1]])
            dbl.append((f"ins2_{vi}", score_overlap(full, cur_l), cur_l, arr_to_sqs(full)))
        dbl.sort(key=lambda t: t[1])
        seeds.extend(dbl[:6])

    # Prong 2a: n+1 -> n stress/wall/seam drop-1 (16 diverse picks)
    if (store_dir / f"n_{n + 1:04d}.json").exists():
        l_p1, sqs_p1 = load_store_packing(store_dir, n + 1)
        l_p1, norm_p1 = norm_sqs_to_box(sqs_p1)
        arr = np.array(norm_p1, dtype=np.float64)
        he = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
        wall_d = np.minimum.reduce([arr[:, 0] - he, l_p1 - (arr[:, 0] + he), arr[:, 1] - he, l_p1 - (arr[:, 1] + he)])
        diff = arr[:, None, :2] - arr[None, :, :2]
        d2 = np.sum(diff ** 2, axis=-1)
        np.fill_diagonal(d2, 99.0)
        crowd = np.sum(d2 < 1.25 * 1.25, axis=1).astype(np.float64)
        degs = np.mod(np.degrees(arr[:, 2]), 90.0)
        tilted = np.minimum(degs, 90.0 - degs) >= 1.5
        # Seam score: tilted squares close to upright squares or vice versa
        is_seam = np.zeros(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            nbrs = d2[i] < 1.35 * 1.35
            if np.any(nbrs) and np.any(tilted[nbrs] != tilted[i]):
                is_seam[i] = 1.0
        picks: list[tuple[str, int]] = []
        used: set[int] = set()
        for label, ranking in [
            ("wall", np.argsort(wall_d - 0.1 * crowd)),
            ("crowd", np.argsort(-crowd + 0.2 * wall_d)),
            ("seam", np.argsort(-(is_seam * 10.0 + crowd * 0.5) + 0.05 * wall_d)),
            ("tilt", np.argsort(-(tilted.astype(np.float64) * 10.0 + crowd * 0.3))),
        ]:
            added = 0
            for idx in ranking:
                ii = int(idx)
                if ii in used:
                    continue
                if added > 0 and any(math.hypot(arr[ii, 0] - arr[p, 0], arr[ii, 1] - arr[p, 1]) < 2.2 for _, p in picks[-added:]):
                    continue
                used.add(ii)
                picks.append((f"drp1_{label}_{ii}", ii))
                added += 1
                if added >= 4:
                    break
        for tag, ii in picks[:16]:
            sub = np.delete(arr, ii, axis=0)
            seeds.append((tag, 0.0, l_p1, arr_to_sqs(sub)))

    # Prong 2b: n+2 -> n drop-2 (6 pairs)
    if (store_dir / f"n_{n + 2:04d}.json").exists():
        l_p2, sqs_p2 = load_store_packing(store_dir, n + 2)
        l_p2, norm_p2 = norm_sqs_to_box(sqs_p2)
        arr = np.array(norm_p2, dtype=np.float64)
        diff = arr[:, None, :2] - arr[None, :, :2]
        d2 = np.sum(diff ** 2, axis=-1)
        np.fill_diagonal(d2, 99.0)
        crowd = np.sum(d2 < 1.25 * 1.25, axis=1).astype(np.float64)
        top_i = [int(x) for x in np.argsort(-crowd)[:6]]
        pairs = [(top_i[0], top_i[1]), (top_i[0], top_i[2]), (top_i[1], top_i[3]), (top_i[2], top_i[4]), (top_i[0], top_i[5]), (top_i[3], top_i[5])]
        for pi, (a, b) in enumerate(pairs):
            if a != b and a < len(arr) and b < len(arr):
                sub = np.delete(arr, [a, b], axis=0)
                seeds.append((f"drp2_{a}_{b}", 0.0, l_p2, arr_to_sqs(sub)))

    return {"n": n, "cur_l": cur_l, "seeds": seeds}


def _fq_worker(job: tuple[int, str, list, float, float, int, str]) -> dict:
    n, tag, sqs, cur_l, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c53_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def _gls_worker(job: tuple[int, int, float, int, list, float, int, str]) -> dict:
    n, cm, sh, seed_i, sqs, cur_l, ms, wd = job
    wdir = Path(wd)
    tag = f"g53_{n}_c{cm}_s{int(sh*10000)}_{seed_i}_{os.getpid()}"
    in_cfg = wdir / f"{tag}.in"
    out_cfg = wdir / f"{tag}.out"
    packing_to_cfg(sqs, in_cfg)
    cmd = [
        str(ANNEAL_BIN), "gls",
        "--in", str(in_cfg),
        "--out", str(out_cfg),
        "--cut-mode", str(cm),
        "--shrink", f"{sh:.5f}",
        "--ms", str(ms),
        "--ring", "2",
        "--ng", "64",
        "--nl", "32",
        "--pair-moves", "20",
        "--seed", str(seed_i),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=max(55.0, ms / 1000.0 + 35.0))
        in_cfg.unlink(missing_ok=True)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            out_cfg.unlink(missing_ok=True)
            return {"n": n, "cm": cm, "sh": sh, "ok": False, "ov": 1e9, "mid_s": cur_l, "out_cfg": None, "seed_i": seed_i, "cur_l": cur_l}
        ov, mid_s = 1e9, cur_l
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if line.startswith("{"):
            info = json.loads(line)
            ov = float(info.get("overlap", 1e9))
            mid_s = float(info.get("s", cur_l))
        return {"n": n, "cm": cm, "sh": sh, "ok": True, "ov": ov, "mid_s": mid_s, "out_cfg": str(out_cfg), "seed_i": seed_i, "cur_l": cur_l}
    except Exception:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)
        return {"n": n, "cm": cm, "sh": sh, "ok": False, "ov": 1e9, "mid_s": cur_l, "out_cfg": None, "seed_i": seed_i, "cur_l": cur_l}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 53: Top-16 Remaining Gaps Exhaustive Neighbor Assault")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--gls-ms", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()] if args.ns.strip() else load_top_gaps(args.top_k)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(f"CYCLE 53 [TOP-16 NEIGHBOR ASSAULT] START | targets({len(targets)})={targets} start_score={start_score:.10f}", flush=True)

    with tempfile.TemporaryDirectory(prefix="c53_na_") as tmp_s:
        tmp_dir = Path(tmp_s)
        # Prongs 1 & 2: build seeds
        t_s = time.time()
        bundles = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(build_seeds_for_n, (str(store_dir), n)) for n in targets]):
                bundles.append(f.result())
        bundles.sort(key=lambda b: b["n"])
        tot_seeds = sum(len(b["seeds"]) for b in bundles)
        print(f"[seeds] {tot_seeds} neighbor seeds across {len(bundles)} targets in {time.time()-t_s:.1f}s", flush=True)

        fq_jobs = []
        gpu_kept = 0
        gpu_s = 0.0
        for b in bundles:
            n = b["n"]
            cur_l = b["cur_l"]
            # Pick top 16 balanced (8 ins + 8 drop if available)
            ins_s = [s for s in b["seeds"] if s[0].startswith("ins")]
            drp_s = [s for s in b["seeds"] if s[0].startswith("drp")]
            pick = ins_s[:8] + drp_s[:8]
            for s in b["seeds"]:
                if len(pick) >= 16:
                    break
                if s not in pick:
                    pick.append(s)
            for idx, (tag, _, _, sqs) in enumerate(pick):
                fq_jobs.append((n, f"d08_{tag}", sqs, cur_l, 0.08, 10000 + n * 47 + idx, tmp_s))
                fq_jobs.append((n, f"d14_{tag}", sqs, cur_l, 0.14, 20000 + n * 47 + idx, tmp_s))
            gh_seeds = [(tag, norm_sqs_to_box(sqs)[1]) for tag, _, _, sqs in pick]
            surv, wt = run_gpu_harden_batch(n, cur_l, gh_seeds, reps_per_seed=12, n_out=6, seed_u32=53000 + n, work_dir=tmp_dir)
            gpu_s += wt
            gpu_kept += len(surv)
            for si, (stag, _, _, gsqs) in enumerate(surv):
                fq_jobs.append((n, f"gh_{stag}", gsqs, cur_l, 0.08, 30000 + n * 47 + si, tmp_s))

        print(f"[gpu_harden] kept={gpu_kept} gpu_s={gpu_s:.1f}s | launching {len(fq_jobs)} fq quenches...", flush=True)
        best_cand: dict[int, tuple[float, str, list]] = {}
        ok_cnt = 0
        best_dl = 1e9
        best_tag = ""
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            done = 0
            for f in as_completed([ex.submit(_fq_worker, j) for j in fq_jobs]):
                done += 1
                res = f.result()
                if res["ok"]:
                    ok_cnt += 1
                    dl = float(res["dl"])
                    if dl < best_dl:
                        best_dl, best_tag = dl, f"n={res['n']} {res['tag']}"
                    if dl < -1e-11 and res["sqs"] is not None:
                        tn = res["n"]
                        if tn not in best_cand or dl < best_cand[tn][0]:
                            best_cand[tn] = (dl, res["tag"], res["sqs"])
                            print(f"  *** HIT P1/2 n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
                if done % 120 == 0 or done == len(fq_jobs):
                    print(f"  [p12 fq {done}/{len(fq_jobs)}] ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e} ({best_tag})", flush=True)

        won_all: set[int] = set()
        if best_cand:
            jp = tmp_dir / "c53_p12.jsonl"
            for tn, (_, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c53_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", rep.get("improved", 0)))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[p12 ingest] accepted={acc} invalid={inv} delta={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                return 2
            if acc > 0:
                won_all.update(best_cand.keys())

        # Prong 3: Deep pair-swap GLS (ms=30000, ring=2, ng=64, nl=32, pair_moves=20)
        gls_jobs = []
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            for idx, (cm, sh) in enumerate(GLS_SCHED):
                gls_jobs.append((n, cm, sh, 53000 + n * 17 + idx, sqs, cur_l, args.gls_ms, tmp_s))
        print(f"[p3 gls] launching {len(gls_jobs)} deep GLS jobs (ms={args.gls_ms})...", flush=True)
        by_n: dict[int, list[dict]] = {n: [] for n in targets}
        t_g = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            done = 0
            for f in as_completed([ex.submit(_gls_worker, j) for j in gls_jobs]):
                done += 1
                res = f.result()
                if res["ok"]:
                    by_n[res["n"]].append(res)
                if done % 32 == 0 or done == len(gls_jobs):
                    print(f"  [p3 gls {done}/{len(gls_jobs)}] elapsed={time.time()-t_g:.0f}s", flush=True)

        g_fq_jobs = []
        for n in targets:
            runs = sorted(by_n[n], key=lambda r: (r["ov"], r["mid_s"]))[:3]
            for r in runs:
                if not r["out_cfg"]:
                    continue
                try:
                    _, gsqs = cfg_to_packing(Path(r["out_cfg"]))
                except Exception:
                    continue
                g_fq_jobs.append((n, f"gls_c{r['cm']}_s{int(r['sh']*10000)}", gsqs, r["cur_l"], 0.12, r["seed_i"] + 19, tmp_s))

        print(f"[p3 fq] quenching {len(g_fq_jobs)} best GLS outputs...", flush=True)
        g_best: dict[int, tuple[float, str, list]] = {}
        g_ok = 0
        g_best_dl = 1e9
        g_best_tag = ""
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(_fq_worker, j) for j in g_fq_jobs]):
                res = f.result()
                if res["ok"]:
                    g_ok += 1
                    dl = float(res["dl"])
                    if dl < g_best_dl:
                        g_best_dl, g_best_tag = dl, f"n={res['n']} {res['tag']}"
                    if dl < -1e-11 and res["sqs"] is not None:
                        tn = res["n"]
                        if tn not in g_best or dl < g_best[tn][0]:
                            g_best[tn] = (dl, res["tag"], res["sqs"])
                            print(f"  *** HIT P3 n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
        print(f"[p3 fq done] ok={g_ok}/{len(g_fq_jobs)} hits={len(g_best)} best_dL={g_best_dl:+.3e} ({g_best_tag})", flush=True)

        if g_best:
            jp = tmp_dir / "c53_p3.jsonl"
            for tn, (_, tag, sqs) in sorted(g_best.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c53_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", rep.get("improved", 0)))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[p3 ingest] accepted={acc} invalid={inv} delta={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                return 2
            if acc > 0:
                won_all.update(g_best.keys())

        if won_all:
            wn = sorted(won_all)
            cw, cinv, cur_score = post_win_cascade(store, store_dir, wn, tmp_dir, args.workers, "c53")
            total_wins += cw
            total_invalid += cinv
            fh_env = os.environ.copy()
            fh_env["CUDA_VISIBLE_DEVICES"] = "0"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/c47_fresh_harvest.py"), "--ns", ",".join(map(str, wn)), "--workers", str(args.workers)],
                env=fh_env,
                check=False,
            )
            cur_score = float(load_manifest(store_dir)["total_score"])

    print(
        f"CYCLE 53 [TOP-16 ASSAULT] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta_score={cur_score-start_score:+.3e} total={cur_score:.10f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
