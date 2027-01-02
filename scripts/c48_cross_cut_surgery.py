#!/usr/bin/env python3
"""Cycle 48 (Overnight Wave 7): Interior Cross-Cut Surgery (`c48_cross_cut_surgery.py`).

Instead of stripping only outer upright borders (old `B3`), performs exact surgical
cross-slice deletion `[xc, xc+w) U [yc, yc+w)` (width w=1,2) from lower-f (k+1)/(k+2)
donors and cross-expand insertion (width w=1) from lower-f (k-1) donors, then heals
the thin 1D seam via BOTH direct CPU `fq` (soft + rigid) AND Blackwell GPU-0
`cuda/gpu_harden --batch` (box HELD at `L_tgt`, RTX 5060 Ti ONLY).
"""
from __future__ import annotations

import argparse
import math
import os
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
from c45_master_slab_milp import pick_top_oracle_targets  # type: ignore
from c46_gpu_harden_campaign import norm_sqs_to_box, run_gpu_harden_batch  # type: ignore
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0284803042


def exact_side(arr: np.ndarray) -> tuple[float, float, float]:
    he = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    mx = float(np.min(arr[:, 0] - he))
    my = float(np.min(arr[:, 1] - he))
    Mx = float(np.max(arr[:, 0] + he))
    My = float(np.max(arr[:, 1] + he))
    return max(Mx - mx, My - my), mx, my


def seam_overlap_stats(s: np.ndarray, xc: float, yc: float, band: float = 1.6) -> tuple[float, int, np.ndarray, np.ndarray]:
    near = (np.abs(s[:, 0] - xc) < band) | (np.abs(s[:, 1] - yc) < band)
    idx = np.nonzero(near)[0]
    if len(idx) < 2:
        return 0.0, 0, idx, np.zeros((0, 0), dtype=np.float64)
    sub = s[idx]
    pm = c41.pair_sat_overlap_matrix(sub, sub)
    np.fill_diagonal(pm, 0.0)
    return float(np.max(pm)), int(np.sum(pm > 0.01) // 2), idx, pm


def dominant_tilt(arr: np.ndarray) -> float:
    tilt = arr[~np.array([c41.is_upright(a) for a in arr[:, 2]])]
    if len(tilt) == 0:
        return math.radians(24.0)
    s4 = float(np.mean(np.sin(4.0 * tilt[:, 2])))
    c4 = float(np.mean(np.cos(4.0 * tilt[:, 2])))
    return 0.25 * math.atan2(s4, c4)


def adjust_and_eval_shrink(arr: np.ndarray, del_m: np.ndarray, xc: float, yc: float, w: float, need_drop: int, dom_ang: float) -> tuple[np.ndarray, float, float, int] | None:
    d = int(np.sum(del_m))
    if abs(d - need_drop) > 2:
        return None
    s = arr[~del_m].copy()
    s[s[:, 0] >= xc + w, 0] -= w
    s[s[:, 1] >= yc + w, 1] -= w

    # Exact count adjustment along the thin 1D seam
    if d < need_drop:
        rem = need_drop - d
        for _ in range(rem):
            _, _, sidx, pm = seam_overlap_stats(s, xc, yc, band=1.6)
            if len(sidx) == 0:
                return None
            row_sum = np.sum(pm, axis=1)
            drop_local = int(np.argmax(row_sum))
            drop_glob = int(sidx[drop_local])
            s = np.delete(s, drop_glob, axis=0)
    elif d > need_drop:
        add = d - need_drop
        L_est, mx, my = exact_side(s)
        s[:, 0] -= mx
        s[:, 1] -= my
        xc_s = xc - mx
        yc_s = yc - my
        cands = []
        for t in np.linspace(0.6, max(0.7, L_est - 0.6), max(8, int(L_est))):
            for a in (0.0, dom_ang, -dom_ang):
                cands.append((xc_s, float(t), a))
                cands.append((float(t), yc_s, a))
        C = np.array(cands, dtype=np.float64)
        for _ in range(add):
            pm = c41.pair_sat_overlap_matrix(C, s)
            mx_ov = np.max(pm, axis=1) if pm.size else np.zeros(len(C))
            bi = int(np.argmin(mx_ov))
            s = np.vstack([s, C[bi : bi + 1]])
        xc, yc = xc_s, yc_s

    L_meas, mx, my = exact_side(s)
    s[:, 0] -= mx
    s[:, 1] -= my
    xc_n, yc_n = xc - mx, yc - my
    max_ov, n_ov, _, _ = seam_overlap_stats(s, xc_n, yc_n, band=1.6)
    return s, L_meas, max_ov, n_ov


def build_seeds_for_target(job: tuple[str, int, int, int]) -> dict:
    store_dir_s, n, max_shrink, max_grow = job
    store_dir = Path(store_dir_s)
    manifest = load_manifest(store_dir)
    puzzles = manifest.get("puzzles", manifest.get("entries", manifest))
    cur_l = float(puzzles[str(n)]["L_str"])
    k = int(math.isqrt(n))
    da = n - k * k
    f_cur = cur_l - math.floor(cur_l)

    # --- Operator A: Interior Cross-Cut Shrink (dk in {+1, +2}) ---
    shrink_donors = []
    for dk in (1, 2):
        kd = k + dk
        for dda in range(-3, 4):
            nd = kd * kd + da + dda
            if not (n < nd <= 1000) or str(nd) not in puzzles:
                continue
            Ld = float(puzzles[str(nd)]["L_str"])
            fd = Ld - math.floor(Ld)
            if fd < f_cur + 0.008:
                shrink_donors.append((fd - f_cur, dk, nd, Ld))
    shrink_donors.sort()

    shrink_seeds: list[tuple[float, float, float, int, str, np.ndarray]] = []
    seen_cut: set[tuple[int, int, int]] = set()
    for _, dk, nd, Ld in shrink_donors[:10]:
        w = float(dk)
        need_drop = nd - n
        _, sqs = load_store_packing(store_dir, nd)
        mx, my, _, _, _ = bounding_box_and_side(sqs)
        arr = np.array([(x - mx, y - my, a) for x, y, a in sqs], dtype=np.float64)
        dom_ang = dominant_tilt(arr)

        # Coarse scan (step 0.5)
        coarse = []
        xs = np.arange(0.0, max(0.1, Ld - w + 1e-6), 0.5)
        ys = np.arange(0.0, max(0.1, Ld - w + 1e-6), 0.5)
        ax, ay = arr[:, 0], arr[:, 1]
        for xc in xs:
            mx_d = (ax >= xc) & (ax < xc + w)
            for yc in ys:
                del_m = mx_d | ((ay >= yc) & (ay < yc + w))
                d = int(np.sum(del_m))
                if abs(d - need_drop) > 2:
                    continue
                res = adjust_and_eval_shrink(arr, del_m, float(xc), float(yc), w, need_drop, dom_ang)
                if res is None:
                    continue
                s, L_meas, max_ov, n_ov = res
                score = (L_meas - cur_l) + 0.25 * max_ov
                coarse.append((score, L_meas - cur_l, max_ov, n_ov, float(xc), float(yc), s))
        coarse.sort(key=lambda t: t[0])

        # Refine top 4 coarse regions at step 0.25
        refined = list(coarse[:8])
        for _, _, _, _, xc0, yc0, _ in coarse[:4]:
            for dx in (-0.25, 0.25):
                for dy in (-0.25, 0.25):
                    xc = xc0 + dx
                    yc = yc0 + dy
                    if xc < 0.0 or yc < 0.0 or xc > Ld - w or yc > Ld - w:
                        continue
                    del_m = ((ax >= xc) & (ax < xc + w)) | ((ay >= yc) & (ay < yc + w))
                    res = adjust_and_eval_shrink(arr, del_m, xc, yc, w, need_drop, dom_ang)
                    if res is None:
                        continue
                    s, L_meas, max_ov, n_ov = res
                    score = (L_meas - cur_l) + 0.25 * max_ov
                    refined.append((score, L_meas - cur_l, max_ov, n_ov, xc, yc, s))
        refined.sort(key=lambda t: t[0])
        added_d = 0
        for score, dLm, max_ov, n_ov, xc, yc, s in refined:
            key = (nd, int(round(xc)), int(round(yc)))
            if key in seen_cut:
                continue
            seen_cut.add(key)
            tag = f"xs_{nd}w{dk}_{xc:.2f}_{yc:.2f}"
            shrink_seeds.append((score, dLm, max_ov, n_ov, tag, s))
            added_d += 1
            if added_d >= 3:
                break

    shrink_seeds.sort(key=lambda t: t[0])
    chosen_shrink = shrink_seeds[:max_shrink]

    # --- Operator B: Interior Cross-Expand Grow (dk = -1, w = 1.0) ---
    grow_donors = []
    kd = k - 1
    if kd >= 10:
        for dda in range(-2, 3):
            nd = kd * kd + da + dda
            if not (1 <= nd < n) or str(nd) not in puzzles:
                continue
            Ld = float(puzzles[str(nd)]["L_str"])
            fd = Ld - math.floor(Ld)
            if fd < f_cur + 0.015:
                grow_donors.append((fd - f_cur, nd, Ld))
    grow_donors.sort()

    grow_seeds: list[tuple[float, float, float, int, str, np.ndarray]] = []
    for _, nd, Ld in grow_donors[:4]:
        need_add = n - nd
        if need_add <= 0 or need_add > 2 * k + 10:
            continue
        _, sqs = load_store_packing(store_dir, nd)
        mx, my, _, _, _ = bounding_box_and_side(sqs)
        arr = np.array([(x - mx, y - my, a) for x, y, a in sqs], dtype=np.float64)
        dom_ang = dominant_tilt(arr)
        pts_grid = np.linspace(1.0, max(1.5, Ld - 1.0), 4)
        for xc in pts_grid:
            for yc in pts_grid:
                s = arr.copy()
                s[s[:, 0] >= xc, 0] += 1.0
                s[s[:, 1] >= yc, 1] += 1.0
                L_new = Ld + 1.0
                # Candidate positions along the newly opened +1.0 cross corridor
                cands = []
                for t in np.arange(0.5, L_new - 0.45, 0.5):
                    cands.append((float(xc + 0.5), float(t), 0.0))
                    cands.append((float(t), float(yc + 0.5), 0.0))
                    if abs(t - round(t)) < 0.1:
                        cands.append((float(xc + 0.5), float(t), dom_ang))
                        cands.append((float(t), float(yc + 0.5), dom_ang))
                C = np.array(cands, dtype=np.float64)
                pm0 = c41.pair_sat_overlap_matrix(C, s)
                cur_ov = np.max(pm0, axis=1) if pm0.size else np.zeros(len(C))
                taken = np.zeros(len(C), dtype=bool)
                ok = True
                for _ in range(need_add):
                    masked = np.where(taken, 1e9, cur_ov)
                    bi = int(np.argmin(masked))
                    if float(masked[bi]) > 0.65:
                        ok = False
                        break
                    row = C[bi : bi + 1]
                    s = np.vstack([s, row])
                    taken[bi] = True
                    pm_new = c41.pair_sat_overlap_matrix(C, row)[:, 0]
                    cur_ov = np.maximum(cur_ov, pm_new)
                if not ok:
                    continue
                L_meas, mx2, my2 = exact_side(s)
                s[:, 0] -= mx2
                s[:, 1] -= my2
                max_ov, n_ov, _, _ = seam_overlap_stats(s, xc - mx2 + 0.5, yc - my2 + 0.5, band=1.8)
                score = (L_meas - cur_l) + 0.25 * max_ov
                tag = f"xg_{nd}_{xc:.1f}_{yc:.1f}"
                grow_seeds.append((score, L_meas - cur_l, max_ov, n_ov, tag, s))
    grow_seeds.sort(key=lambda t: t[0])
    chosen_grow = grow_seeds[:max_grow]

    all_chosen = chosen_shrink + chosen_grow
    return {
        "n": n,
        "cur_l": cur_l,
        "n_shrink": len(chosen_shrink),
        "n_grow": len(chosen_grow),
        "seeds": [
            (t[4], t[1], t[2], t[3], [(float(r[0]), float(r[1]), float(r[2])) for r in t[5]])
            for t in all_chosen
        ],
    }


def _fq_worker(job: tuple[int, str, list, float, bool, int, str]) -> dict:
    n, tag, sqs, cur_l, rigid, seed_i, wd = job
    if rigid:
        fq_args = ["--loosen", "1.008", "--mu-max", "1e4", "--finish", "--deadline", "25"]
    else:
        a0 = "0.08" if "_gpu_" in tag else "0.14"
        fq_args = [
            "--soft-a0", a0, "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i), "--finish", "--deadline", "30",
        ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c48_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 48: Interior Cross-Cut Surgery")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-oracle", type=int, default=60)
    ap.add_argument("--max-shrink", type=int, default=16)
    ap.add_argument("--max-grow", type=int, default=6)
    ap.add_argument("--rps", type=int, default=6)
    ap.add_argument("--gpu-out", type=int, default=10)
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
    winning_ns: set[int] = set()
    t0 = time.time()

    print(
        f"CYCLE 48 [INTERIOR CROSS-CUT SURGERY] START | targets={len(targets)} "
        f"shrink={args.max_shrink} grow={args.max_grow} rps={args.rps} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c48_xc_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for bs in range(0, len(targets), args.batch_size):
            batch = targets[bs : bs + args.batch_size]
            print(f"\n--- BATCH {bs // args.batch_size + 1}: ns={batch} ---", flush=True)
            gen_res = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(batch))) as ex:
                futs = [ex.submit(build_seeds_for_target, (str(store_dir), n, args.max_shrink, args.max_grow)) for n in batch]
                for fut in as_completed(futs):
                    r = fut.result()
                    gen_res.append(r)
                    if r["seeds"]:
                        best_d = r["seeds"][0]
                        print(
                            f"  GEN n={r['n']:4d} sh={r['n_shrink']:2d} gr={r['n_grow']:2d} "
                            f"top={best_d[0]} dLm={best_d[1]:+.4f} max_ov={best_d[2]:.3f} n_ov={best_d[3]}",
                            flush=True,
                        )
                    else:
                        print(f"  GEN n={r['n']:4d} sh= 0 gr= 0 (no donors)", flush=True)

            fq_jobs = []
            gpu_walls = []
            for r in gen_res:
                n = r["n"]
                cur_l = r["cur_l"]
                seeds = r["seeds"]
                if not seeds:
                    continue
                # Path 1: Direct CPU fq (top 8 soft + top 4 clean rigid max_ov < 0.15)
                by_ov = sorted(seeds, key=lambda t: (t[1] + 0.25 * t[2]))
                for si, (tag, _, max_ov, _, sqs) in enumerate(by_ov[:8]):
                    fq_jobs.append((n, f"d_{tag}", sqs, cur_l, False, 48100 + n * 31 + si * 7, str(tmp_dir)))
                clean = [t for t in by_ov if t[2] < 0.15][:4]
                for si, (tag, _, _, _, sqs) in enumerate(clean):
                    fq_jobs.append((n, f"rg_{tag}", sqs, cur_l, True, 48300 + n * 43 + si * 11, str(tmp_dir)))

                # Path 2: GPU-0 gpu_harden --batch (box HELD at L_cur)
                gpu_in = [(tag, sqs) for tag, _, _, _, sqs in seeds]
                surv, gw = run_gpu_harden_batch(n, cur_l, gpu_in, args.rps, args.gpu_out, 48500 + n * 17, tmp_dir)
                gpu_walls.append(gw)
                ds_m = min((s[1] - cur_l for s in surv), default=99.0)
                ov_m = min((s[2] for s in surv), default=99.0)
                print(f"  GPU n={n:4d} seeds={len(gpu_in):2d} kept={len(surv):2d} wall={gw:.2f}s min_dS={ds_m:+.4f} min_ov={ov_m:.4f}", flush=True)
                for gi, (gtag, _, _, gsqs) in enumerate(surv):
                    fq_jobs.append((n, f"_gpu_{gtag}", gsqs, cur_l, False, 48700 + n * 59 + gi * 13, str(tmp_dir)))

            if not fq_jobs:
                print("  BATCH: 0 fq_jobs", flush=True)
                continue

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
                        print(f"  WIN!! n={tn:4d} [{fr['tag']}] L={fr['l_out']:.7f} dL={fr['dl']:+.6e}", flush=True)

            bw = 0
            if best_cand:
                jp = tmp_dir / f"c48_win_{bs}.jsonl"
                jp.unlink(missing_ok=True)
                for tn, (_, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c48_xc_{tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi
                if bi > 0:
                    print(f"ABORT: invalid={bi}!", flush=True)
                    return 2
                if bw > 0:
                    winning_ns.update(best_cand.keys())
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
        f"\nCYCLE 48 [INTERIOR CROSS-CUT SURGERY] DONE in {time.time()-t0:.1f}s | "
        f"wins={total_wins} winning_ns={sorted(winning_ns)} invalid={total_invalid} "
        f"delta={cur_score - start_score:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
