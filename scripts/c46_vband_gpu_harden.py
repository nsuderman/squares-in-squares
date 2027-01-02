#!/usr/bin/env python3
"""Cycle 46 Track B: Parametric Sheared-Rod V-Band / Two-Strip L-Band + GPU-0 `gpu_harden --batch`.

Generates genuinely NEW global topologies (ZERO recycling of our trapped store for Families 1 & 2!):
  - Family 1: Staircase-Notched Karimi Two-Strip L-Band (independent (theta1, theta2), sheared rods).
  - Family 2: Symmetric & Asymmetric Diagonal V-Band (Ostashev style, meeting along x+y=d or y=x).
  - Family 3: Top 16 cleanest `c45_master_slab_milp` seeds (box-HELD in `gpu_harden`, NOT `gpu_fq_alm`!).
Relaxes all seeds on RTX 5060 Ti (`gpu_harden --batch`, box held at `L_tgt <= s0`),
then polishes top 16 survivors with CPU `fq --soft-a0 0.12` -> strict `BestStore.ingest_jsonl`.
"""
from __future__ import annotations

import argparse
import json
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
import c45_master_slab_milp as c45  # type: ignore
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c46_gpu_harden_campaign import norm_sqs_to_box, run_gpu_harden_batch  # type: ignore
from squares.fq_bridge import load_store_packing, run_fq_quench, write_jsonl_candidate  # type: ignore
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0284803042


def build_sheared_box_strip(
    x0: float, y0: float, x1: float, y1: float,
    th_deg: float, v_phase: float = 0.0, flush: str = "low",
) -> np.ndarray:
    th = math.radians(th_deg)
    ct, st = math.cos(th), math.sin(th)
    he = 0.5 * (abs(ct) + abs(st))
    bx0, bx1 = x0 + he, x1 - he
    by0, by1 = y0 + he, y1 - he
    if bx1 < bx0 or by1 < by0:
        return np.zeros((0, 3), dtype=np.float64)
    corners = [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)]
    vs = [-x * st + y * ct for x, y in corners]
    v_lo, v_hi = min(vs), max(vs)
    pts = []
    r = 0
    while True:
        vr = v_lo + v_phase + r * 1.0002
        if vr > v_hi + 1e-9:
            break
        u_lo, u_hi = -1e9, 1e9
        if abs(ct) > 1e-9:
            a, b = (bx0 + vr * st) / ct, (bx1 + vr * st) / ct
            if a > b:
                a, b = b, a
            u_lo, u_hi = max(u_lo, a), min(u_hi, b)
        if abs(st) > 1e-9:
            a, b = (by0 - vr * ct) / st, (by1 - vr * ct) / st
            if a > b:
                a, b = b, a
            u_lo, u_hi = max(u_lo, a), min(u_hi, b)
        if u_hi >= u_lo - 1e-9:
            k = int(math.floor(u_hi - u_lo + 1e-9)) + 1
            us = u_lo if flush == "low" else (u_hi - (k - 1))
            for j in range(k):
                u = us + j
                pts.append((u * ct - vr * st, u * st + vr * ct, th))
        r += 1
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def clip_strip_to_halfspace(arr: np.ndarray, mode: str, d_val: float, L: float) -> np.ndarray:
    """Keep squares inside [0, L]^2 and a diagonal half-space for V-band joining."""
    if len(arr) == 0:
        return arr
    x, y = arr[:, 0], arr[:, 1]
    if mode == "below_yx":
        mask = y <= x + d_val
    elif mode == "above_yx":
        mask = y >= x - d_val
    elif mode == "low_sum":
        mask = (x + y) <= d_val
    else:
        mask = (x + y) >= d_val
    return arr[mask]


def gen_parametric_seeds(job: tuple[str, int, str, float]) -> dict:
    store_dir_s, n, atlas_s, oL = job
    cur_l, _ = load_store_packing(Path(store_dir_s), n)
    m = int(math.floor(cur_l))
    deltas = [d for d in (0.001, 0.006) if (cur_l - d) >= (oL - 0.002)]
    if not deltas:
        deltas = [0.001]

    f1_seeds: list[tuple[float, str, list[tuple[float, float, float]]]] = []
    f2_seeds: list[tuple[float, str, list[tuple[float, float, float]]]] = []
    t_start = time.time()

    # Family 1: Staircase-Notched Karimi Two-Strip L-Band
    angle_pairs = [
        (21.0, -21.0), (22.0, 34.0), (18.0, -27.0), (24.0, -24.0), (27.0, -27.0),
        (20.0, -25.0), (18.0, 21.0), (24.0, 36.0), (26.5, -26.5), (16.0, -24.0),
    ]
    for delta in deltas:
        if len(f1_seeds) >= 16 or (time.time() - t_start > 25.0):
            break
        L_tgt = cur_l - delta
        for ai, (th1, th2) in enumerate(angle_pairs):
            if len(f1_seeds) >= 16 or (time.time() - t_start > 25.0):
                break
            w1 = 4 + (ai * 3 + n) % 9        # 4..12
            w2 = 3 + (ai * 2 + n) % 8        # 3..10
            vp = (0.0, 0.33, 0.66)[ai % 3]
            s1 = build_sheared_box_strip(0.0, 0.0, L_tgt, float(w1), th1, vp, "low")
            s2 = build_sheared_box_strip(L_tgt - float(w2), 0.0, L_tgt, L_tgt, th2, (vp + 0.33) % 1.0, "high")
            if len(s1) < 12 or len(s2) < 12:
                continue
            # Clip s1 squares that overlap s2 so pair_ov <= 0.02
            pm = c41.pair_sat_overlap_matrix(s1, s2)
            if pm.size:
                keep1 = np.max(pm, axis=1) <= 0.02
                s1 = s1[keep1]
            tilted = np.vstack([s1, s2]) if len(s1) > 0 else s2
            need_up = n - len(tilted)
            if need_up < 10 or need_up > m * m:
                continue
            res = c45.solve_upright_core_flex(m, L_tgt, tilted, need_up, eps_seed=0.12, milp_time_limit=0.10, max_short=14, max_fill_ov=0.38)
            if res is not None:
                up_xy, max_o, _, meth = res
                full = np.vstack([tilted, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                _, sqs = norm_sqs_to_box([(float(r[0]), float(r[1]), float(r[2])) for r in full])
                f1_seeds.append((max_o, f"2strip_{th1:.0f}_{th2:.0f}_w{w1}_{w2}_{meth}", sqs))

    # Family 2: Symmetric & Asymmetric Diagonal V-Band (Ostashev style)
    v_angles = [(21.0, -21.0), (24.0, -24.0), (27.0, -27.0), (18.0, -24.0), (22.0, -30.0), (26.5, -26.5), (19.0, -19.0), (32.0, -32.0)]
    for delta in deltas:
        if len(f2_seeds) >= 16 or (time.time() - t_start > 45.0):
            break
        L_tgt = cur_l - delta
        for ai, (th1, th2) in enumerate(v_angles):
            if len(f2_seeds) >= 16 or (time.time() - t_start > 45.0):
                break
            for W in (5.0, 7.5, 10.0):
                if len(f2_seeds) >= 16 or (time.time() - t_start > 45.0):
                    break
                vp = (0.0, 0.33, 0.66)[(ai + int(W)) % 3]
                # Arm 1 near bottom-left diagonal strip, Arm 2 near top-right diagonal strip
                a1 = build_sheared_box_strip(0.0, 0.0, L_tgt, W, th1, vp, "low")
                a2 = build_sheared_box_strip(0.0, 0.0, W, L_tgt, th2, vp, "low")
                a1 = clip_strip_to_halfspace(a1, "below_yx", 0.5, L_tgt)
                a2 = clip_strip_to_halfspace(a2, "above_yx", 0.5, L_tgt)
                if len(a1) < 10 or len(a2) < 10:
                    continue
                pm = c41.pair_sat_overlap_matrix(a1, a2)
                if pm.size:
                    a2 = a2[np.max(pm, axis=0) <= 0.02]
                tilted = np.vstack([a1, a2]) if len(a2) > 0 else a1
                need_up = n - len(tilted)
                if need_up < 10 or need_up > m * m:
                    continue
                res = c45.solve_upright_core_flex(m, L_tgt, tilted, need_up, eps_seed=0.12, milp_time_limit=0.10, max_short=14, max_fill_ov=0.38)
                if res is not None:
                    up_xy, max_o, _, meth = res
                    full = np.vstack([tilted, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                    _, sqs = norm_sqs_to_box([(float(r[0]), float(r[1]), float(r[2])) for r in full])
                    f2_seeds.append((max_o, f"vband_{th1:.0f}_{th2:.0f}_W{W:.1f}_{meth}", sqs))

    # Family 3: Top 16 cleanest c45_master_slab_milp seeds (box-HELD in gpu_harden!)
    f3_seeds: list[tuple[float, str, list[tuple[float, float, float]]]] = []
    if Path(atlas_s).exists():
        mres = c45._seed_gen_worker((store_dir_s, n, atlas_s, [0.001, 0.005], oL, 16))
        for item in mres["chosen"][:16]:
            max_o, _, _, tag, arr_l, _ = item
            _, sqs = norm_sqs_to_box([(float(r[0]), float(r[1]), float(r[2])) for r in arr_l])
            f3_seeds.append((float(max_o), f"ms_{tag}", sqs))

    f1_seeds.sort(key=lambda t: t[0])
    f2_seeds.sort(key=lambda t: t[0])
    combined = [(tag, sqs) for _, tag, sqs in (f1_seeds[:16] + f2_seeds[:16] + f3_seeds[:16])]
    return {
        "n": n, "cur_l": cur_l,
        "f1": len(f1_seeds), "f2": len(f2_seeds), "f3": len(f3_seeds),
        "seeds": combined[:48],
    }


def _fq_worker(job: tuple[int, str, list[tuple[float, float, float]], float, int, str]) -> dict:
    n, tag, sqs, cur_l, seed_i, work_dir_s = job
    fq_args = [
        "--soft-a0", "0.12", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c46b_{n}_{seed_i}_{os.getpid()}", timeout=60.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 46 Track B: Parametric Sheared-Rod V-Band / 2-Strip + gpu_harden")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-oracle", type=int, default=30)
    ap.add_argument("--rps", type=int, default=6)
    ap.add_argument("--gpu-out", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    omap = c45.load_oracle_map()
    atlas_s = str(c45.ATLAS_PATH)
    targets = (
        [int(x.strip()) for x in args.ns.split(",") if x.strip()]
        if args.ns.strip()
        else c45.pick_top_oracle_targets(store_dir, args.top_oracle)
    )
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 46 [TRACK B: VBAND/2STRIP + GPU_HARDEN] START | targets={len(targets)} "
        f"rps={args.rps} gpu_out={args.gpu_out} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c46_vb_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for bs in range(0, len(targets), args.batch_size):
            batch = targets[bs : bs + args.batch_size]
            print(f"\n--- BATCH {bs // args.batch_size + 1}: ns={batch} ---", flush=True)
            jobs = [(str(store_dir), n, atlas_s, omap.get(n, 0.0)) for n in batch]
            gen_res = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
                for fut in as_completed([ex.submit(gen_parametric_seeds, j) for j in jobs]):
                    r = fut.result()
                    gen_res.append(r)
                    print(f"  GEN n={r['n']:4d} f1_2strip={r['f1']:2d} f2_vband={r['f2']:2d} f3_ms={r['f3']:2d} tot={len(r['seeds']):2d}", flush=True)

            fq_jobs = []
            gpu_walls = []
            for r in gen_res:
                n = r["n"]
                if not r["seeds"]:
                    continue
                surv, gw = run_gpu_harden_batch(n, r["cur_l"], r["seeds"], args.rps, args.gpu_out, 46700 + n * 37, tmp_dir)
                gpu_walls.append(gw)
                ds_min = min((s[1] - r["cur_l"] for s in surv), default=99.0)
                ov_min = min((s[2] for s in surv), default=99.0)
                print(f"  GPU n={n:4d} seeds={len(r['seeds']):2d} kept={len(surv):2d} wall={gw:.2f}s min_dS={ds_min:+.4f} min_ov={ov_min:.4f}", flush=True)
                for gi, (gtag, _, _, gsqs) in enumerate(surv):
                    fq_jobs.append((n, gtag, gsqs, r["cur_l"], 46900 + n * 59 + gi * 7, str(tmp_dir)))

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
                        print(f"  HIT n={tn:4d} [{fr['tag']}] L={fr['l_out']:.7f} dL={fr['dl']:+.6e}", flush=True)

            bw = 0
            if best_cand:
                jp = tmp_dir / f"c46b_win_{bs}.jsonl"
                jp.unlink(missing_ok=True)
                for tn, (_, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c46b_{tag}")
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
        f"\nCYCLE 46 [TRACK B: VBAND/2STRIP + GPU_HARDEN] DONE in {time.time()-t0:.1f}s | "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
