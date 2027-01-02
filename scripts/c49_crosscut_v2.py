#!/usr/bin/env python3
"""Cycle 49 (Overnight Wave 8): Interior Cross-Cut Surgery v2 (`c49_crosscut_v2.py`).

Fixes two bugs that blocked wins in Cycle 48:
  1. Expands `dk = +1` donors to `dda in {-3..+4}` with `f_donor < f_cur + 0.055`
     (Cycle 48's `n=634 -> n=584` breakthrough had `dk=+1, dda=+1, df=+0.0057`!)
     and caps `dk = +2` donors at `<= 2` so messy `w=2` cuts never evict clean `w=1` cuts.
  2. Focuses 100% on fast direct CPU `fq` (rigid `fq` on up to `12` cleanest seeds
     `max_ov <= 0.22` + soft `fq --soft-a0 0.08` on top `6` tightest-score seeds),
     with automatic recursive multi-round fresh-harvest milking on EVERY win.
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
import c48_cross_cut_surgery as c48  # type: ignore
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c45_master_slab_milp import pick_top_oracle_targets  # type: ignore
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0274031110


def build_v2_seeds(job: tuple[str, int, int]) -> dict:
    store_dir_s, n, max_seeds = job
    store_dir = Path(store_dir_s)
    manifest = load_manifest(store_dir)
    puzzles = manifest.get("puzzles", manifest.get("entries", manifest))
    cur_l = float(puzzles[str(n)]["L_str"])
    k = int(math.isqrt(n))
    da = n - k * k
    f_cur = cur_l - math.floor(cur_l)

    # 1) Primary: ALL dk=+1 donors in dda in {-3..+4} with f_donor < f_cur + 0.055
    donors: list[tuple[int, int, float, int, float]] = []
    kd1 = k + 1
    for dda in (-3, -2, -1, 0, 1, 2, 3, 4):
        nd = kd1 * kd1 + da + dda
        if not (n < nd <= 1000) or str(nd) not in puzzles:
            continue
        Ld = float(puzzles[str(nd)]["L_str"])
        fd = Ld - math.floor(Ld)
        if fd < f_cur + 0.055:
            donors.append((1, dda, fd - f_cur, nd, Ld))
    # Sort dk=+1 by closeness to df=0 and lower f
    donors.sort(key=lambda t: (t[2] > 0.015, abs(t[2]), t[2]))

    # 2) Secondary: at most 2 dk=+2 donors with dda in {-1,0,+1} and f_donor < f_cur - 0.015
    d2: list[tuple[int, int, float, int, float]] = []
    kd2 = k + 2
    for dda in (-1, 0, 1):
        nd = kd2 * kd2 + da + dda
        if not (n < nd <= 1000) or str(nd) not in puzzles:
            continue
        Ld = float(puzzles[str(nd)]["L_str"])
        fd = Ld - math.floor(Ld)
        if fd < f_cur - 0.015:
            d2.append((2, dda, fd - f_cur, nd, Ld))
    d2.sort(key=lambda t: t[2])
    donor_list = donors + d2[:2]

    seeds: list[tuple[float, float, float, int, int, int, str, list[tuple[float, float, float]]]] = []
    dda_seen: set[tuple[int, int]] = set()
    for dk, dda, df, nd, Ld in donor_list:
        w = float(dk)
        need_drop = nd - n
        _, sqs = load_store_packing(store_dir, nd)
        mx, my, _, _, _ = bounding_box_and_side(sqs)
        arr = np.array([(x - mx, y - my, a) for x, y, a in sqs], dtype=np.float64)
        dom_ang = c48.dominant_tilt(arr)
        ax, ay = arr[:, 0], arr[:, 1]

        coarse = []
        xs = np.arange(0.0, max(0.1, Ld - w + 1e-6), 0.5)
        ys = np.arange(0.0, max(0.1, Ld - w + 1e-6), 0.5)
        for xc in xs:
            mxd = (ax >= xc) & (ax < xc + w)
            for yc in ys:
                dm = mxd | ((ay >= yc) & (ay < yc + w))
                if abs(int(dm.sum()) - need_drop) > 2:
                    continue
                res = c48.adjust_and_eval_shrink(arr, dm, float(xc), float(yc), w, need_drop, dom_ang)
                if res is None:
                    continue
                s, L_meas, max_ov, n_ov = res
                score = (L_meas - cur_l) + 0.18 * max_ov
                coarse.append((score, L_meas - cur_l, max_ov, n_ov, float(xc), float(yc), s))
        coarse.sort(key=lambda t: t[0])

        # Refine top 6 regions at step 0.25
        refined = list(coarse[:10])
        for _, _, _, _, xc0, yc0, _ in coarse[:6]:
            for dx in (-0.25, 0.25):
                for dy in (-0.25, 0.25):
                    xc, yc = xc0 + dx, yc0 + dy
                    if xc < 0.0 or yc < 0.0 or xc > Ld - w or yc > Ld - w:
                        continue
                    dm = ((ax >= xc) & (ax < xc + w)) | ((ay >= yc) & (ay < yc + w))
                    res = c48.adjust_and_eval_shrink(arr, dm, xc, yc, w, need_drop, dom_ang)
                    if res is None:
                        continue
                    s, L_meas, max_ov, n_ov = res
                    score = (L_meas - cur_l) + 0.18 * max_ov
                    refined.append((score, L_meas - cur_l, max_ov, n_ov, xc, yc, s))
        refined.sort(key=lambda t: t[0])

        # Keep up to 2 distinct cuts per donor:
        #   (a) best tightest-score cut with max_ov <= 0.25
        #   (b) best ultra-clean cut (max_ov <= 0.12, smallest dLm) if >= 1.0 away in (xc, yc)
        picked_d: list[tuple] = []
        for item in refined:
            if item[2] <= 0.25:
                picked_d.append(item)
                break
        if not picked_d and refined:
            picked_d.append(refined[0])

        clean_cands = [item for item in refined if item[2] <= 0.12]
        clean_cands.sort(key=lambda t: t[1])
        for item in clean_cands:
            if not picked_d or all(math.hypot(item[4] - p[4], item[5] - p[5]) >= 1.0 for p in picked_d):
                picked_d.append(item)
                break

        for score, dLm, max_ov, n_ov, xc, yc, s in picked_d:
            tag = f"xs_{nd}w{dk}d{dda:+d}_{xc:.2f}_{yc:.2f}"
            sqs_l = [(float(r[0]), float(r[1]), float(r[2])) for r in s]
            seeds.append((score, dLm, max_ov, n_ov, dk, dda, tag, sqs_l))
            dda_seen.add((dk, dda))

    # Prioritize dk=+1 diverse donors first, sorted by score
    seeds.sort(key=lambda t: (t[4] > 1, t[0]))
    chosen = seeds[:max_seeds]
    return {
        "n": n,
        "cur_l": cur_l,
        "n_donors": len(donor_list),
        "ddas": sorted(dda_seen),
        "seeds": chosen,
    }


def _fq_worker(job: tuple[int, str, list, float, bool, int, str]) -> dict:
    n, tag, sqs, cur_l, rigid, seed_i, wd = job
    if rigid:
        fq_args = ["--loosen", "1.008", "--mu-max", "1e4", "--finish", "--deadline", "25"]
    else:
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i), "--finish", "--deadline", "25",
        ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c49_{n}_{seed_i}_{os.getpid()}", timeout=55.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def _mini_soft_worker(job: tuple[int, str, list, float, float, int, str]) -> dict:
    n, tag, sqs, cur_l, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c49m_{n}_{seed_i}_{os.getpid()}", timeout=55.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def _mini_gls_worker(job: tuple[int, int, list, float, int, str]) -> dict:
    n, ring, sqs, cur_l, seed_i, wd = job
    a_args = ["--ring", str(ring), "--cut-mode", "3", "--ms", "10000", "--shrink", "0.002", "--seed", str(seed_i)]
    fq_args = [
        "--soft-a0", "0.12", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i + 17), "--finish", "--deadline", "25",
    ]
    res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, Path(wd), f"c49g_{n}_r{ring}_{os.getpid()}", timeout_anneal=35.0, timeout_fq=55.0)
    if res is None:
        return {"n": n, "tag": f"gls_r{ring}c3", "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": f"gls_r{ring}c3", "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def recursive_milk_winners(store: BestStore, store_dir: Path, winners: list[int], workers: int, tmp_dir: Path, max_rounds: int = 2) -> tuple[int, int]:
    """Cascade + up to 2 rounds of mini fresh harvest on newly broken basins."""
    tot_w, tot_i = 0, 0
    cw, ci = post_win_cascade(store, store_dir, winners, workers, tmp_dir)
    tot_w += cw
    tot_i += ci
    if ci > 0:
        return tot_w, tot_i

    active = list(sorted(set(winners)))
    for rnd in range(1, max_rounds + 1):
        if not active:
            break
        s_jobs, g_jobs = [], []
        for n in active:
            cur_l, sqs = load_store_packing(store_dir, n)
            for a0 in (0.06, 0.08, 0.14):
                for si in range(2):
                    s_jobs.append((n, f"r{rnd}_a{a0:.2f}s{si}", sqs, cur_l, a0, 49600 + rnd * 1000 + n * 17 + int(a0 * 100) + si, str(tmp_dir)))
            for ring in (1, 2):
                g_jobs.append((n, ring, sqs, cur_l, 49800 + rnd * 1000 + n * 23 + ring, str(tmp_dir)))
        best: dict[int, tuple[float, str, list]] = {}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_mini_soft_worker, j) for j in s_jobs] + [ex.submit(_mini_gls_worker, j) for j in g_jobs]
            for fut in as_completed(futs):
                r = fut.result()
                if r["sqs"] is not None:
                    tn = r["n"]
                    if tn not in best or r["l_out"] < best[tn][0]:
                        best[tn] = (r["l_out"], r["tag"], r["sqs"])
                    print(f"    [MILK R{rnd} HIT] n={tn:4d} [{r['tag']}] dL={r['dl']:+.6e}", flush=True)
        if not best:
            break
        jp = tmp_dir / f"c49_milk_r{rnd}.jsonl"
        jp.unlink(missing_ok=True)
        for tn, (_, tag, sqs) in sorted(best.items()):
            write_jsonl_candidate(jp, tn, sqs, f"c49_milk_{tag}")
        res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
        rw = int(res.get("accepted", res.get("improved", 0)))
        ri = int(res.get("invalid", 0))
        tot_w += rw
        tot_i += ri
        if ri > 0:
            return tot_w, tot_i
        if rw == 0:
            break
        cw2, ci2 = post_win_cascade(store, store_dir, sorted(best.keys()), workers, tmp_dir)
        tot_w += cw2
        tot_i += ci2
        if ci2 > 0:
            return tot_w, tot_i
        active = sorted(best.keys())
    return tot_w, tot_i


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 49: Interior Cross-Cut Surgery v2")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-oracle", type=int, default=180)
    ap.add_argument("--max-seeds", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=15)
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
        f"CYCLE 49 [CROSS-CUT V2] START | targets={len(targets)} max_seeds={args.max_seeds} "
        f"batch={args.batch_size} workers={args.workers} start_score={start_score:.10f} "
        f"(gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c49_xc2_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for bs in range(0, len(targets), args.batch_size):
            batch = targets[bs : bs + args.batch_size]
            print(f"\n--- BATCH {bs // args.batch_size + 1}/{(len(targets)+args.batch_size-1)//args.batch_size}: ns={batch} ---", flush=True)
            gen_res = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(batch))) as ex:
                for fut in as_completed([ex.submit(build_v2_seeds, (str(store_dir), n, args.max_seeds)) for n in batch]):
                    r = fut.result()
                    gen_res.append(r)
                    if r["seeds"]:
                        top = r["seeds"][0]
                        print(f"  GEN n={r['n']:4d} d={r['n_donors']:2d} s={len(r['seeds']):2d} ddas={r['ddas']} top={top[6]} dLm={top[1]:+.4f} ov={top[2]:.3f}", flush=True)
                    else:
                        print(f"  GEN n={r['n']:4d} d={r['n_donors']:2d} s= 0", flush=True)

            fq_jobs = []
            for r in gen_res:
                n = r["n"]
                cur_l = r["cur_l"]
                seeds = r["seeds"]
                # Rigid fq on up to 12 cleanest seeds (max_ov <= 0.22)
                clean = [s for s in seeds if s[2] <= 0.22][:12]
                for si, (_, _, _, _, _, _, tag, sqs) in enumerate(clean):
                    fq_jobs.append((n, f"rg_{tag}", sqs, cur_l, True, 49100 + n * 31 + si * 7, str(tmp_dir)))
                # Soft fq --soft-a0 0.08 on top 6 tightest-score seeds
                for si, (_, _, _, _, _, _, tag, sqs) in enumerate(seeds[:6]):
                    fq_jobs.append((n, f"sf_{tag}", sqs, cur_l, False, 49300 + n * 47 + si * 11, str(tmp_dir)))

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
                jp = tmp_dir / f"c49_win_{bs}.jsonl"
                jp.unlink(missing_ok=True)
                for tn, (_, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c49_{tag}")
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
                    mw, mi = recursive_milk_winners(store, store_dir, sorted(best_cand.keys()), args.workers, tmp_dir, max_rounds=2)
                    bw += mw
                    total_wins += mw
                    total_invalid += mi
                    if mi > 0:
                        return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            print(
                f"  BATCH DONE | fq_ok={ok_cnt}/{len(fq_jobs)} best_dL={best_dl:+.3e} "
                f"wins={bw} total_wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"\nCYCLE 49 [CROSS-CUT V2] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"winning_ns={sorted(winning_ns)} invalid={total_invalid} "
        f"delta={cur_score - start_score:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
