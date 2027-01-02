#!/usr/bin/env python3
"""Cycle 56 (Wave 15): Umbrella Q4 Hard-Core `anneal sched` Basin Factory + Near-Miss Crossover.

Inspired directly by `jonathan1506` (#34, 22.022451):
  "hold it away from its usual angle -> quench -> cross the near misses"
  - Stage A (Basin Factory, 24 jobs/puzzle):
      12 Harmonic Umbrella (`--bias harm --bias-q0 {0.10..0.85}`) + 8 Linear Tilt-Bias (`--bias lin`)
      + 4 Deep Cavity Melts (`anneal melt`, rad=6.5..8.5, rmax=0.35..0.45) -> `fq --soft-a0 0.08`.
      Collects EVERY strictly winning packing AND up to 8 distinct tight near-miss basins (`L < cur_L + 0.020`).
  - Stage B (Near-Miss Geometric Crossover):
      Pairs every `(A, B)` from `[current_best] + top_5_near_misses`, tests dihedral `sym in {0, 1, 4}`,
      splits along x/y at `c in {0.40, 0.50, 0.60} * L` snapped to clean upright fault lines, heals top 12
      lowest-overlap children/puzzle via `fq --soft-a0 {0.06, 0.12}`.
Strictly ingests improvements (`require_float64_roundtrip=True, invalid == 0`) and immediately
triggers `post_win_cascade` + `c47_fresh_harvest.py` on any winners.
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
from c46_gpu_harden_campaign import norm_sqs_to_box  # type: ignore
from c50_graft_and_flip import (  # type: ignore
    arr_to_sqs,
    dihedral,
    exact_side_shift,
    fill_upright_slots,
    find_fault_cut,
    is_tilted_mask,
    quick_overlap_score,
)
from c55_hardcore_melt_campaign import pick_melt_centers  # type: ignore
from squares.fq_bridge import (  # type: ignore
    ANNEAL_BIN,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore


def load_top_gaps(k: int = 14) -> list[int]:
    rows = []
    with (ROOT / "scratch/gap_table.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gs = float(r["gap_score"])
            if gs > 1e-8:
                rows.append((gs, int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def count_tilted(sqs: list[tuple[float, float, float]]) -> int:
    cnt = 0
    for _, _, a in sqs:
        d = math.degrees(a) % 90.0
        if min(d, 90.0 - d) >= 1.5:
            cnt += 1
    return cnt


def _stage_a_worker(job: tuple) -> dict:
    n, mode, tag, norm_sqs, cur_l, cfg_tup, seed_i, wd = job
    wdir = Path(wd)
    in_cfg = wdir / f"a56_{n}_{seed_i}_{os.getpid()}.in"
    out_cfg = wdir / f"a56_{n}_{seed_i}_{os.getpid()}.out"
    packing_to_cfg(norm_sqs, in_cfg)
    if mode == "melt":
        cx, cy, rad, rmax, sweeps, bp = cfg_tup
        cmd = [
            str(ANNEAL_BIN), "melt",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--cx", f"{cx:.4f}", "--cy", f"{cy:.4f}",
            "--rad", f"{rad:.3f}", "--rmax", f"{rmax:.3f}",
            "--sweeps", str(sweeps), "--bp", f"{bp:.1f}",
            "--seed", str(seed_i),
        ]
    elif mode == "harm":
        q0, r_peak, sweeps = cfg_tup
        cmd = [
            str(ANNEAL_BIN), "sched",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--r", f"0:0,0.18:{r_peak:.2f},0.70:0,1:0",
            "--bp", "0:600,0.18:250,0.70:2800,1:4800",
            "--bias", "harm", "--bias-q0", f"{q0:.2f}",
            "--bias-lam", "0:0,0.22:6.0,0.68:0,1:0",
            "--sweeps", str(sweeps), "--seed", str(seed_i),
        ]
    else:
        lam, r_peak, sweeps = cfg_tup
        cmd = [
            str(ANNEAL_BIN), "sched",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--r", f"0:0,0.18:{r_peak:.2f},0.70:0,1:0",
            "--bp", "0:600,0.18:250,0.70:2800,1:4800",
            "--bias", "lin", "--bias-lam", f"0:0,0.22:{lam:.2f},0.68:0,1:0",
            "--sweeps", str(sweeps), "--seed", str(seed_i),
        ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=220.0)
        in_cfg.unlink(missing_ok=True)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            out_cfg.unlink(missing_ok=True)
            return {"n": n, "mode": mode, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "nt": 0}
        _, msqs = cfg_to_packing(out_cfg)
        out_cfg.unlink(missing_ok=True)
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i + 17), "--finish", "--deadline", "25",
        ]
        res = run_fq_quench(msqs, fq_args, wdir, f"fq56a_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
        if res is None:
            return {"n": n, "mode": mode, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "nt": 0}
        l_out, out_sqs = res
        dl = l_out - cur_l
        keep = out_sqs if (dl < -1e-11 or dl < 0.020) else None
        return {"n": n, "mode": mode, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": keep, "nt": count_tilted(out_sqs) if keep else 0}
    except Exception:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)
        return {"n": n, "mode": mode, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "nt": 0}


def build_crossovers_for_n(n: int, cur_l: float, pool: list[tuple[str, float, list]]) -> list[tuple[str, float, list]]:
    cands: list[tuple[str, float, list]] = []
    norm_pool = []
    for tag, l_p, sqs in pool:
        Lp, arr_p = exact_side_shift(np.array(sqs, dtype=np.float64))
        norm_pool.append((tag, Lp, arr_p))
    for i in range(len(norm_pool)):
        ta, La, A0 = norm_pool[i]
        for j in range(i + 1, len(norm_pool)):
            tb, Lb, B0 = norm_pool[j]
            Lt = cur_l
            A = A0.copy()
            if abs(La - Lt) > 1e-4:
                A[:, :2] *= (Lt / La)
            for sym in (0, 1, 4):
                B = dihedral(B0, Lb, sym)
                if abs(Lb - Lt) > 1e-4:
                    B[:, :2] *= (Lt / Lb)
                for axis in (0, 1):
                    for frac_c in (0.40, 0.50, 0.60):
                        cut = find_fault_cut(A, Lt, axis, frac_c * Lt)
                        partA = A[A[:, axis] < cut]
                        partB = B[B[:, axis] >= cut]
                        comb = np.vstack([partA, partB]) if (len(partA) and len(partB)) else (partA if len(partA) else partB)
                        if len(comb) == 0 or abs(len(comb) - n) > 10:
                            continue
                        if len(comb) > n:
                            extra = len(comb) - n
                            near = np.abs(comb[:, axis] - cut) < 2.2
                            nidx = np.nonzero(near)[0]
                            if len(nidx) < extra:
                                nidx = np.arange(len(comb))
                            sub = comb[nidx]
                            pm = c41.pair_sat_overlap_matrix(sub, comb)
                            for li, gi in enumerate(nidx):
                                pm[li, gi] = 0.0
                            tm_s = is_tilted_mask(sub, 1.5)
                            pen = np.sum(pm, axis=1) + 2.0 * np.max(pm, axis=1) - np.where(tm_s, 1.2, 0.0)
                            drop_glob = nidx[np.argsort(-pen)[:extra]]
                            comb = np.delete(comb, drop_glob, axis=0)
                        elif len(comb) < n:
                            res = fill_upright_slots(comb, n - len(comb), Lt)
                            if res is None:
                                continue
                            comb, _ = res
                        sc_ov = quick_overlap_score(comb, Lt)
                        cands.append((f"xo_{ta[:8]}_{tb[:8]}_s{sym}a{axis}c{int(frac_c*100)}", sc_ov, arr_to_sqs(comb)))
    cands.sort(key=lambda t: t[1])
    out = []
    seen = set()
    for tag, sc_ov, sqs in cands:
        key = round(sc_ov, 3)
        if key in seen:
            continue
        seen.add(key)
        out.append((tag, sc_ov, sqs))
        if len(out) >= 12:
            break
    return out


def _fq_b_worker(job: tuple[int, str, list, float, float, int, str]) -> dict:
    n, tag, sqs, cur_l, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"fq56b_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 56: Umbrella Q4 Hard-Core sched + Near-Miss Crossover")
    ap.add_argument("--top-k", type=int, default=14)
    ap.add_argument("--harm-sweeps", type=int, default=6500)
    ap.add_argument("--lin-sweeps", type=int, default=7500)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = load_top_gaps(args.top_k)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    won_all: set[int] = set()
    t0 = time.time()

    print(f"CYCLE 56 [UMBRELLA SCHED + CROSSOVER] START | targets({len(targets)})={targets} start_score={start_score:.10f}", flush=True)

    with tempfile.TemporaryDirectory(prefix="c56_umb_") as tmp_s:
        tmp_dir = Path(tmp_s)
        jobs = []
        base_map: dict[int, tuple[float, list]] = {}
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            L_n, nsqs = norm_sqs_to_box(sqs)
            base_map[n] = (cur_l, nsqs)
            idx = 0
            # 12 Harmonic Umbrella runs
            for q0 in (0.10, 0.25, 0.40, 0.55, 0.70, 0.85):
                for rp in (0.24, 0.32):
                    jobs.append((n, "harm", f"h_q{int(q0*100)}_r{int(rp*100)}", nsqs, cur_l, (q0, rp, args.harm_sweeps), 56100 + n * 31 + idx, tmp_s))
                    idx += 1
            # 8 Linear Tilt-Bias runs
            for lam in (0.0, 0.4, 0.8, 1.4):
                for rp in (0.22, 0.30):
                    jobs.append((n, "lin", f"l{int(lam*10)}_r{int(rp*100)}", nsqs, cur_l, (lam, rp, args.lin_sweeps), 56200 + n * 31 + idx, tmp_s))
                    idx += 1
            # 4 Deep Cavity Melts
            centers = pick_melt_centers(nsqs, L_n)[:4]
            for ci, (cname, cx, cy) in enumerate(centers):
                rad, rmax, bp = (6.5, 0.35, 2800.0) if ci < 2 else (8.5, 0.45, 2500.0)
                jobs.append((n, "melt", f"m_{cname}", nsqs, cur_l, (cx, cy, rad, rmax, 6000, bp), 56300 + n * 31 + ci, tmp_s))

        print(f"[Stage A] launching {len(jobs)} umbrella/lin/melt + fq jobs across {args.workers} workers...", flush=True)
        a_ok = 0
        a_best = (1e9, "")
        a_wins: dict[int, tuple[float, str, list]] = {}
        basins: dict[int, dict[tuple[float, int], tuple[float, str, list]]] = {n: {} for n in targets}
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(_stage_a_worker, j) for j in jobs]):
                done += 1
                res = f.result()
                if res["ok"]:
                    a_ok += 1
                    dl = float(res["dl"])
                    if dl < a_best[0]:
                        a_best = (dl, f"n={res['n']} {res['tag']}")
                    if res["sqs"] is not None:
                        tn = res["n"]
                        key = (round(float(res["l_out"]), 5), int(res["nt"]) // 5)
                        if key not in basins[tn] or dl < basins[tn][key][0]:
                            basins[tn][key] = (dl, res["tag"], res["sqs"])
                        if dl < -1e-11:
                            if tn not in a_wins or dl < a_wins[tn][0]:
                                a_wins[tn] = (dl, res["tag"], res["sqs"])
                                print(f"  *** STAGE A HIT n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
                if done % 48 == 0 or done == len(jobs):
                    tot_b = sum(len(v) for v in basins.values())
                    print(f"  [Stage A {done}/{len(jobs)}] ok={a_ok} basins={tot_b} hits={len(a_wins)} best={a_best[0]:+.3e} ({a_best[1]}) elapsed={time.time()-t0:.0f}s", flush=True)

        if a_wins:
            jp = tmp_dir / "c56_a.jsonl"
            for tn, (_, tag, sqs) in sorted(a_wins.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c56a_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins += int(rep["accepted"])
            total_invalid += int(rep["invalid"])
            cur_score = float(rep["total_score"])
            print(f"[Stage A ingest] acc={rep['accepted']} inv={rep['invalid']} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if rep["invalid"] > 0:
                return 2
            won_all.update(a_wins.keys())

        # Stage B: Near-Miss Geometric Crossover
        xo_jobs = []
        tot_xo = 0
        for n in targets:
            cur_l, sqs_cur = load_store_packing(store_dir, n)
            _, nsqs_cur = norm_sqs_to_box(sqs_cur)
            b_list = sorted(basins[n].values(), key=lambda t: t[0])[:5]
            if not b_list:
                continue
            pool = [("best", cur_l, nsqs_cur)] + [(tag, cur_l + dl, sqs) for dl, tag, sqs in b_list]
            xos = build_crossovers_for_n(n, cur_l, pool)
            tot_xo += len(xos)
            for idx, (tag, _, sqs) in enumerate(xos):
                xo_jobs.append((n, f"a06_{tag}", sqs, cur_l, 0.06, 56500 + n * 41 + idx, tmp_s))
                xo_jobs.append((n, f"a12_{tag}", sqs, cur_l, 0.12, 56700 + n * 41 + idx, tmp_s))

        b_counts = {n: len(basins[n]) for n in targets}
        print(f"[Stage B] basin_counts={b_counts} | launching {len(xo_jobs)} crossover fq jobs ({tot_xo} kids)...", flush=True)
        b_ok = 0
        b_best = (1e9, "")
        b_wins: dict[int, tuple[float, str, list]] = {}
        if xo_jobs:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                done = 0
                for f in as_completed([ex.submit(_fq_b_worker, j) for j in xo_jobs]):
                    done += 1
                    res = f.result()
                    if res["ok"]:
                        b_ok += 1
                        dl = float(res["dl"])
                        if dl < b_best[0]:
                            b_best = (dl, f"n={res['n']} {res['tag']}")
                        if dl < -1e-11 and res["sqs"] is not None:
                            tn = res["n"]
                            if tn not in b_wins or dl < b_wins[tn][0]:
                                b_wins[tn] = (dl, res["tag"], res["sqs"])
                                print(f"  *** STAGE B HIT n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
                    if done % 64 == 0 or done == len(xo_jobs):
                        print(f"  [Stage B {done}/{len(xo_jobs)}] ok={b_ok} hits={len(b_wins)} best={b_best[0]:+.3e} ({b_best[1]})", flush=True)

        if b_wins:
            jp = tmp_dir / "c56_b.jsonl"
            for tn, (_, tag, sqs) in sorted(b_wins.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c56b_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins += int(rep["accepted"])
            total_invalid += int(rep["invalid"])
            cur_score = float(rep["total_score"])
            print(f"[Stage B ingest] acc={rep['accepted']} inv={rep['invalid']} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if rep["invalid"] > 0:
                return 2
            won_all.update(b_wins.keys())

        if won_all:
            wn = sorted(won_all)
            cw, cinv, cur_score = post_win_cascade(store, store_dir, wn, tmp_dir, args.workers, "c56")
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
        f"CYCLE 56 [UMBRELLA+CROSSOVER] DONE in {time.time()-t0:.1f}s | A_ok={a_ok}/{len(jobs)} (best={a_best[0]:+.3e} {a_best[1]}) "
        f"B_ok={b_ok}/{len(xo_jobs)} (best={b_best[0]:+.3e} {b_best[1]}) wins={total_wins} invalid={total_invalid} "
        f"delta={cur_score-start_score:+.3e} total={cur_score:.10f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
