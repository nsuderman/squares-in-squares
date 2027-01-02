#!/usr/bin/env python3
"""Cycle 55 (Wave 14) Step 2: Hard-Core Rounded-Square Melting (`anneal melt` + `anneal sched`).

Unlike soft-core dynamics, Evan Daniel's `anneal melt` and `anneal sched` preserve exact
zero-overlap hard-core geometry while rounding squares (`r: 0 -> 0.28..0.38 -> 0`) so
tilted arms can flip chirality or widen under `Q4` orientational tilt bias (`--bias lin`).
  - Mode A (`anneal melt`): 8 targeted cavity melts/puzzle on minority arm, arm junction,
    tilted-to-upright seam hotspots, and box center -> `fq --soft-a0 0.08 --finish`.
  - Mode B (`anneal sched`): 6 global `Q4`-biased melt-recrystallize runs/puzzle -> `fq`.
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
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c46_gpu_harden_campaign import norm_sqs_to_box  # type: ignore
from squares.fq_bridge import (  # type: ignore
    ANNEAL_BIN,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore


def load_top_gaps(k: int = 16) -> list[int]:
    rows = []
    with (ROOT / "scratch/gap_table.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gs = float(r["gap_score"])
            if gs > 1e-8:
                rows.append((gs, int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def pick_melt_centers(norm_sqs: list[tuple[float, float, float]], L: float) -> list[tuple[str, float, float]]:
    arr = np.array(norm_sqs, dtype=np.float64)
    degs = np.mod(np.degrees(arr[:, 2]), 90.0)
    tm = np.minimum(degs, 90.0 - degs) >= 1.5
    lo = arr[tm & (degs < 45.0)]
    hi = arr[tm & (degs >= 45.0)]
    centers: list[tuple[str, float, float]] = []

    if len(lo) > 0 and len(hi) > 0:
        min_arm = lo if len(lo) <= len(hi) else hi
        centers.append(("minarm", float(min_arm[:, 0].mean()), float(min_arm[:, 1].mean())))
        mid = 0.5 * (lo[:, :2].mean(axis=0) + hi[:, :2].mean(axis=0))
        centers.append(("junct", float(mid[0]), float(mid[1])))
    elif np.any(tm):
        t_arr = arr[tm]
        centers.append(("tcent", float(t_arr[:, 0].mean()), float(t_arr[:, 1].mean())))
        centers.append(("tmaxx", float(t_arr[np.argmax(t_arr[:, 0]), 0]), float(t_arr[np.argmax(t_arr[:, 0]), 1])))

    # Seam hotspots (tilted squares closest to upright squares)
    up_arr = arr[~tm]
    t_arr = arr[tm]
    if len(up_arr) > 0 and len(t_arr) > 0:
        d2 = np.sum((t_arr[:, None, :2] - up_arr[None, :, :2]) ** 2, axis=-1)
        min_du = d2.min(axis=1)
        order = np.argsort(min_du)
        added = 0
        for idx in order:
            px, py = float(t_arr[idx, 0]), float(t_arr[idx, 1])
            if added == 0 or all(math.hypot(px - cx, py - cy) > 3.5 for _, cx, cy in centers):
                centers.append((f"seam{added}", px, py))
                added += 1
                if added >= 4:
                    break

    centers.append(("center", 0.5 * L, 0.5 * L))
    if np.any(tm):
        rng = np.random.default_rng(int(L * 1000) + len(arr))
        while len(centers) < 8:
            idx = int(rng.integers(0, len(t_arr)))
            centers.append((f"tcore{len(centers)}", float(t_arr[idx, 0]), float(t_arr[idx, 1])))
    else:
        while len(centers) < 8:
            centers.append((f"ctr{len(centers)}", 0.5 * L, 0.5 * L))
    return centers[:8]


MELT_CFGS = [
    (4.5, 0.25, 4500, 2500.0),
    (6.5, 0.32, 4500, 2500.0),
    (5.5, 0.20, 5500, 3000.0),
    (8.0, 0.35, 4000, 2000.0),
]

SCHED_CFGS = [
    ("r28_l06", "0:0,0.18:0.28,0.70:0,1:0", "0:600,0.18:250,0.70:2500,1:4500", "0:0,0.22:0.6,0.68:0,1:0"),
    ("r28_l14", "0:0,0.18:0.28,0.70:0,1:0", "0:600,0.18:250,0.70:2500,1:4500", "0:0,0.22:1.4,0.68:0,1:0"),
    ("r28_l22", "0:0,0.18:0.28,0.70:0,1:0", "0:600,0.18:250,0.70:2500,1:4500", "0:0,0.22:2.2,0.68:0,1:0"),
    ("r38_l06", "0:0,0.18:0.38,0.70:0,1:0", "0:600,0.18:250,0.70:2500,1:4500", "0:0,0.22:0.6,0.68:0,1:0"),
    ("r38_l14", "0:0,0.18:0.38,0.70:0,1:0", "0:600,0.18:250,0.70:2500,1:4500", "0:0,0.22:1.4,0.68:0,1:0"),
    ("r38_l22", "0:0,0.18:0.38,0.70:0,1:0", "0:600,0.18:250,0.70:2500,1:4500", "0:0,0.22:2.2,0.68:0,1:0"),
]


def _melt_fq_worker(job: tuple) -> dict:
    n, mode, tag, norm_sqs, cur_l, cfg_tup, seed_i, wd = job
    wdir = Path(wd)
    in_cfg = wdir / f"m55_{n}_{seed_i}_{os.getpid()}.in"
    out_cfg = wdir / f"m55_{n}_{seed_i}_{os.getpid()}.out"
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
    else:
        r_sch, bp_sch, lam_sch, sweeps = cfg_tup
        cmd = [
            str(ANNEAL_BIN), "sched",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--r", r_sch, "--bp", bp_sch,
            "--bias", "lin", "--bias-lam", lam_sch,
            "--sweeps", str(sweeps),
            "--seed", str(seed_i),
        ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180.0)
        in_cfg.unlink(missing_ok=True)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            out_cfg.unlink(missing_ok=True)
            return {"n": n, "mode": mode, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
        _, msqs = cfg_to_packing(out_cfg)
        out_cfg.unlink(missing_ok=True)
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i + 13), "--finish", "--deadline", "25",
        ]
        res = run_fq_quench(msqs, fq_args, wdir, f"fq55_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
        if res is None:
            return {"n": n, "mode": mode, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
        l_out, out_sqs = res
        dl = l_out - cur_l
        return {"n": n, "mode": mode, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}
    except Exception:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)
        return {"n": n, "mode": mode, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 55 Step 2: Hard-Core anneal melt + sched")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--melt-scale", type=float, default=1.0)
    ap.add_argument("--sched-sweeps", type=int, default=3500)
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
    t0 = time.time()

    print(f"CYCLE 55 [HARD-CORE MELT+SCHED] START | targets({len(targets)})={targets} sched_sweeps={args.sched_sweeps} start_score={start_score:.10f}", flush=True)

    with tempfile.TemporaryDirectory(prefix="c55_melt_") as tmp_s:
        tmp_dir = Path(tmp_s)
        jobs = []
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            L_n, norm_sqs = norm_sqs_to_box(sqs)
            centers = pick_melt_centers(norm_sqs, L_n)
            for ci, (cname, cx, cy) in enumerate(centers):
                rad, rmax, sw, bp = MELT_CFGS[ci % len(MELT_CFGS)]
                sw_eff = max(1000, int(sw * args.melt_scale))
                jobs.append((n, "melt", f"melt_{cname}", norm_sqs, cur_l, (cx, cy, rad, rmax, sw_eff, bp), 55100 + n * 19 + ci, tmp_s))
            for si, (sname, r_sch, bp_sch, lam_sch) in enumerate(SCHED_CFGS):
                jobs.append((n, "sched", f"sched_{sname}", norm_sqs, cur_l, (r_sch, bp_sch, lam_sch, args.sched_sweeps), 55200 + n * 19 + si, tmp_s))

        print(f"Launching {len(jobs)} hard-core melt/sched + fq jobs across {args.workers} workers...", flush=True)
        m_ok = s_ok = 0
        m_best = (1e9, "")
        s_best = (1e9, "")
        best_cand: dict[int, tuple[float, str, list]] = {}
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for f in as_completed([ex.submit(_melt_fq_worker, j) for j in jobs]):
                done += 1
                res = f.result()
                if res["ok"]:
                    dl = float(res["dl"])
                    if res["mode"] == "melt":
                        m_ok += 1
                        if dl < m_best[0]:
                            m_best = (dl, f"n={res['n']} {res['tag']}")
                    else:
                        s_ok += 1
                        if dl < s_best[0]:
                            s_best = (dl, f"n={res['n']} {res['tag']}")
                    if dl < -1e-11 and res["sqs"] is not None:
                        tn = res["n"]
                        if tn not in best_cand or dl < best_cand[tn][0]:
                            best_cand[tn] = (dl, res["tag"], res["sqs"])
                            print(f"  *** HIT n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
                if done % 32 == 0 or done == len(jobs):
                    print(
                        f"  [{done}/{len(jobs)}] melt_ok={m_ok} (best={m_best[0]:+.3e} {m_best[1]}) "
                        f"sched_ok={s_ok} (best={s_best[0]:+.3e} {s_best[1]}) hits={len(best_cand)} elapsed={time.time()-t0:.0f}s",
                        flush=True,
                    )

        won_all: set[int] = set()
        if best_cand:
            jp = tmp_dir / "c55_melt.jsonl"
            for tn, (_, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c55_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", 0))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[ingest] acc={acc} inv={inv} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                return 2
            if acc > 0:
                won_all.update(best_cand.keys())

        if won_all:
            wn = sorted(won_all)
            cw, cinv, cur_score = post_win_cascade(store, store_dir, wn, tmp_dir, args.workers, "c55m")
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
        f"CYCLE 55 [HARD-CORE MELT+SCHED] DONE in {time.time()-t0:.1f}s | melt_ok={m_ok} (best={m_best[0]:+.3e} {m_best[1]}) "
        f"sched_ok={s_ok} (best={s_best[0]:+.3e} {s_best[1]}) wins={total_wins} invalid={total_invalid} "
        f"delta={cur_score-start_score:+.3e} total={cur_score:.10f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
