#!/usr/bin/env python3
"""Pillar 2: Fixed Exact Twin-Boundary 2-Band Algebraic Constructor.

Fixes both issues measured against n=976:
  1. Uses the correct `+alpha` inward twin-boundary slant (`x + alpha*y <= C_1`,
     `y + alpha*x <= C_2`) where `alpha = tan(0.45 * theta)`.
  2. Upright-first framing anchored at (L, L) + optional bottom-left (0, 0)
     triangle, then exact cKDTree SAT band packing + 4-corner upright notch sweep.

Pushes top layouts (`len >= n - 6`) through GPU 0 (RTX 5060 Ti) -> Rust HiGHS
IPM-SLP -> dual-route verification -> closure cascade -> `submissions/latest.csv`.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from squares.store import BestStore, DEFAULT_STORE_DIR
from gpu_top50_campaign import (
    RUST_BIN,
    SCRATCH,
    TOP50_SCORE,
    _fmt_dur,
    _gpu_env,
    _insert_voids,
    format_progress_bar,
    load_gap_table,
    run_gpu_batch,
)


def _sat_clears(
    cand_xy: np.ndarray,
    cand_t: np.ndarray,
    obs_xy: np.ndarray,
    obs_t: np.ndarray,
    side: float = 1.0001,
) -> np.ndarray:
    if len(obs_xy) == 0 or len(cand_xy) == 0:
        return np.ones(len(cand_xy), dtype=bool)
    tree = cKDTree(obs_xy)
    r_max = side * math.sqrt(2.01)
    h = 0.5 * side
    cc, sc = np.cos(cand_t), np.sin(cand_t)
    co, so = np.cos(obs_t), np.sin(obs_t)
    ok = np.ones(len(cand_xy), dtype=bool)
    nbrs = tree.query_ball_point(cand_xy, r_max)
    for i, js in enumerate(nbrs):
        if not js:
            continue
        ja = np.asarray(js)
        dx = obs_xy[ja, 0] - cand_xy[i, 0]
        dy = obs_xy[ja, 1] - cand_xy[i, 1]
        ci, si = cc[i], sc[i]
        cj, sj = co[ja], so[ja]
        lim = h * (1.0 + np.abs(cj * ci + sj * si) + np.abs(sj * ci - cj * si))
        o0 = lim - np.abs(dx * ci + dy * si)
        o1 = lim - np.abs(-dx * si + dy * ci)
        o2 = lim - np.abs(dx * cj + dy * sj)
        o3 = lim - np.abs(-dx * sj + dy * cj)
        if np.any(np.minimum(np.minimum(o0, o1), np.minimum(o2, o3)) > 0.0):
            ok[i] = False
    return ok


def _tilted_lattice(L: float, th: float, u_ph: float, v_ph: float, side: float = 1.0001) -> tuple[np.ndarray, np.ndarray]:
    ct, st = math.cos(th), math.sin(th)
    rb = 0.5 * side * (abs(ct) + abs(st))
    diag = int(math.ceil(L * 1.5)) + 2
    us = (np.arange(-diag, diag + 1, dtype=np.float64) + u_ph) * side
    vs = (np.arange(-diag, diag + 1, dtype=np.float64) + v_ph) * side
    UU, VV = np.meshgrid(us, vs)
    X = UU * ct - VV * st + 0.5 * L
    Y = UU * st + VV * ct + 0.5 * L
    m = (X >= rb) & (X <= L - rb) & (Y >= rb) & (Y <= L - rb)
    return np.column_stack([X[m], Y[m]]), np.full(int(m.sum()), th, dtype=np.float64)


def _trim_boundary(xy: np.ndarray, t: np.ndarray, n_tgt: int) -> tuple[np.ndarray, np.ndarray]:
    if len(xy) <= n_tgt:
        return xy, t
    tree = cKDTree(xy)
    deg = np.array([len(js) for js in tree.query_ball_point(xy, 1.35)], dtype=np.int32)
    drop = len(xy) - n_tgt
    drop_idx = np.argsort(deg)[:drop]
    keep = np.ones(len(xy), dtype=bool)
    keep[drop_idx] = False
    return xy[keep], t[keep]


def synthesize_2b_for_n(
    n: int,
    L_board: float,
    L_cur: float,
    rng: np.random.Generator,
    max_seeds: int = 64,
) -> tuple[int, list]:
    L_min = max(math.sqrt(n), L_board - 0.005)
    thetas_deg = [18.0, 19.5, 21.0, 21.8, 22.8, 24.0, 25.5, 27.0]
    widths = [7.0, 8.0, 9.0, 10.0, 11.0]
    c_bls = [0, 2, 4, 6]
    L_seeds = [L_board, L_board + 0.010, L_board + 0.025]
    side = 1.0001
    hs = 0.5 * side

    # Build top-right & bottom-left base coordinates once per L_seed
    base_up = {}
    corners_4 = {}
    for Ls in L_seeds:
        k = int(math.floor(Ls))
        xs_tr = Ls - hs - np.arange(k, dtype=np.float64) * side
        ys_tr = Ls - hs - np.arange(k, dtype=np.float64) * side
        UX, UY = np.meshgrid(xs_tr, ys_tr)
        tr = np.column_stack([UX.ravel(), UY.ravel()])

        xs_bl = hs + np.arange(k, dtype=np.float64) * side
        ys_bl = hs + np.arange(k, dtype=np.float64) * side
        BX, BY = np.meshgrid(xs_bl, ys_bl)
        bl = np.column_stack([BX.ravel(), BY.ravel()])
        base_up[Ls] = (tr, bl)

        c4 = []
        for x0, y0, sx, sy in [
            (hs, hs, 1.0, 1.0),
            (Ls - hs, Ls - hs, -1.0, -1.0),
            (hs, Ls - hs, 1.0, -1.0),
            (Ls - hs, hs, -1.0, 1.0),
        ]:
            cx = x0 + sx * np.arange(k, dtype=np.float64) * side
            cy = y0 + sy * np.arange(k, dtype=np.float64) * side
            CX, CY = np.meshgrid(cx, cy)
            c4.append(np.column_stack([CX.ravel(), CY.ravel()]))
        corners_4[Ls] = c4

    # Pre-cache centered tilted lattices per (Ls, td, phase)
    lat_cache: dict[tuple[float, float, int], tuple[np.ndarray, np.ndarray]] = {}
    phases = [(0.0, 0.0), (0.33, 0.17), (0.67, 0.50)]
    for Ls in L_seeds:
        for td in thetas_deg:
            th = math.radians(td)
            for pi, (up, vp) in enumerate(phases):
                lat_cache[(Ls, td, pi)] = _tilted_lattice(Ls, th, up, vp, side=side)

    max_cnt = 0
    best_layouts: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, str]] = []
    # Sweep symmetric & near-symmetric pairs
    configs = []
    for Ls in L_seeds:
        for td1 in thetas_deg:
            for W1 in widths:
                for W2 in (W1, W1 - 1.0, W1 + 1.0):
                    if W2 < 7.0 or W2 > 11.0:
                        continue
                    for c_bl in c_bls:
                        for same_sign in (False, True):
                            configs.append((Ls, td1, W1, W2, c_bl, same_sign))
    rng.shuffle(configs)
    # Cap sweep per target for speed while keeping full coverage of angles/widths
    for Ls, td1, W1, W2, c_bl, same_sign in configs[:420]:
        tr, bl = base_up[Ls]
        th1 = math.radians(td1)
        th2 = th1 if same_sign else -th1
        a1 = math.tan(0.45 * th1)
        a2 = math.tan(0.45 * abs(th2))
        C1 = W1 + 0.5 * a1 * Ls
        C2 = W2 + 0.5 * a2 * Ls

        # 1. Upright-first: (L,L) continent outside L-channel + bottom-left triangle
        m_tr = (tr[:, 0] + a1 * tr[:, 1] >= C1) & (tr[:, 1] + a2 * tr[:, 0] >= C2)
        u_xy = tr[m_tr]
        if c_bl > 0:
            m_bl = (bl[:, 0] + bl[:, 1] <= float(c_bl))
            bl_sel = bl[m_bl]
            ok_bl = _sat_clears(bl_sel, np.zeros(len(bl_sel)), u_xy, np.zeros(len(u_xy)), side=side)
            if np.any(ok_bl):
                u_xy = np.vstack([u_xy, bl_sel[ok_bl]])
        u_t = np.zeros(len(u_xy), dtype=np.float64)

        # 2. Pack Band 1 (+th1) in vertical channel picking best of 3 phases
        best_b1 = None
        for pi in range(3):
            lxy, lt = lat_cache[(Ls, td1, pi)]
            m1 = (lxy[:, 0] + a1 * lxy[:, 1] <= C1 + 0.35) & (lxy[:, 1] >= lxy[:, 0] - 0.5)
            cxy, ct = lxy[m1], lt[m1]
            if len(cxy) == 0:
                continue
            ok1 = _sat_clears(cxy, ct, u_xy, u_t, side=side)
            cnt1 = int(ok1.sum())
            if best_b1 is None or cnt1 > best_b1[0]:
                best_b1 = (cnt1, cxy[ok1], ct[ok1])
        if best_b1 is None or best_b1[0] < 10:
            continue
        obs_xy = np.vstack([u_xy, best_b1[1]])
        obs_t = np.concatenate([u_t, best_b1[2]])

        # 3. Pack Band 2 (±th2) in horizontal channel clearing upright U Band 1
        best_b2 = None
        for pi in range(3):
            lxy, lt = lat_cache[(Ls, td1, pi)]
            # Mirror across y=x for Band 2 horizontal channel
            cxy = lxy[:, ::-1].copy()
            ct = (lt if same_sign else -lt).copy()
            m2 = (cxy[:, 1] + a2 * cxy[:, 0] <= C2 + 0.35) & (cxy[:, 0] >= cxy[:, 1] - 0.5)
            cxy, ct = cxy[m2], ct[m2]
            if len(cxy) == 0:
                continue
            ok2 = _sat_clears(cxy, ct, obs_xy, obs_t, side=side)
            cnt2 = int(ok2.sum())
            if best_b2 is None or cnt2 > best_b2[0]:
                best_b2 = (cnt2, cxy[ok2], ct[ok2])
        if best_b2 is not None and best_b2[0] > 0:
            obs_xy = np.vstack([obs_xy, best_b2[1]])
            obs_t = np.concatenate([obs_t, best_b2[2]])

        # 4. 4-corner upright notch sweep
        for cxy in corners_4[Ls]:
            ct = np.zeros(len(cxy), dtype=np.float64)
            okc = _sat_clears(cxy, ct, obs_xy, obs_t, side=side)
            if np.any(okc):
                obs_xy = np.vstack([obs_xy, cxy[okc]])
                obs_t = np.concatenate([obs_t, ct[okc]])

        cnt = len(obs_xy)
        if cnt > max_cnt:
            max_cnt = cnt
        if cnt >= n - 6:
            tag = f"b2b_t{td1:.0f}w{int(W1)}x{int(W2)}c{c_bl}{'s' if same_sign else 'o'}"
            best_layouts.append((cnt, Ls, obs_xy - 0.5 * Ls, obs_t, np.zeros(cnt, dtype=np.float32), tag))

    best_layouts.sort(key=lambda z: (-z[0], z[1]))
    gpu_seeds = []
    for cnt, Ls, bxy, bt, _, tag in best_layouts[:max_seeds]:
        xs, ys, ts = bxy[:, 0], bxy[:, 1], bt
        if cnt > n:
            nxy, ts = _trim_boundary(bxy, bt, n)
            xs, ys = nxy[:, 0], nxy[:, 1]
            L_init = Ls + 0.008
        elif cnt < n:
            xs, ys, ts = _insert_voids(xs, ys, ts, Ls + 0.04, n - cnt, rng)
            L_init = Ls + 0.05
        else:
            L_init = Ls + 0.005
        gpu_seeds.append((
            float(L_init),
            L_min,
            xs.astype(np.float32),
            ys.astype(np.float32),
            ts.astype(np.float32),
            np.zeros(n, dtype=np.float32),
            tag,
        ))
    return max_cnt, gpu_seeds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rows = load_gap_table(store)
    targets = sorted(
        [r for r in rows if r["gap_score"] > 1e-6 and (r["L_board"] - math.floor(r["L_board"])) >= 0.58],
        key=lambda r: -r["gap_score"],
    )[: args.top]

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    start_score = store.summary()["total_score"]
    print(
        f"================ PILLAR 2: EXACT 2B CONSTRUCTOR ({len(targets)} targets, start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    surv_jsonl = SCRATCH / "b2b_surv.jsonl"
    wins_jsonl = SCRATCH / "b2b_wins.jsonl"
    for jf in (surv_jsonl, wins_jsonl):
        if jf.exists():
            jf.unlink()

    total_kept = 0
    with surv_jsonl.open("w", encoding="utf-8") as sf:
        for ti, r in enumerate(targets, 1):
            n = r["n"]
            L_cur = r["L_ours"]
            L_board = r["L_board"]
            max_cnt, gpu_seeds = synthesize_2b_for_n(n, L_board, L_cur, rng, max_seeds=64)
            print(
                f"[{ti:2d}/{len(targets)}] n={n:4d} cur={L_cur:.5f} board={L_board:.5f} | "
                f"max_zero_ov_cnt={max_cnt} (diff={max_cnt - n:+d}) seeds={len(gpu_seeds)}",
                flush=True,
            )
            if gpu_seeds:
                survs = run_gpu_batch(n, gpu_seeds, 2400, 5600, 6, 0.004, "b2b")
                survs = [s for s in survs if s["L_est"] < L_cur + 0.08]
                survs.sort(key=lambda s: s["L_est"])
                kept = survs[:24]
                for s in kept:
                    sf.write(json.dumps(s, separators=(",", ":")) + "\n")
                total_kept += len(kept)
                bstr = f"{kept[0]['L_est']:.6f} ({kept[0]['source']})" if kept else "none"
                print(f"    -> surv(<+0.08)={len(survs)} kept={len(kept)} best={bstr}", flush=True)
            print(format_progress_bar(ti, len(targets), time.time() - t0, total_kept, start_score), flush=True)

    accepted = 0
    if total_kept > 0:
        print(f"\n--- Pillar 2 HiGHS IPM-SLP on {total_kept} GPU survivors ---", flush=True)
        sres = subprocess.run(
            [str(RUST_BIN), "slp-compact-jsonl", "--store", str(DEFAULT_STORE_DIR), "--in-jsonl", str(surv_jsonl), "--out-jsonl", str(wins_jsonl), "--top-k", "24", "--threads", str(args.threads)],
            env=_gpu_env(),
            capture_output=True,
            text=True,
        )
        if sres.stdout.strip():
            print(sres.stdout.strip(), flush=True)
        if sres.stderr.strip():
            print(sres.stderr.strip(), flush=True)
        if wins_jsonl.exists() and wins_jsonl.stat().st_size > 0:
            rep = store.ingest_jsonl(wins_jsonl, workers=16, require_float64_roundtrip=True)
            if rep["invalid"] > 0:
                raise RuntimeError(f"ABORT: Pillar 2 invalid={rep['invalid']}")
            accepted += int(rep["accepted"])
            print(f"[Pillar 2] Dual-route ingest: accepted={rep['accepted']} invalid={rep['invalid']} delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}", flush=True)
            if rep["accepted"] > 0:
                c_jsonl = SCRATCH / "b2b_closure.jsonl"
                if c_jsonl.exists():
                    c_jsonl.unlink()
                subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)], env=_gpu_env())
                if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
                    crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
                    if crep["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Pillar 2 closure invalid={crep['invalid']}")
                    accepted += int(crep["accepted"])
                store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")

    end_score = store.summary()["total_score"]
    print(
        f"\nPILLAR 2 DONE in {_fmt_dur(time.time() - t0)} | total_kept={total_kept} accepted={accepted} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
