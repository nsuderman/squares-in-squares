#!/usr/bin/env python3
"""All-1,000 Diagonal Band Mirroring + Half-Strip Splice Strike.

Combines two verified geometric constructions on `solutions/best/`:
  1. Diagonal Band Mirroring across y=x or x+y=L (both opposite-sign twin and
     same-sign L-merged reflections).
  2. Half-Strip Excision & Splice (1-band orthogonal wall-drop + strip splice,
     e.g. 962 -> 901/842/785 with only 1-3 seam pairs, plus 2-band cross-seam
     interior splice).

Every candidate runs through:
  - Path A: direct raw -> Rust HiGHS IPM-SLP (`slp-compact-jsonl`)
  - Path B: GPU 0 (RTX 5060 Ti) multi-hop seam-melt -> Rust HiGHS IPM-SLP
  - Dual-route official_metric verification (`require_float64_roundtrip=True`)
  - Post-win fresh-basin harvest (`hopper --seconds 25` + `slp-polish`)
  - Cross-n `closure` cascade + `submissions/latest.csv` export.

GPU safety rule: strictly pins CUDA_VISIBLE_DEVICES=0 (RTX 5060 Ti).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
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
    format_progress_bar,
    load_gap_table,
    load_packing_centered,
    run_gpu_batch,
)


def _sat_overlap_stats(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    side: float = 1.0,
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Exact vectorized SAT overlap stats.

    Returns (num_ov_pairs, max_ov, per_square_ov_sum, ov_pair_mask_per_sq).
    """
    m = len(xs)
    per_sum = np.zeros(m, dtype=np.float64)
    in_ov = np.zeros(m, dtype=bool)
    if m < 2:
        return 0, 0.0, per_sum, in_ov
    cs = np.cos(ts)
    sn = np.sin(ts)
    tree = cKDTree(np.column_stack([xs, ys]))
    pairs = tree.query_pairs(r=side * math.sqrt(2.02), output_type="ndarray")
    if len(pairs) == 0:
        return 0, 0.0, per_sum, in_ov
    ii = pairs[:, 0]
    jj = pairs[:, 1]
    dxp = xs[jj] - xs[ii]
    dyp = ys[jj] - ys[ii]
    ci, si = cs[ii], sn[ii]
    cj, sj = cs[jj], sn[jj]
    h = 0.5 * side
    lim = h * (1.0 + np.abs(cj * ci + sj * si) + np.abs(sj * ci - cj * si))
    o0 = lim - np.abs(dxp * ci + dyp * si)
    o1 = lim - np.abs(-dxp * si + dyp * ci)
    o2 = lim - np.abs(dxp * cj + dyp * sj)
    o3 = lim - np.abs(-dxp * sj + dyp * cj)
    ov = np.minimum(np.minimum(o0, o1), np.minimum(o2, o3))
    hit = ov > 1e-7
    if not np.any(hit):
        return 0, 0.0, per_sum, in_ov
    hi_i = ii[hit]
    hi_j = jj[hit]
    hi_ov = ov[hit]
    np.add.at(per_sum, hi_i, hi_ov)
    np.add.at(per_sum, hi_j, hi_ov)
    in_ov[hi_i] = True
    in_ov[hi_j] = True
    return int(hit.sum()), float(hi_ov.max()), per_sum, in_ov


def _seam_cross_coll(x1: np.ndarray, y1: np.ndarray, x2: np.ndarray, y2: np.ndarray, d2_thr: float = 0.85) -> int:
    if len(x1) == 0 or len(x2) == 0:
        return 0
    dx = x2[:, None] - x1[None, :]
    dy = y2[:, None] - y1[None, :]
    return int(((dx * dx + dy * dy) < d2_thr).sum())


def _fast_coll_count(xs: np.ndarray, ys: np.ndarray, d2_thr: float = 0.85) -> int:
    if len(xs) < 2:
        return 0
    tree = cKDTree(np.column_stack([xs, ys]))
    return len(tree.query_pairs(r=math.sqrt(d2_thr), output_type="ndarray"))


def _greedy_drop(
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    n_target: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, float, np.ndarray]:
    xs, ys, ts = xs.copy(), ys.copy(), ts.copy()
    npairs, max_ov, per_sum, in_ov = _sat_overlap_stats(xs, ys, ts)
    if len(xs) > n_target:
        drop = len(xs) - n_target
        order = np.argsort(-per_sum)[:drop]
        keep = np.ones(len(xs), dtype=bool)
        keep[order] = False
        xs, ys, ts = xs[keep], ys[keep], ts[keep]
        npairs, max_ov, per_sum, in_ov = _sat_overlap_stats(xs, ys, ts)
    return xs, ys, ts, npairs, max_ov, in_ov


def _load_norm_packing(store_dir: Path, n: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx, dy, dt, _ = load_packing_centered(store_dir, n)
    a = ((dt + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    rs = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    x0 = dx - float((dx - rs).min())
    y0 = dy - float((dy - rs).min())
    L = float(max((x0 + rs).max(), (y0 + rs).max()))
    return L, x0, y0, a, rs


def _center_to_box(xs: np.ndarray, ys: np.ndarray, ts: np.ndarray, L_box: float) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * L_box
    rs = 0.5 * (np.abs(np.cos(ts)) + np.abs(np.sin(ts)))
    cx = 0.5 * (float((xs - rs).min()) + float((xs + rs).max()))
    cy = 0.5 * (float((ys - rs).min()) + float((ys + rs).max()))
    return xs - cx, ys - cy


def scan_diagonal_mirrors(
    store_dir: Path,
    rows_by_n: dict[int, dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Scan all m in 100..999 for diagonal mirrorings beating cur_L of n_t >= m."""
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    L_cur_map = {n: float(r["L_ours"]) for n, r in rows_by_n.items()}
    t0 = time.time()
    raw_checked = 0
    for m in range(100, 1000):
        if m % 150 == 0 or m == 999:
            print(f"[scan_mirrors] {m}/999 | checked={raw_checked} targets={len(out)} dt={time.time() - t0:.1f}s", flush=True)
        L_m, x, y, a, _ = _load_norm_packing(store_dir, m)
        for diag in (0, 1):
            for side in (0, 1):
                for tol in (-0.12, -0.02, 0.05, 0.14):
                    if diag == 0:
                        keep = (y > x - tol) if side == 0 else (x > y - tol)
                        on_d = np.abs(y - x) <= max(0.0, -tol) if tol < 0 else np.zeros(m, dtype=bool)
                        mk = keep & (~on_d)
                        xm, ym = y[mk], x[mk]
                        seam_b = np.abs(y[mk] - x[mk]) <= 1.6
                    else:
                        keep = (x + y > L_m - tol) if side == 0 else (x + y < L_m + tol)
                        on_d = np.abs(x + y - L_m) <= max(0.0, -tol) if tol < 0 else np.zeros(m, dtype=bool)
                        mk = keep & (~on_d)
                        xm, ym = L_m - y[mk], L_m - x[mk]
                        seam_b = np.abs(x[mk] + y[mk] - L_m) <= 1.6
                    cnt = int(mk.sum()) * 2 + int(on_d.sum())
                    if cnt < m:
                        continue
                    targets = [
                        n_t
                        for n_t in range(max(m, cnt - 4), min(1000, cnt) + 1)
                        if L_m < L_cur_map[n_t] - 0.0002
                    ]
                    if not targets:
                        continue
                    # Seam-band-only cross-half collision check (~200x faster!)
                    if np.any(seam_b):
                        if _seam_cross_coll(x[mk][seam_b], y[mk][seam_b], xm[seam_b], ym[seam_b], 0.72) > 24:
                            continue
                    raw_checked += 1
                    for ang_sgn in (-1.0, 1.0):
                        am = ang_sgn * a[mk]
                        xs = np.concatenate([x[mk], xm, x[on_d]])
                        ys = np.concatenate([y[mk], ym, y[on_d]])
                        ts = np.concatenate([a[mk], am, a[on_d]])
                        for n_t in targets:
                            xd, yd, td, npairs, max_ov, in_ov = _greedy_drop(xs, ys, ts, n_t)
                            if npairs <= 18 and max_ov < 0.70:
                                xc, yc = _center_to_box(xd, yd, td, L_m)
                                out[n_t].append({
                                    "n": n_t,
                                    "L_cand": L_m,
                                    "npairs": npairs,
                                    "max_ov": max_ov,
                                    "source": f"mir{m}_d{diag}s{side}{'p' if ang_sgn > 0 else 'n'}",
                                    "xs": xc,
                                    "ys": yc,
                                    "ts": td,
                                    "in_ov": in_ov,
                                })
    # Deduplicate & keep top 12 diverse per target
    for n_t in list(out.keys()):
        lst = sorted(out[n_t], key=lambda c: (c["L_cand"], c["npairs"], c["max_ov"]))
        kept = []
        seen = set()
        for c in lst:
            key = (c["source"], round(c["L_cand"], 5), c["npairs"])
            if key in seen:
                continue
            seen.add(key)
            kept.append(c)
            if len(kept) >= 12:
                break
        out[n_t] = kept
    print(
        f"[scan_mirrors] checked={raw_checked} targets={len(out)} "
        f"cands={sum(len(v) for v in out.values())} dt={time.time() - t0:.1f}s",
        flush=True,
    )
    return out


def scan_strip_splices(
    store_dir: Path,
    rows_by_n: dict[int, dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Scan Type 2A (1-band orthogonal wall-drop + strip splice) and Type 2B (2-band cross-seam splice)."""
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    L_cur_map = {n: float(r["L_ours"]) for n, r in rows_by_n.items()}
    explicit = {962, 976, 973, 918, 688, 744, 972, 902, 730, 785, 842, 901}
    onboard_2a = sorted(
        {n for n, r in rows_by_n.items() if n >= 300 and float(r["gap_L"]) < 5e-4} - explicit,
        reverse=True,
    )
    donors_2a = sorted(explicit, reverse=True) + onboard_2a[: max(0, 150 - len(explicit))]
    t0 = time.time()
    n_2a = 0
    donor_cache = {dn: _load_norm_packing(store_dir, dn) for dn in donors_2a}

    # Type 2A: orthogonal wall-drop + perpendicular strip splice (seam-band-only collision filter!)
    for di, dn in enumerate(donors_2a, 1):
        if di % 25 == 0 or di == 1 or di == len(donors_2a):
            print(f"[scan_splices 2A] {di}/{len(donors_2a)} | checked={n_2a} targets={len(out)} dt={time.time() - t0:.1f}s", flush=True)
        L_d, x, y, a, r = donor_cache[dn]
        if L_d < 10.0:
            continue
        for dk in range(1, 7):
            L_new = L_d - dk
            if L_new < 10.0 or L_d - 6.0 - dk < 0.0:
                continue
            est_min = max(100, int((L_new - 0.9) ** 2))
            est_max = min(1000, int((L_new + 0.2) ** 2) + 5)
            has_any = any(L_new < L_cur_map[nt] - 0.0003 for nt in range(est_min, est_max + 1))
            if not has_any:
                continue
            cuts = np.linspace(3.0, L_d - 3.0 - dk, 25)
            for mode in (0, 1, 2, 3):
                if mode == 0:  # drop right, splice horizontal
                    base_m = (x + r <= L_new + 0.015)
                    xb0, yb0, ab0 = x[base_m], y[base_m], a[base_m]
                    for c in cuts:
                        lo = yb0 <= c
                        hi = yb0 >= c + dk
                        cnt = int(lo.sum() + hi.sum())
                        targets = [nt for nt in range(max(100, cnt - 3), min(1000, cnt) + 1) if L_new < L_cur_map[nt] - 0.0003]
                        if not targets:
                            continue
                        lo_s = lo & (yb0 >= c - 1.6)
                        hi_s = hi & (yb0 <= c + dk + 1.6)
                        if _seam_cross_coll(xb0[lo_s], yb0[lo_s], xb0[hi_s], yb0[hi_s] - dk, 0.85) > 16:
                            continue
                        xs = np.concatenate([xb0[lo], xb0[hi]])
                        ys = np.concatenate([yb0[lo], yb0[hi] - dk])
                        ts = np.concatenate([ab0[lo], ab0[hi]])
                        n_2a += 1
                        _record_splice(out, targets, xs, ys, ts, L_new, f"sp2a_{dn}d{dk}m0", hi_mask=np.arange(len(xs)) >= int(lo.sum()), axis=0)
                elif mode == 1:  # drop left, splice horizontal
                    base_m = (x - r >= dk - 0.015)
                    xb0, yb0, ab0 = x[base_m] - dk, y[base_m], a[base_m]
                    for c in cuts:
                        lo = yb0 <= c
                        hi = yb0 >= c + dk
                        cnt = int(lo.sum() + hi.sum())
                        targets = [nt for nt in range(max(100, cnt - 3), min(1000, cnt) + 1) if L_new < L_cur_map[nt] - 0.0003]
                        if not targets:
                            continue
                        lo_s = lo & (yb0 >= c - 1.6)
                        hi_s = hi & (yb0 <= c + dk + 1.6)
                        if _seam_cross_coll(xb0[lo_s], yb0[lo_s], xb0[hi_s], yb0[hi_s] - dk, 0.85) > 16:
                            continue
                        xs = np.concatenate([xb0[lo], xb0[hi]])
                        ys = np.concatenate([yb0[lo], yb0[hi] - dk])
                        ts = np.concatenate([ab0[lo], ab0[hi]])
                        n_2a += 1
                        _record_splice(out, targets, xs, ys, ts, L_new, f"sp2a_{dn}d{dk}m1", hi_mask=np.arange(len(xs)) >= int(lo.sum()), axis=0)
                elif mode == 2:  # drop top, splice vertical
                    base_m = (y + r <= L_new + 0.015)
                    xb0, yb0, ab0 = x[base_m], y[base_m], a[base_m]
                    for c in cuts:
                        lo = xb0 <= c
                        hi = xb0 >= c + dk
                        cnt = int(lo.sum() + hi.sum())
                        targets = [nt for nt in range(max(100, cnt - 3), min(1000, cnt) + 1) if L_new < L_cur_map[nt] - 0.0003]
                        if not targets:
                            continue
                        lo_s = lo & (xb0 >= c - 1.6)
                        hi_s = hi & (xb0 <= c + dk + 1.6)
                        if _seam_cross_coll(xb0[lo_s], yb0[lo_s], xb0[hi_s] - dk, yb0[hi_s], 0.85) > 16:
                            continue
                        xs = np.concatenate([xb0[lo], xb0[hi] - dk])
                        ys = np.concatenate([yb0[lo], yb0[hi]])
                        ts = np.concatenate([ab0[lo], ab0[hi]])
                        n_2a += 1
                        _record_splice(out, targets, xs, ys, ts, L_new, f"sp2a_{dn}d{dk}m2", hi_mask=np.arange(len(xs)) >= int(lo.sum()), axis=1)
                else:  # drop bottom, splice vertical
                    base_m = (y - r >= dk - 0.015)
                    xb0, yb0, ab0 = x[base_m], y[base_m] - dk, a[base_m]
                    for c in cuts:
                        lo = xb0 <= c
                        hi = xb0 >= c + dk
                        cnt = int(lo.sum() + hi.sum())
                        targets = [nt for nt in range(max(100, cnt - 3), min(1000, cnt) + 1) if L_new < L_cur_map[nt] - 0.0003]
                        if not targets:
                            continue
                        lo_s = lo & (xb0 >= c - 1.6)
                        hi_s = hi & (xb0 <= c + dk + 1.6)
                        if _seam_cross_coll(xb0[lo_s], yb0[lo_s], xb0[hi_s] - dk, yb0[hi_s], 0.85) > 16:
                            continue
                        xs = np.concatenate([xb0[lo], xb0[hi] - dk])
                        ys = np.concatenate([yb0[lo], yb0[hi]])
                        ts = np.concatenate([ab0[lo], ab0[hi]])
                        n_2a += 1
                        _record_splice(out, targets, xs, ys, ts, L_new, f"sp2a_{dn}d{dk}m3", hi_mask=np.arange(len(xs)) >= int(lo.sum()), axis=1)

    # Type 2B: 2-band cross-seam interior splice on top 40 large on-board donors
    donors_2b = sorted(
        {n for n, r in rows_by_n.items() if (n >= 500 and float(r["gap_L"]) < 2e-4)} | {976, 973, 918, 688, 744, 972},
        reverse=True,
    )
    scored_2b = []
    for dn in donors_2b:
        if dn not in donor_cache:
            donor_cache[dn] = _load_norm_packing(store_dir, dn)
        L_d, x, y, a, _ = donor_cache[dn]
        ntilt = int((np.abs(a) > 0.08).sum())
        if ntilt >= 100:
            scored_2b.append((dn in {976, 973, 918, 688, 744, 972}, ntilt, dn))
    scored_2b.sort(reverse=True)
    n_2b = 0
    top_2b = scored_2b[:40]
    for di, (_, _, dn) in enumerate(top_2b, 1):
        if di % 10 == 0 or di == 1 or di == len(top_2b):
            print(f"[scan_splices 2B] {di}/{len(top_2b)} | checked={n_2b} targets={len(out)} dt={time.time() - t0:.1f}s", flush=True)
        L_d, x, y, a, _ = donor_cache[dn]
        for dk in range(1, 5):
            L_new = L_d - dk
            if L_d - 8.0 - dk <= 0.0:
                continue
            grid_c = np.linspace(4.0, L_d - 4.0 - dk, 9)
            for xc in grid_c:
                keep_x = (x <= xc) | (x >= xc + dk)
                if not np.any(keep_x):
                    continue
                for yc in grid_c:
                    keep = keep_x & ((y <= yc) | (y >= yc + dk))
                    cnt = int(keep.sum())
                    targets = [nt for nt in range(max(100, cnt - 3), min(1000, cnt) + 1) if L_new < L_cur_map[nt] - 0.0005]
                    if not targets:
                        continue
                    xs = x[keep].copy()
                    ys = y[keep].copy()
                    ts = a[keep].copy()
                    xs[xs >= xc + dk] -= dk
                    ys[ys >= yc + dk] -= dk
                    seam_m = (np.abs(xs - xc) <= 1.6) | (np.abs(ys - yc) <= 1.6)
                    if _fast_coll_count(xs[seam_m], ys[seam_m], 0.85) > 20:
                        continue
                    n_2b += 1
                    for nt in targets:
                        xd, yd, td, npairs, max_ov, in_ov = _greedy_drop(xs, ys, ts, nt)
                        if npairs <= 18 and max_ov < 0.75:
                            xcc, ycc = _center_to_box(xd, yd, td, L_new)
                            out[nt].append({
                                "n": nt,
                                "L_cand": L_new,
                                "npairs": npairs,
                                "max_ov": max_ov,
                                "source": f"sp2b_{dn}d{dk}",
                                "xs": xcc,
                                "ys": ycc,
                                "ts": td,
                                "in_ov": in_ov,
                            })

    # Deduplicate & keep top 12 diverse per target
    for n_t in list(out.keys()):
        lst = sorted(out[n_t], key=lambda c: (c["L_cand"], c["npairs"], c["max_ov"]))
        kept = []
        seen = set()
        for c in lst:
            key = (c["source"], round(c["L_cand"], 5), c["npairs"])
            if key in seen:
                continue
            seen.add(key)
            kept.append(c)
            if len(kept) >= 12:
                break
        out[n_t] = kept
    print(
        f"[scan_splices] checked_2a={n_2a} checked_2b={n_2b} targets={len(out)} "
        f"cands={sum(len(v) for v in out.values())} dt={time.time() - t0:.1f}s",
        flush=True,
    )
    return out


def _record_splice(
    out: dict[int, list[dict[str, Any]]],
    targets: list[int],
    xs: np.ndarray,
    ys: np.ndarray,
    ts: np.ndarray,
    L_new: float,
    tag: str,
    hi_mask: np.ndarray,
    axis: int,
) -> None:
    for nt in targets:
        xd, yd, td, npairs, max_ov, in_ov = _greedy_drop(xs, ys, ts, nt)
        if npairs <= 18 and max_ov < 0.70:
            xc, yc = _center_to_box(xd, yd, td, L_new)
            out[nt].append({
                "n": nt,
                "L_cand": L_new,
                "npairs": npairs,
                "max_ov": max_ov,
                "source": tag,
                "xs": xc,
                "ys": yc,
                "ts": td,
                "in_ov": in_ov,
            })
        # Emit small lateral phase-shift variants on tilted squares above seam when overlaps remain
        if npairs > 0:
            for sh in (-0.2, 0.2):
                xp, yp = xs.copy(), ys.copy()
                shift_m = hi_mask & (np.abs(ts) > 0.05)
                if not np.any(shift_m):
                    continue
                if axis == 0:
                    xp[shift_m] += sh
                else:
                    yp[shift_m] += sh
                xd2, yd2, td2, np2, mo2, io2 = _greedy_drop(xp, yp, ts, nt)
                if np2 < npairs and np2 <= 18 and mo2 < 0.70:
                    xc2, yc2 = _center_to_box(xd2, yd2, td2, L_new)
                    out[nt].append({
                        "n": nt,
                        "L_cand": L_new,
                        "npairs": np2,
                        "max_ov": mo2,
                        "source": f"{tag}_sh",
                        "xs": xc2,
                        "ys": yc2,
                        "ts": td2,
                        "in_ov": io2,
                    })


def _to_jsonl_rec(n: int, L_est: float, source: str, xs: np.ndarray, ys: np.ndarray, ts: np.ndarray) -> dict[str, Any]:
    return {
        "n": n,
        "L_est": float(L_est),
        "source": source,
        "squares": [
            {"square_id": i, "x": f"{float(xs[i]):.12f}", "y": f"{float(ys[i]):.12f}", "angle": f"{float(ts[i]):.12f}"}
            for i in range(n)
        ],
    }


def _expand_gpu_seeds(
    n: int,
    L_board: float,
    cands: list[dict[str, Any]],
    rng: np.random.Generator,
) -> list:
    L_min = max(math.sqrt(n), L_board - 0.005)
    seeds = []
    for c in cands[:24]:
        xs, ys, ts = c["xs"], c["ys"], c["ts"]
        Lc = float(c["L_cand"])
        in_ov = c["in_ov"]
        tag = c["source"]
        pin_0 = np.zeros(n, dtype=np.float32)

        # Near-seam mask: within distance 2.5 of any overlapping square
        if np.any(in_ov):
            ov_x, ov_y = xs[in_ov], ys[in_ov]
            dx = xs[:, None] - ov_x[None, :]
            dy = ys[:, None] - ov_y[None, :]
            near = (np.min(dx * dx + dy * dy, axis=1) <= 2.5 * 2.5)
        else:
            near = np.zeros(n, dtype=bool)
        near_cnt = int(near.sum())

        # 1. unpinned_tight
        seeds.append((Lc + 0.006, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pin_0, f"{tag}_ut"))
        # 2. unpinned_room
        seeds.append((Lc + 0.025, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pin_0, f"{tag}_ur"))
        # 3. seam_pinned
        pin_s = np.where(~near, 1.2, 0.0).astype(np.float32)
        seeds.append((Lc + 0.010, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pin_s, f"{tag}_sp"))
        # 4 & 5. seam_jitter1 & seam_jitter2
        for ji in (1, 2):
            xj, yj, tj = xs.copy(), ys.copy(), ts.copy()
            if near_cnt > 0:
                xj[near] += rng.uniform(-0.05, 0.05, near_cnt)
                yj[near] += rng.uniform(-0.05, 0.05, near_cnt)
                tj[near] += rng.uniform(-0.08, 0.08, near_cnt)
            seeds.append((Lc + 0.020, L_min, xj.astype(np.float32), yj.astype(np.float32), tj.astype(np.float32), pin_0, f"{tag}_sj{ji}"))
        # 6. slight_exp
        seeds.append((Lc + 0.045, L_min, (xs * 1.001).astype(np.float32), (ys * 1.001).astype(np.float32), ts.astype(np.float32), pin_0, f"{tag}_ex"))
    return seeds


def _run_slp_and_ingest(
    label: str,
    store: BestStore,
    in_jsonl: Path,
    wins_jsonl: Path,
    top_k: int,
    threads: int,
    rnd: int,
) -> tuple[list[int], int, float]:
    if not in_jsonl.exists() or in_jsonl.stat().st_size == 0:
        return [], 0, 0.0
    if wins_jsonl.exists():
        wins_jsonl.unlink()
    print(f"\n--- [{label}] HiGHS IPM-SLP (top_k={top_k}, threads={threads}) ---", flush=True)
    sres = subprocess.run(
        [
            str(RUST_BIN),
            "slp-compact-jsonl",
            "--store",
            str(DEFAULT_STORE_DIR),
            "--in-jsonl",
            str(in_jsonl),
            "--out-jsonl",
            str(wins_jsonl),
            "--top-k",
            str(top_k),
            "--threads",
            str(threads),
        ],
        env=_gpu_env(),
        capture_output=True,
        text=True,
    )
    if sres.stdout.strip():
        print(sres.stdout.strip(), flush=True)
    if sres.stderr.strip():
        print(sres.stderr.strip(), flush=True)
    if not wins_jsonl.exists() or wins_jsonl.stat().st_size == 0:
        return [], 0, 0.0

    won_ns: list[int] = []
    with wins_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                won_ns.append(int(json.loads(line)["n"]))
    rep = store.ingest_jsonl(wins_jsonl, workers=16, require_float64_roundtrip=True)
    acc = int(rep["accepted"])
    dscore = float(rep["delta_score"])
    print(
        f"[{label}] Dual-route ingest: accepted={acc} invalid={rep['invalid']} "
        f"delta_score={dscore:+.3e} total={rep['total_score']:.10f}",
        flush=True,
    )
    if rep["invalid"] > 0:
        raise RuntimeError(f"ABORT: [{label}] invalid={rep['invalid']} during dual-route ingest!")
    if acc > 0:
        c_jsonl = SCRATCH / f"ms_clos_{label}_r{rnd}.jsonl"
        if c_jsonl.exists():
            c_jsonl.unlink()
        subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)], env=_gpu_env())
        if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
            crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
            acc += int(crep["accepted"])
            dscore += float(crep["delta_score"])
            print(
                f"[{label}] Closure cascade: accepted={crep['accepted']} invalid={crep['invalid']} "
                f"delta_score={crep['delta_score']:+.3e} total={crep['total_score']:.10f}",
                flush=True,
            )
            if crep["invalid"] > 0:
                raise RuntimeError(f"ABORT: [{label}] closure invalid={crep['invalid']}!")
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
    return sorted(set(won_ns)), acc, dscore


def _harvest_wins(store: BestStore, won_ns: list[int], threads: int, rnd: int) -> tuple[int, float]:
    if not won_ns:
        return 0, 0.0
    print(f"\n--- Post-win fresh-basin harvest on {won_ns} ---", flush=True)
    h_jsonl = SCRATCH / f"ms_harvest_r{rnd}.jsonl"
    if h_jsonl.exists():
        h_jsonl.unlink()
    for n in won_ns:
        r = subprocess.run(
            [str(RUST_BIN), "hopper", "--store", str(DEFAULT_STORE_DIR), "--n", str(n), "--seconds", "25", "--out-jsonl", str(h_jsonl), "--threads", str(threads)],
            env=_gpu_env(),
            capture_output=True,
            text=True,
        )
        if r.stdout.strip():
            print("  " + r.stdout.strip(), flush=True)
    p_jsonl = SCRATCH / f"ms_harvest_pol_r{rnd}.jsonl"
    if p_jsonl.exists():
        p_jsonl.unlink()
    subprocess.run(
        [str(RUST_BIN), "slp-polish", "--store", str(DEFAULT_STORE_DIR), "--ns", ",".join(map(str, won_ns)), "--out-jsonl", str(p_jsonl), "--threads", str(threads)],
        env=_gpu_env(),
    )
    acc = 0
    dsc = 0.0
    for jf in (h_jsonl, p_jsonl):
        if jf.exists() and jf.stat().st_size > 0:
            rep = store.ingest_jsonl(jf, workers=16, require_float64_roundtrip=True)
            if rep["invalid"] > 0:
                raise RuntimeError(f"ABORT: harvest invalid={rep['invalid']}!")
            acc += int(rep["accepted"])
            dsc += float(rep["delta_score"])
            print(f"  [harvest] {jf.name}: accepted={rep['accepted']} invalid={rep['invalid']} delta={rep['delta_score']:+.3e}", flush=True)
    if acc > 0:
        c_jsonl = SCRATCH / f"ms_harvest_clos_r{rnd}.jsonl"
        if c_jsonl.exists():
            c_jsonl.unlink()
        subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)], env=_gpu_env())
        if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
            crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
            if crep["invalid"] > 0:
                raise RuntimeError(f"ABORT: harvest closure invalid={crep['invalid']}!")
            acc += int(crep["accepted"])
            dsc += float(crep["delta_score"])
            print(f"  [harvest closure] accepted={crep['accepted']} delta={crep['delta_score']:+.3e}", flush=True)
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
    return acc, dsc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-targets", type=int, default=60)
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    for rnd in range(1, args.rounds + 1):
        t_rnd = time.time()
        rng = np.random.default_rng(args.seed + rnd * 3037)
        rows = load_gap_table(store)
        rows_by_n = {r["n"]: r for r in rows}
        start_score = store.summary()["total_score"]
        print(
            f"\n================ MIRROR+SPLICE ROUND {rnd}/{args.rounds} (score={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
            flush=True,
        )

        mirrors = scan_diagonal_mirrors(DEFAULT_STORE_DIR, rows_by_n)
        splices = scan_strip_splices(DEFAULT_STORE_DIR, rows_by_n)

        merged: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for d in (mirrors, splices):
            for nt, lst in d.items():
                merged[nt].extend(lst)

        # Rank targets by potential score gain (L_cur - best_L_cand) / sqrt(n)
        ranked = []
        for nt, lst in merged.items():
            lst.sort(key=lambda c: (c["L_cand"], c["npairs"], c["max_ov"]))
            Lc = rows_by_n[nt]["L_ours"]
            pot = (Lc - lst[0]["L_cand"]) / math.sqrt(nt)
            if pot > 0.0:
                ranked.append((pot, nt, lst))
        ranked.sort(reverse=True)
        chosen = ranked[: args.max_targets]
        print(f"Total candidate targets: {len(ranked)} | Running top {len(chosen)}", flush=True)
        for pot, nt, lst in chosen[:15]:
            r = rows_by_n[nt]
            print(
                f"  n={nt:4d} cur={r['L_ours']:.5f} board={r['L_board']:.5f} -> "
                f"best_L={lst[0]['L_cand']:.5f} (pot={pot:.5f}, ov={lst[0]['npairs']}, src={lst[0]['source']}, tot={len(lst)})",
                flush=True,
            )

        raw_jsonl = SCRATCH / f"ms_raw_r{rnd}.jsonl"
        gpu_jsonl = SCRATCH / f"ms_gpu_r{rnd}.jsonl"
        for p in (raw_jsonl, gpu_jsonl):
            if p.exists():
                p.unlink()

        total_raw = 0
        total_gpu = 0
        with raw_jsonl.open("w", encoding="utf-8") as rf, gpu_jsonl.open("w", encoding="utf-8") as gf:
            for ti, (pot, nt, lst) in enumerate(chosen, 1):
                r = rows_by_n[nt]
                L_cur = r["L_ours"]
                L_board = r["L_board"]
                # Path A: top 8 lowest-overlap raw candidates
                raw_pick = sorted(lst, key=lambda c: (c["npairs"], c["L_cand"], c["max_ov"]))[:8]
                for c in raw_pick:
                    rf.write(json.dumps(_to_jsonl_rec(nt, c["L_cand"], c["source"], c["xs"], c["ys"], c["ts"]), separators=(",", ":")) + "\n")
                total_raw += len(raw_pick)

                # Path B: GPU 0 multi-hop seam melt
                seeds = _expand_gpu_seeds(nt, L_board, lst, rng)
                survs = run_gpu_batch(nt, seeds, 2000, 4500, args.hops, 0.005, f"ms{rnd}")
                survs = [s for s in survs if s["L_est"] < L_cur + 0.035]
                survs.sort(key=lambda s: s["L_est"])
                kept = survs[:32]
                for s in kept:
                    gf.write(json.dumps(s, separators=(",", ":")) + "\n")
                total_gpu += len(kept)
                if kept or ti <= 15 or ti % 10 == 0:
                    bstr = f"{kept[0]['L_est']:.6f} ({kept[0]['source']})" if kept else "none"
                    print(f"  [{ti:3d}/{len(chosen)}] n={nt:4d} cur={L_cur:.5f} seeds={len(seeds)} surv(<+0.035)={len(survs)} best={bstr}", flush=True)
                    print(format_progress_bar(ti, len(chosen), time.time() - t_rnd, total_gpu, start_score), flush=True)

        wA_ns, accA, dA = _run_slp_and_ingest("MS_PathA_raw", store, raw_jsonl, SCRATCH / f"ms_wins_raw_r{rnd}.jsonl", 10, args.threads, rnd)
        wB_ns, accB, dB = _run_slp_and_ingest("MS_PathB_gpu", store, gpu_jsonl, SCRATCH / f"ms_wins_gpu_r{rnd}.jsonl", 24, args.threads, rnd)
        all_won = sorted(set(wA_ns + wB_ns))
        accH, dH = _harvest_wins(store, all_won, args.threads, rnd)
        end_score = store.summary()["total_score"]
        print(
            f"\nMIRROR+SPLICE ROUND {rnd} DONE in {_fmt_dur(time.time() - t_rnd)} | "
            f"raw={total_raw} gpu_kept={total_gpu} | wins={accA + accB + accH} (A={accA}, B={accB}, harvest={accH}) | "
            f"delta={dA + dB + dH:+.3e} | score={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
