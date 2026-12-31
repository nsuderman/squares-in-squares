#!/usr/bin/env python3
"""RTX 5060 Ti (GPU 0 ONLY) + Rust HiGHS-SLP Top-50 campaign orchestrator (v2).

Two-batch pipeline per puzzle:
  Batch A (Structural Transplants + Seam-Melt Crystals, num_hops=1, s1=2400, s2=5600):
    - Gen 3A: Exact ON-BOARD Donor Interior-Slice Shrink (preserves proven staircases!)
    - Gen 3B: Exact ON-BOARD Donor L-Border Grow + +/-dr Adjust (zero-overlap border grow!)
    - Gen 1/2: Seam-Melting Twin-Boundary 2B / Oblique 1B Crystals
  Batch B (Chained Multi-Hop Basin-Hopping, num_hops=6, s1=800, s2=2000):
    - Current best perturbed copies (wide cluster, band-angle tilt, shear, shake)
    - (n+1) -> n near-band delete-one removals (skips pure integer grids)
    - Tightest Batch-A transplant survivors

Streams survivors into Rust HiGHS SLP (`slp-compact-jsonl`), verifies strictly via dual-route
official_metric.py, cascades `closure` (L-border / peel / mono-del), and exports latest.csv!
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from squares.store import BestStore, DEFAULT_STORE_DIR, PROJECT_ROOT

GPU_BIN = PROJECT_ROOT / "cuda" / "gpu_pack"
RUST_BIN = PROJECT_ROOT / "rust" / "target" / "release" / "squares-solver"
SCRATCH = PROJECT_ROOT / "scratch"
GAP_CSV = SCRATCH / "gap_table.csv"


def _gpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"/usr/local/cuda-13.1/bin:{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:{env.get('PATH', '')}"
    return env


def load_gap_table(store: BestStore) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with GAP_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            meta = store.get_meta(n)
            l_ours = float(meta["L_str"]) if meta else float(r["L_ours"])
            l_board = float(r["L_board"])
            gap_l = l_ours - l_board
            gap_sc = gap_l / math.sqrt(n)
            rows.append(
                {
                    "n": n,
                    "k": int(r["k"]),
                    "rem": int(r["rem"]),
                    "L_ours": l_ours,
                    "L_board": l_board,
                    "gap_L": gap_l,
                    "gap_score": gap_sc,
                    "frac_L": l_ours - math.floor(l_ours),
                }
            )
    return rows


def load_packing_centered(store_dir: Path, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rec = json.loads((store_dir / f"n_{n:04d}.json").read_text(encoding="utf-8"))
    L = float(rec["L_str"])
    xs = np.array([float(s["x"]) for s in rec["squares"]], dtype=np.float64)
    ys = np.array([float(s["y"]) for s in rec["squares"]], dtype=np.float64)
    ts = np.array([float(s["angle"]) for s in rec["squares"]], dtype=np.float64)
    rs = 0.5 * (np.abs(np.cos(ts)) + np.abs(np.sin(ts)))
    cx = 0.5 * ((xs - rs).min() + (xs + rs).max())
    cy = 0.5 * ((ys - rs).min() + (ys + rs).max())
    xs -= cx
    ys -= cy
    return xs, ys, ts, L


def _pair_min_dist_to_set(ux: np.ndarray, uy: np.ndarray, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
    if len(tx) == 0:
        return np.full(len(ux), 10.0, dtype=np.float64)
    out = np.full(len(ux), 1e9, dtype=np.float64)
    for s in range(0, len(ux), 256):
        dx = ux[s : s + 256, None] - tx[None, :]
        dy = uy[s : s + 256, None] - ty[None, :]
        d2 = dx * dx + dy * dy
        out[s : s + 256] = np.sqrt(d2.min(axis=1))
    return out


def _insert_voids(xs: np.ndarray, ys: np.ndarray, ts: np.ndarray, L: float, need: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half = 0.5 * L
    lo, hi = -half + 0.52, half - 0.52
    g = np.linspace(lo, hi, max(8, int((hi - lo) / 0.55)))
    GX, GY = np.meshgrid(g, g)
    gx, gy = GX.ravel(), GY.ravel()
    md = _pair_min_dist_to_set(gx, gy, xs, ys)
    order = np.argsort(-md)
    add_x, add_y, add_t = [], [], []
    dom_a = float(np.median(ts[np.abs(ts) > 0.05])) if np.any(np.abs(ts) > 0.05) else 0.0
    for idx in order:
        px, py = float(gx[idx]), float(gy[idx])
        if any((px - ax) ** 2 + (py - ay) ** 2 < 0.72 for ax, ay in zip(add_x, add_y)):
            continue
        add_x.append(px)
        add_y.append(py)
        add_t.append(0.0 if rng.random() < 0.65 else dom_a)
        if len(add_x) >= need:
            break
    while len(add_x) < need:
        add_x.append(float(rng.uniform(lo, hi)))
        add_y.append(float(rng.uniform(lo, hi)))
        add_t.append(0.0)
    return (
        np.concatenate([xs, np.array(add_x)]),
        np.concatenate([ys, np.array(add_y)]),
        np.concatenate([ts, np.array(add_t)]),
    )


def gen_donor_interior_slices(
    store_dir: Path,
    n: int,
    L_cur: float,
    L_board: float,
    donors_larger: list[int],
    rng: np.random.Generator,
    max_out: int = 128,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    """Gen 3A: Slice dk vertical + dk horizontal units out of a larger ON-BOARD donor,
    preserving 95% of its proven crystal + upright staircases!"""
    out = []
    k = math.isqrt(n)
    L_min = max(math.sqrt(n), L_board - 0.005)
    for dn in donors_larger:
        if len(out) >= max_out:
            break
        kd = math.isqrt(dn)
        dk = kd - k
        if dk < 1 or dk > 5:
            continue
        dx, dy, dt, dL = load_packing_centered(store_dir, dn)
        half_d = 0.5 * dL
        L_est = dL - dk
        n_cuts = max(4, min(20, max_out // max(1, len(donors_larger))))
        for ci in range(n_cuts):
            if len(out) >= max_out:
                break
            x_cut = float(rng.uniform(-0.36 * dL, 0.36 * dL - dk))
            y_cut = float(rng.uniform(-0.36 * dL, 0.36 * dL - dk))
            in_x = (dx >= x_cut) & (dx <= x_cut + dk)
            in_y = (dy >= y_cut) & (dy <= y_cut + dk)
            keep = ~(in_x | in_y)
            xs = dx[keep].copy()
            ys = dy[keep].copy()
            ts = dt[keep].copy()
            xs[xs > x_cut + dk] -= dk
            ys[ys > y_cut + dk] -= dk
            # Re-center
            xs += 0.5 * dk
            ys += 0.5 * dk
            if len(xs) > n:
                # Drop squares closest to the cut seam (least disruption to far-away crystals)
                d_seam = np.minimum(np.abs(xs - (x_cut + 0.5 * dk)), np.abs(ys - (y_cut + 0.5 * dk)))
                drop_order = np.argsort(d_seam)[: len(xs) - n]
                km = np.ones(len(xs), dtype=bool)
                km[drop_order] = False
                xs, ys, ts = xs[km], ys[km], ts[km]
            elif len(xs) < n:
                if n - len(xs) > 28:
                    continue
                xs, ys, ts = _insert_voids(xs, ys, ts, L_est + 0.04, n - len(xs), rng)
            if len(xs) != n:
                continue
            d_seam = np.minimum(np.abs(xs - (x_cut + 0.5 * dk)), np.abs(ys - (y_cut + 0.5 * dk)))
            pins = np.where(d_seam > 2.2, 2.0, 0.0)
            L_init = max(L_est + 0.02, min(L_cur + 0.04, L_est + 0.06))
            out.append((L_init, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pins.astype(np.float32), f"dslice_{dn}"))
    return out


def gen_donor_l_grow(
    store_dir: Path,
    n: int,
    L_cur: float,
    L_board: float,
    donors_smaller: list[int],
    rng: np.random.Generator,
    max_out: int = 96,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    """Gen 3B: Grow a smaller ON-BOARD donor by dk clean upright L-borders + +/-dr adjust!"""
    out = []
    k = math.isqrt(n)
    L_min = max(math.sqrt(n), L_board - 0.005)
    for dn in donors_smaller:
        if len(out) >= max_out:
            break
        kd = math.isqrt(dn)
        dk = k - kd
        if dk < 1 or dk > 5:
            continue
        dx, dy, dt, dL = load_packing_centered(store_dir, dn)
        # Shift inner packing to [0, dL]^2 and append dk clean upright L-borders
        xs_l = dx + 0.5 * dL
        ys_l = dy + 0.5 * dL
        ts_l = dt.copy()
        cur_k = int(math.floor(dL))
        cur_L = dL
        bx, by, bt = [xs_l], [ys_l], [ts_l]
        for step_b in range(dk):
            pos = cur_L + 0.5 + 1e-4
            r_col_x = np.full(cur_k, pos)
            r_col_y = np.arange(cur_k, dtype=np.float64) + 0.5
            t_row_x = np.arange(cur_k, dtype=np.float64) + 0.5
            t_row_y = np.full(cur_k, pos)
            bx.extend([r_col_x, t_row_x, np.array([pos])])
            by.extend([r_col_y, t_row_y, np.array([pos])])
            bt.extend([np.zeros(cur_k), np.zeros(cur_k), np.zeros(1)])
            cur_k += 1
            cur_L += 1.0 + 2e-4
        xs0 = np.concatenate(bx) - 0.5 * cur_L
        ys0 = np.concatenate(by) - 0.5 * cur_L
        ts0 = np.concatenate(bt)
        diff = n - len(xs0)
        if abs(diff) > 16:
            continue
        n_vars = 1 if diff == 0 else min(16, max(4, max_out // max(1, len(donors_smaller))))
        tilted_idx = np.where(np.abs(ts0) > 0.05)[0]
        for _ in range(n_vars):
            if len(out) >= max_out:
                break
            xs, ys, ts = xs0.copy(), ys0.copy(), ts0.copy()
            if diff < 0:
                pool = tilted_idx if len(tilted_idx) >= -diff else np.arange(len(xs))
                rm = rng.choice(pool, size=-diff, replace=False)
                km = np.ones(len(xs), dtype=bool)
                km[rm] = False
                xs, ys, ts = xs[km], ys[km], ts[km]
                L_init = cur_L + 0.006
            elif diff > 0:
                xs, ys, ts = _insert_voids(xs, ys, ts, cur_L + 0.04, diff, rng)
                L_init = cur_L + 0.05
            else:
                L_init = cur_L + 0.003
            pins = np.where(np.abs(ts) < 0.01, 1.5, 0.0)
            out.append((L_init, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pins.astype(np.float32), f"dgrow_{dn}"))
    return out


def gen_corridor_tilted(L: float, theta: float, alpha: float, c_lo: float, c_hi: float, u_ph: float, v_ph: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half = 0.5 * L
    st, ct = math.sin(theta), math.cos(theta)
    rb = 0.5 * (abs(ct) + abs(st))
    diag = int(math.ceil(L * 1.45)) + 2
    js = np.arange(-diag, diag + 1, dtype=np.float64) + v_ph
    is_ = np.arange(-diag, diag + 1, dtype=np.float64) + u_ph
    UU, VV = np.meshgrid(is_, js)
    XX = UU * ct - VV * st
    YY = UU * st + VV * ct
    phi = (XX + half) + alpha * (YY + half)
    m = (XX >= -half + rb - 0.02) & (XX <= half - rb + 0.02) & (YY >= -half + rb - 0.02) & (YY <= half - rb + 0.02) & (phi >= c_lo) & (phi <= c_hi)
    xs = XX[m]
    ys = YY[m]
    return xs, ys, np.full(len(xs), theta, dtype=np.float64)


def fill_exact_n_seam(n: int, L: float, tx: np.ndarray, ty: np.ndarray, tt: np.ndarray, pin_strength: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    half = 0.5 * L
    k = int(math.floor(L))
    rt = 0.5 * (np.abs(np.cos(tt)) + np.abs(np.sin(tt)))
    mask = (tx - rt >= -half - 0.05) & (tx + rt <= half + 0.05) & (ty - rt >= -half - 0.05) & (ty + rt <= half + 0.05)
    tx, ty, tt = tx[mask], ty[mask], tt[mask]
    if len(tx) == 0 or len(tx) > n - 4:
        return None
    need = n - len(tx)
    f = max(0.0, L - k)
    u_xs, u_ys = [], []
    for r in range(k + 1):
        yc = -half + 0.5 + r + (f if r >= k // 2 else 0.0)
        if yc + 0.5 > half + 0.02:
            yc = half - 0.5 - (k - r)
            if yc - 0.5 < -half - 0.02:
                continue
        for c in range(k + 1):
            xc = -half + 0.5 + c + (f if c >= k // 2 else 0.0)
            if xc + 0.5 > half + 0.02:
                xc = half - 0.5 - (k - c)
                if xc - 0.5 < -half - 0.02:
                    continue
            u_xs.append(xc)
            u_ys.append(yc)
    ux, uy = np.array(u_xs), np.array(u_ys)
    if len(ux) < need:
        return None
    keep = np.ones(len(ux), dtype=bool)
    for i in range(len(ux)):
        if not keep[i]:
            continue
        dup = ((ux[i + 1 :] - ux[i]) ** 2 + (uy[i + 1 :] - uy[i]) ** 2) < 0.25
        if np.any(dup):
            keep[i + 1 :][dup] = False
    ux, uy = ux[keep], uy[keep]
    if len(ux) < need:
        return None
    md = _pair_min_dist_to_set(ux, uy, tx, ty)
    order = np.argsort(-md)[:need]
    ux_s, uy_s, md_s = ux[order], uy[order], md[order]
    t_dist = _pair_min_dist_to_set(tx, ty, ux_s, uy_s)
    pins = np.concatenate([np.where(t_dist > 1.35, pin_strength, 0.0), np.where(md_s > 1.35, pin_strength, 0.0)])
    return (
        np.concatenate([tx, ux_s]).astype(np.float32),
        np.concatenate([ty, uy_s]).astype(np.float32),
        np.concatenate([tt, np.zeros(need)]).astype(np.float32),
        pins.astype(np.float32),
    )


def load_donor_bank(
    store_dir: Path,
    rows: list[dict[str, Any]],
) -> list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load all on-board donors (gap_L < 2e-4, n >= 150) normalized to [0, L]^2."""
    bank = []
    for r in rows:
        if r["gap_L"] < 2e-4 and r["n"] >= 150:
            dn = r["n"]
            dx, dy, dt, dL = load_packing_centered(store_dir, dn)
            rs = 0.5 * (np.abs(np.cos(dt)) + np.abs(np.sin(dt)))
            x0 = dx - float((dx - rs).min())
            y0 = dy - float((dy - rs).min())
            L_exact = float(max((x0 + rs).max(), (y0 + rs).max()))
            bank.append((dn, L_exact, x0, y0, dt, rs))
    return bank


def gen_donor_window_crop(
    donor_bank: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n: int,
    L_cur: float,
    L_board: float,
    rng: np.random.Generator,
    max_out: int = 220,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    """Primary Batch-A generator: tight corner & interior sliding-window crops of on-board donors."""
    L_lb = math.sqrt(n) - 0.02
    L_ub = L_cur - 0.0005
    L_min = max(math.sqrt(n), L_board - 0.005)
    cands: list[tuple[float, float, float, int, int, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for dn, L_d, xs, ys, ts, rs in donor_bank:
        if dn <= n:
            continue
        for dk in range(1, 11):
            L_new = L_d - dk
            if L_new < L_lb or L_new > L_ub:
                continue
            win_list = [
                (0.0, 0.0),
                (float(dk), 0.0),
                (0.0, float(dk)),
                (float(dk), float(dk)),
                (0.5 * dk, 0.0),
                (0.5 * dk, float(dk)),
                (0.0, 0.5 * dk),
                (float(dk), 0.5 * dk),
                (0.5 * dk, 0.5 * dk),
            ]
            per_dk = []
            for x0, y0 in win_list:
                intr = np.maximum.reduce([
                    x0 - (xs - rs),
                    (xs + rs) - (x0 + L_new),
                    y0 - (ys - rs),
                    (ys + rs) - (y0 + L_new),
                ])
                nth = float(np.partition(intr, n - 1)[n - 1])
                if nth < 0.55:
                    prio = nth + 0.5 * max(0.0, L_new - L_board)
                    per_dk.append((prio, nth, L_new, dn, dk, x0, y0, xs, ys, ts, intr))
            per_dk.sort(key=lambda z: z[0])
            cands.extend(per_dk[:2])

    cands.sort(key=lambda z: z[0])
    out = []
    for _, nth, L_new, dn, dk, x0, y0, xs, ys, ts, intr in cands[:55]:
        if len(out) >= max_out:
            break
        idx = np.argpartition(intr, n)[:n]
        cx = x0 + 0.5 * L_new
        cy = y0 + 0.5 * L_new
        bx = xs[idx] - cx
        by = ys[idx] - cy
        bt = ts[idx].copy()
        intr_sel = intr[idx]
        pin_22 = np.where(intr_sel < -2.2, 1.5, 0.0).astype(np.float32)
        pin_25 = np.where(intr_sel < -2.5, 1.5, 0.0).astype(np.float32)
        pin_0 = np.zeros(n, dtype=np.float32)
        rim_20 = intr_sel > -2.0
        rim_25 = intr_sel > -2.5

        # 1. exact zero-overlap positions, interior pinned
        out.append((
            float(L_new + max(0.008, nth + 0.005)),
            L_min,
            bx.astype(np.float32),
            by.astype(np.float32),
            bt.astype(np.float32),
            pin_22,
            f"wcrop_exact_{dn}",
        ))
        if len(out) >= max_out:
            break
        # 2. upright tuck against cut wall
        t_tuck = bt.copy()
        t_tuck[intr_sel > -0.15] = 0.0
        out.append((
            float(L_new + max(0.015, nth + 0.01)),
            L_min,
            bx.astype(np.float32),
            by.astype(np.float32),
            t_tuck.astype(np.float32),
            pin_22.copy(),
            f"wcrop_tuck_{dn}",
        ))
        if len(out) >= max_out:
            break
        # 3. tight direct compression with wall-zone jitter
        x_ti, y_ti, t_ti = bx.copy(), by.copy(), bt.copy()
        m_cnt = int(rim_25.sum())
        if m_cnt > 0:
            x_ti[rim_25] += rng.uniform(-0.025, 0.025, m_cnt)
            y_ti[rim_25] += rng.uniform(-0.025, 0.025, m_cnt)
            t_ti[rim_25] += rng.uniform(-0.03, 0.03, m_cnt)
        out.append((
            float(L_new + min(max(0.01, nth * 0.5), 0.08)),
            L_min,
            x_ti.astype(np.float32),
            y_ti.astype(np.float32),
            t_ti.astype(np.float32),
            pin_25,
            f"wcrop_tight_{dn}",
        ))
        if len(out) >= max_out:
            break
        # 4. unpinned free relax with wall-zone jitter
        x_fr, y_fr, t_fr = bx.copy(), by.copy(), bt.copy()
        f_cnt = int(rim_20.sum())
        if f_cnt > 0:
            x_fr[rim_20] += rng.uniform(-0.035, 0.035, f_cnt)
            y_fr[rim_20] += rng.uniform(-0.035, 0.035, f_cnt)
            t_fr[rim_20] += rng.uniform(-0.05, 0.05, f_cnt)
        out.append((
            float(L_new + max(0.012, nth + 0.008)),
            L_min,
            x_fr.astype(np.float32),
            y_fr.astype(np.float32),
            t_fr.astype(np.float32),
            pin_0,
            f"wcrop_free_{dn}",
        ))
    return out


def build_batch_a_structural(
    store_dir: Path,
    rows: list[dict[str, Any]],
    target: dict[str, Any],
    rng: np.random.Generator,
    max_seeds: int = 384,
    donor_bank: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> list:
    n = target["n"]
    k = target["k"]
    rem = target["rem"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    f_b = L_board - math.floor(L_board)
    L_min = max(math.sqrt(n), L_board - 0.005)
    L_tgt = min(L_cur, L_board + 0.01)

    # Select ON-BOARD larger and smaller donors matching fractional side f
    onboard = [r for r in rows if r["gap_score"] < 3e-4 and r["n"] != n and abs(r["frac_L"] - f_b) < 0.038]
    larger = [r["n"] for r in sorted(onboard, key=lambda r: (abs(r["frac_L"] - f_b), r["k"] - k)) if 1 <= r["k"] - k <= 5][:8]
    smaller = [r["n"] for r in sorted(onboard, key=lambda r: (abs(r["frac_L"] - f_b), k - r["k"])) if 1 <= k - r["k"] <= 5][:6]
    if n in (901, 842, 785, 730, 677, 626) and 962 not in larger:
        larger.insert(0, 962)

    seeds = []
    if donor_bank:
        seeds.extend(gen_donor_window_crop(donor_bank, n, L_cur, L_board, rng, max_out=220))
    seeds.extend(gen_donor_l_grow(store_dir, n, L_cur, L_board, smaller, rng, max_out=64))
    seeds.extend(gen_donor_interior_slices(store_dir, n, L_cur, L_board, larger, rng, max_out=50))

    # Fill remainder with seam-melting twin-boundary crystals (1B or 2B)
    rem_budget = max_seeds - len(seeds)
    for idx in range(rem_budget):
        L_use = L_tgt + float(rng.uniform(0.0, 0.035))
        if f_b < 0.57 or rem <= 5:
            th = math.radians(float(rng.uniform(20.0, 24.5)))
            a = math.tan(0.5 * th) + float(rng.uniform(-0.04, 0.04))
            w = float(rng.uniform(7.5, min(14.0, 0.52 * L_tgt)))
            c_mid = 0.5 * L_tgt * (1.0 + a) + float(rng.uniform(-1.5, 1.5))
            tx, ty, tt = gen_corridor_tilted(L_use, th, a, c_mid - 0.5 * w, c_mid + 0.5 * w, float(rng.random()), float(rng.random()))
            tag = "seam_1b"
        else:
            mode = idx % 3
            half = 0.5 * L_use
            if mode == 0:
                td = float(rng.uniform(18.0, 26.8))
                th = math.radians(td)
                a = math.tan(float(rng.uniform(0.36, 0.52)) * th)
                w = float(rng.uniform(6.8, 11.2))
                c1 = float(rng.uniform(0.5 * w, 1.3 * w))
                x1, y1, t1 = gen_corridor_tilted(L_use, th, a, c1 - 0.5 * w, c1 + 0.5 * w, float(rng.random()), float(rng.random()))
                x2r, y2r, t2r = gen_corridor_tilted(L_use, -th, a, c1 - 0.5 * w, c1 + 0.5 * w, float(rng.random()), float(rng.random()))
                x2, y2, t2 = y2r, x2r, -t2r
                y_cut = -half + float(rng.uniform(0.28, 0.42)) * L_use
                x_cut = -half + float(rng.uniform(0.28, 0.42)) * L_use
                x1, y1, t1 = x1[y1 >= y_cut], y1[y1 >= y_cut], t1[y1 >= y_cut]
                x2, y2, t2 = x2[x2 >= x_cut], y2[x2 >= x_cut], t2[x2 >= x_cut]
                tag = "seam_2b_disj"
            elif mode == 1:
                td = float(rng.uniform(18.5, 24.0))
                th = math.radians(td)
                a = math.tan(0.45 * th)
                w = float(rng.uniform(7.5, 11.5))
                c1 = float(rng.uniform(0.5 * w, 1.2 * w))
                x1, y1, t1 = gen_corridor_tilted(L_use, th, a, c1 - 0.5 * w, c1 + 0.5 * w, float(rng.random()), float(rng.random()))
                x2r, y2r, t2r = gen_corridor_tilted(L_use, th, a, c1 - 0.5 * w, c1 + 0.5 * w, float(rng.random()), float(rng.random()))
                x2, y2, t2 = y2r, x2r, t2r
                x1, y1, t1 = x1[y1 >= x1], y1[y1 >= x1], t1[y1 >= x1]
                x2, y2, t2 = x2[y2 < x2], y2[y2 < x2], t2[y2 < x2]
                tag = "seam_2b_L"
            else:
                th1, th2 = math.radians(float(rng.uniform(17.5, 22.5))), math.radians(float(rng.uniform(18.5, 27.5)))
                w1, w2 = float(rng.uniform(8.2, 12.0)), float(rng.uniform(5.8, 10.6))
                x1, y1, t1 = gen_corridor_tilted(L_use, th1, math.tan(0.42 * th1), 0.1 * w1, 1.15 * w1, float(rng.random()), float(rng.random()))
                x2r, y2r, t2r = gen_corridor_tilted(L_use, -th2, math.tan(0.42 * th2), 0.1 * w2, 1.15 * w2, float(rng.random()), float(rng.random()))
                x2, y2, t2 = y2r, x2r, -t2r
                tag = "seam_2b_asym"
            if len(x1) > 0 and len(x2) > 0:
                md = _pair_min_dist_to_set(x2, y2, x1, y1)
                km = md >= 0.96
                x2, y2, t2 = x2[km], y2[km], t2[km]
            tx, ty, tt = np.concatenate([x1, x2]), np.concatenate([y1, y2]), np.concatenate([t1, t2])
        packed = fill_exact_n_seam(n, L_use, tx, ty, tt, pin_strength=2.0)
        if packed is not None:
            seeds.append((L_use + 0.02, L_min, *packed, tag))
    return seeds[:max_seeds]


def build_batch_b_multihop(
    store_dir: Path,
    target: dict[str, Any],
    batch_a_survs: list[dict[str, Any]],
    rng: np.random.Generator,
    max_seeds: int = 256,
) -> list:
    n = target["n"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    L_min = max(math.sqrt(n), L_board - 0.005)
    seeds = []

    # 1. Seed from top Batch-A structural survivors (up to 96)
    batch_a_survs = sorted(batch_a_survs, key=lambda x: x["L_est"])
    for s in batch_a_survs[:96]:
        xs = np.array([float(q["x"]) for q in s["squares"]], dtype=np.float32)
        ys = np.array([float(q["y"]) for q in s["squares"]], dtype=np.float32)
        ts = np.array([float(q["angle"]) for q in s["squares"]], dtype=np.float32)
        seeds.append((s["L_est"] + 0.01, L_min, xs, ys, ts, np.zeros(n, dtype=np.float32), f"mh_{s['source']}"))

    # 2. (n+1) -> n near-band delete-one removals (up to 64, skip pure integer grids)
    if n < 1000:
        nx, ny, nt, nL = load_packing_centered(store_dir, n + 1)
        if not (abs(nL - round(nL)) < 1e-6 and np.all(np.abs(nt) < 1e-4)):
            ntilt = np.where(np.abs(nt) > 0.03)[0]
            if len(ntilt) > 0:
                cands = rng.choice(ntilt, size=min(64, len(ntilt)), replace=False)
                for rm in cands:
                    km = np.ones(n + 1, dtype=bool)
                    km[rm] = False
                    seeds.append((nL + 0.01, L_min, nx[km].astype(np.float32), ny[km].astype(np.float32), nt[km].astype(np.float32), np.zeros(n, dtype=np.float32), f"mh_del1_{rm}"))

    # 3. Current best wide-move perturbations
    xs0, ys0, ts0, _ = load_packing_centered(store_dir, n)
    t_mask = np.abs(ts0) > 0.05
    t_idx = np.where(t_mask)[0]
    b_i = 0
    while len(seeds) < max_seeds:
        xs, ys, ts = xs0.copy(), ys0.copy(), ts0.copy()
        kind = b_i % 4
        b_i += 1
        if kind == 0:
            sgn = 1.0 if (b_i % 8 < 4) else -1.0
            ts[(ts * sgn) > 0.05] += rng.uniform(-0.07, 0.07)
            xs += rng.normal(0, 0.012, n)
            ys += rng.normal(0, 0.012, n)
            tag = "mh_tilt"
        elif kind == 1 and len(t_idx) > 0:
            c = t_idx[rng.integers(len(t_idx))]
            d = np.hypot(xs - xs[c], ys - ys[c])
            ci = np.argsort(d)[: int(rng.integers(8, min(26, n)))]
            xs[ci] += rng.uniform(-0.14, 0.14)
            ys[ci] += rng.uniform(-0.14, 0.14)
            ts[ci] += rng.uniform(-0.09, 0.09)
            tag = "mh_cluster"
        elif kind == 2:
            horiz = rng.random() < 0.5
            cut = rng.uniform(-0.35 * L_cur, 0.35 * L_cur)
            bw = rng.uniform(1.2, 4.5)
            sh = rng.uniform(-0.12, 0.12)
            m = (np.abs(ys - cut) < bw) if horiz else (np.abs(xs - cut) < bw)
            if horiz:
                xs[m] += sh
            else:
                ys[m] += sh
            ts[m] += rng.uniform(-0.05, 0.05)
            tag = "mh_shear"
        else:
            exp = rng.uniform(1.001, 1.009)
            xs *= exp
            ys *= exp
            xs += rng.normal(0, 0.014, n)
            ys += rng.normal(0, 0.014, n)
            ts[t_mask] += rng.normal(0, 0.04, int(t_mask.sum()))
            tag = "mh_shake"
        seeds.append((L_cur + float(rng.uniform(0.006, 0.035)), L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), np.zeros(n, dtype=np.float32), tag))
    return seeds[:max_seeds]


def run_gpu_batch(n: int, seeds: list, s1: int, s2: int, num_hops: int, temp: float, tag_prefix: str) -> list[dict[str, Any]]:
    B = len(seeds)
    if B == 0:
        return []
    in_p = SCRATCH / f"gpu_in_{n}.bin"
    out_p = SCRATCH / f"gpu_out_{n}.bin"
    with in_p.open("wb") as f:
        f.write(struct.pack("<iiiiif", B, n, s1, s2, num_hops, temp))
        for Li, Lm, xs, ys, ts, pins, _ in seeds:
            f.write(struct.pack("<ff", float(Li), float(Lm)))
            f.write(xs.tobytes())
            f.write(ys.tobytes())
            f.write(ts.tobytes())
            f.write(pins.tobytes())

    res = subprocess.run([str(GPU_BIN), str(in_p), str(out_p)], env=_gpu_env(), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gpu_pack failed for n={n}: {res.stderr}\n{res.stdout}")
    print(f"    {res.stdout.strip()}", flush=True)

    area_lb = math.sqrt(n) - 1e-3
    survivors: list[dict[str, Any]] = []
    with out_p.open("rb") as f:
        for b in range(B):
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            Lf, max_ov = struct.unpack("<ff", hdr)
            ox = np.frombuffer(f.read(4 * n), dtype=np.float32)
            oy = np.frombuffer(f.read(4 * n), dtype=np.float32)
            ot = np.frombuffer(f.read(4 * n), dtype=np.float32)
            if math.isfinite(Lf) and math.isfinite(max_ov) and Lf >= area_lb and max_ov < 1e-4:
                src_tag = seeds[b][6]
                survivors.append(
                    {
                        "n": n,
                        "L_est": float(Lf),
                        "max_ov": float(max_ov),
                        "source": f"{tag_prefix}_{src_tag}",
                        "squares": [
                            {"square_id": i, "x": f"{float(ox[i]):.10f}", "y": f"{float(oy[i]):.10f}", "angle": f"{float(ot[i]):.10f}"}
                            for i in range(n)
                        ],
                    }
                )
    return survivors


TOP50_SCORE = 22.0321402157


def _fmt_dur(secs: float) -> str:
    s = max(0, int(round(secs)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}h{m:02d}m{sec:02d}s"
    return f"{m}m{sec:02d}s"


def format_progress_bar(
    done: int,
    total: int,
    elapsed: float,
    kept_surv: int,
    cur_score: float,
    target_score: float = TOP50_SCORE,
    width: int = 20,
) -> str:
    frac = (done / total) if total > 0 else 1.0
    filled = int(round(frac * width))
    bar = "█" * filled + "░" * (width - filled)
    eta = (elapsed / done) * (total - done) if done > 0 else 0.0
    gap = cur_score - target_score
    return (
        f"    STATUS [{bar}] {done:2d}/{total:2d} ({100.0 * frac:5.1f}%) | "
        f"elapsed {_fmt_dur(elapsed)} | ETA {_fmt_dur(eta)} | "
        f"surv {kept_surv} | score {cur_score:.6f} (gap to Top50: {gap:+.6f})"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=str, default=None)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--batch-a", type=int, default=384)
    ap.add_argument("--batch-b", type=int, default=256)
    ap.add_argument("--hops", type=int, default=6)
    ap.add_argument("--slp-top-k", type=int, default=24)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rnd = 0
    while args.rounds == 0 or rnd < args.rounds:
        rnd += 1
        rng = np.random.default_rng(args.seed + rnd * 1009)
        rows = load_gap_table(store)
        donor_bank = load_donor_bank(DEFAULT_STORE_DIR, rows)
        rows_by_n = {r["n"]: r for r in rows}
        if args.ns:
            targets = [rows_by_n[int(x)] for x in args.ns.split(",") if x.strip()]
        else:
            targets = sorted([r for r in rows if r["gap_score"] > 1e-6], key=lambda r: -r["gap_score"])[: args.top]

        t_round = time.time()
        print(f"\n================ ROUND {rnd} ({len(targets)} targets, donors={len(donor_bank)}, A={args.batch_a} B={args.batch_b}x{args.hops}h) ================", flush=True)
        surv_jsonl = SCRATCH / f"gpuv2_surv_r{rnd}.jsonl"
        wins_jsonl = SCRATCH / f"gpuv2_wins_r{rnd}.jsonl"
        for p in (surv_jsonl, wins_jsonl):
            if p.exists():
                p.unlink()

        total_surv = 0
        cur_score = store.summary()["total_score"]
        with surv_jsonl.open("w", encoding="utf-8") as sf:
            for ti, r in enumerate(targets, 1):
                n = r["n"]
                L_cur = r["L_ours"]
                print(f"[{ti:2d}/{len(targets)}] n={n:4d} cur={L_cur:.6f} board={r['L_board']:.6f} (gap={r['gap_L']:.5f})", flush=True)
                seeds_a = build_batch_a_structural(DEFAULT_STORE_DIR, rows, r, rng, max_seeds=args.batch_a, donor_bank=donor_bank)
                survs_a = run_gpu_batch(n, seeds_a, 2400, 5600, 1, 0.005, f"r{rnd}A")
                seeds_b = build_batch_b_multihop(DEFAULT_STORE_DIR, r, survs_a, rng, max_seeds=args.batch_b)
                survs_b = run_gpu_batch(n, seeds_b, 800, 2000, args.hops, 0.004, f"r{rnd}B")

                all_s = survs_a + survs_b
                all_s.sort(key=lambda x: x["L_est"])
                by_fam: dict[str, list] = {}
                for s in all_s:
                    fam = "_".join(s["source"].split("_")[1:3])
                    by_fam.setdefault(fam, []).append(s)
                keep: list = []
                for flist in by_fam.values():
                    keep.extend(flist[:12])
                keep.sort(key=lambda x: x["L_est"])
                keep = [s for s in keep if s["L_est"] < L_cur + 0.06][:96]
                fam_summary = {k: len(v) for k, v in sorted(by_fam.items(), key=lambda kv: -len(kv[1]))}
                if all_s:
                    print(f"    -> total_surv={len(all_s)} (A={len(survs_a)}, B={len(survs_b)}, kept={len(keep)}) fams={fam_summary} best_L={all_s[0]['L_est']:.6f} ({all_s[0]['source']})", flush=True)
                for s in keep:
                    sf.write(json.dumps(s, separators=(",", ":")) + "\n")
                total_surv += len(keep)
                print(format_progress_bar(ti, len(targets), time.time() - t_round, total_surv, cur_score), flush=True)

        round_wins = 0
        round_delta = 0.0
        if total_surv > 0:
            print(f"\n--- Rust HiGHS SLP compaction on {total_surv} GPU survivors ---", flush=True)
            sres = subprocess.run(
                [
                    str(RUST_BIN),
                    "slp-compact-jsonl",
                    "--store",
                    str(DEFAULT_STORE_DIR),
                    "--in-jsonl",
                    str(surv_jsonl),
                    "--out-jsonl",
                    str(wins_jsonl),
                    "--top-k",
                    str(args.slp_top_k),
                    "--threads",
                    str(args.threads),
                ],
                env=_gpu_env(),
                capture_output=True,
                text=True,
            )
            print(sres.stdout.strip(), flush=True)
            if sres.stderr.strip():
                print(sres.stderr.strip(), flush=True)

            if wins_jsonl.exists() and wins_jsonl.stat().st_size > 0:
                rep = store.ingest_jsonl(wins_jsonl, workers=16, require_float64_roundtrip=True)
                round_wins += rep["accepted"]
                round_delta += rep["delta_score"]
                print(f"Dual-route ingest: accepted={rep['accepted']} invalid={rep['invalid']} delta_score={rep['delta_score']:.3e} total={rep['total_score']:.10f}", flush=True)
                if rep["accepted"] > 0:
                    c_jsonl = SCRATCH / f"gpuv2_clos_r{rnd}.jsonl"
                    if c_jsonl.exists():
                        c_jsonl.unlink()
                    subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)], env=_gpu_env())
                    if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
                        crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
                        round_wins += crep["accepted"]
                        round_delta += crep["delta_score"]
                        print(f"Closure cascade: accepted={crep['accepted']} invalid={crep['invalid']} delta_score={crep['delta_score']:.3e} total={crep['total_score']:.10f}", flush=True)
                    store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
        final_score = store.summary()["total_score"]
        print(
            f"Round {rnd} done in {_fmt_dur(time.time() - t_round)} | wins={round_wins} "
            f"delta_score={round_delta:+.3e} | score={final_score:.10f} "
            f"(gap to Top50: {final_score - TOP50_SCORE:+.6f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
