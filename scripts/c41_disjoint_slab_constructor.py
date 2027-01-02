#!/usr/bin/env python3
"""Cycle 41 Stage 2: Exact Disjoint Staircase-Rod & Karimi-Ostashev MILP Constructor.

Builds zero-corner-junction (`rem = 0`) disjoint & bimodal `(M_X, M_Y)` packings using:
  1. Certified module atlas harvested from store donors (`634, 685, 908, 971, 861, ...`)
     with D4 symmetries and parallel-rod trimming/extension (`dR in {-3..+3}`).
  2. Analytical Karimi-Ryu parallel-rod slab generator (`y_r(x) = y0 + r*sec(th) + x*tan(th)`
     with exact staircase period `T` and `f`-slack width).
  3. Fast vectorized split-grid `(x_cut, y_cut)` pre-screen + exact 4-sublattice
     HiGHS MILP (`scipy.optimize.milp`) upright-core maximum independent set solver.
  4. `fq` soft-compress + rigid polish -> strict `BestStore.ingest_jsonl`
     (`require_float64_roundtrip=True`) -> `slp-creep` / `B3` / `closure` cascade.
"""
from __future__ import annotations

import argparse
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
from scipy.optimize import LinearConstraint, milp
from scipy.sparse import csc_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0290769087
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
ATLAS_PATH = ROOT / "scratch/disjoint_module_atlas.json"

DONORS = [
    446, 448, 449, 492, 634, 685, 908, 791, 971, 582,
    861, 982, 802, 803, 543, 544, 498, 591, 592, 693,
    860, 920, 453, 497, 590, 746,
]

WAVE1_TARGETS = [
    797, 585, 979, 632, 229, 685, 738, 914, 584, 410,
    853, 638, 538, 793, 796, 851, 856, 743, 540, 450,
    739, 636, 855, 637, 492, 916, 977, 800, 852, 740,
    906, 909, 970, 634, 850,
]


# ---------------------------------------------------------------------------
# Geometry & exact vectorized SAT helpers
# ---------------------------------------------------------------------------

def norm_angle_mod90(a_rad: float) -> float:
    """Fold angle into [-pi/4, pi/4)."""
    q = (a_rad + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    return q


def is_upright(a_rad: float, tol_deg: float = 1.2) -> bool:
    return abs(norm_angle_mod90(a_rad)) <= math.radians(tol_deg)


def mod_bbox(arr: np.ndarray) -> tuple[float, float, float, float]:
    """Exact corner AABB of array [K, 3] (x, y, angle_rad)."""
    c = np.abs(np.cos(arr[:, 2]))
    s = np.abs(np.sin(arr[:, 2]))
    he = 0.5 * (c + s)
    return (
        float(np.min(arr[:, 0] - he)),
        float(np.min(arr[:, 1] - he)),
        float(np.max(arr[:, 0] + he)),
        float(np.max(arr[:, 1] + he)),
    )


def normalize_mod(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Translate module so its corner AABB starts at (0, 0). Return (norm, W, H)."""
    x0, y0, x1, y1 = mod_bbox(arr)
    out = arr.copy()
    out[:, 0] -= x0
    out[:, 1] -= y0
    out[:, 2] = np.array([norm_angle_mod90(a) for a in out[:, 2]], dtype=np.float64)
    return out, x1 - x0, y1 - y0


def d4_transform(arr: np.ndarray, W: float, H: float, op: int) -> tuple[np.ndarray, float, float]:
    """Apply D4 symmetry op in 0..7 to module anchored in [0, W] x [0, H]."""
    x, y, a = arr[:, 0], arr[:, 1], arr[:, 2]
    if op == 0:
        out, nw, nh = np.stack([x, y, a], axis=1), W, H
    elif op == 1:  # rot90 CCW
        out, nw, nh = np.stack([H - y, x, a + math.pi / 2.0], axis=1), H, W
    elif op == 2:  # rot180
        out, nw, nh = np.stack([W - x, H - y, a], axis=1), W, H
    elif op == 3:  # rot270 CCW
        out, nw, nh = np.stack([y, W - x, a - math.pi / 2.0], axis=1), H, W
    elif op == 4:  # flip_x
        out, nw, nh = np.stack([W - x, y, -a], axis=1), W, H
    elif op == 5:  # flip_y
        out, nw, nh = np.stack([x, H - y, -a], axis=1), W, H
    elif op == 6:  # transpose (y, x)
        out, nw, nh = np.stack([y, x, math.pi / 2.0 - a], axis=1), H, W
    else:          # anti-transpose
        out, nw, nh = np.stack([H - y, W - x, math.pi / 2.0 - a], axis=1), H, W
    out[:, 2] = np.array([norm_angle_mod90(v) for v in out[:, 2]], dtype=np.float64)
    return out, nw, nh


def pair_sat_overlap_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact SAT penetration depth [len(A), len(B)]; 0 if separated."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)), dtype=np.float64)
    dx = B[None, :, 0] - A[:, None, 0]
    dy = B[None, :, 1] - A[:, None, 1]
    # Fast AABB/circle pre-reject
    dist2 = dx * dx + dy * dy
    close = dist2 < 2.01
    out = np.zeros_like(dist2)
    if not np.any(close):
        return out
    ii, jj = np.nonzero(close)
    ddx = dx[ii, jj]
    ddy = dy[ii, jj]
    c1 = np.cos(A[ii, 2])
    s1 = np.sin(A[ii, 2])
    c2 = np.cos(B[jj, 2])
    s2 = np.sin(B[jj, 2])
    # Dot products between basis vectors
    dc = np.abs(c1 * c2 + s1 * s2)
    ds = np.abs(c1 * s2 - s1 * c2)
    sum_proj = 0.5 * (1.0 + dc + ds)
    ov1 = sum_proj - np.abs(ddx * c1 + ddy * s1)
    ov2 = sum_proj - np.abs(-ddx * s1 + ddy * c1)
    ov3 = sum_proj - np.abs(ddx * c2 + ddy * s2)
    ov4 = sum_proj - np.abs(-ddx * s2 + ddy * c2)
    ov = np.minimum(np.minimum(ov1, ov2), np.minimum(ov3, ov4))
    out[ii, jj] = np.maximum(0.0, ov)
    return out


def max_internal_overlap(A: np.ndarray) -> float:
    if len(A) <= 1:
        return 0.0
    m = pair_sat_overlap_matrix(A, A)
    np.fill_diagonal(m, 0.0)
    return float(np.max(m))


def upright_vs_tilted_max_ov(up_xy: np.ndarray, tilted: np.ndarray) -> np.ndarray:
    """For each upright center (cx, cy) in up_xy [U,2], max SAT overlap vs tilted [T,3]."""
    U = len(up_xy)
    if U == 0 or len(tilted) == 0:
        return np.zeros(U, dtype=np.float64)
    # Broadphase via exact tilted half-extent
    ct = np.cos(tilted[:, 2])
    st = np.sin(tilted[:, 2])
    act = np.abs(ct)
    ast = np.abs(st)
    he_t = 0.5 * (act + ast)
    max_ov = np.zeros(U, dtype=np.float64)

    tx = tilted[:, 0]
    ty = tilted[:, 1]
    ux = up_xy[:, 0]
    uy = up_xy[:, 1]

    # Process in chunks to keep memory tiny
    chunk = 1024
    for i0 in range(0, U, chunk):
        i1 = min(U, i0 + chunk)
        dx = tx[None, :] - ux[i0:i1, None]
        dy = ty[None, :] - uy[i0:i1, None]
        # Axis-aligned fast reject
        rx = 0.5 + he_t[None, :] - np.abs(dx)
        ry = 0.5 + he_t[None, :] - np.abs(dy)
        ov_xy = np.minimum(rx, ry)
        hit = ov_xy > 0.0
        if not np.any(hit):
            continue
        ri, ci = np.nonzero(hit)
        ddx = dx[ri, ci]
        ddy = dy[ri, ci]
        cc = ct[ci]
        ss = st[ci]
        sp = 0.5 * (1.0 + act[ci] + ast[ci])
        ov3 = sp - np.abs(ddx * cc + ddy * ss)
        ov4 = sp - np.abs(-ddx * ss + ddy * cc)
        ov = np.minimum(ov_xy[ri, ci], np.minimum(ov3, ov4))
        pos = ov > 0.0
        if np.any(pos):
            np.maximum.at(max_ov[i0:i1], ri[pos], ov[pos])
    return max_ov


# ---------------------------------------------------------------------------
# Module atlas harvester & parallel-rod trimming/extension
# ---------------------------------------------------------------------------

def decompose_rods(arr: np.ndarray, theta_rad: float) -> list[np.ndarray]:
    """Bin tilted squares into parallel unit-spaced rods perpendicular to theta."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    # Normal vector (-s, c); rod axis (c, s)
    v = -arr[:, 0] * s + arr[:, 1] * c
    u = arr[:, 0] * c + arr[:, 1] * s
    order = np.argsort(v)
    rods: list[list[int]] = []
    cur: list[int] = [int(order[0])]
    cur_v = float(v[order[0]])
    for idx in order[1:]:
        vv = float(v[idx])
        if vv - cur_v <= 0.48:
            cur.append(int(idx))
            cur_v = float(np.mean(v[cur]))
        else:
            rods.append(cur)
            cur = [int(idx)]
            cur_v = vv
    rods.append(cur)
    out = []
    for r in rods:
        r_sorted = sorted(r, key=lambda idx: float(u[idx]))
        out.append(arr[r_sorted].copy())
    return out


def rod_variant(rods: list[np.ndarray], dr: int, side: str) -> tuple[np.ndarray, float, float] | None:
    """Trim (`dr < 0`) or extend (`dr > 0`) a rod sequence along `side` in {'low','high'}."""
    R = len(rods)
    if dr == 0:
        arr = np.vstack(rods)
        return normalize_mod(arr)
    if dr < 0:
        k = abs(dr)
        if R - k < 2:
            return None
        sub = rods[k:] if side == "low" else rods[: R - k]
        return normalize_mod(np.vstack(sub))

    # dr > 0: extrapolate using donor's best staircase period T in 2..6 (fallback 1)
    if R < 4:
        return None
    best_T = None
    best_err = 1e9
    for T in (4, 5, 3, 6, 2):
        if R <= T + 1:
            continue
        shifts = []
        len_diffs = 0
        for i in range(R - T):
            if len(rods[i + T]) == len(rods[i]):
                d0 = np.mean(rods[i + T][:, :2] - rods[i][:, :2], axis=0)
                shifts.append(d0)
            else:
                len_diffs += 1
        if len(shifts) >= max(2, (R - T) // 2):
            sh = np.array(shifts)
            err = float(np.max(np.std(sh, axis=0))) + 0.02 * len_diffs
            if err < best_err:
                best_err = err
                best_T = T
    use_T = best_T if (best_T is not None and best_err < 0.12) else None
    new_rods = [r.copy() for r in rods]
    if use_T is not None:
        shifts = [
            np.mean(rods[i + use_T][:, :2] - rods[i][:, :2], axis=0)
            for i in range(R - use_T)
            if len(rods[i + use_T]) == len(rods[i])
        ]
        dx_t, dy_t = np.median(np.array(shifts), axis=0)
        for _ in range(dr):
            if side == "high":
                ref = new_rods[-use_T]
                nr = ref.copy()
                nr[:, 0] += dx_t
                nr[:, 1] += dy_t
                new_rods.append(nr)
            else:
                ref = new_rods[use_T - 1]
                nr = ref.copy()
                nr[:, 0] -= dx_t
                nr[:, 1] -= dy_t
                new_rods.insert(0, nr)
    else:
        # Single-rod perpendicular step fallback
        ref_a = rods[-2] if side == "high" else rods[1]
        ref_b = rods[-1] if side == "high" else rods[0]
        if len(ref_a) != len(ref_b):
            return None
        dx1, dy1 = np.mean(ref_b[:, :2] - ref_a[:, :2], axis=0)
        for _ in range(dr):
            ref = new_rods[-1] if side == "high" else new_rods[0]
            nr = ref.copy()
            nr[:, 0] += dx1
            nr[:, 1] += dy1
            if side == "high":
                new_rods.append(nr)
            else:
                new_rods.insert(0, nr)
    arr = np.vstack(new_rods)
    if max_internal_overlap(arr) > 0.012:
        return None
    return normalize_mod(arr)


def harvest_module_atlas(store_dir: Path, out_path: Path) -> list[dict]:
    """Extract clean tilted components and estimate displaced upright cells."""
    modules: list[dict] = []
    seen_sigs: set[tuple] = set()
    print(f"HARVESTING MODULE ATLAS from {len(DONORS)} donors...", flush=True)
    for n in DONORS:
        L, sqs = load_store_packing(store_dir, n)
        min_x, min_y, _, _, _ = bounding_box_and_side(sqs)
        arr = np.array([(x - min_x, y - min_y, a) for x, y, a in sqs], dtype=np.float64)
        m = int(math.floor(L))
        f = L - m
        up_mask = np.array([is_upright(a) for a in arr[:, 2]])
        up = arr[up_mask]
        tilted = arr[~up_mask]
        if len(tilted) == 0:
            continue
        # Connected components by Euclidean center distance < 1.85
        T = len(tilted)
        dx = tilted[:, 0:1] - tilted[:, 0:1].T
        dy = tilted[:, 1:2] - tilted[:, 1:2].T
        adj = (dx * dx + dy * dy) < (1.85 * 1.85)
        visited = np.zeros(T, dtype=bool)
        comps = []
        for i in range(T):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in np.nonzero(adj[u])[0]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(int(v))
            comps.append(comp)
        comps.sort(key=len, reverse=True)

        summary_parts = []
        for ci, comp in enumerate(comps):
            if not (15 <= len(comp) <= 200):
                continue
            sub = tilted[comp].copy()
            x0, y0, x1, y1 = mod_bbox(sub)
            # Dominant angle via circular mean of 4*angle
            s4 = float(np.mean(np.sin(4.0 * sub[:, 2])))
            c4 = float(np.mean(np.cos(4.0 * sub[:, 2])))
            dom_rad = 0.25 * math.atan2(s4, c4)
            dom_deg = math.degrees(dom_rad)
            # Displaced upright cells in donor: approximate via split-grid upright count missing inside bbox
            # Count how many upright squares in donor lie inside expanded bbox [x0-0.1, x1+0.1] x [y0-0.1, y1+0.1]
            # Better: net gain of this component = |sub| - (expected full-bbox upright - actual upright inside bbox)
            norm_arr, W, H = normalize_mod(sub)
            rods = decompose_rods(norm_arr, dom_rad)
            # Estimate net gain using local displaced cell count from donor upright grid
            disp_est = None
            if len(up) > 0:
                # Assign donor upright cells to integer grid (i,j)
                iu = np.rint(up[:, 0] - 0.5 - f * (up[:, 0] > 0.5 * L)).astype(int)
                ju = np.rint(up[:, 1] - 0.5 - f * (up[:, 1] > 0.5 * L)).astype(int)
                # Use exact nearest integer split for each axis via residual mod 1
                rx = (up[:, 0] - 0.5) % 1.0
                ry = (up[:, 1] - 0.5) % 1.0
                sx = (np.abs(rx - f) < np.minimum(rx, 1.0 - rx)).astype(int)
                sy = (np.abs(ry - f) < np.minimum(ry, 1.0 - ry)).astype(int)
                ig = np.rint(up[:, 0] - 0.5 - sx * f).astype(int)
                jg = np.rint(up[:, 1] - 0.5 - sy * f).astype(int)
                occ = set(zip(ig.tolist(), jg.tolist()))
                # Only count missing cells inside component bbox
                i_lo = max(0, int(math.floor(x0 - 0.2)))
                i_hi = min(m - 1, int(math.floor(x1 + 0.2)))
                j_lo = max(0, int(math.floor(y0 - 0.2)))
                j_hi = min(m - 1, int(math.floor(y1 + 0.2)))
                # Count component's approximate net gain share via total missing check
                miss = 0
                for ii in range(i_lo, i_hi + 1):
                    for jj in range(j_lo, j_hi + 1):
                        if (ii, jj) not in occ:
                            # check if cell center (either shift) overlaps sub
                            cxy = np.array([
                                [ii + 0.5, jj + 0.5],
                                [ii + 0.5 + f, jj + 0.5],
                                [ii + 0.5, jj + 0.5 + f],
                                [ii + 0.5 + f, jj + 0.5 + f],
                            ])
                            if np.min(upright_vs_tilted_max_ov(cxy, sub)) > 0.01:
                                miss += 1
                disp_est = miss
            dn_est = (len(sub) - disp_est) if disp_est is not None else 0

            # Deduplicate near-identical modules (count, rounded W, H, |theta|)
            sig = (len(sub), round(W, 2), round(H, 2), round(abs(dom_deg), 1))
            summary_parts.append(f"{len(sub)}sq({W:.1f}x{H:.1f},th={dom_deg:+.1f},dn={dn_est},R={len(rods)})")
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)

            wall_touch = []
            if x0 < 0.05:
                wall_touch.append("L")
            if L - x1 < 0.05:
                wall_touch.append("R")
            if y0 < 0.05:
                wall_touch.append("B")
            if L - y1 < 0.05:
                wall_touch.append("T")

            variants = []
            # Keep base (dR=0) plus clean rod trims/extensions
            for dr, side in [(0, "high"), (-1, "high"), (-2, "high"), (-3, "high"), (-1, "low"), (1, "high"), (2, "high"), (3, "high")]:
                rv = rod_variant(rods, dr, side)
                if rv is None:
                    continue
                rarr, rw, rh = rv
                if len(rarr) < 15 or len(rarr) > 210:
                    continue
                variants.append({
                    "dr": dr,
                    "side": side,
                    "count": int(len(rarr)),
                    "W": round(rw, 6),
                    "H": round(rh, 6),
                    "squares": [[round(float(v), 12) for v in row] for row in rarr],
                })

            modules.append({
                "donor": n,
                "comp_id": ci,
                "count": int(len(sub)),
                "f_donor": round(f, 6),
                "m_donor": m,
                "W": round(W, 6),
                "H": round(H, 6),
                "theta_deg": round(dom_deg, 3),
                "dn_est": int(dn_est),
                "n_rods": len(rods),
                "wall_touch": "".join(wall_touch),
                "rod_counts": [len(r) for r in rods],
                "variants": variants,
            })
        if n in (634, 685, 908, 971, 861, 448, 449, 492, 582, 446):
            print(f"  donor n={n:3d} (m={m}, f={f:.4f}): " + " | ".join(summary_parts), flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"modules": modules}, indent=1), encoding="utf-8")
    print(f"SAVED {len(modules)} unique certified modules -> {out_path}", flush=True)
    return modules


# ---------------------------------------------------------------------------
# Analytical Karimi-Ryu parallel-rod slab generator
# ---------------------------------------------------------------------------

def make_analytical_slab(
    c: int,
    theta_deg: float,
    n_rods: int,
    f_slab: float,
    T_period: int,
    flush: str = "left",
) -> tuple[np.ndarray, float, float] | None:
    """Construct exact zero-overlap parallel-rod slab using Subagent 2's verified law.

    Parallel rod lines: `y_r(x) = r*sec(th) + x*tan(th)`.
    Horizontal staircase boundaries step `-1.0` every `T_period` rods.
    """
    th = math.radians(abs(theta_deg))
    cs = math.cos(th)
    sn = math.sin(th)
    tn = sn / cs
    sec = 1.0 / cs
    e = 0.5 * (cs + sn)
    # Strip width so target rod holds ~c squares
    w_int = max(2, int(round((c - 1) * cs + 2.0 * e - f_slab)))
    pts = []
    for r in range(n_rods):
        step = r // T_period
        x_l = -float(step)
        x_r = x_l + float(w_int) + f_slab
        x_min = x_l + e
        x_max = x_r - e
        if x_max < x_min - 1e-9:
            continue
        kr = int(math.floor((x_max - x_min) / cs + 1e-9)) + 1
        if kr < 1:
            continue
        x_start = x_min if flush == "left" else (x_max - (kr - 1) * cs)
        for p in range(kr):
            xp = x_start + p * cs
            yp = r * sec + xp * tn
            pts.append((xp, yp, th))
    if len(pts) < 15:
        return None
    arr = np.array(pts, dtype=np.float64)
    if max_internal_overlap(arr) > 1e-9:
        return None
    return normalize_mod(arr)


# ---------------------------------------------------------------------------
# Fast split-grid pre-screen + Exact 4-sublattice HiGHS MILP
# ---------------------------------------------------------------------------

def solve_upright_core(
    m: int,
    L_tgt: float,
    tilted_arr: np.ndarray,
    need_up: int,
    eps_seed: float = 0.015,
    use_milp_if_short: int = 6,
    milp_time_limit: float = 0.25,
) -> tuple[np.ndarray, float, float, str] | None:
    """Return `(up_xy [need_up, 2], max_ov, sum_ov, method)` or None."""
    f = L_tgt - m
    if f <= 0.0 or f >= 1.0:
        return None

    # Enumerate all 4 split-grid sublattices: (i, j, sx, sy)
    ii = np.arange(m, dtype=np.float64)
    jj = np.arange(m, dtype=np.float64)
    gI, gJ = np.meshgrid(ii, jj, indexing="ij")
    gI = gI.ravel()
    gJ = gJ.ravel()

    # Exact survival mask & overlap for each of the 4 sublattices [m*m, 4]
    surv = np.zeros((m * m, 4), dtype=bool)
    ov_tab = np.zeros((m * m, 4), dtype=np.float64)
    centers_x = np.zeros((m * m, 4), dtype=np.float64)
    centers_y = np.zeros((m * m, 4), dtype=np.float64)

    for s_idx, (sx, sy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        cx = gI + 0.5 + sx * f
        cy = gJ + 0.5 + sy * f
        inb = (cx >= 0.5 - 0.015) & (cx <= L_tgt - 0.5 + 0.015) & (cy >= 0.5 - 0.015) & (cy <= L_tgt - 0.5 + 0.015)
        centers_x[:, s_idx] = cx
        centers_y[:, s_idx] = cy
        ov = upright_vs_tilted_max_ov(np.stack([cx, cy], axis=1), tilted_arr)
        ov_tab[:, s_idx] = ov
        surv[:, s_idx] = inb & (ov <= eps_seed)

    # Fast upper bound: total (i, j) cells having at least one surviving sublattice
    any_surv = np.any(surv, axis=1)
    # Allow slight slack if continuous corridor shifting can recover up to 4 cells later
    if int(np.sum(any_surv)) + 4 < need_up:
        return None

    # --- Fast exact 2-cut split-grid pre-screen (O(m^2) -> <0.3ms) ---
    # For fixed (x_cut, y_cut), cell (i,j) uses sx = (i>=x_cut), sy = (j>=y_cut).
    surv4 = surv.reshape(m, m, 4)
    ov4 = ov_tab.reshape(m, m, 4)
    best_split = (-1, 0, 0)
    # Prefix sums over i and j for each sublattice
    # Sublattice index: sx + 2*sy
    px = np.zeros((m + 1, m, 4), dtype=np.int32)
    px[1:] = np.cumsum(surv4, axis=0)
    for x_cut in range(m + 1):
        # For each row j: count surviving with sy=0 (sx=0 for i<x_cut, sx=1 for i>=x_cut)
        c_sy0 = px[x_cut, :, 0] + (px[m, :, 1] - px[x_cut, :, 1])
        c_sy1 = px[x_cut, :, 2] + (px[m, :, 3] - px[x_cut, :, 3])
        # Best y_cut via prefix sums
        ps0 = np.zeros(m + 1, dtype=np.int32)
        ps0[1:] = np.cumsum(c_sy0)
        ss1 = np.zeros(m + 1, dtype=np.int32)
        ss1[:-1] = np.cumsum(c_sy1[::-1])[::-1]
        tot = ps0 + ss1
        yc = int(np.argmax(tot))
        cnt = int(tot[yc])
        if cnt > best_split[0]:
            best_split = (cnt, x_cut, yc)

    if best_split[0] >= need_up:
        _, xc, yc = best_split
        picks = []
        for i in range(m):
            sx = 1 if i >= xc else 0
            for j in range(m):
                sy = 1 if j >= yc else 0
                s_idx = sx + 2 * sy
                if surv4[i, j, s_idx]:
                    picks.append((
                        float(ov4[i, j, s_idx]),
                        float(i + 0.5 + sx * f),
                        float(j + 0.5 + sy * f),
                    ))
        picks.sort(key=lambda t: t[0])
        chosen = picks[:need_up]
        up_xy = np.array([(x, y) for _, x, y in chosen], dtype=np.float64)
        max_o = max(t[0] for t in chosen)
        sum_o = sum(t[0] for t in chosen)
        return up_xy, max_o, sum_o, "split"

    if best_split[0] + use_milp_if_short < need_up:
        return None

    # --- Exact 4-sublattice HiGHS MILP (arbitrary multi-fault Young-diagram cores!) ---
    # Gather surviving nodes
    node_i = []
    node_j = []
    node_sx = []
    node_sy = []
    node_cx = []
    node_cy = []
    node_ov = []
    for s_idx, (sx, sy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        idxs = np.nonzero(surv[:, s_idx])[0]
        for flat in idxs:
            node_i.append(int(flat // m))
            node_j.append(int(flat % m))
            node_sx.append(sx)
            node_sy.append(sy)
            node_cx.append(float(centers_x[flat, s_idx]))
            node_cy.append(float(centers_y[flat, s_idx]))
            node_ov.append(float(ov_tab[flat, s_idx]))

    N = len(node_cx)
    if N < need_up:
        return None
    cx = np.array(node_cx, dtype=np.float64)
    cy = np.array(node_cy, dtype=np.float64)
    ov = np.array(node_ov, dtype=np.float64)

    # Spatial bucket conflict graph (only check cells within |di|<=1, |dj|<=1)
    cell_map: dict[tuple[int, int], list[int]] = {}
    for k in range(N):
        key = (node_i[k], node_j[k])
        cell_map.setdefault(key, []).append(k)

    rows_idx: list[int] = []
    cols_idx: list[int] = []
    vals: list[float] = []
    ub_list: list[float] = []
    r_cnt = 0
    has_conflict = np.zeros(N, dtype=bool)

    # 1) Same-(i,j) 4-clique constraints (much tighter LP relaxation than pairwise!)
    for (ci, cj), ks in cell_map.items():
        if len(ks) > 1:
            for k in ks:
                rows_idx.append(r_cnt)
                cols_idx.append(k)
                vals.append(1.0)
                has_conflict[k] = True
            ub_list.append(1.0)
            r_cnt += 1

    # 2) Inter-cell pairwise conflicts: (i,j) vs (i+1,j), (i,j+1), (i+1,j+1), (i+1,j-1)
    thr = 1.0 - 1e-4
    for (ci, cj), ks1 in cell_map.items():
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            ks2 = cell_map.get((ci + di, cj + dj))
            if not ks2:
                continue
            for a in ks1:
                for b in ks2:
                    if abs(cx[a] - cx[b]) < thr and abs(cy[a] - cy[b]) < thr:
                        rows_idx.append(r_cnt)
                        cols_idx.append(a)
                        vals.append(1.0)
                        rows_idx.append(r_cnt)
                        cols_idx.append(b)
                        vals.append(1.0)
                        ub_list.append(1.0)
                        has_conflict[a] = True
                        has_conflict[b] = True
                        r_cnt += 1

    # Fix isolated conflict-free nodes directly to 1!
    iso = np.nonzero(~has_conflict)[0]
    active = np.nonzero(has_conflict)[0]
    if len(active) == 0:
        order = np.argsort(ov)
        sel = order[:need_up]
        return np.stack([cx[sel], cy[sel]], axis=1), float(np.max(ov[sel])), float(np.sum(ov[sel])), "milp_iso"

    # Remap active vars
    remap = np.full(N, -1, dtype=np.int32)
    remap[active] = np.arange(len(active), dtype=np.int32)
    ar = np.array(rows_idx, dtype=np.int32)
    ac = remap[np.array(cols_idx, dtype=np.int32)]
    av = np.array(vals, dtype=np.float64)
    A_mat = csc_matrix((av, (ar, ac)), shape=(r_cnt, len(active)))
    # Maximize sum z_k - 0.01 * ov_k (prefers zero-overlap cells at tie)
    c_obj = -1.0 + 0.01 * ov[active]
    con = LinearConstraint(A_mat, -np.inf, np.array(ub_list, dtype=np.float64))
    res = milp(
        c=c_obj,
        integrality=np.ones(len(active), dtype=np.int8),
        bounds=(0.0, 1.0),
        constraints=con,
        options={"time_limit": milp_time_limit},
    )
    if res.x is None:
        return None
    picked_act = active[res.x > 0.5]
    picked = np.concatenate([iso, picked_act])
    if len(picked) < need_up:
        # Try continuous slack-corridor fill for the last 1..4 upright squares
        short = need_up - len(picked)
        if short > 4:
            return None
        base_xy = np.stack([cx[picked], cy[picked]], axis=1)
        extras = []
        used_ij = set((node_i[k], node_j[k]) for k in picked)
        # Scan empty (i, j) cells near tilted boundary for shifted fit inside [0.5, L-0.5]
        for i in range(m):
            for j in range(m):
                if (i, j) in used_ij:
                    continue
                # Sample 3x3 offsets spanning [0, f]
                cand = []
                for ox in (0.0, 0.35 * f, 0.65 * f, f):
                    for oy in (0.0, 0.35 * f, 0.65 * f, f):
                        px, py = i + 0.5 + ox, j + 0.5 + oy
                        if 0.485 <= px <= L_tgt - 0.485 and 0.485 <= py <= L_tgt - 0.485:
                            cand.append((px, py))
                if not cand:
                    continue
                C = np.array(cand, dtype=np.float64)
                ov_t = upright_vs_tilted_max_ov(C, tilted_arr)
                # Also check overlap vs already placed upright squares
                all_up = base_xy if not extras else np.vstack([base_xy, np.array(extras)])
                dx = np.abs(all_up[None, :, 0] - C[:, None, 0])
                dy = np.abs(all_up[None, :, 1] - C[:, None, 1])
                ov_u = np.maximum(0.0, np.minimum(1.0 - dx, 1.0 - dy)).max(axis=1)
                tot_ov = np.maximum(ov_t, ov_u)
                bi = int(np.argmin(tot_ov))
                if float(tot_ov[bi]) <= max(eps_seed, 0.08):
                    extras.append((float(C[bi, 0]), float(C[bi, 1])))
                    used_ij.add((i, j))
                    if len(extras) >= short:
                        break
            if len(extras) >= short:
                break
        if len(extras) < short:
            return None
        ex_arr = np.array(extras, dtype=np.float64)
        ex_ov = upright_vs_tilted_max_ov(ex_arr, tilted_arr)
        full_xy = np.vstack([base_xy, ex_arr])
        full_ov = np.concatenate([ov[picked], ex_ov])
        return full_xy, float(np.max(full_ov)), float(np.sum(full_ov)), "milp+fill"
    order = np.argsort(ov[picked])
    sel = picked[order[:need_up]]
    return np.stack([cx[sel], cy[sel]], axis=1), float(np.max(ov[sel])), float(np.sum(ov[sel])), "milp"


# ---------------------------------------------------------------------------
# Candidate assembly & puzzle worker
# ---------------------------------------------------------------------------

def build_slab_library(atlas: list[dict], f_tgt: float, m_tgt: int) -> list[dict]:
    """Assemble oriented candidate slabs filtered to fit `[0, m_tgt + f_tgt]`."""
    lib: list[dict] = []
    # 1) Certified donor module variants (all 8 D4 orientations)
    for mod in atlas:
        # Keep donors near target f (loose window 0.12 so bimodal combinations work!)
        if abs(mod["f_donor"] - f_tgt) > 0.11:
            continue
        for v in mod["variants"]:
            base = np.array(v["squares"], dtype=np.float64)
            bw, bh = float(v["W"]), float(v["H"])
            if max(bw, bh) > m_tgt + f_tgt - 0.5:
                continue
            # Deduplicate symmetric D4 placements by (sign_theta, w>h) later via signature
            seen_d4 = set()
            for op in range(8):
                oa, ow, oh = d4_transform(base, bw, bh, op)
                if ow > m_tgt + f_tgt + 0.01 or oh > m_tgt + f_tgt + 0.01:
                    continue
                th_m = math.degrees(float(np.mean(oa[:, 2])))
                dsig = (round(ow, 2), round(oh, 2), round(th_m, 1))
                if dsig in seen_d4:
                    continue
                seen_d4.add(dsig)
                lib.append({
                    "name": f"d{mod['donor']}_r{v['dr']:+d}_o{op}",
                    "arr": oa,
                    "W": ow,
                    "H": oh,
                    "count": len(oa),
                    "theta_deg": th_m,
                    "dn_est": int(mod["dn_est"]),
                    "f_donor": float(mod["f_donor"]),
                })

    # 2) Analytical Karimi-Ryu parallel-rod slabs for underrepresented regimes
    # Family A: big c=9,10,11 (20-23 deg) + compact c=4,5 (32-36 deg)
    # Family B: c=7,8 (24-27 deg)
    # Family C: c=6,7 (26-28 deg)
    specs: list[tuple[int, float, int]] = []
    if 0.65 <= f_tgt <= 0.75:
        for c, th, T in [(9, 22.0, 4), (10, 21.1, 5), (10, 22.2, 5), (11, 19.5, 5)]:
            specs.append((c, th, T))
        for c, th, T in [(4, 33.8, 3), (4, 35.0, 3), (5, 31.5, 3)]:
            specs.append((c, th, T))
    if 0.58 <= f_tgt <= 0.68:
        for c, th, T in [(8, 26.2, 4), (8, 25.4, 4), (7, 27.0, 4), (4, 26.5, 4)]:
            specs.append((c, th, T))
    if 0.72 <= f_tgt <= 0.81:
        for c, th, T in [(6, 27.1, 4), (6, 26.5, 4), (7, 25.8, 4), (8, 24.5, 4)]:
            specs.append((c, th, T))

    seen_ana = set()
    for c, th, T in specs:
        for nr in range(max(6, m_tgt - 16), min(m_tgt + 2, 26), 2):
            slab = make_analytical_slab(c, th, nr, f_tgt, T, flush="left")
            if slab is None:
                continue
            arr, sw, sh = slab
            if max(sw, sh) > m_tgt + f_tgt - 0.5:
                continue
            # Keep 2 orthogonal signs (V + H, +th and -th)
            for op in (0, 4, 6, 7):
                oa, ow, oh = d4_transform(arr, sw, sh, op)
                th_m = math.degrees(float(np.mean(oa[:, 2])))
                asig = (c, round(ow, 2), round(oh, 2), round(th_m, 1))
                if asig in seen_ana:
                    continue
                seen_ana.add(asig)
                lib.append({
                    "name": f"k_c{c}_t{th:.0f}_r{nr}_o{op}",
                    "arr": oa,
                    "W": ow,
                    "H": oh,
                    "count": len(oa),
                    "theta_deg": th_m,
                    "dn_est": max(2, c // 2),
                    "f_donor": float(f_tgt),
                })
    return lib


def corner_placements(W: float, H: float, L_tgt: float, f_tgt: float) -> list[tuple[float, float, str]]:
    """Wall/corner anchors (flush corners + subtle 0..f_tgt wall offsets)."""
    return [
        (0.0, 0.0, "BL"),
        (L_tgt - W, 0.0, "BR"),
        (0.0, L_tgt - H, "TL"),
        (L_tgt - W, L_tgt - H, "TR"),
    ]


def _puzzle_worker(job: tuple[str, int, str, list[float], int, bool, str]) -> dict:
    store_dir_s, n, atlas_s, deltas, max_polish, dry_run, work_dir_s = job
    cur_l, cur_sqs = load_store_packing(Path(store_dir_s), n)
    m = int(math.floor(cur_l))
    f_cur = cur_l - m
    need_extra = n - m * m
    atlas = json.loads(Path(atlas_s).read_text(encoding="utf-8"))["modules"]

    # Build library once around f_cur
    lib = build_slab_library(atlas, f_cur, m)
    # Partition into certified donor modules vs analytical Karimi-Ryu slabs so donors are never evicted
    donors_big = [s for s in lib if s["name"].startswith("d") and s["count"] >= 70]
    ana_big = [s for s in lib if s["name"].startswith("k") and s["count"] >= 70]
    donors_small = [s for s in lib if s["name"].startswith("d") and 15 <= s["count"] <= 165]
    ana_small = [s for s in lib if s["name"].startswith("k") and 15 <= s["count"] <= 165]
    donors_big.sort(key=lambda s: (-s["dn_est"], abs(s["H"] - s["W"]), s["count"]))
    ana_big.sort(key=lambda s: (-s["dn_est"], abs(s["H"] - s["W"]), s["count"]))
    donors_small.sort(key=lambda s: (-s["dn_est"], s["count"]))
    ana_small.sort(key=lambda s: (-s["dn_est"], s["count"]))

    # Deduplicate by (round(W,1), round(H,1), sign(theta)) keeping donors + analytical
    # Sort donors by f-closeness to target first so regime-matched slabs are never evicted!
    donors_big.sort(key=lambda s: (abs(s["f_donor"] - f_cur), -s["dn_est"], abs(s["H"] - s["W"]), s["count"]))
    donors_small.sort(key=lambda s: (abs(s["f_donor"] - f_cur), -s["dn_est"], s["count"]))

    def dedup(lst: list[dict], cap: int) -> list[dict]:
        out = []
        seen = set()
        for s in lst:
            k = (round(s["W"], 1), round(s["H"], 1), 1 if s["theta_deg"] >= 0 else -1)
            if k in seen:
                continue
            seen.add(k)
            out.append(s)
            if len(out) >= cap:
                break
        return out

    big_u = dedup(donors_big, 36) + dedup(ana_big, 20)
    small_u = dedup(donors_small, 32) + dedup(ana_small, 18)

    # Separate single-slab vs 2-slab disjoint pair budgets so 1s never starve pairs!
    single_seeds: list[tuple[float, float, float, str, np.ndarray, str]] = []
    pair_seeds: list[tuple[float, float, float, str, np.ndarray, str]] = []
    seen_seed_tags: set[str] = set()
    split_hits = 0
    milp_hits = 0
    t_search = time.time()
    max_search_sec = 40.0

    for delta in deltas:
        if time.time() - t_search > max_search_sec and pair_seeds:
            break
        L_tgt = cur_l - delta
        f_tgt = L_tgt - m
        if f_tgt <= 0.02 or f_tgt >= 0.99:
            continue
        milp_calls_delta = 0
        # 1) Single-slab candidates (582 / 447 style) — capped tightly at <= 4 collected, <= 2 polished
        if len(single_seeds) < 4:
            s_calls = 0
            for s1 in big_u[:14]:
                if s_calls >= 14 or len(single_seeds) >= 4 or (time.time() - t_search > max_search_sec):
                    break
                if abs(s1["f_donor"] - f_tgt) > 0.09:
                    continue
                if s1["dn_est"] < need_extra - 2:
                    continue
                if s1["W"] > L_tgt + 0.005 or s1["H"] > L_tgt + 0.005:
                    continue
                a1 = s1["arr"].copy()
                need_up = n - len(a1)
                if need_up < 0:
                    continue
                s_calls += 1
                res = solve_upright_core(m, L_tgt, a1, need_up, eps_seed=0.12, use_milp_if_short=28, milp_time_limit=0.15)
                if res is not None:
                    up_xy, max_o, sum_o, meth = res
                    if "milp" in meth:
                        milp_hits += 1
                    else:
                        split_hits += 1
                    full = np.vstack([a1, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                    tag = f"1s_{s1['name']}_d{delta:.3f}_{meth}"
                    single_seeds.append((max_o, sum_o, L_tgt, tag, full, meth))

        # 2) Disjoint pair candidates (M_X, M_Y): tightly f-matched donors first!
        pair_queue = []
        for i1, s1 in enumerate(big_u):
            if s1["W"] > L_tgt + 0.005 or s1["H"] > L_tgt + 0.005:
                continue
            for i2, s2 in enumerate(small_u):
                dn_tot = s1["dn_est"] + s2["dn_est"]
                if dn_tot < need_extra - 5:
                    continue
                if s2["W"] > L_tgt + 0.005 or s2["H"] > L_tgt + 0.005:
                    continue
                both_donor = (1 if s1["name"].startswith("d") else 0) + (1 if s2["name"].startswith("d") else 0)
                f_err = abs(s1["f_donor"] - f_tgt) + abs(s2["f_donor"] - f_tgt)
                pair_queue.append((f_err > 0.08, -both_donor, round(f_err, 4), abs(dn_tot - need_extra), i1, i2))
        pair_queue.sort()

        seen_pair_sigs: set[tuple[str, str]] = set()
        for _, _, _, _, i1, i2 in pair_queue:
            if len(pair_seeds) >= 32 or milp_calls_delta >= 220 or (time.time() - t_search > max_search_sec):
                break
            s1, s2 = big_u[i1], small_u[i2]
            if (s1["name"], s2["name"]) in seen_pair_sigs:
                continue
            w1, h1 = s1["W"], s1["H"]
            w2, h2 = s2["W"], s2["H"]
            a1_base = s1["arr"]
            a1_anchors = [(0.0, 0.0, "BL")]
            if L_tgt - w1 >= 1.5 and w1 > h1:
                a1_anchors.append((L_tgt - w1, 0.0, "BR"))
            if s1["name"].startswith("d") and s1["count"] >= 110 and L_tgt - w1 >= 4.5 and L_tgt - h1 >= 10.0:
                a1_anchors.append((L_tgt - w1 - 0.71, 1.0, "BI"))
            found_for_pair = False
            for a1x, a1y, a1c in a1_anchors:
                if found_for_pair or milp_calls_delta >= 220 or (time.time() - t_search > max_search_sec):
                    break
                for ox, oy, cname in (
                    (L_tgt - w2, L_tgt - h2, "TR"),
                    (0.0, L_tgt - h2, "TL"),
                    (L_tgt - w2, 0.0, "BR"),
                ):
                    if a1c == cname:
                        continue
                    if (ox < a1x + w1 - 0.35 and ox + w2 > a1x + 0.35) and (oy < a1y + h1 - 0.35 and oy + h2 > a1y + 0.35):
                        continue
                    a1 = a1_base.copy()
                    a1[:, 0] += a1x
                    a1[:, 1] += a1y
                    a2 = s2["arr"].copy()
                    a2[:, 0] += ox
                    a2[:, 1] += oy
                    pm = pair_sat_overlap_matrix(a1, a2)
                    p_max = float(np.max(pm)) if pm.size else 0.0
                    if p_max > 0.025:
                        continue
                    need_up = n - len(a1) - len(a2)
                    if need_up < 0 or need_up > m * m:
                        continue
                    sig = f"{s1['name']}@{a1c}|{s2['name']}@{cname}|{delta:.3f}"
                    if sig in seen_seed_tags:
                        continue
                    seen_seed_tags.add(sig)
                    tilted = np.vstack([a1, a2])
                    milp_calls_delta += 1
                    res = solve_upright_core(
                        m, L_tgt, tilted, need_up,
                        eps_seed=0.12, use_milp_if_short=40, milp_time_limit=0.15,
                    )
                    if res is None:
                        continue
                    up_xy, max_o, sum_o, meth = res
                    max_all = max(max_o, p_max)
                    sum_all = sum_o + float(np.sum(pm))
                    if "milp" in meth:
                        milp_hits += 1
                    else:
                        split_hits += 1
                    full = np.vstack([tilted, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                    tag = f"{s1['name']}@{a1c}+{s2['name']}@{cname}_d{delta:.3f}_{meth}"
                    pair_seeds.append((max_all, sum_all, L_tgt, tag, full, meth))
                    seen_pair_sigs.add((s1["name"], s2["name"]))
                    found_for_pair = True
                    break

    # Rank and diversify: >= 8 slots reserved for 2-slab disjoint pairs, <= 2 for 1-slab!
    single_seeds.sort(key=lambda t: (round(t[0], 4), t[2], t[1]))
    pair_seeds.sort(key=lambda t: (round(t[0], 4), t[2], t[1]))
    chosen: list[tuple[float, float, float, str, np.ndarray, str]] = []
    seen_pair_prefix: set[str] = set()
    max_pairs = max(0, max_polish - min(2, len(single_seeds)))
    for item in pair_seeds:
        pref = item[3].rsplit("_d", 1)[0]
        if pref in seen_pair_prefix:
            continue
        seen_pair_prefix.add(pref)
        chosen.append(item)
        if len(chosen) >= max_pairs:
            break
    for item in single_seeds:
        if len(chosen) >= max_polish:
            break
        pref = item[3].rsplit("_d", 1)[0]
        if pref in seen_pair_prefix:
            continue
        seen_pair_prefix.add(pref)
        chosen.append(item)
    # Top up with extra pairs if single_seeds was empty or small
    if len(chosen) < max_polish:
        for item in pair_seeds:
            if len(chosen) >= max_polish:
                break
            pref = item[3].rsplit("_d", 1)[0]
            if pref in seen_pair_prefix:
                continue
            seen_pair_prefix.add(pref)
            chosen.append(item)
    valid_seeds = pair_seeds + single_seeds

    out = {
        "n": n,
        "cur_l": cur_l,
        "lib_big": len(big_u),
        "lib_small": len(small_u),
        "n_valid": len(valid_seeds),
        "n_pairs": len(pair_seeds),
        "n_single": len(single_seeds),
        "split_hits": split_hits,
        "milp_hits": milp_hits,
        "seeds": [
            {"tag": t[3], "max_ov": t[0], "sum_ov": t[1], "L_tgt": t[2], "meth": t[5]}
            for t in chosen
        ],
        "pol_ok": 0,
        "best_l": None,
        "best_dl": None,
        "best_tag": "",
        "best_sqs": None,
    }
    if dry_run or not chosen:
        return out

    work_dir = Path(work_dir_s)
    best_l = 1e9
    best_tag = ""
    best_sqs = None
    for idx, (max_o, sum_o, L_tgt, tag, full, meth) in enumerate(chosen):
        sqs = [(float(row[0]), float(row[1]), float(row[2])) for row in full]
        seed_i = 41200 + n * 41 + idx * 7
        # 1) Soft aspect-ratio quench (NO --soft-compress, which blew up s by +11..+13 in Stage 1A!)
        fq_args = [
            "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i), "--finish", "--deadline", "30",
        ]
        res = run_fq_quench(sqs, fq_args, work_dir, f"c41s2_{n}_{idx}_sf_{os.getpid()}", timeout=60.0)
        if res is not None:
            out["pol_ok"] += 1
            l_out, out_sqs = res
            if l_out < best_l:
                best_l, best_tag, best_sqs = l_out, f"{tag}_sf", out_sqs
        # 2) Direct ALM+SLP pass only on ultra-clean seeds (max_o < 0.015)
        if max_o < 0.015:
            fq_rigid = ["--loosen", "1.008", "--mu-max", "1e4", "--finish", "--deadline", "25"]
            res2 = run_fq_quench(sqs, fq_rigid, work_dir, f"c41s2_{n}_{idx}_rg_{os.getpid()}", timeout=50.0)
            if res2 is not None:
                out["pol_ok"] += 1
                l_out2, out_sqs2 = res2
                if l_out2 < best_l:
                    best_l, best_tag, best_sqs = l_out2, f"{tag}_rg", out_sqs2

    if best_sqs is not None:
        out["best_l"] = best_l
        out["best_dl"] = best_l - cur_l
        out["best_tag"] = best_tag
        if best_l < cur_l - 1e-11:
            out["best_sqs"] = best_sqs
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 41 Stage 2: Disjoint staircase-rod + HiGHS MILP constructor")
    ap.add_argument("--build-atlas", action="store_true", help="Harvest certified module atlas from store")
    ap.add_argument("--ns", default="", help="Comma-separated target ns (default: WAVE1_TARGETS)")
    ap.add_argument("--deltas", default="0.002,0.006,0.011")
    ap.add_argument("--max-polish", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dry-run", action="store_true", help="Only construct & report MILP seeds (no fq polish)")
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    if args.build_atlas or not ATLAS_PATH.exists():
        harvest_module_atlas(store_dir, ATLAS_PATH)
        if args.build_atlas and not args.ns and not args.dry_run:
            return 0

    targets = (
        [int(x.strip()) for x in args.ns.split(",") if x.strip()]
        if args.ns.strip()
        else list(WAVE1_TARGETS)
    )
    deltas = [float(x.strip()) for x in args.deltas.split(",") if x.strip()]
    store = BestStore(store_dir)
    manifest = json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))
    start_score = float(manifest["total_score"])

    print(
        f"CYCLE 41 [STAGE 2] DISJOINT-SLAB MILP START | targets={len(targets)} "
        f"deltas={deltas} max_polish={args.max_polish} dry_run={args.dry_run} "
        f"workers={args.workers} start_score={start_score:.10f}",
        flush=True,
    )
    t0 = time.time()
    total_wins = 0
    total_invalid = 0
    best_cand: dict[int, tuple[float, str, list]] = {}

    with tempfile.TemporaryDirectory(prefix="c41s2_") as tmp_dir:
        jobs = [
            (str(store_dir), n, str(ATLAS_PATH), deltas, args.max_polish, args.dry_run, tmp_dir)
            for n in targets
        ]
        n_workers = min(args.workers, len(jobs))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for fut in as_completed([ex.submit(_puzzle_worker, j) for j in jobs]):
                r = fut.result()
                n = r["n"]
                bdl_s = f"{r['best_dl']:+.5f}" if r["best_dl"] is not None else "   None"
                top_seed = r["seeds"][0] if r["seeds"] else None
                ov_s = f"min_ov={top_seed['max_ov']:.4f}" if top_seed else "no_seed"
                print(
                    f"  n={n:4d} lib=({r['lib_big']:2d},{r['lib_small']:2d}) "
                    f"valid={r['n_valid']:2d} (p={r.get('n_pairs',0)},1s={r.get('n_single',0)},ch={len(r['seeds'])}) "
                    f"(split={r['split_hits']},milp={r['milp_hits']}) "
                    f"{ov_s} pol={r['pol_ok']:2d} best_dL={bdl_s} {r['best_tag']}",
                    flush=True,
                )
                if r["best_sqs"] is not None:
                    best_cand[n] = (r["best_l"], r["best_tag"], r["best_sqs"])

        if best_cand and not args.dry_run:
            jp = Path(tmp_dir) / "c41_s2_cands.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c41_s2_{tag}")
            res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins = int(res.get("accepted", res.get("improved", 0)))
            total_invalid = int(res.get("invalid", 0))
            if total_invalid > 0:
                print(f"ABORT: invalid={total_invalid}!", flush=True)
                return 2
            if total_wins > 0:
                cl_path = Path("/tmp/c41_s2_closure.jsonl")
                cl_path.unlink(missing_ok=True)
                env = os.environ.copy()
                env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                subprocess.run(
                    [RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)],
                    env=env, cwd=str(ROOT), check=True,
                )
                if cl_path.exists() and cl_path.stat().st_size > 0:
                    cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                    cw = int(cres.get("accepted", cres.get("improved", 0)))
                    ci = int(cres.get("invalid", 0))
                    total_wins += cw
                    total_invalid += ci
                    cl_path.unlink(missing_ok=True)
                    if ci > 0:
                        return 2

    end_score = float(json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))["total_score"])
    print(
        f"CYCLE 41 [STAGE 2] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={end_score - start_score:+.6e} "
        f"score={end_score:.10f} gap50={end_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
