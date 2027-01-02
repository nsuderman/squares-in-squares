#!/usr/bin/env python3
"""Cycle 50 Step 2: Geometric Band-Grafting, Arm-Chirality Flip & Core-Preserving Peel.

Three genuinely new geometric operators (all outputs strictly certified with
`require_float64_roundtrip=True` and `invalid == 0`):
  Mode 1: Tilted-core-preserving peel on the k^2+1 ladder (401,530,577,677,730,785,842,901)
          plus perimeter L-peel from strictly tighter larger k_d^2+1 donors.
  Mode 2: Connected tilted-arm chirality flip ("Flipped Arms") & single-handed donor
          block transplant on Top-35 oracle gaps.
  Mode 3: Two-parent geometric grafting (A (+) B -> n) snapped to upright fault lines
          on Top-35 oracle gaps.
Heals top raw seeds via BOTH direct CPU `fq` (rigid a0=0.06 & soft a0=0.14) and
GPU-0 `cuda/gpu_harden --batch` -> `fq --soft-a0 0.08`.
"""
from __future__ import annotations

import argparse
import csv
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
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c46_gpu_harden_campaign import norm_sqs_to_box, run_gpu_harden_batch  # type: ignore
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0267936284
K2P1_TARGETS = [401, 530, 577, 677, 730, 785, 842, 901]


def load_top_oracle_gaps(k: int = 35) -> list[int]:
    p = ROOT / "scratch/gap_table.csv"
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["gap_score"]), int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def exact_side_shift(arr: np.ndarray) -> tuple[float, np.ndarray]:
    he = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    mx = float(np.min(arr[:, 0] - he))
    my = float(np.min(arr[:, 1] - he))
    Mx = float(np.max(arr[:, 0] + he))
    My = float(np.max(arr[:, 1] + he))
    out = arr.copy()
    out[:, 0] -= mx
    out[:, 1] -= my
    return max(Mx - mx, My - my), out


def dihedral(arr: np.ndarray, L: float, sym: int) -> np.ndarray:
    """Apply dihedral symmetry 0..7 to [N, 3] (x, y, rad) inside [0, L]^2."""
    out = arr.copy()
    if sym & 4:
        out[:, 0], out[:, 1] = out[:, 1].copy(), out[:, 0].copy()
        out[:, 2] = 0.5 * math.pi - out[:, 2]
    if sym & 1:
        out[:, 0] = L - out[:, 0]
        out[:, 2] = -out[:, 2]
    if sym & 2:
        out[:, 1] = L - out[:, 1]
        out[:, 2] = -out[:, 2]
    out[:, 2] = np.mod(out[:, 2], 0.5 * math.pi)
    return out


def is_tilted_mask(arr: np.ndarray, deg_thr: float = 1.5) -> np.ndarray:
    d = np.mod(np.degrees(arr[:, 2]), 90.0)
    return np.minimum(d, 90.0 - d) >= deg_thr


def fill_upright_slots(fixed: np.ndarray, need: int, L: float) -> tuple[np.ndarray, float] | None:
    """Pick the `need` cleanest upright 0-deg grid slots against `fixed` across 4 phase offsets."""
    if need <= 0:
        if need == 0:
            pm = c41.pair_sat_overlap_matrix(fixed, fixed)
            np.fill_diagonal(pm, 0.0)
            return fixed, float(np.sum(pm) * 0.5 + 10.0 * np.max(pm) if pm.size else 0.0)
        return None
    f_val = L - math.floor(L)
    if f_val < 0.0:
        f_val = 0.0
    phases = sorted({0.0, round(f_val, 6)})
    # Precompute fixed bbox radius
    best_res: tuple[np.ndarray, float] | None = None
    max_idx = int(math.floor(L)) + 1
    for ox in phases:
        for oy in phases:
            xs = np.array([ox + 0.5 + i for i in range(max_idx) if 0.5 - 1e-6 <= ox + 0.5 + i <= L - 0.5 + 1e-6])
            ys = np.array([oy + 0.5 + j for j in range(max_idx) if 0.5 - 1e-6 <= oy + 0.5 + j <= L - 0.5 + 1e-6])
            if len(xs) * len(ys) < need:
                continue
            gx, gy = np.meshgrid(xs, ys, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)])
            if len(fixed) > 0:
                pm = c41.pair_sat_overlap_matrix(pts, fixed)
                cost = np.sum(pm, axis=1) + 2.5 * np.max(pm, axis=1)
            else:
                cost = np.zeros(len(pts), dtype=np.float64)
            order = np.argsort(cost)
            chosen = pts[order[:need]]
            c_sum = float(np.sum(cost[order[:need]]))
            c_max = float(np.max(cost[order[:need]])) if need > 0 else 0.0
            score = c_sum + 8.0 * c_max
            if best_res is None or score < best_res[1]:
                full = np.vstack([fixed, chosen]) if len(fixed) > 0 else chosen
                best_res = (full, score)
    return best_res


def quick_overlap_score(arr: np.ndarray, L: float) -> float:
    pm = c41.pair_sat_overlap_matrix(arr, arr)
    np.fill_diagonal(pm, 0.0)
    he = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    wall = (
        np.maximum(0.0, he - arr[:, 0])
        + np.maximum(0.0, arr[:, 0] - (L - he))
        + np.maximum(0.0, he - arr[:, 1])
        + np.maximum(0.0, arr[:, 1] - (L - he))
    )
    return float(0.5 * np.sum(pm) + 12.0 * np.max(pm) + 5.0 * np.sum(wall) + 15.0 * np.max(wall))


def arr_to_sqs(arr: np.ndarray) -> list[tuple[float, float, float]]:
    return [(float(r[0]), float(r[1]), float(r[2])) for r in arr]


def build_mode1_peel(store_dir: Path, n: int, cur_l: float, manifest: dict) -> list[tuple[str, float, float, list]]:
    """Tilted-core-preserving peel & perimeter L-peel for k^2+1 targets."""
    k = math.isqrt(n)
    cands: list[tuple[str, float, float, list]] = []
    entries = manifest["puzzles"]
    cur_f = cur_l - math.floor(cur_l)
    donors = []
    for k_d in range(k + 1, 32):
        for rem_d in (1, 2):
            nd = k_d * k_d + rem_d
            if nd > 1000 or str(nd) not in entries:
                continue
            ld = float(entries[str(nd)]["L_str"])
            fd = ld - math.floor(ld)
            if fd < cur_f - 1e-4 or (rem_d == 1 and k_d <= k + 3 and fd < cur_f + 0.020):
                donors.append((fd, nd, k_d, ld))
    donors.sort()

    seen_d = set()
    for fd, nd, k_d, ld in donors[:6]:
        if nd in seen_d:
            continue
        seen_d.add(nd)
        _, sqs_d = load_store_packing(store_dir, nd)
        arr_d = np.array(sqs_d, dtype=np.float64)
        ld_exact, arr_d = exact_side_shift(arr_d)
        Lt = min(cur_l, ld_exact - (k_d - k))
        if Lt < k + 0.45:
            Lt = cur_l - 0.001

        # (a) Tilted-core-preserving peel
        tm = is_tilted_mask(arr_d, 1.5)
        T = arr_d[tm].copy()
        if 10 <= len(T) <= n - 10:
            x0, y0, x1, y1 = c41.mod_bbox(T)
            tw, th = x1 - x0, y1 - y0
            T[:, 0] -= x0
            T[:, 1] -= y0
            if tw <= Lt + 0.30 and th <= Lt + 0.30:
                T_variants = [("all", T)]
                # Also try trimming 1..3 outermost tilted squares on longest span
                if tw > Lt - 0.05 or th > Lt - 0.05:
                    for trim in (1, 2, 3):
                        if len(T) - trim < 10:
                            break
                        if tw >= th:
                            order = np.argsort(T[:, 0])
                            sub_a = T[order[trim:]].copy()
                            sub_b = T[order[:-trim]].copy()
                        else:
                            order = np.argsort(T[:, 1])
                            sub_a = T[order[trim:]].copy()
                            sub_b = T[order[:-trim]].copy()
                        for sname, sub in ((f"tL{trim}", sub_a), (f"tR{trim}", sub_b)):
                            sx0, sy0, _, _ = c41.mod_bbox(sub)
                            sub[:, 0] -= sx0
                            sub[:, 1] -= sy0
                            T_variants.append((sname, sub))

                for vname, Tv in T_variants:
                    vx0, vy0, vx1, vy1 = c41.mod_bbox(Tv)
                    vw, vh = vx1 - vx0, vy1 - vy0
                    if max(vw, vh) > Lt + 0.16:
                        continue
                    Tsc = Tv.copy()
                    if vw > Lt - 1e-4 or vh > Lt - 1e-4:
                        sc = (Lt - 0.002) / max(vw, vh)
                        cx, cy = 0.5 * vw, 0.5 * vh
                        Tsc[:, 0] = (Tsc[:, 0] - cx) * sc + 0.5 * vw * sc
                        Tsc[:, 1] = (Tsc[:, 1] - cy) * sc + 0.5 * vh * sc
                        vx0, vy0, vx1, vy1 = c41.mod_bbox(Tsc)
                        Tsc[:, 0] -= vx0
                        Tsc[:, 1] -= vy0
                        vw, vh = vx1 - vx0, vy1 - vy0
                    anchors = [
                        ("BL", 0.0, 0.0),
                        ("BR", max(0.0, Lt - vw), 0.0),
                        ("TL", 0.0, max(0.0, Lt - vh)),
                        ("TR", max(0.0, Lt - vw), max(0.0, Lt - vh)),
                        ("C", 0.5 * max(0.0, Lt - vw), 0.5 * max(0.0, Lt - vh)),
                    ]
                    need = n - len(Tsc)
                    for aname, ax, ay in anchors:
                        Tp = Tsc.copy()
                        Tp[:, 0] += ax
                        Tp[:, 1] += ay
                        res = fill_upright_slots(Tp, need, Lt)
                        if res is None:
                            continue
                        full, _ = res
                        sc_ov = quick_overlap_score(full, Lt)
                        cands.append((f"m1_core_{nd}_{vname}_{aname}", sc_ov, Lt, arr_to_sqs(full)))

        # (b) Perimeter L-peel
        for ox in (0.0, 0.5, 1.0, max(0.0, ld_exact - Lt)):
            for oy in (0.0, 0.5, 1.0, max(0.0, ld_exact - Lt)):
                inside = (
                    (arr_d[:, 0] >= ox + 0.40) & (arr_d[:, 0] <= ox + Lt - 0.40)
                    & (arr_d[:, 1] >= oy + 0.40) & (arr_d[:, 1] <= oy + Lt - 0.40)
                )
                sub = arr_d[inside].copy()
                sub[:, 0] -= ox
                sub[:, 1] -= oy
                if abs(len(sub) - n) > 4:
                    continue
                if len(sub) > n:
                    # Drop outermost upright squares first, else highest overlap
                    pm = c41.pair_sat_overlap_matrix(sub, sub)
                    np.fill_diagonal(pm, 0.0)
                    tm_s = is_tilted_mask(sub, 1.5)
                    ov_s = np.sum(pm, axis=1) + np.where(tm_s, -10.0, 0.0)
                    drop = np.argsort(-ov_s)[: len(sub) - n]
                    sub = np.delete(sub, drop, axis=0)
                elif len(sub) < n:
                    res = fill_upright_slots(sub, n - len(sub), Lt)
                    if res is None:
                        continue
                    sub, _ = res
                sc_ov = quick_overlap_score(sub, Lt)
                cands.append((f"m1_lpeel_{nd}_{ox:.1f}_{oy:.1f}", sc_ov, Lt, arr_to_sqs(sub)))

    cands.sort(key=lambda t: t[1])
    # Deduplicate by tag prefix + rounded score
    out = []
    seen = set()
    for tag, sc_ov, Lt, sqs in cands:
        key = (tag.split("_")[2], round(sc_ov, 3))
        if key in seen:
            continue
        seen.add(key)
        out.append((tag, sc_ov, Lt, sqs))
        if len(out) >= 16:
            break
    return out


def connected_tilted_components(arr: np.ndarray, dist_thr: float = 1.45) -> list[np.ndarray]:
    tm = np.nonzero(is_tilted_mask(arr, 1.5))[0]
    if len(tm) == 0:
        return []
    sub = arr[tm, :2]
    visited = np.zeros(len(tm), dtype=bool)
    comps: list[np.ndarray] = []
    for i in range(len(tm)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(int(tm[u]))
            d2 = np.sum((sub - sub[u]) ** 2, axis=1)
            for v in np.nonzero((~visited) & (d2 < dist_thr * dist_thr))[0]:
                visited[v] = True
                stack.append(int(v))
        if len(comp) >= 8:
            comps.append(np.array(comp, dtype=np.int64))
    comps.sort(key=lambda c: -len(c))
    return comps


def build_mode2_flip(store_dir: Path, n: int, cur_l: float, manifest: dict) -> list[tuple[str, float, float, list]]:
    """Connected tilted-arm chirality flip & single-handed neighbor block transplant."""
    cands: list[tuple[str, float, float, list]] = []
    _, sqs = load_store_packing(store_dir, n)
    arr = np.array(sqs, dtype=np.float64)
    L, arr = exact_side_shift(arr)
    tm = is_tilted_mask(arr, 1.5)
    degs = np.mod(np.degrees(arr[:, 2]), 90.0)
    up_mask = ~tm

    # (a) Chirality group mirror in-place
    g_lo = np.nonzero(tm & (degs < 45.0))[0]
    g_hi = np.nonzero(tm & (degs >= 45.0))[0]
    for gname, gidx in (("glo", g_lo), ("ghi", g_hi)):
        if len(gidx) < 8:
            continue
        T_keep = arr[tm].copy()
        sel = np.isin(np.nonzero(tm)[0], gidx)
        cx_min, cy_min, cx_max, cy_max = c41.mod_bbox(T_keep[sel])
        for ax_name, flip_x in (("mx", True), ("my", False)):
            Tm = T_keep.copy()
            if flip_x:
                Tm[sel, 0] = (cx_min + cx_max) - Tm[sel, 0]
            else:
                Tm[sel, 1] = (cy_min + cy_max) - Tm[sel, 1]
            Tm[sel, 2] = np.mod(0.5 * math.pi - Tm[sel, 2], 0.5 * math.pi)
            res = fill_upright_slots(Tm, n - len(Tm), L)
            if res is not None:
                full, _ = res
                cands.append((f"m2_chir_{gname}_{ax_name}", quick_overlap_score(full, L), L, arr_to_sqs(full)))

    # (b) Spatial component mirror in-place
    comps = connected_tilted_components(arr)
    for ci, comp in enumerate(comps[:3]):
        T_keep = arr[tm].copy()
        sel = np.isin(np.nonzero(tm)[0], comp)
        cx_min, cy_min, cx_max, cy_max = c41.mod_bbox(T_keep[sel])
        for ax_name, flip_x in (("mx", True), ("my", False)):
            Tm = T_keep.copy()
            if flip_x:
                Tm[sel, 0] = (cx_min + cx_max) - Tm[sel, 0]
            else:
                Tm[sel, 1] = (cy_min + cy_max) - Tm[sel, 1]
            Tm[sel, 2] = np.mod(0.5 * math.pi - Tm[sel, 2], 0.5 * math.pi)
            res = fill_upright_slots(Tm, n - len(Tm), L)
            if res is not None:
                full, _ = res
                cands.append((f"m2_comp{ci}_{ax_name}", quick_overlap_score(full, L), L, arr_to_sqs(full)))

    # (c) Dominant chirality arm reflected across L/2 (fresh twin-arm)
    dom_idx = g_lo if len(g_lo) >= len(g_hi) else g_hi
    if 15 <= len(dom_idx) <= n // 2 - 5:
        arm = arr[dom_idx].copy()
        for ax_name, flip_x in (("tx", True), ("ty", False)):
            arm2 = arm.copy()
            if flip_x:
                arm2[:, 0] = L - arm2[:, 0]
            else:
                arm2[:, 1] = L - arm2[:, 1]
            arm2[:, 2] = np.mod(0.5 * math.pi - arm2[:, 2], 0.5 * math.pi)
            # Only keep arm2 squares not strongly overlapping arm1
            pm = c41.pair_sat_overlap_matrix(arm2, arm)
            keep2 = np.max(pm, axis=1) < 0.35
            Tnew = np.vstack([arm, arm2[keep2]])
            if len(Tnew) <= n - 10:
                res = fill_upright_slots(Tnew, n - len(Tnew), L)
                if res is not None:
                    full, _ = res
                    cands.append((f"m2_twin_{ax_name}", quick_overlap_score(full, L), L, arr_to_sqs(full)))

    # (d) Single-handed neighbor block transplant
    k = math.isqrt(n)
    rem = n - k * k
    cur_f = cur_l - math.floor(cur_l)
    entries = manifest["puzzles"]
    cand_ns = []
    for d in range(-6, 7):
        np_ = n + d
        if np_ != n and 1 <= np_ <= 1000 and str(np_) in entries:
            cand_ns.append(np_)
    for dk in (-1, 1):
        np_ = (k + dk) * (k + dk) + rem
        if np_ != n and 1 <= np_ <= 1000 and str(np_) in entries:
            cand_ns.append(np_)
    # Also known strong single-handed donors nearby
    scored_donors = []
    for np_ in set(cand_ns):
        lp = float(entries[str(np_)]["L_str"])
        fp = lp - math.floor(lp)
        if fp < cur_f + 0.015:
            scored_donors.append((fp, np_, lp))
    scored_donors.sort()

    for _, np_, lp in scored_donors[:6]:
        _, sqs_p = load_store_packing(store_dir, np_)
        arr_p = np.array(sqs_p, dtype=np.float64)
        Lp, arr_p = exact_side_shift(arr_p)
        tmp = is_tilted_mask(arr_p, 1.5)
        Tp = arr_p[tmp].copy()
        if len(Tp) < 12 or len(Tp) > n - 12:
            continue
        dp = np.mod(np.degrees(Tp[:, 2]), 90.0)
        frac_lo = float(np.mean(dp < 45.0))
        is_single = (frac_lo > 0.80 or frac_lo < 0.20)
        if not is_single and lp > cur_l - 0.005:
            continue
        x0, y0, x1, y1 = c41.mod_bbox(Tp)
        tw, th = x1 - x0, y1 - y0
        if tw > L + 0.25 or th > L + 0.25:
            continue
        Tp[:, 0] -= x0
        Tp[:, 1] -= y0
        if tw > L - 0.002 or th > L - 0.002:
            sc = (L - 0.003) / max(tw, th)
            Tp[:, 0] *= sc
            Tp[:, 1] *= sc
            x0, y0, x1, y1 = c41.mod_bbox(Tp)
            Tp[:, 0] -= x0
            Tp[:, 1] -= y0
            tw, th = x1 - x0, y1 - y0
        for aname, ax, ay in (("BL", 0.0, 0.0), ("TR", max(0.0, L - tw), max(0.0, L - th))):
            Tt = Tp.copy()
            Tt[:, 0] += ax
            Tt[:, 1] += ay
            res = fill_upright_slots(Tt, n - len(Tt), L)
            if res is not None:
                full, _ = res
                cands.append((f"m2_xpl_{np_}_{aname}", quick_overlap_score(full, L), L, arr_to_sqs(full)))

    cands.sort(key=lambda t: t[1])
    return cands[:12]


def find_fault_cut(arr: np.ndarray, L: float, axis: int, target_c: float, window: float = 1.6) -> float:
    tm = is_tilted_mask(arr, 1.5)
    t_coords = arr[tm, axis]
    best_c = target_c
    best_cnt = 10**9
    for c in np.linspace(max(2.0, target_c - window), min(L - 2.0, target_c + window), 13):
        cnt = int(np.sum(np.abs(t_coords - c) < 0.65))
        if cnt < best_cnt:
            best_cnt = cnt
            best_c = float(c)
    return best_c


def build_mode3_graft(store_dir: Path, n: int, cur_l: float, manifest: dict) -> list[tuple[str, float, float, list]]:
    """Two-parent geometric grafting A (+) B -> n snapped to clean upright fault lines."""
    k = math.isqrt(n)
    cur_f = cur_l - math.floor(cur_l)
    entries = manifest["puzzles"]
    pool = []
    for np_ in range(max(100, (k - 2) * (k - 2)), min(1000, (k + 3) * (k + 3)) + 1):
        if str(np_) not in entries:
            continue
        kn = math.isqrt(np_)
        if abs(kn - k) > 2:
            continue
        lp = float(entries[str(np_)]["L_str"])
        fp = lp - math.floor(lp)
        if fp < cur_f + 0.020:
            pool.append((fp, abs(np_ - n), np_, lp))
    pool.sort()
    # Pick up to 8 diverse donors (always include self as donor 0 for self-dihedral grafting)
    donor_ids = [n]
    for _, _, np_, _ in pool:
        if np_ not in donor_ids:
            donor_ids.append(np_)
        if len(donor_ids) >= 8:
            break
    donors = []
    for np_ in donor_ids:
        _, sqs_p = load_store_packing(store_dir, np_)
        Lp, arr_p = exact_side_shift(np.array(sqs_p, dtype=np.float64))
        donors.append((np_, Lp, arr_p))

    cands: list[tuple[str, float, float, list]] = []
    # Pair (A, B) with varied dihedral orientations
    rng = np.random.default_rng(n * 10007 + 50)
    pairs = []
    for i in range(len(donors)):
        # Self-dihedral graft
        pairs.append((i, i, 0, 1))
        pairs.append((i, i, 0, 4))
        for j in range(i + 1, len(donors)):
            pairs.append((i, j, int(rng.integers(0, 8)), int(rng.integers(0, 8))))
    pairs = pairs[:28]

    for ai, bi, sa, sb in pairs:
        na, La, A0 = donors[ai]
        nb, Lb, B0 = donors[bi]
        fa = La - math.floor(La)
        fb = Lb - math.floor(Lb)
        Lt = min(cur_l, math.floor(cur_l) + 0.5 * (fa + fb) + 0.005)
        if Lt < k + 0.35:
            Lt = cur_l
        A = dihedral(A0, La, sa)
        B = dihedral(B0, Lb, sb)
        # Align B to right/top edge of target box Lt
        for axis in (0, 1):
            B_sh = B.copy()
            B_sh[:, axis] += (Lt - Lb)
            other = 1 - axis
            if abs(Lb - Lt) > 0.02:
                B_sh[:, other] *= (Lt / Lb)
            if abs(La - Lt) > 0.02:
                A_sh = A.copy()
                A_sh[:, other] *= (Lt / La)
            else:
                A_sh = A
            for frac_c in (0.35, 0.50, 0.65):
                cut = find_fault_cut(A_sh, Lt, axis, frac_c * Lt)
                partA = A_sh[A_sh[:, axis] < cut]
                partB = B_sh[B_sh[:, axis] >= cut]
                # Keep inside box
                partA = partA[(partA[:, 0] >= 0.45) & (partA[:, 0] <= Lt - 0.45) & (partA[:, 1] >= 0.45) & (partA[:, 1] <= Lt - 0.45)]
                partB = partB[(partB[:, 0] >= 0.45) & (partB[:, 0] <= Lt - 0.45) & (partB[:, 1] >= 0.45) & (partB[:, 1] <= Lt - 0.45)]
                comb = np.vstack([partA, partB]) if (len(partA) and len(partB)) else (partA if len(partA) else partB)
                if len(comb) == 0 or abs(len(comb) - n) > 12:
                    continue
                if len(comb) > n:
                    extra = len(comb) - n
                    near = np.abs(comb[:, axis] - cut) < 2.2
                    nidx = np.nonzero(near)[0]
                    if len(nidx) < extra:
                        nidx = np.arange(len(comb))
                    sub = comb[nidx]
                    pm = c41.pair_sat_overlap_matrix(sub, comb)
                    # Subtract self
                    for li, gi in enumerate(nidx):
                        pm[li, gi] = 0.0
                    tm_s = is_tilted_mask(sub, 1.5)
                    # Prefer dropping overlapping upright squares near seam
                    pen_drop = np.sum(pm, axis=1) + 2.0 * np.max(pm, axis=1) - np.where(tm_s, 1.2, 0.0)
                    drop_loc = np.argsort(-pen_drop)[:extra]
                    drop_glob = nidx[drop_loc]
                    comb = np.delete(comb, drop_glob, axis=0)
                elif len(comb) < n:
                    res = fill_upright_slots(comb, n - len(comb), Lt)
                    if res is None:
                        continue
                    comb, _ = res
                sc_ov = quick_overlap_score(comb, Lt)
                cands.append((f"m3_{na}s{sa}_{nb}s{sb}_a{axis}c{int(frac_c*100)}", sc_ov, Lt, arr_to_sqs(comb)))

    cands.sort(key=lambda t: t[1])
    out = []
    seen = set()
    for tag, sc_ov, Lt, sqs in cands:
        key = round(sc_ov, 3)
        if key in seen:
            continue
        seen.add(key)
        out.append((tag, sc_ov, Lt, sqs))
        if len(out) >= 16:
            break
    return out


def _seed_builder_worker(job: tuple[str, int, str]) -> dict:
    store_dir_s, n, mode = job
    store_dir = Path(store_dir_s)
    manifest = load_manifest(store_dir)
    cur_l = float(manifest["puzzles"][str(n)]["L_str"])
    seeds = []
    if mode in ("all", "m1") and n in K2P1_TARGETS:
        seeds.extend(build_mode1_peel(store_dir, n, cur_l, manifest))
    if mode in ("all", "m2"):
        seeds.extend(build_mode2_flip(store_dir, n, cur_l, manifest))
    if mode in ("all", "m3"):
        seeds.extend(build_mode3_graft(store_dir, n, cur_l, manifest))
    # Cap per target per mode already done; keep best 20 overall for healing
    seeds.sort(key=lambda t: t[1])
    return {"n": n, "cur_l": cur_l, "seeds": seeds[:20]}


def _fq_worker(job: tuple[int, str, list, float, float, int, str]) -> dict:
    n, tag, sqs, cur_l, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c50gf_{n}_{seed_i}_{os.getpid()}", timeout=60.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 50 Step 2: Graft, Chirality Flip & Core-Preserving Peel")
    ap.add_argument("--top-oracle", type=int, default=35)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--mode", default="all", choices=["all", "m1", "m2", "m3"])
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    top_ns = load_top_oracle_gaps(args.top_oracle)
    targets = sorted(set(top_ns) | set(K2P1_TARGETS)) if args.mode == "all" else (
        K2P1_TARGETS if args.mode == "m1" else top_ns
    )
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 50 [GRAFT+FLIP+PEEL] START | mode={args.mode} targets={len(targets)} "
        f"gpu={not args.no_gpu} start_score={start_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c50_gf_") as tmp_s:
        tmp_dir = Path(tmp_s)
        # 1. Build geometric seeds in parallel
        t_gen = time.time()
        seed_bundles = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_seed_builder_worker, (str(store_dir), n, args.mode)) for n in targets]
            for f in as_completed(futs):
                seed_bundles.append(f.result())
        seed_bundles.sort(key=lambda b: b["n"])
        tot_seeds = sum(len(b["seeds"]) for b in seed_bundles)
        print(f"[seed gen] {tot_seeds} seeds across {len(seed_bundles)} targets in {time.time() - t_gen:.1f}s", flush=True)

        # 2. Build FQ jobs (direct rigid-soft a0=0.06 & soft a0=0.14 on top seeds) + GPU harden batch
        fq_jobs: list[tuple[int, str, list, float, float, int, str]] = []
        gpu_kept = 0
        gpu_time = 0.0
        for b in seed_bundles:
            n = b["n"]
            cur_l = b["cur_l"]
            seeds = b["seeds"]
            if not seeds:
                continue
            # Top 8 per target -> direct fq at a0=0.06 and a0=0.14 (skip dup for >12)
            for idx, (tag, sc_ov, Lt, sqs) in enumerate(seeds[:12]):
                fq_jobs.append((n, f"d06_{tag}", sqs, cur_l, 0.06, 5000 + n * 31 + idx, tmp_s))
                if idx < 6:
                    fq_jobs.append((n, f"d14_{tag}", sqs, cur_l, 0.14, 7000 + n * 31 + idx, tmp_s))
            # GPU-0 harden batch on top 8 seeds
            if not args.no_gpu:
                gh_seeds = [(tag, norm_sqs_to_box(sqs)[1]) for tag, _, _, sqs in seeds[:8]]
                s0 = min(cur_l, max(Lt for _, _, Lt, _ in seeds[:8]))
                surv, wt = run_gpu_harden_batch(n, s0, gh_seeds, reps_per_seed=12, n_out=4, seed_u32=50000 + n, work_dir=tmp_dir)
                gpu_time += wt
                gpu_kept += len(surv)
                for si, (stag, sm, ovm, gsqs) in enumerate(surv):
                    fq_jobs.append((n, f"gh_{stag}", gsqs, cur_l, 0.08, 9000 + n * 31 + si, tmp_s))

        print(f"[gpu_harden] kept={gpu_kept} total_gpu_s={gpu_time:.1f}s | launching {len(fq_jobs)} fq jobs...", flush=True)

        # 3. Run FQ quenches in parallel
        ok_cnt = 0
        best_dl = 1e9
        best_tag = ""
        best_cand: dict[int, tuple[float, str, list]] = {}
        t_fq = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_fq_worker, j) for j in fq_jobs]
            done = 0
            for f in as_completed(futs):
                done += 1
                res = f.result()
                if res["ok"]:
                    ok_cnt += 1
                    dl = float(res["dl"])
                    if dl < best_dl:
                        best_dl = dl
                        best_tag = f"n={res['n']} {res['tag']}"
                    if dl < -1e-11 and res["sqs"] is not None:
                        tn = res["n"]
                        if tn not in best_cand or dl < best_cand[tn][0]:
                            best_cand[tn] = (dl, res["tag"], res["sqs"])
                            print(f"  *** HIT n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
                if done % 150 == 0 or done == len(fq_jobs):
                    print(f"  [fq {done}/{len(fq_jobs)}] ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e} ({best_tag}) elapsed={time.time()-t_fq:.0f}s", flush=True)

        # 4. Strict certified ingestion
        won_ns: list[int] = []
        if best_cand:
            jp = tmp_dir / "c50_gf.jsonl"
            for tn, (_, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c50_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", rep.get("improved", 0)))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[ingest] accepted={acc} invalid={inv} delta={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                print("ABORT: invalid > 0 in c50_graft_and_flip!", flush=True)
                return 2
            if acc > 0:
                won_ns = sorted(best_cand.keys())
                casc_w, casc_inv, cur_score = post_win_cascade(store, store_dir, won_ns, tmp_dir, args.workers, "c50gf")
                total_wins += casc_w
                total_invalid += casc_inv
                (ROOT / "scratch/c50_gf_winners.json").write_text(json.dumps(won_ns), encoding="utf-8")

    print(
        f"CYCLE 50 [GRAFT+FLIP+PEEL] DONE in {time.time() - t0:.1f}s | seeds={tot_seeds} gpu_kept={gpu_kept} "
        f"fq_ok={ok_cnt}/{len(fq_jobs)} wins={total_wins} invalid={total_invalid} "
        f"best_dL={best_dl:+.3e} ({best_tag}) delta_score={cur_score - start_score:+.3e} "
        f"total={cur_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
