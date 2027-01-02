#!/usr/bin/env python3
"""Cycle 45 Step 4: Full-Atlas Angle-Split Joint-Slab & Diverse Disjoint MILP + GPU-0 Pre-Relaxation.

Upgrades Cycle 41 Stage 2 with four structural breakthroughs:
  1. Full near-optimal champion atlas (`L - oL <= 0.0005`, `f in [0.48, 0.88]`, union `c41.DONORS`).
  2. Angle-aware connected-component splitting (`dist < 1.85` AND `|d_theta| < 9 deg`, size 15..280)
     so large touching L-arm champions (`918, 976, 741, 688, 744, 973, 737, ...`) cleanly decompose
     with preserved original wall anchors (`L/R`, `B/T`) and relative offsets.
  3. Per-donor-capped deduplication (max 2 variants per `(donor, comp_id)`, `dr==0` first) so
     no single donor family can evict the others.
  4. Mode 0 (Same-Donor Joint Multi-Slab Rod-Scaling across `k -> k±1..4`) + Mode 1 (diversified
     cross-donor 2-slab pairs with `{0, f, 1}` wall offsets) + Mode 2 (capped single-slab),
     pre-relaxed in ONE call on GPU 0 via `cuda/gpu_fq_alm --batch` (`RTX 5060 Ti` guard) and
     finished on CPU with `fq --soft-a0` (NO `--soft-compress`) -> strict `BestStore.ingest_jsonl`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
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
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0284803042
ORACLE_PATH = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
ATLAS_PATH = ROOT / "scratch/master_slab_atlas.json"
GPU_FQ_BIN = ROOT / "cuda/gpu_fq_alm"


def load_oracle_map() -> dict[int, float]:
    data = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {i + 1: float(v) for i, v in enumerate(data)}
    return {int(k): float(v["L"] if isinstance(v, dict) else v) for k, v in data.items()}


def angle_diff_mod90_abs(a1: float, a2: float) -> float:
    return abs(c41.norm_angle_mod90(a1 - a2))


def harvest_master_atlas(store_dir: Path, out_path: Path) -> dict:
    """Harvest angle-split champion modules and donor-level multi-slab constellations."""
    omap = load_oracle_map()
    manifest = load_manifest(store_dir)
    puzzles = manifest.get("puzzles", manifest.get("entries", manifest))

    donor_set = set(c41.DONORS)
    for n in range(200, 1001):
        rec = puzzles.get(str(n))
        if rec is None:
            continue
        L = float(rec["L_str"])
        f = L - math.floor(L)
        oL = omap.get(n)
        if oL is not None and (L - oL) <= 0.0005 and 0.48 <= f <= 0.88:
            donor_set.add(n)
    donor_list = sorted(donor_set)
    print(f"HARVESTING MASTER SLAB ATLAS from {len(donor_list)} champion donors...", flush=True)

    modules: list[dict] = []
    donors_meta: list[dict] = []
    seen_mod_sigs: set[tuple] = set()
    ang_tol = math.radians(9.0)

    for n in donor_list:
        L, sqs = load_store_packing(store_dir, n)
        min_x, min_y, _, _, _ = bounding_box_and_side(sqs)
        arr = np.array([(x - min_x, y - min_y, a) for x, y, a in sqs], dtype=np.float64)
        m = int(math.floor(L))
        f = L - m
        up_mask = np.array([c41.is_upright(a) for a in arr[:, 2]])
        up = arr[up_mask]
        tilted = arr[~up_mask]
        if len(tilted) == 0:
            continue

        # Angle-aware connected components: dist < 1.85 AND |d_theta_mod90| < 9 deg
        T = len(tilted)
        dx = tilted[:, 0:1] - tilted[:, 0:1].T
        dy = tilted[:, 1:2] - tilted[:, 1:2].T
        dist_ok = (dx * dx + dy * dy) < (1.85 * 1.85)
        da = np.abs(((tilted[:, 2:3] - tilted[:, 2:3].T) + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0)
        adj = dist_ok & (da < ang_tol)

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

        # Precompute donor upright occupied integer grid (for dn_est)
        occ = set()
        if len(up) > 0:
            rx = (up[:, 0] - 0.5) % 1.0
            ry = (up[:, 1] - 0.5) % 1.0
            sx = (np.abs(rx - f) < np.minimum(rx, 1.0 - rx)).astype(int)
            sy = (np.abs(ry - f) < np.minimum(ry, 1.0 - ry)).astype(int)
            ig = np.rint(up[:, 0] - 0.5 - sx * f).astype(int)
            jg = np.rint(up[:, 1] - 0.5 - sy * f).astype(int)
            occ = set(zip(ig.tolist(), jg.tolist()))

        donor_comps: list[dict] = []
        for ci, comp in enumerate(comps):
            if not (15 <= len(comp) <= 280):
                continue
            sub = tilted[comp].copy()
            x0, y0, x1, y1 = c41.mod_bbox(sub)
            s4 = float(np.mean(np.sin(4.0 * sub[:, 2])))
            c4 = float(np.mean(np.cos(4.0 * sub[:, 2])))
            dom_rad = 0.25 * math.atan2(s4, c4)
            dom_deg = math.degrees(dom_rad)
            norm_arr, W, H = c41.normalize_mod(sub)
            rods = c41.decompose_rods(norm_arr, dom_rad)

            # Original wall anchor & offset relative to [0, L]^2
            d_left, d_right = max(0.0, x0), max(0.0, L - x1)
            d_bot, d_top = max(0.0, y0), max(0.0, L - y1)
            anchor_x = "L" if d_left <= d_right else "R"
            off_x = round(d_left if anchor_x == "L" else d_right, 4)
            anchor_y = "B" if d_bot <= d_top else "T"
            off_y = round(d_bot if anchor_y == "B" else d_top, 4)

            # Displaced upright cells estimate
            dn_est = 0
            if len(up) > 0:
                i_lo = max(0, int(math.floor(x0 - 0.2)))
                i_hi = min(m - 1, int(math.floor(x1 + 0.2)))
                j_lo = max(0, int(math.floor(y0 - 0.2)))
                j_hi = min(m - 1, int(math.floor(y1 + 0.2)))
                miss = 0
                for ii in range(i_lo, i_hi + 1):
                    for jj in range(j_lo, j_hi + 1):
                        if (ii, jj) not in occ:
                            cxy = np.array([
                                [ii + 0.5, jj + 0.5],
                                [ii + 0.5 + f, jj + 0.5],
                                [ii + 0.5, jj + 0.5 + f],
                                [ii + 0.5 + f, jj + 0.5 + f],
                            ])
                            if np.min(c41.upright_vs_tilted_max_ov(cxy, sub)) > 0.01:
                                miss += 1
                dn_est = len(sub) - miss

            variants = []
            var_specs = [
                (0, "high"),
                (-1, "high"), (-1, "low"),
                (1, "high"), (1, "low"),
                (-2, "high"), (-2, "low"),
                (2, "high"), (2, "low"),
                (-3, "high"), (3, "high"),
            ]
            seen_vs = set()
            for dr, side in var_specs:
                rv = c41.rod_variant(rods, dr, side)
                if rv is None:
                    continue
                rarr, rw, rh = rv
                if not (15 <= len(rarr) <= 290):
                    continue
                vsig = (len(rarr), round(rw, 2), round(rh, 2))
                if dr != 0 and vsig in seen_vs:
                    continue
                seen_vs.add(vsig)
                variants.append({
                    "dr": dr,
                    "side": side,
                    "count": int(len(rarr)),
                    "W": round(rw, 6),
                    "H": round(rh, 6),
                    "squares": [[round(float(v), 12) for v in row] for row in rarr],
                })
            if not variants:
                continue

            # Always record component on donor_comps (for Mode 0 exact joint scaling!)
            mod_idx = None
            sig = (len(sub), round(W, 2), round(H, 2), round(abs(dom_deg), 1))
            if sig not in seen_mod_sigs:
                seen_mod_sigs.add(sig)
                mod_idx = len(modules)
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
                    "anchor_x": anchor_x,
                    "off_x": off_x,
                    "anchor_y": anchor_y,
                    "off_y": off_y,
                    "variants": variants,
                })

            donor_comps.append({
                "comp_id": ci,
                "mod_idx": mod_idx,
                "count": int(len(sub)),
                "W": round(W, 6),
                "H": round(H, 6),
                "theta_deg": round(dom_deg, 3),
                "dn_est": int(dn_est),
                "anchor_x": anchor_x,
                "off_x": off_x,
                "anchor_y": anchor_y,
                "off_y": off_y,
                "variants": variants if mod_idx is None else None,  # avoid duplicating JSON blob
            })

        if donor_comps:
            donors_meta.append({
                "donor": n,
                "n_donor": n,
                "L_donor": round(L, 6),
                "m_donor": m,
                "f_donor": round(f, 6),
                "dL_oracle": round(L - omap.get(n, L), 6),
                "n_tilt_comps": len(donor_comps),
                "comps": donor_comps[:2],
            })
        if n in (260, 448, 535, 688, 737, 741, 744, 918, 971, 973, 976, 634, 685):
            parts = [f"{c['count']}({c['W']:.1f}x{c['H']:.1f},{c['anchor_x']}{c['off_x']:.2f}/{c['anchor_y']}{c['off_y']:.2f},th={c['theta_deg']:+.1f})" for c in donor_comps[:3]]
            print(f"  donor n={n:4d} (m={m}, f={f:.4f}): " + " | ".join(parts), flush=True)

    atlas = {"modules": modules, "donors": donors_meta}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(atlas), encoding="utf-8")
    print(f"SAVED {len(modules)} unique modules from {len(donors_meta)} donors -> {out_path}", flush=True)
    return atlas


def place_anchored(
    arr: np.ndarray,
    W: float,
    H: float,
    ax: str,
    ox: float,
    ay: str,
    oy: float,
    L_tgt: float,
) -> np.ndarray:
    px = ox if ax == "L" else (L_tgt - W - ox)
    py = oy if ay == "B" else (L_tgt - H - oy)
    px = max(0.0, min(max(0.0, L_tgt - W), px))
    py = max(0.0, min(max(0.0, L_tgt - H), py))
    out = arr.copy()
    out[:, 0] += px
    out[:, 1] += py
    return out


def get_comp_variants(comp: dict, modules: list[dict]) -> list[dict]:
    if comp["variants"] is not None:
        return comp["variants"]
    mi = comp["mod_idx"]
    if mi is not None and 0 <= mi < len(modules):
        return modules[mi]["variants"]
    return []


def per_donor_dedup(lst: list[dict], cap: int, max_per_comp: int = 2) -> list[dict]:
    """Keep max `max_per_comp` variants per `(donor, comp_id)` (`dr==0` first)."""
    # Sort so dr==0 first, then |dr|==1, then rest (caller already pre-sorted by f_err)
    out = []
    seen_geom = set()
    per_comp: dict[tuple[int, int], int] = {}
    for s in lst:
        key_c = (s["donor"], s["comp_id"])
        if per_comp.get(key_c, 0) >= max_per_comp:
            continue
        gsig = (round(s["W"], 1), round(s["H"], 1), 1 if s["theta_deg"] >= 0 else -1)
        if gsig in seen_geom and s.get("dr", 0) != 0:
            continue
        seen_geom.add(gsig)
        per_comp[key_c] = per_comp.get(key_c, 0) + 1
        out.append(s)
        if len(out) >= cap:
            break
    return out


def solve_upright_core_flex(
    m: int,
    L_tgt: float,
    tilted_arr: np.ndarray,
    need_up: int,
    eps_seed: float = 0.12,
    milp_time_limit: float = 0.15,
    max_short: int = 12,
    max_fill_ov: float = 0.38,
) -> tuple[np.ndarray, float, float, str] | None:
    """Flexible upright-core solver: 4-sublattice split/MILP + continuous-slack fill.

    Real champion packings (`585, 685, 797, 979`) place 5-17 upright squares at
    intermediate shifts `(0..f)` between the 4 corner sublattices. Calling `c41`'s
    strict 4-sublattice gate dropped even `n=585`'s own tilted slabs (`333 < 334`).
    """
    f = L_tgt - m
    if f <= 0.0 or f >= 1.0:
        return None
    # Try exact c41 fast path first
    res = c41.solve_upright_core(
        m, L_tgt, tilted_arr, need_up,
        eps_seed=eps_seed, use_milp_if_short=45, milp_time_limit=milp_time_limit,
    )
    if res is not None:
        return res

    # Fallback: 4-sublattice HiGHS MILP accepting up to `max_short` shortfall, then
    # greedy continuous-slack placement over empty (i,j) cells + stretched rows.
    from scipy.optimize import LinearConstraint, milp as sp_milp
    from scipy.sparse import csc_matrix

    ii = np.arange(m, dtype=np.float64)
    jj = np.arange(m, dtype=np.float64)
    gI, gJ = np.meshgrid(ii, jj, indexing="ij")
    gI = gI.ravel()
    gJ = gJ.ravel()
    surv = np.zeros((m * m, 4), dtype=bool)
    ov_tab = np.zeros((m * m, 4), dtype=np.float64)
    cx_tab = np.zeros((m * m, 4), dtype=np.float64)
    cy_tab = np.zeros((m * m, 4), dtype=np.float64)
    for s_idx, (sx, sy) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        cx = gI + 0.5 + sx * f
        cy = gJ + 0.5 + sy * f
        inb = (cx >= 0.485) & (cx <= L_tgt - 0.485) & (cy >= 0.485) & (cy <= L_tgt - 0.485)
        cx_tab[:, s_idx] = cx
        cy_tab[:, s_idx] = cy
        ov = c41.upright_vs_tilted_max_ov(np.stack([cx, cy], axis=1), tilted_arr)
        ov_tab[:, s_idx] = ov
        surv[:, s_idx] = inb & (ov <= eps_seed)

    any_surv = int(np.sum(np.any(surv, axis=1)))
    if any_surv + max_short < need_up:
        return None

    node_i, node_j, node_cx, node_cy, node_ov = [], [], [], [], []
    for s_idx in range(4):
        for flat in np.nonzero(surv[:, s_idx])[0]:
            node_i.append(int(flat // m))
            node_j.append(int(flat % m))
            node_cx.append(float(cx_tab[flat, s_idx]))
            node_cy.append(float(cy_tab[flat, s_idx]))
            node_ov.append(float(ov_tab[flat, s_idx]))
    N = len(node_cx)
    if N + max_short < need_up:
        return None
    cx = np.array(node_cx, dtype=np.float64)
    cy = np.array(node_cy, dtype=np.float64)
    ov = np.array(node_ov, dtype=np.float64)

    cell_map: dict[tuple[int, int], list[int]] = {}
    for k in range(N):
        cell_map.setdefault((node_i[k], node_j[k]), []).append(k)
    rows_idx, cols_idx, vals, ub_list = [], [], [], []
    r_cnt = 0
    has_conflict = np.zeros(N, dtype=bool)
    for ks in cell_map.values():
        if len(ks) > 1:
            for k in ks:
                rows_idx.append(r_cnt)
                cols_idx.append(k)
                vals.append(1.0)
                has_conflict[k] = True
            ub_list.append(1.0)
            r_cnt += 1
    thr = 1.0 - 1e-4
    for (ci, cj), ks1 in cell_map.items():
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            ks2 = cell_map.get((ci + di, cj + dj))
            if not ks2:
                continue
            for a in ks1:
                for b in ks2:
                    if abs(cx[a] - cx[b]) < thr and abs(cy[a] - cy[b]) < thr:
                        rows_idx.extend([r_cnt, r_cnt])
                        cols_idx.extend([a, b])
                        vals.extend([1.0, 1.0])
                        ub_list.append(1.0)
                        has_conflict[a] = True
                        has_conflict[b] = True
                        r_cnt += 1
    iso = np.nonzero(~has_conflict)[0]
    active = np.nonzero(has_conflict)[0]
    if len(active) > 0:
        remap = np.full(N, -1, dtype=np.int32)
        remap[active] = np.arange(len(active), dtype=np.int32)
        A_mat = csc_matrix((np.array(vals), (np.array(rows_idx), remap[np.array(cols_idx)])), shape=(r_cnt, len(active)))
        res_m = sp_milp(
            c=-1.0 + 0.01 * ov[active],
            integrality=np.ones(len(active), dtype=np.int8),
            bounds=(0.0, 1.0),
            constraints=LinearConstraint(A_mat, -np.inf, np.array(ub_list)),
            options={"time_limit": milp_time_limit},
        )
        if res_m.x is None:
            return None
        picked = np.concatenate([iso, active[res_m.x > 0.5]])
    else:
        picked = iso

    short = need_up - len(picked)
    if short <= 0:
        order = np.argsort(ov[picked])
        sel = picked[order[:need_up]]
        return np.stack([cx[sel], cy[sel]], axis=1), float(np.max(ov[sel])), float(np.sum(ov[sel])), "milp"
    if short > max_short:
        return None

    # Build candidate continuous-slack sites over empty (i, j) cells (5x5 offsets over [0, f])
    base_xy = np.stack([cx[picked], cy[picked]], axis=1)
    used_ij = {(node_i[k], node_j[k]) for k in picked}
    offs = (0.0, 0.25 * f, 0.50 * f, 0.75 * f, f)
    cand_pts = []
    cand_ij = []
    for i in range(m):
        for j in range(m):
            if (i, j) in used_ij:
                continue
            for ox in offs:
                px = i + 0.5 + ox
                if px < 0.485 or px > L_tgt - 0.485:
                    continue
                for oy in offs:
                    py = j + 0.5 + oy
                    if py < 0.485 or py > L_tgt - 0.485:
                        continue
                    cand_pts.append((px, py))
                    cand_ij.append((i, j))
    if not cand_pts:
        return None
    C = np.array(cand_pts, dtype=np.float64)
    ov_t = c41.upright_vs_tilted_max_ov(C, tilted_arr)
    # Pre-filter by tilted overlap <= max_fill_ov
    ok_t = ov_t <= max_fill_ov
    if not np.any(ok_t):
        return None
    C = C[ok_t]
    ov_t = ov_t[ok_t]
    cand_ij = [cand_ij[idx] for idx in np.nonzero(ok_t)[0]]

    # Greedily insert `short` best-clearance sites (updating pairwise overlap vs placed upright)
    all_up = list(base_xy.tolist())
    extra_ovs = []
    # Compute initial overlap vs base_xy
    dx = np.abs(base_xy[None, :, 0] - C[:, None, 0])
    dy = np.abs(base_xy[None, :, 1] - C[:, None, 1])
    ov_u = np.maximum(0.0, np.minimum(1.0 - dx, 1.0 - dy)).max(axis=1)
    tot_ov = np.maximum(ov_t, ov_u)
    taken = np.zeros(len(C), dtype=bool)
    for _ in range(short):
        masked = np.where(taken, 1e9, tot_ov)
        bi = int(np.argmin(masked))
        if float(masked[bi]) > max_fill_ov:
            return None
        px, py = float(C[bi, 0]), float(C[bi, 1])
        all_up.append([px, py])
        extra_ovs.append(float(masked[bi]))
        taken[bi] = True
        # Update overlap vs newly added upright square
        dx_new = np.abs(C[:, 0] - px)
        dy_new = np.abs(C[:, 1] - py)
        ov_new = np.maximum(0.0, np.minimum(1.0 - dx_new, 1.0 - dy_new))
        tot_ov = np.maximum(tot_ov, ov_new)

    full_xy = np.array(all_up, dtype=np.float64)
    full_ov = np.concatenate([ov[picked], np.array(extra_ovs, dtype=np.float64)])
    return full_xy, float(np.max(full_ov)), float(np.sum(full_ov)), f"flex+{short}"


def _seed_gen_worker(job: tuple[str, int, str, list[float], float, int]) -> dict:
    """Build up to `max_seeds` diverse MILP seeds for one target puzzle `n`."""
    store_dir_s, n, atlas_s, deltas_in, oL, max_seeds = job
    cur_l, _ = load_store_packing(Path(store_dir_s), n)
    m = int(math.floor(cur_l))
    f_cur = cur_l - m
    need_extra = n - m * m
    atlas = json.loads(Path(atlas_s).read_text(encoding="utf-8"))
    modules = atlas["modules"]
    donors_meta = atlas["donors"]

    # Filter target deltas so L_tgt >= oL - 0.002
    deltas = [d for d in deltas_in if (cur_l - d) >= (oL - 0.002)]
    if not deltas:
        deltas = [min(deltas_in)]

    # Build oriented library for Mode 1 / Mode 2
    donors_big: list[dict] = []
    donors_small: list[dict] = []
    ana_big: list[dict] = []
    ana_small: list[dict] = []

    for mod in modules:
        if abs(mod["f_donor"] - f_cur) > 0.10:
            continue
        for v in mod["variants"]:
            if abs(int(v["dr"])) > 2:
                continue
            base = np.array(v["squares"], dtype=np.float64)
            bw, bh = float(v["W"]), float(v["H"])
            if max(bw, bh) > m + f_cur - 0.4:
                continue
            seen_d4 = set()
            for op in (0, 1, 4, 6):
                oa, ow, oh = c41.d4_transform(base, bw, bh, op)
                if ow > m + f_cur + 0.01 or oh > m + f_cur + 0.01:
                    continue
                th_m = math.degrees(float(np.mean(oa[:, 2])))
                dsig = (round(ow, 2), round(oh, 2), round(th_m, 1))
                if dsig in seen_d4:
                    continue
                seen_d4.add(dsig)
                entry = {
                    "name": f"d{mod['donor']}_c{mod['comp_id']}_r{v['dr']:+d}_o{op}",
                    "donor": int(mod["donor"]),
                    "comp_id": int(mod["comp_id"]),
                    "dr": int(v["dr"]),
                    "arr": oa,
                    "W": ow,
                    "H": oh,
                    "count": len(oa),
                    "theta_deg": th_m,
                    "dn_est": int(mod["dn_est"]),
                    "f_donor": float(mod["f_donor"]),
                }
                if len(oa) >= 70:
                    donors_big.append(entry)
                if 15 <= len(oa) <= 175:
                    donors_small.append(entry)

    # Analytical Karimi-Ryu slabs (small subset for bimodal gaps)
    k_specs = []
    if 0.65 <= f_cur <= 0.76:
        k_specs += [(9, 22.0, 4), (10, 21.5, 5), (4, 33.8, 3), (5, 31.5, 3)]
    if 0.58 <= f_cur <= 0.68:
        k_specs += [(8, 26.2, 4), (7, 27.0, 4), (4, 26.5, 4)]
    if 0.72 <= f_cur <= 0.81:
        k_specs += [(6, 27.1, 4), (7, 25.8, 4)]
    for c, th, T in k_specs:
        for nr in range(max(6, m - 14), min(m + 1, 24), 4):
            slab = c41.make_analytical_slab(c, th, nr, f_cur, T, flush="left")
            if slab is None:
                continue
            arr, sw, sh = slab
            if max(sw, sh) > m + f_cur - 0.4:
                continue
            for op in (0, 6):
                oa, ow, oh = c41.d4_transform(arr, sw, sh, op)
                entry = {
                    "name": f"k_c{c}_t{th:.0f}_r{nr}_o{op}",
                    "donor": -100 - c,
                    "comp_id": nr,
                    "dr": 0,
                    "arr": oa,
                    "W": ow,
                    "H": oh,
                    "count": len(oa),
                    "theta_deg": math.degrees(float(np.mean(oa[:, 2]))),
                    "dn_est": max(2, c // 2),
                    "f_donor": float(f_cur),
                }
                if len(oa) >= 70:
                    ana_big.append(entry)
                if 15 <= len(oa) <= 175:
                    ana_small.append(entry)

    # Filter out 45°-ish diamonds in cross-donor Mode 1 sorting when target is non-45° (prefer rectangular slabs!)
    donors_big.sort(key=lambda s: (abs(s["theta_deg"]) > 40.0, abs(s["dr"]), -s["dn_est"], abs(s["f_donor"] - f_cur), s["count"]))
    donors_small.sort(key=lambda s: (abs(s["theta_deg"]) > 40.0, abs(s["dr"]), -s["dn_est"], abs(s["f_donor"] - f_cur), s["count"]))
    big_u = per_donor_dedup(donors_big, 64, max_per_comp=2) + per_donor_dedup(ana_big, 16, max_per_comp=1)
    small_u = per_donor_dedup(donors_small, 56, max_per_comp=2) + per_donor_dedup(ana_small, 14, max_per_comp=1)
    unique_donor_fams = len({s["donor"] for s in (big_u + small_u) if s["donor"] > 0})

    # Separate seed pools: Mode 0 (joint same-donor), Mode 1 (cross-donor pairs), Mode 2 (single)
    mode0_seeds: list[tuple[float, float, float, str, np.ndarray, str]] = []
    mode1_seeds: list[tuple[float, float, float, str, np.ndarray, str]] = []
    mode2_seeds: list[tuple[float, float, float, str, np.ndarray, str]] = []
    seen_dedup_keys: set[tuple] = set()
    t_start = time.time()
    max_sec = 55.0
    m0_tried = 0
    m1_tried = 0
    milp_hits = 0
    split_hits = 0

    # --- MODE 0: Same-Donor Joint Multi-Slab Rod-Scaling ---
    eligible_donors = [
        d for d in donors_meta
        if d["donor"] != n
        and abs(d["f_donor"] - f_cur) <= 0.075
        and abs(d["m_donor"] - m) <= 4
    ]
    eligible_donors.sort(key=lambda d: (abs(d["f_donor"] - f_cur), abs(d["m_donor"] - m), d["dL_oracle"]))

    for delta in deltas:
        if len(mode0_seeds) >= 24 or (time.time() - t_start > 22.0):
            break
        L_tgt = cur_l - delta
        f_tgt = L_tgt - m
        if not (0.02 < f_tgt < 0.99):
            continue
        for D in eligible_donors:
            if len(mode0_seeds) >= 24 or (time.time() - t_start > 22.0):
                break
            dm = m - int(D["m_donor"])
            comps = D["comps"]
            if len(comps) == 1:
                c0 = comps[0]
                if c0["count"] < 40:
                    continue
                vars0 = [v for v in get_comp_variants(c0, modules) if abs(int(v["dr"])) <= 3]
                vars0.sort(key=lambda v: abs(int(v["dr"]) - dm))
                for v in vars0[:4]:
                    if (time.time() - t_start > 22.0) or m0_tried >= 180:
                        break
                    base = np.array(v["squares"], dtype=np.float64)
                    bw, bh = float(v["W"]), float(v["H"])
                    if bw > L_tgt + 0.01 or bh > L_tgt + 0.01:
                        continue
                    for op in (0, 4, 6):
                        oa, ow, oh = c41.d4_transform(base, bw, bh, op)
                        if ow > L_tgt + 0.01 or oh > L_tgt + 0.01:
                            continue
                        a1 = place_anchored(oa, ow, oh, c0["anchor_x"], c0["off_x"], c0["anchor_y"], c0["off_y"], L_tgt)
                        need_up = n - len(a1)
                        if need_up < 0 or need_up > m * m:
                            continue
                        dk = ("m0_1", D["donor"], v["dr"], op)
                        if dk in seen_dedup_keys:
                            continue
                        m0_tried += 1
                        res = solve_upright_core_flex(m, L_tgt, a1, need_up, eps_seed=0.12, milp_time_limit=0.15)
                        if res is None:
                            continue
                        up_xy, max_o, sum_o, meth = res
                        if "milp" in meth:
                            milp_hits += 1
                        else:
                            split_hits += 1
                        full = np.vstack([a1, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                        tag = f"m0_d{D['donor']}_r{v['dr']:+d}_o{op}_d{delta:.3f}_{meth}"
                        mode0_seeds.append((max_o, sum_o, L_tgt, tag, full, meth))
                        seen_dedup_keys.add(dk)
                        break
            elif len(comps) >= 2:
                c1, c2 = comps[0], comps[1]
                v1s = [v for v in get_comp_variants(c1, modules) if abs(int(v["dr"])) <= 2]
                v2s = [v for v in get_comp_variants(c2, modules) if abs(int(v["dr"])) <= 2]
                combos = []
                for v1 in v1s:
                    for v2 in v2s:
                        score = abs((int(v1["dr"]) + int(v2["dr"])) - 2 * dm) + 0.1 * (abs(int(v1["dr"])) + abs(int(v2["dr"])))
                        combos.append((score, v1, v2))
                combos.sort(key=lambda t: t[0])
                found_donor = 0
                for _, v1, v2 in combos[:8]:
                    if found_donor >= 3 or m0_tried >= 180 or (time.time() - t_start > 22.0):
                        break
                    dk = ("m0_2", D["donor"], v1["dr"], v2["dr"])
                    if dk in seen_dedup_keys:
                        continue
                    b1 = np.array(v1["squares"], dtype=np.float64)
                    b2 = np.array(v2["squares"], dtype=np.float64)
                    w1, h1 = float(v1["W"]), float(v1["H"])
                    w2, h2 = float(v2["W"]), float(v2["H"])
                    if max(w1, h1, w2, h2) > L_tgt + 0.01:
                        continue
                    # Try exact original offset first, then quantized wall offsets {0, f_tgt, 1.0}
                    off_trials = [(c1["off_x"], c1["off_y"], c2["off_x"], c2["off_y"])]
                    if max(c1["off_x"], c1["off_y"], c2["off_x"], c2["off_y"]) > 0.25:
                        off_trials.append((0.0, 0.0, 0.0, 0.0))
                        off_trials.append((0.0, f_tgt, f_tgt, 0.0))
                        off_trials.append((0.0, 1.0, 1.0, 0.0))
                    for ox1, oy1, ox2, oy2 in off_trials:
                        a1 = place_anchored(b1, w1, h1, c1["anchor_x"], ox1, c1["anchor_y"], oy1, L_tgt)
                        a2 = place_anchored(b2, w2, h2, c2["anchor_x"], ox2, c2["anchor_y"], oy2, L_tgt)
                        pm = c41.pair_sat_overlap_matrix(a1, a2)
                        p_max = float(np.max(pm)) if pm.size else 0.0
                        if p_max > 0.035:
                            continue
                        need_up = n - len(a1) - len(a2)
                        if need_up < 0 or need_up > m * m:
                            continue
                        m0_tried += 1
                        tilted = np.vstack([a1, a2])
                        res = solve_upright_core_flex(m, L_tgt, tilted, need_up, eps_seed=0.12, milp_time_limit=0.15)
                        if res is None:
                            continue
                        up_xy, max_o, sum_o, meth = res
                        if "milp" in meth:
                            milp_hits += 1
                        else:
                            split_hits += 1
                        full = np.vstack([tilted, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                        tag = f"m0_d{D['donor']}_r{v1['dr']:+d}r{v2['dr']:+d}_d{delta:.3f}_{meth}"
                        mode0_seeds.append((max(max_o, p_max), sum_o + float(np.sum(pm)), L_tgt, tag, full, meth))
                        seen_dedup_keys.add(dk)
                        found_donor += 1
                        break

    # --- MODE 1 & MODE 2: Diversified Cross-Donor 2-Slab Pairs & Capped Single-Slab ---
    for delta in deltas:
        if (time.time() - t_start > max_sec) and (mode0_seeds or mode1_seeds):
            break
        L_tgt = cur_l - delta
        f_tgt = L_tgt - m
        if not (0.02 < f_tgt < 0.99):
            continue

        # Mode 2 (capped <= 4 total)
        if len(mode2_seeds) < 4:
            for s1 in big_u[:18]:
                if len(mode2_seeds) >= 4 or (time.time() - t_start > max_sec):
                    break
                if s1["dn_est"] < need_extra - 2 or s1["W"] > L_tgt + 0.005 or s1["H"] > L_tgt + 0.005:
                    continue
                dk = ("m2", s1["donor"], s1["comp_id"], s1["dr"])
                if dk in seen_dedup_keys:
                    continue
                need_up = n - s1["count"]
                if need_up < 0 or need_up > m * m:
                    continue
                res = solve_upright_core_flex(m, L_tgt, s1["arr"], need_up, eps_seed=0.12, milp_time_limit=0.15)
                if res is not None:
                    up_xy, max_o, sum_o, meth = res
                    if "milp" in meth:
                        milp_hits += 1
                    else:
                        split_hits += 1
                    full = np.vstack([s1["arr"], np.column_stack([up_xy, np.zeros(len(up_xy))])])
                    tag = f"m2_{s1['name']}_d{delta:.3f}_{meth}"
                    mode2_seeds.append((max_o, sum_o, L_tgt, tag, full, meth))
                    seen_dedup_keys.add(dk)

        # Mode 1: cross-donor pairs with {0, f_tgt, 1.0} wall offsets on top pairs
        pq = []
        for i1, s1 in enumerate(big_u):
            if s1["W"] > L_tgt + 0.005 or s1["H"] > L_tgt + 0.005:
                continue
            for i2, s2 in enumerate(small_u):
                if s1["donor"] == s2["donor"] and s1["comp_id"] == s2["comp_id"]:
                    continue
                dn_tot = s1["dn_est"] + s2["dn_est"]
                if dn_tot < need_extra - 5 or s2["W"] > L_tgt + 0.005 or s2["H"] > L_tgt + 0.005:
                    continue
                both_d = (1 if s1["donor"] > 0 else 0) + (1 if s2["donor"] > 0 else 0)
                f_err = abs(s1["f_donor"] - f_tgt) + abs(s2["f_donor"] - f_tgt)
                pq.append((f_err > 0.12, -both_d, -dn_tot, round(f_err, 4), i1, i2))
        pq.sort()

        for rank_i, (_, _, _, _, i1, i2) in enumerate(pq):
            if len(mode1_seeds) >= 36 or m1_tried >= 180 or ((time.time() - t_start > max_sec) and len(mode1_seeds) >= 6):
                break
            s1, s2 = big_u[i1], small_u[i2]
            dk = ("m1", s1["donor"], s2["donor"], s1["dr"], s2["dr"])
            if dk in seen_dedup_keys:
                continue
            w1, h1, w2, h2 = s1["W"], s1["H"], s2["W"], s2["H"]
            corner_opts = [
                (0.0, 0.0, L_tgt - w2, L_tgt - h2, "BL+TR"),
                (0.0, 0.0, 0.0, L_tgt - h2, "BL+TL"),
                (0.0, 0.0, L_tgt - w2, 0.0, "BL+BR"),
                (L_tgt - w1, 0.0, 0.0, L_tgt - h2, "BR+TL"),
            ]
            if rank_i < 25:
                corner_opts += [
                    (0.0, f_tgt, max(0.0, L_tgt - w2 - f_tgt), max(0.0, L_tgt - h2), "BLf+TRf"),
                    (0.0, 1.0, max(0.0, L_tgt - w2), max(0.0, L_tgt - h2 - 1.0), "BL1+TR1"),
                ]
            for x1, y1, x2, y2, ctag in corner_opts:
                if (x2 < x1 + w1 - 0.35 and x2 + w2 > x1 + 0.35) and (y2 < y1 + h1 - 0.35 and y2 + h2 > y1 + 0.35):
                    continue
                a1 = s1["arr"].copy()
                a1[:, 0] += x1
                a1[:, 1] += y1
                a2 = s2["arr"].copy()
                a2[:, 0] += x2
                a2[:, 1] += y2
                pm = c41.pair_sat_overlap_matrix(a1, a2)
                p_max = float(np.max(pm)) if pm.size else 0.0
                if p_max > 0.025:
                    continue
                need_up = n - len(a1) - len(a2)
                if need_up < 0 or need_up > m * m:
                    continue
                m1_tried += 1
                tilted = np.vstack([a1, a2])
                res = solve_upright_core_flex(m, L_tgt, tilted, need_up, eps_seed=0.12, milp_time_limit=0.15)
                if res is None:
                    continue
                up_xy, max_o, sum_o, meth = res
                if "milp" in meth:
                    milp_hits += 1
                else:
                    split_hits += 1
                full = np.vstack([tilted, np.column_stack([up_xy, np.zeros(len(up_xy))])])
                tag = f"m1_{s1['name']}+{s2['name']}_{ctag}_d{delta:.3f}_{meth}"
                mode1_seeds.append((max(max_o, p_max), sum_o + float(np.sum(pm)), L_tgt, tag, full, meth))
                seen_dedup_keys.add(dk)
                break

    mode0_seeds.sort(key=lambda t: (round(t[0], 4), t[2], t[1]))
    mode1_seeds.sort(key=lambda t: (round(t[0], 4), t[2], t[1]))
    mode2_seeds.sort(key=lambda t: (round(t[0], 4), t[2], t[1]))

    chosen: list[tuple[float, float, float, str, np.ndarray, str]] = []
    # Reserve >= 16 slots for Mode 0 if found, <= 4 for Mode 2, rest Mode 1
    chosen += mode0_seeds[: min(len(mode0_seeds), max(16, max_seeds - len(mode1_seeds) - min(4, len(mode2_seeds))))]
    rem = max_seeds - len(chosen)
    m2_take = min(4, len(mode2_seeds), rem)
    chosen += mode1_seeds[: max(0, rem - m2_take)]
    chosen += mode2_seeds[: max_seeds - len(chosen)]
    if len(chosen) < max_seeds:
        for t in mode0_seeds[len(chosen):] + mode1_seeds:
            if len(chosen) >= max_seeds:
                break
            if t[3] not in {c[3] for c in chosen}:
                chosen.append(t)

    return {
        "n": n,
        "cur_l": cur_l,
        "oL": oL,
        "lib_big": len(big_u),
        "lib_small": len(small_u),
        "uniq_fams": unique_donor_fams,
        "eligible_m0": len(eligible_donors),
        "m0_tried": m0_tried,
        "m0": len(mode0_seeds),
        "m1": len(mode1_seeds),
        "m2": len(mode2_seeds),
        "split_hits": split_hits,
        "milp_hits": milp_hits,
        "chosen": [(t[0], t[1], t[2], t[3], t[4].tolist(), t[5]) for t in chosen],
    }


def run_gpu_batch_relax(n: int, s0: float, seeds: list[tuple], reps_per_seed: int, n_out: int, seed_u32: int, work_dir: Path) -> tuple[list[tuple[str, float, float, list[tuple[float, float, float]]]], float]:
    """Send all K seeds in ONE call to GPU 0 `cuda/gpu_fq_alm --batch` (`RTX 5060 Ti` ONLY)."""
    if not seeds:
        return [], 0.0
    in_bin = work_dir / f"c45_b_{n}.in"
    out_bin = work_dir / f"c45_b_{n}.out"
    n_seeds = len(seeds)
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiiifI", n, n_seeds, reps_per_seed, n_out, float(s0), int(seed_u32) & 0xFFFFFFFF))
        for _, _, _, _, arr_l, _ in seeds:
            arr = np.array(arr_l, dtype=np.float64)
            # Shift each seed to [0, L]^2 cleanly
            c = np.abs(np.cos(arr[:, 2]))
            s = np.abs(np.sin(arr[:, 2]))
            he = 0.5 * (c + s)
            mx = float(np.min(arr[:, 0] - he))
            my = float(np.min(arr[:, 1] - he))
            for row in arr:
                f.write(struct.pack("<fff", float(row[0] - mx), float(row[1] - my), float(row[2])))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    r = subprocess.run([str(GPU_FQ_BIN), "--batch", str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=60.0)
    wall = time.time() - t0
    if r.returncode != 0 or not out_bin.exists():
        print(f"  WARN GPU batch n={n} rc={r.returncode} stderr={r.stderr.strip()}", flush=True)
        return [], wall
    surv = []
    with open(out_bin, "rb") as f:
        on, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            s_m, ov_m, sid, a0 = struct.unpack("<ffif", f.read(16))
            raw = struct.unpack(f"<{on * 3}f", f.read(on * 12))
            sqs = [(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]) for i in range(on)]
            stag = seeds[sid][3] if 0 <= sid < n_seeds else f"sid{sid}"
            surv.append((f"{stag}_gpu_a{a0:.2f}", float(s_m), float(ov_m), sqs))
    for p in (in_bin, out_bin):
        try:
            p.unlink()
        except OSError:
            pass
    return surv, wall


def _fq_finish_worker(job: tuple[int, str, list[tuple[float, float, float]], float, int, str]) -> dict:
    n, tag, sqs, cur_l, seed_i, work_dir_s = job
    fq_args = [
        "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "30",
    ]
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c45m_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def pick_top_oracle_targets(store_dir: Path, k: int) -> list[int]:
    omap = load_oracle_map()
    manifest = load_manifest(store_dir)
    puzzles = manifest.get("puzzles", manifest.get("entries", manifest))
    rows = []
    for n in range(1, 1001):
        rec = puzzles.get(str(n))
        oL = omap.get(n)
        if rec is None or oL is None:
            continue
        L = float(rec["L_str"])
        gap = (L - oL) / math.sqrt(n)
        rows.append((gap, n))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 45 Step 4: Full-Atlas Joint-Slab MILP + GPU-0 Batch")
    ap.add_argument("--build-atlas", action="store_true")
    ap.add_argument("--ns", default="", help="Comma-separated target ns")
    ap.add_argument("--top-oracle", type=int, default=0, help="Pick top K oracle-gap puzzles")
    ap.add_argument("--deltas", default="0.001,0.004,0.008,0.012")
    ap.add_argument("--max-seeds", type=int, default=48)
    ap.add_argument("--reps-per-seed", type=int, default=8)
    ap.add_argument("--gpu-out", type=int, default=16)
    ap.add_argument("--polish-gpu", type=int, default=12)
    ap.add_argument("--polish-raw", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    if args.build_atlas or not ATLAS_PATH.exists():
        harvest_master_atlas(store_dir, ATLAS_PATH)
        if args.build_atlas and not args.ns and args.top_oracle <= 0:
            return 0

    if args.ns.strip():
        targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    elif args.top_oracle > 0:
        targets = pick_top_oracle_targets(store_dir, args.top_oracle)
    else:
        targets = pick_top_oracle_targets(store_dir, 50)

    deltas = [float(x.strip()) for x in args.deltas.split(",") if x.strip()]
    omap = load_oracle_map()
    store = BestStore(store_dir)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 45 [MASTER SLAB MILP + GPU0 BATCH] START | targets={len(targets)} "
        f"deltas={deltas} max_seeds={args.max_seeds} rps={args.reps_per_seed} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c45_ms_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for bs in range(0, len(targets), args.batch_size):
            batch = targets[bs : bs + args.batch_size]
            print(f"\n--- BATCH {bs // args.batch_size + 1}: ns={batch} ---", flush=True)
            seed_jobs = [(str(store_dir), n, str(ATLAS_PATH), deltas, omap.get(n, 0.0), args.max_seeds) for n in batch]
            gen_results = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(seed_jobs))) as ex:
                for fut in as_completed([ex.submit(_seed_gen_worker, j) for j in seed_jobs]):
                    r = fut.result()
                    gen_results.append(r)
                    top_tag = r["chosen"][0][3] if r["chosen"] else "none"
                    print(
                        f"  GEN n={r['n']:4d} fams={r['uniq_fams']:2d} lib=({r['lib_big']:2d},{r['lib_small']:2d}) "
                        f"elig0={r['eligible_m0']:2d} seeds=(m0={r['m0']},m1={r['m1']},m2={r['m2']},ch={len(r['chosen'])}) "
                        f"milp={r['milp_hits']}/{r['split_hits']} top={top_tag}",
                        flush=True,
                    )

            # GPU-0 batch pre-relaxation (one call per puzzle, RTX 5060 Ti ONLY)
            fq_jobs = []
            gpu_walls = []
            for r in gen_results:
                n = r["n"]
                chosen = r["chosen"]
                if not chosen:
                    continue
                surv, gwall = run_gpu_batch_relax(n, r["cur_l"], chosen, args.reps_per_seed, args.gpu_out, 45500 + n * 31, tmp_dir)
                gpu_walls.append(gwall)
                if surv:
                    ov_min = min(s[2] for s in surv)
                    ds_min = min(s[1] - r["cur_l"] for s in surv)
                    print(f"  GPU n={n:4d} seeds={len(chosen):2d} kept={len(surv):2d} wall={gwall:.3f}s min_dS={ds_min:+.4f} min_ov={ov_min:.4f}", flush=True)
                for gi, (gtag, _, _, gsqs) in enumerate(surv[: args.polish_gpu]):
                    fq_jobs.append((n, gtag, gsqs, r["cur_l"], 45800 + n * 53 + gi * 7, str(tmp_dir)))
                # Also polish top raw MILP seeds directly!
                for ri, (_, _, _, rtag, rarr, _) in enumerate(chosen[: args.polish_raw]):
                    rsqs = [(float(row[0]), float(row[1]), float(row[2])) for row in rarr]
                    fq_jobs.append((n, f"{rtag}_raw", rsqs, r["cur_l"], 45900 + n * 71 + ri * 11, str(tmp_dir)))

            if not fq_jobs:
                print("  BATCH: 0 fq_jobs emitted", flush=True)
                continue

            ok_cnt = 0
            best_dl = 1e9
            best_cand: dict[int, tuple[float, str, list]] = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_finish_worker, j) for j in fq_jobs]):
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
                jp = tmp_dir / f"c45_win_{bs}.jsonl"
                jp.unlink(missing_ok=True)
                for tn, (_, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c45_ms_{tag}")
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
                        print(f"ABORT: cascade invalid={ci}!", flush=True)
                        return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            avg_gw = sum(gpu_walls) / max(1, len(gpu_walls))
            print(
                f"  BATCH DONE | fq_ok={ok_cnt}/{len(fq_jobs)} avg_gpu={avg_gw:.3f}s "
                f"best_dL={best_dl:+.3e} wins={bw} total_wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"\nCYCLE 45 [MASTER SLAB MILP + GPU0 BATCH] DONE in {time.time()-t0:.1f}s | "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
