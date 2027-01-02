#!/usr/bin/env python3
"""Cycle 54 (Wave 13): Don Yin C4 Pinwheel Cross + C2 Same-Lean Cross + Same-Lean L-Block Campaign.

Directly attacks the exact structural gap identified by `jonathan1506/boxed-in-sub-what-changed-in-250-packings`:
  - Track 1: GPU-0 `cuda/gpu_harden --batch --sym-c4` (RTX 5060 Ti ONLY) on `n % 4 in {0, 1}` targets
             using 8 parametric `+` pinwheel crosses + 8 scaled Don Yin pinwheel donors (500, 541, 596).
  - Track 2: GPU-0 `cuda/gpu_harden --batch --sym-c2` on ALL Top-16 gaps using 6 parametric same-lean
             `C2` crosses + 6 `C2`-symmetrized variants of our best packing & Don Yin donors.
  - Track 3: Single-crystal same-lean L-block parametric builder (1 continuous brickwork lattice, ZERO
             junction seam!) + 90-deg rotation arm-cloning -> BOTH direct `fq` AND GPU-0 `gpu_harden`.
All survivors released from symmetry and quenched via `fq --soft-a0 {0.06, 0.12}` (NO `--soft-compress`),
strictly certified (`require_float64_roundtrip=True, invalid == 0`), plus immediate `post_win_cascade`
and `c47_fresh_harvest.py` on any winners.
"""
from __future__ import annotations

import argparse
import csv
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
from c46_gpu_harden_campaign import GPU_HARDEN_BIN, norm_sqs_to_box  # type: ignore
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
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


def run_gpu_harden_sym(
    n: int,
    s0: float,
    seeds: list[tuple[str, list[tuple[float, float, float]]]],
    reps_per_seed: int,
    n_out: int,
    seed_u32: int,
    work_dir: Path,
    sym_flag: str | None = None,
) -> tuple[list[tuple[str, float, float, list[tuple[float, float, float]]]], float]:
    if not seeds:
        return [], 0.0
    in_bin = work_dir / f"gh54_{n}_{sym_flag or 'none'}.in"
    out_bin = work_dir / f"gh54_{n}_{sym_flag or 'none'}.out"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiiifI", n, len(seeds), reps_per_seed, n_out, float(s0), seed_u32 & 0xFFFFFFFF))
        for _, sqs in seeds:
            assert len(sqs) == n, f"expected {n} sqs, got {len(sqs)}"
            for x, y, a in sqs:
                f.write(struct.pack("<fff", float(x), float(y), float(a)))
    cmd = [str(GPU_HARDEN_BIN), "--batch"]
    if sym_flag:
        cmd.append(sym_flag)
    cmd += [str(in_bin), str(out_bin)]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120.0)
    wall = time.time() - t0
    if r.returncode != 0 or not out_bin.exists():
        print(f"  WARN gpu_harden {sym_flag} n={n} rc={r.returncode} err={r.stderr.strip()}", flush=True)
        in_bin.unlink(missing_ok=True)
        return [], wall
    surv = []
    with open(out_bin, "rb") as f:
        on, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            sm, ovm, sid, r0 = struct.unpack("<ffif", f.read(16))
            raw = struct.unpack(f"<{on * 3}f", f.read(on * 12))
            sqs = [(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]) for i in range(on)]
            stag = seeds[sid][0] if 0 <= sid < len(seeds) else f"s{sid}"
            surv.append((f"{stag}_r{r0:.2f}", float(sm), float(ovm), sqs))
    in_bin.unlink(missing_ok=True)
    out_bin.unlink(missing_ok=True)
    return surv, wall


def expand_c4(q0: list[tuple[float, float, float]], L: float, odd_center: bool, center_ang: float = 0.0) -> list[tuple[float, float, float]]:
    """Explicit C4 orbit layout: indices k, k+m, k+2m, k+3m (+ optional center 4*m)."""
    c = 0.5 * L
    i0, i1, i2, i3 = [], [], [], []
    for x, y, a in q0:
        dx, dy = x - c, y - c
        i0.append((c + dx, c + dy, a))
        i1.append((c - dy, c + dx, a))
        i2.append((c - dx, c - dy, a))
        i3.append((c + dy, c - dx, a))
    out = i0 + i1 + i2 + i3
    if odd_center:
        out.append((c, c, center_ang))
    return out


def expand_c2(h0: list[tuple[float, float, float]], L: float, odd_center: bool, center_ang: float = 0.0) -> list[tuple[float, float, float]]:
    """Explicit C2 orbit layout: indices k, k+m (+ optional center 2*m)."""
    c = 0.5 * L
    i0, i1 = [], []
    for x, y, a in h0:
        dx, dy = x - c, y - c
        i0.append((c + dx, c + dy, a))
        i1.append((c - dx, c - dy, a))
    out = i0 + i1
    if odd_center:
        out.append((c, c, center_ang))
    return out


def brickwork_points(L: float, theta: float, shear_sgn: float = 1.0, u0: float = 0.0, v0: float = 0.0) -> np.ndarray:
    s, c = math.sin(theta), math.cos(theta)
    sh = shear_sgn * min(0.95, abs(math.tan(theta)))
    e1x, e1y = c, s
    e2x, e2y = -s + sh * c, c + sh * s
    r = 0.5 * (abs(c) + abs(s))
    max_m = int(math.ceil(L * 1.65)) + 2
    cx0, cy0 = 0.5 * L + u0, 0.5 * L + v0
    pts = []
    for j in range(-max_m, max_m + 1):
        bx, by = cx0 + j * e2x, cy0 + j * e2y
        for i in range(-max_m, max_m + 1):
            x, y = bx + i * e1x, by + i * e1y
            if r - 0.02 <= x <= L - r + 0.02 and r - 0.02 <= y <= L - r + 0.02:
                pts.append((x, y, theta))
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def build_c4_seeds(store_dir: Path, n: int, L: float) -> list[tuple[str, list[tuple[float, float, float]]]]:
    m = n // 4
    odd = (n & 3) == 1
    c = 0.5 * L
    seeds: list[tuple[str, list[tuple[float, float, float]]]] = []

    # 8 Parametric + Pinwheel Cross seeds
    angs = [20.0, 23.0, 26.0, 30.0, 34.0, -22.0, -26.0, -30.0]
    a_lo = max(2, int(math.floor(0.28 * L)))
    a_hi = max(a_lo + 1, int(math.floor(0.41 * L)))
    for idx, deg in enumerate(angs):
        a_sz = a_lo + (idx % max(1, a_hi - a_lo + 1))
        up = []
        for i in range(a_sz):
            for j in range(a_sz):
                up.append((L - 0.5 - i, L - 0.5 - j, 0.0))
        need_t = m - len(up)
        if need_t <= 0:
            up = up[:m]
            seeds.append((f"c4p_{int(deg)}_a{a_sz}", expand_c4(up, L, odd, 0.0)))
            continue
        th = math.radians(deg)
        bw = brickwork_points(L, th, 1.0 if deg >= 0 else -1.0, 0.0, 0.0)
        # Keep strictly in Quadrant 0 (x >= c, y >= c) and prefer farthest from upright corner
        q0_t = bw[(bw[:, 0] >= c + 0.02) & (bw[:, 1] >= c + 0.02)] if len(bw) else bw
        up_arr = np.array(up, dtype=np.float64)
        if len(q0_t) > 0:
            pm = c41.pair_sat_overlap_matrix(q0_t, up_arr)
            ov = np.max(pm, axis=1) + 0.3 * np.sum(pm, axis=1)
            ord_t = np.argsort(ov)
            chosen_t = q0_t[ord_t[:need_t]]
        else:
            chosen_t = np.zeros((0, 3), dtype=np.float64)
        q0 = list(up) + [(float(r[0]), float(r[1]), float(r[2])) for r in chosen_t]
        while len(q0) < m:
            ang_f = th
            rx = c + 0.5 + 0.8 * (len(q0) % 5)
            ry = c + 0.5 + 0.8 * ((len(q0) // 5) % 5)
            q0.append((min(L - 0.6, rx), min(L - 0.6, ry), ang_f))
        seeds.append((f"c4p_{int(deg)}_a{a_sz}", expand_c4(q0[:m], L, odd, math.radians(45.0) if idx % 2 else 0.0)))

    # 8 Scaled/Trimmed Don Yin Pinwheel Cross seeds (500, 541, 596)
    for nd in (541, 596, 500):
        if not (store_dir / f"n_{nd:04d}.json").exists():
            continue
        ld, sqsd = load_store_packing(store_dir, nd)
        ld, normd = norm_sqs_to_box(sqsd)
        arr = np.array(normd, dtype=np.float64)
        sc = L / max(ld, 1e-9)
        arr[:, 0] *= sc
        arr[:, 1] *= sc
        # Quadrant 0 candidates
        q0_all = arr[(arr[:, 0] >= c) & (arr[:, 1] >= c)]
        # Deduplicate close C4-symmetry images
        q0_list = [(float(r[0]), float(r[1]), float(r[2])) for r in q0_all]
        for v in (0, 1, 2):
            if v == 1:
                q0_cur = [(x, y, a) for x, y, a in q0_list]
            elif v == 2:
                # Mirror chirality of tilted arms
                q0_cur = [(L - y, L - x, -a) for x, y, a in q0_list]
            else:
                q0_cur = list(q0_list)
            if len(q0_cur) > m:
                # Drop outermost upright corner squares first
                q0_cur.sort(key=lambda s: (0 if min(abs(s[2] % (math.pi / 2)), math.pi / 2 - abs(s[2] % (math.pi / 2))) > 0.04 else 1, (s[0] - c) ** 2 + (s[1] - c) ** 2))
                q0_cur = q0_cur[:m]
            elif len(q0_cur) < m:
                need = m - len(q0_cur)
                cur_arr = np.array(q0_cur, dtype=np.float64) if q0_cur else np.zeros((0, 3))
                # Candidate upright slots in top-right quadrant
                cand_u = []
                for ix in range(max(1, int(math.floor(L - c)))):
                    for iy in range(max(1, int(math.floor(L - c)))):
                        cand_u.append((L - 0.5 - ix, L - 0.5 - iy, 0.0))
                cu = np.array(cand_u, dtype=np.float64)
                if len(cu) > 0 and len(cur_arr) > 0:
                    pm = c41.pair_sat_overlap_matrix(cu, cur_arr)
                    ord_u = np.argsort(np.max(pm, axis=1) + 0.2 * np.sum(pm, axis=1))
                    for ii in ord_u[:need]:
                        q0_cur.append((float(cu[ii, 0]), float(cu[ii, 1]), 0.0))
                while len(q0_cur) < m:
                    q0_cur.append((L - 0.6, L - 0.6, 0.0))
            seeds.append((f"c4d_{nd}_v{v}", expand_c4(q0_cur[:m], L, odd, 0.0)))
            if len(seeds) >= 16:
                break
        if len(seeds) >= 16:
            break
    return seeds[:16]


def build_c2_seeds(store_dir: Path, n: int, L: float) -> list[tuple[str, list[tuple[float, float, float]]]]:
    m = n // 2
    odd = (n & 1) == 1
    c = 0.5 * L
    seeds: list[tuple[str, list[tuple[float, float, float]]]] = []

    # 6 Parametric same-lean C2 crosses
    angs = [21.0, 24.0, 27.0, 32.0, -22.0, -26.0]
    for deg in angs:
        th = math.radians(deg)
        # 2 upright corner blocks in lower half-plane y < c (top-left/bottom-right style)
        k = int(math.floor(L))
        a_sz = max(2, int(math.floor(0.38 * k)))
        b_sz = max(2, int(math.floor(0.36 * k)))
        up = []
        for i in range(a_sz):
            for j in range(b_sz):
                if 0.5 + j < c - 0.1:
                    up.append((0.5 + i, 0.5 + j, 0.0))
        need_t = max(0, m - len(up))
        bw = brickwork_points(L, th, 1.0 if deg >= 0 else -1.0, 0.0, 0.0)
        h0_t = bw[bw[:, 1] < c - 0.02] if len(bw) else bw
        up_arr = np.array(up, dtype=np.float64) if up else np.zeros((0, 3))
        if len(h0_t) > 0 and len(up_arr) > 0:
            pm = c41.pair_sat_overlap_matrix(h0_t, up_arr)
            ord_t = np.argsort(np.max(pm, axis=1) + 0.3 * np.sum(pm, axis=1))
            chosen = h0_t[ord_t[:need_t]]
        else:
            chosen = h0_t[:need_t]
        h0 = list(up) + [(float(r[0]), float(r[1]), float(r[2])) for r in chosen]
        while len(h0) < m:
            h0.append((c, max(0.6, c - 1.0), th))
        seeds.append((f"c2p_{int(deg)}", expand_c2(h0[:m], L, odd, th)))

    # 6 C2-symmetrized variants of our best packing + Don Yin donors
    donor_list = [n]
    for d in (541, 596, 585, 685, 797, 853, 975):
        if d != n and (store_dir / f"n_{d:04d}.json").exists():
            donor_list.append(d)
    for nd in donor_list:
        if len(seeds) >= 12:
            break
        ld, sqsd = load_store_packing(store_dir, nd)
        ld, normd = norm_sqs_to_box(sqsd)
        arr = np.array(normd, dtype=np.float64)
        sc = L / max(ld, 1e-9)
        arr[:, 0] *= sc
        arr[:, 1] *= sc
        h0_raw = arr[arr[:, 1] < c]
        if len(h0_raw) < m - 30:
            h0_raw = arr[arr[:, 0] < c]
        h0 = [(float(r[0]), float(r[1]), float(r[2])) for r in h0_raw]
        # Adjust to exact m
        if len(h0) > m:
            h0.sort(key=lambda s: abs(s[1] - c), reverse=True)
            h0 = h0[:m]
        elif len(h0) < m:
            # Mirror fill from upper half if short
            up_src = [(L - float(r[0]), L - float(r[1]), float(r[2])) for r in arr[arr[:, 1] >= c]]
            for cand in up_src:
                if len(h0) >= m:
                    break
                if all(math.hypot(cand[0] - x, cand[1] - y) > 0.7 for x, y, _ in h0):
                    h0.append(cand)
            while len(h0) < m:
                h0.append((c, max(0.6, c - 1.5), 0.0))
        seeds.append((f"c2d_{nd}", expand_c2(h0[:m], L, odd, 0.0)))
    return seeds[:12]


def build_same_lean_l_seeds(store_dir: Path, n: int, L: float) -> list[tuple[str, float, list[tuple[float, float, float]]]]:
    """Track 3: Single-crystal same-lean L-block parametric + 90-deg arm-cloning."""
    k = int(math.floor(L))
    f = max(0.0, L - k)
    cands: list[tuple[float, str, list[tuple[float, float, float]]]] = []

    # 3A: Single-crystal same-lean brickwork L-block around top-right upright rectangle
    for deg in (19.0, 22.0, 25.0, 28.0, 31.0):
        th = math.radians(deg)
        for sh_sgn in (1.0, -1.0):
            bw = brickwork_points(L, th, sh_sgn, 0.0, 0.0)
            if len(bw) == 0:
                continue
            for a_frac in (0.56, 0.66, 0.76):
                a_sz = max(3, int(round(a_frac * k)))
                b_sz = a_sz
                up_list = []
                for i in range(a_sz):
                    for j in range(b_sz):
                        up_list.append((L - 0.5 - i, L - 0.5 - j, 0.0))
                up_arr = np.array(up_list, dtype=np.float64)
                need_t = n - len(up_arr)
                if need_t < 20 or len(bw) < need_t:
                    continue
                pm = c41.pair_sat_overlap_matrix(bw, up_arr)
                ov = np.max(pm, axis=1) + 0.35 * np.sum(pm, axis=1)
                ord_t = np.argsort(ov)
                chosen_t = bw[ord_t[:need_t]]
                full = np.vstack([up_arr, chosen_t])
                pm_f = c41.pair_sat_overlap_matrix(full, full)
                np.fill_diagonal(pm_f, 0.0)
                ov_tot = float(0.5 * np.sum(pm_f) + 8.0 * np.max(pm_f))
                cands.append((ov_tot, f"slL_{int(deg)}_s{'p' if sh_sgn>0 else 'm'}_a{a_sz}", [(float(r[0]), float(r[1]), float(r[2])) for r in full]))

    cands.sort(key=lambda t: t[0])
    out = [(tag, ov, sqs) for ov, tag, sqs in cands[:10]]

    # 3B: 90-deg rotation arm-cloning from self + nearest same-rem Don Yin donor
    rem = n - math.isqrt(n) ** 2
    donors = [n]
    for dk in (-1, 1, 2):
        nd = (math.isqrt(n) + dk) ** 2 + rem
        if nd != n and 100 <= nd <= 1000 and (store_dir / f"n_{nd:04d}.json").exists():
            donors.append(nd)
    clone_cands = []
    for nd in donors[:4]:
        ld, sqsd = load_store_packing(store_dir, nd)
        ld, normd = norm_sqs_to_box(sqsd)
        arr = np.array(normd, dtype=np.float64)
        sc = L / max(ld, 1e-9)
        arr[:, 0] *= sc
        arr[:, 1] *= sc
        degs = np.mod(np.degrees(arr[:, 2]), 90.0)
        tm = np.minimum(degs, 90.0 - degs) >= 1.5
        lo = arr[tm & (degs < 45.0)]
        hi = arr[tm & (degs >= 45.0)]
        arm = lo if len(lo) >= len(hi) else hi
        if len(arm) < 20:
            continue
        for rot_name, rot_fn in (("r90", lambda a: np.column_stack([L - a[:, 1], a[:, 0], a[:, 2]])), ("r270", lambda a: np.column_stack([a[:, 1], L - a[:, 0], a[:, 2]]))):
            arm2 = rot_fn(arm)
            pm = c41.pair_sat_overlap_matrix(arm2, arm)
            keep2 = np.max(pm, axis=1) < 0.25
            T_new = np.vstack([arm, arm2[keep2]])
            if len(T_new) >= n - 10:
                continue
            need_u = n - len(T_new)
            # Fill from {0, f} upright grid
            best_full = None
            best_ov = 1e9
            for ox, oy in ((0.0, 0.0), (0.0, f), (f, 0.0), (f, f)):
                xs = [ox + 0.5 + i for i in range(k + 1) if 0.5 - 1e-6 <= ox + 0.5 + i <= L - 0.5 + 1e-6]
                ys = [oy + 0.5 + j for j in range(k + 1) if 0.5 - 1e-6 <= oy + 0.5 + j <= L - 0.5 + 1e-6]
                if len(xs) * len(ys) < need_u:
                    continue
                gx, gy = np.meshgrid(xs, ys, indexing="ij")
                up_c = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
                pm_u = c41.pair_sat_overlap_matrix(up_c, T_new)
                ord_u = np.argsort(np.sum(pm_u, axis=1) + 2.5 * np.max(pm_u, axis=1))
                chosen_u = up_c[ord_u[:need_u]]
                ov_u = float(np.sum(pm_u[ord_u[:need_u]]))
                if ov_u < best_ov:
                    best_ov = ov_u
                    best_full = np.vstack([T_new, chosen_u])
            if best_full is not None:
                clone_cands.append((best_ov, f"cln_{nd}_{rot_name}", [(float(r[0]), float(r[1]), float(r[2])) for r in best_full]))
    clone_cands.sort(key=lambda t: t[0])
    for ov, tag, sqs in clone_cands[:6]:
        out.append((tag, ov, sqs))
    return out[:16]


def _fq_worker(job: tuple[int, str, list, float, float, int, str]) -> dict:
    n, tag, sqs, cur_l, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c54_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def run_fq_batch(jobs: list, workers: int, label: str) -> tuple[int, float, str, dict[int, tuple[float, str, list]]]:
    ok_cnt = 0
    best_dl = 1e9
    best_tag = ""
    best_cand: dict[int, tuple[float, str, list]] = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        done = 0
        for f in as_completed([ex.submit(_fq_worker, j) for j in jobs]):
            done += 1
            res = f.result()
            if res["ok"]:
                ok_cnt += 1
                dl = float(res["dl"])
                if dl < best_dl:
                    best_dl, best_tag = dl, f"n={res['n']} {res['tag']}"
                if dl < -1e-11 and res["sqs"] is not None:
                    tn = res["n"]
                    if tn not in best_cand or dl < best_cand[tn][0]:
                        best_cand[tn] = (dl, res["tag"], res["sqs"])
                        print(f"  *** HIT [{label}] n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
            if done % 100 == 0 or done == len(jobs):
                print(f"  [{label} fq {done}/{len(jobs)}] ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e} ({best_tag}) elapsed={time.time()-t0:.0f}s", flush=True)
    return ok_cnt, best_dl, best_tag, best_cand


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 54: C4 Pinwheel + C2 Cross + Same-Lean L-Block")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    top_ns = load_top_gaps(args.top_k)
    c4_ns = sorted({n for n in top_ns + [916, 901] if (n & 3) in (0, 1)})
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    won_all: set[int] = set()
    t0 = time.time()

    print(
        f"CYCLE 54 [C4 PINWHEEL + C2 CROSS + SAME-LEAN L] START | top={len(top_ns)} c4={len(c4_ns)} "
        f"start_score={start_score:.10f}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c54_pw_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # ---- TRACK 1: GPU-0 C4 Quarter-Turn Pinwheel Cross ----
        t1_jobs = []
        t1_gpu_s = 0.0
        t1_kept = 0
        for n in c4_ns:
            cur_l, _ = load_store_packing(store_dir, n)
            seeds = build_c4_seeds(store_dir, n, cur_l)
            surv, wt = run_gpu_harden_sym(n, cur_l, seeds, reps_per_seed=16, n_out=12, seed_u32=54100 + n, work_dir=tmp_dir, sym_flag="--sym-c4")
            t1_gpu_s += wt
            t1_kept += len(surv)
            for si, (stag, sm, ovm, gsqs) in enumerate(surv):
                t1_jobs.append((n, f"c4_a06_{stag}", gsqs, cur_l, 0.06, 10000 + n * 41 + si, tmp_s))
                t1_jobs.append((n, f"c4_a12_{stag}", gsqs, cur_l, 0.12, 20000 + n * 41 + si, tmp_s))
        print(f"[T1 C4 GPU] kept={t1_kept} gpu_s={t1_gpu_s:.1f}s | launching {len(t1_jobs)} fq jobs...", flush=True)
        t1_ok, t1_bdl, t1_btag, t1_best = run_fq_batch(t1_jobs, args.workers, "T1_C4")
        if t1_best:
            jp = tmp_dir / "c54_t1.jsonl"
            for tn, (_, tag, sqs) in sorted(t1_best.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c54_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins += int(rep["accepted"])
            total_invalid += int(rep["invalid"])
            cur_score = float(rep["total_score"])
            print(f"[T1 ingest] acc={rep['accepted']} inv={rep['invalid']} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if rep["invalid"] > 0:
                return 2
            won_all.update(t1_best.keys())

        # ---- TRACK 2: GPU-0 C2 Same-Lean 180-deg Cross ----
        t2_jobs = []
        t2_gpu_s = 0.0
        t2_kept = 0
        for n in top_ns:
            cur_l, _ = load_store_packing(store_dir, n)
            seeds = build_c2_seeds(store_dir, n, cur_l)
            surv, wt = run_gpu_harden_sym(n, cur_l, seeds, reps_per_seed=16, n_out=8, seed_u32=54200 + n, work_dir=tmp_dir, sym_flag="--sym-c2")
            t2_gpu_s += wt
            t2_kept += len(surv)
            for si, (stag, sm, ovm, gsqs) in enumerate(surv):
                t2_jobs.append((n, f"c2_a06_{stag}", gsqs, cur_l, 0.06, 30000 + n * 41 + si, tmp_s))
                t2_jobs.append((n, f"c2_a12_{stag}", gsqs, cur_l, 0.12, 40000 + n * 41 + si, tmp_s))
        print(f"[T2 C2 GPU] kept={t2_kept} gpu_s={t2_gpu_s:.1f}s | launching {len(t2_jobs)} fq jobs...", flush=True)
        t2_ok, t2_bdl, t2_btag, t2_best = run_fq_batch(t2_jobs, args.workers, "T2_C2")
        if t2_best:
            jp = tmp_dir / "c54_t2.jsonl"
            for tn, (_, tag, sqs) in sorted(t2_best.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c54_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins += int(rep["accepted"])
            total_invalid += int(rep["invalid"])
            cur_score = float(rep["total_score"])
            print(f"[T2 ingest] acc={rep['accepted']} inv={rep['invalid']} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if rep["invalid"] > 0:
                return 2
            won_all.update(t2_best.keys())

        # ---- TRACK 3: Single-Crystal Same-Lean L-Block + 90-deg Arm Cloning ----
        t3_jobs = []
        t3_gpu_s = 0.0
        t3_kept = 0
        for n in top_ns:
            cur_l, _ = load_store_packing(store_dir, n)
            lseeds = build_same_lean_l_seeds(store_dir, n, cur_l)
            for idx, (tag, _, sqs) in enumerate(lseeds):
                t3_jobs.append((n, f"d08_{tag}", sqs, cur_l, 0.08, 50000 + n * 41 + idx, tmp_s))
            gh_seeds = [(tag, norm_sqs_to_box(sqs)[1]) for tag, _, sqs in lseeds]
            surv, wt = run_gpu_harden_sym(n, cur_l, gh_seeds, reps_per_seed=12, n_out=8, seed_u32=54300 + n, work_dir=tmp_dir, sym_flag=None)
            t3_gpu_s += wt
            t3_kept += len(surv)
            for si, (stag, sm, ovm, gsqs) in enumerate(surv):
                t3_jobs.append((n, f"gh_{stag}", gsqs, cur_l, 0.08, 60000 + n * 41 + si, tmp_s))
        print(f"[T3 Same-Lean L GPU] kept={t3_kept} gpu_s={t3_gpu_s:.1f}s | launching {len(t3_jobs)} fq jobs...", flush=True)
        t3_ok, t3_bdl, t3_btag, t3_best = run_fq_batch(t3_jobs, args.workers, "T3_SL")
        if t3_best:
            jp = tmp_dir / "c54_t3.jsonl"
            for tn, (_, tag, sqs) in sorted(t3_best.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c54_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins += int(rep["accepted"])
            total_invalid += int(rep["invalid"])
            cur_score = float(rep["total_score"])
            print(f"[T3 ingest] acc={rep['accepted']} inv={rep['invalid']} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if rep["invalid"] > 0:
                return 2
            won_all.update(t3_best.keys())

        if won_all:
            wn = sorted(won_all)
            cw, cinv, cur_score = post_win_cascade(store, store_dir, wn, tmp_dir, args.workers, "c54")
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
        f"CYCLE 54 DONE in {time.time()-t0:.1f}s | "
        f"T1_C4({t1_ok}/{len(t1_jobs)}, best={t1_bdl:+.3e} {t1_btag}) | "
        f"T2_C2({t2_ok}/{len(t2_jobs)}, best={t2_bdl:+.3e} {t2_btag}) | "
        f"T3_SL({t3_ok}/{len(t3_jobs)}, best={t3_bdl:+.3e} {t3_btag}) | "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score-start_score:+.3e} total={cur_score:.10f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
