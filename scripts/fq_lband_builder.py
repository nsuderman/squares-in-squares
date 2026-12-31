#!/usr/bin/env python3
"""Cycle 30 Engine 2C: Split-MILP exact-angle two-arm L-band builder + fq quench.

Ported from lostdecimal27 (Apache 2.0) & az05192000gmailcom's `lband2.py` (point-clique rows +
connected-component split MILP + HiGHS threads=1 + step-up f + fq quench).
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
from scipy.optimize import Bounds, LinearConstraint, brentq, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import scipy.optimize._milp as _milp

# Prevent HiGHS thread spinning across parallel worker processes.
if hasattr(_milp, "_highs_wrapper"):
    _hw = _milp._highs_wrapper
    _milp._highs_wrapper = lambda *a: _hw(*a[:-1], dict(a[-1], threads=1))

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import run_fq_quench, write_jsonl_candidate  # type: ignore
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0298117254
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
OFF = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def corners(sol: np.ndarray) -> np.ndarray:
    sol = np.asarray(sol, float)
    c, s = np.cos(sol[:, 2]), np.sin(sol[:, 2])
    cs = np.empty((len(sol), 4, 2))
    cs[:, :, 0] = sol[:, None, 0] + OFF[None, :, 0] * c[:, None] - OFF[None, :, 1] * s[:, None]
    cs[:, :, 1] = sol[:, None, 1] + OFF[None, :, 0] * s[:, None] + OFF[None, :, 1] * c[:, None]
    return cs


def separation(sol: np.ndarray, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    cs = corners(sol)
    ci, si, cj, sj = np.cos(sol[I, 2]), np.sin(sol[I, 2]), np.cos(sol[J, 2]), np.sin(sol[J, 2])
    axes = np.stack(
        [np.stack([ci, si], -1), np.stack([-si, ci], -1), np.stack([cj, sj], -1), np.stack([-sj, cj], -1)], 1
    )
    pi = np.einsum("mkd,mad->mak", cs[I], axes)
    pj = np.einsum("mkd,mad->mak", cs[J], axes)
    return (np.maximum(pi.min(-1), pj.min(-1)) - np.minimum(pi.max(-1), pj.max(-1))).max(-1)


def conflicts(sol: np.ndarray, margin: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    if len(sol) < 2:
        return np.empty(0, int), np.empty(0, int)
    p = cKDTree(sol[:, :2]).query_pairs(math.sqrt(2.0) + 1e-6, output_type="ndarray")
    if len(p) == 0:
        return np.empty(0, int), np.empty(0, int)
    I, J = p[:, 0], p[:, 1]
    m = separation(sol, I, J) < -margin
    return I[m], J[m]


def solve_theta(N: int, M: int, f: float) -> float | None:
    g = lambda t: N * math.cos(t) + math.sin(t) - (M + f)
    lo = math.atan2(1.0, N) + 1e-9
    hi = math.pi / 2 - 1e-9
    if g(lo) < 0 or g(hi) > 0:
        return None
    return float(brentq(g, lo, hi, xtol=1e-15))


def columns(theta: float, N: int, x0: float, length: float, slide: float = 0.0) -> list[tuple[int, float, float, float]]:
    c, s = math.cos(theta), math.sin(theta)
    hx = 0.5 * (c + s)
    out = []
    for k in range(-6, int(length * c) + 8):
        for j in range(N):
            jj = j + slide
            x, y = x0 + k / c - jj * s, hx + jj * c
            if x - hx < -1e-9 or x + hx > length + 1e-9 or y - hx < -1e-9:
                continue
            out.append((k, x, y, theta))
    return out


def place(sq: list[tuple[int, float, float, float]], mode: str, Wb: float) -> list[tuple[int, float, float, float]]:
    out = []
    for k, x, y, t in sq:
        if mode == "top":
            out.append((k, x, Wb - y, -t))
        elif mode == "right_rot":
            out.append((k, Wb - y, x, t))
        else:
            out.append((k, Wb - y, Wb - x, -t))
    return out


def wall_candidates(Wb: float, Hb: float) -> np.ndarray:
    xs = sorted(
        {round(0.5 + i, 9) for i in range(int(Wb) + 1) if 0.5 + i <= Wb - 0.5 + 1e-9}
        | {round(Wb - 0.5 - i, 9) for i in range(int(Wb) + 1) if 0.5 + i <= Wb - 0.5 + 1e-9}
    )
    ys = sorted(
        {round(0.5 + i, 9) for i in range(int(Hb) + 1) if 0.5 + i <= Hb - 0.5 + 1e-9}
        | {round(Hb - 0.5 - i, 9) for i in range(int(Hb) + 1) if 0.5 + i <= Hb - 0.5 + 1e-9}
    )
    return np.array([(x, y, 0.0) for x in xs for y in ys], dtype=float)


def point_cliques(sub: np.ndarray, step: float = 0.2, half: float = 0.5 - 1e-9) -> list[np.ndarray]:
    c, s = np.cos(sub[:, 2]), np.sin(sub[:, 2])
    r = half * (np.abs(c) + np.abs(s))
    x0 = math.floor((sub[:, 0] - r).min() / step) * step
    y0 = math.floor((sub[:, 1] - r).min() / step) * step
    ny = int(math.ceil(((sub[:, 1] + r).max() - y0) / step)) + 1
    pts, mem = [], []
    for i in range(len(sub)):
        gx = np.arange(math.ceil((sub[i, 0] - r[i] - x0) / step), math.floor((sub[i, 0] + r[i] - x0) / step) + 1)
        gy = np.arange(math.ceil((sub[i, 1] - r[i] - y0) / step), math.floor((sub[i, 1] + r[i] - y0) / step) + 1)
        if len(gx) == 0 or len(gy) == 0:
            continue
        GX, GY = np.meshgrid(gx, gy, indexing="ij")
        dx = x0 + GX.ravel() * step - sub[i, 0]
        dy = y0 + GY.ravel() * step - sub[i, 1]
        inside = (np.abs(c[i] * dx + s[i] * dy) < half) & (np.abs(-s[i] * dx + c[i] * dy) < half)
        key = (GX.ravel() * ny + GY.ravel())[inside].astype(np.int64)
        if len(key):
            pts.append(key)
            mem.append(np.full(len(key), i))
    if not pts:
        return []
    pts_a = np.concatenate(pts)
    mem_a = np.concatenate(mem)
    o = np.lexsort((mem_a, pts_a))
    pts_a, mem_a = pts_a[o], mem_a[o]
    cut = np.flatnonzero(np.diff(pts_a)) + 1
    seen, out = set(), []
    for g in np.split(mem_a, cut):
        if len(g) > 1:
            t = tuple(g.tolist())
            if t not in seen:
                seen.add(t)
                out.append(g)
    return out


def solve_group(cand: np.ndarray, idx: np.ndarray, time_limit: float, tol: float = 1e-7) -> np.ndarray:
    sub = cand[idx]
    m = len(sub)
    if m == 1:
        return idx
    I, J = conflicts(sub, margin=tol)
    rows = list(np.repeat(np.arange(len(I)), 2))
    cols = list(np.stack([I, J], 1).ravel()) if len(I) else []
    nrow = len(I)
    for g in point_cliques(sub, half=0.5 - max(tol, 1e-9)):
        rows += [nrow] * len(g)
        cols += g.tolist()
        nrow += 1
    if nrow == 0:
        return idx
    A = coo_matrix((np.ones(len(rows)), (np.array(rows), np.array(cols))), shape=(nrow, m))
    res = milp(
        c=-np.ones(m),
        constraints=[LinearConstraint(A, -np.inf, 1)],
        integrality=np.ones(m),
        bounds=Bounds(0, 1),
        options={"time_limit": time_limit, "disp": False},
    )
    if res.x is None:
        return idx[:0]
    return idx[res.x > 0.5]


def assemble_split(
    K: int,
    f: float,
    N: int,
    ph_top: float,
    ph_right: float,
    mode: str,
    ec: int = 4,
    phases: int = 6,
    jm: float = 3.0,
    rich: float = 0.25,
    time_limit: float = 20.0,
    tol: float = 1e-7,
) -> tuple[int, np.ndarray | None]:
    Wb = K + f
    th = solve_theta(N, N - 1, f)
    if th is None:
        return 0, None
    a = K - N + 1
    if a < 4:
        return 0, None
    core, cand = [], []
    for p in range(phases):
        sl = p / phases
        top = place(columns(th, N, ph_top, Wb, sl), "top", Wb)
        rgt = place(columns(th, N, ph_right, Wb, sl), mode, Wb)
        if not top or not rgt:
            return 0, None
        ktop = sorted({q[0] for q in top})
        for k, x, y, t in top:
            inner = ktop[0] + ec <= k and x < a - jm
            if inner and p == 0:
                core.append((x, y, t))
            elif not inner:
                cand.append((x, y, t))
        for k, x, y, t in rgt:
            if y > Wb + 1e-9:
                continue
            inner = y > 1.0 + ec and y < a - jm
            if inner and p == 0:
                core.append((x, y, t))
            elif not inner:
                cand.append((x, y, t))
    if not cand:
        return 0, None
    nt = len(cand)
    up = [wall_candidates(Wb, Wb)]
    if rich > 0:
        lo = max(0.0, a - jm - 1.0)
        xs = np.arange(lo + 0.5, Wb - 0.5 + 1e-9, rich)
        rows_y = [Wb - 0.5 - j for j in range(int(Wb - lo) + 1) if Wb - 0.5 - j >= lo + 0.5]
        if len(xs) and len(rows_y):
            up.append(np.array([(x, y, 0.0) for x in xs for y in rows_y], dtype=float))
            up.append(np.array([(y, x, 0.0) for x in xs for y in rows_y], dtype=float))
    core_a = np.array(core, dtype=float).reshape(-1, 3)
    block = np.array([(i + 0.5, j + 0.5, 0.0) for i in range(a) for j in range(a)], dtype=float)
    cand_a = np.vstack([np.array(cand, dtype=float).reshape(-1, 3)] + up)
    key = np.round(cand_a, 7)
    _, first = np.unique(key, axis=0, return_index=True)
    first = np.sort(first)
    tilted = first < nt
    cand_a = cand_a[first]
    order = np.argsort(~tilted, kind="stable")
    cand_a = cand_a[order]

    fixed = np.vstack([core_a, block])
    allsq = np.vstack([fixed, cand_a])
    I, J = conflicts(allsq, margin=tol)
    nf = len(fixed)
    if np.any((I < nf) & (J < nf)):
        return 0, None
    bad = np.zeros(len(allsq), bool)
    bad[J[(I < nf) & (J >= nf)]] = True
    bad[I[(J < nf) & (I >= nf)]] = True
    cand_a = cand_a[~bad[nf:]]

    if len(cand_a) == 0:
        return len(fixed), fixed
    I, J = conflicts(cand_a, margin=tol)
    m = len(cand_a)
    G = coo_matrix((np.ones(len(I)), (I, J)), shape=(m, m))
    ncomp, lab = connected_components(G, directed=False)
    chosen = []
    for comp in range(ncomp):
        idx = np.where(lab == comp)[0]
        sel = solve_group(cand_a, idx, time_limit, tol)
        chosen.append(sel)
    sel_all = np.concatenate(chosen) if chosen else np.zeros(0, int)
    sol = np.vstack([fixed, cand_a[sel_all]])
    return len(sol), sol


def trim_to_n(sol: np.ndarray, n: int) -> np.ndarray:
    if len(sol) <= n:
        return sol
    # Prefer keeping squares farther from the diagonal / inside core, dropping outer surplus
    keep = np.argsort(-np.abs(sol[:, 0] - sol[:, 1]))[:n]
    return sol[np.sort(keep)]


def _milp_worker(args: tuple[int, int, float, int, str, float, float, float, float]) -> dict:
    n, K, f, N, mode, pt, pr, tl, tol = args
    try:
        cnt, sol = assemble_split(K, f, N, pt, pr, mode, ec=4, phases=6, jm=3.0, rich=0.25, time_limit=tl, tol=tol)
    except Exception:
        return {"n": n, "cnt": 0, "N": N, "mode": mode, "f": f, "pt": pt, "pr": pr, "tol": tol, "sqs": None}
    if sol is None or cnt < n:
        return {"n": n, "cnt": cnt, "N": N, "mode": mode, "f": f, "pt": pt, "pr": pr, "tol": tol, "sqs": None}
    trimmed = trim_to_n(sol, n)
    sqs = [(float(r[0]), float(r[1]), float(r[2])) for r in trimmed]
    return {"n": n, "cnt": cnt, "N": N, "mode": mode, "f": f, "pt": pt, "pr": pr, "tol": tol, "sqs": sqs}


def _fq_lband_worker(args: tuple[int, str, list[tuple[float, float, float]], str, list[str], float, str, float]) -> dict:
    n, base_tag, sqs, sname, fq_args, timeout, tmp_dir, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(tmp_dir), f"lb_{n}_{sname}_{os.getpid()}", timeout=timeout)
    if res is None:
        return {"ok": False, "l_out": math.inf, "sqs": None, "tag": f"{base_tag}_{sname}"}
    l_out, out_sqs = res
    return {
        "ok": True,
        "l_out": l_out,
        "sqs": out_sqs if l_out < cur_l - 1e-11 else None,
        "tag": f"{base_tag}_{sname}",
    }


def select_targets(store_dir: Path, top: int, k_min: int) -> list[tuple[int, int, float]]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    ranked = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        K = int(math.floor(cur_l))
        if K < k_min:
            continue
        ref_l = float(ref[n - 1])
        dscore = (cur_l - ref_l) / math.sqrt(n)
        if dscore > 1e-10:
            ranked.append((dscore, n, K, cur_l))
    ranked.sort(reverse=True)
    return [(n, K, cur_l) for _, n, K, cur_l in ranked[:top]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--k-min", type=int, default=24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--tl", type=float, default=6.0)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = select_targets(store_dir, top=args.top, k_min=args.k_min)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 30 [2C] SPLIT-MILP L-BAND BUILDER START | targets={len(targets)} k_min={args.k_min} "
        f"workers={args.workers} tl={args.tl}s start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    phase_pairs = ((0.0, 0.0), (0.0, 0.5), (0.5, 0.0), (0.5, 0.5), (0.2, 0.7))
    with tempfile.TemporaryDirectory(prefix="fq2c_") as tmp_dir:
        for t_idx, (n, K, cur_l) in enumerate(targets, 1):
            t_n = time.time()
            cur_f = cur_l - K
            f_list = [f for f in (cur_f + 0.008, cur_f + 0.016, cur_f + 0.024) if 0.35 < f < 0.995]
            mjobs = []
            for f in f_list:
                for N in (6, 7, 8, 9, 10):
                    if N - 1 > K:
                        continue
                    for mode in ("right_rot", "right_ref"):
                        for tol in (1e-7, 0.025):
                            for pt, pr in ((0.0, 0.0), (0.5, 0.5), (0.2, 0.7)):
                                mjobs.append((n, K, f, N, mode, pt, pr, args.tl, tol))

            # Phase 1: Parallel MILP assembly only -> keep top 3 distinct assemblies with cnt >= n
            best_cnt = 0
            hits = []
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_milp_worker, j) for j in mjobs]):
                    r = fut.result()
                    if r["cnt"] > best_cnt:
                        best_cnt = r["cnt"]
                    if r["sqs"] is not None:
                        hits.append(r)

            hits.sort(key=lambda r: (r["f"], -r["cnt"]))
            top_asms = []
            seen_keys = set()
            for h in hits:
                key = (h["N"], h["mode"], round(h["f"], 4))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                top_asms.append(h)
                if len(top_asms) >= 3:
                    break
            if len(top_asms) < 3:
                for h in hits:
                    if h not in top_asms:
                        top_asms.append(h)
                        if len(top_asms) >= 3:
                            break

            # Phase 2: Parallel fq quench with --loosen 1.015 AND --soft-a0 0.12
            best_l = math.inf
            best_sqs = None
            best_tag = "none"
            q_ok = 0
            if top_asms:
                qjobs = []
                for idx_a, h in enumerate(top_asms):
                    btag = f"lband_N{h['N']}_{h['mode']}_f{h['f']:.4f}_p{h['pt']:.1f}_{h['pr']:.1f}"
                    qjobs.append((n, btag, h["sqs"], f"lo15_a{idx_a}", ["--loosen", "1.015", "--finish", "--deadline", "35"], 65.0, tmp_dir, cur_l))
                    qjobs.append((n, btag, h["sqs"], f"soft12_a{idx_a}", ["--soft-a0", "0.12", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(3600 + n + idx_a), "--finish", "--deadline", "35"], 65.0, tmp_dir, cur_l))
                with ProcessPoolExecutor(max_workers=min(args.workers, len(qjobs))) as ex:
                    for fut in as_completed([ex.submit(_fq_lband_worker, j) for j in qjobs]):
                        r = fut.result()
                        if r["ok"]:
                            q_ok += 1
                            if r["l_out"] < best_l:
                                best_l = r["l_out"]
                                best_sqs = r["sqs"]
                                best_tag = r["tag"]
            jobs_cap = mjobs

            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = Path(tmp_dir) / f"lband_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, f"fq2c_{best_tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv} on n={n}!", flush=True)
                    return 2
                if w > 0:
                    cl_path = Path("/tmp/c30_2c_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        cw = int(cres.get("accepted", cres.get("improved", 0)))
                        w += cw
                        total_wins += cw
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            dl_s = f"{best_l - cur_l:+.6f}" if math.isfinite(best_l) else "n/a"
            pct = 100.0 * t_idx / max(1, len(targets))
            print(
                f"STATUS {fmt_bar(t_idx, len(targets))} {pct:5.1f}% | {t_idx}/{len(targets)} n={n:4d} "
                f"(K={K},cur_f={cur_f:.4f}) jobs={len(jobs_cap)} best_cnt={best_cnt} q_ok={q_ok} "
                f"best_dL={dl_s} [{best_tag}] win={w} wins={total_wins} dt={time.time()-t_n:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 30 [2C] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
