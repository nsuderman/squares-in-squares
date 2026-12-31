#!/usr/bin/env python3
"""Cycle 31 Engine 31B: Vectorized 7x7 area-weighted inexact L-cut (`k+1 -> k`) + MIT Rust `fq`.

Ported from Evan Daniel's MIT `lcut.py` (`evand/square-packing`):
Evaluates unit horizontal + vertical strips across a donor packing of side ~k+1, computes each
square's area fraction inside the strip union via 7x7 sampling, removes the exact `d = n0 - n`
squares with highest area inside the union (minimizing kept-inside + removed-outside disturbance),
shifts beyond-strip squares by -1, and relaxes with `fq`.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0298117254
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")

_U = (np.arange(7) + 0.5) / 7.0 - 0.5
_UU = np.array([(u, v) for u in _U for v in _U], dtype=float)


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def samples_7x7(sqs_norm: np.ndarray) -> np.ndarray:
    """Return (N, 49, 2) world-frame sample points per square (radians)."""
    c = np.cos(sqs_norm[:, 2])[:, None]
    s = np.sin(sqs_norm[:, 2])[:, None]
    ux = _UU[None, :, 0]
    uy = _UU[None, :, 1]
    X = sqs_norm[:, 0:1] + c * ux - s * uy
    Y = sqs_norm[:, 1:2] + s * ux + c * uy
    return np.stack([X, Y], axis=-1)


def find_best_cuts(
    sqs_norm: np.ndarray,
    L: float,
    d_remove: int,
    step: float = 0.20,
    top_m: int = 4,
    sep: float = 0.40,
) -> list[tuple[float, float, float, list[tuple[float, float, float]]]]:
    """Return up to `top_m` lowest-disturbance (score, cx, cy, shifted_sqs) cuts removing exact `d_remove`."""
    n0 = len(sqs_norm)
    if d_remove <= 0 or d_remove >= n0:
        return []
    P = samples_7x7(sqs_norm)
    X = P[..., 0]  # (N, 49)
    Y = P[..., 1]  # (N, 49)
    # 1D grid starts inside [0.8, L - 1.8]
    cs = np.arange(0.8, max(0.81, L - 1.8), step)
    if len(cs) == 0:
        return []
    # Precompute 1D membership masks (M, N, 49) using uint8/bool? Use fast per-strip counts + intersection matrix!
    inv49 = 1.0 / 49.0
    # Store sample counts per square for each strip
    # X_in[ix]: (N, 49) bool; vx[ix, i] = count of samples of sq i in [cx, cx+1)
    x_masks = [(X >= cx) & (X < cx + 1.0) for cx in cs]
    y_masks = [(Y >= cy) & (Y < cy + 1.0) for cy in cs]
    vx = np.array([m.sum(axis=1) for m in x_masks], dtype=np.float32) * inv49  # (G, N)
    hy = np.array([m.sum(axis=1) for m in y_masks], dtype=np.float32) * inv49  # (G, N)
    # Fast crossing adjustment: only squares whose bbox hits [cx, cx+1) x [cy, cy+1) can have overlap!
    # Using matrix multiply per (ix, iy) on flattened 49? No, even faster:
    # For each ix, only consider squares with vx[ix] > 0; for each iy, compute intersection count!
    # First score using fast upper bound (vx + hy, exact except crossing cell of <=4 squares), keep top 60 pairs,
    # then recompute exact union score on top 60! Wait: crossing cell affects at most ~2 squares (subtract <= 1.0).
    G = len(cs)
    candidates: list[tuple[float, float, float]] = []
    # Precompute crossing mask approximation via center bbox? Even cleaner: exact 7x7 union on sparse crossing!
    # Actually at G=140, doing full (G, G) with top-d partition on vx+hy takes ~0.15s if vectorized over iy!
    # Better: use numpy argpartition across G*N? Process 1 ix at a time -> (G, N) f = vx[ix:ix+1] + hy!
    xs_c = sqs_norm[:, 0]
    ys_c = sqs_norm[:, 1]
    for ix, cx in enumerate(cs):
        vx_row = vx[ix]
        f_mat = vx_row[None, :] + hy  # (G, N)
        # Approximate exact union by subtracting min(vx, hy) ONLY where center lies near crossing (<=1.5)
        near_x = (xs_c >= cx - 0.8) & (xs_c <= cx + 1.8)
        if np.any(near_x):
            x_idx = np.where(near_x)[0]
            xm = x_masks[ix][x_idx]  # (K, 49)
            for k_i, sq_i in enumerate(x_idx):
                ym_sq = Y[sq_i]
                # Count exact overlap for all iy in one broadcast
                # Only iy where hy[iy, sq_i] > 0 matter
                iy_nz = np.where(hy[:, sq_i] > 0.0)[0]
                if len(iy_nz):
                    xm_k = xm[k_i]
                    for iy in iy_nz:
                        ov = int((xm_k & (ym_sq >= cs[iy]) & (ym_sq < cs[iy] + 1.0)).sum())
                        if ov:
                            f_mat[iy, sq_i] -= ov * inv49
        # For each iy, remove exact d_remove largest f values:
        # disturbance = sum(all f) - 2*sum(top d_remove f) + d_remove
        # Check: sum(kept f) + sum(1 - removed f) = (sum_all - sum_rm) + (d - sum_rm) = sum_all - 2*sum_rm + d!
        sum_all = f_mat.sum(axis=1)
        part = np.partition(f_mat, n0 - d_remove, axis=1)[:, n0 - d_remove :]
        scores = sum_all - 2.0 * part.sum(axis=1) + float(d_remove)
        best_iy = int(np.argmin(scores))
        # Take top 3 iy per ix to keep diversity
        top_iys = np.argsort(scores)[:3]
        for iy in top_iys:
            candidates.append((float(scores[iy]), float(cx), float(cs[iy])))

    candidates.sort(key=lambda t: t[0])
    chosen: list[tuple[float, float, float, list[tuple[float, float, float]]]] = []
    for sc, cx, cy in candidates:
        if any(abs(cx - c2) + abs(cy - cy2) < sep for _, c2, cy2, _ in chosen):
            continue
        # Recompute exact union fraction & build shifted packing
        f_exact = (((X >= cx) & (X < cx + 1.0)) | ((Y >= cy) & (Y < cy + 1.0))).mean(axis=1)
        rm_idx = set(np.argsort(-f_exact)[:d_remove].tolist())
        sc_exact = float(sum(1.0 - f_exact[i] if i in rm_idx else f_exact[i] for i in range(n0)))
        shifted: list[tuple[float, float, float]] = []
        for i in range(n0):
            if i in rm_idx:
                continue
            x, y, a = float(sqs_norm[i, 0]), float(sqs_norm[i, 1]), float(sqs_norm[i, 2])
            if x >= cx + 0.5:
                x -= 1.0
            if y >= cy + 0.5:
                y -= 1.0
            shifted.append((x, y, a))
        chosen.append((sc_exact, cx, cy, shifted))
        if len(chosen) >= top_m:
            break
    chosen.sort(key=lambda t: t[0])
    return chosen


def discover_donors(entries: dict, n: int, cur_l: float, max_donors: int = 5) -> list[tuple[int, float]]:
    k = int(math.floor(cur_l))
    cur_f = cur_l - k
    cands: list[tuple[float, int, float]] = []
    for n0 in range(50, 1001):
        rec = entries.get(str(n0))
        if not rec or n0 == n:
            continue
        l0 = float(rec["L_str"])
        k0 = int(math.floor(l0))
        if k0 != k + 1:
            continue
        f0 = l0 - k0
        d_rem = n0 - n
        if f0 <= cur_f + 0.010 and (2 * k - 5) <= d_rem <= (2 * k + 6):
            cands.append((f0 - cur_f, n0, l0))
    cands.sort()
    return [(n0, l0) for _, n0, l0 in cands[:max_donors]]


def _worker(args: tuple[list[tuple[float, float, float]], int, int, int, str, list[str], float, str, float]) -> dict:
    sqs, n, donor_n, c_idx, sname, fq_args, timeout, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"lc_{n}_{donor_n}_{c_idx}_{sname}_{os.getpid()}", timeout=timeout)
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": ""}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"from{donor_n}_c{c_idx}_{sname}",
    }


def select_targets(store_dir: Path, top: int) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    gaps: list[tuple[float, int]] = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        ref_l = float(ref[n - 1])
        ds = (cur_l - ref_l) / math.sqrt(n)
        if ds > 1e-10:
            gaps.append((ds, n))
    gaps.sort(reverse=True)
    return [n for _, n in gaps[:top]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--step", type=float, default=0.20)
    ap.add_argument("--max-cuts-per-n", type=int, default=12)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = select_targets(store_dir, top=args.top)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 31 [31B] INEXACT 7x7 L-CUT START | targets={len(targets)} step={args.step} "
        f"max_cuts={args.max_cuts_per_n} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    # Cache normalized donor arrays + 7x7 cuts
    with tempfile.TemporaryDirectory(prefix="fq31b_") as tmp_dir:
        for t_idx, n in enumerate(targets, 1):
            t_n = time.time()
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            cur_l = float(entries[str(n)]["L_str"])
            donors = discover_donors(entries, n, cur_l, max_donors=5)
            all_cuts: list[tuple[float, int, list[tuple[float, float, float]]]] = []
            for n0, l0 in donors:
                _, sqs0 = load_store_packing(store_dir, n0)
                min_x, min_y, _, _, L0 = bounding_box_and_side(sqs0)
                arr0 = np.array([(x - min_x, y - min_y, a) for x, y, a in sqs0], dtype=float)
                cuts = find_best_cuts(arr0, L0, n0 - n, step=args.step, top_m=4, sep=0.40)
                for sc, _, _, shifted in cuts:
                    all_cuts.append((sc, n0, shifted))
            all_cuts.sort(key=lambda x: x[0])
            all_cuts = all_cuts[: args.max_cuts_per_n]

            jobs = []
            for ci, (_, n0, shifted) in enumerate(all_cuts):
                jobs.append((shifted, n, n0, ci, "lo102", ["--loosen", "1.02", "--finish", "--deadline", "25"], 55.0, tmp_dir, cur_l))
                jobs.append((shifted, n, n0, ci, "soft14", ["--soft-a0", "0.14", "--soft-steps", "20", "--soft-kick", "0.015", "--seed", str(32000 + n * 17 + ci), "--finish", "--deadline", "30"], 65.0, tmp_dir, cur_l))

            best_l = math.inf
            best_sqs = None
            best_tag = "none"
            ok_cnt = 0
            if jobs:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
                    for fut in as_completed([ex.submit(_worker, j) for j in jobs]):
                        r = fut.result()
                        if r["ok"]:
                            ok_cnt += 1
                            if r["l_out"] < best_l:
                                best_l = r["l_out"]
                                best_sqs = r["sqs"]
                                best_tag = r["tag"]

            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = Path(tmp_dir) / f"lcut_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, f"fq31b_lcut_{best_tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv} on n={n}!", flush=True)
                    return 2
                if w > 0:
                    cl_path = Path("/tmp/c31_3b_closure.jsonl")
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
                f"donors={len(donors)} cuts={len(all_cuts)} ok={ok_cnt}/{len(jobs)} "
                f"best_dL={dl_s} [{best_tag}] win={w} wins={total_wins} dt={time.time()-t_n:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 31 [31B] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
