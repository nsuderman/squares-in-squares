#!/usr/bin/env python3
"""Cycle 31 Engine 31A: Band-chirality flip surgery + MIT Rust `fq` engine.

Ported from Evan Daniel's MIT `bandflip.py` (`evand/square-packing`):
Finds tilted bands (>= 15 squares of matching signed tilt), picks one, clips its wall strip
against perpendicular bands so corner blocks stay intact, reflects the strip across its midline
(`along -> lo + hi - along, angle -> -angle`), and relaxes with `fq`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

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


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def find_bands(sqs_rad: list[tuple[float, float, float]], min_size: int = 15) -> list[np.ndarray]:
    sq = np.asarray(sqs_rad, dtype=float)
    a_deg = (np.degrees(sq[:, 2]) + 45.0) % 90.0 - 45.0
    t_idx = np.where(np.abs(a_deg) > 3.0)[0]
    if len(t_idx) < min_size:
        return []
    P = sq[t_idx, :2]
    A = a_deg[t_idx]
    adj = (
        (cdist(P, P) < 1.6)
        & (np.sign(A)[:, None] == np.sign(A)[None, :])
        & (np.abs(A[:, None] - A[None, :]) < 8.0)
    )
    nc, lab = connected_components(adj, directed=False)
    out = [t_idx[lab == j] for j in range(nc) if int((lab == j).sum()) >= min_size]
    out.sort(key=len, reverse=True)
    return out


def _wall_frame(L: float, w: int):
    if w == 0:  # right
        return (lambda x, y: (L - x, y)), (lambda d, t: (L - d, t))
    if w == 1:  # bottom
        return (lambda x, y: (y, x)), (lambda d, t: (t, d))
    if w == 2:  # left
        return (lambda x, y: (x, y)), (lambda d, t: (d, t))
    return (lambda x, y: (L - y, x)), (lambda d, t: (t, L - d))  # top


def flip_band(
    L: float,
    sqs_norm: list[tuple[float, float, float]],
    band_idx: np.ndarray,
    all_bands: list[np.ndarray],
    rng: random.Random,
) -> tuple[list[tuple[float, float, float]], int]:
    arr = np.asarray(sqs_norm, dtype=float)
    C = arr[band_idx, :2].mean(axis=0)
    w = int(np.argmin([L - C[0], C[1], C[0], L - C[1]]))
    fwd, inv = _wall_frame(L, w)
    DT = np.array([fwd(arr[i, 0], arr[i, 1]) for i in band_idx])
    D = float(DT[:, 0].max() + 0.5 + rng.uniform(0.0, 1.5))
    lo = float(DT[:, 1].min() - 0.5 - rng.uniform(0.0, 1.5))
    hi = float(DT[:, 1].max() + 0.5 + rng.uniform(0.0, 1.5))
    for J in all_bands:
        if J is band_idx:
            continue
        dt = np.array([fwd(arr[i, 0], arr[i, 1]) for i in J])
        if float(dt[:, 0].min()) < D:
            if float(dt[:, 1].mean()) < 0.5 * (lo + hi):
                lo = max(lo, float(dt[:, 1].max()) + 0.5)
            else:
                hi = min(hi, float(dt[:, 1].min()) - 0.5)
    lo = max(lo, 0.0)
    hi = min(hi, L)
    if hi <= lo + 0.5:
        return sqs_norm, 0

    out: list[tuple[float, float, float]] = []
    nflip = 0
    for x, y, a in sqs_norm:
        d, t = fwd(x, y)
        if d < D and lo <= t <= hi:
            x, y = inv(d, lo + hi - t)
            a = -a
            nflip += 1
        out.append((x, y, a))
    return out, nflip


def _worker(args: tuple[list[tuple[float, float, float]], int, int, int, str, list[str], float, str, float]) -> dict:
    sqs, n, bi, rep, sname, fq_args, timeout, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"bf_{n}_{bi}_{rep}_{os.getpid()}", timeout=timeout)
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": sname}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"b{bi}_{sname}",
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
    picked: list[int] = []
    for _, n in gaps:
        _, sqs = load_store_packing(store_dir, n)
        if find_bands(sqs, min_size=15):
            picked.append(n)
            if len(picked) >= top:
                break
    return picked


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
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
        f"CYCLE 31 [31A] BAND-CHIRALITY FLIP START | targets={len(targets)} reps={args.reps} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    scheds = [
        ("lo102", ["--loosen", "1.02", "--finish", "--deadline", "25"], 55.0),
        ("lo105", ["--loosen", "1.05", "--finish", "--deadline", "30"], 60.0),
        ("soft14", ["--soft-a0", "0.14", "--soft-steps", "20", "--soft-kick", "0.015", "--finish", "--deadline", "30"], 65.0),
    ]

    with tempfile.TemporaryDirectory(prefix="fq31a_") as tmp_dir:
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for n in batch:
                cur_l, sqs = load_store_packing(store_dir, n)
                min_x, min_y, _, _, L = bounding_box_and_side(sqs)
                sqs_norm = [(x - min_x, y - min_y, a) for x, y, a in sqs]
                B = find_bands(sqs_norm, min_size=15)
                if not B:
                    continue
                n_bands = min(2, len(B))
                per_band = max(1, args.reps // n_bands)
                rng = random.Random(31000 + n)
                for bi in range(n_bands):
                    for rep in range(per_band):
                        flipped, nf = flip_band(L, sqs_norm, B[bi], B, rng)
                        if nf < 5:
                            continue
                        sname, base_args, to_s = scheds[(bi * per_band + rep) % len(scheds)]
                        fq_args = list(base_args)
                        if sname == "soft14":
                            fq_args += ["--seed", str(31100 + n * 31 + bi * 13 + rep)]
                        jobs.append((flipped, n, bi, rep, sname, fq_args, to_s, tmp_dir, cur_l))

            best_cand: dict[int, tuple[float, str, list]] = {}
            ok_cnt = 0
            best_dl = 1.0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["dl"] is not None and r["dl"] < best_dl:
                            best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["tag"], r["sqs"])

            jp = Path(tmp_dir) / f"bf_{b_start}.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"fq31a_bandflip_{tag}")
                print(f"  CANDIDATE n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)

            bw = 0
            if jp.exists() and jp.stat().st_size > 0:
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi_inv = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi_inv
                if bi_inv > 0:
                    print(f"ABORT: invalid={bi_inv} detected!", flush=True)
                    return 2
                if bw > 0:
                    cl_path = Path("/tmp/c31_3a_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        cw = int(cres.get("accepted", cres.get("improved", 0)))
                        bw += cw
                        total_wins += cw
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            done = min(len(targets), b_start + len(batch))
            pct = 100.0 * done / max(1, len(targets))
            print(
                f"STATUS {fmt_bar(done, len(targets))} {pct:5.1f}% | {done}/{len(targets)} "
                f"ok={ok_cnt}/{len(jobs)} best_dL={best_dl:+.3e} batch_wins={bw} "
                f"wins={total_wins} invalid={total_invalid} elapsed={time.time()-t0:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 31 [31A] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
