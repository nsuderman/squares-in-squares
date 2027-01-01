#!/usr/bin/env python3
"""Cycle 39 Pillar 39B: KKT Force-Guided Cross-Size & Cross-Shell Rank #1 Transplantation.

Transfers genuinely superior crystal topologies from our ~740 exact Rank #1 (`TIE#1`)
and tighter neighbor packings into top gap puzzles using exact KKT dual contact loads:
  - Op B1: Load-Bearing Multi-Drop (`d = n + k -> n`, `k in 1..4`): deletes top-k loaded
    squares OR a spatially connected loaded arch cluster from `d`.
  - Op B2: Void-Peak Multi-Insert (`d = n - k -> n`, `k in 1..3`): inserts `k` squares at
    the largest well-separated interior void peaks (0° upright & local-median tilt).
  - Op B3: Universal Cross-Shell Rank #1 Cloning (`m - 1 -> m`): works on BOTH `2arm` and
    `NON-2ARM` donors! Adds an exact `2m - 1` upright outer L-border along the most-upright
    corner of `d`, then deletes high-KKT-force squares (if `n_g > n`) or inserts into void
    peaks (if `n_g < n`).
  - Immediate 2-Ring BFS-GLS follow-up on any transplant landing within `dL < +0.004`.

All accepted improvements are strictly certified with `require_float64_roundtrip=True`
and cascaded via Rust `closure`.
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
    load_store_packing,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0295280344
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def shift_to_box(sqs: list[tuple[float, float, float]]) -> tuple[np.ndarray, np.ndarray, float]:
    pts = np.asarray(sqs, dtype=np.float64)
    cs = np.abs(np.cos(pts[:, 2]))
    sn = np.abs(np.sin(pts[:, 2]))
    he = 0.5 * (cs + sn)
    min_x = float((pts[:, 0] - he).min())
    min_y = float((pts[:, 1] - he).min())
    max_x = float((pts[:, 0] + he).max())
    max_y = float((pts[:, 1] + he).max())
    L = max(max_x - min_x, max_y - min_y)
    xy = np.column_stack((pts[:, 0] - min_x, pts[:, 1] - min_y))
    return xy, pts[:, 2].copy(), L


def find_void_peaks(
    xy: np.ndarray, L: float, k: int, min_sep: float = 1.35, step: float = 0.25
) -> list[tuple[float, float]]:
    """Find top-k interior void peaks maximizing distance to existing square centers."""
    xs = np.arange(0.55, max(0.60, L - 0.55), step)
    ys = np.arange(0.55, max(0.60, L - 0.55), step)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts_g = np.column_stack((gx.ravel(), gy.ravel()))
    # Vectorized min squared distance to all square centers
    d2 = (pts_g[:, 0:1] - xy[None, :, 0]) ** 2 + (pts_g[:, 1:2] - xy[None, :, 1]) ** 2
    min_d = np.sqrt(d2.min(axis=1))
    order = np.argsort(-min_d)
    peaks: list[tuple[float, float]] = []
    ms2 = min_sep * min_sep
    for idx in order:
        px, py = float(pts_g[idx, 0]), float(pts_g[idx, 1])
        if all((px - qx) ** 2 + (py - qy) ** 2 >= ms2 for qx, qy in peaks):
            peaks.append((px, py))
            if len(peaks) >= k:
                break
    while len(peaks) < k:
        peaks.append((0.5 * L, 0.5 * L))
    return peaks


def median_nn_angle(xy: np.ndarray, ang: np.ndarray, px: float, py: float, m: int = 4) -> float:
    d2 = (xy[:, 0] - px) ** 2 + (xy[:, 1] - py) ** 2
    idx = np.argpartition(d2, min(m, len(d2) - 1))[:m]
    return float(np.median(ang[idx]))


def drop_indices_from_force_map(
    forces: list[float], xy: np.ndarray, k: int
) -> list[tuple[str, set[int]]]:
    f_arr = np.asarray(forces, dtype=np.float64)
    n = len(f_arr)
    k = min(k, max(1, n - 1))
    top_k = set(int(i) for i in np.argsort(-f_arr)[:k])
    out = [(f"topk{k}", top_k)]
    if k >= 2:
        i0 = int(np.argmax(f_arr))
        loaded = np.where(f_arr > 0.0)[0]
        if len(loaded) >= k:
            d2 = (xy[loaded, 0] - xy[i0, 0]) ** 2 + (xy[loaded, 1] - xy[i0, 1]) ** 2
            pick = loaded[np.argsort(d2)[:k]]
        else:
            d2 = (xy[:, 0] - xy[i0, 0]) ** 2 + (xy[:, 1] - xy[i0, 1]) ** 2
            pick = np.argsort(d2)[:k]
        out.append((f"arch{k}", set(int(i) for i in pick)))
    return out


def grow_l_border(
    sqs: list[tuple[float, float, float]], forces: list[float] | None, m_target: int
) -> tuple[list[tuple[float, float, float]], list[float] | None]:
    """Universal m-1 -> m L-border growth on the corner with the most upright wall squares."""
    xy, ang, L_d = shift_to_box(sqs)
    mod_a = np.mod(ang, 0.5 * math.pi)
    is_up = np.minimum(mod_a, 0.5 * math.pi - mod_a) < 0.04
    # Score 4 corners by upright square count within 1.5 of the two adjacent walls
    corners = [
        ("BL", int((is_up & ((xy[:, 0] < 1.5) | (xy[:, 1] < 1.5))).sum()), False, False),
        ("BR", int((is_up & ((xy[:, 0] > L_d - 1.5) | (xy[:, 1] < 1.5))).sum()), True, False),
        ("TL", int((is_up & ((xy[:, 0] < 1.5) | (xy[:, 1] > L_d - 1.5))).sum()), False, True),
        ("TR", int((is_up & ((xy[:, 0] > L_d - 1.5) | (xy[:, 1] > L_d - 1.5))).sum()), True, True),
    ]
    _, _, flip_x, flip_y = max(corners, key=lambda c: c[1])
    xs = (L_d - xy[:, 0]) if flip_x else xy[:, 0]
    ys = (L_d - xy[:, 1]) if flip_y else xy[:, 1]
    ans = ang.copy()
    if flip_x ^ flip_y:
        ans = -ans

    # Shift donor by (+1, +1) and fill exact 2*m_target - 1 upright outer strip squares
    grown: list[tuple[float, float, float]] = [(float(xs[i] + 1.0), float(ys[i] + 1.0), float(ans[i])) for i in range(len(xs))]
    new_forces: list[float] | None = list(forces) if forces is not None else None
    for i in range(m_target):
        grown.append((i + 0.5, 0.5, 0.0))
        if new_forces is not None:
            new_forces.append(0.0)
    for j in range(1, m_target):
        grown.append((0.5, j + 0.5, 0.0))
        if new_forces is not None:
            new_forces.append(0.0)
    return grown, new_forces


def select_gap_info(store_dir: Path) -> tuple[list[tuple[float, int, float, float]], dict[int, float]]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    gap_map: dict[int, float] = {}
    gaps: list[tuple[float, int, float, float]] = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cl = float(rec["L_str"])
        rl = float(ref[n - 1])
        ds = (cl - rl) / math.sqrt(n)
        gap_map[n] = ds
        if ds > 1e-10:
            gaps.append((ds, n, cl, rl))
    gaps.sort(reverse=True)
    return gaps, gap_map


def run_force_map(store_dir: Path, ns: list[int], tmp_dir: Path, workers: int) -> dict[int, dict]:
    if not ns:
        return {}
    out_json = tmp_dir / "c39_fmap.json"
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
    cmd = [
        RUST_BIN, "force-map", "--store", str(store_dir),
        "--ns", ",".join(str(x) for x in sorted(set(ns))),
        "--out-json", str(out_json), "--threads", str(workers),
    ]
    subprocess.run(cmd, env=env, cwd=str(ROOT), check=True)
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def _transplant_worker(args: tuple) -> dict:
    n, cur_l, tag, sqs, fq_args, work_dir_s = args
    wd = Path(work_dir_s)
    res = run_fq_quench(sqs, fq_args, wd, f"c39t_{n}_{os.getpid()}_{abs(hash(tag))%99999}", timeout=75.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    l_out, out_sqs = res
    return {"n": n, "ok": True, "l_out": l_out, "dl": l_out - cur_l, "sqs": out_sqs, "tag": tag}


def _gls_polish_worker(args: tuple) -> dict:
    n, cur_l, tag, sqs, seed, work_dir_s = args
    wd = Path(work_dir_s)
    a_args = [
        "--cut-mode", "3", "--shrink", "0.004", "--ms", "5000", "--ng", "32", "--nl", "16",
        "--ring", "2", "--relax", "20", "--strike-iters", "8", "--seed", str(seed),
    ]
    fq_args = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "25"]
    res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, wd, f"c39tg_{n}_{seed}_{os.getpid()}", timeout_anneal=40.0, timeout_fq=80.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": f"{tag}_gls2"}
    return {"n": n, "ok": True, "l_out": res[0], "dl": res[0] - cur_l, "sqs": res[1], "tag": f"{tag}_gls2_s{seed%100}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    all_gaps, gap_map = select_gap_info(store_dir)
    entries = load_manifest(store_dir).get("puzzles", {})
    targets = all_gaps[args.offset : args.offset + args.top]
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    t0 = time.time()

    # Group all store puzzles by shell m = floor(L)
    by_shell: dict[int, list[tuple[float, int, float]]] = {}
    for n in range(50, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cl = float(rec["L_str"])
        mm = int(math.floor(cl))
        by_shell.setdefault(mm, []).append((gap_map.get(n, 0.0), n, cl - mm))

    # Build candidate donor list for every target so we run ONE fast force-map call
    plan: list[tuple[int, float, float, list[tuple[str, int, int]]]] = []
    needed_donors: set[int] = set()
    for ds_n, n, cur_l, _ in targets:
        m = int(math.floor(cur_l))
        f_cur = cur_l - m
        ops: list[tuple[str, int, int]] = []
        # Op B1: d = n + k (k in 1..4)
        for k in (1, 2, 3, 4):
            d = n + k
            if d <= 1000 and (k <= 2 or gap_map.get(d, 9.0) < ds_n):
                ops.append(("drop", d, k))
                needed_donors.add(d)
        # Op B2: d = n - k (k in 1..3)
        for k in (1, 2, 3):
            d = n - k
            if d >= 50 and (k <= 2 or gap_map.get(d, 9.0) < ds_n):
                ops.append(("ins", d, k))
        # Op B3: Cross-shell m-1 -> m L-border cloning
        cs_cands = []
        for g_d, d, f_d in by_shell.get(m - 1, []):
            if abs(f_d - f_cur) <= 0.035:
                n_g = d + (2 * m - 1)
                if abs(n_g - n) <= 3:
                    cs_cands.append((g_d, abs(f_d - f_cur), abs(n_g - n), d, n_g))
        cs_cands.sort()
        for _, _, _, d, n_g in cs_cands[:3]:
            ops.append(("shell", d, n_g - n))
            needed_donors.add(d)
        plan.append((n, cur_l, ds_n, ops))

    print(
        f"CYCLE 39 [39B] KKT CROSS-SIZE TRANSPLANT START | offset={args.offset} targets={len(targets)} "
        f"donors_for_fmap={len(needed_donors)} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    total_wins = 0
    total_invalid = 0
    total_polished = 0
    with tempfile.TemporaryDirectory(prefix="c39tr_") as tmp_dir:
        td = Path(tmp_dir)
        fmap = run_force_map(store_dir, sorted(needed_donors), td, args.workers)
        print(f"Precomputed KKT force-map for {len(fmap)}/{len(needed_donors)} donors in {time.time()-t0:.1f}s", flush=True)

        # Cache donor packings lazily
        d_cache: dict[int, tuple[float, list[tuple[float, float, float]]]] = {}
        def get_donor(dn: int) -> tuple[float, list[tuple[float, float, float]]]:
            if dn not in d_cache:
                d_cache[dn] = load_store_packing(store_dir, dn)
            return d_cache[dn]

        for b_start in range(0, len(plan), args.batch_size):
            batch = plan[b_start : b_start + args.batch_size]
            jobs = []
            for n, cur_l, ds_n, ops in batch:
                m = int(math.floor(cur_l))
                for kind, d, k in ops:
                    _, d_sqs = get_donor(d)
                    xy, ang, L_d = shift_to_box(d_sqs)
                    if kind == "drop":
                        f_rec = fmap.get(d)
                        forces = f_rec["forces"] if (f_rec and len(f_rec.get("forces", [])) == len(d_sqs)) else [0.0] * len(d_sqs)
                        for rtag, rem_set in drop_indices_from_force_map(forces, xy, k):
                            new_sqs = [d_sqs[i] for i in range(len(d_sqs)) if i not in rem_set]
                            assert len(new_sqs) == n
                            tag = f"B1_d{d}_{rtag}"
                            jobs.append((n, cur_l, tag, new_sqs, ["--soft-a0", "0.18", "--soft-steps", "22", "--soft-kick", "0.015", "--seed", str(39100 + n + d), "--finish", "--deadline", "25"], tmp_dir))
                            if k == 1 and rtag == "topk1":
                                jobs.append((n, cur_l, f"{tag}_lo", new_sqs, ["--loosen", "1.005", "--finish", "--deadline", "25"], tmp_dir))
                    elif kind == "ins":
                        peaks = find_void_peaks(xy, L_d, k, min_sep=1.35)
                        base = [(float(xy[i, 0]), float(xy[i, 1]), float(ang[i])) for i in range(len(xy))]
                        cand0 = base + [(px, py, 0.0) for px, py in peaks]
                        cand1 = base + [(px, py, median_nn_angle(xy, ang, px, py)) for px, py in peaks]
                        assert len(cand0) == n and len(cand1) == n
                        jobs.append((n, cur_l, f"B2_d{d}_i{k}_u0", cand0, ["--soft-a0", "0.22", "--soft-steps", "24", "--soft-kick", "0.018", "--seed", str(39200 + n + d), "--finish", "--deadline", "25"], tmp_dir))
                        jobs.append((n, cur_l, f"B2_d{d}_i{k}_med", cand1, ["--soft-a0", "0.22", "--soft-steps", "24", "--soft-kick", "0.018", "--seed", str(39250 + n + d), "--finish", "--deadline", "25"], tmp_dir))
                    elif kind == "shell":
                        # k = n_g - n
                        f_rec = fmap.get(d)
                        forces = f_rec["forces"] if (f_rec and len(f_rec.get("forces", [])) == len(d_sqs)) else None
                        grown, g_forces = grow_l_border(d_sqs, forces, m)
                        if k > 0:
                            gf = g_forces if g_forces is not None else [0.0] * len(grown)
                            rem_set = set(int(i) for i in np.argsort(-np.asarray(gf))[:k])
                            cand = [grown[i] for i in range(len(grown)) if i not in rem_set]
                        elif k < 0:
                            gxy, gang, gL = shift_to_box(grown)
                            peaks = find_void_peaks(gxy, gL, -k, min_sep=1.35)
                            cand = grown + [(px, py, median_nn_angle(gxy, gang, px, py)) for px, py in peaks]
                        else:
                            cand = grown
                        if len(cand) != n:
                            continue
                        jobs.append((n, cur_l, f"B3_sh{d}_dk{k:+d}", cand, ["--soft-a0", "0.18", "--soft-steps", "22", "--soft-kick", "0.015", "--seed", str(39300 + n + d), "--finish", "--deadline", "25"], tmp_dir))

            ok_cnt = 0
            best_dl = math.inf
            best_tag = "none"
            best_by_n: dict[int, tuple[float, list[tuple[float, float, float]], str]] = {}
            polish_cands: list[tuple[int, float, float, str, list[tuple[float, float, float]]]] = []
            cur_l_map = {n: cl for n, cl, _, _ in batch}

            with ProcessPoolExecutor(max_workers=min(args.workers, max(1, len(jobs)))) as ex:
                for fut in as_completed([ex.submit(_transplant_worker, j) for j in jobs]):
                    r = fut.result()
                    if not r["ok"]:
                        continue
                    ok_cnt += 1
                    nn = r["n"]
                    if r["dl"] < best_dl:
                        best_dl = r["dl"]
                        best_tag = f"n={nn}:{r['tag']}"
                    if r["dl"] < 0.004:
                        polish_cands.append((nn, cur_l_map[nn], r["l_out"], r["tag"], r["sqs"]))
                    if r["dl"] < -1e-11:
                        prev = best_by_n.get(nn)
                        if prev is None or r["l_out"] < prev[0]:
                            best_by_n[nn] = (r["l_out"], r["sqs"], r["tag"])

            # Immediate 2-ring BFS-GLS follow-up on top tight transplant per n (dL < +0.004)
            top_pol: dict[int, tuple[float, float, str, list[tuple[float, float, float]]]] = {}
            for nn, cl, lo, tg, sq in polish_cands:
                prev = top_pol.get(nn)
                if prev is None or lo < prev[1]:
                    top_pol[nn] = (cl, lo, tg, sq)
            pjobs = []
            for nn, (cl, lo, tg, sq) in top_pol.items():
                pjobs.append((nn, cl, tg, sq, 39400 + nn * 3 + 0, tmp_dir))
                pjobs.append((nn, cl, tg, sq, 39400 + nn * 3 + 1, tmp_dir))
            total_polished += len(top_pol)
            if pjobs:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(pjobs))) as ex:
                    for fut in as_completed([ex.submit(_gls_polish_worker, j) for j in pjobs]):
                        pr = fut.result()
                        if pr["ok"] and pr["dl"] < -1e-11:
                            nn = pr["n"]
                            prev = best_by_n.get(nn)
                            if prev is None or pr["l_out"] < prev[0]:
                                best_by_n[nn] = (pr["l_out"], pr["sqs"], pr["tag"])
                            if pr["dl"] < best_dl:
                                best_dl = pr["dl"]
                                best_tag = f"n={nn}:{pr['tag']}"

            bw = 0
            if best_by_n:
                jp = td / f"c39b_b{b_start}.jsonl"
                if jp.exists():
                    jp.unlink()
                for nn, (_, sq, tg) in sorted(best_by_n.items()):
                    write_jsonl_candidate(jp, nn, sq, f"c39b_{tg}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv}!", flush=True)
                    return 2
                if bw > 0:
                    cl_path = Path("/tmp/c39b_closure.jsonl")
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

            done = min(b_start + len(batch), len(plan))
            dl_s = f"{best_dl:+.3e}" if math.isfinite(best_dl) else "n/a"
            print(
                f"STATUS {fmt_bar(done, len(plan))} {100*done/len(plan):5.1f}% | "
                f"{done:3d}/{len(plan)} ok={ok_cnt}/{len(jobs)} pol={len(top_pol)} "
                f"best_dL={dl_s} [{best_tag}] batch_wins={bw} wins={total_wins} "
                f"invalid={total_invalid} elapsed={time.time()-t0:.1f}s score={cur_score:.10f} "
                f"gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"CYCLE 39 [39B] DONE in {time.time()-t0:.1f}s | polished={total_polished} "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
