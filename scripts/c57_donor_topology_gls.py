#!/usr/bin/env python3
"""Cycle 57 (Wave 16): Donor-Topology Teleportation + `anneal gls` Basin-Snapping + `packer hhop`.

Targets the Top-12 remaining gap puzzles `[979, 914, 450, 538, 800, 909, 635, 970, 736, 539, 857, 792]`:
  - Stage 1 (4 Zero-Overlap Don Yin Donor Families per puzzle — NO destructive GPU noise):
      (1A) Upward `n_prev = (k-1)^2 + rem` + upright L-border (`2k-1` squares) on all 4 corners (LB, LT, RB, RT),
           pre-polished with `fq --soft-a0 0.14 --finish --deadline 25`. Keep top 2 distinct corners.
      (1B) Downward `n_next = (k+1)^2 + rem` tilted-side L-peel across all 4 corners (`x < 0.95` or `x > L-0.95`
           combined with `y < 0.95` or `y > L-0.95`; if `dn > 0` drop the `dn` most protruding boundary squares;
           skip if `dn < 0` or `dn > 3`). Pre-compress best 2 corners via `fq --soft-a0 0.14 --finish --deadline 30`.
      (1C) Direct `n+1 -> n` drop-1 (4 targeted drop sites: max-protruding wall, tilted-junction corner,
           tilted-arm endpoint, upright corner) -> `fq --soft-a0 0.14 --finish --deadline 25`. Keep top 2.
      (1D) Direct `n-1 -> n` Voronoi-void insert-1 (top 2 largest interior voids, scale box by 1.015,
           align angle to nearest neighbor) -> `fq --soft-a0 0.14 --finish --deadline 25`. Keep top 2.
  - Stage 2 (Deep `anneal gls` Basin-Snapping on ALL 4 Donor Families):
      Up to 6 distinct feasible donor seeds per puzzle (explicitly retaining seeds even when `L > cur_L` by
      `+0.001..+0.040` so Don Yin topologies are NOT pruned before `anneal gls`), each run through 4 `anneal gls`
      configs chained into `fq --soft-a0 0.14 --finish --deadline 30`.
  - Stage 3 (Untapped `packer hhop` on Top-9 monster puzzles):
      2 jobs/puzzle (1 from `cur_best`, 1 from tightest Stage-2 donor seed), followed by `fq --soft-a0 0.08`.
  - Stage 4 (Immediate Cascade & Multi-Round `c47_fresh_harvest.py` on any improved puzzles).

Strictly ingests improvements (`require_float64_roundtrip=True, invalid == 0`).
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
sys.path.insert(0, str(ROOT / "scripts"))
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c53_top26_neighbor_assault import arr_to_sqs, dominant_tilt_rad, find_best_voids  # type: ignore
from squares.fq_bridge import (  # type: ignore
    PACKER_BIN,
    bounding_box_and_side,
    cfg_to_packing,
    dilate_for_float64,
    load_store_packing,
    packing_to_cfg,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

DEFAULT_TARGETS = [979, 914, 450, 538, 800, 909, 635, 970, 736, 539, 857, 792]
TOP9_TARGETS = [979, 914, 450, 538, 800, 909, 635, 970, 736]
GLS_CONFIGS = [
    (1, 0, 0.006, 18000, 12),
    (2, 3, 0.008, 18000, 12),
    (2, 4, 0.012, 18000, 16),
    (2, 5, 0.010, 18000, 16),
]


def count_tilted(sqs: list[tuple[float, float, float]]) -> int:
    cnt = 0
    for _, _, a in sqs:
        d = math.degrees(a) % 90.0
        if min(d, 90.0 - d) >= 1.5:
            cnt += 1
    return cnt


def is_tilted(a: float) -> bool:
    d = math.degrees(a) % 90.0
    return min(d, 90.0 - d) >= 1.5


def normalize_sqs(sqs: list[tuple[float, float, float]]) -> tuple[float, list[tuple[float, float, float]]]:
    x0, y0, _, _, s = bounding_box_and_side(sqs)
    return s, [(x - x0, y - y0, a) for x, y, a in sqs]


def build_1a_lborder_seeds(n: int, store_dir: Path) -> list[tuple[str, list[tuple[float, float, float]]]]:
    k = int(math.isqrt(n))
    rem = n - k * k
    n_prev = (k - 1) * (k - 1) + rem
    if n_prev < 1 or not (store_dir / f"n_{n_prev:04d}.json").exists():
        return []
    _, prev_raw = load_store_packing(store_dir, n_prev)
    L_p, prev_sqs = normalize_sqs(prev_raw)
    border_count = n - n_prev  # 2k - 1
    if border_count <= 0:
        return []
    k_side = (border_count + 1) // 2  # k squares on horizontal strip, k-1 on vertical strip
    n_h = k_side
    n_v = border_count - n_h
    if n_h < 2 or n_v < 1:
        return []
    # Evenly spaced centers along [0.5, L_p + 0.5]
    out: list[tuple[str, list[tuple[float, float, float]]]] = []
    # Slight safety margin 1e-6 so border strip never grazes inner box
    eps = 1e-5
    span_h = L_p + 1.0 + eps
    for xside in ("L", "R"):
        for yside in ("B", "T"):
            dx = (1.0 + eps) if xside == "L" else 0.0
            dy = (1.0 + eps) if yside == "B" else 0.0
            inner = [(x + dx, y + dy, a) for x, y, a in prev_sqs]
            # Horizontal border along y = 0.5 (B) or y = L_p + 0.5 + eps (T), covering full width
            yh = 0.5 if yside == "B" else (L_p + 0.5 + eps)
            xs_h = np.linspace(0.5, span_h - 0.5, n_h)
            h_sqs = [(float(xv), yh, 0.0) for xv in xs_h]
            # Vertical border along x = 0.5 (L) or x = L_p + 0.5 + eps (R), covering inner [0, L_p]
            xv_pos = 0.5 if xside == "L" else (L_p + 0.5 + eps)
            y_lo = (1.0 + eps + 0.5) if yside == "B" else 0.5
            y_hi = (L_p + eps + 0.5) if yside == "B" else (L_p - 0.5)
            if n_v == 1:
                ys_v = [0.5 * (y_lo + y_hi)]
            else:
                ys_v = [float(yv) for yv in np.linspace(y_lo, y_hi, n_v)]
            v_sqs = [(xv_pos, yv, 0.0) for yv in ys_v]
            cand = inner + h_sqs + v_sqs
            assert len(cand) == n, f"1A len mismatch {len(cand)} != {n}"
            out.append((f"1A_{xside}{yside}_p{n_prev}", cand))
    return out


def build_1b_lpeel_seeds(n: int, store_dir: Path) -> list[tuple[str, float, list[tuple[float, float, float]]]]:
    k = int(math.isqrt(n))
    rem = n - k * k
    n_next = (k + 1) * (k + 1) + rem
    if n_next > 1000 or not (store_dir / f"n_{n_next:04d}.json").exists():
        return []
    _, next_raw = load_store_packing(store_dir, n_next)
    Lx, next_sqs = normalize_sqs(next_raw)
    cands: list[tuple[str, float, list[tuple[float, float, float]]]] = []
    for xside in ("L", "R"):
        for yside in ("B", "T"):
            rem_s = [
                s
                for s in next_sqs
                if not (
                    ((s[0] < 0.95) if xside == "L" else (s[0] > Lx - 0.95))
                    or ((s[1] < 0.95) if yside == "B" else (s[1] > Lx - 0.95))
                )
            ]
            dn = len(rem_s) - n
            if dn < 0 or dn > 3:
                continue
            if dn > 0:
                # Drop the dn most protruding boundary squares
                cx_box = 0.5 * Lx
                rem_s_norm_l, rem_s_n = normalize_sqs(rem_s)
                scored = []
                for idx, (x, y, a) in enumerate(rem_s_n):
                    he = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
                    prot = max(he - x, x + he - rem_s_norm_l, he - y, y + he - rem_s_norm_l)
                    # Also measure distance to nearest boundary wall
                    wall_d = min(x - he, rem_s_norm_l - (x + he), y - he, rem_s_norm_l - (y + he))
                    scored.append((wall_d, -prot, -math.hypot(x - cx_box, y - cx_box), idx))
                scored.sort()
                drop_set = {idx for _, _, _, idx in scored[:dn]}
                rem_s = [s for idx, s in enumerate(rem_s_n) if idx not in drop_set]
            if len(rem_s) != n:
                continue
            Lr, rem_n = normalize_sqs(rem_s)
            cands.append((f"1B_{xside}{yside}_x{n_next}", Lr, rem_n))
    cands.sort(key=lambda t: t[1])
    return cands[:2]


def build_1c_drop1_seeds(n: int, store_dir: Path) -> list[tuple[str, list[tuple[float, float, float]]]]:
    if n >= 1000 or not (store_dir / f"n_{n+1:04d}.json").exists():
        return []
    _, raw = load_store_packing(store_dir, n + 1)
    L, sqs = normalize_sqs(raw)
    if len(sqs) != n + 1:
        return []
    tilted_pts = [(x, y) for x, y, a in sqs if is_tilted(a)]
    upright_pts = [(x, y) for x, y, a in sqs if not is_tilted(a)]

    # 1. Max-protruding wall square
    def wall_score(i: int) -> float:
        x, y, a = sqs[i]
        he = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        return min(x - he, L - (x + he), y - he, L - (y + he))

    idx_wall = min(range(len(sqs)), key=wall_score)

    # 2. Tilted-junction corner square (tilted square closest to any upright square)
    idx_junct = None
    if tilted_pts and upright_pts:
        up_arr = np.array(upright_pts, dtype=np.float64)
        best_d = math.inf
        for i, (x, y, a) in enumerate(sqs):
            if is_tilted(a):
                d = float(np.min(np.sum((up_arr - np.array([x, y])) ** 2, axis=1)))
                if d < best_d:
                    best_d = d
                    idx_junct = i

    # 3. Tilted-arm endpoint square (tilted square furthest from tilted centroid)
    idx_end = None
    if tilted_pts:
        t_arr = np.array(tilted_pts, dtype=np.float64)
        tcx, tcy = float(np.mean(t_arr[:, 0])), float(np.mean(t_arr[:, 1]))
        best_d = -1.0
        for i, (x, y, a) in enumerate(sqs):
            if is_tilted(a):
                d = (x - tcx) ** 2 + (y - tcy) ** 2
                if d > best_d:
                    best_d = d
                    idx_end = i

    # 4. Upright corner square (upright square closest to a box corner)
    idx_ucorn = None
    best_cd = math.inf
    for i, (x, y, a) in enumerate(sqs):
        if not is_tilted(a):
            d = min(
                x * x + y * y,
                (L - x) ** 2 + y * y,
                x * x + (L - y) ** 2,
                (L - x) ** 2 + (L - y) ** 2,
            )
            if d < best_cd:
                best_cd = d
                idx_ucorn = i

    picked: list[tuple[str, int]] = []
    used: set[int] = set()
    for lbl, idx in (("wall", idx_wall), ("junct", idx_junct), ("tend", idx_end), ("ucorn", idx_ucorn)):
        if idx is not None and idx not in used:
            picked.append((lbl, idx))
            used.add(idx)
    # Pad up to 4 distinct sites using next closest wall squares
    if len(picked) < 4:
        for idx in sorted(range(len(sqs)), key=wall_score):
            if idx not in used:
                picked.append((f"w{idx}", idx))
                used.add(idx)
                if len(picked) >= 4:
                    break
    out: list[tuple[str, list[tuple[float, float, float]]]] = []
    for lbl, idx in picked:
        sub = [s for j, s in enumerate(sqs) if j != idx]
        out.append((f"1C_{lbl}", sub))
    return out


def build_1d_insert1_seeds(n: int, store_dir: Path) -> list[tuple[str, list[tuple[float, float, float]]]]:
    if n <= 1 or not (store_dir / f"n_{n-1:04d}.json").exists():
        return []
    _, raw = load_store_packing(store_dir, n - 1)
    L, sqs = normalize_sqs(raw)
    arr = np.array(sqs, dtype=np.float64)
    dom_ang = dominant_tilt_rad(arr)
    voids = find_best_voids(arr, L, dom_ang, grid_n=48, n_voids=2)
    scale = 1.015
    scaled = [(x * scale, y * scale, a) for x, y, a in sqs]
    s_arr = np.array(scaled, dtype=np.float64)
    out: list[tuple[str, list[tuple[float, float, float]]]] = []
    for vi, (vx, vy) in enumerate(voids):
        nx, ny = vx * scale, vy * scale
        d2 = np.sum((s_arr[:, :2] - np.array([nx, ny])) ** 2, axis=1)
        nn_idx = int(np.argmin(d2))
        ang = float(s_arr[nn_idx, 2])
        cand = scaled + [(nx, ny, ang)]
        out.append((f"1D_void{vi}", cand))
    return out


def _stage1_worker(job: tuple) -> dict:
    n, fam, tag, sqs, cur_l, deadline, seed_i, wd = job
    fq_args = [
        "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", str(deadline),
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c57s1_{n}_{tag}_{os.getpid()}", timeout=float(deadline) + 45.0)
    if res is None:
        return {"n": n, "fam": fam, "tag": tag, "ok": False, "l_out": None, "dl": None, "nt": 0, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    nt = count_tilted(out_sqs)
    return {"n": n, "fam": fam, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "nt": nt, "sqs": out_sqs}


def _stage2_worker(job: tuple) -> dict:
    n, donor_tag, ring, cm, shrink, ms, pm, sqs, cur_l, seed_i, wd = job
    tag = f"{donor_tag}|r{ring}c{cm}_s{shrink:.3f}"
    a_args = [
        "--ring", str(ring), "--cut-mode", str(cm), "--ms", str(ms),
        "--shrink", f"{shrink:.4f}", "--pair-moves", str(pm), "--seed", str(seed_i),
    ]
    fq_args = [
        "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i + 17), "--finish", "--deadline", "30",
    ]
    res = run_anneal_then_fq(
        sqs, "gls", a_args, fq_args, Path(wd),
        f"c57s2_{n}_r{ring}c{cm}_{seed_i}_{os.getpid()}",
        timeout_anneal=45.0, timeout_fq=65.0,
    )
    if res is None:
        return {"n": n, "donor_tag": donor_tag, "tag": tag, "ok": False, "l_out": None, "dl": None, "nt": 0, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "donor_tag": donor_tag, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "nt": count_tilted(out_sqs), "sqs": out_sqs}


def _stage3_hhop_worker(job: tuple) -> dict:
    n, src_tag, sqs, cur_l, iters, seed_i, wd = job
    wdir = Path(wd)
    inp = wdir / f"hhop_{n}_{seed_i}_{os.getpid()}.in"
    out = wdir / f"hhop_{n}_{seed_i}_{os.getpid()}.out"
    sqs_d = dilate_for_float64(sqs, margin=1e-6)
    packing_to_cfg(sqs_d, inp)
    lines = inp.read_text(encoding="utf-8").splitlines()
    n_s, s_s = lines[0].split()
    lines[0] = f"{n_s} {float(s_s) + 2e-6:.17g}"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [
        str(PACKER_BIN), "hhop",
        "--in", str(inp), "--out", str(out),
        "--seed", str(seed_i), "--iters", str(iters),
        "--soft", "0.35", "--gmax", "0.020",
        "--chains", "10", "--chainlen", "1.2", "--temp", "2e-4",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=150.0)
        inp.unlink(missing_ok=True)
        if not out.exists() or out.stat().st_size == 0:
            return {"n": n, "tag": src_tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "rc": r.returncode}
        _, h_sqs = cfg_to_packing(out)
        out.unlink(missing_ok=True)
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i + 31), "--finish", "--deadline", "25",
        ]
        res = run_fq_quench(h_sqs, fq_args, wdir, f"c57s3fq_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
        if res is None:
            return {"n": n, "tag": src_tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "rc": r.returncode}
        l_out, out_sqs = res
        dl = l_out - cur_l
        return {"n": n, "tag": src_tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None, "rc": r.returncode}
    except subprocess.TimeoutExpired:
        inp.unlink(missing_ok=True)
        # Try harvesting best partial output if hhop wrote one before timeout
        if out.exists() and out.stat().st_size > 0:
            try:
                _, h_sqs = cfg_to_packing(out)
                out.unlink(missing_ok=True)
                fq_args = [
                    "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
                    "--loosen", "1.008", "--mu-max", "1e4",
                    "--seed", str(seed_i + 31), "--finish", "--deadline", "25",
                ]
                res = run_fq_quench(h_sqs, fq_args, wdir, f"c57s3to_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
                if res is not None:
                    l_out, out_sqs = res
                    dl = l_out - cur_l
                    return {"n": n, "tag": src_tag + "_to", "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None, "rc": -1}
            except Exception:
                pass
        out.unlink(missing_ok=True)
        return {"n": n, "tag": src_tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "rc": -99}
    except Exception:
        inp.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        return {"n": n, "tag": src_tag, "ok": False, "l_out": None, "dl": None, "sqs": None, "rc": -2}


def ingest_best(
    store: BestStore,
    best_cand: dict[int, tuple[float, str, list]],
    workers: int,
    prefix: str,
    tmp_dir: Path,
) -> tuple[int, int, list[int]]:
    if not best_cand:
        return 0, 0, []
    jp = tmp_dir / f"{prefix}.jsonl"
    jp.unlink(missing_ok=True)
    for tn, (_, tag, sqs) in sorted(best_cand.items()):
        write_jsonl_candidate(jp, tn, sqs, f"{prefix}_{tag}")
    res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
    wins = int(res.get("accepted", res.get("improved", 0)))
    inv = int(res.get("invalid", 0))
    win_ns = sorted(int(x) for x in res.get("updated_ns", list(best_cand.keys()) if wins > 0 else []))
    return wins, inv, win_ns


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 57: Donor-Topology Teleportation + anneal gls + packer hhop")
    ap.add_argument("--ns", default=",".join(str(x) for x in DEFAULT_TARGETS))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--skip-hhop", action="store_true")
    ap.add_argument("--hhop-iters", type=int, default=200)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    start_score = float(load_manifest(store_dir)["total_score"])
    total_wins = 0
    all_improved: set[int] = set()
    t0 = time.time()

    print(
        f"CYCLE 57 [DONOR-TOPOLOGY + GLS + HHOP] START | targets({len(targets)})={targets} start_score={start_score:.10f}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c57_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # ---------------- STAGE 1: 4 Zero-Overlap Donor Families ----------------
        t1 = time.time()
        jobs_s1 = []
        cur_ls: dict[int, float] = {}
        for n in targets:
            cur_l, _ = load_store_packing(store_dir, n)
            cur_ls[n] = cur_l
            for tag, sqs in build_1a_lborder_seeds(n, store_dir):
                jobs_s1.append((n, "1A", tag, sqs, cur_l, 25, 57100 + n * 13 + len(jobs_s1), str(tmp_dir)))
            for tag, _, sqs in build_1b_lpeel_seeds(n, store_dir):
                jobs_s1.append((n, "1B", tag, sqs, cur_l, 30, 57200 + n * 13 + len(jobs_s1), str(tmp_dir)))
            for tag, sqs in build_1c_drop1_seeds(n, store_dir):
                jobs_s1.append((n, "1C", tag, sqs, cur_l, 25, 57300 + n * 13 + len(jobs_s1), str(tmp_dir)))
            for tag, sqs in build_1d_insert1_seeds(n, store_dir):
                jobs_s1.append((n, "1D", tag, sqs, cur_l, 25, 57400 + n * 13 + len(jobs_s1), str(tmp_dir)))

        print(f"  STAGE 1: dispatching {len(jobs_s1)} donor-family fq pre-polish jobs...", flush=True)
        s1_results: dict[int, list[dict]] = {n: [] for n in targets}
        s1_best_win: dict[int, tuple[float, str, list]] = {}
        s1_ok = 0
        fam_stats: dict[str, list[float]] = {"1A": [], "1B": [], "1C": [], "1D": []}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_stage1_worker, j) for j in jobs_s1]):
                r = fut.result()
                if r["ok"]:
                    s1_ok += 1
                    s1_results[r["n"]].append(r)
                    fam_stats[r["fam"]].append(r["dl"])
                    if r["dl"] < -1e-11:
                        tn = r["n"]
                        if tn not in s1_best_win or r["l_out"] < s1_best_win[tn][0]:
                            s1_best_win[tn] = (r["l_out"], r["tag"], r["sqs"])
                        print(f"  [STAGE 1 WIN] n={tn:4d} [{r['tag']}] dL={r['dl']:+.6e} tilt={r['nt']}", flush=True)

        w1, inv1, ns1 = ingest_best(store, s1_best_win, args.workers, "c57_s1", tmp_dir)
        total_wins += w1
        all_improved.update(ns1)
        if inv1 > 0:
            print(f"ABORT: Stage 1 strict certification invalid={inv1}", flush=True)
            return 2
        cur_score = float(load_manifest(store_dir)["total_score"])
        for fam in ("1A", "1B", "1C", "1D"):
            vals = fam_stats[fam]
            msg = f"ok={len(vals)} best={min(vals):+.6e}" if vals else "ok=0"
            print(f"    Stage 1 fam {fam}: {msg}", flush=True)
        print(f"  STAGE 1 DONE ({time.time()-t1:.1f}s) | ok={s1_ok}/{len(jobs_s1)} wins={w1} score={cur_score:.10f}", flush=True)

        # Select up to 6 distinct donor seeds per puzzle (best 1-2 from each family, keeping loose L < cur_L + 0.045)
        donor_pool: dict[int, list[dict]] = {}
        for n in targets:
            cur_l, _ = load_store_packing(store_dir, n)
            cur_ls[n] = cur_l
            rows = sorted(s1_results[n], key=lambda x: x["dl"])
            picked: list[dict] = []
            seen_keys: set[tuple[int, int]] = set()
            # First pass: best 1 from each family if within +0.060 (prefer +0.040)
            for fam in ("1A", "1B", "1C", "1D"):
                frows = [r for r in rows if r["fam"] == fam]
                for r in frows:
                    key = (int(round(r["l_out"] * 1e4)), r["nt"] // 10)
                    if key not in seen_keys and r["dl"] < 0.045:
                        picked.append(r)
                        seen_keys.add(key)
                        break
            # Second pass: fill up to 6 with tightest remaining distinct seeds (< +0.045, else < +0.100)
            for cap in (0.045, 0.120):
                if len(picked) >= 6:
                    break
                for r in rows:
                    if len(picked) >= 6:
                        break
                    key = (int(round(r["l_out"] * 1e4)), r["nt"] // 10)
                    if key not in seen_keys and r["dl"] < cap:
                        picked.append(r)
                        seen_keys.add(key)
            donor_pool[n] = picked
            desc = ", ".join(f"{r['tag']}(dL={r['dl']:+.4f},t={r['nt']})" for r in picked)
            print(f"    Pool n={n:4d} ({len(picked)}): {desc}", flush=True)

        # ---------------- STAGE 2: Deep `anneal gls` Basin-Snapping ----------------
        t2 = time.time()
        jobs_s2 = []
        for n in targets:
            cur_l = cur_ls[n]
            for pi, r in enumerate(donor_pool[n]):
                for ci, (ring, cm, shrink, ms, pm) in enumerate(GLS_CONFIGS):
                    seed_i = 575000 + n * 100 + pi * 17 + ci * 3
                    jobs_s2.append((n, r["tag"], ring, cm, shrink, ms, pm, r["sqs"], cur_l, seed_i, str(tmp_dir)))

        print(f"  STAGE 2: dispatching {len(jobs_s2)} donor -> anneal gls -> fq jobs...", flush=True)
        s2_ok = 0
        s2_best_per_n: dict[int, tuple[float, str]] = {}
        s2_best_per_fam: dict[str, tuple[float, int, str]] = {}
        s2_best_win: dict[int, tuple[float, str, list]] = {}
        s2_tightest_donor: dict[int, tuple[float, str, list]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            done_cnt = 0
            for fut in as_completed([ex.submit(_stage2_worker, j) for j in jobs_s2]):
                done_cnt += 1
                r = fut.result()
                if r["ok"]:
                    s2_ok += 1
                    tn = r["n"]
                    dl = r["dl"]
                    fam = r["donor_tag"].split("_")[0]
                    if tn not in s2_best_per_n or dl < s2_best_per_n[tn][0]:
                        s2_best_per_n[tn] = (dl, r["tag"])
                    if fam not in s2_best_per_fam or dl < s2_best_per_fam[fam][0]:
                        s2_best_per_fam[fam] = (dl, tn, r["tag"])
                    if tn not in s2_tightest_donor or r["l_out"] < s2_tightest_donor[tn][0]:
                        s2_tightest_donor[tn] = (r["l_out"], r["tag"], r["sqs"])
                    if dl < -1e-11:
                        if tn not in s2_best_win or r["l_out"] < s2_best_win[tn][0]:
                            s2_best_win[tn] = (r["l_out"], r["tag"], r["sqs"])
                        print(f"  [STAGE 2 WIN] n={tn:4d} [{r['tag']}] dL={dl:+.6e} tilt={r['nt']}", flush=True)
                if done_cnt % 48 == 0 or done_cnt == len(jobs_s2):
                    print(f"    Stage 2 progress: {done_cnt}/{len(jobs_s2)} ok={s2_ok} ({time.time()-t2:.1f}s)", flush=True)

        w2, inv2, ns2 = ingest_best(store, s2_best_win, args.workers, "c57_s2", tmp_dir)
        total_wins += w2
        all_improved.update(ns2)
        if inv2 > 0:
            print(f"ABORT: Stage 2 strict certification invalid={inv2}", flush=True)
            return 2
        cur_score = float(load_manifest(store_dir)["total_score"])
        for n in targets:
            if n in s2_best_per_n:
                bdl, btag = s2_best_per_n[n]
                print(f"    Stage 2 n={n:4d}: best dL={bdl:+.6e} [{btag}]", flush=True)
        for fam in ("1A", "1B", "1C", "1D"):
            if fam in s2_best_per_fam:
                bdl, bn, btag = s2_best_per_fam[fam]
                print(f"    Stage 2 fam {fam}: best dL={bdl:+.6e} n={bn} [{btag}]", flush=True)
        print(f"  STAGE 2 DONE ({time.time()-t2:.1f}s) | ok={s2_ok}/{len(jobs_s2)} wins={w2} score={cur_score:.10f}", flush=True)

        # ---------------- STAGE 3: Untapped `packer hhop` on Top-9 ----------------
        if not args.skip_hhop and (time.time() - t0) < 1380.0:
            t3 = time.time()
            jobs_s3 = []
            for n in [x for x in TOP9_TARGETS if x in targets]:
                cur_l, cur_sqs = load_store_packing(store_dir, n)
                jobs_s3.append((n, "cur_best", cur_sqs, cur_l, args.hhop_iters, 578000 + n * 7, str(tmp_dir)))
                if n in s2_tightest_donor:
                    _, dtag, dsqs = s2_tightest_donor[n]
                    jobs_s3.append((n, f"donor_{dtag[:14]}", dsqs, cur_l, args.hhop_iters, 579000 + n * 7, str(tmp_dir)))
            print(f"  STAGE 3: dispatching {len(jobs_s3)} packer hhop jobs (iters={args.hhop_iters})...", flush=True)
            s3_ok = 0
            s3_best_win: dict[int, tuple[float, str, list]] = {}
            s3_best_dl: float | None = None
            s3_best_tag = ""
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs_s3))) as ex:
                for fut in as_completed([ex.submit(_stage3_hhop_worker, j) for j in jobs_s3]):
                    r = fut.result()
                    if r["ok"]:
                        s3_ok += 1
                        if s3_best_dl is None or r["dl"] < s3_best_dl:
                            s3_best_dl = r["dl"]
                            s3_best_tag = f"n={r['n']}:{r['tag']}"
                        if r["sqs"] is not None:
                            tn = r["n"]
                            if tn not in s3_best_win or r["l_out"] < s3_best_win[tn][0]:
                                s3_best_win[tn] = (r["l_out"], r["tag"], r["sqs"])
                            print(f"  [STAGE 3 WIN] n={tn:4d} [{r['tag']}] dL={r['dl']:+.6e}", flush=True)
            w3, inv3, ns3 = ingest_best(store, s3_best_win, args.workers, "c57_s3", tmp_dir)
            total_wins += w3
            all_improved.update(ns3)
            if inv3 > 0:
                print(f"ABORT: Stage 3 strict certification invalid={inv3}", flush=True)
                return 2
            cur_score = float(load_manifest(store_dir)["total_score"])
            bstr = f"{s3_best_dl:+.6e} ({s3_best_tag})" if s3_best_dl is not None else "N/A"
            print(f"  STAGE 3 DONE ({time.time()-t3:.1f}s) | ok={s3_ok}/{len(jobs_s3)} best={bstr} wins={w3} score={cur_score:.10f}", flush=True)
        else:
            print(f"  STAGE 3 SKIPPED (skip={args.skip_hhop}, elapsed={time.time()-t0:.1f}s)", flush=True)

        # ---------------- STAGE 4: Post-Win Cascade ----------------
        if all_improved:
            print(f"  STAGE 4: running post_win_cascade on {sorted(all_improved)}...", flush=True)
            cw, cn = post_win_cascade(store, store_dir, sorted(all_improved), workers=args.workers, tmp_dir=tmp_dir)
            total_wins += cw
            all_improved.update(cn)
            cur_score = float(load_manifest(store_dir)["total_score"])
            print(f"  STAGE 4 cascade wins={cw} total_improved={sorted(all_improved)} score={cur_score:.10f}", flush=True)

    # Save improved ns for optional c47_fresh_harvest follow-up
    out_meta = ROOT / "scratch/c57_improved_ns.json"
    out_meta.write_text(json.dumps({"improved_ns": sorted(all_improved), "total_wins": total_wins}, indent=2), encoding="utf-8")
    end_score = float(load_manifest(store_dir)["total_score"])
    print(
        f"CYCLE 57 COMPLETE ({time.time()-t0:.1f}s) | wins={total_wins} improved={sorted(all_improved)} "
        f"delta={end_score - start_score:+.6e} score={end_score:.10f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
