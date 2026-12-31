#!/usr/bin/env python3
"""Cycle 30 Engine 2B: Exact k - 2m = const two-arm family-line stack stepper + fq quench.

Implements the exact two-arm stack step (m, k) <-> (m +- 1, k +- 2):
- Step DOWN: n -> n - 2m - 1 (remove 1 flush stack per arm + 1 upright column & row, shift by -1)
- Step UP:   n -> n + 2m + 3 (split each arm, clone 1 flush stack per arm + 1 upright column & row, shift by +1)
Then relaxes every valid candidate with Evan Daniel's MIT Rust `fq --finish` engine and certifies
with the verbatim official metric (`require_float64_roundtrip=True`).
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
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _norm_tilt_deg(a_rad: float) -> float:
    d = abs(math.degrees(a_rad)) % 90.0
    return min(d, 90.0 - d)


def _rot90_box(sqs: np.ndarray, L: float, r: int) -> np.ndarray:
    out = sqs.copy()
    for _ in range(r):
        x = out[:, 0].copy()
        y = out[:, 1].copy()
        out[:, 0] = L - y
        out[:, 1] = x
        out[:, 2] = out[:, 2] + 0.5 * math.pi
    return out


def _cluster_stacks(pts: np.ndarray, idx: np.ndarray, axis: str) -> list[dict]:
    """Cluster arm tilted squares into parallel flush stacks along `axis` ('x' for top arm, 'y' for right arm)."""
    if len(idx) < 6:
        return []
    # Find dominant tilt angle (signed in (-45, 45])
    angs = (pts[idx, 2] + 0.25 * math.pi) % (0.5 * math.pi) - 0.25 * math.pi
    med_a = float(np.median(angs))
    # Keep squares near dominant tilt
    keep = np.abs(angs - med_a) < math.radians(5.0)
    idx = idx[keep]
    if len(idx) < 6:
        return []
    # Project onto wall-parallel line accounting for stack slant
    # For a stack stacked along (-sin t, cos t), x + y * tan(t) is constant along the stack!
    t = float(np.median(angs[keep]))
    tan_t = math.tan(t)
    if axis == "x":
        # Top arm: normal runs from top wall down; stack coordinate along x
        coord = pts[idx, 0] + pts[idx, 1] * tan_t
    else:
        coord = pts[idx, 1] - pts[idx, 0] * tan_t

    order = np.argsort(coord)
    sorted_idx = idx[order]
    sorted_c = coord[order]

    # Split stacks wherever gap > 0.35 (pitch is 1/cos(t) >= 1.0)
    stacks: list[dict] = []
    cur = [int(sorted_idx[0])]
    cur_c = [float(sorted_c[0])]
    for i in range(1, len(sorted_idx)):
        if sorted_c[i] - sorted_c[i - 1] > 0.35:
            if len(cur) >= 3:
                stacks.append({
                    "idx": cur,
                    "c": len(cur),
                    "pos": float(np.mean(cur_c)),
                    "tan_t": tan_t,
                    "xs": pts[cur, 0],
                    "ys": pts[cur, 1],
                })
            cur = [int(sorted_idx[i])]
            cur_c = [float(sorted_c[i])]
        else:
            cur.append(int(sorted_idx[i]))
            cur_c.append(float(sorted_c[i]))
    if len(cur) >= 3:
        stacks.append({
            "idx": cur,
            "c": len(cur),
            "pos": float(np.mean(cur_c)),
            "tan_t": tan_t,
            "xs": pts[cur, 0],
            "ys": pts[cur, 1],
        })
    if len(stacks) < 4:
        return []
    # Filter to modal stack size c
    sizes = [st["c"] for st in stacks]
    c_mode = max(set(sizes), key=sizes.count)
    # Find longest contiguous run of modal-size stacks spaced ~1/cos(t)
    pitch_exp = 1.0 / max(0.5, math.cos(t))
    best_run: list[dict] = []
    cur_run: list[dict] = []
    for st in stacks:
        if st["c"] != c_mode:
            if len(cur_run) > len(best_run):
                best_run = cur_run
            cur_run = []
            continue
        if cur_run and abs((st["pos"] - cur_run[-1]["pos"]) - pitch_exp) > 0.25:
            if len(cur_run) > len(best_run):
                best_run = cur_run
            cur_run = [st]
        else:
            cur_run.append(st)
    if len(cur_run) > len(best_run):
        best_run = cur_run
    return best_run if len(best_run) >= 3 else []


def read_two_arm_layout(sqs_rad: list[tuple[float, float, float]]) -> dict | None:
    """Detect a clean two-arm layout (upright core in bottom-left, tilted arms on top & right walls)."""
    min_x, min_y, _, _, L = bounding_box_and_side(sqs_rad)
    m = int(math.floor(L + 1e-9))
    f = L - m
    if m < 10:
        return None
    base = np.array([(x - min_x, y - min_y, a) for x, y, a in sqs_rad], dtype=float)
    tilts = np.array([_norm_tilt_deg(a) for a in base[:, 2]])
    is_up = tilts < 2.5
    if int((~is_up).sum()) < 24 or int(is_up.sum()) < m * m // 4:
        return None

    # Try 4 rotations (and optional x-mirror) to put tilted arms along top (y high) and right (x high)
    for mirror in (False, True):
        pts0 = base.copy()
        if mirror:
            pts0[:, 0] = L - pts0[:, 0]
            pts0[:, 2] = -pts0[:, 2]
        for r in range(4):
            pts = _rot90_box(pts0, L, r)
            # Quick quadrant filter: upright centroid should be in bottom-left half
            if pts[is_up, 0].mean() > 0.55 * L or pts[is_up, 1].mean() > 0.55 * L:
                continue
            t_idx = np.where(~is_up)[0]
            top_mask = (pts[t_idx, 1] > 0.55 * L) & (pts[t_idx, 0] < pts[t_idx, 1] + 0.5)
            rgt_mask = (pts[t_idx, 0] > 0.55 * L) & (pts[t_idx, 0] >= pts[t_idx, 1] - 0.5)
            # Disjoint assignment near top-right junction by margin to top/right wall
            top_idx = t_idx[(L - pts[t_idx, 1]) < (L - pts[t_idx, 0])]
            rgt_idx = t_idx[(L - pts[t_idx, 1]) >= (L - pts[t_idx, 0])]
            # Filter away from junction corner
            top_run = _cluster_stacks(pts, top_idx[pts[top_idx, 0] < L - 3.5], "x")
            rgt_run = _cluster_stacks(pts, rgt_idx[pts[rgt_idx, 1] < L - 3.5], "y")
            if not top_run or not rgt_run:
                continue
            # Also confirm inner core is mostly upright
            c1 = top_run[0]["c"]
            c2 = rgt_run[0]["c"]
            a_core = m - c2 + 1
            b_core = m - c1 + 1
            if a_core < 6 or b_core < 6:
                continue
            return {
                "pts": pts,
                "is_up": is_up,
                "L": L,
                "m": m,
                "f": f,
                "c1": c1,
                "c2": c2,
                "top_run": top_run,
                "rgt_run": rgt_run,
            }
    return None


def _trim_to_count(pts: np.ndarray, target_n: int) -> np.ndarray | None:
    if len(pts) == target_n:
        return pts
    if len(pts) < target_n or len(pts) > target_n + 2:
        return None
    # Drop most-overlapping squares greedily
    work = pts.copy()
    while len(work) > target_n:
        # Pairwise center distance proxy (fast)
        diff = work[:, None, :2] - work[None, :, :2]
        d2 = (diff ** 2).sum(-1)
        np.fill_diagonal(d2, 99.0)
        worst = int(np.argmax((d2 < 0.95).sum(-1) * 10.0 - d2.min(-1)))
        work = np.delete(work, worst, axis=0)
    return work


def make_step_down_candidates(layout: dict, target_n: int, max_cands: int = 3) -> list[list[tuple[float, float, float]]]:
    pts: np.ndarray = layout["pts"]
    is_up: np.ndarray = layout["is_up"]
    top_run = layout["top_run"]
    rgt_run = layout["rgt_run"]
    L = layout["L"]
    cands = []
    # Pick up to 3 interior pairs (i_top, i_rgt)
    mid_t = len(top_run) // 2
    mid_r = len(rgt_run) // 2
    pairs = [(mid_t, mid_r)]
    if len(top_run) >= 5 and len(rgt_run) >= 5:
        pairs.append((mid_t - 1, mid_r + 1))
        pairs.append((mid_t + 1, mid_r - 1))

    for it, ir in pairs[:max_cands]:
        st_t = top_run[it]
        st_r = rgt_run[ir]
        x_cut = float(np.mean(st_t["xs"]))
        y_cut = float(np.mean(st_r["ys"]))
        rm = set(st_t["idx"]) | set(st_r["idx"])
        # Remove one upright column below st_t and one upright row left of st_r
        up_idx = np.where(is_up)[0]
        # Find nearest upright column x_col to x_cut (within 0.7)
        up_below = up_idx[pts[up_idx, 1] < st_t["ys"].min() - 0.1]
        if len(up_below) == 0:
            continue
        xs_u = pts[up_below, 0]
        col_x = float(xs_u[np.argmin(np.abs(xs_u - x_cut))])
        for i in up_below[np.abs(xs_u - col_x) < 0.45]:
            rm.add(int(i))

        up_left = up_idx[pts[up_idx, 0] < st_r["xs"].min() - 0.1]
        if len(up_left) == 0:
            continue
        ys_u = pts[up_left, 1]
        row_y = float(ys_u[np.argmin(np.abs(ys_u - y_cut))])
        for i in up_left[np.abs(ys_u - row_y) < 0.45]:
            rm.add(int(i))

        # Keep remaining and shift EVERYTHING beyond each slanted stack cut by (-1, -1)
        t_tan = st_t["tan_t"]
        r_tan = st_r["tan_t"]
        t_pos = st_t["pos"]
        r_pos = st_r["pos"]
        keep_idx = [i for i in range(len(pts)) if i not in rm]
        nxt = pts[keep_idx].copy()
        for k_i, orig_i in enumerate(keep_idx):
            ox, oy = pts[orig_i, 0], pts[orig_i, 1]
            is_top_arm = (not is_up[orig_i]) and (L - oy < L - ox)
            is_rgt_arm = (not is_up[orig_i]) and not is_top_arm
            if is_top_arm:
                nxt[k_i, 1] -= 1.0
                if ox + oy * t_tan > t_pos:
                    nxt[k_i, 0] -= 1.0
            elif is_rgt_arm:
                nxt[k_i, 0] -= 1.0
                if oy - ox * r_tan > r_pos:
                    nxt[k_i, 1] -= 1.0
            else:
                if ox > col_x + 0.45:
                    nxt[k_i, 0] -= 1.0
                if oy > row_y + 0.45:
                    nxt[k_i, 1] -= 1.0

        nxt_t = _trim_to_count(nxt, target_n)
        if nxt_t is not None:
            cands.append([(float(r[0]), float(r[1]), float(r[2])) for r in nxt_t])
    return cands


def make_step_up_candidates(layout: dict, target_n: int, max_cands: int = 3) -> list[list[tuple[float, float, float]]]:
    pts: np.ndarray = layout["pts"]
    is_up: np.ndarray = layout["is_up"]
    top_run = layout["top_run"]
    rgt_run = layout["rgt_run"]
    L = layout["L"]
    cands = []
    mid_t = len(top_run) // 2
    mid_r = len(rgt_run) // 2
    pairs = [(mid_t, mid_r)]
    if len(top_run) >= 5 and len(rgt_run) >= 5:
        pairs.append((mid_t - 1, mid_r + 1))
        pairs.append((mid_t + 1, mid_r - 1))

    for it, ir in pairs[:max_cands]:
        st_t = top_run[it]
        st_r = rgt_run[ir]
        x_cut = float(np.mean(st_t["xs"]))
        y_cut = float(np.mean(st_r["ys"]))
        # Determine pitch step along wall
        dx_p = float(top_run[min(it + 1, len(top_run) - 1)]["pos"] - top_run[max(it - 1, 0)]["pos"]) / max(1, min(it + 1, len(top_run) - 1) - max(it - 1, 0))
        dy_p = float(rgt_run[min(ir + 1, len(rgt_run) - 1)]["pos"] - rgt_run[max(ir - 1, 0)]["pos"]) / max(1, min(ir + 1, len(rgt_run) - 1) - max(ir - 1, 0))

        up_idx = np.where(is_up)[0]
        up_below = up_idx[pts[up_idx, 1] < st_t["ys"].min() - 0.1]
        up_left = up_idx[pts[up_idx, 0] < st_r["xs"].min() - 0.1]
        if len(up_below) == 0 or len(up_left) == 0:
            continue
        col_x = float(pts[up_below, 0][np.argmin(np.abs(pts[up_below, 0] - x_cut))])
        row_y = float(pts[up_left, 1][np.argmin(np.abs(pts[up_left, 1] - y_cut))])

        t_tan = st_t["tan_t"]
        r_tan = st_r["tan_t"]
        t_pos = st_t["pos"]
        r_pos = st_r["pos"]
        st_t_set = set(st_t["idx"])
        st_r_set = set(st_r["idx"])
        nxt = pts.copy()
        for i in range(len(pts)):
            ox, oy = pts[i, 0], pts[i, 1]
            is_top_arm = (not is_up[i]) and (L - oy < L - ox)
            is_rgt_arm = (not is_up[i]) and not is_top_arm
            if is_top_arm:
                nxt[i, 1] += 1.0
                if i not in st_t_set and ox + oy * t_tan > t_pos + 0.25:
                    nxt[i, 0] += dx_p
            elif is_rgt_arm:
                nxt[i, 0] += 1.0
                if i not in st_r_set and oy - ox * r_tan > r_pos + 0.25:
                    nxt[i, 1] += dy_p
            else:
                if ox > col_x + 0.45:
                    nxt[i, 0] += 1.0
                if oy > row_y + 0.45:
                    nxt[i, 1] += 1.0

        extras = []
        # Clone top-arm stack shifted by (+dx_p, +1.0)
        for i in st_t["idx"]:
            extras.append([pts[i, 0] + dx_p, pts[i, 1] + 1.0, pts[i, 2]])
        # Clone right-arm stack shifted by (+1.0, +dy_p)
        for i in st_r["idx"]:
            extras.append([pts[i, 0] + 1.0, pts[i, 1] + dy_p, pts[i, 2]])
        # Clone upright column (excluding intersection row, shifting y if above row_y)
        col_ids = up_below[np.abs(pts[up_below, 0] - col_x) < 0.45]
        for i in col_ids:
            if abs(pts[i, 1] - row_y) < 0.45:
                continue
            yy = pts[i, 1] + (1.0 if pts[i, 1] > row_y + 0.45 else 0.0)
            extras.append([pts[i, 0] + 1.0, yy, pts[i, 2]])
        # Clone upright row (excluding intersection col, shifting x if right of col_x)
        row_ids = up_left[np.abs(pts[up_left, 1] - row_y) < 0.45]
        for i in row_ids:
            if abs(pts[i, 0] - col_x) < 0.45:
                continue
            xx = pts[i, 0] + (1.0 if pts[i, 0] > col_x + 0.45 else 0.0)
            extras.append([xx, pts[i, 1] + 1.0, pts[i, 2]])
        # Add the 3 new upright intersection squares once
        extras.append([col_x, row_y + 1.0, 0.0])
        extras.append([col_x + 1.0, row_y, 0.0])
        extras.append([col_x + 1.0, row_y + 1.0, 0.0])

        merged = np.vstack([nxt, np.array(extras, dtype=float)])
        nxt_t = _trim_to_count(merged, target_n)
        if nxt_t is not None:
            cands.append([(float(r[0]), float(r[1]), float(r[2])) for r in nxt_t])
    return cands


def _fq_worker(args: tuple[list[tuple[float, float, float]], int, int, str, list[str], float, str, float]) -> dict:
    sqs, tgt_n, src_n, op, fq_args, timeout, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"fstep_{op}_{src_n}_{tgt_n}_{os.getpid()}", timeout=timeout)
    if res is None:
        return {"tgt": tgt_n, "src": src_n, "op": op, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"tgt": tgt_n, "src": src_n, "op": op, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--n-min", type=int, default=300)
    ap.add_argument("--n-max", type=int, default=1000)
    ap.add_argument("--f-margin", type=float, default=0.030)
    ap.add_argument("--only-donors", default="", help="Optional comma-separated donor ns")
    ap.add_argument("--with-soft", action="store_true")
    args = ap.parse_args()
    only_donors = {int(x.strip()) for x in args.only_donors.split(",") if x.strip()} if args.only_donors.strip() else None

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 30 [2B] FAMILY-LINE STACK STEPPER START | passes={args.passes} workers={args.workers} "
        f"range=[{args.n_min},{args.n_max}] start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="fq2b_") as tmp_dir:
        for p_idx in range(1, args.passes + 1):
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            readable = 0
            for src_n in range(args.n_min, args.n_max + 1):
                if only_donors is not None and src_n not in only_donors:
                    continue
                if str(src_n) not in entries:
                    continue
                src_l, src_sqs = load_store_packing(store_dir, src_n)
                layout = read_two_arm_layout(src_sqs)
                if layout is None:
                    continue
                readable += 1
                m = layout["m"]
                f_src = layout["f"]

                # DOWN: src_n -> src_n - 2m - 1
                tgt_dn = src_n - 2 * m - 1
                if args.n_min <= tgt_dn <= args.n_max and str(tgt_dn) in entries:
                    tgt_l = float(entries[str(tgt_dn)]["L_str"])
                    f_tgt = tgt_l - math.floor(tgt_l)
                    if f_src <= f_tgt + args.f_margin:
                        for c_sqs in make_step_down_candidates(layout, tgt_dn, max_cands=2):
                            jobs.append((c_sqs, tgt_dn, src_n, "down", ["--loosen", "1.005", "--finish", "--deadline", "25"], 55.0, tmp_dir, tgt_l))
                            jobs.append((c_sqs, tgt_dn, src_n, "down2", ["--loosen", "1.02", "--finish", "--deadline", "30"], 60.0, tmp_dir, tgt_l))
                            if args.with_soft:
                                jobs.append((c_sqs, tgt_dn, src_n, "down_soft", ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(31300 + src_n), "--finish", "--deadline", "30"], 65.0, tmp_dir, tgt_l))

                # UP: src_n -> src_n + 2m + 3
                tgt_up = src_n + 2 * m + 3
                if args.n_min <= tgt_up <= args.n_max and str(tgt_up) in entries:
                    tgt_l = float(entries[str(tgt_up)]["L_str"])
                    f_tgt = tgt_l - math.floor(tgt_l)
                    if f_src <= f_tgt + args.f_margin:
                        for c_sqs in make_step_up_candidates(layout, tgt_up, max_cands=2):
                            jobs.append((c_sqs, tgt_up, src_n, "up", ["--loosen", "1.005", "--finish", "--deadline", "25"], 55.0, tmp_dir, tgt_l))
                            jobs.append((c_sqs, tgt_up, src_n, "up2", ["--loosen", "1.02", "--finish", "--deadline", "30"], 60.0, tmp_dir, tgt_l))
                            if args.with_soft:
                                jobs.append((c_sqs, tgt_up, src_n, "up_soft", ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(31400 + src_n), "--finish", "--deadline", "30"], 65.0, tmp_dir, tgt_l))

            print(f"\n--- PASS {p_idx}/{args.passes} | two_arm_readable={readable} jobs={len(jobs)} ---", flush=True)
            if not jobs:
                break

            best_cand: dict[int, tuple[float, int, str, list]] = {}
            done = 0
            ok_cnt = 0
            best_dl = 1.0
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in jobs]):
                    r = fut.result()
                    done += 1
                    if r["ok"]:
                        ok_cnt += 1
                        if r["dl"] < best_dl:
                            best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["tgt"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["src"], r["op"], r["sqs"])
                    if done % 60 == 0 or done == len(jobs):
                        pct = 100.0 * done / len(jobs)
                        print(
                            f"STATUS {fmt_bar(done, len(jobs))} {pct:5.1f}% | P{p_idx} {done}/{len(jobs)} "
                            f"ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e} elapsed={time.time()-t0:.1f}s",
                            flush=True,
                        )

            jp = Path(tmp_dir) / f"fstep_p{p_idx}.jsonl"
            for tn, (l_out, sn, op, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"fq2b_fstep_{op}_from{sn}")
                print(f"  HIT n={tn:4d} from {sn:4d} [{op}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)

            pw = 0
            if jp.exists() and jp.stat().st_size > 0:
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                pw = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += pw
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv} detected during certification!", flush=True)
                    return 2
                if pw > 0:
                    cl_path = Path("/tmp/c30_2b_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        pw += int(cres.get("accepted", cres.get("improved", 0)))
                        total_wins += int(cres.get("accepted", cres.get("improved", 0)))
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            print(
                f"PASS {p_idx} DONE | wins={pw} total_wins={total_wins} invalid={total_invalid} "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )
            if pw == 0:
                break

    delta = cur_score - start_score
    print(
        f"\nCYCLE 30 [2B] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
