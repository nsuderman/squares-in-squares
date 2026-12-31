#!/usr/bin/env python3
"""Cycle 32 Pillar B: Exact two-arm modular end-zone library (`C + F1 + F2 + flush stacks`) & recombiner.

Cuts every readable two-arm layout in `solutions/best/` (`n = 260..1000`) along the slanted faces of
the first and last flush stacks into:
  - Corner `C` (top-right junction + everything past last top-run & right-run stacks)
  - Far-zone `F1` (top-left end before first top-run stack)
  - Far-zone `F2` (bottom-right end before first right-run stack)
Searches cross-donor triples `(C, F1, F2)` and integer stack counts `(s1, s2)` for every gap puzzle,
reconstructs world coordinates + upright core, and relaxes via `fq`.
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
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import fq_family_step as fs  # type: ignore
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0301836386
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _flush_tilt_and_pitch(c: int, f: float) -> tuple[float, float] | None:
    """Solve c*cos(t) + sin(t) = c - 1 + f for t in (atan(1/c), pi/2)."""
    target = c - 1 + f
    lo = math.atan2(1.0, c) + 1e-9
    hi = 0.5 * math.pi - 1e-9
    g_lo = c * math.cos(lo) + math.sin(lo) - target
    g_hi = c * math.cos(hi) + math.sin(hi) - target
    if g_lo < 0.0 or g_hi > 0.0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if c * math.cos(mid) + math.sin(mid) - target > 0.0:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    return t, 1.0 / math.cos(t)


def extract_module_library(store_dir: Path) -> tuple[list[dict], dict[int, list[dict]], dict[int, list[dict]]]:
    corners: list[dict] = []
    fars1: dict[int, list[dict]] = defaultdict(list)
    fars2: dict[int, list[dict]] = defaultdict(list)

    for src_n in range(260, 1001):
        jp = store_dir / f"n_{src_n:04d}.json"
        if not jp.exists():
            continue
        src_l, src_sqs = load_store_packing(store_dir, src_n)
        lay = fs.read_two_arm_layout(src_sqs)
        if lay is None:
            continue
        pts: np.ndarray = lay["pts"]
        is_up: np.ndarray = lay["is_up"]
        L: float = lay["L"]
        m: int = lay["m"]
        f: float = lay["f"]
        c1: int = lay["c1"]
        c2: int = lay["c2"]
        top_run = lay["top_run"]
        rgt_run = lay["rgt_run"]
        if len(top_run) < 3 or len(rgt_run) < 3:
            continue

        a_core = m - c2 + 1
        b_core = m - c1 + 1
        if a_core < 4 or b_core < 4:
            continue

        # Slanted cut coordinates along top arm (x + y*tan_t) and right arm (y - x*tan_r)
        t_tan = top_run[0]["tan_t"]
        r_tan = rgt_run[0]["tan_t"]
        p1_est = float(top_run[-1]["pos"] - top_run[0]["pos"]) / (len(top_run) - 1)
        p2_est = float(rgt_run[-1]["pos"] - rgt_run[0]["pos"]) / (len(rgt_run) - 1)
        if not (0.98 <= p1_est <= 1.65 and 0.98 <= p2_est <= 1.65):
            continue

        t_lo = top_run[0]["pos"] - 0.5 * p1_est
        t_hi = top_run[-1]["pos"] + 0.5 * p1_est
        r_lo = rgt_run[0]["pos"] - 0.5 * p2_est
        r_hi = rgt_run[-1]["pos"] + 0.5 * p2_est

        # Compute exact non-core assignment
        # Core uprights strictly sit inside [0, a_core] x [0, b_core]
        core_mask = is_up & (pts[:, 0] < a_core + 0.05) & (pts[:, 1] < b_core + 0.05)
        if abs(int(core_mask.sum()) - a_core * b_core) > 1:
            continue

        non_core = np.where(~core_mask)[0]
        # Partition non-core squares into F1 (top-left), R1 (top run), F2 (bottom-right), R2 (right run), C (top-right corner)
        f1_idx, r1_idx, f2_idx, r2_idx, c_idx = [], [], [], [], []
        for i in non_core:
            x, y = float(pts[i, 0]), float(pts[i, 1])
            tc = x + y * t_tan
            rc = y - x * r_tan
            in_top_strip = y >= b_core - 0.05 and x < a_core + 0.25
            in_rgt_strip = x >= a_core - 0.05 and y < b_core + 0.25
            if in_top_strip and tc < t_lo:
                f1_idx.append(int(i))
            elif in_top_strip and tc <= t_hi:
                r1_idx.append(int(i))
            elif in_rgt_strip and rc < r_lo:
                f2_idx.append(int(i))
            elif in_rgt_strip and rc <= r_hi:
                r2_idx.append(int(i))
            else:
                c_idx.append(int(i))

        s1 = len(top_run)
        s2 = len(rgt_run)
        if abs(len(r1_idx) - s1 * c1) > 1 or abs(len(r2_idx) - s2 * c2) > 1:
            continue
        if len(f1_idx) < 1 or len(f2_idx) < 1 or len(c_idx) < 4:
            continue

        # Store normalized relative coordinates:
        # F1: anchored at top-left (x from 0, y from L)
        # F2: anchored at bottom-right (x from L, y from 0)
        # C:  anchored at top-right (x from L, y from L)
        f1_sq = [(float(pts[i, 0]), float(L - pts[i, 1]), float(pts[i, 2])) for i in f1_idx]
        f2_sq = [(float(L - pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])) for i in f2_idx]
        c_sq = [(float(L - pts[i, 0]), float(L - pts[i, 1]), float(pts[i, 2])) for i in c_idx]

        # Midline lengths: L_f1 along top arm from left wall, L_f2 along right arm from bottom wall
        mid_top_y = L - 0.5 * (c1 - 1 + f)
        mid_rgt_x = L - 0.5 * (c2 - 1 + f)
        x_lo_mid = t_lo - mid_top_y * t_tan
        x_hi_mid = t_hi - mid_top_y * t_tan
        y_lo_mid = r_lo + mid_rgt_x * r_tan
        y_hi_mid = r_hi + mid_rgt_x * r_tan

        L_f1 = max(0.0, x_lo_mid)
        Y_c1 = max(0.0, L - x_hi_mid)
        L_f2 = max(0.0, y_lo_mid)
        X_c2 = max(0.0, L - y_hi_mid)
        if min(L_f1, Y_c1, L_f2, X_c2) < 0.0:
            continue

        # Store single canonical stack profile from first stack of each run (relative to its own midline pos)
        st1 = top_run[0]
        st1_sq = [
            (float(pts[i, 0] - (st1["pos"] - mid_top_y * t_tan)), float(L - pts[i, 1]), float(pts[i, 2]))
            for i in st1["idx"]
        ]
        st2 = rgt_run[0]
        st2_sq = [
            (float(L - pts[i, 0]), float(pts[i, 1] - (st2["pos"] + mid_rgt_x * r_tan)), float(pts[i, 2]))
            for i in st2["idx"]
        ]

        corners.append({
            "src": src_n, "c1": c1, "c2": c2, "f": f,
            "Y_c1": Y_c1, "X_c2": X_c2, "count": len(c_sq), "sq": c_sq,
        })
        fars1[c1].append({
            "src": src_n, "c": c1, "f": f, "L": L_f1, "p": p1_est,
            "count": len(f1_sq), "sq": f1_sq, "stack": st1_sq,
        })
        fars2[c2].append({
            "src": src_n, "c": c2, "f": f, "L": L_f2, "p": p2_est,
            "count": len(f2_sq), "sq": f2_sq, "stack": st2_sq,
        })
    return corners, fars1, fars2


def assemble_modular(
    m: int,
    f: float,
    C: dict,
    F1: dict,
    F2: dict,
    s1: int,
    s2: int,
    target_n: int,
) -> list[tuple[float, float, float]] | None:
    c1, c2 = C["c1"], C["c2"]
    L = m + f
    a_core = m - c2 + 1
    b_core = m - c1 + 1
    if a_core < 4 or b_core < 4:
        return None
    out: list[tuple[float, float, float]] = []
    # Upright bottom-left core
    for i in range(a_core):
        for j in range(b_core):
            out.append((i + 0.5, j + 0.5, 0.0))
    # F1 (top-left)
    for x, dy, a in F1["sq"]:
        out.append((x, L - dy, a))
    # s1 stacks along top arm between F1["L"] and L - C["Y_c1"]
    span1 = max(0.0, (L - C["Y_c1"]) - F1["L"])
    p1 = span1 / max(1, s1)
    for k in range(s1):
        xc = F1["L"] + (k + 0.5) * p1
        for dx, dy, a in F1["stack"]:
            out.append((xc + dx, L - dy, a))
    # F2 (bottom-right)
    for dx, y, a in F2["sq"]:
        out.append((L - dx, y, a))
    # s2 stacks along right arm between F2["L"] and L - C["X_c2"]
    span2 = max(0.0, (L - C["X_c2"]) - F2["L"])
    p2 = span2 / max(1, s2)
    for k in range(s2):
        yc = F2["L"] + (k + 0.5) * p2
        for dx, dy, a in F2["stack"]:
            out.append((L - dx, yc + dy, a))
    # Corner C (top-right)
    for dx, dy, a in C["sq"]:
        out.append((L - dx, L - dy, a))

    if len(out) < target_n or len(out) > target_n + 2:
        return None
    if len(out) > target_n:
        # Trim highest-overlap squares
        arr = np.array(out, dtype=float)
        while len(arr) > target_n:
            diff = arr[:, None, :2] - arr[None, :, :2]
            d2 = (diff ** 2).sum(-1)
            np.fill_diagonal(d2, 99.0)
            worst = int(np.argmax((d2 < 0.90).sum(-1) * 10.0 - d2.min(-1)))
            arr = np.delete(arr, worst, axis=0)
        out = [(float(r[0]), float(r[1]), float(r[2])) for r in arr]
    return out


def _fq_worker(args: tuple[list[tuple[float, float, float]], int, str, list[str], str, float]) -> dict:
    sqs, n, tag, fq_args, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"mod_{n}_{os.getpid()}_{abs(hash(tag))%99999}", timeout=65.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None, "tag": tag}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-per-n", type=int, default=4)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    t0 = time.time()
    corners, fars1, fars2 = extract_module_library(store_dir)
    n_f1 = sum(len(v) for v in fars1.values())
    n_f2 = sum(len(v) for v in fars2.values())
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])
    cur_score = start_score

    print(
        f"CYCLE 32 [B] MODULAR RECOMBINER | library: corners={len(corners)} F1={n_f1} F2={n_f2} "
        f"({time.time()-t0:.1f}s) | start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    targets = []
    for n in range(260, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        dl = cur_l - float(ref[n - 1])
        if dl > 1e-10:
            targets.append((dl / math.sqrt(n), n, cur_l))
    targets.sort(reverse=True)

    # Index corners by (c1, c2) sorted by f
    jobs = []
    covered_ns = 0
    for _, n, cur_l in targets:
        m = int(math.floor(cur_l))
        cur_f = cur_l - m
        cands = []
        seen_triples = set()
        for C in corners:
            if abs(C["f"] - cur_f) > 0.035:
                continue
            c1, c2 = C["c1"], C["c2"]
            tp1 = _flush_tilt_and_pitch(c1, cur_f)
            tp2 = _flush_tilt_and_pitch(c2, cur_f)
            if tp1 is None or tp2 is None:
                continue
            _, p1 = tp1
            _, p2 = tp2
            rest = (m - c1 + 1) * (m - c2 + 1)
            f1_list = [x for x in fars1.get(c1, []) if abs(x["f"] - cur_f) <= 0.035]
            f2_list = [x for x in fars2.get(c2, []) if abs(x["f"] - cur_f) <= 0.035]
            if not f1_list or not f2_list:
                continue
            # Sort far zones by lowest implied loss at cur_f
            f1_list.sort(key=lambda z: c1 / p1 * z["L"] - z["count"])
            f2_list.sort(key=lambda z: c2 / p2 * z["L"] - z["count"])
            for F1 in f1_list[:10]:
                s1_max = int(math.floor((cur_l + 0.015 - C["Y_c1"] - F1["L"]) / p1))
                if s1_max < 1:
                    continue
                for F2 in f2_list[:10]:
                    # Require at least one cross-donor piece
                    if C["src"] == F1["src"] == F2["src"]:
                        continue
                    s2_max = int(math.floor((cur_l + 0.015 - C["X_c2"] - F2["L"]) / p2))
                    if s2_max < 1:
                        continue
                    base_cnt = rest + C["count"] + F1["count"] + F2["count"]
                    # Check s1 in {s1_max-1, s1_max}, s2 in {s2_max-1, s2_max}
                    for s1 in (s1_max, max(1, s1_max - 1)):
                        for s2 in (s2_max, max(1, s2_max - 1)):
                            cnt = base_cnt + s1 * c1 + s2 * c2
                            if n <= cnt <= n + 2:
                                len1 = C["Y_c1"] + s1 * p1 + F1["L"]
                                len2 = C["X_c2"] + s2 * p2 + F2["L"]
                                pred_l = max(len1, len2)
                                if pred_l <= cur_l + 0.015:
                                    tkey = (C["src"], F1["src"], F2["src"], s1, s2)
                                    if tkey in seen_triples:
                                        continue
                                    seen_triples.add(tkey)
                                    cands.append((pred_l - cur_l, cnt - n, C, F1, F2, s1, s2))
        if not cands:
            continue
        cands.sort(key=lambda x: (x[0], x[1]))
        picked = 0
        for _, _, C, F1, F2, s1, s2 in cands:
            sqs = assemble_modular(m, cur_f, C, F1, F2, s1, s2, n)
            if sqs is None:
                continue
            tag = f"C{C['src']}_F{F1['src']}_F{F2['src']}"
            jobs.append((sqs, n, f"{tag}_lo15", ["--loosen", "1.015", "--finish", "--deadline", "25"], "", cur_l))
            jobs.append((sqs, n, f"{tag}_soft14", ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(32800 + n + picked), "--finish", "--deadline", "30"], "", cur_l))
            picked += 1
            if picked >= args.max_per_n:
                break
        if picked:
            covered_ns += 1

    print(f"  matched {covered_ns}/{len(targets)} gap puzzles -> {len(jobs)} fq jobs", flush=True)
    if not jobs:
        print(f"CYCLE 32 [B] DONE (0 candidates) in {time.time()-t0:.1f}s", flush=True)
        return 0

    total_wins = 0
    total_invalid = 0
    with tempfile.TemporaryDirectory(prefix="mod32_") as tmp_dir:
        jobs_d = [(a, b, c, d, tmp_dir, f) for (a, b, c, d, _, f) in jobs]
        best_cand: dict[int, tuple[float, str, list]] = {}
        ok_cnt = 0
        best_dl = 1.0
        done = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_fq_worker, j) for j in jobs_d]):
                r = fut.result()
                done += 1
                if r["ok"]:
                    ok_cnt += 1
                    if r["dl"] < best_dl:
                        best_dl = r["dl"]
                if r["sqs"] is not None:
                    tn = r["n"]
                    if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                        best_cand[tn] = (r["l_out"], r["tag"], r["sqs"])
                if done % 60 == 0 or done == len(jobs_d):
                    pct = 100.0 * done / len(jobs_d)
                    print(
                        f"STATUS {fmt_bar(done, len(jobs_d))} {pct:5.1f}% | {done}/{len(jobs_d)} "
                        f"ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e} elapsed={time.time()-t0:.1f}s",
                        flush=True,
                    )

        jp = Path(tmp_dir) / "mod_wins.jsonl"
        for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
            write_jsonl_candidate(jp, tn, sqs, f"c32_b_mod_{tag}")
            print(f"  HIT n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)

        if jp.exists() and jp.stat().st_size > 0:
            res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            total_wins += int(res.get("accepted", res.get("improved", 0)))
            total_invalid += int(res.get("invalid", 0))
            if total_invalid > 0:
                print(f"ABORT: invalid={total_invalid}!", flush=True)
                return 2
            if total_wins > 0:
                cl_path = Path("/tmp/c32_b_closure.jsonl")
                if cl_path.exists():
                    cl_path.unlink()
                env = os.environ.copy()
                env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                if cl_path.exists() and cl_path.stat().st_size > 0:
                    cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                    total_wins += int(cres.get("accepted", cres.get("improved", 0)))
                    total_invalid += int(cres.get("invalid", 0))
                    if total_invalid > 0:
                        return 2
            cur_score = float(load_manifest(store_dir)["total_score"])

    delta = cur_score - start_score
    print(
        f"\nCYCLE 32 [B] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
