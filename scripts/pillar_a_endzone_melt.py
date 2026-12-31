#!/usr/bin/env python3
"""Cycle 32 Pillar A1: Localized corner & arm far-end rounded-square melting (`anneal sched` -> `fq`)."""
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
    run_anneal_then_fq,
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


def find_endzone_hotspots(sqs_rad: list[tuple[float, float, float]]) -> list[tuple[str, float, float]]:
    """Find up to 4 distinct end-zone/junction hotspots `(name, cx, cy)` in normalized [0, L]^2."""
    min_x, min_y, _, _, L = bounding_box_and_side(sqs_rad)
    arr = np.array([(x - min_x, y - min_y, a) for x, y, a in sqs_rad], dtype=float)
    tilts = np.abs((np.degrees(arr[:, 2]) + 45.0) % 90.0 - 45.0)
    t_mask = tilts >= 2.5
    t_pts = arr[t_mask, :2] if int(t_mask.sum()) >= 4 else arr[:, :2]
    t_ang = tilts[t_mask] if int(t_mask.sum()) >= 4 else tilts

    # Rank 4 box corners by local tilted-square density within radius 7.0
    corners = [
        ("cBL", 2.5, 2.5, 0.0, 0.0),
        ("cBR", max(2.5, L - 2.5), 2.5, L, 0.0),
        ("cTL", 2.5, max(2.5, L - 2.5), 0.0, L),
        ("cTR", max(2.5, L - 2.5), max(2.5, L - 2.5), L, L),
    ]
    scored_corners = []
    for name, cx, cy, kx, ky in corners:
        cnt = int((np.hypot(t_pts[:, 0] - kx, t_pts[:, 1] - ky) < 7.5).sum())
        scored_corners.append((cnt, name, cx, cy))
    scored_corners.sort(reverse=True)
    hotspots = [(name, cx, cy) for _, name, cx, cy in scored_corners[:3]]

    # 4th hotspot: tilted square with highest local angle variance (junction/kink)
    if len(t_pts) >= 6:
        best_var = -1.0
        best_xy = (0.5 * L, 0.5 * L)
        step = max(1, len(t_pts) // 80)
        for i in range(0, len(t_pts), step):
            d = np.hypot(t_pts[:, 0] - t_pts[i, 0], t_pts[:, 1] - t_pts[i, 1])
            nbr = t_ang[d < 4.5]
            if len(nbr) >= 4:
                v = float(np.var(nbr))
                if v > best_var:
                    best_var = v
                    best_xy = (float(t_pts[i, 0]), float(t_pts[i, 1]))
        hotspots.append(("kink", best_xy[0], best_xy[1]))
    else:
        hotspots.append(("mid", 0.5 * L, 0.5 * L))
    return hotspots


def _worker(args: tuple[str, int, str, float, float, float, int, int, str, list[str], str, float]) -> dict:
    store_dir_s, n, hname, cx, cy, rad, curve_id, seed, fq_name, fq_args, work_dir_s, cur_l = args
    _, sqs = load_store_packing(Path(store_dir_s), n)
    if curve_id == 0:
        a_args = [
            "--cx", f"{cx:.3f}", "--cy", f"{cy:.3f}", "--rad", f"{rad:.2f}",
            "--r", "0:0,0.2:0.32,0.5:0.32,0.85:0,1:0",
            "--bp", "0:400,0.2:25,0.5:25,0.85:1500,1:4000",
            "--sweeps", "5000", "--lag-tol", "0.002", "--seed", str(seed),
        ]
    else:
        a_args = [
            "--cx", f"{cx:.3f}", "--cy", f"{cy:.3f}", "--rad", f"{rad:.2f}",
            "--r", "0:0,0.2:0.40,0.55:0.40,0.88:0,1:0",
            "--bp", "0:400,0.2:12,0.55:12,0.88:1800,1:4500",
            "--sweeps", "5500", "--lag-tol", "0.002", "--seed", str(seed),
        ]
    tag = f"ezm_{n}_{hname}_r{rad:.1f}_c{curve_id}_{os.getpid()}"
    res = run_anneal_then_fq(sqs, "sched", a_args, fq_args, Path(work_dir_s), tag, timeout_anneal=65.0, timeout_fq=65.0)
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
        "tag": f"{hname}_R{rad:.1f}_c{curve_id}_{fq_name}",
    }


def select_targets(store_dir: Path, top: int) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    gaps = []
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
    ap.add_argument("--top", type=int, default=40)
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
        f"CYCLE 32 [A1] END-ZONE MELT START | targets={len(targets)} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    radii = (5.5, 7.5, 9.5)
    with tempfile.TemporaryDirectory(prefix="ezm32_") as tmp_dir:
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for n in batch:
                cur_l, sqs = load_store_packing(store_dir, n)
                hs = find_endzone_hotspots(sqs)
                for hi, (hname, cx, cy) in enumerate(hs):
                    for ri, rad in enumerate(radii):
                        j_idx = hi * 3 + ri
                        curve_id = j_idx % 2
                        seed = 32100 + n * 37 + j_idx
                        if j_idx % 2 == 0:
                            fq_name = "soft14"
                            fq_args = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(seed + 7), "--finish", "--deadline", "30"]
                        else:
                            fq_name = "lo1015"
                            fq_args = ["--loosen", "1.015", "--finish", "--deadline", "25"]
                        jobs.append((str(store_dir), n, hname, cx, cy, rad, curve_id, seed, fq_name, fq_args, tmp_dir, cur_l))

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

            jp = Path(tmp_dir) / f"a1_{b_start}.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c32_a1_ezm_{tag}")
                print(f"  CANDIDATE n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)

            bw = 0
            if jp.exists() and jp.stat().st_size > 0:
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi_inv = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi_inv
                if bi_inv > 0:
                    print(f"ABORT: invalid={bi_inv}!", flush=True)
                    return 2
                if bw > 0:
                    cl_path = Path("/tmp/c32_a1_closure.jsonl")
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
        f"\nCYCLE 32 [A1] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
