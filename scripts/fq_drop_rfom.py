#!/usr/bin/env python3
"""Cycle 30 Engine 2D: `fq`-powered plateau drop (n+1 -> n tilted/corner/seam deletions + deep follow-up)."""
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import bounding_box_and_side, load_store_packing, run_fq_quench, write_jsonl_candidate  # type: ignore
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


def select_plateau_targets(store_dir: Path, top: int = 25) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    ranked: list[tuple[int, float, int]] = []
    for n in range(1, 1000):
        rec = entries.get(str(n))
        rec_next = entries.get(str(n + 1))
        if not rec or not rec_next:
            continue
        cur_l = float(rec["L_str"])
        nxt_l = float(rec_next["L_str"])
        ref_l = float(ref[n - 1])
        dscore = (cur_l - ref_l) / math.sqrt(n)
        if dscore <= 1e-10:
            continue
        is_plateau = 1 if (nxt_l - cur_l) < 0.025 else 0
        ranked.append((is_plateau, dscore, n))
    ranked.sort(reverse=True)
    return [n for _, _, n in ranked[:top]]


def select_deletion_indices(sqs: list[tuple[float, float, float]], max_drops: int = 32) -> list[int]:
    min_x, min_y, max_x, max_y, L = bounding_box_and_side(sqs)
    tilted: list[tuple[float, int]] = []
    upright_edge: list[tuple[float, int]] = []
    for i, (x, y, a) in enumerate(sqs):
        nx = x - min_x
        ny = y - min_y
        deg = abs(math.degrees(a)) % 90.0
        tilt = min(deg, 90.0 - deg)
        # Distance to nearest corner (lower = higher priority)
        d_corner = min(
            math.hypot(nx, ny),
            math.hypot(L - nx, ny),
            math.hypot(nx, L - ny),
            math.hypot(L - nx, L - ny),
        )
        d_wall = min(nx, L - nx, ny, L - ny)
        if tilt >= 2.0:
            # Mix corner proximity & edge/seam accessibility
            tilted.append((0.6 * d_corner + 0.4 * d_wall, i))
        else:
            upright_edge.append((d_corner, i))

    tilted.sort()
    upright_edge.sort()
    picks: list[int] = []
    # Spread across top tilted corner/seam candidates + a few opposite corners
    for _, idx in tilted[: max_drops - 4]:
        picks.append(idx)
    if len(tilted) > max_drops - 4:
        # Add 2 interior/mid-band tilted squares for diversity
        mid = len(tilted) // 2
        for off in (0, len(tilted) // 4):
            idx = tilted[min(len(tilted) - 1, mid + off)][1]
            if idx not in picks:
                picks.append(idx)
    for _, idx in upright_edge:
        if len(picks) >= max_drops:
            break
        if idx not in picks:
            picks.append(idx)
    return picks[:max_drops]


def _drop_worker(args: tuple[str, int, int, list[str], float, str, str]) -> dict:
    store_dir_s, n_parent, drop_idx, fq_args, timeout, work_dir_s, tag_prefix = args
    _, sqs = load_store_packing(Path(store_dir_s), n_parent)
    sub = [s for i, s in enumerate(sqs) if i != drop_idx]
    res = run_fq_quench(sub, fq_args, Path(work_dir_s), f"{tag_prefix}_{n_parent}_{drop_idx}_{os.getpid()}", timeout=timeout)
    if res is None:
        return {"idx": drop_idx, "ok": False, "l_out": None, "sqs": None}
    return {"idx": drop_idx, "ok": True, "l_out": res[0], "sqs": res[1]}


def _deep_worker(args: tuple[list[tuple[float, float, float]], int, int, str, list[str], float, str]) -> dict:
    sqs, n, drop_idx, sname, fq_args, timeout, work_dir_s = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"fq2d_deep_{n}_{drop_idx}_{sname}_{os.getpid()}", timeout=timeout)
    if res is None:
        return {"idx": drop_idx, "sched": sname, "ok": False, "l_out": None, "sqs": None}
    return {"idx": drop_idx, "sched": sname, "ok": True, "l_out": res[0], "sqs": res[1]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--drops", type=int, default=32)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    targets = select_plateau_targets(store_dir, top=args.top)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()
    store = BestStore(store_dir)

    print(
        f"CYCLE 30 [2D] FQ PLATEAU DROP START | targets={len(targets)} drops={args.drops} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="fq2d_") as tmp_dir:
        for t_idx, n in enumerate(targets, 1):
            t_n = time.time()
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            cur_l = float(entries[str(n)]["L_str"])
            nxt_l, nxt_sqs = load_store_packing(store_dir, n + 1)
            drop_idxs = select_deletion_indices(nxt_sqs, max_drops=args.drops)

            jobs = [
                (str(store_dir), n + 1, di, ["--loosen", "1.01", "--finish", "--deadline", "20"], 45.0, tmp_dir, "fq2d")
                for di in drop_idxs
            ]
            results: list[tuple[float, int, list]] = []
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_drop_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        results.append((r["l_out"], r["idx"], r["sqs"]))
            results.sort(key=lambda x: x[0])

            best_l = results[0][0] if results else math.inf
            best_sqs = results[0][2] if results else None
            best_tag = f"fq2d_drop_{n+1}_i{results[0][1]}" if results else "none"

            # Deep follow-up on top 3 within cur_l + 0.004
            near = [x for x in results[:3] if x[0] <= cur_l + 0.004]
            if near:
                djobs = []
                for l_init, di, sqs_init in near:
                    djobs.append((sqs_init, n, di, "loosen103_k005", ["--loosen", "1.03", "--kick", "0.005", "--seed", str(3400 + n + di), "--finish", "--deadline", "60"], 95.0, tmp_dir))
                    djobs.append((sqs_init, n, di, "round_r08", ["--round-r0", "0.08", "--round-steps", "16", "--round-compress", "--seed", str(3500 + n + di), "--finish", "--deadline", "60"], 95.0, tmp_dir))
                with ProcessPoolExecutor(max_workers=min(args.workers, len(djobs))) as ex:
                    for fut in as_completed([ex.submit(_deep_worker, j) for j in djobs]):
                        r = fut.result()
                        if r["ok"] and r["l_out"] < best_l:
                            best_l = r["l_out"]
                            best_sqs = r["sqs"]
                            best_tag = f"fq2d_deep_{n+1}_i{r['idx']}_{r['sched']}"

            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = Path(tmp_dir) / f"win_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, best_tag)
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                cur_score = float(load_manifest(store_dir)["total_score"])
                if inv > 0:
                    print(f"ABORT: invalid={inv} on n={n}!", flush=True)
                    return 2

            dl_s = f"{best_l - cur_l:+.6f}" if math.isfinite(best_l) else "n/a"
            pct = 100.0 * t_idx / max(1, len(targets))
            print(
                f"STATUS {fmt_bar(t_idx, len(targets))} {pct:5.1f}% | {t_idx}/{len(targets)} n={n:4d} "
                f"(gap_nxt={nxt_l - cur_l:.4f}) ok={len(results)}/{len(drop_idxs)} near={len(near)} "
                f"best_dL={dl_s} [{best_tag}] win={w} wins={total_wins} dt={time.time()-t_n:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 30 [2D] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
