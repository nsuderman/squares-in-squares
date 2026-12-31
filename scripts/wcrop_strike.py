#!/usr/bin/env python3
"""Dedicated Window-Crop Wall-Squeeze + Direct HiGHS IPM-SLP Strike.

Zero `mh_*` starvation: 100% of both Path A (direct raw -> HiGHS IPM-SLP)
and Path B (GPU multi-hop melt -> HiGHS IPM-SLP) compute goes to tight
corner & sliding-window crops of on-board donors.

GPU safety rule: strictly pins CUDA_VISIBLE_DEVICES=0 (RTX 5060 Ti).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from squares.store import BestStore, DEFAULT_STORE_DIR
from gpu_top50_campaign import (
    GPU_BIN,
    RUST_BIN,
    SCRATCH,
    TOP50_SCORE,
    _fmt_dur,
    _gpu_env,
    _insert_voids,
    format_progress_bar,
    load_donor_bank,
    load_gap_table,
    run_gpu_batch,
)


def _clamp_box(xs: np.ndarray, ys: np.ndarray, ts: np.ndarray, L_box: float) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * L_box
    rs = 0.5 * (np.abs(np.cos(ts)) + np.abs(np.sin(ts)))
    xc = np.clip(xs, -half + rs, half - rs)
    yc = np.clip(ys, -half + rs, half - rs)
    return xc, yc


def find_top_crops(
    donor_bank: list[tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n: int,
    L_cur: float,
    L_board: float,
    max_windows: int = 32,
) -> list[tuple[float, float, int, int, float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return top tight corner & half-step sliding windows for target n."""
    L_lb = math.sqrt(n) - 0.02
    L_ub = L_cur - 0.0004
    cands = []
    for dn, L_d, xs, ys, ts, rs in donor_bank:
        if dn <= n:
            continue
        for dk in range(1, 11):
            L_new = L_d - dk
            if L_new < L_lb or L_new > L_ub:
                continue
            win_list = [
                (0.0, 0.0),
                (float(dk), 0.0),
                (0.0, float(dk)),
                (float(dk), float(dk)),
                (0.5 * dk, 0.0),
                (0.5 * dk, float(dk)),
                (0.0, 0.5 * dk),
                (float(dk), 0.5 * dk),
                (0.5 * dk, 0.5 * dk),
            ]
            per_dk = []
            for x0, y0 in win_list:
                intr = np.maximum.reduce([
                    x0 - (xs - rs),
                    (xs + rs) - (x0 + L_new),
                    y0 - (ys - rs),
                    (ys + rs) - (y0 + L_new),
                ])
                nth = float(np.partition(intr, n - 1)[n - 1])
                if nth < 0.45:
                    prio = nth + 0.35 * max(0.0, L_new - L_board)
                    per_dk.append((prio, nth, L_new, dn, dk, x0, y0, xs, ys, ts, intr))
            per_dk.sort(key=lambda z: z[0])
            cands.extend(per_dk[:2])
    cands.sort(key=lambda z: z[0])
    out = []
    for _, nth, L_new, dn, dk, x0, y0, xs, ys, ts, intr in cands[:max_windows]:
        idx = np.argpartition(intr, n)[:n]
        cx = x0 + 0.5 * L_new
        cy = y0 + 0.5 * L_new
        out.append((nth, L_new, dn, dk, cx, cy, xs[idx] - cx, ys[idx] - cy, ts[idx].copy(), intr[idx].copy()))
    return out


def _to_jsonl_rec(n: int, L_est: float, source: str, xs: np.ndarray, ys: np.ndarray, ts: np.ndarray) -> dict[str, Any]:
    return {
        "n": n,
        "L_est": float(L_est),
        "source": source,
        "squares": [
            {"square_id": i, "x": f"{float(xs[i]):.12f}", "y": f"{float(ys[i]):.12f}", "angle": f"{float(ts[i]):.12f}"}
            for i in range(n)
        ],
    }


def build_window_variants(
    n: int,
    L_board: float,
    windows: list,
    rng: np.random.Generator,
    raw_top_w: int = 4,
) -> tuple[list, list[dict[str, Any]]]:
    """Generate 6 wall-squeeze GPU seeds per window + direct raw SLP records for top windows."""
    L_min = max(math.sqrt(n), L_board - 0.005)
    gpu_seeds = []
    raw_recs: list[dict[str, Any]] = []

    for wi, (nth, L_new, dn, dk, cx, cy, bx, by, bt, intr_sel) in enumerate(windows):
        poking = intr_sel > 0.0
        pin_0 = np.zeros(n, dtype=np.float32)

        # V1: Direct wall-clamped unpinned
        x1, y1 = _clamp_box(bx, by, bt, L_new)
        t1 = bt.copy()
        gpu_seeds.append((float(L_new + 0.005), L_min, x1.astype(np.float32), y1.astype(np.float32), t1.astype(np.float32), pin_0, f"wc_clamp_{dn}"))

        # V2: Upright-tuck poking squares + clamped unpinned
        t2 = bt.copy()
        t2[intr_sel > -0.05] = 0.0
        x2, y2 = _clamp_box(bx, by, t2, L_new)
        gpu_seeds.append((float(L_new + 0.005), L_min, x2.astype(np.float32), y2.astype(np.float32), t2.astype(np.float32), pin_0, f"wc_tuck_{dn}"))

        # V3: Drop worst poking squares (<= 12) + refill interior empty voids
        m_drop = min(int(poking.sum()), 12)
        if m_drop > 0:
            drop_idx = np.argsort(intr_sel)[-m_drop:]
            km = np.ones(n, dtype=bool)
            km[drop_idx] = False
            xk, yk, tk = bx[km].copy(), by[km].copy(), bt[km].copy()
            ik = intr_sel[km]
            xk, yk = _clamp_box(xk, yk, tk, L_new)
            x3, y3, t3 = _insert_voids(xk, yk, tk, L_new, m_drop, rng)
            pins3 = np.concatenate([
                np.where(ik < -2.2, 0.8, 0.0),
                np.zeros(len(x3) - len(xk), dtype=np.float64),
            ]).astype(np.float32)
        else:
            x3, y3, t3 = x1.copy(), y1.copy(), t1.copy()
            pins3 = pin_0
        gpu_seeds.append((float(L_new + 0.008), L_min, x3.astype(np.float32), y3.astype(np.float32), t3.astype(np.float32), pins3, f"wc_vswap_{dn}"))

        # V4 & V5: Coherent band pre-tilt (+dth and -dth) + clamped unpinned
        tilted = np.abs(bt) > 0.08
        for sgn, tag_s in ((1.0, "p"), (-1.0, "m")):
            dth = float(rng.uniform(0.012, 0.032)) * sgn
            t4 = bt.copy()
            t4[tilted] += dth
            x4, y4 = _clamp_box(bx, by, t4, L_new)
            gpu_seeds.append((float(L_new + 0.015), L_min, x4.astype(np.float32), y4.astype(np.float32), t4.astype(np.float32), pin_0, f"wc_tilt{tag_s}_{dn}"))

        # V6: Gentle tight melt with rim jitter
        rim = intr_sel > -2.0
        x6, y6, t6 = bx.copy(), by.copy(), bt.copy()
        rc = int(rim.sum())
        if rc > 0:
            x6[rim] += rng.uniform(-0.025, 0.025, rc)
            y6[rim] += rng.uniform(-0.025, 0.025, rc)
            t6[rim] += rng.uniform(-0.03, 0.03, rc)
        gpu_seeds.append((float(L_new + min(max(0.008, 0.35 * nth), 0.04)), L_min, x6.astype(np.float32), y6.astype(np.float32), t6.astype(np.float32), pin_0, f"wc_soft_{dn}"))

        # Path A: direct raw -> HiGHS IPM-SLP for top windows
        if wi < raw_top_w:
            raw_recs.append(_to_jsonl_rec(n, L_new + 1e-4 * wi, f"raw_clamp_{dn}d{dk}", x1, y1, t1))
            raw_recs.append(_to_jsonl_rec(n, L_new + 1e-4 * wi + 1e-5, f"raw_tuck_{dn}d{dk}", x2, y2, t2))
            raw_recs.append(_to_jsonl_rec(n, L_new + 1e-4 * wi + 2e-5, f"raw_vswap_{dn}d{dk}", x3, y3, t3))

    return gpu_seeds, raw_recs


def _run_slp_and_ingest(
    label: str,
    store: BestStore,
    in_jsonl: Path,
    wins_jsonl: Path,
    top_k: int,
    threads: int,
    rnd: int,
) -> tuple[int, float]:
    if not in_jsonl.exists() or in_jsonl.stat().st_size == 0:
        return 0, 0.0
    if wins_jsonl.exists():
        wins_jsonl.unlink()
    print(f"\n--- [{label}] HiGHS IPM-SLP (top_k={top_k}, threads={threads}) ---", flush=True)
    sres = subprocess.run(
        [
            str(RUST_BIN),
            "slp-compact-jsonl",
            "--store",
            str(DEFAULT_STORE_DIR),
            "--in-jsonl",
            str(in_jsonl),
            "--out-jsonl",
            str(wins_jsonl),
            "--top-k",
            str(top_k),
            "--threads",
            str(threads),
        ],
        env=_gpu_env(),
        capture_output=True,
        text=True,
    )
    if sres.stdout.strip():
        print(sres.stdout.strip(), flush=True)
    if sres.stderr.strip():
        print(sres.stderr.strip(), flush=True)
    if not wins_jsonl.exists() or wins_jsonl.stat().st_size == 0:
        return 0, 0.0

    rep = store.ingest_jsonl(wins_jsonl, workers=16, require_float64_roundtrip=True)
    acc = int(rep["accepted"])
    dscore = float(rep["delta_score"])
    print(
        f"[{label}] Dual-route ingest: accepted={acc} invalid={rep['invalid']} "
        f"delta_score={dscore:+.3e} total={rep['total_score']:.10f}",
        flush=True,
    )
    if rep["invalid"] > 0:
        raise RuntimeError(f"ABORT: invalid={rep['invalid']} during dual-route ingest!")

    if acc > 0:
        c_jsonl = SCRATCH / f"wcrop_clos_{label}_r{rnd}.jsonl"
        if c_jsonl.exists():
            c_jsonl.unlink()
        subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)], env=_gpu_env())
        if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
            crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
            acc += int(crep["accepted"])
            dscore += float(crep["delta_score"])
            print(
                f"[{label}] Closure cascade: accepted={crep['accepted']} invalid={crep['invalid']} "
                f"delta_score={crep['delta_score']:+.3e} total={crep['total_score']:.10f}",
                flush=True,
            )
            if crep["invalid"] > 0:
                raise RuntimeError(f"ABORT: closure invalid={crep['invalid']}!")
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
    return acc, dscore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=str, default=None)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--raw-top-w", type=int, default=4)
    ap.add_argument("--max-windows", type=int, default=32)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rnd = 0
    while args.rounds == 0 or rnd < args.rounds:
        rnd += 1
        rng = np.random.default_rng(args.seed + rnd * 2027)
        rows = load_gap_table(store)
        donor_bank = load_donor_bank(DEFAULT_STORE_DIR, rows)
        rows_by_n = {r["n"]: r for r in rows}
        if args.ns:
            targets = [rows_by_n[int(x)] for x in args.ns.split(",") if x.strip()]
        else:
            targets = sorted([r for r in rows if r["gap_score"] > 1e-6], key=lambda r: -r["gap_score"])[: args.top]

        t_round = time.time()
        print(
            f"\n================ WCROP STRIKE ROUND {rnd} ({len(targets)} targets, donors={len(donor_bank)}, hops={args.hops}) ================",
            flush=True,
        )
        raw_jsonl = SCRATCH / f"wcrop_raw_r{rnd}.jsonl"
        gpu_jsonl = SCRATCH / f"wcrop_gpu_r{rnd}.jsonl"
        for p in (raw_jsonl, gpu_jsonl):
            if p.exists():
                p.unlink()

        cur_score = store.summary()["total_score"]
        total_raw = 0
        total_gpu_kept = 0
        with raw_jsonl.open("w", encoding="utf-8") as rf, gpu_jsonl.open("w", encoding="utf-8") as gf:
            for ti, r in enumerate(targets, 1):
                n = r["n"]
                L_cur = r["L_ours"]
                L_board = r["L_board"]
                windows = find_top_crops(donor_bank, n, L_cur, L_board, max_windows=args.max_windows)
                if not windows:
                    print(f"[{ti:2d}/{len(targets)}] n={n:4d} cur={L_cur:.6f} board={L_board:.6f} -> 0 tight crops", flush=True)
                    print(format_progress_bar(ti, len(targets), time.time() - t_round, total_gpu_kept, cur_score), flush=True)
                    continue
                nth0, L0, dn0, dk0 = windows[0][:4]
                print(
                    f"[{ti:2d}/{len(targets)}] n={n:4d} cur={L_cur:.6f} board={L_board:.6f} (gap={r['gap_L']:.5f}) | "
                    f"{len(windows)} crops, best={dn0} dk={dk0} L_new={L0:.5f} nth={nth0:+.4f}",
                    flush=True,
                )
                gpu_seeds, raw_recs = build_window_variants(n, L_board, windows, rng, raw_top_w=args.raw_top_w)
                for rec in raw_recs:
                    rf.write(json.dumps(rec, separators=(",", ":")) + "\n")
                total_raw += len(raw_recs)

                survs = run_gpu_batch(n, gpu_seeds, 2400, 5600, args.hops, 0.004, f"wc{rnd}")
                survs = [s for s in survs if s["L_est"] < L_cur + 0.12]
                survs.sort(key=lambda x: x["L_est"])
                # Deduplicate by (variant, donor) keeping best 2 per bucket, max 32
                by_key: dict[str, int] = {}
                kept = []
                for s in survs:
                    parts = s["source"].split("_")
                    key = "_".join(parts[1:4]) if len(parts) >= 4 else s["source"]
                    cnt = by_key.get(key, 0)
                    if cnt >= 2:
                        continue
                    by_key[key] = cnt + 1
                    kept.append(s)
                    if len(kept) >= 32:
                        break
                best_str = f"{kept[0]['L_est']:.6f} ({kept[0]['source']})" if kept else "none"
                print(f"    -> raw={len(raw_recs)} gpu_seeds={len(gpu_seeds)} surv(<+0.12)={len(survs)} kept={len(kept)} best={best_str}", flush=True)
                for s in kept:
                    gf.write(json.dumps(s, separators=(",", ":")) + "\n")
                total_gpu_kept += len(kept)
                print(format_progress_bar(ti, len(targets), time.time() - t_round, total_gpu_kept, cur_score), flush=True)

        w1, d1 = _run_slp_and_ingest(
            "PathA_raw", store, raw_jsonl, SCRATCH / f"wcrop_wins_raw_r{rnd}.jsonl", 12, args.threads, rnd
        )
        w2, d2 = _run_slp_and_ingest(
            "PathB_gpu", store, gpu_jsonl, SCRATCH / f"wcrop_wins_gpu_r{rnd}.jsonl", 24, args.threads, rnd
        )
        final_score = store.summary()["total_score"]
        print(
            f"\nWCROP ROUND {rnd} DONE in {_fmt_dur(time.time() - t_round)} | raw={total_raw} gpu_kept={total_gpu_kept} | "
            f"wins={w1 + w2} (A={w1}, B={w2}) delta_score={d1 + d2:+.3e} | "
            f"score={final_score:.10f} (gap to Top50: {final_score - TOP50_SCORE:+.6f})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
