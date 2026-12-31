#!/usr/bin/env python3
"""Pillar 3: Blackwell RTX 5060 Ti Fluid-to-Crystal Lubachevsky-Stillinger Campaign.

Generates 384 liquid-to-crystal nucleation trajectories per target puzzle:
  - N1 (160): L-Corner 2-Band Twin Nuclei (0° top-right, +θ left, ±θ bottom)
  - N2 ( 80): 1-Band Oblique Ribbon Nuclei
  - N3 ( 96): Current-Best Partial Melt (scaled to L_board + 0.01, re-crystallized)
  - N4 ( 48): Free multi-domain / unbiased liquid seeds

Grows squares from s_start=0.74 -> 1.00010 inside fixed target box L_board + 0.008
with ease-out nucleation schedule + Bitzek FIRE + exact bisection quench, then
compacts survivors via Rust HiGHS IPM-SLP + dual-route verification + closure.

GPU safety rule: strictly pins CUDA_VISIBLE_DEVICES=0 (RTX 5060 Ti).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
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
    RUST_BIN,
    SCRATCH,
    TOP50_SCORE,
    _fmt_dur,
    _gpu_env,
    format_progress_bar,
    load_gap_table,
    load_packing_centered,
)

FLUID_BIN = PROJECT_ROOT / "cuda" / "gpu_fluid"


def _make_exact_n_points(L: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    k = int(math.ceil(math.sqrt(n)))
    margin = 0.45
    xs = np.linspace(-0.5 * L + margin, 0.5 * L - margin, k)
    ys = np.linspace(-0.5 * L + margin, 0.5 * L - margin, k)
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])
    rng.shuffle(pts)
    return pts[:n, 0].copy(), pts[:n, 1].copy()


def generate_fluid_seeds(
    store_dir: Path,
    n: int,
    L_cur: float,
    L_board: float,
    rng: np.random.Generator,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, str]]:
    L_tgt = L_board + 0.008
    L_min = max(math.sqrt(n), L_board - 0.005)
    half = 0.5 * L_tgt
    seeds = []

    # N1 (160): L-Corner 2-Band Twin Nuclei
    for i in range(160):
        xs, ys = _make_exact_n_points(L_tgt, n, rng)
        td = float(rng.uniform(17.0, 28.0))
        th = math.radians(td)
        same_sign = (i % 3 == 0)
        w1 = float(rng.uniform(6.0, 12.0))
        w2 = float(rng.uniform(6.0, 12.0))
        a = math.tan(0.45 * th)
        nx = xs + half
        ny = ys + half
        in_left = (nx + a * ny <= w1 + 0.5 * a * L_tgt) & (ny >= nx)
        in_bot = (ny + a * nx <= w2 + 0.5 * a * L_tgt) & (nx > ny)
        ts = np.zeros(n, dtype=np.float64)
        ts[in_left] = th
        ts[in_bot] = th if same_sign else -th
        xs = np.clip(xs + rng.uniform(-0.20, 0.20, n), -half + 0.45, half - 0.45)
        ys = np.clip(ys + rng.uniform(-0.20, 0.20, n), -half + 0.45, half - 0.45)
        ts += rng.uniform(-0.08, 0.08, n)
        seeds.append((L_tgt, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), f"fl_n1_{'s' if same_sign else 'o'}"))

    # N2 (80): 1-Band Oblique Ribbon Nuclei
    for i in range(80):
        xs, ys = _make_exact_n_points(L_tgt, n, rng)
        th = math.radians(float(rng.uniform(19.0, 26.0))) * (1.0 if i % 2 == 0 else -1.0)
        a = math.tan(0.45 * abs(th))
        w = float(rng.uniform(7.0, 14.0))
        c_mid = float(rng.uniform(0.35 * L_tgt, 0.75 * L_tgt))
        nx = xs + half
        ny = ys + half
        phi = nx + a * ny
        in_band = (phi >= c_mid - 0.5 * w) & (phi <= c_mid + 0.5 * w)
        ts = np.where(in_band, th, 0.0)
        xs = np.clip(xs + rng.uniform(-0.20, 0.20, n), -half + 0.45, half - 0.45)
        ys = np.clip(ys + rng.uniform(-0.20, 0.20, n), -half + 0.45, half - 0.45)
        ts += rng.uniform(-0.07, 0.07, n)
        seeds.append((L_tgt, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "fl_n2_1b"))

    # N3 (96): Current-Best Partial Melt (scaled to L_board + 0.01)
    bx, by, bt, bL = load_packing_centered(store_dir, n)
    sc = (L_board + 0.010) / bL
    for i in range(96):
        xs = bx * sc + rng.uniform(-0.25, 0.25, n)
        ys = by * sc + rng.uniform(-0.25, 0.25, n)
        ts = bt.copy()
        tilt_m = np.abs(ts) > 0.05
        # Mix partial-melt intensities
        if i % 3 == 0:
            ts[tilt_m] += rng.uniform(-0.18, 0.18, int(tilt_m.sum()))
            ts[~tilt_m] += rng.uniform(-0.08, 0.08, int((~tilt_m).sum()))
        elif i % 3 == 1:
            # Flip tilt magnitude by random coherent offset
            dth = float(rng.uniform(-0.09, 0.09))
            ts[tilt_m] += dth * np.sign(ts[tilt_m])
            ts += rng.uniform(-0.10, 0.10, n)
        else:
            ts += rng.uniform(-0.22, 0.22, n)
        xs = np.clip(xs, -half + 0.45, half - 0.45)
        ys = np.clip(ys, -half + 0.45, half - 0.45)
        seeds.append((L_tgt + 0.002, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "fl_n3_melt"))

    # N4 (48): Free multi-domain / unbiased liquid seeds
    for i in range(48):
        xs, ys = _make_exact_n_points(L_tgt, n, rng)
        xs = np.clip(xs + rng.uniform(-0.35, 0.35, n), -half + 0.45, half - 0.45)
        ys = np.clip(ys + rng.uniform(-0.35, 0.35, n), -half + 0.45, half - 0.45)
        if i % 2 == 0:
            ts = rng.uniform(-0.78, 0.78, n)
            tag = "fl_n4_liq"
        else:
            # 3 random crystal nuclei via Voronoi
            nc = 3
            cx = rng.uniform(-half, half, nc)
            cy = rng.uniform(-half, half, nc)
            ca = rng.uniform(-0.55, 0.55, nc)
            d2 = (xs[:, None] - cx[None, :]) ** 2 + (ys[:, None] - cy[None, :]) ** 2
            lbl = np.argmin(d2, axis=1)
            ts = ca[lbl] + rng.uniform(-0.08, 0.08, n)
            tag = "fl_n4_vor"
        seeds.append((L_tgt + 0.005, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), tag))

    return seeds


def run_fluid_batch(
    n: int,
    seeds: list,
    s1: int = 10000,
    s2: int = 5000,
    num_hops: int = 4,
    temp: float = 0.035,
    s_start: float = 0.74,
) -> list[dict[str, Any]]:
    B = len(seeds)
    in_p = SCRATCH / f"fluid_in_{n}.bin"
    out_p = SCRATCH / f"fluid_out_{n}.bin"
    zeros = np.zeros(n, dtype=np.float32).tobytes()
    with in_p.open("wb") as f:
        f.write(struct.pack("<iiiiiff", B, n, s1, s2, num_hops, temp, s_start))
        for Li, Lm, xs, ys, ts, _ in seeds:
            f.write(struct.pack("<ff", float(Li), float(Lm)))
            f.write(xs.tobytes())
            f.write(ys.tobytes())
            f.write(ts.tobytes())
            f.write(zeros)

    res = subprocess.run([str(FLUID_BIN), str(in_p), str(out_p)], env=_gpu_env(), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"gpu_fluid failed for n={n}: {res.stderr}\n{res.stdout}")
    print(f"    {res.stdout.strip()}", flush=True)

    area_lb = math.sqrt(n) - 1e-3
    survivors: list[dict[str, Any]] = []
    with out_p.open("rb") as f:
        for b in range(B):
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            Lf, max_ov = struct.unpack("<ff", hdr)
            ox = np.frombuffer(f.read(4 * n), dtype=np.float32)
            oy = np.frombuffer(f.read(4 * n), dtype=np.float32)
            ot = np.frombuffer(f.read(4 * n), dtype=np.float32)
            if math.isfinite(Lf) and math.isfinite(max_ov) and Lf >= area_lb and max_ov < 1e-4:
                survivors.append({
                    "n": n,
                    "L_est": float(Lf),
                    "max_ov": float(max_ov),
                    "source": seeds[b][5],
                    "squares": [
                        {"square_id": i, "x": f"{float(ox[i]):.10f}", "y": f"{float(oy[i]):.10f}", "angle": f"{float(ot[i]):.10f}"}
                        for i in range(n)
                    ],
                })
    return survivors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--s1", type=int, default=10000)
    ap.add_argument("--s2", type=int, default=5000)
    ap.add_argument("--hops", type=int, default=4)
    ap.add_argument("--s-start", type=float, default=0.74)
    ap.add_argument("--temp", type=float, default=0.035)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rows = load_gap_table(store)
    targets = sorted([r for r in rows if r["gap_score"] > 1e-6], key=lambda r: -r["gap_score"])[: args.top]

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    start_score = store.summary()["total_score"]
    print(
        f"================ PILLAR 3: GPU FLUID-TO-CRYSTAL ({len(targets)} targets, s_start={args.s_start}, {args.s1}+{args.s2}x{args.hops}h, start={start_score:.10f}) ================",
        flush=True,
    )

    surv_jsonl = SCRATCH / "fluid_surv.jsonl"
    wins_jsonl = SCRATCH / "fluid_wins.jsonl"
    for jf in (surv_jsonl, wins_jsonl):
        if jf.exists():
            jf.unlink()

    total_kept = 0
    with surv_jsonl.open("w", encoding="utf-8") as sf:
        for ti, r in enumerate(targets, 1):
            n = r["n"]
            L_cur = r["L_ours"]
            L_board = r["L_board"]
            print(f"[{ti:2d}/{len(targets)}] n={n:4d} cur={L_cur:.6f} board={L_board:.6f} (gap={r['gap_L']:.5f})", flush=True)
            seeds = generate_fluid_seeds(DEFAULT_STORE_DIR, n, L_cur, L_board, rng)
            survs = run_fluid_batch(n, seeds, s1=args.s1, s2=args.s2, num_hops=args.hops, temp=args.temp, s_start=args.s_start)
            by_fam: dict[str, list] = {}
            for s in survs:
                by_fam.setdefault(s["source"], []).append(s)
            kept: list = []
            for flist in by_fam.values():
                flist.sort(key=lambda x: x["L_est"])
                kept.extend(flist[:10])
            kept.sort(key=lambda x: x["L_est"])
            kept = [s for s in kept if s["L_est"] < L_cur + 0.04][:32]
            for s in kept:
                sf.write(json.dumps(s, separators=(",", ":")) + "\n")
            total_kept += len(kept)
            fam_str = {k: len(v) for k, v in sorted(by_fam.items(), key=lambda kv: -len(kv[1]))}
            bstr = f"{kept[0]['L_est']:.6f} ({kept[0]['source']})" if kept else (f"{min(s['L_est'] for s in survs):.6f}" if survs else "none")
            print(f"    -> feas={len(survs)} kept(<+0.04)={len(kept)} fams={fam_str} best={bstr}", flush=True)
            print(format_progress_bar(ti, len(targets), time.time() - t0, total_kept, start_score), flush=True)

    accepted = 0
    won_ns: list[int] = []
    if total_kept > 0:
        print(f"\n--- Pillar 3 HiGHS IPM-SLP on {total_kept} GPU fluid survivors ---", flush=True)
        sres = subprocess.run(
            [str(RUST_BIN), "slp-compact-jsonl", "--store", str(DEFAULT_STORE_DIR), "--in-jsonl", str(surv_jsonl), "--out-jsonl", str(wins_jsonl), "--top-k", "24", "--threads", str(args.threads)],
            env=_gpu_env(),
            capture_output=True,
            text=True,
        )
        if sres.stdout.strip():
            print(sres.stdout.strip(), flush=True)
        if sres.stderr.strip():
            print(sres.stderr.strip(), flush=True)
        if wins_jsonl.exists() and wins_jsonl.stat().st_size > 0:
            with wins_jsonl.open("r", encoding="utf-8") as wf:
                for line in wf:
                    if line.strip():
                        won_ns.append(int(json.loads(line)["n"]))
            won_ns = sorted(set(won_ns))
            rep = store.ingest_jsonl(wins_jsonl, workers=16, require_float64_roundtrip=True)
            if rep["invalid"] > 0:
                raise RuntimeError(f"ABORT: Pillar 3 invalid={rep['invalid']}")
            accepted += int(rep["accepted"])
            print(f"[Pillar 3] Dual-route ingest: accepted={rep['accepted']} invalid={rep['invalid']} delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}", flush=True)

            if won_ns:
                print(f"--- Post-win hopper + polish harvest on {won_ns} ---", flush=True)
                hj = SCRATCH / "fluid_harvest_h.jsonl"
                pj = SCRATCH / "fluid_harvest_p.jsonl"
                for jf in (hj, pj):
                    if jf.exists():
                        jf.unlink()
                for n in won_ns:
                    subprocess.run([str(RUST_BIN), "hopper", "--store", str(DEFAULT_STORE_DIR), "--n", str(n), "--seconds", "25", "--out-jsonl", str(hj), "--threads", str(args.threads)], env=_gpu_env())
                if hj.exists() and hj.stat().st_size > 0:
                    hr = store.ingest_jsonl(hj, workers=16, require_float64_roundtrip=True)
                    if hr["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Pillar 3 harvest invalid={hr['invalid']}")
                    accepted += int(hr["accepted"])
                subprocess.run([str(RUST_BIN), "slp-polish", "--store", str(DEFAULT_STORE_DIR), "--ns", ",".join(map(str, won_ns)), "--out-jsonl", str(pj), "--threads", str(args.threads)], env=_gpu_env())
                if pj.exists() and pj.stat().st_size > 0:
                    pr = store.ingest_jsonl(pj, workers=16, require_float64_roundtrip=True)
                    if pr["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Pillar 3 polish invalid={pr['invalid']}")
                    accepted += int(pr["accepted"])
                cj = SCRATCH / "fluid_closure.jsonl"
                if cj.exists():
                    cj.unlink()
                subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(cj)], env=_gpu_env())
                if cj.exists() and cj.stat().st_size > 0:
                    cr = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
                    if cr["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Pillar 3 closure invalid={cr['invalid']}")
                    accepted += int(cr["accepted"])
                store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")

    end_score = store.summary()["total_score"]
    print(
        f"\nPILLAR 3 DONE in {_fmt_dur(time.time() - t0)} | total_kept={total_kept} accepted={accepted} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
