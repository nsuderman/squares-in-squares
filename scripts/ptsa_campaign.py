#!/usr/bin/env python3
"""GPU Parallel-Tempering Metropolis Simulated Annealing (PT-SA) + Rust IPM-SLP Campaign.

Safety rule: ALWAYS pins CUDA_VISIBLE_DEVICES=0 (RTX 5060 Ti). NEVER touches GPU 1.
Verification invariant: Dual-route `reference/official_metric.py` certification
(`require_float64_roundtrip=True`, `invalid == 0`) on every ingested candidate.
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

PTSA_BIN = PROJECT_ROOT / "cuda" / "gpu_ptsa"


def _dominant_band_angle(dt: np.ndarray) -> float:
    ang = ((dt + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    tilted = np.abs(ang[np.abs(ang) > 0.05])
    if len(tilted) >= 4:
        return float(np.median(tilted))
    return 0.41  # ~23.5 deg default


def _make_grid_points(L_box: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    inner = max(0.5, L_box - 1.0)
    m = math.ceil(math.sqrt(n))
    step = inner / max(1, m - 1) if m > 1 else 0.0
    xs = []
    ys = []
    for iy in range(m):
        for ix in range(m):
            if len(xs) >= n:
                break
            xs.append(-0.5 * inner + ix * step)
            ys.append(-0.5 * inner + iy * step)
    xa = np.array(xs, dtype=np.float64) + rng.uniform(-0.08, 0.08, n)
    ya = np.array(ys, dtype=np.float64) + rng.uniform(-0.08, 0.08, n)
    half = 0.5 * inner
    return np.clip(xa, -half, half), np.clip(ya, -half, half)


def _largest_void_center(xs: np.ndarray, ys: np.ndarray, L_box: float, rng: np.random.Generator) -> tuple[float, float]:
    half = max(0.1, 0.5 * L_box - 0.52)
    g = np.linspace(-half, half, 25)
    gx, gy = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    # Vectorized min squared distance to existing centers
    d2 = (pts[:, 0:1] - xs[None, :]) ** 2 + (pts[:, 1:2] - ys[None, :]) ** 2
    md2 = d2.min(axis=1)
    top_idx = np.argsort(-md2)[:4]
    pick = int(rng.choice(top_idx))
    return float(pts[pick, 0]), float(pts[pick, 1])


def _crop_donor_to_n(
    store_dir: Path,
    rows: list[dict[str, Any]],
    n: int,
    L_tgt: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str] | None:
    k = math.isqrt(n)
    cands = []
    for r in rows:
        dk = r["k"] - k
        if r["n"] > n and 1 <= dk <= 4 and r["gap_L"] < 5e-4:
            cands.append((r["L_ours"] - dk, dk, r["n"]))
    if not cands:
        return None
    cands.sort()
    _, dk, dn = cands[int(rng.integers(0, min(4, len(cands))))]
    dx, dy, dt, dL = load_packing_centered(store_dir, dn)
    a = ((dt + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    rr = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    x0 = dx - float((dx - rr).min())
    y0 = dy - float((dy - rr).min())
    L_keep = dL - dk
    mode = int(rng.integers(0, 4))
    if mode == 0:
        m = x0 + rr <= L_keep + 0.08
        xs, ys, ts = x0[m], y0[m], a[m]
    elif mode == 1:
        m = x0 - rr >= dk - 0.08
        xs, ys, ts = x0[m] - dk, y0[m], a[m]
    elif mode == 2:
        m = y0 + rr <= L_keep + 0.08
        xs, ys, ts = x0[m], y0[m], a[m]
    else:
        m = y0 - rr >= dk - 0.08
        xs, ys, ts = x0[m], y0[m] - dk, a[m]
    if len(xs) < n:
        need = n - len(xs)
        half = max(0.1, 0.5 * L_tgt - 0.5)
        ex = rng.uniform(-half, half, need) + 0.5 * L_keep
        ey = rng.uniform(-half, half, need) + 0.5 * L_keep
        xs = np.concatenate([xs, ex])
        ys = np.concatenate([ys, ey])
        ts = np.concatenate([ts, np.zeros(need)])
    elif len(xs) > n:
        # Remove upright border-edge squares farthest from center or random
        keep = rng.choice(len(xs), size=n, replace=False)
        xs, ys, ts = xs[keep], ys[keep], ts[keep]
    sc = L_tgt / max(L_keep, 1.0)
    xs = (xs - 0.5 * L_keep) * sc
    ys = (ys - 0.5 * L_keep) * sc
    half = max(0.1, 0.5 * L_tgt - 0.5)
    return (
        np.clip(xs + rng.uniform(-0.05, 0.05, n), -half, half),
        np.clip(ys + rng.uniform(-0.05, 0.05, n), -half, half),
        ts + rng.uniform(-0.04, 0.04, n),
        f"donor_{dn}",
    )


def build_islands(
    store_dir: Path,
    rows: list[dict[str, Any]],
    target: dict[str, Any],
    num_islands: int,
    num_temps: int,
    wave_idx: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, np.ndarray, np.ndarray, np.ndarray, str]], float]:
    n = target["n"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    bx, by, bt, bL = load_packing_centered(store_dir, n)
    band_ang = _dominant_band_angle(bt)

    # Target L ladder strictly below L_cur
    L_levels = [
        max(math.sqrt(n) + 1e-4, L_cur - 0.0010),
        max(math.sqrt(n) + 1e-4, L_cur - 0.5 * max(0.001, L_cur - L_board)),
        max(math.sqrt(n) + 1e-4, L_board + 0.0005),
        max(math.sqrt(n) + 1e-4, L_board - 0.0005),
    ]

    # Load n+1 and n-1 if available
    has_np1 = n < 1000
    np1_data = load_packing_centered(store_dir, n + 1) if has_np1 else None
    has_nm1 = n > 1
    nm1_data = load_packing_centered(store_dir, n - 1) if has_nm1 else None

    # Build num_islands base configs, replicated across num_temps
    replicas: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, str]] = []
    for isl in range(num_islands):
        L_tgt = float(L_levels[isl % 4])
        half = max(0.1, 0.5 * L_tgt - 0.5)
        fam = (isl // 4) % 4  # 0=cur+shake, 1=(n+1)-1, 2=(n-1)+1 or donor, 3=pure random

        if fam == 0:
            sc = L_tgt / bL
            shake = 0.04 if wave_idx == 0 else 0.14
            xs = np.clip(bx * sc + rng.uniform(-shake, shake, n), -half, half)
            ys = np.clip(by * sc + rng.uniform(-shake, shake, n), -half, half)
            ts = bt + rng.uniform(-0.08 * (1 + wave_idx), 0.08 * (1 + wave_idx), n)
            tag = f"cur_L{L_tgt:.4f}"
        elif fam == 1 and np1_data is not None:
            nx, ny, nt, nL = np1_data
            tilted = np.where(np.abs(nt) > 0.03)[0]
            corners = np.argsort(-(nx * nx + ny * ny))[: max(8, n // 10)]
            pool = np.unique(np.concatenate([tilted, corners])) if len(tilted) > 0 else np.arange(n + 1)
            rm = int(rng.choice(pool))
            km = np.ones(n + 1, dtype=bool)
            km[rm] = False
            sc = L_tgt / nL
            xs = np.clip(nx[km] * sc + rng.uniform(-0.05, 0.05, n), -half, half)
            ys = np.clip(ny[km] * sc + rng.uniform(-0.05, 0.05, n), -half, half)
            ts = nt[km] + rng.uniform(-0.06, 0.06, n)
            tag = f"np1_L{L_tgt:.4f}"
        elif fam == 2:
            if isl % 8 < 4 or nm1_data is None:
                crop = _crop_donor_to_n(store_dir, rows, n, L_tgt, rng)
            else:
                crop = None
            if crop is not None:
                xs, ys, ts, dtag = crop
                tag = f"{dtag}_L{L_tgt:.4f}"
            elif nm1_data is not None:
                mx, my, mt, mL = nm1_data
                sc = L_tgt / mL
                xs0 = mx * sc
                ys0 = my * sc
                vx, vy = _largest_void_center(xs0, ys0, L_tgt, rng)
                ang = float(rng.choice([0.0, band_ang, -band_ang]))
                xs = np.clip(np.append(xs0, vx) + rng.uniform(-0.04, 0.04, n), -half, half)
                ys = np.clip(np.append(ys0, vy) + rng.uniform(-0.04, 0.04, n), -half, half)
                ts = np.append(mt, ang) + rng.uniform(-0.05, 0.05, n)
                tag = f"nm1_L{L_tgt:.4f}"
            else:
                xs, ys = _make_grid_points(L_tgt, n, rng)
                ts = rng.choice([0.0, band_ang, -band_ang], size=n)
                tag = f"rand_L{L_tgt:.4f}"
        else:
            # Pure random nucleation inside [-L/2+0.5, L/2-0.5]^2 with angles in {0, ±band_ang}
            xs = rng.uniform(-half, half, n)
            ys = rng.uniform(-half, half, n)
            ts = rng.choice([0.0, 0.0, band_ang, -band_ang], size=n)
            tag = f"rand_L{L_tgt:.4f}"

        for r in range(num_temps):
            # Subtle per-replica jitter on replicas > 0 inside the island
            if r == 0:
                rx, ry, rt = xs.copy(), ys.copy(), ts.copy()
            else:
                j_pos = 0.005 * (r / max(1, num_temps - 1))
                j_ang = 0.015 * (r / max(1, num_temps - 1))
                rx = np.clip(xs + rng.uniform(-j_pos, j_pos, n), -half, half)
                ry = np.clip(ys + rng.uniform(-j_pos, j_pos, n), -half, half)
                rt = ts + rng.uniform(-j_ang, j_ang, n)
            replicas.append((L_tgt, rx.astype(np.float32), ry.astype(np.float32), rt.astype(np.float32), tag))

    return replicas, band_ang


def run_ptsa(
    n: int,
    num_islands: int,
    num_temps: int,
    num_rounds: int,
    moves_per_round: int,
    t_min: float,
    t_max: float,
    eff_side: float,
    band_ang: float,
    base_seed: int,
    replicas: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, str]],
) -> tuple[str, list[dict[str, Any]]]:
    in_path = SCRATCH / f"ptsa_in_{n}.bin"
    out_path = SCRATCH / f"ptsa_out_{n}.bin"
    with in_path.open("wb") as f:
        f.write(
            struct.pack(
                "<iiiiiffffI",
                num_islands,
                num_temps,
                n,
                num_rounds,
                moves_per_round,
                t_min,
                t_max,
                eff_side,
                band_ang,
                base_seed & 0xFFFFFFFF,
            )
        )
        for L_tgt, xs, ys, ts, _ in replicas:
            f.write(struct.pack("<f", float(L_tgt)))
            f.write(xs.tobytes())
            f.write(ys.tobytes())
            f.write(ts.tobytes())

    res = subprocess.run(
        [str(PTSA_BIN), str(in_path), str(out_path)],
        env=_gpu_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    summary_line = res.stdout.strip()

    results: list[dict[str, Any]] = []
    with out_path.open("rb") as f:
        for b in range(num_islands * num_temps):
            Lb, bE, bov = struct.unpack("<fff", f.read(12))
            xs = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
            ys = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
            ts = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
            results.append(
                {
                    "b": b,
                    "island": b // num_temps,
                    "L_target": float(Lb),
                    "best_E": float(bE),
                    "best_max_ov": float(bov),
                    "x": xs,
                    "y": ys,
                    "t": ts,
                    "tag": replicas[b][4],
                }
            )
    return summary_line, results


def _select_distinct_survivors(results: list[dict[str, Any]], max_ov_cap: float, limit: int) -> list[dict[str, Any]]:
    cands = [r for r in results if math.isfinite(r["best_max_ov"]) and r["best_max_ov"] < max_ov_cap]
    cands.sort(key=lambda r: (r["best_max_ov"], r["L_target"]))
    picked: list[dict[str, Any]] = []
    seen_island: dict[int, int] = {}
    for r in cands:
        isl = r["island"]
        if seen_island.get(isl, 0) >= 4:
            continue
        picked.append(r)
        seen_island[isl] = seen_island.get(isl, 0) + 1
        if len(picked) >= limit:
            break
    return picked


def _to_jsonl_rec(n: int, r: dict[str, Any]) -> dict[str, Any]:
    xs = r["x"].astype(np.float64)
    ys = r["y"].astype(np.float64)
    ts = r["t"].astype(np.float64)
    return {
        "n": int(n),
        "L_est": float(r["L_target"]) + 0.01 * float(r["best_max_ov"]),
        "source": f"ptsa_{r['tag']}_b{r['b']}",
        "squares": [
            {"x": f"{xs[i]:.17g}", "y": f"{ys[i]:.17g}", "angle": f"{ts[i]:.17g}"}
            for i in range(n)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str, default=None, help="Comma-separated n values")
    ap.add_argument("--top-gaps", type=int, default=20)
    ap.add_argument("--islands", type=int, default=16)
    ap.add_argument("--temps", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--moves-per-round", type=int, default=4000)
    ap.add_argument("--t-min", type=float, default=2e-6)
    ap.add_argument("--t-max", type=float, default=3e-2)
    ap.add_argument("--eff-side", type=float, default=1.00015)
    ap.add_argument("--waves", type=int, default=1)
    ap.add_argument("--max-ov", type=float, default=0.08)
    ap.add_argument("--keep-top", type=int, default=48)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=202601)
    ap.add_argument("--closure", action="store_true")
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rows = load_gap_table(store)
    rows_by_n = {r["n"]: r for r in rows}

    if args.targets:
        targets = [rows_by_n[int(x)] for x in args.targets.split(",") if x.strip()]
    else:
        targets = sorted([r for r in rows if r["gap_score"] > 1e-6], key=lambda r: -r["gap_score"])[: args.top_gaps]

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    start_score = store.summary()["total_score"]
    total_jobs = len(targets) * args.waves
    done_jobs = 0
    total_accepted = 0
    won_ns: list[int] = []

    print(
        f"================ GPU PT-SA CAMPAIGN ({len(targets)} targets x {args.waves} waves | "
        f"{args.islands}x{args.temps} replicas, {args.rounds}x{args.moves_per_round} moves | "
        f"start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    for r in targets:
        n = r["n"]
        L_cur = r["L_ours"]
        L_board = r["L_board"]

        for w in range(args.waves):
            done_jobs += 1
            print(
                f"\n[{done_jobs:2d}/{total_jobs}] n={n:4d} wave={w+1}/{args.waves} cur={L_cur:.6f} board={L_board:.6f} (gap_L={r['gap_L']:.5f})",
                flush=True,
            )
            replicas, band_ang = build_islands(DEFAULT_STORE_DIR, rows, r, args.islands, args.temps, w, rng)
            summary, results = run_ptsa(
                n, args.islands, args.temps, args.rounds, args.moves_per_round,
                args.t_min, args.t_max, args.eff_side, band_ang,
                args.seed + n * 131 + w * 997, replicas,
            )
            print(f"    {summary}", flush=True)

            # Report best per family
            fam_best: dict[str, tuple[float, float]] = {}
            for res in results:
                fam = res["tag"].split("_L")[0]
                key = fam_best.get(fam, (1e30, 1e30))
                if res["best_max_ov"] < key[0]:
                    fam_best[fam] = (res["best_max_ov"], res["L_target"])
            fb_str = " | ".join(f"{k}: ov={v[0]:.4f}@L={v[1]:.4f}" for k, v in sorted(fam_best.items(), key=lambda kv: kv[1][0]))
            print(f"    fams: {fb_str}", flush=True)

            surv = _select_distinct_survivors(results, args.max_ov, args.keep_top)
            print(f"    kept(<{args.max_ov:.2f})={len(surv)}/{len(results)}", flush=True)

            if surv:
                in_jsonl = SCRATCH / f"ptsa_n{n:04d}.jsonl"
                out_jsonl = SCRATCH / f"ptsa_wins_n{n:04d}.jsonl"
                if out_jsonl.exists():
                    out_jsonl.unlink()
                with in_jsonl.open("w", encoding="utf-8") as jf:
                    for s in surv:
                        jf.write(json.dumps(_to_jsonl_rec(n, s), separators=(",", ":")) + "\n")

                sres = subprocess.run(
                    [
                        str(RUST_BIN), "slp-compact-jsonl",
                        "--store", str(DEFAULT_STORE_DIR),
                        "--in-jsonl", str(in_jsonl),
                        "--out-jsonl", str(out_jsonl),
                        "--top-k", str(min(args.keep_top, len(surv))),
                        "--threads", str(args.threads),
                    ],
                    env=_gpu_env(),
                    capture_output=True,
                    text=True,
                )
                if sres.stdout.strip():
                    for ln in sres.stdout.strip().splitlines():
                        print(f"    [slp] {ln}", flush=True)
                if sres.stderr.strip():
                    for ln in sres.stderr.strip().splitlines()[:8]:
                        print(f"    [slp-err] {ln}", flush=True)

                if out_jsonl.exists() and out_jsonl.stat().st_size > 0:
                    rep = store.ingest_jsonl(out_jsonl, workers=16, require_float64_roundtrip=True)
                    if rep["invalid"] > 0:
                        raise RuntimeError(f"ABORT: PT-SA invalid={rep['invalid']} on n={n}")
                    if rep["accepted"] > 0:
                        total_accepted += int(rep["accepted"])
                        won_ns.append(n)
                        L_cur = float(store.load_puzzle(n)["L_str"])
                        print(
                            f"    *** WIN n={n}: accepted={rep['accepted']} new_L={L_cur:.12f} delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f} ***",
                            flush=True,
                        )
                    else:
                        print(f"    [ingest] accepted=0 invalid=0", flush=True)

            cur_score = store.summary()["total_score"]
            print(format_progress_bar(done_jobs, total_jobs, time.time() - t0, total_accepted, cur_score), flush=True)

    if args.closure and won_ns:
        cj = SCRATCH / "ptsa_closure.jsonl"
        if cj.exists():
            cj.unlink()
        subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(cj)], env=_gpu_env())
        if cj.exists() and cj.stat().st_size > 0:
            cr = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
            if cr["invalid"] > 0:
                raise RuntimeError(f"ABORT: PT-SA closure invalid={cr['invalid']}")
            total_accepted += int(cr["accepted"])
            print(f"[closure] accepted={cr['accepted']} delta={cr['delta_score']:+.3e} total={cr['total_score']:.10f}", flush=True)
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")

    end_score = store.summary()["total_score"]
    print(
        f"\nPTSA CAMPAIGN DONE in {_fmt_dur(time.time() - t0)} | accepted={total_accepted} won={sorted(set(won_ns))} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
