#!/usr/bin/env python3
"""Cycle 2: GPU PT-SA v2 (L1 overlap + variable-box NPT breathing + auto-ladder) -> Rust IPM-SLP.

Safety rule: ALWAYS pins CUDA_VISIBLE_DEVICES=0 (RTX 5060 Ti). NEVER touches GPU 1.
Verification rule: Dual-route official_metric.py certification (`invalid == 0`) on every win.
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

PV2_BIN = PROJECT_ROOT / "cuda" / "gpu_ptsa_v2"


def _dom_angle(dt: np.ndarray) -> float:
    a = ((dt + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    t = np.abs(a[np.abs(a) > 0.05])
    return float(np.median(t)) if len(t) >= 4 else 0.41


def _build_replicas(
    store_dir: Path,
    target: dict[str, Any],
    num_islands: int,
    num_temps: int,
    rng: np.random.Generator,
) -> tuple[list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, str]], float]:
    n = target["n"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    bx, by, bt, bL = load_packing_centered(store_dir, n)
    np1 = load_packing_centered(store_dir, n + 1) if n < 1000 else None
    bang = _dom_angle(bt)

    L_min = max(math.sqrt(n) + 1e-4, L_board - 0.002)
    replicas = []
    for isl in range(num_islands):
        fam = isl % 4
        L_init = L_cur - 0.001 + float(rng.uniform(0.0, 0.008))
        half = max(0.1, 0.5 * L_init - 0.48)
        if fam == 0:
            sc = L_init / bL
            xs = np.clip(bx * sc + rng.uniform(-0.08, 0.08, n), -half, half)
            ys = np.clip(by * sc + rng.uniform(-0.08, 0.08, n), -half, half)
            ts = bt + rng.uniform(-0.10, 0.10, n)
            tag = "cur"
        elif fam == 1 and np1 is not None:
            nx, ny, nt, nL = np1
            tilted = np.where(np.abs(nt) > 0.03)[0]
            pool = tilted if len(tilted) > 0 else np.arange(n + 1)
            rm = int(rng.choice(pool))
            km = np.ones(n + 1, dtype=bool)
            km[rm] = False
            sc = L_init / nL
            xs = np.clip(nx[km] * sc + rng.uniform(-0.08, 0.08, n), -half, half)
            ys = np.clip(ny[km] * sc + rng.uniform(-0.08, 0.08, n), -half, half)
            ts = nt[km] + rng.uniform(-0.10, 0.10, n)
            tag = "np1"
        elif fam == 2:
            # Curved-fan angle-field seed (breaks thin ribbon bias!)
            m = math.ceil(math.sqrt(n))
            inner = max(0.5, L_init - 1.0)
            step = inner / max(1, m - 1)
            pts = [(-0.5 * inner + ix * step, -0.5 * inner + iy * step) for iy in range(m) for ix in range(m)][:n]
            xs = np.array([p[0] for p in pts]) + rng.uniform(-0.10, 0.10, n)
            ys = np.array([p[1] for p in pts]) + rng.uniform(-0.10, 0.10, n)
            th0 = bang * (1.0 if isl % 8 < 4 else -1.0)
            in_b = np.abs(xs + ys) < 0.45 * L_init
            ts = np.where(in_b, th0 + 0.12 * np.sin(math.pi * (xs - ys) / max(1.0, L_init)), 0.0) + rng.uniform(-0.08, 0.08, n)
            tag = "fan"
        else:
            # Heavy shake from current with coherent tilt shift
            sc = (L_init + 0.01) / bL
            xs = np.clip(bx * sc + rng.uniform(-0.25, 0.25, n), -half, half)
            ys = np.clip(by * sc + rng.uniform(-0.25, 0.25, n), -half, half)
            ts = bt + rng.uniform(-0.22, 0.22, n)
            tag = "melt"

        for r in range(num_temps):
            if r == 0:
                rx, ry, rt = xs.copy(), ys.copy(), ts.copy()
            else:
                jp = 0.008 * (r / max(1, num_temps - 1))
                ja = 0.020 * (r / max(1, num_temps - 1))
                rx = np.clip(xs + rng.uniform(-jp, jp, n), -half, half)
                ry = np.clip(ys + rng.uniform(-jp, jp, n), -half, half)
                rt = ts + rng.uniform(-ja, ja, n)
            replicas.append((L_init, L_min, rx.astype(np.float32), ry.astype(np.float32), rt.astype(np.float32), tag))
    return replicas, bang


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str, default="229,239,264,266,303,305,327,339")
    ap.add_argument("--islands", type=int, default=8)
    ap.add_argument("--temps", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=800)
    ap.add_argument("--moves-per-round", type=int, default=4000)
    ap.add_argument("--t-min", type=float, default=2e-4)
    ap.add_argument("--t-max", type=float, default=4e-2)
    ap.add_argument("--pressure", type=float, default=12.0)
    ap.add_argument("--slack", type=float, default=0.030)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=202620)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rows = {r["n"]: r for r in load_gap_table(store)}
    targets = [rows[int(x)] for x in args.targets.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    start_score = store.summary()["total_score"]
    total_accepted = 0
    won_ns: list[int] = []

    print(
        f"================ GPU PT-SA v2 (L1+NPT+AutoLadder) ({len(targets)} targets | {args.islands}x{args.temps} reps, "
        f"{args.rounds}x{args.moves_per_round} moves | start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    for ti, r in enumerate(targets, 1):
        n = r["n"]
        print(f"\n[{ti:2d}/{len(targets)}] n={n:4d} cur={r['L_ours']:.6f} board={r['L_board']:.6f} (gap_L={r['gap_L']:.5f})", flush=True)
        replicas, bang = _build_replicas(DEFAULT_STORE_DIR, r, args.islands, args.temps, rng)
        in_bin = SCRATCH / f"pv2_in_{n}.bin"
        out_bin = SCRATCH / f"pv2_out_{n}.bin"
        with in_bin.open("wb") as f:
            f.write(struct.pack(
                "<iiiiiffffffI",
                args.islands, args.temps, n, args.rounds, args.moves_per_round,
                args.t_min, args.t_max, 1.00012, bang, args.pressure, args.slack,
                (args.seed + n * 137) & 0xFFFFFFFF,
            ))
            for Li, Lm, xs, ys, ts, _ in replicas:
                f.write(struct.pack("<ff", float(Li), float(Lm)))
                f.write(xs.tobytes()); f.write(ys.tobytes()); f.write(ts.tobytes())

        res = subprocess.run([str(PV2_BIN), str(in_bin), str(out_bin)], env=_gpu_env(), capture_output=True, text=True, check=True)
        print(f"  {res.stdout.strip()}", flush=True)

        outs = []
        with out_bin.open("rb") as f:
            for b in range(args.islands * args.temps):
                bL, bE, bov = struct.unpack("<fff", f.read(12))
                xs = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
                ys = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
                ts = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
                outs.append({"b": b, "L_est": float(bL), "E": float(bE), "max_ov": float(bov), "x": xs, "y": ys, "t": ts, "tag": replicas[b][5]})

        by_fam: dict[str, list] = {}
        for o in outs:
            if math.isfinite(o["max_ov"]) and o["max_ov"] < 0.06:
                by_fam.setdefault(o["tag"], []).append(o)
        kept = []
        finfo = []
        for fam, lst in sorted(by_fam.items()):
            lst.sort(key=lambda x: (0 if x["max_ov"] < 1e-4 else 1, x["max_ov"], x["L_est"]))
            finfo.append(f"{fam}: cnt={len(lst)} best_ov={lst[0]['max_ov']:.4f}@L={lst[0]['L_est']:.5f}")
            kept.extend(lst[:12])
        print("  fams:", " | ".join(finfo) if finfo else "NONE < 0.06 ov", flush=True)

        if kept:
            kept.sort(key=lambda x: (0 if x["max_ov"] < 1e-4 else 1, x["max_ov"], x["L_est"]))
            kept = kept[:48]
            in_j = SCRATCH / f"pv2_n{n:04d}.jsonl"
            out_j = SCRATCH / f"pv2_wins_n{n:04d}.jsonl"
            if out_j.exists():
                out_j.unlink()
            with in_j.open("w", encoding="utf-8") as jf:
                for k in kept:
                    xs, ys, ts = k["x"].astype(np.float64), k["y"].astype(np.float64), k["t"].astype(np.float64)
                    jf.write(json.dumps({
                        "n": int(n),
                        "L_est": float(k["L_est"]) + 0.01 * float(k["max_ov"]),
                        "source": f"pv2_{k['tag']}_b{k['b']}",
                        "squares": [{"x": f"{xs[i]:.17g}", "y": f"{ys[i]:.17g}", "angle": f"{ts[i]:.17g}"} for i in range(n)],
                    }, separators=(",", ":")) + "\n")
            sres = subprocess.run(
                [str(RUST_BIN), "slp-compact-jsonl", "--store", str(DEFAULT_STORE_DIR), "--in-jsonl", str(in_j), "--out-jsonl", str(out_j), "--top-k", str(len(kept)), "--threads", str(args.threads)],
                env=_gpu_env(), capture_output=True, text=True,
            )
            for ln in (sres.stdout + "\n" + sres.stderr).splitlines():
                if ln.strip():
                    print(f"  [slp] {ln}", flush=True)
            if out_j.exists() and out_j.stat().st_size > 0:
                rep = store.ingest_jsonl(out_j, workers=16, require_float64_roundtrip=True)
                if rep["invalid"] > 0:
                    raise RuntimeError(f"ABORT: PT-SA v2 invalid={rep['invalid']} on n={n}")
                if rep["accepted"] > 0:
                    total_accepted += int(rep["accepted"])
                    won_ns.append(n)
                    print(f"  *** WIN n={n}: accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f} ***", flush=True)

        print(format_progress_bar(ti, len(targets), time.time() - t0, total_accepted, store.summary()["total_score"]), flush=True)

    end_score = store.summary()["total_score"]
    print(
        f"\nPT-SA v2 DONE in {_fmt_dur(time.time() - t0)} | accepted={total_accepted} won={sorted(set(won_ns))} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
