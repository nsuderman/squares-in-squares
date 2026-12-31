#!/usr/bin/env python3
"""Cycle 1: GPU Soft-to-Rigid Rounded-Square Continuation (RTX 5060 Ti) + Rust HiGHS IPM-SLP.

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

SR_BIN = PROJECT_ROOT / "cuda" / "gpu_soft_rigid"


def _make_grid(L_box: float, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    inner = max(0.5, L_box - 1.0)
    m = math.ceil(math.sqrt(n))
    step = inner / max(1, m - 1) if m > 1 else 0.0
    xs, ys = [], []
    for iy in range(m):
        for ix in range(m):
            if len(xs) >= n:
                break
            xs.append(-0.5 * inner + ix * step)
            ys.append(-0.5 * inner + iy * step)
    half = 0.5 * inner
    xa = np.clip(np.array(xs) + rng.uniform(-0.18, 0.18, n), -half, half)
    ya = np.clip(np.array(ys) + rng.uniform(-0.18, 0.18, n), -half, half)
    return xa, ya


def _build_batch(
    store_dir: Path,
    target: dict[str, Any],
    batch_per_fam: int,
    rng: np.random.Generator,
    mode: str,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, str]]:
    n = target["n"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    L_min = max(math.sqrt(n) + 1e-4, L_board - 0.004)
    L_init_base = L_board + 0.012
    half = max(0.1, 0.5 * L_init_base - 0.45)

    bx, by, bt, bL = load_packing_centered(store_dir, n)
    np1 = load_packing_centered(store_dir, n + 1) if n < 1000 else None
    tilt = np.abs(bt) > 0.05
    med_ang = float(np.median(np.abs(bt[tilt]))) if np.any(tilt) else 0.41

    items = []
    if mode == "warm":
        # Warm soft-to-rigid melt (b_start=0.25..0.40) from current, (n+1)-1, and curved-fan perturbations
        for i in range(batch_per_fam):
            L0 = L_board + float(rng.uniform(0.001, 0.015))
            sc = L0 / bL
            xs = bx * sc + rng.uniform(-0.18, 0.18, n)
            ys = by * sc + rng.uniform(-0.18, 0.18, n)
            ts = bt.copy()
            # Curved-fan angle gradient across tilted band
            fan = float(rng.uniform(-0.16, 0.16))
            ts[tilt] += fan * (ys[tilt] / max(1.0, half))
            ts += rng.uniform(-0.12, 0.12, n)
            items.append((L0, L_min, np.clip(xs, -half, half).astype(np.float32), np.clip(ys, -half, half).astype(np.float32), ts.astype(np.float32), "sr_cur"))

        if np1 is not None:
            nx, ny, nt, nL = np1
            tilted = np.where(np.abs(nt) > 0.03)[0]
            pool = tilted if len(tilted) > 0 else np.arange(n + 1)
            for i in range(batch_per_fam):
                rm = int(rng.choice(pool))
                km = np.ones(n + 1, dtype=bool)
                km[rm] = False
                L0 = L_board + float(rng.uniform(0.001, 0.015))
                sc = L0 / nL
                xs = np.clip(nx[km] * sc + rng.uniform(-0.18, 0.18, n), -half, half)
                ys = np.clip(ny[km] * sc + rng.uniform(-0.18, 0.18, n), -half, half)
                ts = nt[km] + rng.uniform(-0.14, 0.14, n)
                items.append((L0, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "sr_del1"))

        for i in range(batch_per_fam):
            L0 = L_board + 0.06
            xs, ys = _make_grid(L0, n, rng)
            # Smooth curved-fan 1-band or 2-band angle field (6-20 deg gradient!)
            th0 = math.radians(float(rng.uniform(18.0, 34.0))) * (1.0 if i % 2 == 0 else -1.0)
            dth = math.radians(float(rng.uniform(4.0, 14.0)))
            if i % 3 == 0:
                # Diagonal curved fan (like n=260, 539!)
                coord = (xs + ys) / max(1.0, L0)
                in_band = np.abs(coord) < float(rng.uniform(0.28, 0.55))
                ts = np.where(in_band, th0 + dth * np.sin(math.pi * (xs - ys) / max(1.0, L0)), 0.0)
            elif i % 3 == 1:
                # Vertical curved band (like n=442, 962!)
                c0 = float(rng.uniform(-0.22, 0.22)) * L0
                w = float(rng.uniform(0.32, 0.56)) * L0
                in_band = np.abs(xs - c0) < 0.5 * w
                ts = np.where(in_band, th0 + dth * (ys / max(1.0, half)), 0.0)
            else:
                # Dual L-wall curved fan (like n=797, 976!)
                ts = np.zeros(n)
                m1 = (xs < -0.1 * L0) & (ys > -0.3 * L0)
                m2 = (ys < -0.1 * L0) & (xs > -0.3 * L0)
                ts[m1] = abs(th0) + dth * (ys[m1] / max(1.0, half))
                ts[m2] = -abs(th0) - dth * (xs[m2] / max(1.0, half))
            ts += rng.uniform(-0.08, 0.08, n)
            items.append((L0, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "sr_fan"))
    else:
        # Pure equal-area soft-disk liquid (b_start = 0.00!)
        for i in range(batch_per_fam):
            L0 = L_board + 0.08
            xs, ys = _make_grid(L0, n, rng)
            if i % 2 == 0:
                ts = rng.uniform(-0.785, 0.785, n)
            else:
                ts = rng.choice([0.0, 0.0, med_ang, -med_ang], size=n) + rng.uniform(-0.12, 0.12, n)
            items.append((L0, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "sr_disk"))

    return items


def run_sr_batch(
    n: int,
    items: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, str]],
    total_steps: int,
    num_stages: int,
    b_start: float,
    temp_init: float,
    eff_side: float,
    seed: int,
) -> tuple[str, list[dict[str, Any]]]:
    in_bin = SCRATCH / f"sr_in_{n}.bin"
    out_bin = SCRATCH / f"sr_out_{n}.bin"
    with in_bin.open("wb") as f:
        f.write(struct.pack("<iiiifffI", len(items), n, total_steps, num_stages, b_start, temp_init, eff_side, seed & 0xFFFFFFFF))
        for Li, Lm, xs, ys, ts, _ in items:
            f.write(struct.pack("<ff", float(Li), float(Lm)))
            f.write(xs.tobytes())
            f.write(ys.tobytes())
            f.write(ts.tobytes())

    res = subprocess.run([str(SR_BIN), str(in_bin), str(out_bin)], env=_gpu_env(), capture_output=True, text=True, check=True)
    summary = res.stdout.strip()
    out = []
    with out_bin.open("rb") as f:
        for idx, item in enumerate(items):
            oL, oov = struct.unpack("<ff", f.read(8))
            xs = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
            ys = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
            ts = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
            out.append({"idx": idx, "L_est": float(oL), "max_ov": float(oov), "x": xs, "y": ys, "t": ts, "source": item[5]})
    return summary, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str, default="229,401")
    ap.add_argument("--batch-per-fam", type=int, default=96)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--stages", type=int, default=32)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=202612)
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
        f"================ GPU SOFT-TO-RIGID CONTINUATION ({len(targets)} targets | start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    for ti, r in enumerate(targets, 1):
        n = r["n"]
        L_cur = r["L_ours"]
        L_board = r["L_board"]
        print(f"\n[{ti:2d}/{len(targets)}] n={n:4d} cur={L_cur:.6f} board={L_board:.6f} (gap_L={r['gap_L']:.5f})", flush=True)

        warm_items = _build_batch(DEFAULT_STORE_DIR, r, args.batch_per_fam, rng, "warm")
        s_warm, o_warm = run_sr_batch(n, warm_items, args.steps, args.stages, 0.25, 0.025, 1.00012, args.seed + n * 17)
        print(f"  [warm] {s_warm}", flush=True)

        disk_items = _build_batch(DEFAULT_STORE_DIR, r, args.batch_per_fam, rng, "disk")
        s_disk, o_disk = run_sr_batch(n, disk_items, args.steps + 4000, args.stages + 8, 0.0, 0.035, 1.00012, args.seed + n * 31)
        print(f"  [disk] {s_disk}", flush=True)

        all_o = o_warm + o_disk
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for o in all_o:
            if math.isfinite(o["max_ov"]) and math.isfinite(o["L_est"]) and o["max_ov"] < 0.05:
                by_fam.setdefault(o["source"], []).append(o)

        kept: list[dict[str, Any]] = []
        fam_info = []
        for fam, lst in sorted(by_fam.items()):
            lst.sort(key=lambda x: (0 if x["max_ov"] < 1e-4 else 1, x["max_ov"], x["L_est"]))
            best = lst[0]
            fam_info.append(f"{fam}: cnt={len(lst)} best_L={best['L_est']:.5f}(ov={best['max_ov']:.4f})")
            kept.extend(lst[:12])
        print("  fams:", " | ".join(fam_info) if fam_info else "NONE < 0.05 ov", flush=True)

        if kept:
            kept.sort(key=lambda x: (0 if x["max_ov"] < 1e-4 else 1, x["max_ov"], x["L_est"]))
            kept = kept[:48]
            in_j = SCRATCH / f"sr_in_{n:04d}.jsonl"
            out_j = SCRATCH / f"sr_wins_{n:04d}.jsonl"
            if out_j.exists():
                out_j.unlink()
            with in_j.open("w", encoding="utf-8") as jf:
                for k in kept:
                    xs, ys, ts = k["x"].astype(np.float64), k["y"].astype(np.float64), k["t"].astype(np.float64)
                    jf.write(json.dumps({
                        "n": int(n),
                        "L_est": float(k["L_est"]) + 0.01 * float(k["max_ov"]),
                        "source": f"{k['source']}_{k['idx']}",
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
                    raise RuntimeError(f"ABORT: soft-rigid invalid={rep['invalid']} on n={n}")
                if rep["accepted"] > 0:
                    total_accepted += int(rep["accepted"])
                    won_ns.append(n)
                    print(f"  *** WIN n={n}: accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f} ***", flush=True)

        print(format_progress_bar(ti, len(targets), time.time() - t0, total_accepted, store.summary()["total_score"]), flush=True)

    end_score = store.summary()["total_score"]
    print(
        f"\nSOFT-RIGID DONE in {_fmt_dur(time.time() - t0)} | accepted={total_accepted} won={sorted(set(won_ns))} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
