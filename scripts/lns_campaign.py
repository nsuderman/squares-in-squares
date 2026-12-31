#!/usr/bin/env python3
"""Cycle 3: GPU Parallel Pocket LNS (RTX 5060 Ti) -> Rust HiGHS IPM-SLP -> Snowball.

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
from sync_and_harvest import refresh_gap_table

LNS_BIN = PROJECT_ROOT / "cuda" / "gpu_lns"


def _dom_angle(dt: np.ndarray) -> float:
    a = ((dt + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    t = np.abs(a[np.abs(a) > 0.05])
    return float(np.median(t)) if len(t) >= 4 else 0.41


def _find_seam_indices(xs: np.ndarray, ys: np.ndarray, ts: np.ndarray) -> np.ndarray:
    a = ((ts + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    tilt = np.abs(a) > 0.04
    up = ~tilt
    if not np.any(tilt) or not np.any(up):
        return np.arange(len(xs))
    tx, ty = xs[tilt], ys[tilt]
    ux, uy = xs[up], ys[up]
    # Squares close to the opposite orientation group
    d2_t = ((tx[:, None] - ux[None, :]) ** 2 + (ty[:, None] - uy[None, :]) ** 2).min(axis=1)
    d2_u = ((ux[:, None] - tx[None, :]) ** 2 + (uy[:, None] - ty[None, :]) ** 2).min(axis=1)
    ti_idx = np.where(tilt)[0][d2_t < 2.2 * 2.2]
    ui_idx = np.where(up)[0][d2_u < 2.2 * 2.2]
    seam = np.concatenate([ti_idx, ui_idx])
    return seam if len(seam) >= 4 else np.where(tilt)[0]


def _build_pockets(
    store_dir: Path,
    target: dict[str, Any],
    batch: int,
    rng: np.random.Generator,
) -> list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]]:
    n = target["n"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    L_min = max(math.sqrt(n) + 1e-4, L_board - 0.002)

    bx, by, bt, bL = load_packing_centered(store_dir, n)
    np1 = load_packing_centered(store_dir, n + 1) if n < 1000 else None
    bang = _dom_angle(bt)
    seam_idx = _find_seam_indices(bx, by, bt)
    tilt_idx = np.where(np.abs(bt) > 0.035)[0]
    if len(tilt_idx) < 4:
        tilt_idx = np.arange(n)

    n_seam = int(batch * 0.35)
    n_shuf = int(batch * 0.35)
    n_del1 = batch - n_seam - n_shuf

    items = []
    # 1. Seam pockets (35%): flip angles / curved fan inside pocket around tilted-upright seam
    for i in range(n_seam):
        L0 = L_cur + float(rng.uniform(-0.0025, 0.0050))
        sc = L0 / bL
        cx_i = int(rng.choice(seam_idx))
        rad = float(rng.uniform(2.2, 5.0))
        px, py = bx[cx_i] * sc, by[cx_i] * sc
        xs, ys, ts = bx * sc, by * sc, bt.copy()
        d2 = (xs - px) ** 2 + (ys - py) ** 2
        mob = d2 <= rad * rad
        pin = (~mob).astype(np.float32)
        mode = i % 3
        if mode == 0:
            # Flip angle sign across pocket
            ts[mob] = -ts[mob] + rng.uniform(-0.08, 0.08, int(mob.sum()))
        elif mode == 1:
            # Snap upright <-> tilted inside pocket
            cur_m = ts[mob]
            ts[mob] = np.where(np.abs(cur_m) < 0.04, rng.choice([bang, -bang], size=int(mob.sum())), 0.0) + rng.uniform(-0.08, 0.08, int(mob.sum()))
        else:
            # Curved fan tilt gradient inside pocket
            ts[mob] += rng.uniform(-0.22, 0.22) + 0.14 * ((ys[mob] - py) / max(1.0, rad))
        xs[mob] += rng.uniform(-0.15, 0.15, int(mob.sum()))
        ys[mob] += rng.uniform(-0.15, 0.15, int(mob.sum()))
        items.append((L0, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pin, "lns_seam"))

    # 2. Pocket shuffle / local teleport (35%): permute positions + reset angles inside pocket
    for i in range(n_shuf):
        L0 = L_cur + float(rng.uniform(-0.0025, 0.0050))
        sc = L0 / bL
        cx_i = int(rng.choice(tilt_idx))
        rad = float(rng.uniform(2.4, 5.2))
        px, py = bx[cx_i] * sc, by[cx_i] * sc
        xs, ys, ts = bx * sc, by * sc, bt.copy()
        d2 = (xs - px) ** 2 + (ys - py) ** 2
        mob_idx = np.where(d2 <= rad * rad)[0]
        pin = np.ones(n, dtype=np.float32)
        pin[mob_idx] = 0.0
        if len(mob_idx) >= 2:
            perm = rng.permutation(len(mob_idx))
            xs[mob_idx] = xs[mob_idx[perm]] + rng.uniform(-0.10, 0.10, len(mob_idx))
            ys[mob_idx] = ys[mob_idx[perm]] + rng.uniform(-0.10, 0.10, len(mob_idx))
            ts[mob_idx] = rng.choice([0.0, bang, -bang], size=len(mob_idx)) + rng.uniform(-0.08, 0.08, len(mob_idx))
        items.append((L0, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pin, "lns_shuf"))

    # 3. Delete-1 Hole-Collapse pockets (30%)
    if np1 is not None:
        nx, ny, nt, nL = np1
        ntilt = np.where(np.abs(nt) > 0.03)[0]
        corners = np.argsort(-(nx * nx + ny * ny))[: max(8, n // 10)]
        pool = np.unique(np.concatenate([ntilt, corners])) if len(ntilt) > 0 else np.arange(n + 1)
        for i in range(n_del1):
            rm = int(rng.choice(pool))
            hx, hy = nx[rm], ny[rm]
            km = np.ones(n + 1, dtype=bool)
            km[rm] = False
            L0 = float(rng.uniform(L_board + 0.001, L_cur + 0.004))
            sc = L0 / nL
            xs, ys, ts = nx[km] * sc, ny[km] * sc, nt[km].copy()
            rad = float(rng.uniform(2.5, 5.5))
            d2 = (xs - hx * sc) ** 2 + (ys - hy * sc) ** 2
            mob = d2 <= rad * rad
            pin = (~mob).astype(np.float32)
            xs[mob] += rng.uniform(-0.12, 0.12, int(mob.sum()))
            ys[mob] += rng.uniform(-0.12, 0.12, int(mob.sum()))
            ts[mob] += rng.uniform(-0.18, 0.18, int(mob.sum()))
            items.append((L0, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), pin, "lns_del1"))
    else:
        while len(items) < batch:
            items.append(items[len(items) % n_seam])

    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=str, default="229,266,305,401,585,797")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--s1", type=int, default=16000)
    ap.add_argument("--s2", type=int, default=14000)
    ap.add_argument("--stages", type=int, default=28)
    ap.add_argument("--k-pin", type=float, default=35.0)
    ap.add_argument("--temp", type=float, default=0.030)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=202630)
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
        f"================ GPU PARALLEL POCKET LNS ({len(targets)} targets | batch={args.batch} "
        f"s={args.s1}+{args.s2} stg={args.stages} | start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    for ti, r in enumerate(targets, 1):
        n = r["n"]
        print(f"\n[{ti:2d}/{len(targets)}] n={n:4d} cur={r['L_ours']:.6f} board={r['L_board']:.6f} (gap_L={r['gap_L']:.5f})", flush=True)
        items = _build_pockets(DEFAULT_STORE_DIR, r, args.batch, rng)
        in_bin = SCRATCH / f"lns_in_{n}.bin"
        out_bin = SCRATCH / f"lns_out_{n}.bin"
        with in_bin.open("wb") as f:
            f.write(struct.pack("<iiiiifffI", len(items), n, args.s1, args.s2, args.stages, args.k_pin, args.temp, 1.00012, (args.seed + n * 193) & 0xFFFFFFFF))
            for Li, Lm, xs, ys, ts, pin, _ in items:
                f.write(struct.pack("<ff", float(Li), float(Lm)))
                f.write(xs.tobytes()); f.write(ys.tobytes()); f.write(ts.tobytes()); f.write(pin.tobytes())

        res = subprocess.run([str(LNS_BIN), str(in_bin), str(out_bin)], env=_gpu_env(), capture_output=True, text=True, check=True)
        print(f"  {res.stdout.strip()}", flush=True)

        outs = []
        with out_bin.open("rb") as f:
            for idx, item in enumerate(items):
                oL, oov = struct.unpack("<ff", f.read(8))
                xs = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
                ys = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
                ts = np.frombuffer(f.read(4 * n), dtype=np.float32).copy()
                outs.append({"idx": idx, "L_est": float(oL), "max_ov": float(oov), "x": xs, "y": ys, "t": ts, "source": item[6]})

        by_fam: dict[str, list] = {}
        for o in outs:
            if math.isfinite(o["max_ov"]) and math.isfinite(o["L_est"]) and o["max_ov"] < 0.06:
                by_fam.setdefault(o["source"], []).append(o)
        kept = []
        finfo = []
        for fam, lst in sorted(by_fam.items()):
            lst.sort(key=lambda x: (0 if x["max_ov"] < 1e-4 else 1, x["max_ov"], x["L_est"]))
            finfo.append(f"{fam}: cnt={len(lst)} best_ov={lst[0]['max_ov']:.5f}@L={lst[0]['L_est']:.5f}")
            kept.extend(lst[:16])
        print("  fams:", " | ".join(finfo) if finfo else "NONE < 0.06 ov", flush=True)

        if kept:
            kept.sort(key=lambda x: (0 if x["max_ov"] < 1e-4 else 1, x["max_ov"], x["L_est"]))
            kept = kept[:48]
            in_j = SCRATCH / f"lns_n{n:04d}.jsonl"
            out_j = SCRATCH / f"lns_wins_n{n:04d}.jsonl"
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
                    raise RuntimeError(f"ABORT: LNS invalid={rep['invalid']} on n={n}")
                if rep["accepted"] > 0:
                    total_accepted += int(rep["accepted"])
                    won_ns.append(n)
                    print(f"  *** WIN n={n}: accepted={rep['accepted']} invalid=0 delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f} ***", flush=True)

        print(format_progress_bar(ti, len(targets), time.time() - t0, total_accepted, store.summary()["total_score"]), flush=True)

    # Post-win snowball
    if won_ns:
        won_ns = sorted(set(won_ns))
        hj = SCRATCH / "lns_hopper.jsonl"
        pj = SCRATCH / "lns_polish.jsonl"
        cj = SCRATCH / "lns_closure.jsonl"
        for jf in (hj, pj, cj):
            if jf.exists():
                jf.unlink()
        for n in won_ns:
            subprocess.run([str(RUST_BIN), "hopper", "--store", str(DEFAULT_STORE_DIR), "--n", str(n), "--seconds", "60", "--out-jsonl", str(hj), "--threads", str(args.threads)], env=_gpu_env())
        if hj.exists() and hj.stat().st_size > 0:
            hr = store.ingest_jsonl(hj, workers=16, require_float64_roundtrip=True)
            if hr["invalid"] > 0:
                raise RuntimeError(f"ABORT: LNS hopper invalid={hr['invalid']}")
            total_accepted += int(hr["accepted"])
        subprocess.run([str(RUST_BIN), "slp-polish", "--store", str(DEFAULT_STORE_DIR), "--ns", ",".join(map(str, won_ns)), "--out-jsonl", str(pj), "--threads", str(args.threads)], env=_gpu_env())
        if pj.exists() and pj.stat().st_size > 0:
            pr = store.ingest_jsonl(pj, workers=16, require_float64_roundtrip=True)
            if pr["invalid"] > 0:
                raise RuntimeError(f"ABORT: LNS polish invalid={pr['invalid']}")
            total_accepted += int(pr["accepted"])
        subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(cj), "--polish-wins"], env=_gpu_env())
        if cj.exists() and cj.stat().st_size > 0:
            cr = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
            if cr["invalid"] > 0:
                raise RuntimeError(f"ABORT: LNS closure invalid={cr['invalid']}")
            total_accepted += int(cr["accepted"])
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
        refresh_gap_table(store)

    end_score = store.summary()["total_score"]
    print(
        f"\nLNS DONE in {_fmt_dur(time.time() - t0)} | accepted={total_accepted} won={sorted(set(won_ns))} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
