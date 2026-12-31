#!/usr/bin/env python3
"""True Damped Langevin MD + Re-Melt Basin-Hopping Campaign (RTX 5060 Ti).

Batch 1 (Warm Re-Melt, 384 seeds, s_start=0.86, T=0.025, 8k+4k x 6h):
  - lg_donor_sp (128): drop 1 upright border row/col from best on-board k+1..k+4
    donors + 1D strip splice across cut positions (e.g. 260->229, 962->901)
  - lg_del1     (128): delete 1 tilted square from n+1, warm re-melt
  - lg_remelt   (128): current best scaled to L_board+0.010, heavy melt

Batch 2 (Deep Liquid Crystallization, 128 seeds, s_start=0.76, T=0.040, 14k+5k x 4h):
  - lg_global   (128): fat central diamond/band (20-45 deg), L-corner 2-band twin
    nuclei, and unbiased random liquid

Compacts survivors via Rust HiGHS IPM-SLP -> dual-route ingest (`invalid == 0`)
-> post-win hopper + slp-polish + closure cascade -> `submissions/latest.csv`.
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
from scipy.spatial import cKDTree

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
from gpu_fluid_campaign import _make_exact_n_points, run_fluid_batch


def _load_norm_donor(store_dir: Path, dn: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx, dy, dt, _ = load_packing_centered(store_dir, dn)
    a = ((dt + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi
    rr = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    x0 = dx - float((dx - rr).min())
    y0 = dy - float((dy - rr).min())
    L = float(max((x0 + rr).max(), (y0 + rr).max()))
    return L, x0, y0, a, rr


def _gen_donor_splices(
    store_dir: Path,
    rows: list[dict[str, Any]],
    n: int,
    L_cur: float,
    L_board: float,
    rng: np.random.Generator,
    max_out: int = 128,
) -> list:
    k = math.isqrt(n)
    L_min = max(math.sqrt(n), L_board - 0.005)
    L_tgt = L_board + 0.008
    # Find on-board larger donors with dk = kd - k in 1..4 where L_d - dk < L_cur - 0.001
    cands_d = []
    for r in rows:
        dn = r["n"]
        dk = r["k"] - k
        if dn > n and 1 <= dk <= 4 and r["gap_L"] < 3e-4 and (r["L_ours"] - dk) < L_cur - 0.001:
            cands_d.append((r["L_ours"] - dk, dk, dn))
    cands_d.sort()
    top_d = cands_d[:6]
    if not top_d:
        return []

    out = []
    per_d = max(4, max_out // len(top_d))
    for L_new, dk, dn in top_d:
        L_d, x, y, a, rr = _load_norm_donor(store_dir, dn)
        if L_d - 4.0 - dk <= 0.0:
            continue
        made = 0
        for _ in range(per_d * 3):
            if made >= per_d or len(out) >= max_out:
                break
            mode = int(rng.integers(0, 4))
            c = float(rng.uniform(2.0, max(2.1, L_d - 2.0 - dk)))
            if mode == 0:
                bm = (x + rr <= L_new + 0.05)
                xb, yb, ab = x[bm], y[bm], a[bm]
                lo = yb <= c; hi = yb >= c + dk
                xs = np.concatenate([xb[lo], xb[hi]])
                ys = np.concatenate([yb[lo], yb[hi] - dk])
                ts = np.concatenate([ab[lo], ab[hi]])
            elif mode == 1:
                bm = (x - rr >= dk - 0.05)
                xb, yb, ab = x[bm] - dk, y[bm], a[bm]
                lo = yb <= c; hi = yb >= c + dk
                xs = np.concatenate([xb[lo], xb[hi]])
                ys = np.concatenate([yb[lo], yb[hi] - dk])
                ts = np.concatenate([ab[lo], ab[hi]])
            elif mode == 2:
                bm = (y + rr <= L_new + 0.05)
                xb, yb, ab = x[bm], y[bm], a[bm]
                lo = xb <= c; hi = xb >= c + dk
                xs = np.concatenate([xb[lo], xb[hi] - dk])
                ys = np.concatenate([yb[lo], yb[hi]])
                ts = np.concatenate([ab[lo], ab[hi]])
            else:
                bm = (y - rr >= dk - 0.05)
                xb, yb, ab = x[bm], y[bm] - dk, a[bm]
                lo = xb <= c; hi = xb >= c + dk
                xs = np.concatenate([xb[lo], xb[hi] - dk])
                ys = np.concatenate([yb[lo], yb[hi]])
                ts = np.concatenate([ab[lo], ab[hi]])

            if len(xs) > n:
                # Drop squares closest to the splice seam or with most neighbors
                if mode < 2:
                    d_seam = np.abs(ys - c)
                else:
                    d_seam = np.abs(xs - c)
                drop = np.argsort(d_seam)[: len(xs) - n]
                km = np.ones(len(xs), dtype=bool)
                km[drop] = False
                xs, ys, ts = xs[km], ys[km], ts[km]
            elif len(xs) < n:
                if n - len(xs) > 10:
                    continue
                need = n - len(xs)
                ex, ey = _make_exact_n_points(L_new, need, rng)
                xs = np.concatenate([xs, ex + 0.5 * L_new])
                ys = np.concatenate([ys, ey + 0.5 * L_new])
                ts = np.concatenate([ts, np.zeros(need)])
            if len(xs) != n:
                continue
            half = 0.5 * L_new
            xs = np.clip(xs - half + rng.uniform(-0.08, 0.08, n), -half + 0.45, half - 0.45)
            ys = np.clip(ys - half + rng.uniform(-0.08, 0.08, n), -half + 0.45, half - 0.45)
            ts = ts + rng.uniform(-0.06, 0.06, n)
            out.append((min(L_tgt, L_new + 0.008) if L_new > L_board else L_tgt, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), f"lg_donor_{dn}"))
            made += 1
    return out


def build_batches(
    store_dir: Path,
    rows: list[dict[str, Any]],
    target: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[list, list]:
    n = target["n"]
    L_cur = target["L_ours"]
    L_board = target["L_board"]
    L_min = max(math.sqrt(n), L_board - 0.005)
    L_tgt = L_board + 0.008
    half = 0.5 * L_tgt

    # --- Batch 1: Warm Re-Melt (384 seeds) ---
    b1 = _gen_donor_splices(store_dir, rows, n, L_cur, L_board, rng, max_out=128)

    # lg_del1 (128): delete 1 tilted square from n+1
    if n < 1000:
        nx, ny, nt, nL = load_packing_centered(store_dir, n + 1)
        if not (abs(nL - round(nL)) < 1e-6 and np.all(np.abs(nt) < 1e-4)):
            sc = L_tgt / nL
            ntilt = np.where(np.abs(nt) > 0.03)[0]
            pool = ntilt if len(ntilt) > 0 else np.arange(n + 1)
            for _ in range(128):
                rm = int(rng.choice(pool))
                km = np.ones(n + 1, dtype=bool)
                km[rm] = False
                xs = np.clip(nx[km] * sc + rng.uniform(-0.14, 0.14, n), -half + 0.45, half - 0.45)
                ys = np.clip(ny[km] * sc + rng.uniform(-0.14, 0.14, n), -half + 0.45, half - 0.45)
                ts = nt[km] + rng.uniform(-0.10, 0.10, n)
                b1.append((L_tgt, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "lg_del1"))

    # Fill remainder of Batch 1 (to 384) with lg_remelt of current best
    bx, by, bt, bL = load_packing_centered(store_dir, n)
    sc_b = (L_board + 0.010) / bL
    tilt_m = np.abs(bt) > 0.05
    while len(b1) < 384:
        i = len(b1)
        xs = bx * sc_b + rng.uniform(-0.25, 0.25, n)
        ys = by * sc_b + rng.uniform(-0.25, 0.25, n)
        ts = bt.copy()
        if i % 3 == 0:
            # Coherent band tilt ±3..10 deg + noise
            dth = float(rng.uniform(0.05, 0.175)) * (1.0 if i % 2 == 0 else -1.0)
            ts[tilt_m] += dth * np.sign(ts[tilt_m])
            ts += rng.uniform(-0.12, 0.12, n)
        elif i % 3 == 1:
            # Cluster melt around a random tilted square
            c = int(rng.integers(0, n))
            d2 = (xs - xs[c]) ** 2 + (ys - ys[c]) ** 2
            cm = d2 <= (3.5 + 3.0 * rng.random()) ** 2
            ts[cm] += rng.uniform(-0.35, 0.35, int(cm.sum()))
            xs[cm] += rng.uniform(-0.25, 0.25, int(cm.sum()))
            ys[cm] += rng.uniform(-0.25, 0.25, int(cm.sum()))
        else:
            ts += rng.uniform(-0.18, 0.18, n)
        xs = np.clip(xs, -half + 0.45, half - 0.45)
        ys = np.clip(ys, -half + 0.45, half - 0.45)
        b1.append((L_tgt + 0.002, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), "lg_remelt"))

    # --- Batch 2: Deep Liquid Crystallization (128 seeds) ---
    b2 = []
    for i in range(128):
        xs, ys = _make_exact_n_points(L_tgt, n, rng)
        kind = i % 4
        if kind == 0:
            # Fat central diamond/band at 20..45 deg (like n=260!)
            th = math.radians(float(rng.uniform(20.0, 45.0))) * (1.0 if i % 8 < 4 else -1.0)
            rad = float(rng.uniform(0.28, 0.46)) * L_tgt
            in_d = (np.abs(xs) + np.abs(ys) <= rad * 1.4)
            ts = np.where(in_d, th, 0.0) + rng.uniform(-0.08, 0.08, n)
            tag = "lg_g_diam"
        elif kind == 1:
            # 1-band oblique ribbon
            th = math.radians(float(rng.uniform(19.0, 32.0))) * (1.0 if i % 8 < 4 else -1.0)
            a = math.tan(0.45 * abs(th))
            w = float(rng.uniform(6.0, 12.5))
            c_mid = float(rng.uniform(0.35 * L_tgt, 0.70 * L_tgt))
            phi = (xs + half) + a * (ys + half)
            ts = np.where((phi >= c_mid - 0.5 * w) & (phi <= c_mid + 0.5 * w), th, 0.0) + rng.uniform(-0.08, 0.08, n)
            tag = "lg_g_1b"
        elif kind == 2:
            # L-corner 2-band twin nuclei
            th = math.radians(float(rng.uniform(18.0, 28.0)))
            a = math.tan(0.45 * th)
            w1 = float(rng.uniform(6.0, 11.5))
            w2 = float(rng.uniform(6.0, 11.5))
            same = (i % 8 < 4)
            nx, ny = xs + half, ys + half
            in_l = (nx + a * ny <= w1 + 0.5 * a * L_tgt) & (ny >= nx)
            in_b = (ny + a * nx <= w2 + 0.5 * a * L_tgt) & (nx > ny)
            ts = np.zeros(n, dtype=np.float64)
            ts[in_l] = th
            ts[in_b] = th if same else -th
            ts += rng.uniform(-0.08, 0.08, n)
            tag = "lg_g_2b"
        else:
            # Unbiased random liquid
            ts = rng.uniform(-0.78, 0.78, n)
            tag = "lg_g_liq"
        xs = np.clip(xs + rng.uniform(-0.28, 0.28, n), -half + 0.45, half - 0.45)
        ys = np.clip(ys + rng.uniform(-0.28, 0.28, n), -half + 0.45, half - 0.45)
        b2.append((L_tgt + 0.004, L_min, xs.astype(np.float32), ys.astype(np.float32), ts.astype(np.float32), tag))

    return b1[:384], b2


def _anatomy_str(s: dict[str, Any]) -> str:
    ang = np.array([float(q["angle"]) for q in s["squares"]])
    ang = np.degrees(((ang + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi)
    up = int((np.abs(ang) < 2.0).sum())
    pos = ang >= 2.0
    neg = ang <= -2.0
    pm = float(np.median(ang[pos])) if np.any(pos) else 0.0
    nm = float(np.median(ang[neg])) if np.any(neg) else 0.0
    return f"up={up} pos={int(pos.sum())}({pm:+.1f}°) neg={int(neg.sum())}({nm:+.1f}°)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=str, default=None)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    rows = load_gap_table(store)
    rows_by_n = {r["n"]: r for r in rows}
    if args.ns:
        targets = [rows_by_n[int(x)] for x in args.ns.split(",") if x.strip()]
    else:
        targets = sorted([r for r in rows if r["gap_score"] > 1e-6], key=lambda r: -r["gap_score"])[: args.top]

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    start_score = store.summary()["total_score"]
    print(
        f"================ LANGEVIN MD + RE-MELT ({len(targets)} targets, start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    surv_jsonl = SCRATCH / "lg_surv.jsonl"
    wins_jsonl = SCRATCH / "lg_wins.jsonl"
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
            b1, b2 = build_batches(DEFAULT_STORE_DIR, rows, r, rng)
            s1 = run_fluid_batch(n, b1, s1=8000, s2=4000, num_hops=6, temp=0.025, s_start=0.86)
            s2 = run_fluid_batch(n, b2, s1=14000, s2=5000, num_hops=4, temp=0.040, s_start=0.76)

            all_s = s1 + s2
            by_fam: dict[str, list] = {}
            for s in all_s:
                by_fam.setdefault(s["source"], []).append(s)
            kept: list = []
            for fam, flist in by_fam.items():
                flist.sort(key=lambda x: x["L_est"])
                kept.extend(flist[:10])
            kept.sort(key=lambda x: x["L_est"])
            kept = [s for s in kept if s["L_est"] < L_cur + 0.05][:32]
            for s in kept:
                sf.write(json.dumps(s, separators=(",", ":")) + "\n")
            total_kept += len(kept)

            fam_best = {k: (len(v), round(min(x["L_est"] for x in v), 6)) for k, v in sorted(by_fam.items(), key=lambda kv: min(x["L_est"] for x in kv[1]))}
            print(f"    -> feas={len(all_s)}/512 (B1={len(s1)}/384, B2={len(s2)}/128) kept(<+0.05)={len(kept)}", flush=True)
            print(f"    -> per-fam (cnt, best_L): {fam_best}", flush=True)
            if kept:
                print(f"    -> BEST: {kept[0]['L_est']:.6f} ({kept[0]['source']}) [{_anatomy_str(kept[0])}]", flush=True)
            print(format_progress_bar(ti, len(targets), time.time() - t0, total_kept, start_score), flush=True)

    accepted = 0
    won_ns: list[int] = []
    if total_kept > 0:
        print(f"\n--- HiGHS IPM-SLP on {total_kept} Langevin survivors ---", flush=True)
        sres = subprocess.run(
            [str(RUST_BIN), "slp-compact-jsonl", "--store", str(DEFAULT_STORE_DIR), "--in-jsonl", str(surv_jsonl), "--out-jsonl", str(wins_jsonl), "--top-k", "28", "--threads", str(args.threads)],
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
                raise RuntimeError(f"ABORT: Langevin invalid={rep['invalid']}")
            accepted += int(rep["accepted"])
            print(f"[Langevin] Dual-route ingest: accepted={rep['accepted']} invalid={rep['invalid']} delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}", flush=True)

            if won_ns:
                print(f"--- Post-win hopper (30s) + polish harvest on {won_ns} ---", flush=True)
                hj = SCRATCH / "lg_harvest_h.jsonl"
                pj = SCRATCH / "lg_harvest_p.jsonl"
                for jf in (hj, pj):
                    if jf.exists():
                        jf.unlink()
                for n in won_ns:
                    subprocess.run([str(RUST_BIN), "hopper", "--store", str(DEFAULT_STORE_DIR), "--n", str(n), "--seconds", "30", "--out-jsonl", str(hj), "--threads", str(args.threads)], env=_gpu_env())
                if hj.exists() and hj.stat().st_size > 0:
                    hr = store.ingest_jsonl(hj, workers=16, require_float64_roundtrip=True)
                    if hr["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Langevin harvest invalid={hr['invalid']}")
                    accepted += int(hr["accepted"])
                subprocess.run([str(RUST_BIN), "slp-polish", "--store", str(DEFAULT_STORE_DIR), "--ns", ",".join(map(str, won_ns)), "--out-jsonl", str(pj), "--threads", str(args.threads)], env=_gpu_env())
                if pj.exists() and pj.stat().st_size > 0:
                    pr = store.ingest_jsonl(pj, workers=16, require_float64_roundtrip=True)
                    if pr["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Langevin polish invalid={pr['invalid']}")
                    accepted += int(pr["accepted"])
                cj = SCRATCH / "lg_closure.jsonl"
                if cj.exists():
                    cj.unlink()
                subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(cj)], env=_gpu_env())
                if cj.exists() and cj.stat().st_size > 0:
                    cr = store.ingest_jsonl(cj, workers=16, require_float64_roundtrip=True)
                    if cr["invalid"] > 0:
                        raise RuntimeError(f"ABORT: Langevin closure invalid={cr['invalid']}")
                    accepted += int(cr["accepted"])
                store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")

    end_score = store.summary()["total_score"]
    print(
        f"\nLANGEVIN DONE in {_fmt_dur(time.time() - t0)} | total_kept={total_kept} accepted={accepted} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
