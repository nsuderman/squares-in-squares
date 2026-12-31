#!/usr/bin/env python3
"""Cycle 7 thin orchestrator: GPU Exact-SAT Thermal Inflation Crystallizer (RTX 5060 Ti ONLY)."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from squares.store import BestStore, DEFAULT_STORE_DIR  # noqa: E402

TOP50 = 22.0321402157
CUDA_BIN = ROOT / "cuda" / "gpu_ls_inflate"
SOLVER_BIN = ROOT / "rust" / "target" / "release" / "squares-solver"
STORE_DIR = DEFAULT_STORE_DIR
BEST_JSON = ROOT / "public_cache" / "jonathan1506" / "joegun-squares-packings" / "best.json"
STATUS_FILE = ROOT / "logs" / "ls_inflate_status.txt"
GATE_TARGETS = [229, 239, 266, 303]
SANITY_OPTS = {5: 2.70710678, 11: 3.87708359, 17: 4.67553009}


def gpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    return env


def status_bar(done: int, total: int, elapsed: float, wins: int, score: float) -> str:
    frac = done / max(1, total)
    filled = int(round(20 * frac))
    bar = "█" * filled + "░" * (20 - filled)
    em, es = divmod(int(elapsed), 60)
    eta = (elapsed / done * (total - done)) if done > 0 else 0.0
    hm, hs = divmod(int(eta), 60)
    gap = score - TOP50
    line = (
        f"STATUS [{bar}] {done:3d}/{total:3d} ({100*frac:5.1f}%) | "
        f"elapsed {em}m{es:02d}s | ETA {hm}m{hs:02d}s | wins {wins} | "
        f"score {score:.6f} (gap to Top50: {gap:+.6f})"
    )
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(line + "\n")
    return line


def current_score() -> float:
    return float(json.loads((STORE_DIR / "manifest.json").read_text())["total_score"])


def load_board_map() -> dict[int, float]:
    best = json.loads(BEST_JSON.read_text())
    return {i + 1: float(v) for i, v in enumerate(best)}


def load_full_targets(limit: int = 24) -> list[int]:
    man = json.loads((STORE_DIR / "manifest.json").read_text())
    bmap = load_board_map()
    rows = []
    for n in range(200, 481):
        cur_l = float(man["puzzles"][str(n)]["L_str"])
        b_l = bmap.get(n)
        if b_l is not None and cur_l - b_l > 1e-5:
            rows.append(((cur_l - b_l) / math.sqrt(n), n))
    rows.sort(reverse=True)
    return [n for _, n in rows[:limit]]


def load_store_xy(n: int) -> tuple[float, list[float], list[float], list[float]]:
    d = json.loads((STORE_DIR / f"n_{n:04d}.json").read_text())
    sq = sorted(d["squares"], key=lambda s: s["square_id"])
    xs = [float(s["x"]) for s in sq]
    ys = [float(s["y"]) for s in sq]
    ts = [float(s["angle"]) for s in sq]
    # Shift to [0, L]^2
    xmin = min(x - 0.5 * (abs(math.cos(t)) + abs(math.sin(t))) for x, t in zip(xs, ts))
    ymin = min(y - 0.5 * (abs(math.cos(t)) + abs(math.sin(t))) for y, t in zip(ys, ts))
    return float(d["L_str"]), [x - xmin for x in xs], [y - ymin for y in ys], ts


def write_seeds_bin(
    path: Path,
    n: int,
    num_stages: int,
    sweeps_per_stage: int,
    s_init: float,
    beta_start: float,
    beta_mid: float,
    beta_end: float,
    p_start: float,
    p_end: float,
    base_seed: int,
    replicas: list[tuple[float, float, float, list[float], list[float], list[float], str]],
) -> list[str]:
    tags = []
    with path.open("wb") as f:
        f.write(
            struct.pack(
                "<iiii ffffff I".replace(" ", ""),
                len(replicas), n, num_stages, sweeps_per_stage,
                s_init, beta_start, beta_mid, beta_end, p_start, p_end,
                base_seed & 0xFFFFFFFF,
            )
        )
        for Li, Lf, sovr, xs, ys, ts, tag in replicas:
            tags.append(tag)
            f.write(struct.pack("<fff", Li, Lf, sovr))
            f.write(struct.pack(f"<{n}f", *xs))
            f.write(struct.pack(f"<{n}f", *ys))
            f.write(struct.pack(f"<{n}f", *ts))
    return tags


def read_out_bin(path: Path, num_replicas: int, n: int):
    out = []
    with path.open("rb") as f:
        for b in range(num_replicas):
            bL, bov, fL, fov = struct.unpack("<ffff", f.read(16))
            xs = struct.unpack(f"<{n}f", f.read(4 * n))
            ys = struct.unpack(f"<{n}f", f.read(4 * n))
            ts = struct.unpack(f"<{n}f", f.read(4 * n))
            out.append((bL, bov, fL, fov, xs, ys, ts, b))
    return out


def make_replicas(n: int, cur_l: float, board_l: float, mode: str, seed: int):
    import random
    rng = random.Random(seed)
    reps = []

    if mode == "sanity":
        for _ in range(256):
            Li = board_l + rng.uniform(0.0005, 0.025)
            xs = [rng.uniform(0.4, Li - 0.4) for _ in range(n)]
            ys = [rng.uniform(0.4, Li - 0.4) for _ in range(n)]
            ts = [rng.uniform(-math.pi / 4, math.pi / 4) for _ in range(n)]
            reps.append((Li, max(math.sqrt(n), board_l - 0.01), 0.60, xs, ys, ts, "gas"))
        return reps

    # Gate / Full: 512 diverse inflating crystals spanning pure gas -> wall-nucleated -> oriented fluid -> deep-melted donors
    L_lo = max(math.sqrt(n), board_l - 0.001)
    L_hi = cur_l + 0.008

    # 1. 192 pure random gas (s=0.62)
    for b in range(192):
        Li = L_lo + (L_hi - L_lo) * (b / 191.0)
        xs = [rng.uniform(0.4, Li - 0.4) for _ in range(n)]
        ys = [rng.uniform(0.4, Li - 0.4) for _ in range(n)]
        ts = [rng.uniform(-math.pi / 4, math.pi / 4) for _ in range(n)]
        reps.append((Li, L_lo, 0.62, xs, ys, ts, "ls_gas"))

    # 2. 128 wall-nucleated fluid (s=0.68): upright perimeter ring + random fluid interior
    for b in range(128):
        Li = L_lo + (L_hi - L_lo) * (b / 127.0)
        k = max(2, int(math.floor(Li)))
        xs, ys, ts = [], [], []
        for i in range(k):
            for (x, y) in [(0.5 + i, 0.5), (0.5 + i, Li - 0.5), (0.5, 0.5 + i), (Li - 0.5, 0.5 + i)]:
                if len(xs) < n // 3 and 0.5 <= x <= Li - 0.5 and 0.5 <= y <= Li - 0.5:
                    xs.append(x + rng.uniform(-0.08, 0.08))
                    ys.append(y + rng.uniform(-0.08, 0.08))
                    ts.append(rng.uniform(-0.08, 0.08))
        while len(xs) < n:
            xs.append(rng.uniform(0.8, Li - 0.8))
            ys.append(rng.uniform(0.8, Li - 0.8))
            ts.append(rng.uniform(-math.pi / 4, math.pi / 4))
        reps.append((Li, L_lo, 0.68, xs[:n], ys[:n], ts[:n], "ls_wall"))

    # 3. 96 oriented-band melted fluid (s=0.72)
    for b in range(96):
        Li = L_lo + (L_hi - L_lo) * (b / 95.0)
        ang = math.radians(rng.choice([18.0, 22.0, 25.0, 28.0, 32.0, 45.0])) * rng.choice([-1.0, 1.0])
        frac = rng.uniform(0.25, 0.55)
        horiz = rng.choice([True, False])
        xs, ys, ts = [], [], []
        for _ in range(n):
            x = rng.uniform(0.45, Li - 0.45)
            y = rng.uniform(0.45, Li - 0.45)
            c = (y / Li) if horiz else (x / Li)
            t = (ang + rng.uniform(-0.18, 0.18)) if c < frac else rng.uniform(-0.15, 0.15)
            xs.append(x); ys.append(y); ts.append(t)
        reps.append((Li, L_lo, 0.72, xs, ys, ts, "ls_band"))

    # 4. 96 deep-melted store[n] / store[n+1] (s=0.75)
    _, cur_x, cur_y, cur_t = load_store_xy(n)
    hi_avail = (n + 1 <= 1000) and (STORE_DIR / f"n_{n+1:04d}.json").exists()
    if hi_avail:
        _, hi_x, hi_y, hi_t = load_store_xy(n + 1)
    for b in range(96):
        Li = L_lo + (L_hi - L_lo) * (b / 95.0)
        if hi_avail and (b % 3 == 0):
            drop = rng.randrange(n + 1)
            bx = [hi_x[i] for i in range(n + 1) if i != drop]
            by = [hi_y[i] for i in range(n + 1) if i != drop]
            bt = [hi_t[i] for i in range(n + 1) if i != drop]
            tag = "ls_melt_hi"
        else:
            bx, by, bt = cur_x, cur_y, cur_t
            tag = "ls_melt"
        xs = [min(Li - 0.4, max(0.4, x + rng.uniform(-0.35, 0.35))) for x in bx]
        ys = [min(Li - 0.4, max(0.4, y + rng.uniform(-0.35, 0.35))) for y in by]
        ts = [t + rng.uniform(-0.22, 0.22) for t in bt]
        reps.append((Li, L_lo, 0.75, xs, ys, ts, tag))

    return reps


def emit_top_candidates(results, tags, n: int, out_jsonl: Path, keep_k: int = 48) -> tuple[int, float, float]:
    # Print per-family GPU summary
    by_fam: dict[str, list[tuple[float, float]]] = {}
    for bL, bov, _fL, _fov, _xs, _ys, _ts, b in results:
        by_fam.setdefault(tags[b], []).append((bL, bov))
    parts = []
    for fam in sorted(by_fam):
        vals = by_fam[fam]
        f_ok = sum(1 for _, ov in vals if ov < 0.004)
        best_fam = min(vals, key=lambda t: (0 if t[1] < 0.004 else 1, t[0] if t[1] < 0.004 else t[1]))
        parts.append(f"{fam}:{f_ok}/{len(vals)}(L={best_fam[0]:.4f},ov={best_fam[1]:.1e})")
    print("  families: " + " | ".join(parts), flush=True)

    # Sort: feasible (<0.005) first by best_L, else by (best_ov, best_L)
    results.sort(key=lambda r: (0 if r[1] < 0.005 else 1, r[0] if r[1] < 0.005 else r[1], r[1] if r[1] < 0.005 else r[0]))
    feas = sum(1 for r in results if r[1] < 0.015)
    min_ov = min(r[1] for r in results)
    best_gpu_l = min((r[0] for r in results if r[1] < 0.005), default=results[0][0])

    # Reserve at least 8 slots from each non-melt family if feasible so fresh topologies always reach SLP
    kept = []
    used = set()
    for fam in ["ls_gas", "ls_wall", "ls_band", "ls_melt", "ls_melt_hi"]:
        cnt = 0
        for r in results:
            if tags[r[7]] == fam and r[7] not in used:
                kept.append(r)
                used.add(r[7])
                cnt += 1
                if cnt >= 8:
                    break
    for r in results:
        if len(kept) >= keep_k:
            break
        if r[7] not in used:
            kept.append(r)
            used.add(r[7])
    kept = kept[:keep_k]
    with out_jsonl.open("w") as f:
        for bL, bov, fL, fov, xs, ys, ts, b in kept:
            rec = {
                "n": n,
                "L_est": float(bL),
                "source": tags[b],
                "squares": [
                    {"square_id": i, "x": f"{xs[i]:.10f}", "y": f"{ys[i]:.10f}", "angle": f"{ts[i]:.10f}"}
                    for i in range(n)
                ],
            }
            f.write(json.dumps(rec) + "\n")
    return feas, min_ov, best_gpu_l


def run_slp_and_certify(n: int, raw_jsonl: Path, slp_jsonl: Path, workers: int, threads: int) -> tuple[list[int], int]:
    slp_jsonl.unlink(missing_ok=True)
    proc = subprocess.run(
        [
            str(SOLVER_BIN), "slp-compact-jsonl",
            "--store", str(STORE_DIR),
            "--in-jsonl", str(raw_jsonl),
            "--out-jsonl", str(slp_jsonl),
            "--top-k", "48",
            "--threads", str(threads),
        ],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    slp_ok_cnt = 0
    for line in (proc.stdout + proc.stderr).splitlines():
        if line.strip():
            print("  " + line, flush=True)
        if "gpu-slp WIN" in line or "gpu-slp miss" in line:
            slp_ok_cnt += 1
    if proc.returncode != 0:
        raise RuntimeError(f"slp-compact-jsonl failed on n={n}")
    if not slp_jsonl.exists() or slp_jsonl.stat().st_size == 0:
        return [], slp_ok_cnt

    before_man = json.loads((STORE_DIR / "manifest.json").read_text())["puzzles"]
    res = BestStore(STORE_DIR).ingest_jsonl(slp_jsonl, workers=workers, require_float64_roundtrip=True)
    print(
        f"  CERTIFY n={n}: accepted={res.get('accepted',0)} invalid={res.get('invalid',0)} "
        f"delta={res.get('delta_score',0.0):+.3e} total={res.get('total_score',0.0):.10f}",
        flush=True,
    )
    after_man = json.loads((STORE_DIR / "manifest.json").read_text())["puzzles"]
    won = [
        int(ns) for ns, meta in after_man.items()
        if ns not in before_man or float(meta["L_str"]) < float(before_man[ns]["L_str"]) - 1e-12
    ]
    return sorted(won), slp_ok_cnt


def promote_winner(n: int, threads: int, workers: int) -> None:
    cl_jsonl = ROOT / "scratch" / "ls_closure.jsonl"
    cl_jsonl.unlink(missing_ok=True)
    subprocess.run([str(SOLVER_BIN), "closure", "--store", str(STORE_DIR), "--out-jsonl", str(cl_jsonl)], check=True, cwd=str(ROOT))
    if cl_jsonl.exists() and cl_jsonl.stat().st_size > 0:
        BestStore(STORE_DIR).ingest_jsonl(cl_jsonl, workers=workers, require_float64_roundtrip=True)

    hop_jsonl = ROOT / "scratch" / "ls_hopper.jsonl"
    hop_jsonl.unlink(missing_ok=True)
    subprocess.run(
        [str(SOLVER_BIN), "hopper", "--store", str(STORE_DIR), "--n", str(n), "--seconds", "60", "--threads", str(threads), "--seed", str(7000 + n), "--out-jsonl", str(hop_jsonl)],
        check=True, cwd=str(ROOT),
    )
    if hop_jsonl.exists() and hop_jsonl.stat().st_size > 0:
        BestStore(STORE_DIR).ingest_jsonl(hop_jsonl, workers=workers, require_float64_roundtrip=True)


def run_sanity(threads: int) -> None:
    print("================ CYCLE 7 LS-INFLATE SANITY (PURE RANDOM GAS: n=5, 11, 17) ================", flush=True)
    for n, opt in SANITY_OPTS.items():
        seeds_bin = ROOT / "scratch" / f"ls_san_{n}.bin"
        out_bin = ROOT / "scratch" / f"ls_san_{n}_out.bin"
        raw_jsonl = ROOT / "scratch" / f"ls_san_{n}.jsonl"
        slp_jsonl = ROOT / "scratch" / f"ls_san_{n}_slp.jsonl"
        reps = make_replicas(n, opt + 0.25, opt, "sanity", 100 + n)
        tags = write_seeds_bin(seeds_bin, n, 500, 28, 0.60, 15.0, 2500.0, 15000.0, 0.5, 3.0, 100 + n, reps)
        t0 = time.time()
        proc = subprocess.run([str(CUDA_BIN), str(seeds_bin), str(out_bin)], env=gpu_env(), capture_output=True, text=True)
        print(proc.stderr.strip(), flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"gpu_ls_inflate sanity failed on n={n}: {proc.stderr}")
        res = read_out_bin(out_bin, len(reps), n)
        feas, min_ov, best_gpu_l = emit_top_candidates(res, tags, n, raw_jsonl, keep_k=24)
        # Compact directly with slp-compact-jsonl (no store comparison needed — print best_slp_L!)
        slp_jsonl.unlink(missing_ok=True)
        p2 = subprocess.run(
            [str(SOLVER_BIN), "slp-compact-jsonl", "--store", str(STORE_DIR), "--in-jsonl", str(raw_jsonl), "--out-jsonl", str(slp_jsonl), "--top-k", "24", "--threads", str(threads)],
            capture_output=True, text=True, cwd=str(ROOT),
        )
        best_line = [ln for ln in (p2.stdout + p2.stderr).splitlines() if f"n={n:4d}" in ln or f"n= {n}" in ln or f"n={n}" in ln]
        print(f"SANITY n={n:2d}: opt={opt:.6f} feas(<0.015)={feas}/{len(reps)} min_ov={min_ov:.3e} best_gpu_L={best_gpu_l:.6f} dt={time.time()-t0:.1f}s | {best_line[-1] if best_line else ''}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "gate", "full"], default="sanity")
    ap.add_argument("--num-stages", type=int, default=500)
    ap.add_argument("--sweeps", type=int, default=28)
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    if args.mode == "sanity":
        run_sanity(args.threads)
        return

    bmap = load_board_map()
    targets = GATE_TARGETS if args.mode == "gate" else load_full_targets(args.limit)
    t0 = time.time()
    start_score = current_score()
    print(
        f"================ CYCLE 7 LS-INFLATE ({args.mode.upper()}) | targets={len(targets)} | "
        f"reps=512 stages={args.num_stages} sweeps={args.sweeps} | start={start_score:.10f} (gap Top50={start_score-TOP50:+.6f}) ================",
        flush=True,
    )
    print(status_bar(0, len(targets), 0.0, 0, start_score), flush=True)

    all_wins: list[int] = []
    for idx, n in enumerate(targets, 1):
        cur_l, _, _, _ = load_store_xy(n)
        board_l = bmap.get(n, cur_l - 0.005)
        seeds_bin = ROOT / "scratch" / f"ls_{args.mode}_{n}.bin"
        out_bin = ROOT / "scratch" / f"ls_{args.mode}_{n}_out.bin"
        raw_jsonl = ROOT / "scratch" / f"ls_{args.mode}_{n}.jsonl"
        slp_jsonl = ROOT / "scratch" / f"ls_{args.mode}_{n}_slp.jsonl"

        reps = make_replicas(n, cur_l, board_l, args.mode, args.seed + idx * 131)
        tags = write_seeds_bin(
            seeds_bin, n, args.num_stages, args.sweeps,
            0.62, 30.0, 1500.0, 12000.0, 0.5, 3.0, args.seed + idx * 97, reps,
        )
        t_gpu = time.time()
        proc = subprocess.run([str(CUDA_BIN), str(seeds_bin), str(out_bin)], env=gpu_env(), capture_output=True, text=True)
        for line in proc.stderr.splitlines():
            if "GPU 0" in line or "ls_inflate done" in line or "ABORT" in line or "ERROR" in line:
                print(f"  [{n}] {line}", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"gpu_ls_inflate failed on n={n}")

        res = read_out_bin(out_bin, len(reps), n)
        feas, min_ov, best_gpu_l = emit_top_candidates(res, tags, n, raw_jsonl, keep_k=48)
        print(
            f"  [n={n:3d}] cur={cur_l:.6f} board={board_l:.6f} | feas={feas:3d}/512 min_ov={min_ov:.3e} best_gpu_L={best_gpu_l:.6f} gpu_dt={time.time()-t_gpu:.1f}s",
            flush=True,
        )
        won, _ = run_slp_and_certify(n, raw_jsonl, slp_jsonl, args.workers, args.threads)
        if won:
            for wn in won:
                all_wins.append(wn)
                promote_winner(wn, args.threads, args.workers)
        sc = current_score()
        print(status_bar(idx, len(targets), time.time() - t0, len(all_wins), sc), flush=True)
        if sc < TOP50:
            print("TOP50_REACHED! Exporting submissions/latest.csv...", flush=True)
            subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "build_submission.py")], check=True, cwd=str(ROOT))
            return

    end_score = current_score()
    print(
        f"LS-INFLATE {args.mode.upper()} DONE in {time.time()-t0:.1f}s | targets={len(targets)} | "
        f"wins={len(all_wins)} {all_wins} | delta={end_score-start_score:+.3e} | "
        f"score={end_score:.10f} (gap Top50: {end_score-TOP50:+.6f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
