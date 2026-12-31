#!/usr/bin/env python3
"""Cycle 15 thin orchestrator: GPU Soft-Melt Continuation (RTX 5060 Ti) + Rust zero-inflation HiGHS SLP."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.store import BestStore  # type: ignore

TOP50 = 22.0321402157
SMLT_MAGIC = 0x534D4C54


def load_board(path: Path) -> dict[int, float]:
    with open(path) as f:
        bl = json.load(f)
    if isinstance(bl, list):
        if isinstance(bl[0], dict):
            return {int(d["n"]): float(d["L"]) for d in bl}
        return {i + 1: float(v) for i, v in enumerate(bl)}
    return {int(k): float(v) for k, v in bl.items()}


def load_manifest(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def load_norm(store_dir: Path, n: int) -> tuple[float, list[tuple[float, float, float]]]:
    p = json.load(open(store_dir / f"n_{n:04d}.json"))
    L = float(p["L_str"])
    sq = p["squares"]
    pts = []
    minx = miny = 1e9
    for s in sq:
        x, y, a = float(s["x"]), float(s["y"]), float(s["angle"])
        he = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
        minx = min(minx, x - he)
        miny = min(miny, y - he)
        pts.append((x, y, a))
    return L, [(x - minx, y - miny, a) for x, y, a in pts]


def find_voids(pts: list[tuple[float, float, float]], L: float, k: int, step: float = 0.55) -> list[tuple[float, float]]:
    cands = []
    n_grid = max(4, int((L - 1.0) / step))
    for iy in range(n_grid + 1):
        py = 0.55 + iy * ((L - 1.1) / n_grid)
        for ix in range(n_grid + 1):
            px = 0.55 + ix * ((L - 1.1) / n_grid)
            md2 = min((px - x) ** 2 + (py - y) ** 2 for x, y, _ in pts)
            cands.append((md2, px, py))
    cands.sort(reverse=True)
    picked: list[tuple[float, float]] = []
    for _, px, py in cands:
        if all((px - qx) ** 2 + (py - qy) ** 2 >= 0.75 ** 2 for qx, qy in picked):
            picked.append((px, py))
            if len(picked) >= k:
                break
    while len(picked) < k:
        picked.append((0.5 * L, 0.5 * L))
    return picked


def scale_to(pts: list[tuple[float, float, float]], L_src: float, L_tgt: float) -> list[tuple[float, float, float]]:
    if L_src <= L_tgt + 1e-6:
        return list(pts)
    sc = (L_tgt - 0.002) / L_src
    return [(x * sc, y * sc, a) for x, y, a in pts]


def build_smlt_seeds(store_dir: Path, n: int, l_tgt: float, out_path: str) -> int:
    rng = random.Random(15000 + n)
    seeds: list[list[tuple[float, float, float]]] = []
    L_cur, pts_cur = load_norm(store_dir, n)
    angles_ins = [0.0, 0.38, -0.38, 0.7854]

    # 16 seeds from (n - 1) + 1 inserted
    if n >= 2:
        L_m1, pts_m1 = load_norm(store_dir, n - 1)
        voids = find_voids(pts_m1, max(L_m1, l_tgt), 16)
        base = scale_to(pts_m1, L_m1, l_tgt)
        for i in range(16):
            vx, vy = voids[i % len(voids)]
            s = list(base)
            s.append((vx, vy, angles_ins[i % len(angles_ins)]))
            seeds.append(s)

    # 16 seeds from (n + 1) - 1 deleted (tilted & boundary first)
    if n <= 999:
        L_p1, pts_p1 = load_norm(store_dir, n + 1)
        base = scale_to(pts_p1, L_p1, l_tgt)
        ranked = []
        for idx, (x, y, a) in enumerate(base):
            ad = abs(((a + math.pi / 4) % (math.pi / 2)) - math.pi / 4)
            bnd = min(x, L_p1 - x, y, L_p1 - y)
            ranked.append((0 if ad > 0.05 else 1, bnd, idx))
        ranked.sort()
        for k in range(16):
            drop_i = ranked[k % len(ranked)][2]
            seeds.append([p for j, p in enumerate(base) if j != drop_i])

    # 16 seeds from cur(n) (8 unshifted + 8 quadrant block-slides)
    base_c = scale_to(pts_cur, L_cur, l_tgt)
    for k in range(8):
        seeds.append(list(base_c))
    half = 0.5 * l_tgt
    for k in range(8):
        q = k % 4
        dx = rng.choice([-0.35, 0.35])
        dy = rng.choice([-0.35, 0.35])
        s = []
        for x, y, a in base_c:
            qi = (1 if x >= half else 0) + (2 if y >= half else 0)
            if qi == q:
                s.append((x + dx, y + dy, a))
            else:
                s.append((x, y, a))
        seeds.append(s)

    # 8 seeds from (n - 2) + 2 inserted
    if n >= 3:
        L_m2, pts_m2 = load_norm(store_dir, n - 2)
        voids = find_voids(pts_m2, max(L_m2, l_tgt), 16)
        base = scale_to(pts_m2, L_m2, l_tgt)
        for i in range(8):
            s = list(base)
            v1 = voids[(2 * i) % len(voids)]
            v2 = voids[(2 * i + 1) % len(voids)]
            s.append((v1[0], v1[1], angles_ins[i % 4]))
            s.append((v2[0], v2[1], angles_ins[(i + 1) % 4]))
            seeds.append(s)

    # 8 seeds from (n + 2) - 2 deleted
    if n <= 998:
        L_p2, pts_p2 = load_norm(store_dir, n + 2)
        base = scale_to(pts_p2, L_p2, l_tgt)
        for i in range(8):
            d1 = rng.randrange(len(base))
            d2 = (d1 + 1 + rng.randrange(len(base) - 1)) % len(base)
            seeds.append([p for j, p in enumerate(base) if j != d1 and j != d2])

    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", SMLT_MAGIC, n, len(seeds)))
        for s in seeds:
            assert len(s) == n
            buf = bytearray()
            for x, y, a in s:
                buf.extend(struct.pack("<fff", float(x), float(y), float(a)))
            f.write(buf)
    return len(seeds)


def ingest_file(store_dir: Path, jsonl_path: str, workers: int = 24) -> tuple[int, int, float]:
    if not os.path.exists(jsonl_path) or os.path.getsize(jsonl_path) == 0:
        return 0, 0, float(load_manifest(store_dir / "manifest.json")["total_score"])
    store = BestStore(str(store_dir))
    res = store.ingest_jsonl(jsonl_path, workers=workers, require_float64_roundtrip=True)
    return int(res.get("improved", 0)), int(res.get("invalid", 0)), float(load_manifest(store_dir / "manifest.json")["total_score"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1501)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--pub-best", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    ap.add_argument("--snowball", action="store_true")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    board = load_board(ROOT / args.pub_best)
    manifest = load_manifest(store_dir / "manifest.json")
    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]

    gpu_bin = str(ROOT / "cuda/gpu_soft_melt")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    start_score = float(manifest["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 15 GPU SOFT-MELT START | targets={len(targets)} rounds={args.rounds} "
        f"keep={args.keep} reps/n={args.rounds * 512} start_score={start_score:.10f} "
        f"(gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for idx, n in enumerate(targets, 1):
        cur_l = float(load_manifest(store_dir / "manifest.json")["puzzles"][str(n)]["L_str"])
        pub_l = board[n]
        l_tgt = pub_l if pub_l < cur_l - 1e-5 else cur_l - 0.001

        init_bin = f"/tmp/c15_init_{n}.bin"
        modf_bin = f"/tmp/c15_out_{n}.bin"
        out_jsonl = f"/tmp/c15_out_{n}.jsonl"
        for p in (init_bin, modf_bin, out_jsonl):
            if os.path.exists(p):
                os.remove(p)

        build_smlt_seeds(store_dir, n, l_tgt, init_bin)
        r_gpu = subprocess.run(
            [
                gpu_bin,
                "--n", str(n),
                "--l-tgt", str(l_tgt),
                "--l-cur", str(cur_l),
                "--rounds", str(args.rounds),
                "--keep", str(args.keep),
                "--seed", str(args.seed + idx * 131),
                "--init-bin", init_bin,
                "--out", modf_bin,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_gpu.returncode != 0:
            print(f"ERROR: gpu_soft_melt failed on n={n} rc={r_gpu.returncode}", flush=True)
            return r_gpu.returncode

        r_prom = subprocess.run(
            [
                rust_bin,
                "rect-forge-promote",
                "--in-bin", modf_bin,
                "--store", str(store_dir),
                "--target-n", str(n),
                "--copies", "1",
                "--u-cols", "0",
                "--k-rows", "0",
                "--w-tgt", str(l_tgt),
                "--threads", str(args.threads),
                "--clearance", str(args.clearance),
                "--skip-rect",
                "--out-jsonl", out_jsonl,
            ],
            env=env,
            cwd=str(ROOT),
        )
        if r_prom.returncode != 0:
            print(f"ERROR: rect-forge-promote --skip-rect failed on n={n} rc={r_prom.returncode}", flush=True)
            return r_prom.returncode

        bw, bi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += bw
        total_invalid += bi
        pct = 100.0 * idx / len(targets)
        print(
            f"STATUS {fmt_bar(idx, len(targets))} {pct:5.1f}% | {idx}/{len(targets)} "
            f"elapsed={time.time() - t0:.1f}s wins={total_wins} invalid={total_invalid} "
            f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )
        if bi > 0:
            print(f"ABORT: invalid={bi} detected during official certification!", flush=True)
            return 2

    if args.snowball and total_wins > 0:
        print(f"\nSNOWBALL START (wins={total_wins}) -> closure + graft-milp", flush=True)
        cl_jsonl = "/tmp/c15_snowball_closure.jsonl"
        if os.path.exists(cl_jsonl):
            os.remove(cl_jsonl)
        subprocess.run([rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl], env=env, cwd=str(ROOT), check=True)
        cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
        total_wins += cw
        total_invalid += ci
        print(f"SNOWBALL CLOSURE | wins={cw} invalid={ci} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}", flush=True)
        if ci > 0:
            return 2

    delta = cur_score - start_score
    print(
        f"\nCYCLE 15 GPU SOFT-MELT DONE in {time.time() - t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta_score={delta:+.6e} score={cur_score:.10f} "
        f"gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
