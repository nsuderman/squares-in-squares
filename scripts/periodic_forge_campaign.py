#!/usr/bin/env python3
"""Cycle 21 Phase 2 orchestrator: GPU Periodic Strip Forge (RTX 5060 Ti) -> Exact Periodic HiGHS LP -> Atlas -> Full-Box Tiler/End-Cap Healer."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.store import BestStore  # type: ignore

TOP50 = 22.0321402157

# 42 curated (px, py, u_rem, g, dy_mode) specs centered on SOTA g=+1 & g=+2 Pythagorean chains!
# m = u_rem + g, unique sr in [0, py-1] with (sr * px) % py == u_rem % py, w_int = (u_rem - sr * px) // py.
SPECS_36: list[tuple[int, int, int, int, int]] = [
    # Family 1: Ultra-low f (< 0.50, k^2+1 targets!) — g=1, py=5..8, sr ≈ py/2, dy=1 & dy=0
    (1, 5, 52, 1, 1), (1, 5, 47, 1, 1), (1, 5, 57, 1, 1), (1, 5, 52, 1, 0), (1, 5, 47, 1, 0),
    (1, 6, 57, 1, 1), (1, 6, 63, 1, 1), (1, 6, 51, 1, 1), (1, 6, 57, 1, 0), (1, 6, 63, 1, 0),
    (1, 7, 59, 1, 1), (1, 7, 52, 1, 1), (1, 7, 59, 1, 0), (1, 8, 60, 1, 1), (1, 8, 60, 1, 0),
    # Family 2: Mid-low f (0.48..0.65) — g=1, py=4 (28.07 deg) & py=3 (36.87 deg)
    (1, 4, 42, 1, 1), (1, 4, 38, 1, 1), (1, 4, 34, 1, 1), (1, 4, 46, 1, 1),
    (1, 4, 42, 1, 0), (1, 4, 38, 1, 0), (1, 4, 34, 1, 0),
    (1, 3, 22, 1, 0), (1, 3, 25, 1, 0), (1, 3, 28, 1, 0), (1, 3, 19, 1, 0),
    (1, 3, 22, 1, 1), (1, 3, 25, 1, 1), (1, 3, 28, 1, 1),
    # Family 3: Higher-gain Top-35 gap crystals (f in [0.58, 0.76]) — g=1 py=2, g=2 py=5..7, oblique (2,5),(2,7)
    (1, 2, 13, 1, 0), (1, 2, 15, 1, 0), (1, 2, 17, 1, 0), (1, 2, 13, 1, 1), (1, 2, 15, 1, 1),
    (1, 5, 52, 2, 1), (1, 5, 47, 2, 0), (1, 6, 57, 2, 1), (1, 6, 57, 2, 0), (1, 7, 59, 2, 1),
    (2, 5, 36, 1, 0), (2, 5, 41, 1, 1), (2, 7, 50, 1, 1),
]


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


def ingest_file(store_dir: Path, jsonl_path: str, workers: int = 24) -> tuple[int, int, float]:
    jp = Path(jsonl_path)
    if not jp.exists() or jp.stat().st_size == 0:
        return 0, 0, float(load_manifest(store_dir / "manifest.json")["total_score"])
    store = BestStore(store_dir)
    res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
    return int(res.get("accepted", 0)), int(res.get("invalid", 0)), float(load_manifest(store_dir / "manifest.json")["total_score"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="797,585,685,914,979,632,229,738,401,851,449,584,901,842,962")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--keep", type=int, default=48)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=2101)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--pub-best", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--atlas", default="scratch/periodic_atlas.json")
    ap.add_argument("--snowball", action="store_true")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    pub_best_path = ROOT / args.pub_best
    atlas_path = ROOT / args.atlas
    board = load_board(pub_best_path)
    targets = [int(x.strip()) for x in args.ns.split(",") if x.strip()]

    gpu_pstr = str(ROOT / "cuda/gpu_periodic_forge")
    gpu_cav = str(ROOT / "cuda/gpu_cavity_forge")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    t0 = time.time()
    all_crystals: list[dict] = []
    print(f"CYCLE 21 PERIODIC STRIP ATLAS START | specs={len(SPECS_36)} rounds={args.rounds} keep={args.keep}", flush=True)

    for idx, (px, py, u_rem, g, dy) in enumerate(SPECS_36, 1):
        sr = next(s for s in range(py) if (s * px) % py == u_rem % py)
        w = (u_rem - sr * px) // py
        m = u_rem + g
        if m > 64 or w <= 0:
            continue
        pstr_bin = f"/tmp/c21_pstr_{idx}.bin"
        lp_json = f"/tmp/c21_lp_{idx}.json"
        for p in (pstr_bin, lp_json):
            if os.path.exists(p):
                os.remove(p)
        w_init = float(w) + float(g) / float(py) + 0.38
        r_gpu = subprocess.run(
            [
                gpu_pstr,
                "--px", str(px), "--py", str(py), "--w", str(w), "--sr", str(sr), "--m", str(m),
                "--dy-mode", str(dy), "--w-init", f"{w_init:.3f}",
                "--rounds", str(args.rounds), "--keep", str(args.keep),
                "--seed", str(args.seed + idx * 173), "--out", pstr_bin,
            ],
            env=env, cwd=str(ROOT),
        )
        if r_gpu.returncode != 0:
            print(f"ERROR gpu_periodic_forge spec {(px, py, u_rem, g, dy)} rc={r_gpu.returncode}", flush=True)
            return r_gpu.returncode

        r_lp = subprocess.run(
            [rust_bin, "periodic-compact", "--in-bin", pstr_bin, "--out-json", lp_json, "--threads", str(args.threads)],
            env=env, cwd=str(ROOT),
        )
        if r_lp.returncode == 0 and os.path.exists(lp_json):
            crys = json.loads(Path(lp_json).read_text(encoding="utf-8"))
            all_crystals.extend(crys)
        if idx % 6 == 0 or idx == len(SPECS_36):
            print(
                f"ATLAS {fmt_bar(idx, len(SPECS_36))} {100.0*idx/len(SPECS_36):5.1f}% | "
                f"{idx}/{len(SPECS_36)} certified_cells={len(all_crystals)} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    # Deduplicate Pareto-best crystals per (px, py, w_int, m, dy_mode)
    best_by_key: dict[tuple, dict] = {}
    for c in all_crystals:
        key = (c["px"], c["py"], c["w_int"], c["m"], c["dy_mode"], c["sr"])
        if key not in best_by_key or c["w_min"] < best_by_key[key]["w_min"]:
            best_by_key[key] = c
    atlas = sorted(best_by_key.values(), key=lambda c: (-c["gain_per_row"], c["f_min"]))
    atlas_path.parent.mkdir(parents=True, exist_ok=True)
    atlas_path.write_text(json.dumps(atlas), encoding="utf-8")
    print(f"\nATLAS SAVED: {len(atlas)} unique certified periodic crystals -> {atlas_path}", flush=True)
    for c in atlas[:12]:
        print(f"  P=({c['px']:2d},{c['py']}) w={c['w_int']:2d} m={c['m']:2d} dy={c['dy_mode']} g={c['gain']} g/r={c['gain_per_row']:.3f} f_min={c['f_min']:.5f}", flush=True)

    # Phase 2B: Tile into target gap boxes + MILP refill + GPU end-cap heal + HiGHS SLP
    cav_dir = Path("/tmp/c21_cavs")
    cav_dir.mkdir(parents=True, exist_ok=True)
    for f in cav_dir.glob("*.bin"):
        f.unlink()

    subprocess.run(
        [
            rust_bin, "periodic-promote",
            "--atlas", str(atlas_path),
            "--store", str(store_dir),
            "--pub-best", str(pub_best_path),
            "--ns", ",".join(map(str, targets)),
            "--out-cav-dir", str(cav_dir),
            "--threads", str(args.threads),
        ],
        env=env, cwd=str(ROOT), check=True,
    )

    start_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    for idx, n in enumerate(targets, 1):
        cav_bin = cav_dir / f"cav_{n}.bin"
        if not cav_bin.exists():
            continue
        cur_l = float(load_manifest(store_dir / "manifest.json")["puzzles"][str(n)]["L_str"])
        pub_l = board[n]
        l_tgt = pub_l if pub_l < cur_l - 1e-5 else cur_l - 0.001
        modf_bin = f"/tmp/c21_out_{n}.bin"
        out_jsonl = f"/tmp/c21_out_{n}.jsonl"
        for p in (modf_bin, out_jsonl):
            if os.path.exists(p):
                os.remove(p)

        subprocess.run(
            [gpu_cav, "--in", str(cav_bin), "--rounds", "6", "--keep", "64", "--seed", str(args.seed + 5000 + idx), "--out", modf_bin],
            env=env, cwd=str(ROOT), check=True,
        )
        subprocess.run(
            [
                rust_bin, "rect-forge-promote",
                "--in-bin", modf_bin, "--store", str(store_dir),
                "--target-n", str(n), "--copies", "1", "--u-cols", "0", "--k-rows", "0",
                "--w-tgt", str(l_tgt), "--threads", str(args.threads),
                "--skip-rect", "--out-jsonl", out_jsonl,
            ],
            env=env, cwd=str(ROOT), check=True,
        )
        bw, bi, cur_score = ingest_file(store_dir, out_jsonl, workers=args.threads)
        total_wins += bw
        total_invalid += bi
        print(
            f"PROMO {fmt_bar(idx, len(targets))} {100.0*idx/len(targets):5.1f}% | n={n} "
            f"wins={total_wins} invalid={total_invalid} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )
        if bi > 0:
            print(f"ABORT: invalid={bi}", flush=True)
            return 2

    if args.snowball and total_wins > 0:
        cl_jsonl = "/tmp/c21_snowball_closure.jsonl"
        gm_jsonl = "/tmp/c21_snowball_graft.jsonl"
        for p in (cl_jsonl, gm_jsonl):
            if os.path.exists(p):
                os.remove(p)
        subprocess.run([rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl], env=env, cwd=str(ROOT), check=True)
        cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
        total_wins += cw
        total_invalid += ci
        if ci > 0:
            return 2
        subprocess.run([rust_bin, "graft-milp", "--store", str(store_dir), "--ns", "200-1000", "--out-jsonl", gm_jsonl, "--threads", str(args.threads)], env=env, cwd=str(ROOT), check=True)
        gw, gi, cur_score = ingest_file(store_dir, gm_jsonl, workers=args.threads)
        total_wins += gw
        total_invalid += gi
        if gi > 0:
            return 2

    print(
        f"\nCYCLE 21 PERIODIC FORGE DONE in {time.time()-t0:.1f}s | atlas={len(atlas)} "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score-start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score-TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
