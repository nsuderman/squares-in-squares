#!/usr/bin/env python3
"""Cycle 8 Campaign Orchestrator: Rust band-seeds -> GPU gpu_band_ptsa -> Rust slp-compact-jsonl -> Official Metric Cert."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.store import BestStore  # type: ignore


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
    frac = done / max(1, total)
    filled = int(round(width * frac))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def resolve_targets(ns_arg: str, manifest: dict, board: dict[int, float]) -> list[int]:
    if ns_arg.startswith("top"):
        k = int(ns_arg[3:])
        gaps = []
        puzzles = manifest["puzzles"]
        for n in range(1, 1001):
            cur = float(puzzles[str(n)]["L_str"])
            b = board[n]
            ds = (cur - b) / math.sqrt(n)
            if ds > 1e-6:
                gaps.append((ds, n))
        gaps.sort(reverse=True)
        return [n for _, n in gaps[:k]]
    out = []
    for part in ns_arg.split(","):
        s = part.strip()
        if not s:
            continue
        if "-" in s:
            a, b = s.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(s))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True, help="Comma list or topN (e.g. top60)")
    ap.add_argument("--seconds-per-n", type=float, default=15.0)
    ap.add_argument("--l-mode", choices=["tight", "mid", "both"], default="tight")
    ap.add_argument("--num-seeds", type=int, default=32)
    ap.add_argument("--temps", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=24)
    ap.add_argument("--engine", choices=["v1", "warp_l1", "l2_cyclic"], default="l2_cyclic")
    ap.add_argument("--reps-per-seed", type=int, default=32)
    ap.add_argument("--l-cap-margin", type=float, default=0.06)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--l-warm", type=float, default=0.004)
    ap.add_argument("--side-clr", type=float, default=1e-6)
    ap.add_argument("--l-ratchet", type=float, default=0.0008)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--board-json", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    board = load_board(ROOT / args.board_json)
    manifest = load_manifest(store_dir / "manifest.json")
    targets = resolve_targets(args.ns, manifest, board)
    start_score = float(manifest["total_score"])

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:/usr/local/cuda-13.1/bin:" + env.get("PATH", "")

    rust_bin = str(ROOT / "rust/target/release/squares-solver")
    if args.engine == "l2_cyclic":
        cuda_bin = str(ROOT / "cuda/gpu_l2_cyclic_sa")
    elif args.engine == "warp_l1":
        cuda_bin = str(ROOT / "cuda/gpu_warp_l1_ptsa")
    else:
        cuda_bin = str(ROOT / "cuda/gpu_band_ptsa")

    modes = ["tight", "mid"] if args.l_mode == "both" else [args.l_mode]
    total_jobs = len(targets) * len(modes)
    done_jobs = 0
    total_wins = 0
    total_invalid = 0
    t_all = time.time()

    print(
        f"CYCLE 8 CAMPAIGN START | targets={len(targets)} modes={modes} "
        f"sec/job={args.seconds_per_n:.1f} seeds={args.num_seeds} temps={args.temps} "
        f"start_score={start_score:.10f}",
        flush=True,
    )

    best_slp_gaps: list[tuple[int, float, str]] = []

    for n in targets:
        man_now = load_manifest(store_dir / "manifest.json")
        cur_l = float(man_now["puzzles"][str(n)]["L_str"])
        board_l = board[n]

        for mode in modes:
            if mode == "tight":
                l_tgt = cur_l - 0.0015
            else:
                l_tgt = 0.5 * (cur_l + board_l) if board_l < cur_l - 0.002 else cur_l - 0.0015

            seed_bin = f"/tmp/c8_seeds_{n}_{mode}.bin"
            seed_meta = f"/tmp/c8_seeds_{n}_{mode}.json"
            gpu_jsonl = f"/tmp/c8_gpu_{n}_{mode}.jsonl"
            slp_jsonl = f"/tmp/c8_slp_{n}_{mode}.jsonl"
            for p in (gpu_jsonl, slp_jsonl):
                if os.path.exists(p):
                    os.remove(p)

            # 1. Rust band-seeds
            r1 = subprocess.run(
                [
                    rust_bin,
                    "band-seeds",
                    "--store",
                    str(store_dir),
                    "--n",
                    str(n),
                    "--l-target",
                    f"{l_tgt:.10f}",
                    "--num-seeds",
                    str(args.num_seeds),
                    "--out-bin",
                    seed_bin,
                    "--out-meta",
                    seed_meta,
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            if r1.returncode != 0:
                print(f"[ERR band-seeds n={n} {mode}] {r1.stderr.strip()}", flush=True)
                done_jobs += 1
                continue

            # 2. CUDA GPU engine (GPU 0 ONLY)
            if args.engine == "l2_cyclic":
                gpu_cmd = [
                    cuda_bin,
                    "--seeds",
                    seed_bin,
                    "--out-jsonl",
                    gpu_jsonl,
                    "--seconds",
                    f"{args.seconds_per_n:.2f}",
                    "--reps-per-seed",
                    str(args.reps_per_seed),
                    "--side-clr",
                    f"{args.side_clr:.1e}",
                    "--top-k",
                    str(args.top_k),
                    "--seed",
                    str(args.seed + n * 17 + (1 if mode == "mid" else 0)),
                    "--l-cap-margin",
                    f"{args.l_cap_margin:.6f}",
                    "--cycles",
                    str(args.cycles),
                ]
            else:
                gpu_cmd = [
                    cuda_bin,
                    "--seeds",
                    seed_bin,
                    "--out-jsonl",
                    gpu_jsonl,
                    "--seconds",
                    f"{args.seconds_per_n:.2f}",
                    "--temps",
                    str(args.temps),
                    "--side-clr",
                    f"{args.side_clr:.1e}",
                    "--top-k",
                    str(args.top_k),
                    "--seed",
                    str(args.seed + n * 17 + (1 if mode == "mid" else 0)),
                    "--l-ratchet",
                    f"{args.l_ratchet:.6f}",
                ]
                if args.engine == "warp_l1":
                    gpu_cmd.extend(["--l-warm", f"{args.l_warm:.6f}"])
            r2 = subprocess.run(gpu_cmd, env=env, capture_output=True, text=True)
            if r2.returncode != 0:
                print(f"[ERR {args.engine} n={n} {mode}] {r2.stderr.strip()}", flush=True)
                done_jobs += 1
                continue
            gpu_line = r2.stdout.strip().replace("\n", " | ")

            # Parse GPU stats
            m_ov = re.search(r"min_ov=([0-9.eE+-]+)(?:@([0-9.]+))?", gpu_line)
            m_ncov = re.search(r"nc_ov=([0-9.eE+-]+)(?:@([0-9.]+))?\s+\((\S+)\)", gpu_line)
            m_rate = re.search(r"rate=([0-9.]+)Mmv/s", gpu_line)
            m_tag = re.search(r"min_ov=[0-9.eE+-]+(?:@[0-9.]+)?\s+\((\S+)\)", gpu_line) or re.search(r"best_tag=(\S+)", gpu_line)
            m_rat = re.search(r"ratchets=(\d+)", gpu_line)
            m_pt = re.search(r"pt_acc=([0-9.]+)%", gpu_line)
            m_dr = re.search(r"drift=([0-9.eE+-]+)", gpu_line)
            min_ov = float(m_ov.group(1)) if m_ov else float("nan")
            nc_ov_s = (
                f"{float(m_ncov.group(1)):.4f}@{m_ncov.group(2)}({m_ncov.group(3)})"
                if (m_ncov and m_ncov.group(2))
                else (f"{float(m_ncov.group(1)):.4f}({m_ncov.group(3)})" if m_ncov else "-")
            )
            rate = float(m_rate.group(1)) if m_rate else 0.0
            best_tag = m_tag.group(1) if m_tag else "?"
            ratchets = int(m_rat.group(1)) if m_rat else 0
            pt_acc = float(m_pt.group(1)) if m_pt else 0.0
            drift_s = m_dr.group(1) if m_dr else "-"

            # 3. Rust slp-compact-jsonl
            r3 = subprocess.run(
                [
                    rust_bin,
                    "slp-compact-jsonl",
                    "--store",
                    str(store_dir),
                    "--in-jsonl",
                    gpu_jsonl,
                    "--out-jsonl",
                    slp_jsonl,
                    "--top-k",
                    str(args.top_k),
                    "--threads",
                    str(args.threads),
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            slp_best_l = None
            slp_gap = None
            slp_via = "?"
            nc_slp_gap = None
            nc_slp_via = "-"
            for line in (r3.stderr + "\n" + r3.stdout).splitlines():
                m_win = re.search(rf"\[gpu-slp WIN n=\s*{n}\]\s+\S+\s+->\s+([0-9.]+)\s+\(delta=([0-9.eE+-]+)\)\s+via\s+(\S+)", line)
                if m_win:
                    slp_best_l = float(m_win.group(1))
                    slp_gap = float(m_win.group(2))
                    slp_via = m_win.group(3)
                m_miss = re.search(rf"\[gpu-slp miss n=\s*{n}\].*best_slp=([0-9.]+)\s+\(gap=([0-9.eE+-]+)\)\s+via\s+(\S+)", line)
                if m_miss:
                    slp_best_l = float(m_miss.group(1))
                    slp_gap = float(m_miss.group(2))
                    slp_via = m_miss.group(3)
                m_nc = re.search(rf"\[gpu-slp noncur n=\s*{n}\].*best_slp=([0-9.]+)\s+\(gap=([0-9.eE+-]+)\)\s+via\s+(\S+)", line)
                if m_nc:
                    nc_slp_gap = float(m_nc.group(2))
                    nc_slp_via = m_nc.group(3)

            # 4. Official metric certification & ingestion if slp_jsonl non-empty
            wins_here = 0
            inv_here = 0
            if os.path.exists(slp_jsonl) and os.path.getsize(slp_jsonl) > 0:
                stats = BestStore(store_dir).ingest_jsonl(
                    Path(slp_jsonl),
                    workers=args.threads,
                    require_float64_roundtrip=True,
                )
                wins_here = int(stats.get("accepted", 0))
                inv_here = int(stats.get("invalid", 0))
                total_wins += wins_here
                total_invalid += inv_here
                if inv_here > 0:
                    print(f"[FATAL INVALID n={n} {mode}] invalid={inv_here} stats={stats}", flush=True)
                    return 2

            done_jobs += 1
            man_after = load_manifest(store_dir / "manifest.json")
            score_now = float(man_after["total_score"])
            dscore = score_now - start_score
            gap_top50 = score_now - 22.0321402157
            bar = fmt_bar(done_jobs, total_jobs)
            slp_s = f"{slp_best_l:.6f} ({slp_gap:+.3e})" if slp_best_l is not None else "none"
            nc_slp_s = f"{nc_slp_gap:+.3e}({nc_slp_via})" if nc_slp_gap is not None else "-"
            if slp_gap is not None:
                best_slp_gaps.append((n, slp_gap, slp_via))
            print(
                f"STATUS {bar} {done_jobs}/{total_jobs} | n={n:4d} ({mode:5s}) "
                f"cur={cur_l:.5f} board={board_l:.5f} L_tgt={l_tgt:.5f} | "
                f"gpu={rate:.1f}Mmv/s pt={pt_acc:.1f}% rat={ratchets} dr={drift_s} min_ov={min_ov:.4f} ({best_tag}) nc_ov={nc_ov_s} | "
                f"slp={slp_s} nc_slp={nc_slp_s} | wins={wins_here} tot_w={total_wins} inv={total_invalid} | "
                f"score={score_now:.10f} (d={dscore:+.3e}, gap50={gap_top50:+.6f})",
                flush=True,
            )

    # 5. Closure snowball if any wins landed
    if total_wins > 0:
        print(f"Running closure snowball after {total_wins} wins...", flush=True)
        cl_jsonl = "/tmp/c8_closure.jsonl"
        if os.path.exists(cl_jsonl):
            os.remove(cl_jsonl)
        subprocess.run(
            [rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl],
            env=env,
            check=False,
        )
        if os.path.exists(cl_jsonl) and os.path.getsize(cl_jsonl) > 0:
            cstats = BestStore(store_dir).ingest_jsonl(
                Path(cl_jsonl),
                workers=args.threads,
                require_float64_roundtrip=True,
            )
            print(f"CLOSURE INGEST: {cstats}", flush=True)
            total_wins += int(cstats.get("accepted", 0))
            total_invalid += int(cstats.get("invalid", 0))

    man_end = load_manifest(store_dir / "manifest.json")
    end_score = float(man_end["total_score"])
    print(
        f"CYCLE 8 DONE in {time.time() - t_all:.1f}s | jobs={done_jobs} wins={total_wins} invalid={total_invalid} | "
        f"score={end_score:.10f} (delta={end_score - start_score:+.3e}, gap_to_Top50={end_score - 22.0321402157:+.6f})",
        flush=True,
    )
    if best_slp_gaps:
        best_slp_gaps.sort(key=lambda t: t[1])
        print("Best SLP deltas:", ", ".join(f"n={n}:{g:+.3e}({v})" for n, g, v in best_slp_gaps[:8]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
