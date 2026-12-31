#!/usr/bin/env python3
"""Cycle 10 thin orchestrator: Rust Exact HiGHS 4-Corner Clique MILP + Row-Step / Mirror / Cross-Donor Graft."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.store import BestStore  # type: ignore

TOP50 = 22.0321402157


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
    ap.add_argument("--ns", required=True, help="Comma list or topN (e.g. top20, top255)")
    ap.add_argument("--ov-tol", type=float, default=0.012)
    ap.add_argument("--l-headroom", type=float, default=0.004)
    ap.add_argument("--max-milp-per-n", type=int, default=400)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--board-json", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--hopper-secs", type=float, default=0.0, help="Run hopper on newly improved puzzles")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    board = load_board(ROOT / args.board_json)
    manifest = load_manifest(store_dir / "manifest.json")
    targets = resolve_targets(args.ns, manifest, board)
    start_score = float(manifest["total_score"])

    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")

    t0 = time.time()
    total_wins = 0
    total_invalid = 0
    won_ns: list[int] = []
    batches = [targets[i : i + args.batch_size] for i in range(0, len(targets), args.batch_size)]

    print(
        f"CYCLE 10 GRAFT-MILP START | targets={len(targets)} batches={len(batches)} "
        f"ov_tol={args.ov_tol} headroom={args.l_headroom} max_milp={args.max_milp_per_n} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    for bi, batch in enumerate(batches, 1):
        out_jsonl = f"/tmp/c10_graft_b{bi}.jsonl"
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)
        ns_spec = ",".join(str(x) for x in batch)
        before = load_manifest(store_dir / "manifest.json")["puzzles"]
        r = subprocess.run(
            [
                rust_bin,
                "graft-milp",
                "--store",
                str(store_dir),
                "--ns",
                ns_spec,
                "--out-jsonl",
                out_jsonl,
                "--threads",
                str(args.threads),
                "--ov-tol",
                f"{args.ov_tol:.6f}",
                "--l-headroom",
                f"{args.l_headroom:.6f}",
                "--max-milp-per-n",
                str(args.max_milp_per_n),
            ],
            env=env,
            text=True,
            capture_output=True,
        )
        if r.returncode != 0:
            print(f"[ERR batch {bi}] {r.stderr.strip()}", flush=True)
            return r.returncode
        print(r.stdout, end="", flush=True)
        if r.stderr.strip():
            print(r.stderr, end="", flush=True)

        wins_here = 0
        if os.path.exists(out_jsonl) and os.path.getsize(out_jsonl) > 0:
            stats = BestStore(store_dir).ingest_jsonl(
                Path(out_jsonl),
                workers=args.threads,
                require_float64_roundtrip=True,
            )
            wins_here = int(stats.get("accepted", 0))
            inv_here = int(stats.get("invalid", 0))
            total_wins += wins_here
            total_invalid += inv_here
            print(f"CERTIFY batch {bi}: {stats}", flush=True)
            if inv_here > 0:
                print(f"[FATAL INVALID batch {bi}] invalid={inv_here}", flush=True)
                return 2
            after = load_manifest(store_dir / "manifest.json")["puzzles"]
            for n in batch:
                if float(after[str(n)]["L_str"]) < float(before[str(n)]["L_str"]) - 1e-12:
                    won_ns.append(n)

        if wins_here > 0:
            cl_jsonl = f"/tmp/c10_closure_b{bi}.jsonl"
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
                print(f"CLOSURE batch {bi}: {cstats}", flush=True)
                total_wins += int(cstats.get("accepted", 0))
                total_invalid += int(cstats.get("invalid", 0))

        man_now = load_manifest(store_dir / "manifest.json")
        sc_now = float(man_now["total_score"])
        bar = fmt_bar(bi, len(batches))
        print(
            f"STATUS {bar} {bi}/{len(batches)} | wins={total_wins} inv={total_invalid} "
            f"score={sc_now:.10f} (d={sc_now - start_score:+.3e}, gap50={sc_now - TOP50:+.6f}) "
            f"dt={time.time() - t0:.1f}s",
            flush=True,
        )

    # Optional hopper promotion on newly improved puzzles
    if args.hopper_secs > 0.0 and won_ns:
        print(f"Promoting {len(won_ns)} winners with {args.hopper_secs:.0f}s hopper each...", flush=True)
        for n in sorted(set(won_ns)):
            hj = f"/tmp/c10_hop_{n}.jsonl"
            if os.path.exists(hj):
                os.remove(hj)
            subprocess.run(
                [
                    rust_bin, "hopper", "--store", str(store_dir), "--n", str(n),
                    "--seconds", f"{args.hopper_secs:.1f}", "--out-jsonl", hj, "--threads", str(args.threads),
                ],
                env=env,
                check=False,
            )
            if os.path.exists(hj) and os.path.getsize(hj) > 0:
                hstats = BestStore(store_dir).ingest_jsonl(Path(hj), workers=args.threads, require_float64_roundtrip=True)
                print(f"HOPPER n={n}: {hstats}", flush=True)
                total_wins += int(hstats.get("accepted", 0))
                total_invalid += int(hstats.get("invalid", 0))

    man_end = load_manifest(store_dir / "manifest.json")
    end_score = float(man_end["total_score"])
    print(
        f"CYCLE 10 DONE in {time.time() - t0:.1f}s | wins={total_wins} invalid={total_invalid} | "
        f"score={end_score:.10f} (delta={end_score - start_score:+.3e}, gap_to_Top50={end_score - TOP50:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
