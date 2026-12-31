#!/usr/bin/env python3
"""Cycle 13 thin orchestrator: Rust WINDOW-CAP soft sub-window clip + multi-tau L-BFGS cap relaxation + SLP."""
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


def ingest_file(store_dir: Path, jsonl_path: str, workers: int = 24) -> tuple[int, int, float]:
    if not os.path.exists(jsonl_path) or os.path.getsize(jsonl_path) == 0:
        manifest = load_manifest(store_dir / "manifest.json")
        return 0, 0, float(manifest["total_score"])
    store = BestStore(str(store_dir))
    res = store.ingest_jsonl(jsonl_path, workers=workers, require_float64_roundtrip=True)
    wins = int(res.get("improved", 0))
    invalid = int(res.get("invalid", 0))
    manifest = load_manifest(store_dir / "manifest.json")
    return wins, invalid, float(manifest["total_score"])


def run_wincap_batches(
    rust_bin: str,
    store_dir: Path,
    targets: list[int],
    batch_size: int,
    max_need: int,
    max_seeds: int,
    threads: int,
    clearance: float,
    env: dict[str, str],
    tag_prefix: str,
    t0: float,
) -> tuple[int, int, int, float]:
    done = 0
    total_slp_ok = 0
    total_wins = 0
    total_invalid = 0
    cur_score = float(load_manifest(store_dir / "manifest.json")["total_score"])
    ok_re = re.compile(r"slp_ok=\s*(\d+)")
    batches = [targets[i : i + batch_size] for i in range(0, len(targets), batch_size)]

    for bi, batch in enumerate(batches, 1):
        out_jsonl = f"/tmp/{tag_prefix}_b{bi}.jsonl"
        if os.path.exists(out_jsonl):
            os.remove(out_jsonl)
        proc = subprocess.Popen(
            [
                rust_bin,
                "window-cap",
                "--store",
                str(store_dir),
                "--ns",
                ",".join(str(x) for x in batch),
                "--out-jsonl",
                out_jsonl,
                "--threads",
                str(threads),
                "--max-need",
                str(max_need),
                "--max-seeds",
                str(max_seeds),
                "--clearance",
                str(clearance),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            cwd=str(ROOT),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            print(line, flush=True)
            m = ok_re.search(line)
            if m:
                total_slp_ok += int(m.group(1))
                done += 1
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"window-cap batch {bi} exited rc={rc}")

        bwins, binv, cur_score = ingest_file(store_dir, out_jsonl, workers=threads)
        total_wins += bwins
        total_invalid += binv
        elapsed = time.time() - t0
        pct = 100.0 * done / max(1, len(targets))
        print(
            f"STATUS {fmt_bar(done, len(targets))} {pct:5.1f}% | {done}/{len(targets)} "
            f"batch={bi}/{len(batches)} elapsed={elapsed:.1f}s slp_ok={total_slp_ok} "
            f"wins={total_wins} invalid={total_invalid} score={cur_score:.10f} "
            f"gap50={cur_score - TOP50:+.6f}",
            flush=True,
        )
        if binv > 0:
            raise RuntimeError(f"ABORT: invalid={binv} during official certification!")
    return total_slp_ok, total_wins, total_invalid, cur_score


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", required=True, help="Comma list or topN (e.g. top255)")
    ap.add_argument("--max-need", type=int, default=6)
    ap.add_argument("--max-seeds", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--pub-best", default="public_cache/jonathan1506/joegun-squares-packings/best.json")
    ap.add_argument("--cascade", action="store_true", help="Run closure -> 2nd window-cap -> graft-milp when wins > 0")
    ap.add_argument("--clearance", type=float, default=1.5e-13)
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    board = load_board(ROOT / args.pub_best)
    manifest = load_manifest(store_dir / "manifest.json")
    targets = resolve_targets(args.ns, manifest, board)
    start_score = float(manifest["total_score"])

    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
    rust_bin = str(ROOT / "rust/target/release/squares-solver")

    t0 = time.time()
    print(
        f"CYCLE 13 WINDOW-CAP START | targets={len(targets)} max_need={args.max_need} "
        f"max_seeds={args.max_seeds} threads={args.threads} start_score={start_score:.10f} "
        f"(gap50={start_score - TOP50:+.6f})",
        flush=True,
    )

    total_ok, total_wins, total_invalid, cur_score = run_wincap_batches(
        rust_bin,
        store_dir,
        targets,
        args.batch_size,
        args.max_need,
        args.max_seeds,
        args.threads,
        args.clearance,
        env,
        "c13_wincap",
        t0,
    )

    if args.cascade and total_wins > 0:
        print(f"\nCASCADE START (wins={total_wins}) -> closure + 2nd window-cap + graft-milp", flush=True)
        cl_jsonl = "/tmp/c13_cascade_closure.jsonl"
        if os.path.exists(cl_jsonl):
            os.remove(cl_jsonl)
        subprocess.run([rust_bin, "closure", "--store", str(store_dir), "--out-jsonl", cl_jsonl], env=env, cwd=str(ROOT), check=True)
        cw, ci, cur_score = ingest_file(store_dir, cl_jsonl, workers=args.threads)
        total_wins += cw
        total_invalid += ci
        print(f"CASCADE CLOSURE | wins={cw} invalid={ci} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}", flush=True)
        if ci > 0:
            return 2

        manifest = load_manifest(store_dir / "manifest.json")
        gap_ns = resolve_targets("top255", manifest, board)
        o2, w2, i2, cur_score = run_wincap_batches(
            rust_bin,
            store_dir,
            gap_ns[:80],
            20,
            args.max_need,
            args.max_seeds,
            args.threads,
            args.clearance,
            env,
            "c13_wincap_p2",
            t0,
        )
        total_ok += o2
        total_wins += w2
        total_invalid += i2

        gm_jsonl = "/tmp/c13_cascade_graft.jsonl"
        if os.path.exists(gm_jsonl):
            os.remove(gm_jsonl)
        subprocess.run(
            [
                rust_bin,
                "graft-milp",
                "--store",
                str(store_dir),
                "--ns",
                ",".join(str(x) for x in gap_ns),
                "--out-jsonl",
                gm_jsonl,
                "--threads",
                str(args.threads),
                "--ov-tol",
                "0.012",
                "--l-headroom",
                "0.004",
                "--max-milp-per-n",
                "400",
            ],
            env=env,
            cwd=str(ROOT),
            check=True,
        )
        gw, gi, cur_score = ingest_file(store_dir, gm_jsonl, workers=args.threads)
        total_wins += gw
        total_invalid += gi
        print(f"CASCADE GRAFT-MILP | wins={gw} invalid={gi} score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}", flush=True)
        if gi > 0:
            return 2

    delta = cur_score - start_score
    print(
        f"\nCYCLE 13 WINDOW-CAP DONE in {time.time() - t0:.1f}s | slp_ok={total_ok} "
        f"wins={total_wins} invalid={total_invalid} delta_score={delta:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
