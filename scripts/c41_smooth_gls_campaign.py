#!/usr/bin/env python3
"""Cycle 41 Stage 3: Rust KKT-Guided Smooth-GLS campaign (`smooth-gls` -> `fq` -> cascade).

For each batch of top-gap puzzles:
  1. Invokes `squares-solver smooth-gls` (rounded-square relaxation, 4 KKT-guided cut modes,
     rigid 2..8-square cluster moves, 1D strip slides, NPT-lite virial breathing).
  2. Polishes every emitted candidate in parallel using `fq --soft-a0 0.14 --soft-steps 22
     --soft-kick 0.010 --loosen 1.008 --mu-max 1e4 --finish --deadline 30` (NO `--soft-compress`).
  3. Strictly ingests improving candidates via `BestStore.ingest_jsonl(..., require_float64_roundtrip=True)`.
  4. On any winning batch, immediately cascades through `slp-creep --steps 512 --radius 0.004`,
     `B3` cross-shell `d_above` L-border cloning (`k -> k+1` and `k -> k-1`) + `fq` soft-polish,
     and `squares-solver closure`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import (  # type: ignore
    bounding_box_and_side,
    load_store_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0290769087
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    return json.loads((store_dir / "manifest.json").read_text(encoding="utf-8"))


def select_targets(store_dir: Path, top: int, offset: int = 0) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    ref = json.loads(JOEGUN_BEST.read_text(encoding="utf-8"))
    gaps: list[tuple[float, int]] = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        ref_l = float(ref[n - 1])
        ds = (cur_l - ref_l) / math.sqrt(n)
        if ds > 1e-10:
            gaps.append((ds, n))
    gaps.sort(reverse=True)
    return [n for _, n in gaps[offset : offset + top]]


def _fq_worker(job: tuple[int, str, list[tuple[float, float, float]], float, int, str]) -> dict:
    n, source, sqs, cur_l, seed, work_dir_s = job
    fq_args = [
        "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed), "--finish", "--deadline", "30",
    ]
    tag = f"sgls_{n}_{os.getpid()}_{seed % 10000}"
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), tag, timeout=60.0)
    if res is None:
        return {"n": n, "source": source, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "source": source,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
    }


def make_b3_lborder_add(sqs: list[tuple[float, float, float]]) -> tuple[int, list[tuple[float, float, float]]] | None:
    """Clone n = k^2 + d -> n' = (k+1)^2 + d by adding a unit L-border around the normalized box."""
    min_x, min_y, _, _, s = bounding_box_and_side(sqs)
    k = int(math.floor(s))
    n = len(sqs)
    n_new = n + 2 * k + 1
    if n_new > 1000:
        return None
    out = [(x - min_x, y - min_y, a) for x, y, a in sqs]
    # Add bottom-adjacent right column (k+1 squares along x = s + 0.5) & top row (k squares)
    # Place along outer right & top walls matching L -> L + 1 cleanly
    L_new = s + 1.0
    for j in range(k + 1):
        out.append((L_new - 0.5, j + 0.5, 0.0))
    for i in range(k):
        out.append((i + 0.5, L_new - 0.5, 0.0))
    if len(out) != n_new:
        return None
    return n_new, out


def post_win_cascade(
    store: BestStore,
    store_dir: Path,
    won_ns: list[int],
    workers: int,
    tmp_dir: Path,
) -> tuple[int, int]:
    """Run `slp-creep` + `B3` cross-shell L-border clone + `fq` + `closure` on improved puzzles."""
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
    extra_wins = 0
    inv = 0

    # 1) Long-horizon slp-creep on newly improved basins
    creep_jp = tmp_dir / "c41_s3_creep.jsonl"
    creep_jp.unlink(missing_ok=True)
    ns_csv = ",".join(str(n) for n in sorted(set(won_ns)))
    subprocess.run(
        [
            RUST_BIN, "slp-creep",
            "--store", str(store_dir), "--ns", ns_csv,
            "--steps", "512", "--radius", "0.004",
            "--threads", str(workers), "--out-jsonl", str(creep_jp),
        ],
        env=env, cwd=str(ROOT), check=True,
    )
    if creep_jp.exists() and creep_jp.stat().st_size > 0:
        res = store.ingest_jsonl(creep_jp, workers=workers, require_float64_roundtrip=True)
        extra_wins += int(res.get("accepted", res.get("improved", 0)))
        inv += int(res.get("invalid", 0))
        if inv > 0:
            return extra_wins, inv

    # 2) B3 cross-shell L-border add (k -> k+1) + fq soft-polish
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    b3_jobs = []
    for n in sorted(set(won_ns)):
        _, sqs = load_store_packing(store_dir, n)
        added = make_b3_lborder_add(sqs)
        if added is None:
            continue
        n_new, new_sqs = added
        if str(n_new) not in entries:
            continue
        cur_new_l = float(entries[str(n_new)]["L_str"])
        b3_jobs.append((n_new, f"b3_from_{n}", new_sqs, cur_new_l, 41900 + n_new, str(tmp_dir)))
    if b3_jobs:
        b3_jp = tmp_dir / "c41_s3_b3.jsonl"
        b3_jp.unlink(missing_ok=True)
        with ProcessPoolExecutor(max_workers=min(workers, len(b3_jobs))) as ex:
            for fut in as_completed([ex.submit(_fq_worker, j) for j in b3_jobs]):
                r = fut.result()
                if r["sqs"] is not None:
                    write_jsonl_candidate(b3_jp, r["n"], r["sqs"], r["source"])
                    print(f"    B3 HIT n={r['n']:4d} [{r['source']}] dL={r['dl']:+.6e}", flush=True)
        if b3_jp.exists() and b3_jp.stat().st_size > 0:
            res = store.ingest_jsonl(b3_jp, workers=workers, require_float64_roundtrip=True)
            extra_wins += int(res.get("accepted", res.get("improved", 0)))
            inv += int(res.get("invalid", 0))
            if inv > 0:
                return extra_wins, inv

    # 3) Full bidirectional closure (handles k -> k-1 peel & monotone deletions)
    cl_jp = tmp_dir / "c41_s3_cl.jsonl"
    cl_jp.unlink(missing_ok=True)
    subprocess.run(
        [RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_jp)],
        env=env, cwd=str(ROOT), check=True,
    )
    if cl_jp.exists() and cl_jp.stat().st_size > 0:
        cres = store.ingest_jsonl(cl_jp, workers=workers, require_float64_roundtrip=True)
        extra_wins += int(cres.get("accepted", cres.get("improved", 0)))
        inv += int(cres.get("invalid", 0))
    return extra_wins, inv


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 41 Stage 3: Rust KKT-guided smooth-gls campaign")
    ap.add_argument("--ns", default="", help="Optional comma-separated target ns")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--replicas", type=int, default=16)
    ap.add_argument("--shrinks", default="0.002,0.005,0.009")
    ap.add_argument("--ms", type=int, default=8000)
    ap.add_argument("--top-k", type=int, default=6)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=41500)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = (
        [int(x.strip()) for x in args.ns.split(",") if x.strip()]
        if args.ns.strip()
        else select_targets(store_dir, args.top, args.offset)
    )
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 41 [STAGE 3] SMOOTH-GLS START | targets={len(targets)} batch={args.batch_size} "
        f"replicas={args.replicas} shrinks={args.shrinks} ms={args.ms} top_k={args.top_k} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")

    with tempfile.TemporaryDirectory(prefix="c41s3_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            ns_csv = ",".join(str(n) for n in batch)
            cand_jp = tmp_dir / f"sgls_{b_start}.jsonl"
            cand_jp.unlink(missing_ok=True)
            print(f"\n--- BATCH {b_start // args.batch_size + 1}: ns={ns_csv} ---", flush=True)
            subprocess.run(
                [
                    RUST_BIN, "smooth-gls",
                    "--store", str(store_dir), "--ns", ns_csv,
                    "--replicas", str(args.replicas),
                    "--shrinks", args.shrinks,
                    "--ms", str(args.ms),
                    "--top-k", str(args.top_k),
                    "--threads", str(args.workers),
                    "--seed", str(args.seed + b_start * 17),
                    "--out-jsonl", str(cand_jp),
                ],
                env=env, cwd=str(ROOT), check=True,
            )
            if not cand_jp.exists() or cand_jp.stat().st_size == 0:
                print(f"  BATCH {b_start // args.batch_size + 1}: 0 emitted candidates", flush=True)
                continue

            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for j_idx, line in enumerate(cand_jp.read_text(encoding="utf-8").splitlines()):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tn = int(rec["n"])
                sqs = [(float(s["x"]), float(s["y"]), float(s["angle"])) for s in rec["squares"]]
                cur_l = float(entries[str(tn)]["L_str"])
                jobs.append((tn, rec["source"], sqs, cur_l, args.seed + tn * 19 + j_idx, str(tmp_dir)))

            ok_cnt = 0
            best_dl = 1e9
            best_cand: dict[int, tuple[float, str, list]] = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["dl"] < best_dl:
                            best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["source"], r["sqs"])
                        print(f"  HIT n={tn:4d} [{r['source']}] dL={r['dl']:+.6e}", flush=True)

            bw = 0
            won_ns: list[int] = []
            if best_cand:
                win_jp = tmp_dir / f"sgls_win_{b_start}.jsonl"
                win_jp.unlink(missing_ok=True)
                for tn, (l_out, src, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(win_jp, tn, sqs, f"c41_s3_{src}")
                res = store.ingest_jsonl(win_jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi
                if bi > 0:
                    print(f"ABORT: invalid={bi}!", flush=True)
                    return 2
                if bw > 0:
                    won_ns = sorted(best_cand.keys())
                    cw, ci = post_win_cascade(store, store_dir, won_ns, args.workers, tmp_dir)
                    bw += cw
                    total_wins += cw
                    total_invalid += ci
                    if ci > 0:
                        print(f"ABORT: cascade invalid={ci}!", flush=True)
                        return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            print(
                f"  BATCH DONE | fq_ok={ok_cnt}/{len(jobs)} best_dL={best_dl:+.3e} "
                f"batch_wins={bw} total_wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"\nCYCLE 41 [STAGE 3] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
