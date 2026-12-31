#!/usr/bin/env python3
"""Cycle 33 Big Move 1: Ostashev #575 soft-to-rigid momentum re-hardening (`harden reharden` -> `fq`)."""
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_harden_then_fq,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0301836386
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _pick_drop_indices(sqs: list[tuple[float, float, float]], k: int = 3) -> list[int]:
    """Pick `k` distinct tilted / highest-contact-strain squares to drop from an (n+1) packing."""
    arr = np.array(sqs, dtype=float)
    n = len(arr)
    ang = np.mod(arr[:, 2], 0.5 * math.pi)
    tilted = (ang > 0.04) & (ang < 0.5 * math.pi - 0.04)
    # Pairwise proximity score (higher = tighter local strain)
    diff = arr[:, None, :2] - arr[None, :, :2]
    d2 = (diff ** 2).sum(-1)
    np.fill_diagonal(d2, 99.0)
    close_cnt = (d2 < 1.35).sum(-1).astype(float)
    min_d = np.sqrt(d2.min(-1))
    score = close_cnt * 10.0 - min_d + np.where(tilted, 25.0, 0.0)
    order = np.argsort(-score)
    picked: list[int] = []
    for idx in order:
        ii = int(idx)
        if not picked or all(
            math.hypot(arr[ii, 0] - arr[p, 0], arr[ii, 1] - arr[p, 1]) > 1.8 for p in picked
        ):
            picked.append(ii)
            if len(picked) >= k:
                break
    for idx in order:
        if len(picked) >= k:
            break
        ii = int(idx)
        if ii not in picked:
            picked.append(ii)
    return picked


def _worker(args: tuple[str, int, str, int | None, list[str], list[str], str, float, str]) -> dict:
    store_dir_s, n, mode, drop_idx, harden_args, fq_args, work_dir_s, cur_l, tag_suffix = args
    store_dir = Path(store_dir_s)
    if mode == "drop_morph" and drop_idx is not None and (store_dir / f"n_{n + 1:04d}.json").exists():
        _, sqs_p1 = load_store_packing(store_dir, n + 1)
        if 0 <= drop_idx < len(sqs_p1):
            sqs = [s for i, s in enumerate(sqs_p1) if i != drop_idx]
        else:
            _, sqs = load_store_packing(store_dir, n)
    else:
        _, sqs = load_store_packing(store_dir, n)

    tag = f"hrd_{n}_{mode}_{tag_suffix}_{os.getpid()}"
    res = run_harden_then_fq(
        sqs,
        harden_args,
        fq_args,
        Path(work_dir_s),
        tag,
        timeout_harden=90.0,
        timeout_fq=65.0,
    )
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": ""}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n,
        "ok": True,
        "l_out": l_out,
        "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"{mode}_{tag_suffix}",
    }


def select_targets(store_dir: Path, top: int, offset: int = 0) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    gaps = []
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = select_targets(store_dir, top=args.top, offset=args.offset)
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 33 [HARDEN] OSTASHEV RE-HARDENING START | offset={args.offset} targets={len(targets)} "
        f"workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="hrd33_") as tmp_dir:
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            jobs = []
            for n in batch:
                cur_l = float(entries[str(n)]["L_str"])
                base_seed = 33100 + n * 53
                # 3x hold-box re-hardening
                for k in range(3):
                    s = base_seed + k
                    ha = [
                        "--r0", "0.18", "--pre", "1500", "--hold", "6000", "--release", "3000", "--settle", "2000",
                        "--hold-f", "0.998", "--stiff0", "0.25", "--noise", "0.005", "--mu", "0.025", "--seed", str(s),
                    ]
                    fa = ["--loosen", "1.005", "--finish", "--deadline", "25"]
                    jobs.append((str(store_dir), n, "hold", None, ha, fa, tmp_dir, cur_l, f"s{k}"))
                # 3x deep soft-overlap re-hardening
                for k in range(3):
                    s = base_seed + 10 + k
                    ha = [
                        "--r0", "0.28", "--pre", "1500", "--hold", "6000", "--release", "3000", "--settle", "2000",
                        "--hold-f", "0.995", "--stiff0", "0.08", "--noise", "0.008", "--mu", "0.030", "--seed", str(s),
                    ]
                    fa = ["--soft-a0", "0.12", "--soft-steps", "16", "--soft-kick", "0.012", "--seed", str(s + 7), "--finish", "--deadline", "25"]
                    jobs.append((str(store_dir), n, "deep", None, ha, fa, tmp_dir, cur_l, f"s{k}"))
                # 3x diagonal-mirror subspace re-hardening
                for k in range(3):
                    s = base_seed + 20 + k
                    ha = [
                        "--r0", "0.22", "--pre", "1500", "--hold", "6000", "--release", "3000", "--settle", "2000",
                        "--hold-f", "0.997", "--stiff0", "0.15", "--sym-md", "1", "--sym-band", "2.0",
                        "--noise", "0.006", "--mu", "0.025", "--seed", str(s),
                    ]
                    fa = ["--loosen", "1.005", "--finish", "--deadline", "25"]
                    jobs.append((str(store_dir), n, "sym", None, ha, fa, tmp_dir, cur_l, f"s{k}"))
                # 3x (n+1 -> n) drop + free-box Nakajima morph
                drop_idxs: list[int | None] = [None, None, None]
                if (store_dir / f"n_{n + 1:04d}.json").exists():
                    _, sqs_p1 = load_store_packing(store_dir, n + 1)
                    d_list = _pick_drop_indices(sqs_p1, k=3)
                    for k, di in enumerate(d_list):
                        drop_idxs[k] = di
                for k in range(3):
                    s = base_seed + 30 + k
                    ha = [
                        "--r0", "0.22", "--pre", "1500", "--hold", "6000", "--release", "3000", "--settle", "2000",
                        "--hold-move", "1", "--stiff0", "0.20", "--noise", "0.006", "--mu", "0.025", "--seed", str(s),
                    ]
                    fa = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(s + 9), "--finish", "--deadline", "25"]
                    jobs.append((str(store_dir), n, "drop_morph", drop_idxs[k], ha, fa, tmp_dir, cur_l, f"d{drop_idxs[k]}_s{k}"))

            best_cand: dict[int, tuple[float, str, list]] = {}
            ok_cnt = 0
            best_dl = 1.0
            mode_best: dict[str, float] = {}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        dl = r["dl"]
                        if dl is not None and dl < best_dl:
                            best_dl = dl
                        mk = r["tag"].split("_")[0]
                        if dl is not None and (mk not in mode_best or dl < mode_best[mk]):
                            mode_best[mk] = dl
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["tag"], r["sqs"])

            jp = Path(tmp_dir) / f"hrd_{b_start}.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c33_harden_{tag}")
                print(f"  CANDIDATE n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)

            bw = 0
            if jp.exists() and jp.stat().st_size > 0:
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                bi_inv = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += bi_inv
                if bi_inv > 0:
                    print(f"ABORT: invalid={bi_inv}!", flush=True)
                    return 2
                if bw > 0:
                    cl_path = Path("/tmp/c33_harden_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        cw = int(cres.get("accepted", cres.get("improved", 0)))
                        bw += cw
                        total_wins += cw
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            done = min(len(targets), b_start + len(batch))
            pct = 100.0 * done / max(1, len(targets))
            mb_s = " ".join(f"{k}={v:+.2e}" for k, v in sorted(mode_best.items()))
            print(
                f"STATUS {fmt_bar(done, len(targets))} {pct:5.1f}% | {done}/{len(targets)} "
                f"ok={ok_cnt}/{len(jobs)} best_dL={best_dl:+.3e} batch_wins={bw} "
                f"wins={total_wins} invalid={total_invalid} elapsed={time.time()-t0:.1f}s "
                f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f} [{mb_s}]",
                flush=True,
            )

    delta = cur_score - start_score
    print(
        f"\nCYCLE 33 [HARDEN] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
