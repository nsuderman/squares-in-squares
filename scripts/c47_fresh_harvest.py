#!/usr/bin/env python3
"""Cycle 47 Step 1: 4-Pronged Fresh-Basin Harvest on newly synced public frontier puzzles.

Pass A: `fq --soft-a0 {0.06, 0.08, 0.14}` (2 seeds each, NO `--soft-compress`)
Pass B: `anneal gls --ring 1,2 --cut-mode 0,3 --ms 10000` (4 jobs/puzzle -> `fq --soft-a0 0.12`)
Pass C: `squares-solver slp-creep --steps 512` + `B3` cross-shell clone + `closure`
Pass D: `cuda/gpu_harden` (256 reps, n_out=8 -> `fq --soft-a0 0.08`, GPU 0 RTX 5060 Ti ONLY)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c46_gpu_harden_campaign import norm_sqs_to_box, run_gpu_harden_single  # type: ignore
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0284803042
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def _soft_worker(job: tuple[int, str, list, float, float, int, str]) -> dict:
    n, src_tag, sqs, cur_l, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c47s_{n}_{seed_i}_{os.getpid()}", timeout=60.0)
    if res is None:
        return {"n": n, "tag": src_tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": src_tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def _gls_worker(job: tuple[int, int, int, list, float, int, str]) -> dict:
    n, ring, cm, sqs, cur_l, seed_i, wd = job
    a_args = [
        "--ring", str(ring), "--cut-mode", str(cm), "--ms", "10000",
        "--shrink", "0.002", "--seed", str(seed_i),
    ]
    fq_args = [
        "--soft-a0", "0.12", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i + 17), "--finish", "--deadline", "25",
    ]
    res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, Path(wd), f"c47g_{n}_r{ring}c{cm}_{os.getpid()}", timeout_anneal=35.0, timeout_fq=60.0)
    if res is None:
        return {"n": n, "tag": f"gls_r{ring}c{cm}", "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": f"gls_r{ring}c{cm}", "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def ingest_best(store: BestStore, store_dir: Path, best_cand: dict[int, tuple[float, str, list]], workers: int, prefix: str, tmp_dir: Path) -> tuple[int, int]:
    if not best_cand:
        return 0, 0
    jp = tmp_dir / f"{prefix}.jsonl"
    jp.unlink(missing_ok=True)
    for tn, (_, tag, sqs) in sorted(best_cand.items()):
        write_jsonl_candidate(jp, tn, sqs, f"{prefix}_{tag}")
    res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
    return int(res.get("accepted", res.get("improved", 0))), int(res.get("invalid", 0))


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 47 Step 1: 4-Pronged Fresh-Basin Harvest")
    ap.add_argument("--ns", default="", help="Comma-separated ns (default: scratch/last_synced_ns.json)")
    ap.add_argument("--max-ns", type=int, default=30)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    if args.ns.strip():
        targets = sorted({int(x.strip()) for x in args.ns.split(",") if x.strip()})
    else:
        p = ROOT / "scratch/last_synced_ns.json"
        if not p.exists():
            print("No last_synced_ns.json found.", flush=True)
            return 0
        raw = json.loads(p.read_text(encoding="utf-8"))
        targets = sorted({int(x) for x in (raw if isinstance(raw, list) else raw.get("updated_ns", raw.get("ns", [])))})
    if len(targets) > args.max_ns:
        # Pick top max_ns by oracle gap
        from c45_master_slab_milp import load_oracle_map  # type: ignore
        omap = load_oracle_map()
        entries = load_manifest(store_dir).get("puzzles", {})
        targets.sort(key=lambda n: -(float(entries[str(n)]["L_str"]) - omap.get(n, 0.0)) / (n ** 0.5))
        targets = sorted(targets[: args.max_ns])
    if not targets:
        print("0 updated targets — skipping fresh harvest.", flush=True)
        return 0

    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()
    print(f"CYCLE 47 [4-PRONG FRESH HARVEST] START | targets({len(targets)})={targets} start_score={start_score:.10f}", flush=True)

    with tempfile.TemporaryDirectory(prefix="c47_fh_") as tmp_s:
        tmp_dir = Path(tmp_s)

        # PASS A: fq --soft-a0 {0.06, 0.08, 0.14} (2 seeds each)
        ta = time.time()
        jobs_a = []
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            for a0 in (0.06, 0.08, 0.14):
                for s_i in range(2):
                    jobs_a.append((n, f"a{a0:.2f}_s{s_i}", sqs, cur_l, a0, 47100 + n * 31 + int(a0 * 100) * 7 + s_i, str(tmp_dir)))
        ok_a = 0
        best_a: dict[int, tuple[float, str, list]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_soft_worker, j) for j in jobs_a]):
                r = fut.result()
                if r["ok"]:
                    ok_a += 1
                if r["sqs"] is not None:
                    tn = r["n"]
                    if tn not in best_a or r["l_out"] < best_a[tn][0]:
                        best_a[tn] = (r["l_out"], r["tag"], r["sqs"])
                    print(f"  [PASS A HIT] n={tn:4d} [{r['tag']}] dL={r['dl']:+.6e}", flush=True)
        wa, ia = ingest_best(store, store_dir, best_a, args.workers, "c47_pa", tmp_dir)
        total_wins += wa
        total_invalid += ia
        if ia > 0:
            return 2
        cur_score = float(load_manifest(store_dir)["total_score"])
        print(f"  PASS A DONE ({time.time()-ta:.1f}s) | fq_ok={ok_a}/{len(jobs_a)} wins={wa} score={cur_score:.10f}", flush=True)

        # PASS B: anneal gls --ring 1,2 --cut-mode 0,3 --ms 10000
        tb = time.time()
        jobs_b = []
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            for ring, cm in ((1, 0), (1, 3), (2, 0), (2, 3)):
                jobs_b.append((n, ring, cm, sqs, cur_l, 47300 + n * 19 + ring * 5 + cm, str(tmp_dir)))
        ok_b = 0
        best_b: dict[int, tuple[float, str, list]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_gls_worker, j) for j in jobs_b]):
                r = fut.result()
                if r["ok"]:
                    ok_b += 1
                if r["sqs"] is not None:
                    tn = r["n"]
                    if tn not in best_b or r["l_out"] < best_b[tn][0]:
                        best_b[tn] = (r["l_out"], r["tag"], r["sqs"])
                    print(f"  [PASS B HIT] n={tn:4d} [{r['tag']}] dL={r['dl']:+.6e}", flush=True)
        wb, ib = ingest_best(store, store_dir, best_b, args.workers, "c47_pb", tmp_dir)
        total_wins += wb
        total_invalid += ib
        if ib > 0:
            return 2
        cur_score = float(load_manifest(store_dir)["total_score"])
        print(f"  PASS B DONE ({time.time()-tb:.1f}s) | gls_ok={ok_b}/{len(jobs_b)} wins={wb} score={cur_score:.10f}", flush=True)

        # PASS C: slp-creep --steps 512 + B3 cross-shell + closure
        tc = time.time()
        wc, ic = post_win_cascade(store, store_dir, targets, args.workers, tmp_dir)
        total_wins += wc
        total_invalid += ic
        if ic > 0:
            return 2
        cur_score = float(load_manifest(store_dir)["total_score"])
        print(f"  PASS C DONE ({time.time()-tc:.1f}s) | cascade_wins={wc} score={cur_score:.10f}", flush=True)

        # PASS D: gpu_harden (256 reps, n_out=8 -> fq --soft-a0 0.08)
        td = time.time()
        jobs_d = []
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            _, norm_sqs = norm_sqs_to_box(sqs)
            surv, _ = run_gpu_harden_single(n, cur_l, norm_sqs, 256, 8, 47600 + n * 23, tmp_dir)
            for gi, (gtag, _, _, gsqs) in enumerate(surv):
                jobs_d.append((n, f"gh_{gtag}", gsqs, cur_l, 0.08, 47800 + n * 41 + gi * 7, str(tmp_dir)))
        ok_d = 0
        best_d: dict[int, tuple[float, str, list]] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_soft_worker, j) for j in jobs_d]):
                r = fut.result()
                if r["ok"]:
                    ok_d += 1
                if r["sqs"] is not None:
                    tn = r["n"]
                    if tn not in best_d or r["l_out"] < best_d[tn][0]:
                        best_d[tn] = (r["l_out"], r["tag"], r["sqs"])
                    print(f"  [PASS D HIT] n={tn:4d} [{r['tag']}] dL={r['dl']:+.6e}", flush=True)
        wd_n, id_n = ingest_best(store, store_dir, best_d, args.workers, "c47_pd", tmp_dir)
        total_wins += wd_n
        total_invalid += id_n
        if id_n > 0:
            return 2
        if wd_n > 0:
            cw2, ci2 = post_win_cascade(store, store_dir, sorted(best_d.keys()), args.workers, tmp_dir)
            total_wins += cw2
            total_invalid += ci2
            if ci2 > 0:
                return 2
        cur_score = float(load_manifest(store_dir)["total_score"])
        print(f"  PASS D DONE ({time.time()-td:.1f}s) | fq_ok={ok_d}/{len(jobs_d)} wins={wd_n} score={cur_score:.10f}", flush=True)

    print(
        f"CYCLE 47 [4-PRONG FRESH HARVEST] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
