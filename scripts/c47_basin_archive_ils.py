#!/usr/bin/env python3
"""Cycle 47 Step 3: Multi-Basin Diverse Archive ILS (`gpu_harden --cavity` + GLS + `fq --soft-a0`).

Maintains up to K=6 distinct tight basins per puzzle (fingerprinted by `(up_count, 4-deg angle hist)`)
so brand-new topologies discovered mid-search are evolved instead of discarded.
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c41_smooth_gls_campaign import load_manifest, post_win_cascade  # type: ignore
from c45_master_slab_milp import pick_top_oracle_targets  # type: ignore
from c46_gpu_harden_campaign import (  # type: ignore
    GPU_HARDEN_BIN,
    build_topo_jump_seeds,
    norm_sqs_to_box,
    run_gpu_harden_batch,
)
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0284803042


def basin_fp(sqs: list[tuple[float, float, float]]) -> tuple[int, Counter]:
    up = 0
    h: Counter = Counter()
    for _, _, a in sqs:
        d = math.degrees(a) % 90.0
        if d > 45.0:
            d -= 90.0
        if abs(d) < 2.0:
            up += 1
        else:
            h[round(d / 4.0) * 4] += 1
    return up, h


def hist_l1(h1: Counter, h2: Counter) -> int:
    return sum(abs(h1[k] - h2[k]) for k in set(h1) | set(h2))


def is_distinct(a: dict, b: dict) -> bool:
    return (
        abs(a["up"] - b["up"]) >= 3
        or hist_l1(a["hist"], b["hist"]) >= 12
        or abs(a["L"] - b["L"]) >= 5e-5
    )


def try_add_archive(arch: list[dict], cand: dict, max_l: float, max_k: int = 6) -> bool:
    if cand["L"] > max_l:
        return False
    for i, ex in enumerate(arch):
        if not is_distinct(cand, ex):
            if cand["L"] < ex["L"] - 1e-10:
                arch[i] = cand
                arch.sort(key=lambda x: x["L"])
                return True
            return False
    arch.append(cand)
    arch.sort(key=lambda x: x["L"])
    if len(arch) > max_k:
        arch.pop()
    return True


def run_gpu_cavity(n: int, s0: float, base_sqs: list[tuple[float, float, float]], n_reps: int, n_out: int, seed_u32: int, work_dir: Path, tag_prefix: str) -> tuple[list[tuple[str, float, float, list[tuple[float, float, float]]]], float]:
    in_bin = work_dir / f"ghc_{tag_prefix}_{n}.in"
    out_bin = work_dir / f"ghc_{tag_prefix}_{n}.out"
    with open(in_bin, "wb") as f:
        f.write(struct.pack("<iiifI", n, n_reps, n_out, float(s0), seed_u32 & 0xFFFFFFFF))
        for x, y, a in base_sqs:
            f.write(struct.pack("<fff", float(x), float(y), float(a)))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    t0 = time.time()
    r = subprocess.run([str(GPU_HARDEN_BIN), "--cavity", str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=90.0)
    wall = time.time() - t0
    if r.returncode != 0 or not out_bin.exists():
        print(f"  WARN gpu_harden --cavity n={n} rc={r.returncode} stderr={r.stderr.strip()}", flush=True)
        return [], wall
    surv = []
    with open(out_bin, "rb") as f:
        on, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            sm, ovm, md, r0 = struct.unpack("<ffif", f.read(16))
            raw = struct.unpack(f"<{on * 3}f", f.read(on * 12))
            sqs = [(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]) for i in range(on)]
            surv.append((f"{tag_prefix}_cm{md}_r{r0:.2f}", float(sm), float(ovm), sqs))
    for p in (in_bin, out_bin):
        p.unlink(missing_ok=True)
    return surv, wall


def _fq_worker(job: tuple[int, str, list, float, int, str]) -> dict:
    n, tag, sqs, a0, seed_i, wd = job
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c47i_{n}_{seed_i}_{os.getpid()}", timeout=60.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "L": None, "sqs": None}
    l_out, out_sqs = res
    return {"n": n, "tag": tag, "ok": True, "L": float(l_out), "sqs": out_sqs}


def _gls_worker(job: tuple[int, str, list, int, int, int, float, int, str]) -> dict:
    n, tag, sqs, ring, cm, ms, a0, seed_i, wd = job
    a_args = ["--ring", str(ring), "--cut-mode", str(cm), "--ms", str(ms), "--shrink", "0.002", "--seed", str(seed_i)]
    fq_args = [
        "--soft-a0", f"{a0:.2f}", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i + 13), "--finish", "--deadline", "25",
    ]
    res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, Path(wd), f"c47ig_{n}_{seed_i}_{os.getpid()}", timeout_anneal=35.0, timeout_fq=60.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "L": None, "sqs": None}
    l_out, out_sqs = res
    return {"n": n, "tag": tag, "ok": True, "L": float(l_out), "sqs": out_sqs}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 47 Step 3: Multi-Basin Diverse Archive ILS")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-oracle", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--arch-slack", type=float, default=0.008)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = (
        [int(x.strip()) for x in args.ns.split(",") if x.strip()]
        if args.ns.strip()
        else pick_top_oracle_targets(store_dir, args.top_oracle)
    )
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 47 [ARCHIVE ILS] START | targets={len(targets)} batch={args.batch_size} "
        f"arch_slack={args.arch_slack} workers={args.workers} start_score={start_score:.10f}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c47_ils_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for bs in range(0, len(targets), args.batch_size):
            batch = targets[bs : bs + args.batch_size]
            print(f"\n=== ARCHIVE BATCH {bs // args.batch_size + 1}: ns={batch} ===", flush=True)
            archives: dict[int, list[dict]] = {}
            base_ls: dict[int, float] = {}
            for n in batch:
                cur_l, sqs = load_store_packing(store_dir, n)
                _, norm_sqs = norm_sqs_to_box(sqs)
                up, h = basin_fp(norm_sqs)
                base_ls[n] = cur_l
                archives[n] = [{"L": cur_l, "sqs": norm_sqs, "up": up, "hist": h, "tag": "store"}]

            # Helper to ingest improvements after each generation
            def flush_wins(gen_name: str) -> bool:
                nonlocal total_wins, total_invalid, cur_score
                best_cand = {}
                for n in batch:
                    if archives[n][0]["L"] < base_ls[n] - 1e-11:
                        best_cand[n] = (archives[n][0]["L"], archives[n][0]["tag"], archives[n][0]["sqs"])
                if not best_cand:
                    return True
                jp = tmp_dir / f"c47_ils_{gen_name}_{bs}.jsonl"
                jp.unlink(missing_ok=True)
                for tn, (_, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c47_ils_{gen_name}_{tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                nw = int(res.get("accepted", res.get("improved", 0)))
                ni = int(res.get("invalid", 0))
                total_wins += nw
                total_invalid += ni
                if ni > 0:
                    print(f"ABORT: invalid={ni}!", flush=True)
                    return False
                if nw > 0:
                    cw, ci = post_win_cascade(store, store_dir, sorted(best_cand.keys()), args.workers, tmp_dir)
                    total_wins += cw
                    total_invalid += ci
                    if ci > 0:
                        return False
                    for tn in best_cand:
                        new_l, new_sqs = load_store_packing(store_dir, tn)
                        base_ls[tn] = new_l
                        _, nsqs = norm_sqs_to_box(new_sqs)
                        up, h = basin_fp(nsqs)
                        try_add_archive(archives[tn], {"L": new_l, "sqs": nsqs, "up": up, "hist": h, "tag": "post_win"}, new_l + args.arch_slack)
                cur_score = float(load_manifest(store_dir)["total_score"])
                return True

            # --- GEN 0: Seed Archive (cavity 256->12 + drop/ins batch 8x4->4) ---
            fq_jobs = []
            for n in batch:
                cur_l = base_ls[n]
                s1, w1 = run_gpu_cavity(n, cur_l, archives[n][0]["sqs"], 256, 12, 47000 + n * 17, tmp_dir, "g0")
                tseeds = build_topo_jump_seeds(store_dir, n, cur_l)[:8]
                s2, w2 = run_gpu_harden_batch(n, cur_l, tseeds, 4, 4, 47200 + n * 29, tmp_dir)
                print(f"  G0 GPU n={n:4d} cav=({len(s1)},{w1:.2f}s) jmp=({len(s2)},{w2:.2f}s)", flush=True)
                for gi, (gtag, _, _, gsqs) in enumerate(s1 + s2):
                    fq_jobs.append((n, gtag, gsqs, 0.10, 47400 + n * 31 + gi * 7, str(tmp_dir)))
            ok0 = 0
            best_dls = {n: 1e9 for n in batch}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in fq_jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok0 += 1
                        n = r["n"]
                        dl = r["L"] - base_ls[n]
                        if dl < best_dls[n]:
                            best_dls[n] = dl
                        _, nsqs = norm_sqs_to_box(r["sqs"])
                        up, h = basin_fp(nsqs)
                        if try_add_archive(archives[n], {"L": r["L"], "sqs": nsqs, "up": up, "hist": h, "tag": r["tag"]}, base_ls[n] + args.arch_slack):
                            if dl < -1e-11:
                                print(f"  [G0 HIT] n={n:4d} [{r['tag']}] dL={dl:+.6e}", flush=True)
            print(f"  G0 DONE fq_ok={ok0}/{len(fq_jobs)} | " + " ".join(f"n{n}(arch={len(archives[n])},dL={best_dls[n]:+.4f})" for n in batch), flush=True)
            if not flush_wins("g0"):
                return 2

            # --- GEN 1: Evolve Top 4 Distinct Basins (cavity 128->3 + GLS r2 c3 x2) ---
            g1_fq, g1_gls = [], []
            for n in batch:
                for bi, b in enumerate(archives[n][:4]):
                    sv, _ = run_gpu_cavity(n, b["L"], b["sqs"], 128, 3, 47500 + n * 37 + bi * 11, tmp_dir, f"g1b{bi}")
                    for gi, (gtag, _, _, gsqs) in enumerate(sv):
                        g1_fq.append((n, gtag, gsqs, 0.12, 47600 + n * 43 + bi * 19 + gi, str(tmp_dir)))
                    for si in range(2):
                        g1_gls.append((n, f"g1b{bi}_gls{si}", b["sqs"], 2, 3, 10000, 0.10, 47700 + n * 53 + bi * 23 + si, str(tmp_dir)))
            ok1 = 0
            best_dls1 = {n: 1e9 for n in batch}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_fq_worker, j) for j in g1_fq] + [ex.submit(_gls_worker, j) for j in g1_gls]
                for fut in as_completed(futs):
                    r = fut.result()
                    if r["ok"]:
                        ok1 += 1
                        n = r["n"]
                        dl = r["L"] - base_ls[n]
                        if dl < best_dls1[n]:
                            best_dls1[n] = dl
                        _, nsqs = norm_sqs_to_box(r["sqs"])
                        up, h = basin_fp(nsqs)
                        if try_add_archive(archives[n], {"L": r["L"], "sqs": nsqs, "up": up, "hist": h, "tag": r["tag"]}, base_ls[n] + min(args.arch_slack, 0.006)):
                            if dl < -1e-11:
                                print(f"  [G1 HIT] n={n:4d} [{r['tag']}] dL={dl:+.6e}", flush=True)
            print(f"  G1 DONE ok={ok1}/{len(g1_fq)+len(g1_gls)} | " + " ".join(f"n{n}(arch={len(archives[n])},dL={best_dls1[n]:+.4f})" for n in batch), flush=True)
            if not flush_wins("g1"):
                return 2

            # --- GEN 2: Deep Finish on Top 4 Distinct Basins (fq soft {0.06,0.16,0.24} + GLS r1 c0) ---
            g2_fq, g2_gls = [], []
            for n in batch:
                for bi, b in enumerate(archives[n][:4]):
                    for a0 in (0.06, 0.16, 0.24):
                        g2_fq.append((n, f"g2b{bi}_a{a0:.2f}", b["sqs"], a0, 47800 + n * 61 + bi * 29 + int(a0 * 100), str(tmp_dir)))
                    g2_gls.append((n, f"g2b{bi}_glsr1c0", b["sqs"], 1, 0, 12000, 0.08, 47900 + n * 67 + bi * 31, str(tmp_dir)))
            ok2 = 0
            best_dls2 = {n: 1e9 for n in batch}
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_fq_worker, j) for j in g2_fq] + [ex.submit(_gls_worker, j) for j in g2_gls]
                for fut in as_completed(futs):
                    r = fut.result()
                    if r["ok"]:
                        ok2 += 1
                        n = r["n"]
                        dl = r["L"] - base_ls[n]
                        if dl < best_dls2[n]:
                            best_dls2[n] = dl
                        _, nsqs = norm_sqs_to_box(r["sqs"])
                        up, h = basin_fp(nsqs)
                        if try_add_archive(archives[n], {"L": r["L"], "sqs": nsqs, "up": up, "hist": h, "tag": r["tag"]}, base_ls[n] + args.arch_slack):
                            if dl < -1e-11:
                                print(f"  [G2 HIT] n={n:4d} [{r['tag']}] dL={dl:+.6e}", flush=True)
            print(f"  G2 DONE ok={ok2}/{len(g2_fq)+len(g2_gls)} | " + " ".join(f"n{n}(arch={len(archives[n])},dL={best_dls2[n]:+.4f})" for n in batch), flush=True)
            if not flush_wins("g2"):
                return 2
            print(f"  BATCH SUMMARY elapsed={time.time()-t0:.1f}s wins={total_wins} invalid={total_invalid} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}", flush=True)

    print(
        f"\nCYCLE 47 [ARCHIVE ILS] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
