#!/usr/bin/env python3
"""Cycle 51 (Wave 10): Exact Bipartite König MIS Rotated-Lattice Block Search Campaign.

Runs `squares-solver konig-search` across target puzzles (from-scratch global topologies
synthesizing 4-quadrant upright sublattices + single/dual/donor-fitted tilted crystal
lattices via exact Hopcroft-Karp / König MIS), then heals emitted candidates via:
  - Direct rigid `fq` (`--loosen 1.003`) when `raw_ov < 0.02`,
  - Soft `fq` (`--soft-a0 0.08` and `0.14`, NO `--soft-compress`),
  - GPU-0 `cuda/gpu_harden --batch` (`RTX 5060 Ti` ONLY) -> `fq --soft-a0 0.08`.
Strictly ingests improvements (`require_float64_roundtrip=True`, `invalid == 0`) and
immediately triggers `post_win_cascade` + `c47_fresh_harvest.py` on any winners.
"""
from __future__ import annotations

import argparse
import csv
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
from c46_gpu_harden_campaign import norm_sqs_to_box, run_gpu_harden_batch  # type: ignore
from squares.fq_bridge import (  # type: ignore
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0267936284
RUST_BIN = ROOT / "rust/target/release/squares-solver"
K2P1_TARGETS = [401, 530, 577, 677, 730, 785, 842, 901]


def load_top_oracle_gaps(k: int = 50) -> list[int]:
    p = ROOT / "scratch/gap_table.csv"
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["gap_score"]), int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def _fq_worker(job: tuple[int, str, list, float, str, int, str]) -> dict:
    n, tag, sqs, cur_l, mode, seed_i, wd = job
    if mode == "rigid":
        fq_args = ["--loosen", "1.003", "--mu-max", "1e4", "--finish", "--deadline", "25"]
    elif mode == "a08":
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i), "--finish", "--deadline", "25",
        ]
    else:
        fq_args = [
            "--soft-a0", "0.14", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed_i), "--finish", "--deadline", "25",
        ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c51k_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": f"{mode}_{tag}", "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": f"{mode}_{tag}", "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def parse_ov_from_src(src: str) -> float:
    for part in src.split("_"):
        if part.startswith("ov") and part[2:].isdigit():
            return int(part[2:]) / 1000.0
    return 0.05


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 51: Exact Bipartite König MIS Block Search Campaign")
    ap.add_argument("--ns", default="")
    ap.add_argument("--top-oracle", type=int, default=50)
    ap.add_argument("--trials", type=int, default=16000)
    ap.add_argument("--max-out", type=int, default=20)
    ap.add_argument("--l-deltas", default="-0.006,-0.0025,-0.0005,0.001")
    ap.add_argument("--ov-tols", default="0.0,0.025,0.055")
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    if args.ns.strip():
        targets = sorted({int(x.strip()) for x in args.ns.split(",") if x.strip()})
    else:
        targets = sorted(set(load_top_oracle_gaps(args.top_oracle)) | set(K2P1_TARGETS))

    manifest = load_manifest(store_dir)
    entries = manifest["puzzles"]
    start_score = float(manifest["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 51 [KONIG MIS BLOCK SEARCH] START | targets={len(targets)} trials={args.trials} "
        f"max_out={args.max_out} l_deltas={args.l_deltas} ov_tols={args.ov_tols} "
        f"gpu={not args.no_gpu} start_score={start_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c51_konig_") as tmp_s:
        tmp_dir = Path(tmp_s)
        k_jsonl = tmp_dir / "konig_raw.jsonl"
        cmd = [
            str(RUST_BIN), "konig-search",
            "--store", str(store_dir),
            "--ns", ",".join(map(str, targets)),
            "--out-jsonl", str(k_jsonl),
            "--trials", str(args.trials),
            "--max-out", str(args.max_out),
            f"--l-deltas={args.l_deltas}",
            f"--ov-tols={args.ov_tols}",
            "--seed", str(args.seed),
            "--threads", str(args.workers),
        ]
        r = subprocess.run(cmd, text=True, check=True)
        _ = r

        by_n: dict[int, list[tuple[str, float, list]]] = {}
        if k_jsonl.exists() and k_jsonl.stat().st_size > 0:
            with k_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    n = int(rec["n"])
                    src = str(rec["source"])
                    ov = parse_ov_from_src(src)
                    sqs = [(float(s["x"]), float(s["y"]), float(s["angle"])) for s in rec["squares"]]
                    by_n.setdefault(n, []).append((src, ov, sqs))

        tot_emitted = sum(len(v) for v in by_n.values())
        print(f"[konig emit] {tot_emitted} candidates across {len(by_n)}/{len(targets)} targets", flush=True)
        if tot_emitted == 0:
            print("CYCLE 51 DONE: 0 emitted candidates.", flush=True)
            return 0

        # Build FQ jobs + GPU-0 harden batch jobs
        fq_jobs = []
        gpu_kept = 0
        gpu_s = 0.0
        for n in sorted(by_n.keys()):
            cur_l = float(entries[str(n)]["L_str"])
            cands = by_n[n]
            for idx, (src, ov, sqs) in enumerate(cands):
                if ov < 0.02:
                    fq_jobs.append((n, src, sqs, cur_l, "rigid", 10000 + n * 37 + idx, tmp_s))
                fq_jobs.append((n, src, sqs, cur_l, "a08", 20000 + n * 37 + idx, tmp_s))
                if idx < 8:
                    fq_jobs.append((n, src, sqs, cur_l, "a14", 30000 + n * 37 + idx, tmp_s))
            if not args.no_gpu:
                gh_seeds = [(src, norm_sqs_to_box(sqs)[1]) for src, _, sqs in cands[:8]]
                surv, wt = run_gpu_harden_batch(
                    n, cur_l, gh_seeds, reps_per_seed=12, n_out=4, seed_u32=61000 + n, work_dir=tmp_dir
                )
                gpu_s += wt
                gpu_kept += len(surv)
                for si, (stag, _, _, gsqs) in enumerate(surv):
                    fq_jobs.append((n, f"gh_{stag}", gsqs, cur_l, "a08", 40000 + n * 37 + si, tmp_s))

        print(f"[gpu_harden] kept={gpu_kept} gpu_s={gpu_s:.1f}s | launching {len(fq_jobs)} fq quenches...", flush=True)

        ok_cnt = 0
        best_dl = 1e9
        best_tag = ""
        best_cand: dict[int, tuple[float, str, list]] = {}
        t_fq = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_fq_worker, j) for j in fq_jobs]
            done = 0
            for f in as_completed(futs):
                done += 1
                res = f.result()
                if res["ok"]:
                    ok_cnt += 1
                    dl = float(res["dl"])
                    if dl < best_dl:
                        best_dl = dl
                        best_tag = f"n={res['n']} {res['tag']}"
                    if dl < -1e-11 and res["sqs"] is not None:
                        tn = res["n"]
                        if tn not in best_cand or dl < best_cand[tn][0]:
                            best_cand[tn] = (dl, res["tag"], res["sqs"])
                            print(f"  *** HIT n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
                if done % 150 == 0 or done == len(fq_jobs):
                    print(
                        f"  [fq {done}/{len(fq_jobs)}] ok={ok_cnt} hits={len(best_cand)} "
                        f"best_dL={best_dl:+.3e} ({best_tag}) elapsed={time.time()-t_fq:.0f}s",
                        flush=True,
                    )

        won_ns: list[int] = []
        if best_cand:
            jp = tmp_dir / "c51_konig.jsonl"
            for tn, (_, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c51_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", rep.get("improved", 0)))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[ingest] accepted={acc} invalid={inv} delta={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                print("ABORT: invalid > 0 in c51_konig_block_campaign!", flush=True)
                return 2
            if acc > 0:
                won_ns = sorted(best_cand.keys())
                casc_w, casc_inv, cur_score = post_win_cascade(store, store_dir, won_ns, tmp_dir, args.workers, "c51k")
                total_wins += casc_w
                total_invalid += casc_inv
                (ROOT / "scratch/c51_winners.json").write_text(json.dumps(won_ns), encoding="utf-8")
                # Immediate 4-pronged fresh harvest on winners!
                print(f"--- Immediate c47_fresh_harvest on König winners {won_ns} ---", flush=True)
                fh_env = os.environ.copy()
                fh_env["CUDA_VISIBLE_DEVICES"] = "0"
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts/c47_fresh_harvest.py"), "--ns", ",".join(map(str, won_ns)), "--workers", str(args.workers)],
                    env=fh_env,
                    check=False,
                )
                cur_score = float(load_manifest(store_dir)["total_score"])

    print(
        f"CYCLE 51 [KONIG MIS] DONE in {time.time()-t0:.1f}s | emitted={tot_emitted} "
        f"gpu_kept={gpu_kept} fq_ok={ok_cnt}/{len(fq_jobs)} wins={total_wins} invalid={total_invalid} "
        f"best_dL={best_dl:+.3e} ({best_tag}) delta_score={cur_score-start_score:+.3e} "
        f"total={cur_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
