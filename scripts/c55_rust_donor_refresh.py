#!/usr/bin/env python3
"""Cycle 55 (Wave 14) Step 1: Refresh all 5 Rust cross-donor engines on the 253 new Don Yin champions.

Runs `fault-dp`, `oblique-stretch`, `graft-milp`, `family-scale`, and `rfom-full`
against the refreshed `22.0226756577` store targeting all 26 remaining gap puzzles,
directly ingests strictly improving candidates, then `fq`-polishes top near-misses
(`L_est < cur_L + 0.030`, up to 12/puzzle) and cascades any winners!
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
from squares.fq_bridge import (  # type: ignore
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_remaining_gaps() -> list[int]:
    rows = []
    with (ROOT / "scratch/gap_table.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gs = float(r["gap_score"])
            if gs > 1e-8:
                rows.append((gs, int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows]


def _fq_worker(job: tuple[int, str, list, float, int, str]) -> dict:
    n, tag, sqs, cur_l, seed_i, wd = job
    fq_args = [
        "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c55r_{n}_{seed_i}_{os.getpid()}", timeout=65.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 55 Step 1: Rust Cross-Donor Refresh")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    targets = load_remaining_gaps()
    ns_csv = ",".join(map(str, targets))
    entries = load_manifest(store_dir)["puzzles"]
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(f"CYCLE 55 [RUST DONOR REFRESH] START | targets({len(targets)})={ns_csv} start_score={start_score:.10f}", flush=True)

    with tempfile.TemporaryDirectory(prefix="c55_rust_") as tmp_s:
        tmp_dir = Path(tmp_s)
        cmds = [
            ("fault-dp", [RUST_BIN, "fault-dp", "--store", str(store_dir), "--ns", ns_csv, "--near-margin", "0.020", "--top-k", "12", "--stretch-top", "240", "--threads", str(args.workers), "--out-jsonl", str(tmp_dir / "fault_dp.jsonl")], 300),
            ("oblique-stretch", [RUST_BIN, "oblique-stretch", "--store", str(store_dir), "--ns", ns_csv, "--ov-tol", "0.020", "--max-milp", "400", "--threads", str(args.workers), "--out-jsonl", str(tmp_dir / "oblique_stretch.jsonl")], 300),
            ("graft-milp", [RUST_BIN, "graft-milp", "--store", str(store_dir), "--ns", ns_csv, "--ov-tol", "0.016", "--l-headroom", "0.008", "--max-milp-per-n", "400", "--threads", str(args.workers), "--out-jsonl", str(tmp_dir / "graft_milp.jsonl")], 300),
            ("family-scale", [RUST_BIN, "family-scale", "--store", str(store_dir), "--ns", ns_csv, "--max-relax", "96", "--threads", str(args.workers), "--out-jsonl", str(tmp_dir / "family_scale.jsonl")], 300),
        ]
        files = []
        for name, cmd, tout in cmds:
            ts = time.time()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=tout)
                jp = Path(cmd[-1])
                cnt = sum(1 for _ in jp.open("r", encoding="utf-8")) if jp.exists() else 0
                print(f"  [{name}] rc={r.returncode} emitted={cnt} dt={time.time()-ts:.1f}s", flush=True)
                if r.returncode != 0 and r.stderr.strip():
                    print(f"    stderr: {r.stderr.strip()[:240]}", flush=True)
                if jp.exists() and cnt > 0:
                    files.append((name, jp))
            except subprocess.TimeoutExpired:
                jp = Path(cmd[-1])
                cnt = sum(1 for _ in jp.open("r", encoding="utf-8")) if jp.exists() else 0
                print(f"  [{name}] TIMEOUT after {tout}s (partial emitted={cnt})", flush=True)
                if jp.exists() and cnt > 0:
                    files.append((name, jp))

        # rfom-full over Top-10 gaps (45s timeout each)
        rfom_jp = tmp_dir / "rfom.jsonl"
        ts = time.time()
        rfom_ok = 0
        for n in targets[:10]:
            try:
                r = subprocess.run(
                    [RUST_BIN, "rfom-full", "--store", str(store_dir), "--n", str(n), "--max-voids", "40", "--max-drops", "32", "--max-teleports", "60", "--threads", str(args.workers), "--out-jsonl", str(rfom_jp)],
                    capture_output=True, text=True, timeout=45,
                )
                if r.returncode == 0:
                    rfom_ok += 1
            except subprocess.TimeoutExpired:
                pass
        rfom_cnt = sum(1 for _ in rfom_jp.open("r", encoding="utf-8")) if rfom_jp.exists() else 0
        print(f"  [rfom-full] ok={rfom_ok}/10 emitted={rfom_cnt} dt={time.time()-ts:.1f}s", flush=True)
        if rfom_jp.exists() and rfom_cnt > 0:
            files.append(("rfom-full", rfom_jp))

        # Direct ingest of strictly improving raw candidates + collect near-misses
        direct_jp = tmp_dir / "direct.jsonl"
        near_by_n: dict[int, list[tuple[float, str, list]]] = {}
        direct_cnt = 0
        for name, jp in files:
            with jp.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    n = int(rec["n"])
                    if str(n) not in entries:
                        continue
                    cur_l = float(entries[str(n)]["L_str"])
                    l_est = float(rec.get("L_est", cur_l + 1.0))
                    src = f"{name}_{rec.get('source', '')}"
                    if l_est < cur_l - 1e-11:
                        with direct_jp.open("a", encoding="utf-8") as out:
                            out.write(line)
                        direct_cnt += 1
                    if l_est < cur_l + 0.030:
                        sqs = [(float(s["x"]), float(s["y"]), float(s["angle"])) for s in rec["squares"]]
                        near_by_n.setdefault(n, []).append((l_est - cur_l, src, sqs))

        won_all: set[int] = set()
        if direct_cnt > 0:
            rep = store.ingest_jsonl(direct_jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", 0))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[direct ingest] cand={direct_cnt} acc={acc} inv={inv} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                return 2
            if acc > 0:
                entries = load_manifest(store_dir)["puzzles"]

        # FQ polish top 12 near-misses per puzzle
        fq_jobs = []
        for n in sorted(near_by_n.keys()):
            cur_l = float(entries[str(n)]["L_str"])
            cands = sorted(near_by_n[n], key=lambda t: t[0])[:12]
            for idx, (_, tag, sqs) in enumerate(cands):
                fq_jobs.append((n, tag, sqs, cur_l, 55000 + n * 31 + idx, tmp_s))

        print(f"[fq near-miss] launching {len(fq_jobs)} fq quenches across {len(near_by_n)} puzzles...", flush=True)
        best_cand: dict[int, tuple[float, str, list]] = {}
        ok_cnt = 0
        best_dl = 1e9
        best_tag = ""
        if fq_jobs:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for f in as_completed([ex.submit(_fq_worker, j) for j in fq_jobs]):
                    res = f.result()
                    if res["ok"]:
                        ok_cnt += 1
                        dl = float(res["dl"])
                        if dl < best_dl:
                            best_dl, best_tag = dl, f"n={res['n']} {res['tag']}"
                        if dl < -1e-11 and res["sqs"] is not None:
                            tn = res["n"]
                            if tn not in best_cand or dl < best_cand[tn][0]:
                                best_cand[tn] = (dl, res["tag"], res["sqs"])
                                print(f"  *** HIT n={tn} [{res['tag']}] dL={dl:+.6e}", flush=True)
        print(f"[fq done] ok={ok_cnt}/{len(fq_jobs)} hits={len(best_cand)} best_dL={best_dl:+.3e} ({best_tag})", flush=True)

        if best_cand:
            jp_w = tmp_dir / "c55_rust_fq.jsonl"
            for tn, (_, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp_w, tn, sqs, f"c55_{tag[:40]}")
            rep = store.ingest_jsonl(jp_w, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", 0))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[fq ingest] acc={acc} inv={inv} dS={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                return 2
            if acc > 0:
                won_all.update(best_cand.keys())

        if won_all:
            wn = sorted(won_all)
            cw, cinv, cur_score = post_win_cascade(store, store_dir, wn, tmp_dir, args.workers, "c55r")
            total_wins += cw
            total_invalid += cinv
            fh_env = os.environ.copy()
            fh_env["CUDA_VISIBLE_DEVICES"] = "0"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/c47_fresh_harvest.py"), "--ns", ",".join(map(str, wn)), "--workers", str(args.workers)],
                env=fh_env,
                check=False,
            )
            cur_score = float(load_manifest(store_dir)["total_score"])

    print(
        f"CYCLE 55 [RUST DONOR REFRESH] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={cur_score-start_score:+.3e} total={cur_score:.10f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
