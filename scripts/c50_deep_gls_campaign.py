#!/usr/bin/env python3
"""Cycle 50 Step 3: Deep Long-Horizon Pair-Swap GLS Campaign (`anneal.rs` cut_mode 0,2,3,4,5).

Runs 8 upgraded `anneal gls` trajectories per puzzle (`--ms 22000 --ring 2 --ng 48 --nl 24
--pair-moves 16`) across `(cut_mode, shrink)` in:
  (0, 0.002), (2, 0.0025), (3, 0.0025), (4, 0.002),
  (4, 0.004), (5, 0.002),  (5, 0.004),  (0, 0.005).
Quenches feasible / low-overlap (`overlap < 1e-4` or best per puzzle) outputs via
`fq --soft-a0 0.12 --soft-steps 22 --soft-kick 0.010 --loosen 1.008 --mu-max 1e4 --finish`.
Strictly ingests improvements (`require_float64_roundtrip=True`, `invalid == 0`) and
immediately runs `post_win_cascade` on any winners.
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
    ANNEAL_BIN,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0267936284
K2P1_TARGETS = [401, 530, 577, 677, 730, 785, 842, 901]
SCHEDULE = [
    (0, 0.0020),
    (2, 0.0025),
    (3, 0.0025),
    (4, 0.0020),
    (4, 0.0040),
    (5, 0.0020),
    (5, 0.0040),
    (0, 0.0050),
]


def load_top_oracle_gaps(k: int = 30) -> list[int]:
    p = ROOT / "scratch/gap_table.csv"
    rows = []
    with p.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((float(r["gap_score"]), int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def _gls_only_worker(job: tuple[int, int, float, int, list, float, int, int, str]) -> dict:
    n, cm, sh, seed_i, sqs, cur_l, ms, pair_moves, wd = job
    wdir = Path(wd)
    tag = f"dgls_{n}_c{cm}_s{int(sh*10000)}_{seed_i}_{os.getpid()}"
    in_cfg = wdir / f"{tag}.in"
    out_cfg = wdir / f"{tag}.out"
    packing_to_cfg(sqs, in_cfg)
    cmd = [
        str(ANNEAL_BIN), "gls",
        "--in", str(in_cfg),
        "--out", str(out_cfg),
        "--cut-mode", str(cm),
        "--shrink", f"{sh:.5f}",
        "--ms", str(ms),
        "--ring", "2",
        "--ng", "48",
        "--nl", "24",
        "--pair-moves", str(pair_moves),
        "--seed", str(seed_i),
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=max(45.0, ms / 1000.0 + 35.0))
        in_cfg.unlink(missing_ok=True)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            out_cfg.unlink(missing_ok=True)
            return {"n": n, "cm": cm, "sh": sh, "ok": False, "ov": 1e9, "mid_s": cur_l, "out_cfg": None, "tag": tag}
        ov = 1e9
        mid_s = cur_l
        feas = False
        line = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if line.startswith("{"):
            info = json.loads(line)
            ov = float(info.get("overlap", 1e9))
            mid_s = float(info.get("s", cur_l))
            feas = bool(info.get("feasible", False))
        # Immediately quench if promising (< 1e-4 or feasible); keep file path otherwise for fallback best-of-8
        return {"n": n, "cm": cm, "sh": sh, "ok": True, "ov": ov, "feas": feas, "mid_s": mid_s, "out_cfg": str(out_cfg), "seed_i": seed_i, "cur_l": cur_l, "tag": tag}
    except Exception:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)
        return {"n": n, "cm": cm, "sh": sh, "ok": False, "ov": 1e9, "mid_s": cur_l, "out_cfg": None, "tag": tag}


def _fq_worker(job: tuple[int, str, str, float, int, str]) -> dict:
    n, tag, cfg_path, cur_l, seed_i, wd = job
    try:
        _, sqs = cfg_to_packing(Path(cfg_path))
    except Exception:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    fq_args = [
        "--soft-a0", "0.12", "--soft-steps", "22", "--soft-kick", "0.010",
        "--loosen", "1.008", "--mu-max", "1e4",
        "--seed", str(seed_i + 17), "--finish", "--deadline", "25",
    ]
    res = run_fq_quench(sqs, fq_args, Path(wd), f"c50fq_{n}_{seed_i}_{os.getpid()}", timeout=60.0)
    if res is None:
        return {"n": n, "tag": tag, "ok": False, "l_out": None, "dl": None, "sqs": None}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "tag": tag, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 50 Step 3: Deep Pair-Swap GLS Campaign")
    ap.add_argument("--top-oracle", type=int, default=30)
    ap.add_argument("--ms", type=int, default=22000)
    ap.add_argument("--pair-moves", type=int, default=16)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    ap.add_argument("--ns", default="")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    if args.ns.strip():
        targets = sorted({int(x.strip()) for x in args.ns.split(",") if x.strip()})
    else:
        targets = sorted(set(load_top_oracle_gaps(args.top_oracle)) | set(K2P1_TARGETS))
    manifest = load_manifest(store_dir)
    start_score = float(manifest["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 50 [DEEP PAIR-SWAP GLS] START | targets={len(targets)} sched={len(SCHEDULE)} "
        f"ms={args.ms} pair_moves={args.pair_moves} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c50_dgls_") as tmp_s:
        tmp_dir = Path(tmp_s)
        gls_jobs = []
        for n in targets:
            cur_l, sqs = load_store_packing(store_dir, n)
            for idx, (cm, sh) in enumerate(SCHEDULE):
                gls_jobs.append((n, cm, sh, 50000 + n * 13 + idx, sqs, cur_l, args.ms, args.pair_moves, tmp_s))

        by_n: dict[int, list[dict]] = {n: [] for n in targets}
        done = 0
        feas_cnt = 0
        low_ov_cnt = 0
        t_gls = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_gls_only_worker, j) for j in gls_jobs]
            for f in as_completed(futs):
                done += 1
                res = f.result()
                if res["ok"]:
                    by_n[res["n"]].append(res)
                    if res.get("feas"):
                        feas_cnt += 1
                    if res["ov"] < 1e-4:
                        low_ov_cnt += 1
                if done % 32 == 0 or done == len(gls_jobs):
                    print(
                        f"  [gls {done}/{len(gls_jobs)}] feas={feas_cnt} ov<1e-4={low_ov_cnt} "
                        f"elapsed={time.time()-t_gls:.0f}s",
                        flush=True,
                    )

        # Select every ov < 1e-4 plus best 2 of 8 per puzzle for FQ quench
        fq_jobs = []
        for n in targets:
            runs = sorted(by_n[n], key=lambda r: (0 if r["feas"] else 1, r["ov"], r["mid_s"]))
            picked = []
            seen_tags = set()
            for r in runs:
                if r["ov"] < 1e-4 or len(picked) < 2:
                    if r["out_cfg"] and r["tag"] not in seen_tags:
                        seen_tags.add(r["tag"])
                        picked.append(r)
            for r in picked:
                tag = f"gls_c{r['cm']}_s{int(r['sh']*10000)}"
                fq_jobs.append((n, tag, r["out_cfg"], r["cur_l"], r["seed_i"], tmp_s))

        print(f"[gls done in {time.time()-t_gls:.0f}s] launching {len(fq_jobs)} fq quenches (feas={feas_cnt}, low_ov={low_ov_cnt})...", flush=True)

        ok_cnt = 0
        best_dl = 1e9
        best_tag = ""
        best_cand: dict[int, tuple[float, str, list]] = {}
        t_fq = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_fq_worker, j) for j in fq_jobs]
            done_q = 0
            for f in as_completed(futs):
                done_q += 1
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
                if done_q % 40 == 0 or done_q == len(fq_jobs):
                    print(f"  [fq {done_q}/{len(fq_jobs)}] ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e} ({best_tag}) elapsed={time.time()-t_fq:.0f}s", flush=True)

        won_ns: list[int] = []
        if best_cand:
            jp = tmp_dir / "c50_dgls.jsonl"
            for tn, (_, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp, tn, sqs, f"c50_{tag}")
            rep = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
            acc = int(rep.get("accepted", rep.get("improved", 0)))
            inv = int(rep.get("invalid", 0))
            total_wins += acc
            total_invalid += inv
            cur_score = float(rep["total_score"])
            print(f"[ingest] accepted={acc} invalid={inv} delta={rep['delta_score']:+.3e} total={cur_score:.10f}", flush=True)
            if inv > 0:
                print("ABORT: invalid > 0 in c50_deep_gls_campaign!", flush=True)
                return 2
            if acc > 0:
                won_ns = sorted(best_cand.keys())
                casc_w, casc_inv, cur_score = post_win_cascade(store, store_dir, won_ns, tmp_dir, args.workers, "c50dgls")
                total_wins += casc_w
                total_invalid += casc_inv
                (ROOT / "scratch/c50_dgls_winners.json").write_text(json.dumps(won_ns), encoding="utf-8")

    print(
        f"CYCLE 50 [DEEP PAIR-SWAP GLS] DONE in {time.time() - t0:.1f}s | gls_jobs={len(gls_jobs)} "
        f"feas={feas_cnt} fq_ok={ok_cnt}/{len(fq_jobs)} wins={total_wins} invalid={total_invalid} "
        f"best_dL={best_dl:+.3e} ({best_tag}) delta_score={cur_score - start_score:+.3e} "
        f"total={cur_score:.10f} (gap50={cur_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
