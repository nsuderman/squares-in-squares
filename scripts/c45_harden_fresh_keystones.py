#!/usr/bin/env python3
"""Cycle 45 Step 2: From-Scratch Nakajima `harden fresh` Keystone Crack Campaign.

Attacks low-n high-gap keystones (`229, 305, 401, 410, 417, 450`) from random disks
using `third_party/evand_packer/target/release/harden fresh` -> `fq --soft-a0 0.08`
(NO `--soft-compress`) -> strict `BestStore.ingest_jsonl(..., require_float64_roundtrip=True)`
-> `post_win_cascade`.
"""
from __future__ import annotations

import argparse
import math
import os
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
from c41_smooth_gls_campaign import (  # type: ignore
    TOP50_LIVE,
    load_manifest,
    post_win_cascade,
)
from squares.fq_bridge import (  # type: ignore
    HARDEN_BIN,
    cfg_to_packing,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore


def angle_summary(sqs: list[tuple[float, float, float]]) -> str:
    ang = Counter()
    up = 0
    for _, _, a in sqs:
        deg = math.degrees(a) % 90.0
        if deg > 45.0:
            deg -= 90.0
        if abs(deg) < 2.0:
            up += 1
        else:
            ang[round(deg / 2.0) * 2] += 1
    return f"up={up} tilt={len(sqs)-up} top={ang.most_common(6)}"


def _fresh_worker(job: tuple[int, int, int, int, int, float, float, str]) -> dict:
    n, seed, compact, morph, settle, mu, cur_l, work_dir_s = job
    work_dir = Path(work_dir_s)
    mid_cfg = work_dir / f"hf_{n}_{seed}_{os.getpid()}.cfg"
    t0 = time.time()
    try:
        cmd = [
            str(HARDEN_BIN), "fresh",
            "--n", str(n),
            "--seed", str(seed),
            "--compact", str(compact),
            "--morph", str(morph),
            "--settle", str(settle),
            "--mu", str(mu),
            "--anneal", "1",
            "--out", str(mid_cfg),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180.0)
        if r.returncode != 0 or not mid_cfg.exists() or mid_cfg.stat().st_size == 0:
            return {"n": n, "seed": seed, "mu": mu, "ok": False, "mid_s": None, "l_out": None, "dl": None, "sec": time.time() - t0, "sqs": None}
        mid_s, mid_sqs = cfg_to_packing(mid_cfg)
        if not math.isfinite(mid_s) or mid_s > math.sqrt(n) * 1.25:
            return {"n": n, "seed": seed, "mu": mu, "ok": False, "mid_s": mid_s, "l_out": None, "dl": None, "sec": time.time() - t0, "sqs": None}
        fq_args = [
            "--soft-a0", "0.08", "--soft-steps", "22", "--soft-kick", "0.010",
            "--loosen", "1.008", "--mu-max", "1e4",
            "--seed", str(seed + 100003), "--finish", "--deadline", "25",
        ]
        res = run_fq_quench(mid_sqs, fq_args, work_dir, f"hffq_{n}_{seed}_{os.getpid()}", timeout=60.0)
        if res is None:
            return {"n": n, "seed": seed, "mu": mu, "ok": False, "mid_s": mid_s, "l_out": None, "dl": None, "sec": time.time() - t0, "sqs": None}
        l_out, out_sqs = res
        dl = l_out - cur_l
        return {
            "n": n, "seed": seed, "mu": mu, "ok": True,
            "mid_s": mid_s, "l_out": l_out, "dl": dl,
            "sec": time.time() - t0,
            "sqs": out_sqs if dl < -1e-11 else None,
        }
    except Exception:
        return {"n": n, "seed": seed, "mu": mu, "ok": False, "mid_s": None, "l_out": None, "dl": None, "sec": time.time() - t0, "sqs": None}
    finally:
        try:
            if mid_cfg.exists():
                mid_cfg.unlink()
        except OSError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Cycle 45 Step 2: harden fresh keystone crack campaign")
    ap.add_argument("--plan", default="229:72,305:48,401:24,410:24,417:24,450:24",
                    help="Comma-separated n:n_seeds pairs")
    ap.add_argument("--compact", type=int, default=3000)
    ap.add_argument("--morph", type=int, default=20000)
    ap.add_argument("--morph-big", type=int, default=0, help="Override --morph for n >= 401 (0=same)")
    ap.add_argument("--settle", type=int, default=2000)
    ap.add_argument("--mus", default="0.015,0.02,0.03")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed-base", type=int, default=45100)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    mus = [float(x.strip()) for x in args.mus.split(",") if x.strip()]
    plan: list[tuple[int, int]] = []
    for item in args.plan.split(","):
        item = item.strip()
        if not item:
            continue
        ns, cs = item.split(":")
        plan.append((int(ns), int(cs)))

    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    print(
        f"CYCLE 45 [HARDEN FRESH] START | plan={plan} compact={args.compact} "
        f"morph={args.morph} morph_big={args.morph_big or args.morph} settle={args.settle} "
        f"mus={mus} workers={args.workers} start_score={start_score:.10f}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="c45_hf_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for n, n_seeds in plan:
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            cur_l = float(entries[str(n)]["L_str"])
            morph_n = (args.morph_big if (args.morph_big > 0 and n >= 401) else args.morph)
            jobs = [
                (n, args.seed_base + n * 1000 + i, args.compact, morph_n, args.settle, mus[i % len(mus)], cur_l, str(tmp_dir))
                for i in range(n_seeds)
            ]
            tp = time.time()
            ok = 0
            best_dl = 1e9
            best_l = 1e9
            best_seed = -1
            best_mu = 0.0
            best_sqs = None
            secs = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
                for fut in as_completed([ex.submit(_fresh_worker, j) for j in jobs]):
                    r = fut.result()
                    secs.append(r["sec"])
                    if r["ok"]:
                        ok += 1
                        if r["dl"] < best_dl:
                            best_dl = r["dl"]
                            best_l = r["l_out"]
                            best_seed = r["seed"]
                            best_mu = r["mu"]
                        if r["sqs"] is not None:
                            if best_sqs is None or r["l_out"] < best_l or r["dl"] == best_dl:
                                best_sqs = r["sqs"]
                            print(
                                f"  HIT n={n:4d} seed={r['seed']} mu={r['mu']} "
                                f"L={r['l_out']:.7f} dL={r['dl']:+.6e} | {angle_summary(r['sqs'])}",
                                flush=True,
                            )

            nw = 0
            if best_sqs is not None:
                jp = tmp_dir / f"hf_win_{n}.jsonl"
                jp.unlink(missing_ok=True)
                write_jsonl_candidate(jp, n, best_sqs, f"c45_hf_s{best_seed}_mu{best_mu}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                nw = int(res.get("accepted", res.get("improved", 0)))
                ni = int(res.get("invalid", 0))
                total_wins += nw
                total_invalid += ni
                if ni > 0:
                    print(f"ABORT: invalid={ni}!", flush=True)
                    return 2
                if nw > 0:
                    cw, ci = post_win_cascade(store, store_dir, [n], args.workers, tmp_dir)
                    nw += cw
                    total_wins += cw
                    total_invalid += ci
                    if ci > 0:
                        print(f"ABORT: cascade invalid={ci}!", flush=True)
                        return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            avg_s = sum(secs) / max(1, len(secs))
            max_s = max(secs) if secs else 0.0
            print(
                f"  n={n:4d} cur_L={cur_l:.6f} ok={ok:2d}/{n_seeds:2d} "
                f"avg={avg_s:.1f}s max={max_s:.1f}s wall={time.time()-tp:.1f}s "
                f"best_dL={best_dl:+.5f} (seed={best_seed},mu={best_mu}) "
                f"wins={nw} score={cur_score:.10f}",
                flush=True,
            )

    print(
        f"CYCLE 45 [HARDEN FRESH] DONE in {time.time()-t0:.1f}s | wins={total_wins} "
        f"invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
