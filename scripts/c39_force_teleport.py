#!/usr/bin/env python3
"""Cycle 39 Pillar 39A: KKT Force-Guided Non-Local Mass-Teleportation & Arch-Targeted Rounded NPT-MC.

Uses exact KKT dual contact loads from `squares-solver force-map` to break rigid load-bearing
arches non-locally:
  - Op A1: Non-local arch-to-void mass teleportation (`k in 1, 2, 3` highest-force or
    connected arch-cluster squares teleported directly into zero-force void peaks).
  - Op A2: KKT force-chain hotspot targeted rounded-square NPT-MC (`anneal sched` centered
    on the 2 sharpest spatially separated load-bearing hotspots).
  - Op A3: Immediate 2-ring BFS-GLS follow-up on any move landing within `dL < +0.003`.

All accepted improvements are strictly certified with `require_float64_roundtrip=True`
and cascaded via Rust `closure`.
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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c39_cross_size_transplant import (  # type: ignore
    drop_indices_from_force_map,
    find_void_peaks,
    fmt_bar,
    load_manifest,
    median_nn_angle,
    run_force_map,
    select_gap_info,
    shift_to_box,
)
from squares.fq_bridge import (  # type: ignore
    ANNEAL_BIN,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0295280344
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
HOTSPOT_MELT_CFGS: list[tuple[float, float]] = [
    (5.5, 0.28),
    (5.5, 0.36),
    (8.0, 0.28),
    (8.0, 0.36),
]


def _pick_force_hotspots(top_loaded: list, L: float) -> list[tuple[str, float, float]]:
    if not top_loaded:
        return [("h1", 0.5 * L, 0.5 * L), ("h2", 0.75 * L, 0.75 * L)]
    x0, y0 = float(top_loaded[0][1]), float(top_loaded[0][2])
    h1 = (x0, y0)
    h2 = None
    for row in top_loaded[1:20]:
        rx, ry = float(row[1]), float(row[2])
        if (rx - x0) ** 2 + (ry - y0) ** 2 >= 16.0:
            h2 = (rx, ry)
            break
    if h2 is None:
        sub = top_loaded[: min(10, len(top_loaded))]
        h2 = (
            float(np.mean([float(r[1]) for r in sub])),
            float(np.mean([float(r[2]) for r in sub])),
        )
    return [("h1", h1[0], h1[1]), ("h2", h2[0], h2[1])]


def _tele_worker(args: tuple) -> dict:
    n, cur_l, tag, sqs, seed, work_dir_s = args
    wd = Path(work_dir_s)
    res = run_fq_quench(
        sqs,
        ["--soft-a0", "0.20", "--soft-steps", "22", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "25"],
        wd,
        f"c39at_{n}_{seed}_{os.getpid()}",
        timeout=80.0,
    )
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    return {"n": n, "ok": True, "l_out": res[0], "dl": res[0] - cur_l, "sqs": res[1], "tag": tag}


def _arch_melt_worker(args: tuple) -> dict:
    store_dir_s, n, cur_l, hname, cx, cy, rad, r_peak, seed, work_dir_s = args
    wd = Path(work_dir_s)
    tag = f"A2_{hname}_r{rad:.1f}_p{r_peak:.2f}_s{seed%100}"
    in_cfg = wd / f"c39am_{n}_{seed}_{os.getpid()}_in.cfg"
    out_cfg = wd / f"c39am_{n}_{seed}_{os.getpid()}_out.cfg"
    try:
        _, sqs = load_store_packing(Path(store_dir_s), n)
        packing_to_cfg(sqs, in_cfg)
        cmd = [
            str(ANNEAL_BIN), "sched",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--cx", f"{cx:.4f}", "--cy", f"{cy:.4f}", "--rad", f"{rad:.2f}",
            "--sweeps", "10000",
            "--bp", "0:400,0.2:80,0.8:2000,1:4500",
            "--r", f"0:0,0.18:{r_peak:.3f},0.78:0,1:0",
            "--lag-tol", "0.002",
            "--seed", str(seed),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=130.0)
        if proc.returncode != 0 or not out_cfg.exists():
            return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
        _, sqs_mc = cfg_to_packing(out_cfg)
        res = run_fq_quench(sqs_mc, ["--loosen", "1.005", "--finish", "--deadline", "25"], wd, f"c39afq_{n}_{seed}_{os.getpid()}", timeout=75.0)
        if res is None:
            return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
        best_l, best_sqs, best_tag = res[0], res[1], tag
        if best_l < cur_l + 0.003:
            res2 = run_fq_quench(
                best_sqs,
                ["--soft-a0", "0.12", "--soft-steps", "18", "--soft-kick", "0.012", "--seed", str(seed + 19), "--finish", "--deadline", "25"],
                wd,
                f"c39as12_{n}_{seed}_{os.getpid()}",
                timeout=80.0,
            )
            if res2 is not None and res2[0] < best_l:
                best_l, best_sqs = res2
                best_tag += "_s12"
        return {"n": n, "ok": True, "l_out": best_l, "dl": best_l - cur_l, "sqs": best_sqs, "tag": best_tag}
    except Exception:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    finally:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)


def _gls_worker(args: tuple) -> dict:
    n, cur_l, tag, sqs, cut_mode, seed, work_dir_s = args
    a_args = [
        "--cut-mode", str(cut_mode), "--shrink", "0.004", "--ms", "5000", "--ng", "32", "--nl", "16",
        "--ring", "2", "--relax", "20", "--strike-iters", "8", "--seed", str(seed),
    ]
    fq_args = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "25"]
    res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, Path(work_dir_s), f"c39ag_{n}_{seed}_{os.getpid()}", timeout_anneal=40.0, timeout_fq=85.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": f"{tag}_gls2c{cut_mode}"}
    return {"n": n, "ok": True, "l_out": res[0], "dl": res[0] - cur_l, "sqs": res[1], "tag": f"{tag}_gls2c{cut_mode}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--top", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    all_gaps, _ = select_gap_info(store_dir)
    targets = all_gaps[args.offset : args.offset + args.top]
    target_ns = [n for _, n, _, _ in targets]
    start_score = float(load_manifest(store_dir)["total_score"])
    cur_score = start_score
    t0 = time.time()

    print(
        f"CYCLE 39 [39A] KKT FORCE TELEPORT + ARCH MELT START | offset={args.offset} targets={len(targets)} "
        f"moves/n=16 workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    total_wins = 0
    total_invalid = 0
    total_polished = 0
    with tempfile.TemporaryDirectory(prefix="c39ft_") as tmp_dir:
        td = Path(tmp_dir)
        fmap = run_force_map(store_dir, target_ns, td, args.workers)
        print(f"Precomputed KKT force-map for {len(fmap)}/{len(target_ns)} targets in {time.time()-t0:.1f}s", flush=True)

        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            tele_jobs = []
            melt_jobs = []
            cur_l_map = {}

            for _, n, cur_l, _ in batch:
                cur_l_map[n] = cur_l
                _, sqs = load_store_packing(store_dir, n)
                xy, ang, L_b = shift_to_box(sqs)
                f_rec = fmap.get(n)
                forces = f_rec["forces"] if (f_rec and len(f_rec.get("forces", [])) == len(sqs)) else [0.0] * len(sqs)
                top_loaded = f_rec.get("top_loaded", []) if f_rec else []
                peaks = find_void_peaks(xy, L_b, 8, min_sep=1.5)

                # Op A1: 8 non-local arch-to-void mass-teleportation moves (k in 1,2,3 x subsets x angles)
                a1_specs = [
                    (1, 0, "u0"), (1, 0, "med"),
                    (2, 0, "u0"), (2, 1, "med"),
                    (3, 0, "u0"), (3, 1, "med"),
                    (2, 1, "u0"), (3, 0, "med"),
                ]
                for mi, (k, sub_idx, amode) in enumerate(a1_specs):
                    subsets = drop_indices_from_force_map(forces, xy, k)
                    rtag, rem_set = subsets[min(sub_idx, len(subsets) - 1)]
                    kept = [(float(xy[i, 0]), float(xy[i, 1]), float(ang[i])) for i in range(len(xy)) if i not in rem_set]
                    placed = []
                    for pk_x, pk_y in peaks[:k]:
                        a_ins = 0.0 if amode == "u0" else median_nn_angle(xy, ang, pk_x, pk_y)
                        placed.append((pk_x, pk_y, a_ins))
                    cand = kept + placed
                    assert len(cand) == n
                    tele_jobs.append((n, cur_l, f"A1_{rtag}_{amode}", cand, 39600 + n * 17 + mi, tmp_dir))

                # Op A2: 8 KKT force-chain hotspot targeted rounded-square NPT-MC melts
                hotspots = _pick_force_hotspots(top_loaded, L_b)
                for hi, (hname, cx, cy) in enumerate(hotspots):
                    for ci, (rad, r_peak) in enumerate(HOTSPOT_MELT_CFGS):
                        seed = 39700 + n * 23 + hi * 7 + ci
                        melt_jobs.append((str(store_dir), n, cur_l, hname, cx, cy, rad, r_peak, seed, tmp_dir))

            ok_cnt = 0
            best_dl = math.inf
            best_tag = "none"
            best_by_n: dict[int, tuple[float, list[tuple[float, float, float]], str]] = {}
            pol_cands: dict[int, tuple[float, float, str, list[tuple[float, float, float]]]] = {}

            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_tele_worker, j) for j in tele_jobs] + [ex.submit(_arch_melt_worker, j) for j in melt_jobs]
                for fut in as_completed(futs):
                    r = fut.result()
                    if not r["ok"]:
                        continue
                    ok_cnt += 1
                    nn = r["n"]
                    if r["dl"] < best_dl:
                        best_dl = r["dl"]
                        best_tag = f"n={nn}:{r['tag']}"
                    if r["dl"] < 0.003:
                        prev = pol_cands.get(nn)
                        if prev is None or r["l_out"] < prev[1]:
                            pol_cands[nn] = (cur_l_map[nn], r["l_out"], r["tag"], r["sqs"])
                    if r["dl"] < -1e-11:
                        prev = best_by_n.get(nn)
                        if prev is None or r["l_out"] < prev[0]:
                            best_by_n[nn] = (r["l_out"], r["sqs"], r["tag"])

            # Op A3: Immediate 2-ring BFS-GLS follow-up (cut_mode 0 and 3)
            gjobs = []
            for nn, (cl, lo, tg, sq) in pol_cands.items():
                gjobs.append((nn, cl, tg, sq, 0, 39850 + nn * 5 + 0, tmp_dir))
                gjobs.append((nn, cl, tg, sq, 3, 39850 + nn * 5 + 1, tmp_dir))
            total_polished += len(pol_cands)
            if gjobs:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(gjobs))) as ex:
                    for fut in as_completed([ex.submit(_gls_worker, j) for j in gjobs]):
                        pr = fut.result()
                        if pr["ok"] and pr["dl"] < -1e-11:
                            nn = pr["n"]
                            prev = best_by_n.get(nn)
                            if prev is None or pr["l_out"] < prev[0]:
                                best_by_n[nn] = (pr["l_out"], pr["sqs"], pr["tag"])
                            if pr["dl"] < best_dl:
                                best_dl = pr["dl"]
                                best_tag = f"n={nn}:{pr['tag']}"

            bw = 0
            if best_by_n:
                jp = td / f"c39a_b{b_start}.jsonl"
                if jp.exists():
                    jp.unlink()
                for nn, (_, sq, tg) in sorted(best_by_n.items()):
                    write_jsonl_candidate(jp, nn, sq, f"c39a_{tg}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                bw = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += bw
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv}!", flush=True)
                    return 2
                if bw > 0:
                    cl_path = Path("/tmp/c39a_closure.jsonl")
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

            done = min(b_start + len(batch), len(targets))
            dl_s = f"{best_dl:+.3e}" if math.isfinite(best_dl) else "n/a"
            print(
                f"STATUS {fmt_bar(done, len(targets))} {100*done/len(targets):5.1f}% | "
                f"{done:2d}/{len(targets)} ok={ok_cnt}/{len(tele_jobs)+len(melt_jobs)} pol={len(pol_cands)} "
                f"best_dL={dl_s} [{best_tag}] batch_wins={bw} wins={total_wins} "
                f"invalid={total_invalid} elapsed={time.time()-t0:.1f}s score={cur_score:.10f} "
                f"gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"CYCLE 39 [39A] DONE in {time.time()-t0:.1f}s | polished={total_polished} "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
