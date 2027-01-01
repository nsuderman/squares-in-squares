#!/usr/bin/env python3
"""Cycle 38 Pillar 38B: Rounded-Square NPT-MC (`anneal sched` -> `fq`).

Two genuinely new solver modes distinct from GLS/ALM/static-module recombination:
  - `--mode global`: From-scratch Q4-biased rounded-to-sharp fluid crystallization on
    small/medium top gap puzzles (`n=229..455`), sweeping harmonic umbrella windows
    around target orientational order Q4 = mean cos(4*theta).
  - `--mode local`: Targeted multi-zone localized rounded-square NPT-MC defect melting
    at 4 deterministic structural centers (void-density cell, orientation-disorder centroid,
    non-upright centroid, densest non-upright corner) across top gap puzzles.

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
from squares.fq_bridge import (  # type: ignore
    ANNEAL_BIN,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0295280344
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")

GLOBAL_TARGETS = [229, 401, 449, 410, 305, 450, 417, 239, 266, 303, 327, 339, 412, 407, 405]
GLOBAL_BIAS_SCHEDULE: list[tuple[float, float]] = [
    (0.0, 0.50),
    (3.0, 0.40),
    (3.0, 0.58),
    (3.0, 0.72),
    (6.0, 0.50),
    (6.0, 0.68),
    (8.0, 0.78),
    (4.0, 0.85),
]
LOCAL_MELT_CFGS: list[tuple[float, float]] = [
    (6.5, 0.24),
    (6.5, 0.34),
    (9.0, 0.24),
    (9.0, 0.34),
]


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def select_gap_targets(store_dir: Path, offset: int, top: int) -> list[int]:
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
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


def detect_defect_centers(sqs: list[tuple[float, float, float]], L: float) -> list[tuple[str, float, float]]:
    """Compute 4 deterministic structural/defect centers inside [0, L]^2."""
    pts = np.asarray(sqs, dtype=np.float64)
    # Shift into [0, L]^2 matching packing_to_cfg
    cs = np.abs(np.cos(pts[:, 2]))
    sn = np.abs(np.sin(pts[:, 2]))
    he = 0.5 * (cs + sn)
    min_x = float((pts[:, 0] - he).min())
    min_y = float((pts[:, 1] - he).min())
    xy = np.column_stack((pts[:, 0] - min_x, pts[:, 1] - min_y))
    ang = pts[:, 2]

    # 1. Highest local void-density cell on a coarse 2.0-unit grid (at least 3 squares within r=2.5)
    grid_vals = np.arange(2.5, max(3.0, L - 2.0), 2.0)
    if len(grid_vals) == 0:
        grid_vals = np.array([0.5 * L])
    best_void = (10**9, 0.5 * L, 0.5 * L)
    for gx in grid_vals:
        for gy in grid_vals:
            if gx < 1.0 or gy < 1.0 or gx > L - 1.0 or gy > L - 1.0:
                continue
            d2 = (xy[:, 0] - gx) ** 2 + (xy[:, 1] - gy) ** 2
            cnt = int((d2 <= 2.5 * 2.5).sum())
            if cnt >= 3 and cnt < best_void[0]:
                best_void = (cnt, float(gx), float(gy))
    c_void = (best_void[1], best_void[2])

    # 2. Centroid of top-15% most orientationally-disordered squares (circular variance of 4*theta over k=8 NN)
    c4 = np.cos(4.0 * ang)
    s4 = np.sin(4.0 * ang)
    n = len(xy)
    k = min(8, max(1, n - 1))
    d2_mat = (xy[:, 0:1] - xy[None, :, 0]) ** 2 + (xy[:, 1:2] - xy[None, :, 1]) ** 2
    np.fill_diagonal(d2_mat, np.inf)
    nn_idx = np.argpartition(d2_mat, k, axis=1)[:, :k]
    mc4 = c4[nn_idx].mean(axis=1)
    ms4 = s4[nn_idx].mean(axis=1)
    var4 = 1.0 - np.hypot(mc4, ms4)
    top_k = max(1, int(math.ceil(0.15 * n)))
    dis_idx = np.argpartition(var4, -top_k)[-top_k:]
    c_dis = (float(xy[dis_idx, 0].mean()), float(xy[dis_idx, 1].mean()))

    # 3. Centroid of all non-upright squares
    mod_a = np.mod(ang, 0.5 * math.pi)
    fold_a = np.minimum(mod_a, 0.5 * math.pi - mod_a)
    non_up = fold_a > 0.04
    if int(non_up.sum()) > 0:
        c_tilt = (float(xy[non_up, 0].mean()), float(xy[non_up, 1].mean()))
    else:
        c_tilt = (0.5 * L, 0.5 * L)

    # 4. Corner with the largest non-upright square count (shifted inward by 2.5 from walls)
    raw_corners = [
        (max(2.5, 0.15 * L), max(2.5, 0.15 * L), xy[:, 0] < 0.5 * L, xy[:, 1] < 0.5 * L),
        (min(L - 2.5, 0.85 * L), max(2.5, 0.15 * L), xy[:, 0] >= 0.5 * L, xy[:, 1] < 0.5 * L),
        (max(2.5, 0.15 * L), min(L - 2.5, 0.85 * L), xy[:, 0] < 0.5 * L, xy[:, 1] >= 0.5 * L),
        (min(L - 2.5, 0.85 * L), min(L - 2.5, 0.85 * L), xy[:, 0] >= 0.5 * L, xy[:, 1] >= 0.5 * L),
    ]
    best_corner = (-1, 0.85 * L, 0.85 * L)
    for cx, cy, mx, my in raw_corners:
        cnt = int((non_up & mx & my).sum())
        if cnt > best_corner[0]:
            best_corner = (cnt, float(cx), float(cy))
    c_corner = (best_corner[1], best_corner[2])

    return [
        ("void", c_void[0], c_void[1]),
        ("disorder", c_dis[0], c_dis[1]),
        ("tilt", c_tilt[0], c_tilt[1]),
        ("corner", c_corner[0], c_corner[1]),
    ]


def _parse_anneal_json(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def _global_worker(args: tuple[int, float, float, int, float, str]) -> dict:
    n, lam, q0, seed, cur_l, work_dir_s = args
    wd = Path(work_dir_s)
    tag = f"g_{n}_l{lam:.0f}_q{q0:.2f}_s{seed}_{os.getpid()}"
    out_cfg = wd / f"{tag}.cfg"
    cmd = [
        str(ANNEAL_BIN), "sched",
        "--n", str(n), "--seed", str(seed),
        "--sweeps", "14000", "--phi0", "0.40",
        "--r", "0:0.45,0.15:0.45,0.82:0,1:0",
        "--bp", "0:1,0.4:150,0.85:1500,1:4000",
        "--bias", "harm",
        "--bias-lam", f"0:0,0.15:{lam},0.82:{lam},1:0",
        "--bias-q0", f"{q0}",
        "--lag-tol", "0.002",
        "--out", str(out_cfg),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120.0)
        if proc.returncode != 0 or not out_cfg.exists():
            return {"n": n, "ok": False, "s_mc": math.inf, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag, "reason": "anneal_fail"}
        meta = _parse_anneal_json(proc.stdout) or {}
        s_mc, sqs_mc = cfg_to_packing(out_cfg)
        out_cfg.unlink(missing_ok=True)
    except Exception as exc:
        out_cfg.unlink(missing_ok=True)
        return {"n": n, "ok": False, "s_mc": math.inf, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag, "reason": str(exc)[:40]}

    # Skip wildly loose fluid states (> cur_l + 0.18), keeping MC telemetry
    if s_mc >= cur_l + 0.18:
        return {"n": n, "ok": True, "fq_ran": False, "s_mc": s_mc, "q4": meta.get("q4"), "l_out": s_mc, "dl": s_mc - cur_l, "sqs": None, "sqs_mc": sqs_mc, "tag": f"l{lam:.0f}_q{q0:.2f}_s{seed%100}"}

    res = run_fq_quench(sqs_mc, ["--loosen", "1.005", "--finish", "--deadline", "25"], wd, f"{tag}_fq", timeout=65.0)
    if res is None:
        return {"n": n, "ok": True, "fq_ran": True, "s_mc": s_mc, "q4": meta.get("q4"), "l_out": math.inf, "dl": math.inf, "sqs": None, "sqs_mc": sqs_mc, "tag": f"l{lam:.0f}_q{q0:.2f}_s{seed%100}"}
    l_out, out_sqs = res
    return {
        "n": n, "ok": True, "fq_ran": True, "s_mc": s_mc, "q4": meta.get("q4"),
        "l_out": l_out, "dl": l_out - cur_l,
        "sqs": out_sqs if l_out < cur_l - 1e-11 else None,
        "sqs_mc": sqs_mc,
        "tag": f"l{lam:.0f}_q{q0:.2f}_s{seed%100}",
    }


def _global_soft_worker(args: tuple[int, list[tuple[float, float, float]], str, float, str]) -> dict:
    n, sqs_mc, tag, cur_l, work_dir_s = args
    res = run_fq_quench(
        sqs_mc,
        ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--finish", "--deadline", "25"],
        Path(work_dir_s),
        f"gs_{n}_{os.getpid()}_{abs(hash(tag))%99999}",
        timeout=75.0,
    )
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": f"{tag}_soft14"}
    l_out, out_sqs = res
    return {"n": n, "ok": True, "l_out": l_out, "dl": l_out - cur_l, "sqs": out_sqs if l_out < cur_l - 1e-11 else None, "tag": f"{tag}_soft14"}


def _local_worker(args: tuple[str, int, str, float, float, float, float, int, float, str]) -> dict:
    store_dir_s, n, cname, cx, cy, rad, r_peak, seed, cur_l, work_dir_s = args
    wd = Path(work_dir_s)
    tag = f"l_{n}_{cname}_r{rad:.1f}_p{r_peak:.2f}_s{seed}_{os.getpid()}"
    in_cfg = wd / f"{tag}_in.cfg"
    out_cfg = wd / f"{tag}_out.cfg"
    try:
        _, sqs = load_store_packing(Path(store_dir_s), n)
        packing_to_cfg(sqs, in_cfg)
        cmd = [
            str(ANNEAL_BIN), "sched",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--cx", f"{cx:.4f}", "--cy", f"{cy:.4f}", "--rad", f"{rad:.2f}",
            "--sweeps", "8000",
            "--bp", "0:400,0.2:80,0.8:2000,1:4500",
            "--r", f"0:0,0.18:{r_peak:.3f},0.78:0,1:0",
            "--lag-tol", "0.002",
            "--seed", str(seed),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120.0)
        if proc.returncode != 0 or not out_cfg.exists():
            return {"n": n, "ok": False, "s_mc": math.inf, "ds_mc": math.inf, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
        s_mc, sqs_mc = cfg_to_packing(out_cfg)
        ds_mc = s_mc - cur_l
        res = run_fq_quench(sqs_mc, ["--loosen", "1.005", "--finish", "--deadline", "25"], wd, f"{tag}_fq", timeout=65.0)
        if res is None:
            return {"n": n, "ok": True, "fq_ok": False, "s_mc": s_mc, "ds_mc": ds_mc, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
        l_out, out_sqs = res
        best_l, best_sqs, best_tag = l_out, out_sqs, f"{cname}_r{rad:.1f}_p{r_peak:.2f}_s{seed%100}"
        if l_out < cur_l + 0.003:
            res2 = run_fq_quench(
                out_sqs,
                ["--soft-a0", "0.12", "--soft-steps", "18", "--soft-kick", "0.012", "--seed", str(seed + 17), "--finish", "--deadline", "25"],
                wd,
                f"{tag}_s12",
                timeout=75.0,
            )
            if res2 is not None and res2[0] < best_l:
                best_l, best_sqs = res2
                best_tag += "_soft12"
        return {
            "n": n, "ok": True, "fq_ok": True, "s_mc": s_mc, "ds_mc": ds_mc,
            "l_out": best_l, "dl": best_l - cur_l,
            "sqs": best_sqs if best_l < cur_l - 1e-11 else None,
            "tag": best_tag,
        }
    except Exception:
        return {"n": n, "ok": False, "s_mc": math.inf, "ds_mc": math.inf, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    finally:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)


def certify_and_close(store: BestStore, store_dir: Path, wins_list: list[tuple[int, list[tuple[float, float, float]], str]], tmp_dir: Path, workers: int) -> tuple[int, int, float]:
    if not wins_list:
        return 0, 0, float(load_manifest(store_dir)["total_score"])
    # Keep best per n
    best_by_n: dict[int, tuple[float, list[tuple[float, float, float]], str]] = {}
    for n, sqs, tag in wins_list:
        jp = tmp_dir / f"c38npt_{n}_{os.getpid()}.jsonl"
        write_jsonl_candidate(jp, n, sqs, f"c38_npt_{tag}")
        res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
        inv = int(res.get("invalid", 0))
        if inv > 0:
            return 0, inv, float(load_manifest(store_dir)["total_score"])
        best_by_n[n] = (best_by_n.get(n, (0.0, sqs, tag))[0] + int(res.get("accepted", res.get("improved", 0))), sqs, tag)
    wins = int(sum(v[0] for v in best_by_n.values()))
    inv = 0
    if wins > 0:
        cl_path = Path("/tmp/c38_npt_closure.jsonl")
        if cl_path.exists():
            cl_path.unlink()
        env = os.environ.copy()
        env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
        subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
        if cl_path.exists() and cl_path.stat().st_size > 0:
            cres = store.ingest_jsonl(cl_path, workers=workers, require_float64_roundtrip=True)
            wins += int(cres.get("accepted", cres.get("improved", 0)))
            inv += int(cres.get("invalid", 0))
    return wins, inv, float(load_manifest(store_dir)["total_score"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("global", "local"), required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])
    cur_score = start_score
    total_wins = 0
    total_invalid = 0
    t0 = time.time()

    if args.mode == "global":
        targets = GLOBAL_TARGETS[: args.top] if args.top < len(GLOBAL_TARGETS) else GLOBAL_TARGETS
        print(
            f"CYCLE 38 [38B-GLOBAL] ROUNDED-SQUARE NPT-MC START | targets={len(targets)} "
            f"trajs/n=16 workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="c38nptg_") as tmp_dir:
            td = Path(tmp_dir)
            for idx, n in enumerate(targets, 1):
                cur_l = float(entries[str(n)]["L_str"])
                jobs = []
                for bi, (lam, q0) in enumerate(GLOBAL_BIAS_SCHEDULE):
                    for rep in range(2):
                        seed = 38100 + n * 37 + bi * 11 + rep
                        jobs.append((n, lam, q0, seed, cur_l, tmp_dir))
                results = []
                with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
                    for fut in as_completed([ex.submit(_global_worker, j) for j in jobs]):
                        results.append(fut.result())
                # Follow up top 2 lowest-s trajectories with soft14
                valid_mc = [r for r in results if r["ok"] and math.isfinite(r["s_mc"]) and r.get("sqs_mc") is not None]
                valid_mc.sort(key=lambda r: r["s_mc"])
                soft_jobs = [(n, r["sqs_mc"], r["tag"], cur_l, tmp_dir) for r in valid_mc[:2]]
                soft_res = []
                if soft_jobs:
                    with ProcessPoolExecutor(max_workers=min(args.workers, len(soft_jobs))) as ex:
                        for fut in as_completed([ex.submit(_global_soft_worker, j) for j in soft_jobs]):
                            soft_res.append(fut.result())

                best_s_mc = valid_mc[0]["s_mc"] if valid_mc else math.inf
                fq_ran = sum(1 for r in results if r.get("fq_ran"))
                all_cands = results + soft_res
                best_dl = min((r["dl"] for r in all_cands if math.isfinite(r["dl"])), default=math.inf)
                best_cand = min((r for r in all_cands if r.get("sqs") is not None), key=lambda r: r["l_out"], default=None)
                w = 0
                if best_cand is not None:
                    w, inv, cur_score = certify_and_close(store, store_dir, [(n, best_cand["sqs"], best_cand["tag"])], td, args.workers)
                    total_wins += w
                    total_invalid += inv
                    if inv > 0:
                        print(f"ABORT: invalid={inv}!", flush=True)
                        return 2
                ds_mc_s = f"{best_s_mc - cur_l:+.4f}" if math.isfinite(best_s_mc) else "n/a"
                dl_s = f"{best_dl:+.5f}" if math.isfinite(best_dl) else "n/a"
                print(
                    f"STATUS {fmt_bar(idx, len(targets))} {100*idx/len(targets):5.1f}% | "
                    f"{idx:2d}/{len(targets)} n={n:4d} ok={len(valid_mc)}/{len(jobs)} fq={fq_ran} "
                    f"best_ds_mc={ds_mc_s} best_dL={dl_s} win={w} wins={total_wins} "
                    f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f}",
                    flush=True,
                )
        print(
            f"CYCLE 38 [38B-GLOBAL] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
            f"delta={cur_score - start_score:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
            flush=True,
        )
        return 0

    # Local multi-zone melt mode
    targets = select_gap_targets(store_dir, offset=args.offset, top=args.top)
    print(
        f"CYCLE 38 [38B-LOCAL] ROUNDED-SQUARE DEFECT MELT START | offset={args.offset} targets={len(targets)} "
        f"melts/n=16 workers={args.workers} start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="c38nptl_") as tmp_dir:
        td = Path(tmp_dir)
        for b_start in range(0, len(targets), args.batch_size):
            batch = targets[b_start : b_start + args.batch_size]
            jobs = []
            for n in batch:
                cur_l, sqs = load_store_packing(store_dir, n)
                centers = detect_defect_centers(sqs, cur_l)
                for ci, (cname, cx, cy) in enumerate(centers):
                    for mi, (rad, r_peak) in enumerate(LOCAL_MELT_CFGS):
                        seed = 38400 + n * 29 + ci * 7 + mi
                        jobs.append((str(store_dir), n, cname, cx, cy, rad, r_peak, seed, cur_l, tmp_dir))

            best_wins: dict[int, tuple[float, list[tuple[float, float, float]], str]] = {}
            ok_cnt = 0
            fq_cnt = 0
            best_ds_mc = math.inf
            best_dl = math.inf
            best_tag = "none"
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
                for fut in as_completed([ex.submit(_local_worker, j) for j in jobs]):
                    r = fut.result()
                    if r["ok"]:
                        ok_cnt += 1
                        if r["ds_mc"] < best_ds_mc:
                            best_ds_mc = r["ds_mc"]
                        if r.get("fq_ok"):
                            fq_cnt += 1
                            if r["dl"] < best_dl:
                                best_dl = r["dl"]
                                best_tag = f"n={r['n']}:{r['tag']}"
                        if r.get("sqs") is not None:
                            prev = best_wins.get(r["n"])
                            if prev is None or r["l_out"] < prev[0]:
                                best_wins[r["n"]] = (r["l_out"], r["sqs"], r["tag"])

            win_list = [(n, sqs, tag) for n, (_, sqs, tag) in sorted(best_wins.items())]
            bw, inv, cur_score = certify_and_close(store, store_dir, win_list, td, args.workers)
            total_wins += bw
            total_invalid += inv
            if inv > 0:
                print(f"ABORT: invalid={inv}!", flush=True)
                return 2
            done = min(b_start + len(batch), len(targets))
            dl_s = f"{best_dl:+.3e}" if math.isfinite(best_dl) else "n/a"
            ds_s = f"{best_ds_mc:+.4f}" if math.isfinite(best_ds_mc) else "n/a"
            print(
                f"STATUS {fmt_bar(done, len(targets))} {100*done/len(targets):5.1f}% | "
                f"{done:2d}/{len(targets)} ok={ok_cnt}/{len(jobs)} fq={fq_cnt} "
                f"best_ds_mc={ds_s} best_dL={dl_s} [{best_tag}] "
                f"batch_wins={bw} wins={total_wins} invalid={total_invalid} "
                f"elapsed={time.time()-t0:.1f}s score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
                flush=True,
            )

    print(
        f"CYCLE 38 [38B-LOCAL] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={cur_score - start_score:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
