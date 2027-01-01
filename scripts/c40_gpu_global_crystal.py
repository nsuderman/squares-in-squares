#!/usr/bin/env python3
"""Cycle 40 Pillar 2: Blackwell GPU Global Rounded-to-Sharp Crystallizer + Upward Shell Propagator.

Template-free global crystal discovery for small/medium gap puzzles (`n <= 480`) using
`cuda/gpu_global_crystal` on GPU 0 (RTX 5060 Ti ONLY):
  - Runs 4 batches (2,048 global from-scratch trajectories) per puzzle at `L_tgt = ref_L`.
  - Picks diverse top 24 replicas (at least best 2 from each of 6 init families + top 12 overall).
  - Relaxes in parallel via `fq --loosen 1.015 --finish`, follows up top 6 with `fq --soft-a0 0.16`.
  - Pipes any basin within `dL < +0.008` into true 2-ring BFS GLS (`anneal gls --ring 2`).
  - Whenever a puzzle wins OR hits a distinct layout within `dL < +0.001`, immediately cascades
    UPWARD across shells `m -> m+1 -> ... -> m=31` using universal `grow_l_border`!

All accepted improvements are strictly certified with `require_float64_roundtrip=True`
and cascaded via Rust `closure`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# MANDATORY GPU 0 ONLY GUARD (NEVER touch GPU 1 RTX 3060)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from c39_cross_size_transplant import grow_l_border, load_manifest, fmt_bar  # type: ignore
from squares.fq_bridge import (  # type: ignore
    load_store_packing,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0290769087
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
GPU_BIN = str(ROOT / "cuda/gpu_global_crystal")


def run_gpu_crystal_batch(
    n: int, L_tgt: float, steps: int, seed: int, n_out: int, work_dir: Path, tag: str
) -> tuple[list[tuple[float, float, int, float, list[tuple[float, float, float]]]], dict]:
    in_bin = work_dir / f"{tag}.in.bin"
    out_bin = work_dir / f"{tag}.out.bin"
    in_bin.write_bytes(struct.pack("<iifiI", int(n), int(n_out), float(L_tgt), int(steps), int(seed)))
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    r = subprocess.run([GPU_BIN, str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=240)
    in_bin.unlink(missing_ok=True)
    if r.returncode != 0 or not out_bin.exists():
        return [], {"err": (r.stderr or r.stdout).strip()[:240]}
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    if "5060" not in str(meta.get("gpu", "")):
        out_bin.unlink(missing_ok=True)
        raise RuntimeError(f"GPU guard violation: {meta}")
    reps = []
    with out_bin.open("rb") as f:
        rn, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            mo, s2, fam, q4 = struct.unpack("<ffif", f.read(16))
            buf = struct.unpack(f"<{3 * rn}f", f.read(12 * rn))
            sqs = [(buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]) for i in range(rn)]
            reps.append((mo, s2, fam, q4, sqs))
    out_bin.unlink(missing_ok=True)
    return reps, meta


def select_diverse_top(reps: list, k_total: int = 24, per_fam: int = 2) -> list:
    reps_sorted = sorted(reps, key=lambda r: (r[0], r[1]))
    chosen = []
    used_ids: set[int] = set()
    by_fam: dict[int, int] = {}
    for idx, r in enumerate(reps_sorted):
        fm = r[2]
        if by_fam.get(fm, 0) < per_fam:
            chosen.append(r)
            used_ids.add(idx)
            by_fam[fm] = by_fam.get(fm, 0) + 1
    for idx, r in enumerate(reps_sorted):
        if len(chosen) >= k_total:
            break
        if idx not in used_ids:
            chosen.append(r)
            used_ids.add(idx)
    return chosen[:k_total]


def _fq_worker(args: tuple) -> dict:
    n, cur_l, tag, sqs, fq_args, work_dir_s = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c40_{n}_{os.getpid()}_{abs(hash(tag))%99999}", timeout=75.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    return {"n": n, "ok": True, "l_out": res[0], "dl": res[0] - cur_l, "sqs": res[1], "tag": tag}


def _gls_worker(args: tuple) -> dict:
    n, cur_l, tag, sqs, cut_mode, seed, work_dir_s = args
    a_args = [
        "--cut-mode", str(cut_mode), "--shrink", "0.004", "--ms", "5000", "--ng", "32", "--nl", "16",
        "--ring", "2", "--relax", "20", "--strike-iters", "8", "--seed", str(seed),
    ]
    fq_args = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "25"]
    res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, Path(work_dir_s), f"c40g_{n}_{seed}_{os.getpid()}", timeout_anneal=40.0, timeout_fq=85.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": f"{tag}_gls2c{cut_mode}"}
    return {"n": n, "ok": True, "l_out": res[0], "dl": res[0] - cur_l, "sqs": res[1], "tag": f"{tag}_gls2c{cut_mode}"}


def run_closure_and_ingest(store: BestStore, store_dir: Path, workers: int) -> tuple[int, int]:
    cl_path = Path("/tmp/c40_closure.jsonl")
    if cl_path.exists():
        cl_path.unlink()
    env = os.environ.copy()
    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
    if cl_path.exists() and cl_path.stat().st_size > 0:
        cres = store.ingest_jsonl(cl_path, workers=workers, require_float64_roundtrip=True)
        return int(cres.get("accepted", cres.get("improved", 0))), int(cres.get("invalid", 0))
    return 0, 0


def upward_shell_cascade(
    start_n: int, start_sqs: list[tuple[float, float, float]], start_L: float,
    store: BestStore, store_dir: Path, tmp_dir: Path, workers: int
) -> tuple[int, int]:
    """Propagate a newly discovered basin UPWARD across shells m -> m+1 -> ... -> m=31."""
    cur_n = start_n
    cur_sqs = start_sqs
    cur_m = int(math.floor(start_L))
    wins = 0
    invalid = 0
    while cur_m < 31:
        next_m = cur_m + 1
        next_n = cur_n + (2 * next_m - 1)
        if next_n > 1000:
            break
        grown, _ = grow_l_border(cur_sqs, None, next_m)
        if len(grown) != next_n:
            break
        meta = store.get_meta(next_n)
        target_cur_l = float(meta["L_str"]) if meta else math.inf
        res = run_fq_quench(
            grown,
            ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(40900 + next_n), "--finish", "--deadline", "25"],
            tmp_dir, f"c40up_{start_n}_{next_n}", timeout=80.0,
        )
        if res is None:
            break
        l_out, out_sqs = res
        if l_out < target_cur_l - 1e-11:
            jp = tmp_dir / f"c40up_win_{next_n}.jsonl"
            write_jsonl_candidate(jp, next_n, out_sqs, f"c40_up_from_{start_n}")
            ires = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
            w = int(ires.get("accepted", ires.get("improved", 0)))
            inv = int(ires.get("invalid", 0))
            wins += w
            invalid += inv
            if inv > 0:
                return wins, invalid
            cw, cinv = run_closure_and_ingest(store, store_dir, workers)
            wins += cw
            invalid += cinv
            if cinv > 0:
                return wins, invalid
            print(f"    [UP-CASCADE WIN] {cur_n}->{next_n} (m={next_m}): {target_cur_l:.6f} -> {l_out:.6f} (dL={l_out-target_cur_l:+.3e})", flush=True)
            cur_n, cur_sqs, cur_m = next_n, out_sqs, next_m
        elif l_out < target_cur_l + 0.005:
            # Keep propagating along close basin without overwriting store
            cur_n, cur_sqs, cur_m = next_n, out_sqs, next_m
        else:
            break
    return wins, invalid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    t0 = time.time()

    if args.control_only:
        cur_l, _ = load_store_packing(store_dir, 229)
        L_tgt = 15.64475
        with tempfile.TemporaryDirectory(prefix="c40ctrl_") as td:
            td_p = Path(td)
            reps, meta = run_gpu_crystal_batch(229, L_tgt, 30000, 40001, 16, td_p, "ctrl229")
            print(f"CTRL n=229 GPU: {meta}", flush=True)
            print("  top8 (ov, fam, q4):", [(round(r[0], 4), r[2], round(r[3], 3)) for r in reps[:8]], flush=True)
            assert "5060" in str(meta.get("gpu", ""))
            assert meta["min_ov_tilt"] < 0.045, f"min_ov_tilt too high: {meta['min_ov_tilt']}"
            fjobs = [
                (229, cur_l, f"f{r[2]}_q{r[3]:+.2f}_r{i}", r[4], ["--loosen", "1.000", "--finish", "--deadline", "25"], td)
                for i, r in enumerate(reps[:8])
            ]
            best_l = math.inf
            best_dl = math.inf
            ok_cnt = 0
            with ProcessPoolExecutor(max_workers=min(8, len(fjobs))) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in fjobs]):
                    fr = fut.result()
                    if fr["ok"]:
                        ok_cnt += 1
                        print(f"    {fr['tag']}: L={fr['l_out']:.5f} dL={fr['dl']:+.5f}", flush=True)
                        if fr["l_out"] < best_l:
                            best_l = fr["l_out"]
                            best_dl = fr["dl"]
            print(f"CTRL n=229 fq ({time.time()-t0:.1f}s): ok={ok_cnt}/8 best_L={best_l:.5f} best_dL={best_dl:+.5f}", flush=True)
            assert ok_cnt > 0 and best_l < 15.85, f"CTRL failed gate: ok={ok_cnt} best_L={best_l}"
            print("GPU_GLOBAL_CRYSTAL_CTRL PASSED", flush=True)
            return 0

    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])
    cur_score = start_score
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)

    gaps = []
    for n in range(1, 481):
        rec = entries.get(str(n))
        if not rec:
            continue
        cl = float(rec["L_str"])
        rl = float(ref[n - 1])
        ds = (cl - rl) / math.sqrt(n)
        if ds > 1e-10:
            gaps.append((ds, n, cl, rl))
    gaps.sort(reverse=True)
    targets = gaps[: args.top]

    print(
        f"CYCLE 40 [GPU-CRYSTAL] TEMPLATE-FREE GLOBAL CRYSTALLIZER START | targets={len(targets)} (n<=480) "
        f"batches={args.batches} (={args.batches*512} reps/n) steps={args.steps} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    total_wins = 0
    total_invalid = 0
    total_cascades = 0
    with tempfile.TemporaryDirectory(prefix="c40gc_") as tmp_dir:
        td_p = Path(tmp_dir)
        for idx, (_, n, cur_l, ref_l) in enumerate(targets, 1):
            t_n = time.time()
            all_reps = []
            best_rps = 0.0
            for bi in range(args.batches):
                reps, meta = run_gpu_crystal_batch(n, ref_l, args.steps, 40100 + n * 31 + bi * 13, 48, td_p, f"gc_{n}_{bi}")
                if meta.get("reps_per_s"):
                    best_rps = max(best_rps, float(meta["reps_per_s"]))
                all_reps.extend(reps)
            if not all_reps:
                print(f"  [{idx:2d}/{len(targets)}] n={n:4d} GPU batch empty!", flush=True)
                continue
            chosen = select_diverse_top(all_reps, k_total=24, per_fam=4)
            best_gov = min(r[0] for r in chosen)

            # Relax all 24 diverse replicas via fq --loosen 1.000 --finish
            fjobs = [
                (n, cur_l, f"f{r[2]}_q{r[3]:+.2f}_r{ri}", r[4], ["--loosen", "1.000", "--finish", "--deadline", "25"], tmp_dir)
                for ri, r in enumerate(chosen)
            ]
            fq_res = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(fjobs))) as ex:
                for fut in as_completed([ex.submit(_fq_worker, j) for j in fjobs]):
                    fr = fut.result()
                    if fr["ok"]:
                        fq_res.append(fr)
            fq_res.sort(key=lambda x: x["l_out"])

            # Follow up top 6 tightest with fq --soft-a0 0.16
            if fq_res:
                sjobs = [
                    (n, cur_l, f"{r['tag']}_s16", r["sqs"], ["--soft-a0", "0.16", "--soft-steps", "20", "--soft-kick", "0.015", "--seed", str(40400 + n + i), "--finish", "--deadline", "25"], tmp_dir)
                    for i, r in enumerate(fq_res[:6])
                ]
                with ProcessPoolExecutor(max_workers=min(args.workers, len(sjobs))) as ex:
                    for fut in as_completed([ex.submit(_fq_worker, j) for j in sjobs]):
                        sr = fut.result()
                        if sr["ok"]:
                            fq_res.append(sr)
                fq_res.sort(key=lambda x: x["l_out"])

            best_l = fq_res[0]["l_out"] if fq_res else math.inf
            best_sqs = fq_res[0]["sqs"] if fq_res else None
            best_tag = fq_res[0]["tag"] if fq_res else "none"

            # Immediate 2-ring BFS-GLS polish on any candidate landing within dL < +0.008
            pol = 0
            if fq_res and fq_res[0]["dl"] < 0.008:
                pol = 1
                gjobs = [
                    (n, cur_l, best_tag, best_sqs, 0, 40700 + n * 5 + 0, tmp_dir),
                    (n, cur_l, best_tag, best_sqs, 3, 40700 + n * 5 + 1, tmp_dir),
                ]
                with ProcessPoolExecutor(max_workers=min(args.workers, len(gjobs))) as ex:
                    for fut in as_completed([ex.submit(_gls_worker, j) for j in gjobs]):
                        gr = fut.result()
                        if gr["ok"] and gr["l_out"] < best_l:
                            best_l, best_sqs, best_tag = gr["l_out"], gr["sqs"], gr["tag"]

            w = 0
            won_here = False
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = td_p / f"c40_win_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, f"c40_gc_{best_tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv}!", flush=True)
                    return 2
                if w > 0:
                    won_here = True
                    cw, cinv = run_closure_and_ingest(store, store_dir, args.workers)
                    w += cw
                    total_wins += cw
                    total_invalid += cinv
                    if cinv > 0:
                        return 2

            # Upward shell propagation cascade on any certified win OR very close new basin (< +0.001)
            casc_w = 0
            if best_sqs is not None and (won_here or (best_l - cur_l) < 0.001):
                total_cascades += 1
                cw, cinv = upward_shell_cascade(n, best_sqs, best_l, store, store_dir, td_p, args.workers)
                casc_w = cw
                w += cw
                total_wins += cw
                total_invalid += cinv
                if cinv > 0:
                    return 2

            cur_score = float(load_manifest(store_dir)["total_score"])
            dl_s = f"{best_l - cur_l:+.5f}" if math.isfinite(best_l) else "n/a"
            print(
                f"STATUS {fmt_bar(idx, len(targets))} {100*idx/len(targets):5.1f}% | "
                f"{idx:2d}/{len(targets)} n={n:3d} rps={best_rps:5.1f} gov={best_gov:.4f} "
                f"fq={len(fq_res)} pol={pol} casc={casc_w} best_dL={dl_s} [{best_tag}] "
                f"win={w} wins={total_wins} dt={time.time()-t_n:.1f}s score={cur_score:.10f}",
                flush=True,
            )

    print(
        f"CYCLE 40 [GPU-CRYSTAL] DONE in {time.time()-t0:.1f}s | cascades={total_cascades} "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
