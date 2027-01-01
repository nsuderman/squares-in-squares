#!/usr/bin/env python3
"""Cycle 37 Engine 37A: Donor-Free Alternative-(c1, c2) Two-Arm Topology Forge.

Breaks topological lock-in by enumerating mathematically viable alternative (c1, c2)
flush-stack arm heights at each puzzle's exact target (m, f), constructing the exact
zero-overlap analytical upright core + top/right flush arms, synthesizing the remaining
`rem` corner-junction squares FROM SCRATCH on GPU 0 (RTX 5060 Ti ONLY via `gpu_corner_forge`),
promoting with `fq --freeze`, and relaxing full-box with `fq --soft-a0 0.14 --finish`.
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

# MANDATORY GPU 0 ONLY GUARD (NEVER touch GPU 1 RTX 3060)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import c33_groups_corner_forge as gcf  # type: ignore
import c35_corner_forge as cf  # type: ignore
from pillar_b_modules import _flush_tilt_and_pitch, extract_module_library  # type: ignore
from squares.fq_bridge import (  # type: ignore
    fq_check_cfg,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0295280344
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def build_analytical_two_arm(
    n: int,
    m: int,
    f: float,
    c1: int,
    c2: int,
    s1: int,
    s2: int,
    F1: dict | None,
    F2: dict | None,
) -> dict | None:
    """Build exact analytical upright core + F1/F2 end-caps + flush top/right arms + watertight corner pocket spec."""
    if F1 is None or F2 is None:
        return None
    if abs(F1["f"] - f) > 0.08 or abs(F2["f"] - f) > 0.08:
        return None
    tp1 = _flush_tilt_and_pitch(c1, f)
    tp2 = _flush_tilt_and_pitch(c2, f)
    if tp1 is None or tp2 is None:
        return None
    t1, p1 = tp1
    t2, p2 = tp2

    L = m + f
    a_core = m - c2 + 1
    b_core = m - c1 + 1
    if a_core < 4 or b_core < 4:
        return None

    f1_sqs = [(x, L - dy, a) for x, dy, a in F1["sq"]]
    f2_sqs = [(L - dx, y, a) for dx, y, a in F2["sq"]]

    core_cnt = a_core * b_core
    rem = n - (core_cnt + len(f1_sqs) + s1 * c1 + len(f2_sqs) + s2 * c2)
    if rem < 28 or rem > 115:
        return None

    cs1, sn1 = math.cos(t1), math.sin(t1)
    cs2, sn2 = math.cos(t2), math.sin(t2)

    # Exact top-arm width and right-arm height including F1/F2 end-caps
    x_top_end = F1["L"] + s1 * p1
    if x_top_end > a_core + 1.5:
        return None
    y_rgt_end = F2["L"] + s2 * p2
    if y_rgt_end > b_core + 1.5:
        return None

    # Exact remaining open corner area & density
    a_open = L * L - core_cnt - x_top_end * (c1 - 1 + f) - y_rgt_end * (c2 - 1 + f)
    if a_open <= 5.0:
        return None
    rho_c = rem / a_open
    if not (0.78 <= rho_c <= 0.995):
        return None

    # Generate core upright squares
    core_sqs = [(i + 0.5, j + 0.5, 0.0) for i in range(a_core) for j in range(b_core)]

    # Top-arm flush stacks: along x - y*tan(t1) = const (matching real top_run), BOTH x and y increase (+u*sn1, +u*cs1), angle -t1
    mid_top_y = L - 0.5 * (c1 - 1 + f)
    top_stacks: list[list[tuple[float, float, float]]] = []
    for k in range(s1):
        xc = F1["L"] + (k + 0.5) * p1
        st = [
            (xc + (j - 0.5 * (c1 - 1)) * sn1, mid_top_y + (j - 0.5 * (c1 - 1)) * cs1, -t1)
            for j in range(c1)
        ]
        top_stacks.append(st)

    # Right-arm flush stacks: along y - x*tan(t2) = const, BOTH x and y increase (+u*cs2, +u*sn2), angle t2
    mid_rgt_x = L - 0.5 * (c2 - 1 + f)
    rgt_stacks: list[list[tuple[float, float, float]]] = []
    for k in range(s2):
        yc = F2["L"] + (k + 0.5) * p2
        st = [
            (mid_rgt_x + (j - 0.5 * (c2 - 1)) * cs2, yc + (j - 0.5 * (c2 - 1)) * sn2, t2)
            for j in range(c2)
        ]
        rgt_stacks.append(st)

    top_all = [q for st in top_stacks for q in st]
    rgt_all = [q for st in rgt_stacks for q in st]

    # Guard stacks for corner pocket (last 2 of each arm)
    top_guard = [q for st in top_stacks[-2:] for q in st]
    rgt_guard = [q for st in rgt_stacks[-2:] for q in st]

    # Exact slanted cut planes along the rightmost face of the last top stack and topmost face of last right stack
    t_tan = -math.tan(t1)
    r_tan = math.tan(t2)
    t_hi = max(x + y * t_tan for x, y, _ in top_stacks[-1]) + 0.5 * (cs1 + sn1 * abs(t_tan))
    r_hi = max(y - x * r_tan for x, y, _ in rgt_stacks[-1]) + 0.5 * (cs2 + sn2 * r_tan)

    # Core border squares adjacent to the open corner
    core_border = [
        q for q in core_sqs
        if (q[0] > a_core - 1.6 and q[1] > y_rgt_end - 3.5)
        or (q[1] > b_core - 1.6 and q[0] > x_top_end - 3.5)
    ]

    all_g = top_guard + rgt_guard + core_border
    ox = max(0.0, min(q[0] for q in all_g) - 0.6)
    oy = max(0.0, min(q[1] for q in all_g) - 0.6)
    # Also ensure corner region starting at (x_top_end, b_core) and (a_core, y_rgt_end) stays inside
    ox = min(ox, max(0.0, x_top_end - 1.0))
    oy = min(oy, max(0.0, y_rgt_end - 1.0))
    S_box = max(L - ox, L - oy)
    xs = S_box - L
    ys = S_box - L

    tg_s = [(x + xs, y + ys, a) for x, y, a in top_guard]
    rg_s = [(x + xs, y + ys, a) for x, y, a in rgt_guard]
    cg_s = [(x + xs, y + ys, a) for x, y, a in core_border]

    while rem + len(tg_s) + len(rg_s) + len(cg_s) > 254 and cg_s:
        cg_s.sort(key=lambda q: (S_box - q[0]) ** 2 + (S_box - q[1]) ** 2)
        cg_s.pop()
    if rem + len(tg_s) + len(rg_s) + len(cg_s) > 254:
        return None

    core_x = max(0.0, a_core + xs)
    core_y = max(0.0, b_core + ys)
    t_cut_s = t_hi + xs + ys * t_tan
    r_cut_s = r_hi + ys - xs * r_tan

    # Generate donor-free random initial free positions strictly inside the watertight L-pocket
    rng = np.random.default_rng(37000 + n * 17 + c1 * 7 + c2 * 3 + s1 + s2)
    free_init: list[tuple[float, float, float]] = []
    for _ in range(rem):
        px, py = S_box - 1.0, S_box - 1.0
        for _tr in range(400):
            cx = float(rng.uniform(0.55, S_box - 0.55))
            cy = float(rng.uniform(0.55, S_box - 0.55))
            if (
                (cx > core_x + 0.15 or cy > core_y + 0.15)
                and (cy <= core_y - 0.2 or cx + cy * t_tan >= t_cut_s + 0.2)
                and (cx <= core_x - 0.2 or cy - cx * r_tan >= r_cut_s + 0.2)
            ):
                px, py = cx, cy
                break
        free_init.append((px, py, float(rng.uniform(0.0, 0.5 * math.pi))))

    return {
        "n": n, "m": m, "f": f, "L": L,
        "c1": c1, "c2": c2, "s1": s1, "s2": s2, "rem": rem,
        "rho_c": rho_c, "p1": p1, "p2": p2,
        "f1_src": F1["src"], "f2_src": F2["src"],
        "core_sqs": core_sqs, "f1_sqs": f1_sqs, "top_all": top_all,
        "f2_sqs": f2_sqs, "rgt_all": rgt_all,
        "xs": xs, "ys": ys,
        "tpkt": {
            "S_box": S_box, "core_x": core_x, "core_y": core_y,
            "t_tan": t_tan, "t_cut": t_cut_s, "r_tan": r_tan, "r_cut": r_cut_s,
            "Y_c1": L - (t_hi - mid_top_y * t_tan),
            "X_c2": L - (r_hi + mid_rgt_x * r_tan),
            "c1": c1, "c2": c2, "f": f, "p1": p1, "p2": p2,
            "src": n, "delta": 0.0, "extra_n": 0,
            "free": free_init, "fixed": tg_s + rg_s + cg_s,
        },
    }


def _nearest_endcap(pool: list[dict], f: float, max_df: float = 0.08) -> dict | None:
    best = None
    best_df = max_df + 1e-12
    for rec in pool:
        df = abs(rec["f"] - f)
        if df < best_df:
            best_df = df
            best = rec
    return best


def enumerate_alt_topologies(
    n: int,
    L_tgt: float,
    cur_pair: tuple[int, int] | None,
    fars1: dict[int, list[dict]],
    fars2: dict[int, list[dict]],
    max_cands: int = 6,
) -> list[dict]:
    """Enumerate alternative (c1, c2, s1, s2) two-arm topologies using real F1/F2 end-caps at target L_tgt."""
    m = int(math.floor(L_tgt))
    f = L_tgt - m
    cands: list[tuple[float, int, dict]] = []
    seen_pairs: set[tuple[int, int]] = set()

    for c1 in range(6, 12):
        F1 = _nearest_endcap(fars1.get(c1, []), f)
        if F1 is None:
            continue
        tp1 = _flush_tilt_and_pitch(c1, f)
        if tp1 is None:
            continue
        _, p1 = tp1
        for c2 in range(c1, 12):
            F2 = _nearest_endcap(fars2.get(c2, []), f)
            if F2 is None:
                continue
            tp2 = _flush_tilt_and_pitch(c2, f)
            if tp2 is None:
                continue
            _, p2 = tp2
            a_core = m - c2 + 1
            b_core = m - c1 + 1
            if a_core < 5 or b_core < 5:
                continue
            s1_max = int(math.floor((a_core + 1.5 - F1["L"]) / p1))
            s2_max = int(math.floor((b_core + 1.5 - F2["L"]) / p2))
            if s1_max < 2 or s2_max < 2:
                continue
            is_new = 0 if (cur_pair is not None and tuple(sorted(cur_pair)) == (c1, c2)) else 1
            best_for_pair = None
            for s1 in range(max(2, s1_max - 4), s1_max + 1):
                for s2 in range(max(2, s2_max - 4), s2_max + 1):
                    spec = build_analytical_two_arm(n, m, f, c1, c2, s1, s2, F1, F2)
                    if spec is None:
                        continue
                    score = abs(spec["rho_c"] - 0.92) - 0.15 * is_new
                    if best_for_pair is None or score < best_for_pair[0]:
                        best_for_pair = (score, is_new, spec)
            if best_for_pair is not None and (c1, c2) not in seen_pairs:
                seen_pairs.add((c1, c2))
                cands.append(best_for_pair)

    cands.sort(key=lambda x: x[0])
    return [x[2] for x in cands[:max_cands]]


def _full_fq_worker(args: tuple[list[tuple[float, float, float]], int, str, list[str], str, float]) -> dict:
    sqs, n, tag, fq_args, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c37a_{n}_{os.getpid()}_{abs(hash(tag))%99999}", timeout=65.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    l_out, out_sqs = res
    return {"n": n, "ok": True, "l_out": l_out, "dl": l_out - cur_l, "sqs": out_sqs if l_out < cur_l - 1e-11 else None, "tag": tag}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--cands-per-n", type=int, default=6)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    t0 = time.time()

    _, fars1, fars2 = extract_module_library(store_dir)
    print(
        f"Loaded end-cap library: fars1_keys={sorted(fars1.keys())} ({sum(len(v) for v in fars1.values())}), "
        f"fars2_keys={sorted(fars2.keys())} ({sum(len(v) for v in fars2.values())})",
        flush=True,
    )

    if args.control_only:
        cur_l, sqs = load_store_packing(store_dir, 797)
        found = gcf.read_two_arm_any_sym(sqs)
        cp = (found[2]["c1"], found[2]["c2"]) if found else None
        specs = enumerate_alt_topologies(797, cur_l - 0.002, cp, fars1, fars2, max_cands=3)
        assert specs, "No alternative topologies enumerated for n=797!"
        sp = specs[0]
        print(
            f"CTRL n=797 cur_pair={cp} -> alt=({sp['c1']},{sp['c2']}) s=({sp['s1']},{sp['s2']}) "
            f"rem={sp['rem']} rho_c={sp['rho_c']:.3f} f1_src={sp['f1_src']}({len(sp['f1_sqs'])}) "
            f"f2_src={sp['f2_src']}({len(sp['f2_sqs'])})",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="c37ctrl_") as td:
            td_p = Path(td)
            # Verify analytical core + top + rgt arms have zero internal overlap!
            chk_arms = td_p / "arms_only.cfg"
            arms_only = sp["core_sqs"] + sp["top_all"] + sp["rgt_all"]
            packing_to_cfg(arms_only, chk_arms)
            chk_a = fq_check_cfg(chk_arms)
            print(f"  arms_only ({len(arms_only)} sq) fq_check={chk_a}", flush=True)
            assert chk_a is not None and chk_a[0] >= -1e-12 and chk_a[1] >= -1e-12, f"Analytical arm overlap: {chk_a}"
            # Also print core + f1 + top + f2 + rgt check (tiny boundary contact expected before fq)
            arms_sqs = sp["core_sqs"] + sp["f1_sqs"] + sp["top_all"] + sp["f2_sqs"] + sp["rgt_all"]
            chk_cfg = td_p / "arms_with_caps.cfg"
            packing_to_cfg(arms_sqs, chk_cfg)
            chk = fq_check_cfg(chk_cfg)
            print(f"  arms_with_caps ({len(arms_sqs)} sq) fq_check={chk}", flush=True)
            # Run GPU forge on the donor-free corner pocket
            reps, meta = cf.run_gpu_corner_batch(sp["tpkt"], args.steps, 37101, 4, td_p, "ctrl")
            print(f"  GPU corner batch: {meta} top_gov={reps[0][0]:.6f}", flush=True)
            assert "5060" in str(meta.get("gpu", "")), f"Wrong GPU: {meta}"
            assert reps[0][0] < 0.05, f"GPU corner overlap too high: {reps[0][0]:.6f}"
            # Assemble full packing from top replica and relax via fq
            c_world = [(x - sp["xs"], y - sp["ys"], a) for x, y, a in reps[0][3]]
            full = arms_sqs + c_world
            assert len(full) == 797, f"len(full)={len(full)} != 797"
            res = run_fq_quench(full, ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", "37101", "--finish", "--deadline", "25"], td_p, "ctrl_full", timeout=65.0)
            print(f"  full-box fq ({time.time()-t0:.1f}s):", "None" if res is None else f"L={res[0]:.6f} dL={res[0]-cur_l:+.6e}", flush=True)
            assert res is not None and (res[0] - cur_l) < 0.35, f"full-box fq failed gate: res={None if res is None else res[0]-cur_l}"
            print("ALT_TOPOLOGY_CTRL PASSED", flush=True)
            return 0

    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])
    cur_score = start_score
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)

    gaps = []
    for n in range(250, 1001):
        cl = float(entries[str(n)]["L_str"])
        rl = float(ref[n - 1])
        fc = cl - int(cl)
        ds = (cl - rl) / math.sqrt(n)
        if ds > 1e-10 and 0.50 <= fc <= 0.90:
            gaps.append((ds, n, cl, rl))
    gaps.sort(reverse=True)
    targets = gaps[: args.top]

    print(
        f"CYCLE 37 [37A] ALT-(c1,c2) TOPOLOGY FORGE START | targets={len(targets)} cands/n={args.cands_per_n} "
        f"batches={args.batches} (={args.batches*512} reps/topo) workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    total_wins = 0
    total_invalid = 0
    with tempfile.TemporaryDirectory(prefix="c37at_") as tmp_dir:
        td_p = Path(tmp_dir)
        for t_idx, (_, n, cur_l, ref_l) in enumerate(targets, 1):
            t_n = time.time()
            _, sqs_cur = load_store_packing(store_dir, n)
            found = gcf.read_two_arm_any_sym(sqs_cur)
            cur_pair = (found[2]["c1"], found[2]["c2"]) if found else None
            # Target slightly below cur_L (breaks lock-in without impossible shrinkage)
            specs = enumerate_alt_topologies(n, cur_l - 0.002, cur_pair, fars1, fars2, max_cands=args.cands_per_n)
            if not specs:
                print(f"  [{t_idx}/{len(targets)}] n={n} no viable alt topologies", flush=True)
                continue

            fjobs = []
            best_gov = math.inf
            for si, sp in enumerate(specs):
                all_reps = []
                for bi in range(args.batches):
                    reps, meta = cf.run_gpu_corner_batch(
                        sp["tpkt"], args.steps, 37200 + n * 31 + si * 7 + bi, 4, td_p, f"at_{n}_{si}_{bi}",
                    )
                    all_reps.extend(reps)
                if not all_reps:
                    continue
                all_reps.sort(key=lambda r: (r[0], r[1]))
                if all_reps[0][0] < best_gov:
                    best_gov = all_reps[0][0]
                arms_sqs = sp["core_sqs"] + sp["f1_sqs"] + sp["top_all"] + sp["f2_sqs"] + sp["rgt_all"]
                for ri, (mo, s2, fam, free_c) in enumerate(all_reps[:2]):
                    c_world = [(x - sp["xs"], y - sp["ys"], a) for x, y, a in free_c]
                    full = arms_sqs + c_world
                    if len(full) != n:
                        continue
                    tag = f"c{sp['c1']}_{sp['c2']}_s{sp['s1']}_{sp['s2']}_r{ri}"
                    fjobs.append((full, n, f"{tag}_soft14", ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(37500 + n + si * 5 + ri), "--finish", "--deadline", "25"], tmp_dir, cur_l))
                    fjobs.append((full, n, f"{tag}_lo1015", ["--loosen", "1.015", "--finish", "--deadline", "25"], tmp_dir, cur_l))

            best_l = math.inf
            best_sqs = None
            best_tag = "none"
            ok_cnt = 0
            if fjobs:
                with ProcessPoolExecutor(max_workers=min(args.workers, len(fjobs))) as ex:
                    for fut in as_completed([ex.submit(_full_fq_worker, j) for j in fjobs]):
                        r = fut.result()
                        if r["ok"]:
                            ok_cnt += 1
                            if r["l_out"] < best_l:
                                best_l = r["l_out"]
                                best_sqs = r["sqs"]
                                best_tag = r["tag"]
            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = td_p / f"c37a_win_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, f"c37a_alt_{best_tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv}!", flush=True)
                    return 2
                if w > 0:
                    cl_path = Path("/tmp/c37a_closure.jsonl")
                    if cl_path.exists():
                        cl_path.unlink()
                    env = os.environ.copy()
                    env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                    subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                    if cl_path.exists() and cl_path.stat().st_size > 0:
                        cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                        cw = int(cres.get("accepted", cres.get("improved", 0)))
                        w += cw
                        total_wins += cw
                        total_invalid += int(cres.get("invalid", 0))
                        if int(cres.get("invalid", 0)) > 0:
                            return 2
                cur_score = float(load_manifest(store_dir)["total_score"])

            dl_s = f"{best_l - cur_l:+.5f}" if math.isfinite(best_l) else "n/a"
            print(
                f"STATUS {fmt_bar(t_idx, len(targets))} {100*t_idx/len(targets):5.1f}% | "
                f"{t_idx:2d}/{len(targets)} n={n:4d} cur={cur_pair} topos={len(specs)} "
                f"gov={best_gov:.4f} fq={ok_cnt}/{len(fjobs)} best_dL={dl_s} [{best_tag}] "
                f"win={w} wins={total_wins} dt={time.time()-t_n:.1f}s score={cur_score:.10f}",
                flush=True,
            )

    delta_sc = cur_score - start_score
    print(
        f"\nCYCLE 37 [37A] DONE in {time.time()-t0:.1f}s | wins={total_wins} invalid={total_invalid} "
        f"delta={delta_sc:+.6e} score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
