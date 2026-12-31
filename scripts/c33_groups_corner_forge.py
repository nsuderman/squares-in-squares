#!/usr/bin/env python3
"""Cycle 33 Big Move 3:
  Part 1: `fq --groups` reduced-DOF corner & end-zone rounded-square melting (freeing C + transitions + F1 + F2
          while locking upright core `fixed` and sliding interior flush stacks `slidex_y` / `slidey_x`),
          followed by full-DOF `fq --finish` / `--soft-a0 0.12 --finish`.
  Part 2: Wide-library D4-symmetrized + transposed two-arm modular recombiner (`C + F1 + F2 + flush stacks`),
          relaxed via BOTH `fq --soft-a0 0.16 --finish` AND `harden reharden` -> `fq --finish`.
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
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import fq_family_step as fs  # type: ignore
from pillar_b_modules import _flush_tilt_and_pitch, assemble_modular  # type: ignore
from squares.fq_bridge import (  # type: ignore
    FQ_BIN,
    bounding_box_and_side,
    cfg_to_packing,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    run_harden_then_fq,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0301836386
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def d4_transform(sqs: list[tuple[float, float, float]], sym: int) -> list[tuple[float, float, float]]:
    """Apply D4 symmetry `sym in 0..7` normalized to `[0, L]^2`."""
    min_x, min_y, max_x, max_y, L = bounding_box_and_side(sqs)
    out = []
    for x0, y0, a0 in sqs:
        x = x0 - min_x
        y = y0 - min_y
        a = a0
        rot = sym & 3
        for _ in range(rot):
            x, y, a = L - y, x, a + 0.5 * math.pi
        if sym & 4:
            x, y, a = y, x, 0.5 * math.pi - a
        out.append((x, y, a))
    nx, ny, _, _, _ = bounding_box_and_side(out)
    return [(x - nx, y - ny, a) for x, y, a in out]


def read_two_arm_any_sym(sqs: list[tuple[float, float, float]]) -> tuple[int, list[tuple[float, float, float]], dict] | None:
    """Try all 8 D4 symmetries to detect a two-arm layout (returning the richest run pair)."""
    best = None
    best_runs = -1
    for sym in range(8):
        ts = d4_transform(sqs, sym)
        lay = fs.read_two_arm_layout(ts)
        if lay is None:
            continue
        rsum = len(lay["top_run"]) + len(lay["rgt_run"])
        if rsum > best_runs:
            best_runs = rsum
            best = (sym, ts, lay)
    return best


def build_group_spec(lay: dict) -> tuple[str, int, int] | None:
    """Build `--groups` spec locking upright core `fixed` and sliding interior stacks `slidex_y`/`slidey_x`."""
    pts: np.ndarray = lay["pts"]
    is_up: np.ndarray = lay["is_up"]
    m: int = lay["m"]
    c1: int = lay["c1"]
    c2: int = lay["c2"]
    top_run = lay["top_run"]
    rgt_run = lay["rgt_run"]
    if len(top_run) < 1 and len(rgt_run) < 1:
        return None
    a_core = m - c2 + 1
    b_core = m - c1 + 1
    if a_core < 4 or b_core < 4:
        return None

    core_idx = [int(i) for i in np.where(is_up & (pts[:, 0] < a_core + 0.05) & (pts[:, 1] < b_core + 0.05))[0]]
    used = set(core_idx)
    if len(core_idx) < 16:
        return None

    # Interior flush stacks (exclude outermost 1 stack on each side so transition/end-zone squares stay free!)
    top_mid: list[int] = []
    if len(top_run) >= 3:
        for st in top_run[1:-1]:
            for i in st["idx"]:
                ii = int(i)
                if ii not in used:
                    top_mid.append(ii)
                    used.add(ii)
    rgt_mid: list[int] = []
    if len(rgt_run) >= 3:
        for st in rgt_run[1:-1]:
            for i in st["idx"]:
                ii = int(i)
                if ii not in used:
                    rgt_mid.append(ii)
                    used.add(ii)

    n_free = len(pts) - len(used)
    if n_free < 8:
        return None

    def _ranges(idxs: list[int]) -> str:
        s = sorted(idxs)
        parts = []
        a = b = s[0]
        for x in s[1:]:
            if x == b + 1:
                b = x
            else:
                parts.append(f"{a}" if a == b else f"{a}-{b}")
                a = b = x
        parts.append(f"{a}" if a == b else f"{a}-{b}")
        return ",".join(parts)

    lines = [f"fixed:{_ranges(core_idx)}"]
    if top_mid:
        lines.append(f"slidex_y:{_ranges(top_mid)}")
    if rgt_mid:
        lines.append(f"slidey_x:{_ranges(rgt_mid)}")
    return ";".join(lines), len(used), n_free


def run_groups_stage_then_fq(
    sqs: list[tuple[float, float, float]],
    group_spec: str,
    r0: float,
    hold_f: float,
    seed: int,
    stage2_args: list[str],
    work_dir: Path,
    tag: str,
) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Stage 1: `fq --groups @G --round-r0 R --hold-f HF` (no --soft-a0/--finish!). Stage 2: full-DOF `fq`."""
    in_cfg = work_dir / f"{tag}.gin.cfg"
    mid_cfg = work_dir / f"{tag}.gmid.cfg"
    grp_file = work_dir / f"{tag}.grp"
    try:
        packing_to_cfg(sqs, in_cfg)
        grp_file.write_text(group_spec, encoding="utf-8")
        cmd1 = [
            str(FQ_BIN), "quench",
            "--in", str(in_cfg), "--out", str(mid_cfg),
            "--groups", f"@{grp_file}",
            "--round-r0", f"{r0:.3f}",
            "--round-steps", "24",
            "--round-kick", "0.04",
            "--hold-f", f"{hold_f:.4f}",
            "--seed", str(seed),
            "--deadline", "20",
        ]
        r1 = subprocess.run(cmd1, capture_output=True, text=True, timeout=45.0)
        if r1.returncode != 0 or not mid_cfg.exists() or mid_cfg.stat().st_size == 0:
            return None
        mid_s, mid_sqs = cfg_to_packing(mid_cfg)
        if not math.isfinite(mid_s) or mid_s > math.sqrt(len(sqs)) * 1.15:
            return None
        return run_fq_quench(mid_sqs, stage2_args, work_dir, f"{tag}_s2", timeout=55.0)
    except Exception:
        return None
    finally:
        for p in (in_cfg, mid_cfg, grp_file):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _group_worker(args: tuple[list[tuple[float, float, float]], str, int, float, float, int, str, list[str], str, float]) -> dict:
    sqs, gspec, n, r0, hf, seed, s2_name, s2_args, work_dir_s, cur_l = args
    tag = f"grp_{n}_{r0:.2f}_{seed}_{os.getpid()}"
    res = run_groups_stage_then_fq(sqs, gspec, r0, hf, seed, s2_args, Path(work_dir_s), tag)
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": ""}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n, "ok": True, "l_out": l_out, "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"grp_r{r0:.2f}_hf{hf:.3f}_{s2_name}",
    }


def extract_wide_module_library(store_dir: Path) -> tuple[list[dict], dict[int, list[dict]], dict[int, list[dict]]]:
    """Wide D4-symmetrized two-arm module library with F1<->F2 transpose cross-registration."""
    corners: list[dict] = []
    fars1: dict[int, list[dict]] = defaultdict(list)
    fars2: dict[int, list[dict]] = defaultdict(list)

    for src_n in range(220, 1001):
        jp = store_dir / f"n_{src_n:04d}.json"
        if not jp.exists():
            continue
        _, src_sqs = load_store_packing(store_dir, src_n)
        found = read_two_arm_any_sym(src_sqs)
        if found is None:
            continue
        sym, _, lay = found
        pts: np.ndarray = lay["pts"]
        is_up: np.ndarray = lay["is_up"]
        L: float = lay["L"]
        m: int = lay["m"]
        f: float = lay["f"]
        c1: int = lay["c1"]
        c2: int = lay["c2"]
        top_run = lay["top_run"]
        rgt_run = lay["rgt_run"]
        if len(top_run) < 2 or len(rgt_run) < 2:
            continue

        a_core = m - c2 + 1
        b_core = m - c1 + 1
        if a_core < 4 or b_core < 4:
            continue

        t_tan = top_run[0]["tan_t"]
        r_tan = rgt_run[0]["tan_t"]
        p1_est = float(top_run[-1]["pos"] - top_run[0]["pos"]) / (len(top_run) - 1)
        p2_est = float(rgt_run[-1]["pos"] - rgt_run[0]["pos"]) / (len(rgt_run) - 1)
        if not (0.98 <= p1_est <= 1.65 and 0.98 <= p2_est <= 1.65):
            continue

        t_lo = top_run[0]["pos"] - 0.5 * p1_est
        t_hi = top_run[-1]["pos"] + 0.5 * p1_est
        r_lo = rgt_run[0]["pos"] - 0.5 * p2_est
        r_hi = rgt_run[-1]["pos"] + 0.5 * p2_est

        core_mask = is_up & (pts[:, 0] < a_core + 0.05) & (pts[:, 1] < b_core + 0.05)
        if abs(int(core_mask.sum()) - a_core * b_core) > 2:
            continue

        non_core = np.where(~core_mask)[0]
        f1_idx, r1_idx, f2_idx, r2_idx, c_idx = [], [], [], [], []
        for i in non_core:
            x, y = float(pts[i, 0]), float(pts[i, 1])
            tc = x + y * t_tan
            rc = y - x * r_tan
            in_top_strip = y >= b_core - 0.05 and x < a_core + 0.25
            in_rgt_strip = x >= a_core - 0.05 and y < b_core + 0.25
            if in_top_strip and tc < t_lo:
                f1_idx.append(int(i))
            elif in_top_strip and tc <= t_hi:
                r1_idx.append(int(i))
            elif in_rgt_strip and rc < r_lo:
                f2_idx.append(int(i))
            elif in_rgt_strip and rc <= r_hi:
                r2_idx.append(int(i))
            else:
                c_idx.append(int(i))

        s1 = len(top_run)
        s2 = len(rgt_run)
        if abs(len(r1_idx) - s1 * c1) > 2 or abs(len(r2_idx) - s2 * c2) > 2:
            continue
        if len(f1_idx) < 1 or len(f2_idx) < 1 or len(c_idx) < 4:
            continue

        f1_sq = [(float(pts[i, 0]), float(L - pts[i, 1]), float(pts[i, 2])) for i in f1_idx]
        f2_sq = [(float(L - pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])) for i in f2_idx]
        c_sq = [(float(L - pts[i, 0]), float(L - pts[i, 1]), float(pts[i, 2])) for i in c_idx]

        mid_top_y = L - 0.5 * (c1 - 1 + f)
        mid_rgt_x = L - 0.5 * (c2 - 1 + f)
        x_lo_mid = t_lo - mid_top_y * t_tan
        x_hi_mid = t_hi - mid_top_y * t_tan
        y_lo_mid = r_lo + mid_rgt_x * r_tan
        y_hi_mid = r_hi + mid_rgt_x * r_tan

        L_f1 = max(0.0, x_lo_mid)
        Y_c1 = max(0.0, L - x_hi_mid)
        L_f2 = max(0.0, y_lo_mid)
        X_c2 = max(0.0, L - y_hi_mid)
        if min(L_f1, Y_c1, L_f2, X_c2) < 0.0:
            continue

        st1 = top_run[0]
        st1_sq = [
            (float(pts[i, 0] - (st1["pos"] - mid_top_y * t_tan)), float(L - pts[i, 1]), float(pts[i, 2]))
            for i in st1["idx"]
        ]
        st2 = rgt_run[0]
        st2_sq = [
            (float(L - pts[i, 0]), float(pts[i, 1] - (st2["pos"] + mid_rgt_x * r_tan)), float(pts[i, 2]))
            for i in st2["idx"]
        ]

        corners.append({
            "src": src_n, "c1": c1, "c2": c2, "f": f,
            "Y_c1": Y_c1, "X_c2": X_c2, "count": len(c_sq), "sq": c_sq,
        })
        # Diagonal mirror of corner gives (c2, c1) when distinct
        if c1 != c2:
            c_sq_t = [(dy, dx, 0.5 * math.pi - a) for dx, dy, a in c_sq]
            corners.append({
                "src": src_n * 10 + 9, "c1": c2, "c2": c1, "f": f,
                "Y_c1": X_c2, "X_c2": Y_c1, "count": len(c_sq_t), "sq": c_sq_t,
            })

        e1 = {
            "src": src_n, "c": c1, "f": f, "L": L_f1, "p": p1_est,
            "count": len(f1_sq), "sq": f1_sq, "stack": st1_sq,
        }
        e2 = {
            "src": src_n, "c": c2, "f": f, "L": L_f2, "p": p2_est,
            "count": len(f2_sq), "sq": f2_sq, "stack": st2_sq,
        }
        fars1[c1].append(e1)
        fars2[c2].append(e2)
        # Cross-register F1 <-> F2 by main-diagonal reflection: (x, dy, a) <-> (dy, x, pi/2 - a)
        fars2[c1].append({
            "src": src_n * 10 + 8, "c": c1, "f": f, "L": L_f1, "p": p1_est,
            "count": len(f1_sq),
            "sq": [(dy, x, 0.5 * math.pi - a) for x, dy, a in f1_sq],
            "stack": [(dy, dx, 0.5 * math.pi - a) for dx, dy, a in st1_sq],
        })
        fars1[c2].append({
            "src": src_n * 10 + 8, "c": c2, "f": f, "L": L_f2, "p": p2_est,
            "count": len(f2_sq),
            "sq": [(y, dx, 0.5 * math.pi - a) for dx, y, a in f2_sq],
            "stack": [(dy, dx, 0.5 * math.pi - a) for dx, dy, a in st2_sq],
        })
    return corners, fars1, fars2


def _mod_worker(args: tuple[list[tuple[float, float, float]], int, str, str, int, str, float]) -> dict:
    sqs, n, tag, mode, seed, work_dir_s, cur_l = args
    if mode == "soft16":
        fa = ["--soft-a0", "0.16", "--soft-steps", "20", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "28"]
        res = run_fq_quench(sqs, fa, Path(work_dir_s), f"wm_{n}_{seed}_{os.getpid()}", timeout=60.0)
    else:
        ha = [
            "--r0", "0.16", "--pre", "1000", "--hold", "5000", "--release", "2500", "--settle", "1500",
            "--hold-f", "0.999", "--stiff0", "0.30", "--noise", "0.004", "--mu", "0.025", "--seed", str(seed),
        ]
        fa = ["--loosen", "1.005", "--finish", "--deadline", "25"]
        res = run_harden_then_fq(sqs, ha, fa, Path(work_dir_s), f"wmh_{n}_{seed}_{os.getpid()}", timeout_harden=75.0, timeout_fq=55.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": None, "dl": None, "sqs": None, "tag": ""}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {
        "n": n, "ok": True, "l_out": l_out, "dl": dl,
        "sqs": out_sqs if dl < -1e-11 else None,
        "tag": f"{tag}_{mode}",
    }


def _ingest_and_close(store: BestStore, store_dir: Path, jp: Path, workers: int, cl_name: str) -> tuple[int, int]:
    if not jp.exists() or jp.stat().st_size == 0:
        return 0, 0
    res = store.ingest_jsonl(jp, workers=workers, require_float64_roundtrip=True)
    wins = int(res.get("accepted", res.get("improved", 0)))
    inv = int(res.get("invalid", 0))
    if inv > 0:
        return wins, inv
    if wins > 0:
        cl_path = Path(f"/tmp/{cl_name}.jsonl")
        if cl_path.exists():
            cl_path.unlink()
        env = os.environ.copy()
        env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
        subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
        if cl_path.exists() and cl_path.stat().st_size > 0:
            cres = store.ingest_jsonl(cl_path, workers=workers, require_float64_roundtrip=True)
            wins += int(cres.get("accepted", cres.get("improved", 0)))
            inv += int(cres.get("invalid", 0))
    return wins, inv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-per-n", type=int, default=4)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    t0 = time.time()
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])
    cur_score = start_score

    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)
    gaps = []
    for n in range(1, 1001):
        rec = entries.get(str(n))
        if not rec:
            continue
        cur_l = float(rec["L_str"])
        dl = cur_l - float(ref[n - 1])
        if dl > 1e-10:
            gaps.append((dl / math.sqrt(n), n, cur_l))
    gaps.sort(reverse=True)
    top_targets = gaps[: args.top]

    print(
        f"CYCLE 33 [GROUPS+WMOD] START | top={len(top_targets)} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    total_wins = 0
    total_invalid = 0
    with tempfile.TemporaryDirectory(prefix="grp33_") as tmp_dir:
        # ---- PART 1: Reduced-DOF `--groups` Corner/End-Zone Melting ----
        gjobs = []
        g_covered = 0
        g_meta_free = []
        params = [(0.20, 0.997), (0.30, 0.995), (0.25, 0.998), (0.15, 0.999)]
        for _, n, cur_l in top_targets:
            _, sqs = load_store_packing(store_dir, n)
            found = read_two_arm_any_sym(sqs)
            if found is None:
                continue
            _, tsqs, lay = found
            gs = build_group_spec(lay)
            if gs is None:
                continue
            gspec, n_grp, n_free = gs
            g_covered += 1
            g_meta_free.append(n_free)
            for pi, (r0, hf) in enumerate(params):
                seed = 33700 + n * 31 + pi
                gjobs.append((tsqs, gspec, n, r0, hf, seed, "lo1005", ["--loosen", "1.005", "--finish", "--deadline", "25"], tmp_dir, cur_l))
                gjobs.append((tsqs, gspec, n, r0, hf, seed + 100, "soft12", ["--soft-a0", "0.12", "--soft-steps", "16", "--soft-kick", "0.012", "--seed", str(seed + 5), "--finish", "--deadline", "25"], tmp_dir, cur_l))

        mean_free = float(np.mean(g_meta_free)) if g_meta_free else 0.0
        print(f"  PART 1 [--groups]: readable={g_covered}/{len(top_targets)} mean_free={mean_free:.1f} -> {len(gjobs)} jobs", flush=True)

        p1_wins = 0
        p1_best_dl = 1.0
        p1_ok = 0
        p1_done = 0
        best_cand: dict[int, tuple[float, str, list]] = {}
        if gjobs:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_group_worker, j) for j in gjobs]):
                    r = fut.result()
                    p1_done += 1
                    if r["ok"]:
                        p1_ok += 1
                        if r["dl"] is not None and r["dl"] < p1_best_dl:
                            p1_best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                            best_cand[tn] = (r["l_out"], r["tag"], r["sqs"])
                    if p1_done % 48 == 0 or p1_done == len(gjobs):
                        print(
                            f"STATUS {fmt_bar(p1_done, len(gjobs))} {100*p1_done/len(gjobs):5.1f}% | P1 {p1_done}/{len(gjobs)} "
                            f"ok={p1_ok} hits={len(best_cand)} best_dL={p1_best_dl:+.3e} elapsed={time.time()-t0:.1f}s",
                            flush=True,
                        )
            jp1 = Path(tmp_dir) / "c33_p1_groups.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                write_jsonl_candidate(jp1, tn, sqs, f"c33_grp_{tag}")
                print(f"  P1 HIT n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)
            p1_wins, inv = _ingest_and_close(store, store_dir, jp1, args.workers, "c33_p1_closure")
            total_wins += p1_wins
            total_invalid += inv
            if inv > 0:
                print(f"ABORT: invalid={inv}!", flush=True)
                return 2
            cur_score = float(load_manifest(store_dir)["total_score"])

        print(f"  PART 1 DONE: wins={p1_wins} best_dL={p1_best_dl:+.3e} score={cur_score:.10f}", flush=True)

        # ---- PART 2: Wide-Library D4-Symmetrized Modular Recombiner ----
        t2 = time.time()
        corners, fars1, fars2 = extract_wide_module_library(store_dir)
        n_f1 = sum(len(v) for v in fars1.values())
        n_f2 = sum(len(v) for v in fars2.values())
        print(f"  PART 2 [WIDE MOD]: library corners={len(corners)} F1={n_f1} F2={n_f2} ({time.time()-t2:.1f}s)", flush=True)

        manifest = load_manifest(store_dir)
        entries = manifest.get("puzzles", manifest.get("entries", manifest))
        mjobs = []
        covered_ns = 0
        for _, n, _ in gaps:
            if n < 220:
                continue
            cur_l = float(entries[str(n)]["L_str"])
            m = int(math.floor(cur_l))
            cur_f = cur_l - m
            cands = []
            seen_triples = set()
            for C in corners:
                if abs(C["f"] - cur_f) > 0.050:
                    continue
                c1, c2 = C["c1"], C["c2"]
                tp1 = _flush_tilt_and_pitch(c1, cur_f)
                tp2 = _flush_tilt_and_pitch(c2, cur_f)
                if tp1 is None or tp2 is None:
                    continue
                _, p1 = tp1
                _, p2 = tp2
                rest = (m - c1 + 1) * (m - c2 + 1)
                f1_list = [x for x in fars1.get(c1, []) if abs(x["f"] - cur_f) <= 0.050]
                f2_list = [x for x in fars2.get(c2, []) if abs(x["f"] - cur_f) <= 0.050]
                if not f1_list or not f2_list:
                    continue
                f1_list.sort(key=lambda z: c1 / p1 * z["L"] - z["count"])
                f2_list.sort(key=lambda z: c2 / p2 * z["L"] - z["count"])
                for F1 in f1_list[:12]:
                    s1_max = int(math.floor((cur_l + 0.020 - C["Y_c1"] - F1["L"]) / p1))
                    if s1_max < 1:
                        continue
                    for F2 in f2_list[:12]:
                        if (C["src"] // 10 if C["src"] > 1000 else C["src"]) == (F1["src"] // 10 if F1["src"] > 1000 else F1["src"]) == (F2["src"] // 10 if F2["src"] > 1000 else F2["src"]):
                            continue
                        s2_max = int(math.floor((cur_l + 0.020 - C["X_c2"] - F2["L"]) / p2))
                        if s2_max < 1:
                            continue
                        base_cnt = rest + C["count"] + F1["count"] + F2["count"]
                        for s1 in (s1_max, max(1, s1_max - 1)):
                            for s2 in (s2_max, max(1, s2_max - 1)):
                                cnt = base_cnt + s1 * c1 + s2 * c2
                                if n <= cnt <= n + 2:
                                    len1 = C["Y_c1"] + s1 * p1 + F1["L"]
                                    len2 = C["X_c2"] + s2 * p2 + F2["L"]
                                    pred_l = max(len1, len2)
                                    if pred_l <= cur_l + 0.020:
                                        tkey = (C["src"], F1["src"], F2["src"], s1, s2)
                                        if tkey in seen_triples:
                                            continue
                                        seen_triples.add(tkey)
                                        cands.append((pred_l - cur_l, cnt - n, C, F1, F2, s1, s2))
            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1]))
            picked = 0
            for _, _, C, F1, F2, s1, s2 in cands:
                sqs = assemble_modular(m, cur_f, C, F1, F2, s1, s2, n)
                if sqs is None:
                    continue
                tag = f"C{C['src']}_F{F1['src']}_F{F2['src']}"
                seed = 33900 + n * 19 + picked
                mjobs.append((sqs, n, tag, "soft16", seed, tmp_dir, cur_l))
                mjobs.append((sqs, n, tag, "harden", seed + 1000, tmp_dir, cur_l))
                picked += 1
                if picked >= args.max_per_n:
                    break
            if picked:
                covered_ns += 1

        print(f"  PART 2 [WIDE MOD]: matched {covered_ns}/{len([g for g in gaps if g[1]>=220])} gap puzzles -> {len(mjobs)} jobs", flush=True)
        p2_wins = 0
        p2_best_dl = 1.0
        p2_ok = 0
        p2_done = 0
        best_cand2: dict[int, tuple[float, str, list]] = {}
        if mjobs:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_mod_worker, j) for j in mjobs]):
                    r = fut.result()
                    p2_done += 1
                    if r["ok"]:
                        p2_ok += 1
                        if r["dl"] is not None and r["dl"] < p2_best_dl:
                            p2_best_dl = r["dl"]
                    if r["sqs"] is not None:
                        tn = r["n"]
                        if tn not in best_cand2 or r["l_out"] < best_cand2[tn][0]:
                            best_cand2[tn] = (r["l_out"], r["tag"], r["sqs"])
                    if p2_done % 80 == 0 or p2_done == len(mjobs):
                        print(
                            f"STATUS {fmt_bar(p2_done, len(mjobs))} {100*p2_done/len(mjobs):5.1f}% | P2 {p2_done}/{len(mjobs)} "
                            f"ok={p2_ok} hits={len(best_cand2)} best_dL={p2_best_dl:+.3e} elapsed={time.time()-t0:.1f}s",
                            flush=True,
                        )
            jp2 = Path(tmp_dir) / "c33_p2_wmod.jsonl"
            for tn, (l_out, tag, sqs) in sorted(best_cand2.items()):
                write_jsonl_candidate(jp2, tn, sqs, f"c33_wmod_{tag}")
                print(f"  P2 HIT n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)
            p2_wins, inv = _ingest_and_close(store, store_dir, jp2, args.workers, "c33_p2_closure")
            total_wins += p2_wins
            total_invalid += inv
            if inv > 0:
                print(f"ABORT: invalid={inv}!", flush=True)
                return 2
            cur_score = float(load_manifest(store_dir)["total_score"])

    delta = cur_score - start_score
    print(
        f"\nCYCLE 33 [GROUPS+WMOD] DONE in {time.time()-t0:.1f}s | P1_wins={p1_wins} P2_wins={p2_wins} "
        f"wins={total_wins} invalid={total_invalid} delta={delta:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
