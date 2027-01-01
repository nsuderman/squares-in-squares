#!/usr/bin/env python3
"""Cycle 35 Option 1: Blackwell sm_120 GPU Corner-Junction Synthesizer + Modular Cascade Transplant.

Isolates the 55-125 square top-right corner pocket C(c1, c2, f) bounded by frozen incoming
flush stacks + upright core border, synthesizes strictly tighter / +1-square corners on
GPU 0 (RTX 5060 Ti ONLY), promotes via CPU `fq --freeze`, logs winners to
`scratch/corner_atlas.json`, and cascade-transplants every hit across matching gap puzzles.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# MANDATORY GPU 0 ONLY GUARD (NEVER touch GPU 1 RTX 3060)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import c33_groups_corner_forge as gcf  # type: ignore
from pillar_b_modules import _flush_tilt_and_pitch, assemble_modular  # type: ignore
from squares.fq_bridge import (  # type: ignore
    FQ_BIN,
    cfg_to_packing,
    fq_check_cfg,
    load_store_packing,
    packing_to_cfg,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0299835458
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
GPU_BIN = str(ROOT / "cuda/gpu_corner_forge")
ATLAS_PATH = ROOT / "scratch/corner_atlas.json"

_FROZEN_DMAX_RE = re.compile(r'"frozen_dmax"\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)')


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def extract_corner_pocket(store_dir: Path, src_n: int) -> dict | None:
    """Extract the top-right corner pocket C plus frozen guard stacks and core border in local coords."""
    _, src_sqs = load_store_packing(store_dir, src_n)
    found = gcf.read_two_arm_any_sym(src_sqs)
    if found is None:
        return None
    _, _, lay = found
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
        return None

    a_core = m - c2 + 1
    b_core = m - c1 + 1
    if a_core < 4 or b_core < 4:
        return None

    t_tan = top_run[0]["tan_t"]
    r_tan = rgt_run[0]["tan_t"]
    p1_est = float(top_run[-1]["pos"] - top_run[0]["pos"]) / (len(top_run) - 1)
    p2_est = float(rgt_run[-1]["pos"] - rgt_run[0]["pos"]) / (len(rgt_run) - 1)
    if not (0.98 <= p1_est <= 1.65 and 0.98 <= p2_est <= 1.65):
        return None

    t_hi = top_run[-1]["pos"] + 0.5 * p1_est
    r_hi = rgt_run[-1]["pos"] + 0.5 * p2_est

    core_mask = is_up & (pts[:, 0] < a_core + 0.05) & (pts[:, 1] < b_core + 0.05)
    if abs(int(core_mask.sum()) - a_core * b_core) > 2:
        return None

    non_core = np.where(~core_mask)[0]
    t_lo = top_run[0]["pos"] - 0.5 * p1_est
    r_lo = rgt_run[0]["pos"] - 0.5 * p2_est
    c_idx = []
    for i in non_core:
        x, y = float(pts[i, 0]), float(pts[i, 1])
        tc = x + y * t_tan
        rc = y - x * r_tan
        in_top_strip = y >= b_core - 0.05 and x < a_core + 0.25
        in_rgt_strip = x >= a_core - 0.05 and y < b_core + 0.25
        if in_top_strip and tc <= t_hi:
            continue
        if in_rgt_strip and rc <= r_hi:
            continue
        c_idx.append(int(i))

    if len(c_idx) < 8 or len(c_idx) > 190:
        return None

    mid_top_y = L - 0.5 * (c1 - 1 + f)
    mid_rgt_x = L - 0.5 * (c2 - 1 + f)
    Y_c1 = max(0.0, L - (t_hi - mid_top_y * t_tan))
    X_c2 = max(0.0, L - (r_hi + mid_rgt_x * r_tan))

    # Fixed guard stacks: last 2 stacks of top_run and last 2 stacks of rgt_run
    top_guard_idx = list(top_run[-1]["idx"]) + (list(top_run[-2]["idx"]) if len(top_run) >= 2 else [])
    rgt_guard_idx = list(rgt_run[-1]["idx"]) + (list(rgt_run[-2]["idx"]) if len(rgt_run) >= 2 else [])
    top_guard_set = set(int(i) for i in top_guard_idx)
    rgt_guard_set = set(int(i) for i in rgt_guard_idx)

    # Bounding local corner box: top-right corner at (S_box, S_box)
    # Include both guard stacks + margin so frozen obstacles sit cleanly inside [0, S_box]^2
    raw_fixed = sorted(top_guard_set | rgt_guard_set)
    # Core border squares adjacent to the corner pocket
    core_border = [
        int(i) for i in np.where(core_mask)[0]
        if (pts[i, 0] > a_core - 1.6 and pts[i, 1] > L - X_c2 - 3.5)
        or (pts[i, 1] > b_core - 1.6 and pts[i, 0] > L - Y_c1 - 3.5)
    ]

    all_x = [float(pts[i, 0]) for i in c_idx + raw_fixed + core_border]
    all_y = [float(pts[i, 1]) for i in c_idx + raw_fixed + core_border]
    ox = max(0.0, min(all_x) - 0.6)
    oy = max(0.0, min(all_y) - 0.6)
    # Align top-right corner exactly to (S_box, S_box)!
    S_box = max(L - ox, L - oy)
    x_shift = S_box - L
    y_shift = S_box - L

    free_sqs = [(float(pts[i, 0] + x_shift), float(pts[i, 1] + y_shift), float(pts[i, 2])) for i in c_idx]
    top_guard = [(float(pts[i, 0] + x_shift), float(pts[i, 1] + y_shift), float(pts[i, 2])) for i in top_guard_set]
    rgt_guard = [(float(pts[i, 0] + x_shift), float(pts[i, 1] + y_shift), float(pts[i, 2])) for i in rgt_guard_set]
    core_guard = [(float(pts[i, 0] + x_shift), float(pts[i, 1] + y_shift), float(pts[i, 2])) for i in core_border]

    # Limit total squares to MAX_TOT = 256 (leave headroom for extra_n <= 2)
    while len(free_sqs) + len(top_guard) + len(rgt_guard) + len(core_guard) > 252 and core_guard:
        # Drop core border squares farthest from (S_box, S_box)
        core_guard.sort(key=lambda q: (S_box - q[0]) ** 2 + (S_box - q[1]) ** 2)
        core_guard.pop()

    if len(free_sqs) + len(top_guard) + len(rgt_guard) + len(core_guard) > 252:
        return None

    core_x = max(0.0, a_core + x_shift)
    core_y = max(0.0, b_core + y_shift)
    # Exact slanted back-wall cut planes in shifted corner-box coordinates:
    # Top arm:    x + y * t_tan >= t_cut
    # Right arm:  y - x * r_tan >= r_cut
    t_cut_shifted = t_hi + x_shift + y_shift * t_tan
    r_cut_shifted = r_hi + y_shift - x_shift * r_tan
    return {
        "src": src_n,
        "c1": c1,
        "c2": c2,
        "f": f,
        "Y_c1": Y_c1,
        "X_c2": X_c2,
        "p1": p1_est,
        "p2": p2_est,
        "S_box": S_box,
        "core_x": core_x,
        "core_y": core_y,
        "t_tan": float(t_tan),
        "t_cut": float(t_cut_shifted),
        "r_tan": float(r_tan),
        "r_cut": float(r_cut_shifted),
        "free": free_sqs,
        "top_guard": top_guard,
        "rgt_guard": rgt_guard,
        "core_guard": core_guard,
    }


def make_tightened_pocket(pkt: dict, delta: float, extra_n: int, seed: int) -> dict:
    """Shift top_guard right by +delta, rgt_guard up by +delta, and optionally inject +extra_n free squares."""
    S_box = pkt["S_box"]
    top_g = [(x + delta, y, a) for x, y, a in pkt["top_guard"]]
    rgt_g = [(x, y + delta, a) for x, y, a in pkt["rgt_guard"]]
    core_g = list(pkt["core_guard"])
    free = list(pkt["free"])
    rng = np.random.default_rng(seed)
    for _ in range(extra_n):
        # Insert near largest-gap pocket region (outside core)
        for _tr in range(20):
            px = float(rng.uniform(max(0.6, pkt["core_x"] - 0.5), S_box - 0.6))
            py = float(rng.uniform(max(0.6, pkt["core_y"] - 0.5), S_box - 0.6))
            if px > pkt["core_x"] or py > pkt["core_y"]:
                free.append((px, py, float(rng.uniform(0.0, 0.5 * math.pi))))
                break
    return {
        "S_box": S_box,
        "core_x": pkt["core_x"],
        "core_y": pkt["core_y"],
        "t_tan": pkt["t_tan"],
        "t_cut": pkt["t_cut"] + delta,
        "r_tan": pkt["r_tan"],
        "r_cut": pkt["r_cut"] + delta,
        "Y_c1": max(0.0, pkt["Y_c1"] - delta),
        "X_c2": max(0.0, pkt["X_c2"] - delta),
        "c1": pkt["c1"],
        "c2": pkt["c2"],
        "f": pkt["f"],
        "p1": pkt["p1"],
        "p2": pkt["p2"],
        "src": pkt["src"],
        "delta": delta,
        "extra_n": extra_n,
        "free": free,
        "fixed": top_g + rgt_g + core_g,
    }


def run_gpu_corner_batch(
    tpkt: dict,
    steps: int,
    seed: int,
    n_out: int,
    work_dir: Path,
    tag: str,
) -> tuple[list[tuple[float, float, int, list[tuple[float, float, float]]]], dict]:
    in_bin = work_dir / f"{tag}.in.bin"
    out_bin = work_dir / f"{tag}.out.bin"
    n_free = len(tpkt["free"])
    n_tot = n_free + len(tpkt["fixed"])
    S_box = float(tpkt["S_box"])
    with in_bin.open("wb") as f:
        f.write(struct.pack(
            "<iiiffffffffiI",
            n_tot, n_free, n_out,
            S_box, S_box,
            float(tpkt["core_x"]), float(tpkt["core_y"]),
            float(tpkt["t_tan"]), float(tpkt["t_cut"]),
            float(tpkt["r_tan"]), float(tpkt["r_cut"]),
            int(steps), int(seed),
        ))
        for x, y, a in tpkt["free"]:
            f.write(struct.pack("<fffi", float(x), float(y), float(a), 0))
        for x, y, a in tpkt["fixed"]:
            f.write(struct.pack("<fffi", float(x), float(y), float(a), 1))

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    r = subprocess.run([GPU_BIN, str(in_bin), str(out_bin)], env=env, capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not out_bin.exists():
        return [], {"err": (r.stderr or r.stdout).strip()[:240]}
    meta = {}
    try:
        meta = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    reps = []
    with out_bin.open("rb") as f:
        rn, kept = struct.unpack("<ii", f.read(8))
        for _ in range(kept):
            mo, s2, fam = struct.unpack("<ffi", f.read(12))
            buf = struct.unpack(f"<{3 * rn}f", f.read(12 * rn))
            sqs = [(buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]) for i in range(rn)]
            reps.append((mo, s2, fam, sqs))
    for p in (in_bin, out_bin):
        try:
            p.unlink()
        except OSError:
            pass
    return reps, meta


def _write_exact_box_cfg(sqs_rad: list[tuple[float, float, float]], s_box: float, path: Path) -> None:
    lines = [f"{len(sqs_rad)} {s_box:.17g}\n"]
    for x, y, a in sqs_rad:
        lines.append(f"{x:.17g} {y:.17g} {math.degrees(a):.17g}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _promote_corner_worker(args: tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], float, float, float, float, float, float, float, int, int, int, str, str]) -> dict:
    free_sqs, fixed_sqs, s_box, core_x, core_y, t_tan, t_cut, r_tan, r_cut, extra_n, fam, seed, work_dir_s, tag = args
    wd = Path(work_dir_s)
    in_cfg = wd / f"{tag}.in.cfg"
    out_cfg = wd / f"{tag}.out.cfg"
    n_free = len(free_sqs)
    n_tot = n_free + len(fixed_sqs)
    max_ds = 0.095 if extra_n > 0 else 0.005
    try:
        _write_exact_box_cfg(free_sqs + fixed_sqs, s_box, in_cfg)
        cmd = [
            str(FQ_BIN), "quench",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--freeze", f"{n_free}-{n_tot - 1}",
            "--loosen", "1.0",
            "--soft-a0", "0.06", "--soft-steps", "12", "--soft-kick", "0.006",
            "--seed", str(seed),
            "--deadline", "18",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=35.0)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            return {"ok": False, "fam": fam, "mg": -1.0, "mw": -1.0, "fd": 99.0, "free": None}
        m_fd = _FROZEN_DMAX_RE.search(r.stdout)
        fd = float(m_fd.group(1)) if m_fd else 0.0
        chk = fq_check_cfg(out_cfg)
        lines_out = out_cfg.read_text(encoding="utf-8").splitlines()
        s_hdr = float(lines_out[0].split()[1])
        _, out_sqs = cfg_to_packing(out_cfg)
        if chk is None:
            return {"ok": False, "fam": fam, "mg": -1.0, "mw": -1.0, "fd": fd, "free": None}
        mg, mw = chk
        # Compare header container side `s_hdr` (excludes frozen arm overhangs below/left of 0)!
        # For +1 extra square, allow slight expansion up to max_ds since +1 sq easily beats -0.07*c*dS!
        ok = (mg >= 1e-13) and (s_hdr <= s_box + max_ds) and (fd <= 1e-4)
        if ok:
            for x, y, a in out_sqs[:n_free]:
                ext = 0.5 * (abs(math.cos(a)) + abs(math.sin(a)))
                if x - ext < -1e-6 or x + ext > s_hdr + 1e-5 or y - ext < -1e-6 or y + ext > s_hdr + 1e-5:
                    ok = False
                    break
                if x < core_x - 0.15 and y < core_y - 0.15:
                    ok = False
                    break
                if y > core_y + 0.1 and (x + y * t_tan) < t_cut - 0.35:
                    ok = False
                    break
                if x > core_x + 0.1 and (y - x * r_tan) < r_cut - 0.35:
                    ok = False
                    break
        return {"ok": ok, "fam": fam, "mg": mg, "mw": mw, "fd": fd, "s_out": s_hdr, "free": out_sqs[:n_free] if ok else None}
    except Exception:
        return {"ok": False, "fam": fam, "mg": -1.0, "mw": -1.0, "fd": 99.0, "free": None}
    finally:
        for p in (in_cfg, out_cfg):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _transplant_fq_worker(args: tuple[list[tuple[float, float, float]], int, str, list[str], str, float]) -> dict:
    sqs, n, tag, fq_args, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c35t_{n}_{os.getpid()}_{abs(hash(tag))%99999}", timeout=60.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    l_out, out_sqs = res
    dl = l_out - cur_l
    return {"n": n, "ok": True, "l_out": l_out, "dl": dl, "sqs": out_sqs if dl < -1e-11 else None, "tag": tag}


def corner_to_module(tpkt: dict, free_sqs: list[tuple[float, float, float]], s_hdr: float | None = None) -> dict:
    S = float(s_hdr) if s_hdr is not None else float(tpkt["S_box"])
    dS = max(0.0, S - float(tpkt["S_box"]))
    c_sq = [(float(S - x), float(S - y), float(a)) for x, y, a in free_sqs]
    f_eff = min(0.995, float(tpkt["f"]) + dS) if float(tpkt["f"]) + dS >= 0.999 else float(tpkt["f"]) + dS
    net_gain = float(tpkt["extra_n"]) - (tpkt["c1"] / tpkt["p1"] + tpkt["c2"] / tpkt["p2"]) * dS
    return {
        "src": 90000 + tpkt["src"],
        "c1": tpkt["c1"],
        "c2": tpkt["c2"],
        "f": f_eff,
        "dS": dS,
        "net_gain": net_gain,
        "Y_c1": tpkt["Y_c1"] + dS,
        "X_c2": tpkt["X_c2"] + dS,
        "count": len(c_sq),
        "sq": c_sq,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control-only", action="store_true")
    ap.add_argument("--plus-one-only", action="store_true")
    ap.add_argument("--families", type=int, default=8)
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    store = BestStore(store_dir)
    t0 = time.time()

    if args.control_only:
        pkt = extract_corner_pocket(store_dir, 797)
        assert pkt is not None, "Could not extract n=797 corner pocket!"
        tpkt = make_tightened_pocket(pkt, delta=0.0, extra_n=0, seed=35001)
        print(
            f"CTRL n=797 (8,8) f={pkt['f']:.3f}: n_free={len(tpkt['free'])} n_fixed={len(tpkt['fixed'])} "
            f"S_box={tpkt['S_box']:.3f} core=({tpkt['core_x']:.2f},{tpkt['core_y']:.2f})",
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="c35ctrl_") as td:
            td_p = Path(td)
            all_reps = []
            for bi in range(4):
                reps, meta = run_gpu_corner_batch(tpkt, args.steps, 35100 + bi * 13, 8, td_p, f"ctrl_{bi}")
                print(f"  batch {bi}: {meta}", flush=True)
                assert "5060" in str(meta.get("gpu", "")), f"ABORT wrong GPU: {meta}"
                all_reps.extend(reps)
            all_reps.sort(key=lambda r: (r[0], r[1]))
            top = all_reps[:24]
            pjobs = [
                (r[3], tpkt["fixed"], tpkt["S_box"], tpkt["core_x"], tpkt["core_y"], tpkt["t_tan"], tpkt["t_cut"], tpkt["r_tan"], tpkt["r_cut"], 0, r[2], 35200 + k, td, f"pc_{k}_{os.getpid()}")
                for k, r in enumerate(top)
            ]
            feas = 0
            fam_ok = [0, 0, 0, 0]
            best_ds = 99.0
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pjobs))) as ex:
                for fut in as_completed([ex.submit(_promote_corner_worker, j) for j in pjobs]):
                    res = fut.result()
                    if "s_out" in res:
                        best_ds = min(best_ds, res["s_out"] - tpkt["S_box"])
                    if res["ok"]:
                        feas += 1
                        fam_ok[res["fam"] & 3] += 1
            print(
                f"CTRL DONE: min_gpu_ov={all_reps[0][0]:.6f} fq_freeze_feas={feas}/{len(pjobs)} "
                f"best_dS={best_ds:+.6f} fam_ok={fam_ok} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
            return 0 if (feas >= 1 or all_reps[0][0] < 0.03) else 1

    # Full synthesis campaign
    manifest = load_manifest(store_dir)
    entries = manifest.get("puzzles", manifest.get("entries", manifest))
    start_score = float(manifest["total_score"])
    cur_score = start_score
    with JOEGUN_BEST.open(encoding="utf-8") as f:
        ref = json.load(f)

    # Identify top two-arm families by sum_ds and select representative donor pockets across f
    fam_gaps: dict[tuple[int, int], list[tuple[float, int, float]]] = defaultdict(list)
    fam_pockets: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for n in range(220, 1001):
        cl = float(entries[str(n)]["L_str"])
        rl = float(ref[n - 1])
        pkt = extract_corner_pocket(store_dir, n)
        if pkt is None:
            continue
        key = tuple(sorted((pkt["c1"], pkt["c2"])))
        fam_pockets[key].append(pkt)
        ds = (cl - rl) / math.sqrt(n)
        if ds > 1e-10:
            fam_gaps[key].append((ds, n, cl - int(cl)))

    ranked_fams = sorted(fam_gaps.items(), key=lambda kv: -sum(x[0] for x in kv[1]))[: args.families]
    # Pick representative donor pockets across f (plus explicit priority gap donors!)
    priority_donors = {305, 756, 797, 685, 585, 632, 738, 851, 914, 983}
    specs: list[tuple[tuple[int, int], dict, float, int]] = []
    seen_spec_src: set[int] = set()
    modes = ((0.0, 1),) if args.plus_one_only else ((0.15, 0), (0.35, 0), (0.0, 1))
    for key, glist in ranked_fams:
        pks = fam_pockets.get(key, [])
        if not pks:
            continue
        pks.sort(key=lambda p: p["f"])
        gfs = [x[2] for x in glist]
        f_med = float(np.median(gfs))
        f_lo = float(np.percentile(gfs, 20))
        f_hi = float(np.percentile(gfs, 80))
        picked = []
        for ft in (f_lo, f_med, f_hi):
            best_pk = min(pks, key=lambda p: abs(p["f"] - ft))
            if best_pk["src"] not in {x["src"] for x in picked}:
                picked.append(best_pk)
        for pk in pks:
            if pk["src"] in priority_donors and pk["src"] not in {x["src"] for x in picked}:
                picked.append(pk)
        cap = 4 if args.plus_one_only else 2
        for pk in picked[:cap]:
            if pk["src"] in seen_spec_src:
                continue
            seen_spec_src.add(pk["src"])
            for delta, extra_n in modes:
                specs.append((key, pk, delta, extra_n))
    # Ensure every readable priority donor is included even if outside top families
    for dn in sorted(priority_donors):
        if dn in seen_spec_src:
            continue
        pk = extract_corner_pocket(store_dir, dn)
        if pk is None:
            continue
        key = tuple(sorted((pk["c1"], pk["c2"])))
        seen_spec_src.add(dn)
        for delta, extra_n in modes:
            specs.append((key, pk, delta, extra_n))

    print(
        f"CYCLE 35 [CORNER-FORGE] START | families={len(ranked_fams)} specs={len(specs)} "
        f"batches={args.batches} (={args.batches*512} reps/spec) workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    atlas: list[dict] = []
    total_wins = 0
    total_invalid = 0

    with tempfile.TemporaryDirectory(prefix="c35cf_") as tmp_dir:
        td_p = Path(tmp_dir)
        for s_idx, (key, pkt, delta, extra_n) in enumerate(specs, 1):
            t_s = time.time()
            tpkt = make_tightened_pocket(pkt, delta=delta, extra_n=extra_n, seed=35500 + s_idx * 17)
            all_reps = []
            gpu_name = "?"
            rps_list = []
            for bi in range(args.batches):
                reps, meta = run_gpu_corner_batch(
                    tpkt, args.steps, 36000 + s_idx * 97 + bi * 13, 6, td_p, f"cf_{s_idx}_{bi}",
                )
                if "gpu" in meta:
                    gpu_name = meta["gpu"]
                if "reps_per_s" in meta:
                    rps_list.append(float(meta["reps_per_s"]))
                all_reps.extend(reps)
            if not all_reps:
                print(f"  [{s_idx}/{len(specs)}] {key} src={pkt['src']} d={delta} +{extra_n} -> GPU ERR", flush=True)
                continue
            all_reps.sort(key=lambda r: (r[0], r[1]))
            promo = all_reps[:24]
            pjobs = [
                (r[3], tpkt["fixed"], tpkt["S_box"], tpkt["core_x"], tpkt["core_y"], tpkt["t_tan"], tpkt["t_cut"], tpkt["r_tan"], tpkt["r_cut"], extra_n, r[2], 37000 + s_idx * 31 + k, tmp_dir, f"pr_{s_idx}_{k}_{os.getpid()}")
                for k, r in enumerate(promo)
            ]
            ok_list = []
            feas = 0
            best_ds_seen = 99.0
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pjobs))) as ex:
                for fut in as_completed([ex.submit(_promote_corner_worker, j) for j in pjobs]):
                    res = fut.result()
                    if "s_out" in res:
                        best_ds_seen = min(best_ds_seen, res["s_out"] - tpkt["S_box"])
                    if res["ok"]:
                        feas += 1
                        ok_list.append(res)

            ok_list.sort(key=lambda z: z["s_out"])
            hit_tag = ""
            if ok_list:
                # Keep up to 3 distinct lowest-s_hdr promoted corners per spec!
                kept_here = 0
                best_ng = -99.0
                for cand_res in ok_list:
                    if kept_here >= 3:
                        break
                    cmod = corner_to_module(tpkt, cand_res["free"], cand_res["s_out"])
                    if cmod["net_gain"] > best_ng:
                        best_ng = cmod["net_gain"]
                    atlas.append({
                        "fam": list(key),
                        "src": pkt["src"],
                        "c1": cmod["c1"], "c2": cmod["c2"],
                        "f": cmod["f"], "dS": cmod["dS"], "net_gain": cmod["net_gain"],
                        "delta": delta, "extra_n": extra_n,
                        "count": cmod["count"], "Y_c1": cmod["Y_c1"], "X_c2": cmod["X_c2"],
                        "sq": cmod["sq"],
                    })
                    kept_here += 1
                hit_tag = f" *** ATLAS +{kept_here} (net={best_ng:+.3f}sq) ***"
            rps = float(np.mean(rps_list)) if rps_list else 0.0
            ds_str = f"{best_ds_seen:+.4f}" if best_ds_seen < 50 else "n/a"
            print(
                f"STATUS {fmt_bar(s_idx, len(specs))} {100*s_idx/len(specs):5.1f}% | "
                f"{s_idx:2d}/{len(specs)} {str(key):>7} src={pkt['src']:4d} f={pkt['f']:.3f} d={delta:.2f} +{extra_n} "
                f"nf={len(tpkt['free']):3d} gov={all_reps[0][0]:.5f} dS={ds_str} feas={feas:2d}/24 rps={rps:6.1f} "
                f"dt={time.time()-t_s:.1f}s{hit_tag}",
                flush=True,
            )

        ATLAS_PATH.write_text(json.dumps(atlas), encoding="utf-8")
        print(f"\nATLAS SAVED: {len(atlas)} synthesized feasible corners -> {ATLAS_PATH}", flush=True)

        # Cascade transplant every atlas corner across all matching gap puzzles
        if atlas:
            _, fars1, fars2 = gcf.extract_wide_module_library(store_dir)
            manifest = load_manifest(store_dir)
            entries = manifest.get("puzzles", manifest.get("entries", manifest))
            tjobs = []
            for n in range(220, 1001):
                cur_l = float(entries[str(n)]["L_str"])
                if cur_l - float(ref[n - 1]) <= 1e-10:
                    continue
                m = int(math.floor(cur_l))
                cur_f = cur_l - m
                cands = []
                for C0 in atlas:
                    # Try both direct (c1, c2) and transposed (c2, c1)
                    variants = [C0]
                    if C0["c1"] != C0["c2"]:
                        variants.append({
                            **C0,
                            "c1": C0["c2"], "c2": C0["c1"],
                            "Y_c1": C0["X_c2"], "X_c2": C0["Y_c1"],
                            "sq": [(dy, dx, 0.5 * math.pi - a) for dx, dy, a in C0["sq"]],
                        })
                    for C in variants:
                        if abs(C["f"] - cur_f) > 0.08:
                            continue
                        c1, c2 = C["c1"], C["c2"]
                        tp1 = _flush_tilt_and_pitch(c1, cur_f)
                        tp2 = _flush_tilt_and_pitch(c2, cur_f)
                        if tp1 is None or tp2 is None:
                            continue
                        _, p1 = tp1
                        _, p2 = tp2
                        rest = (m - c1 + 1) * (m - c2 + 1)
                        f1_list = [x for x in fars1.get(c1, []) if abs(x["f"] - cur_f) <= 0.05]
                        f2_list = [x for x in fars2.get(c2, []) if abs(x["f"] - cur_f) <= 0.05]
                        f1_list.sort(key=lambda z: c1 / p1 * z["L"] - z["count"])
                        f2_list.sort(key=lambda z: c2 / p2 * z["L"] - z["count"])
                        for F1 in f1_list[:8]:
                            s1_max = int(math.floor((cur_l + 0.025 - C["Y_c1"] - F1["L"]) / p1))
                            if s1_max < 1:
                                continue
                            for F2 in f2_list[:8]:
                                s2_max = int(math.floor((cur_l + 0.025 - C["X_c2"] - F2["L"]) / p2))
                                if s2_max < 1:
                                    continue
                                base_cnt = rest + C["count"] + F1["count"] + F2["count"]
                                for s1 in (s1_max, max(1, s1_max - 1)):
                                    for s2 in (s2_max, max(1, s2_max - 1)):
                                        cnt = base_cnt + s1 * c1 + s2 * c2
                                        if n <= cnt <= n + 2:
                                            pred_l = max(C["Y_c1"] + s1 * p1 + F1["L"], C["X_c2"] + s2 * p2 + F2["L"])
                                            if pred_l <= cur_l + 0.025:
                                                cands.append((pred_l - cur_l, cnt - n, C, F1, F2, s1, s2))
                cands.sort(key=lambda x: (x[0], x[1]))
                picked = 0
                seen = set()
                for _, _, C, F1, F2, s1, s2 in cands:
                    k = (C["src"], C["delta"], C["extra_n"], F1["src"], F2["src"], s1, s2)
                    if k in seen:
                        continue
                    seen.add(k)
                    sqs = assemble_modular(m, cur_f, C, F1, F2, s1, s2, n)
                    if sqs is None:
                        continue
                    tag = f"C{C['src']}_d{C['delta']}_e{C['extra_n']}_F{F1['src']}_{F2['src']}"
                    tjobs.append((sqs, n, f"{tag}_soft14", ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(38000 + n + picked), "--finish", "--deadline", "25"], tmp_dir, cur_l))
                    tjobs.append((sqs, n, f"{tag}_lo1015", ["--loosen", "1.015", "--finish", "--deadline", "25"], tmp_dir, cur_l))
                    picked += 1
                    if picked >= 4:
                        break

            print(f"CASCADE TRANSPLANT: {len(tjobs)} full-box fq jobs queued", flush=True)
            best_cand: dict[int, tuple[float, str, list]] = {}
            ok_cnt = 0
            best_dl = 1.0
            done = 0
            if tjobs:
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    for fut in as_completed([ex.submit(_transplant_fq_worker, j) for j in tjobs]):
                        r = fut.result()
                        done += 1
                        if r["ok"]:
                            ok_cnt += 1
                            if r["dl"] < best_dl:
                                best_dl = r["dl"]
                        if r["sqs"] is not None:
                            tn = r["n"]
                            if tn not in best_cand or r["l_out"] < best_cand[tn][0]:
                                best_cand[tn] = (r["l_out"], r["tag"], r["sqs"])
                        if done % 60 == 0 or done == len(tjobs):
                            print(
                                f"STATUS {fmt_bar(done, len(tjobs))} {100*done/len(tjobs):5.1f}% | "
                                f"TRANS {done}/{len(tjobs)} ok={ok_cnt} hits={len(best_cand)} best_dL={best_dl:+.3e}",
                                flush=True,
                            )
                jp = td_p / "c35_wins.jsonl"
                for tn, (l_out, tag, sqs) in sorted(best_cand.items()):
                    write_jsonl_candidate(jp, tn, sqs, f"c35_cf_{tag}")
                    print(f"  HIT n={tn:4d} [{tag}] dL={l_out - float(entries[str(tn)]['L_str']):+.6e}", flush=True)
                if jp.exists() and jp.stat().st_size > 0:
                    res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                    total_wins += int(res.get("accepted", res.get("improved", 0)))
                    total_invalid += int(res.get("invalid", 0))
                    if total_invalid > 0:
                        print(f"ABORT: invalid={total_invalid}!", flush=True)
                        return 2
                    if total_wins > 0:
                        cl_path = Path("/tmp/c35_closure.jsonl")
                        if cl_path.exists():
                            cl_path.unlink()
                        env = os.environ.copy()
                        env["PATH"] = f"{Path.home()}/.cargo/bin:{Path.home()}/.local/bin:" + env.get("PATH", "")
                        subprocess.run([RUST_BIN, "closure", "--store", str(store_dir), "--out-jsonl", str(cl_path)], env=env, cwd=str(ROOT), check=True)
                        if cl_path.exists() and cl_path.stat().st_size > 0:
                            cres = store.ingest_jsonl(cl_path, workers=args.workers, require_float64_roundtrip=True)
                            total_wins += int(cres.get("accepted", cres.get("improved", 0)))
                            total_invalid += int(cres.get("invalid", 0))
                            if total_invalid > 0:
                                return 2
                    cur_score = float(load_manifest(store_dir)["total_score"])

    delta_sc = cur_score - start_score
    print(
        f"\nCYCLE 35 [CORNER-FORGE] DONE in {time.time()-t0:.1f}s | atlas={len(atlas)} "
        f"wins={total_wins} invalid={total_invalid} delta={delta_sc:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
