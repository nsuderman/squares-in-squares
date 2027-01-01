#!/usr/bin/env python3
"""Cycle 38 Pillar 38A: Universal GPU High-c (c=7..13) End-Cap Atlas + Alt-Topology Forge + Deep Basin Polish.

Two stages:
  - `--build-atlas`: Synthesizes strictly feasible, `fq --freeze`-certified F1(c, f) end-caps
    (and exact main-diagonal mirror F2(c, f)) on GPU 0 (RTX 5060 Ti ONLY) for every
    c in {7..13} and f in {0.62, 0.68, 0.74, 0.80} using exact reflected-pocket coordinates
    with the existing `cuda/gpu_corner_forge` binary. Saves `scratch/endcap_atlas_c7_13.json`.
  - Default run (`--top 40 --workers 24`): Loads the certified atlas + store end-caps,
    enumerates mathematically optimal high-c (7..13) alternative (c1, c2, s1, s2) topologies,
    synthesizes donor-free corners on GPU 0, relaxes via `fq`, and IMMEDIATELY polishes every
    forged basin reaching `dL < +0.020` with:
      1) True 2-ring BFS GLS (`anneal gls --ring 2 --cut-mode 3`) -> `fq --soft-a0 0.14 --finish`
      2) Localized rounded-square corner melt (`anneal sched`) -> `fq --loosen 1.005 --finish`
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

# MANDATORY GPU 0 ONLY GUARD (NEVER touch GPU 1 RTX 3060)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import c33_groups_corner_forge as gcf  # type: ignore
import c35_corner_forge as cf  # type: ignore
from pillar_b_modules import _flush_tilt_and_pitch, extract_module_library  # type: ignore
from squares.fq_bridge import (  # type: ignore
    ANNEAL_BIN,
    FQ_BIN,
    cfg_to_packing,
    fq_check_cfg,
    load_store_packing,
    packing_to_cfg,
    run_anneal_then_fq,
    run_fq_quench,
    write_jsonl_candidate,
)
from squares.store import BestStore  # type: ignore

TOP50_LIVE = 22.0295280344
JOEGUN_BEST = ROOT / "public_cache/jonathan1506/joegun-squares-packings/best.json"
RUST_BIN = str(ROOT / "rust/target/release/squares-solver")
ATLAS_PATH = ROOT / "scratch/endcap_atlas_c7_13.json"

ATLAS_CS = [7, 8, 9, 10, 11, 12, 13]
ATLAS_FS = [0.62, 0.68, 0.74, 0.80]


def load_manifest(store_dir: Path) -> dict:
    with (store_dir / "manifest.json").open(encoding="utf-8") as f:
        return json.load(f)


def fmt_bar(done: int, total: int, width: int = 20) -> str:
    filled = int(round(width * (done / max(1, total))))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def _write_exact_box_cfg(sqs: list[tuple[float, float, float]], s_box: float, path: Path) -> None:
    lines = [f"{len(sqs)} {s_box:.17g}\n"]
    for x, y, a in sqs:
        lines.append(f"{x:.17g} {y:.17g} {math.degrees(a):.17g}\n")
    path.write_text("".join(lines), encoding="utf-8")


def mirror_f1_to_f2(f1: dict) -> dict:
    """Exact main-diagonal mirror of canonical F1(x, dy, a) -> F2(dx=dy, y=x, pi/2-a)."""
    return {
        "src": f1["src"],
        "c": int(f1["c"]),
        "f": float(f1["f"]),
        "L": float(f1["L"]),
        "count": int(f1["count"]),
        "waste": float(f1.get("waste", 0.0)),
        "sq": [(float(dy), float(x), float(0.5 * math.pi - a)) for x, dy, a in f1["sq"]],
    }


def _promote_cap_worker(args: tuple) -> dict:
    (free_sqs, fixed_sqs, s_box, core_y, t_tan_pkt, t_cut_pkt, seed, work_dir_s, tag) = args
    wd = Path(work_dir_s)
    in_cfg = wd / f"{tag}.in.cfg"
    out_cfg = wd / f"{tag}.out.cfg"
    n_free = len(free_sqs)
    n_tot = n_free + len(fixed_sqs)
    try:
        _write_exact_box_cfg(free_sqs + fixed_sqs, s_box, in_cfg)
        cmd = [
            str(FQ_BIN), "quench",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--freeze", f"{n_free}-{n_tot - 1}",
            "--loosen", "1.0",
            "--soft-a0", "0.06", "--soft-steps", "12", "--soft-kick", "0.006",
            "--deadline", "10",
            "--seed", str(seed),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=28.0)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            return {"ok": False, "mg": -1.0, "mw": -1.0, "s_hdr": 99.0, "free": None}
        chk = fq_check_cfg(out_cfg)
        lines_out = out_cfg.read_text(encoding="utf-8").splitlines()
        s_hdr = float(lines_out[0].split()[1])
        _, out_sqs = cfg_to_packing(out_cfg)
        if chk is None:
            return {"ok": False, "mg": -1.0, "mw": -1.0, "s_hdr": s_hdr, "free": None}
        mg, mw = chk
        ok = (mg >= -1e-7) and (mw >= -1e-7) and (s_hdr <= s_box + 0.085)
        if ok:
            for xr, yl, ar in out_sqs[:n_free]:
                ext = 0.5 * (abs(math.cos(ar)) + abs(math.sin(ar)))
                if xr - ext < -1e-4 or xr + ext > s_hdr + 1e-4 or yl - ext < -1e-4 or yl + ext > s_hdr + 1e-4:
                    ok = False
                    break
                if yl < core_y - 0.1:
                    ok = False
                    break
                if (xr + yl * t_tan_pkt) < t_cut_pkt - 0.25:
                    ok = False
                    break
        return {"ok": ok, "mg": mg, "mw": mw, "s_hdr": s_hdr, "free": out_sqs[:n_free] if ok else None}
    except Exception:
        return {"ok": False, "mg": -1.0, "mw": -1.0, "s_hdr": 99.0, "free": None}
    finally:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)


def _build_cap_spec(c: int, f: float, L_cap: float, n_cap: int, seed: int) -> dict | None:
    tp = _flush_tilt_and_pitch(c, f)
    if tp is None:
        return None
    t, p = tp
    h = c - 1 + f
    cs, sn = math.cos(t), math.sin(t)
    t_tan = math.tan(t)

    L_dummy = max(h + 2.0, L_cap + 2.5 * p + 2.0)
    S_box = max(h + 1.2, L_cap + 2.2 * p + 0.5 * h * t_tan + 1.0)
    mid_y = L_dummy - 0.5 * h
    y_off = L_dummy - S_box

    # World-space top stacks k = 0, 1 mapped into reflected pocket coordinates:
    #   x_ref = S_box - x,  y_loc = y - (L_dummy - S_box),  a_ref = -a (+t)
    guard_stacks: list[list[tuple[float, float, float]]] = []
    for k in range(2):
        xc_k = L_cap + (k + 0.5) * p
        st = []
        for j in range(c):
            u = j - 0.5 * (c - 1)
            xw = xc_k + u * sn
            yw = mid_y + u * cs
            aw = -t
            st.append((S_box - xw, yw - y_off, -aw))
        guard_stacks.append(st)

    # Guard plane along stack 0's left face in world (= high x_ref face in reflected pocket)
    t_tan_pkt = t_tan
    t_cut_pkt = max(xr + yl * t_tan_pkt for xr, yl, _ in guard_stacks[0]) + 0.5 / cs
    core_y = S_box - h

    # Floor guard squares strictly below y = core_y
    floor_g: list[tuple[float, float, float]] = []
    xf = 0.5
    while xf <= S_box - 0.5 + 1e-9:
        floor_g.append((xf, core_y - 0.5, 0.0))
        xf += 1.0

    fixed = guard_stacks[0] + guard_stacks[1] + floor_g
    if n_cap + len(fixed) > 254:
        return None

    # Random donor-free initial positions strictly inside the reflected wedge
    rng = np.random.default_rng(seed)
    free_init: list[tuple[float, float, float]] = []
    for _ in range(n_cap):
        px, py = S_box - 0.8, core_y + 0.8
        for _tr in range(400):
            xr = float(rng.uniform(0.52, S_box - 0.52))
            yl = float(rng.uniform(core_y + 0.52, S_box - 0.52))
            if xr + yl * t_tan_pkt >= t_cut_pkt + 0.2:
                px, py = xr, yl
                break
        free_init.append((px, py, float(rng.uniform(0.0, 0.5 * math.pi))))

    return {
        "c": c, "f": f, "L_cap": L_cap, "n_cap": n_cap, "h": h, "p": p,
        "S_box": S_box, "core_y": core_y,
        "t_tan_pkt": t_tan_pkt, "t_cut_pkt": t_cut_pkt,
        "free": free_init, "fixed": fixed,
        "tpkt": {
            "S_box": S_box, "core_x": S_box, "core_y": core_y,
            "t_tan": t_tan_pkt, "t_cut": t_cut_pkt,
            "r_tan": 0.0, "r_cut": -1e9,
            "free": free_init, "fixed": fixed,
        },
    }


def build_endcap_atlas(store_dir: Path, workers: int) -> int:
    t0 = time.time()
    _, fars1_store, _ = extract_module_library(store_dir)
    print(
        f"CYCLE 38 [38A-STAGE1] BUILDING UNIVERSAL END-CAP ATLAS c={ATLAS_CS} f={ATLAS_FS} "
        f"(store F1 count={sum(len(v) for v in fars1_store.values())})",
        flush=True,
    )
    atlas_f1: dict[str, list[dict]] = defaultdict(list)
    atlas_f2: dict[str, list[dict]] = defaultdict(list)

    with tempfile.TemporaryDirectory(prefix="c38cap_") as td:
        td_p = Path(td)
        for ci, c in enumerate(ATLAS_CS):
            for fi, f in enumerate(ATLAS_FS):
                tp = _flush_tilt_and_pitch(c, f)
                if tp is None:
                    continue
                t, p = tp
                h = c - 1 + f
                t_tan = math.tan(t)
                base_L = 0.5 * h * t_tan + 1.6
                # Seed candidate from store library if within |df| <= 0.03
                best_rec: dict | None = None
                for srec in fars1_store.get(c, []):
                    if abs(srec["f"] - f) <= 0.03:
                        w = srec["L"] * h - len(srec["sq"])
                        if best_rec is None or w < best_rec["waste"]:
                            best_rec = {
                                "src": f"store_{srec['src']}", "c": c, "f": f,
                                "L": float(srec["L"]), "count": len(srec["sq"]),
                                "waste": float(w), "sq": srec["sq"],
                            }

                best_gov = math.inf
                for li, dL in enumerate((-0.5, 0.1, 0.7)):
                    L_cap = max(2.2, base_L + dL)
                    area = L_cap * h
                    n_cands = sorted({max(10, min(70, int(round(rho * area)))) for rho in (0.86, 0.90, 0.93)})
                    for ni, n_cap in enumerate(n_cands):
                        sp = _build_cap_spec(c, f, L_cap, n_cap, 38600 + c * 97 + fi * 31 + li * 7 + ni)
                        if sp is None:
                            continue
                        all_reps = []
                        for bi in range(2):
                            reps, meta = cf.run_gpu_corner_batch(
                                sp["tpkt"], 12000, 38700 + c * 53 + fi * 19 + li * 11 + ni * 5 + bi, 4, td_p,
                                f"cap_{c}_{fi}_{li}_{ni}_{bi}",
                            )
                            if meta.get("gpu") and "5060" not in str(meta["gpu"]):
                                raise RuntimeError(f"GPU guard failed: {meta}")
                            all_reps.extend(reps)
                        if not all_reps:
                            continue
                        all_reps.sort(key=lambda r: (r[0], r[1]))
                        if all_reps[0][0] < best_gov:
                            best_gov = all_reps[0][0]
                        pjobs = [
                            (
                                r[3], sp["fixed"], sp["S_box"], sp["core_y"],
                                sp["t_tan_pkt"], sp["t_cut_pkt"],
                                38800 + c * 31 + fi * 13 + ri, td,
                                f"pcap_{c}_{fi}_{li}_{ni}_{ri}_{os.getpid()}",
                            )
                            for ri, r in enumerate(all_reps[:4])
                        ]
                        with ProcessPoolExecutor(max_workers=min(workers, len(pjobs))) as ex:
                            for fut in as_completed([ex.submit(_promote_cap_worker, j) for j in pjobs]):
                                pr = fut.result()
                                if pr["ok"] and pr["free"] is not None:
                                    # Un-reflect back to canonical F1(x, dy, a) using exact certified s_hdr
                                    s_eff = float(pr["s_hdr"])
                                    ds = max(0.0, s_eff - sp["S_box"])
                                    f1_sq = [(s_eff - xr, s_eff - yl, -ar) for xr, yl, ar in pr["free"]]
                                    L_eff = float(L_cap) + ds
                                    waste = L_eff * h - n_cap
                                    if best_rec is None or waste < best_rec["waste"]:
                                        best_rec = {
                                            "src": "gpu_atlas", "c": c, "f": f,
                                            "L": L_eff, "count": int(n_cap),
                                            "waste": float(waste), "sq": f1_sq,
                                            "mg": float(pr["mg"]),
                                            "ds": float(ds),
                                        }

                if best_rec is not None:
                    f2_rec = mirror_f1_to_f2(best_rec)
                    atlas_f1[str(c)].append(best_rec)
                    atlas_f2[str(c)].append(f2_rec)
                    print(
                        f"  CAP c={c:2d} f={f:.2f}: OK src={best_rec['src']:10s} L={best_rec['L']:.3f} "
                        f"n={best_rec['count']:2d} waste={best_rec['waste']:.2f} best_gov={best_gov:.4f}",
                        flush=True,
                    )
                else:
                    print(f"  CAP c={c:2d} f={f:.2f}: MISS (best_gov={best_gov:.4f})", flush=True)

    payload = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cs": ATLAS_CS,
        "fs": ATLAS_FS,
        "fars1": dict(atlas_f1),
        "fars2": dict(atlas_f2),
    }
    ATLAS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ATLAS_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"Saved end-cap atlas to {ATLAS_PATH} in {time.time()-t0:.1f}s "
        f"(f1_total={sum(len(v) for v in atlas_f1.values())})",
        flush=True,
    )

    # Stage 1 Verification Gate: coverage for c in {8..12} across all 4 f values + n=797 (10,10) & (11,11) test
    missing = []
    for c in (8, 9, 10, 11, 12):
        got_fs = {round(r["f"], 2) for r in atlas_f1.get(str(c), [])}
        for f in ATLAS_FS:
            if f not in got_fs:
                missing.append((c, f))
    if missing:
        print(f"STAGE 1 GATE WARN/FAIL: missing caps {missing}", flush=True)
        return 1

    fars1_all, fars2_all = _load_merged_endcaps(store_dir)
    cur_l, _ = load_store_packing(store_dir, 797)
    L_tgt = cur_l - 0.002
    m_tgt = int(math.floor(L_tgt))
    f_tgt = L_tgt - m_tgt
    with tempfile.TemporaryDirectory(prefix="c38gate_") as td:
        td_p = Path(td)
        for pair in ((10, 10), (11, 11)):
            c1, c2 = pair
            F1 = _nearest_endcap(fars1_all.get(c1, []), f_tgt, max_df=0.10)
            F2 = _nearest_endcap(fars2_all.get(c2, []), f_tgt, max_df=0.10)
            assert F1 is not None and F2 is not None, f"Missing cap for {pair}"
            tp1 = _flush_tilt_and_pitch(c1, f_tgt)
            tp2 = _flush_tilt_and_pitch(c2, f_tgt)
            assert tp1 is not None and tp2 is not None
            a_core = m_tgt - c2 + 1
            b_core = m_tgt - c1 + 1
            s1_max = int(math.floor((a_core + 1.5 - F1["L"]) / tp1[1]))
            s2_max = int(math.floor((b_core + 1.5 - F2["L"]) / tp2[1]))
            best_sp = None
            for s1 in range(max(2, s1_max - 4), s1_max + 2):
                for s2 in range(max(2, s2_max - 4), s2_max + 2):
                    sp = build_analytical_two_arm(797, m_tgt, f_tgt, c1, c2, s1, s2, F1, F2)
                    if sp is None:
                        continue
                    if best_sp is None or abs(sp["rho_c"] - 0.92) < abs(best_sp["rho_c"] - 0.92):
                        best_sp = sp
            assert best_sp is not None, f"No viable spec for n=797 pair={pair}"
            arms_only = best_sp["core_sqs"] + best_sp["top_all"] + best_sp["rgt_all"]
            p_a = td_p / f"a_{c1}.cfg"
            packing_to_cfg(arms_only, p_a)
            chk_a = fq_check_cfg(p_a)
            arms_caps = best_sp["core_sqs"] + best_sp["f1_sqs"] + best_sp["top_all"] + best_sp["f2_sqs"] + best_sp["rgt_all"]
            p_ac = td_p / f"ac_{c1}.cfg"
            packing_to_cfg(arms_caps, p_ac)
            chk_ac = fq_check_cfg(p_ac)
            reps, meta = cf.run_gpu_corner_batch(best_sp["tpkt"], 14000, 38900 + c1, 4, td_p, f"g_{c1}")
            assert "5060" in str(meta.get("gpu", "")), f"Wrong GPU: {meta}"
            c_world = [(x - best_sp["xs"], y - best_sp["ys"], a) for x, y, a in reps[0][3]]
            full = arms_caps + c_world
            res = run_fq_quench(full, ["--loosen", "1.015", "--finish", "--deadline", "25"], td_p, f"gfq_{c1}", timeout=75.0)
            dl = (res[0] - cur_l) if res is not None else math.inf
            print(
                f"GATE n=797 pair={pair} s=({best_sp['s1']},{best_sp['s2']}) rem={best_sp['rem']} "
                f"rho={best_sp['rho_c']:.3f} arms_only={chk_a} arms_caps={chk_ac} "
                f"top_gov={reps[0][0]:.5f} dL={dl:+.5f}",
                flush=True,
            )
            assert chk_a is not None and chk_a[0] >= -1e-12, f"arms_only overlap: {chk_a}"
            assert chk_ac is not None and chk_ac[0] >= -0.06, f"arms_caps overlap: {chk_ac}"
            assert reps[0][0] < 0.05, f"top_gov too high: {reps[0][0]}"
            assert dl < 0.10, f"full-box fq dL too high: {dl}"
    print("STAGE 1 GATE PASSED!", flush=True)
    return 0


def _load_merged_endcaps(store_dir: Path) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    _, fars1_s, fars2_s = extract_module_library(store_dir)
    fars1: dict[int, list[dict]] = defaultdict(list)
    fars2: dict[int, list[dict]] = defaultdict(list)
    for k, v in fars1_s.items():
        fars1[int(k)].extend(v)
    for k, v in fars2_s.items():
        fars2[int(k)].extend(v)
    if ATLAS_PATH.exists():
        data = json.loads(ATLAS_PATH.read_text(encoding="utf-8"))
        for k, v in data.get("fars1", {}).items():
            for rec in v:
                fars1[int(k)].append(rec)
        for k, v in data.get("fars2", {}).items():
            for rec in v:
                fars2[int(k)].append(rec)
    return fars1, fars2


def _nearest_endcap(pool: list[dict], f: float, max_df: float = 0.10) -> dict | None:
    best = None
    best_key = (math.inf, math.inf)
    for rec in pool:
        df = abs(float(rec["f"]) - f)
        if df <= max_df:
            key = (df, float(rec.get("waste", 99.0)))
            if key < best_key:
                best_key = key
                best = rec
    return best


def build_analytical_two_arm(
    n: int, m: int, f: float, c1: int, c2: int, s1: int, s2: int, F1: dict | None, F2: dict | None,
) -> dict | None:
    if F1 is None or F2 is None:
        return None
    if abs(float(F1["f"]) - f) > 0.10 or abs(float(F2["f"]) - f) > 0.10:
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

    f1_sqs = [(float(x), L - float(dy), float(a)) for x, dy, a in F1["sq"]]
    f2_sqs = [(L - float(dx), float(y), float(a)) for dx, y, a in F2["sq"]]

    core_cnt = a_core * b_core
    rem = n - (core_cnt + len(f1_sqs) + s1 * c1 + len(f2_sqs) + s2 * c2)
    if rem < 28 or rem > 125:
        return None

    cs1, sn1 = math.cos(t1), math.sin(t1)
    cs2, sn2 = math.cos(t2), math.sin(t2)

    x_top_end = float(F1["L"]) + s1 * p1
    if x_top_end > a_core + 1.8:
        return None
    y_rgt_end = float(F2["L"]) + s2 * p2
    if y_rgt_end > b_core + 1.8:
        return None

    a_open = L * L - core_cnt - x_top_end * (c1 - 1 + f) - y_rgt_end * (c2 - 1 + f)
    if a_open <= 5.0:
        return None
    rho_c = rem / a_open
    if not (0.78 <= rho_c <= 0.995):
        return None

    core_sqs = [(i + 0.5, j + 0.5, 0.0) for i in range(a_core) for j in range(b_core)]

    mid_top_y = L - 0.5 * (c1 - 1 + f)
    top_stacks: list[list[tuple[float, float, float]]] = []
    for k in range(s1):
        xc = float(F1["L"]) + (k + 0.5) * p1
        st = [(xc + (j - 0.5 * (c1 - 1)) * sn1, mid_top_y + (j - 0.5 * (c1 - 1)) * cs1, -t1) for j in range(c1)]
        top_stacks.append(st)

    mid_rgt_x = L - 0.5 * (c2 - 1 + f)
    rgt_stacks: list[list[tuple[float, float, float]]] = []
    for k in range(s2):
        yc = float(F2["L"]) + (k + 0.5) * p2
        st = [(mid_rgt_x + (j - 0.5 * (c2 - 1)) * cs2, yc + (j - 0.5 * (c2 - 1)) * sn2, t2) for j in range(c2)]
        rgt_stacks.append(st)

    top_all = [q for st in top_stacks for q in st]
    rgt_all = [q for st in rgt_stacks for q in st]
    top_guard = [q for st in top_stacks[-2:] for q in st]
    rgt_guard = [q for st in rgt_stacks[-2:] for q in st]

    t_tan = -math.tan(t1)
    r_tan = math.tan(t2)
    t_hi = max(x + y * t_tan for x, y, _ in top_stacks[-1]) + 0.5 * (cs1 + sn1 * abs(t_tan))
    r_hi = max(y - x * r_tan for x, y, _ in rgt_stacks[-1]) + 0.5 * (cs2 + sn2 * r_tan)

    core_border = [
        q for q in core_sqs
        if (q[0] > a_core - 1.6 and q[1] > y_rgt_end - 3.5)
        or (q[1] > b_core - 1.6 and q[0] > x_top_end - 3.5)
    ]

    all_g = top_guard + rgt_guard + core_border
    ox = max(0.0, min(q[0] for q in all_g) - 0.6)
    oy = max(0.0, min(q[1] for q in all_g) - 0.6)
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

    rng = np.random.default_rng(38000 + n * 17 + c1 * 7 + c2 * 3 + s1 + s2)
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
            "free": free_init, "fixed": tg_s + rg_s + cg_s,
        },
    }


def enumerate_highc_topologies(
    n: int,
    L_tgt: float,
    cur_pair: tuple[int, int] | None,
    fars1: dict[int, list[dict]],
    fars2: dict[int, list[dict]],
    max_cands: int = 6,
) -> list[dict]:
    m = int(math.floor(L_tgt))
    f = L_tgt - m
    gains: dict[int, float] = {}
    for c in ATLAS_CS:
        tp = _flush_tilt_and_pitch(c, f)
        if tp is not None:
            gains[c] = max(0.0, (L_tgt - c) * (f - math.sin(tp[0])))
    max_gain = max(gains.values(), default=1.0) * 2.0
    if max_gain <= 1e-6:
        max_gain = 1.0

    cands: list[tuple[float, dict]] = []
    seen: set[tuple[int, int]] = set()
    for c1 in ATLAS_CS:
        F1 = _nearest_endcap(fars1.get(c1, []), f, max_df=0.10)
        tp1 = _flush_tilt_and_pitch(c1, f)
        if F1 is None or tp1 is None:
            continue
        for c2 in ATLAS_CS:
            if c2 < c1:
                continue
            F2 = _nearest_endcap(fars2.get(c2, []), f, max_df=0.10)
            tp2 = _flush_tilt_and_pitch(c2, f)
            if F2 is None or tp2 is None:
                continue
            a_core = m - c2 + 1
            b_core = m - c1 + 1
            if a_core < 5 or b_core < 5:
                continue
            s1_max = int(math.floor((a_core + 1.8 - float(F1["L"])) / tp1[1]))
            s2_max = int(math.floor((b_core + 1.8 - float(F2["L"])) / tp2[1]))
            if s1_max < 2 or s2_max < 2:
                continue
            is_new = 0 if (cur_pair is not None and tuple(sorted(cur_pair)) == (c1, c2)) else 1
            gain_norm = (gains.get(c1, 0.0) + gains.get(c2, 0.0)) / max_gain
            best_pair = None
            for s1 in range(max(2, s1_max - 4), s1_max + 2):
                for s2 in range(max(2, s2_max - 4), s2_max + 2):
                    sp = build_analytical_two_arm(n, m, f, c1, c2, s1, s2, F1, F2)
                    if sp is None:
                        continue
                    score = abs(sp["rho_c"] - 0.92) - 0.20 * is_new - 0.04 * gain_norm
                    if best_pair is None or score < best_pair[0]:
                        best_pair = (score, sp)
            if best_pair is not None and (c1, c2) not in seen:
                seen.add((c1, c2))
                cands.append(best_pair)
    cands.sort(key=lambda x: x[0])
    return [x[1] for x in cands[:max_cands]]


def _full_fq_worker(args: tuple) -> dict:
    sqs, n, tag, fq_args, work_dir_s, cur_l = args
    res = run_fq_quench(sqs, fq_args, Path(work_dir_s), f"c38a_{n}_{os.getpid()}_{abs(hash(tag))%99999}", timeout=85.0)
    if res is None:
        return {"n": n, "ok": False, "l_out": math.inf, "dl": math.inf, "sqs": None, "tag": tag}
    l_out, out_sqs = res
    return {"n": n, "ok": True, "l_out": l_out, "dl": l_out - cur_l, "sqs": out_sqs, "tag": tag}


def _polish_basin_worker(args: tuple) -> dict:
    kind, sqs, n, tag, seed, cur_l, work_dir_s = args
    wd = Path(work_dir_s)
    if kind == "gls":
        a_args = [
            "--cut-mode", "3", "--shrink", "0.004", "--ms", "5000", "--ng", "32", "--nl", "16",
            "--ring", "2", "--relax", "20", "--strike-iters", "8", "--seed", str(seed),
        ]
        fq_args = ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(seed), "--finish", "--deadline", "25"]
        res = run_anneal_then_fq(sqs, "gls", a_args, fq_args, wd, f"p38g_{n}_{seed}_{os.getpid()}", timeout_anneal=40.0, timeout_fq=85.0)
        if res is None:
            return {"ok": False, "l_out": math.inf, "sqs": None, "tag": f"{tag}_gls2_s{seed%100}"}
        return {"ok": True, "l_out": res[0], "sqs": res[1], "tag": f"{tag}_gls2_s{seed%100}"}

    # Localized rounded-square corner melt
    in_cfg = wd / f"p38m_{n}_{seed}_{os.getpid()}_in.cfg"
    out_cfg = wd / f"p38m_{n}_{seed}_{os.getpid()}_out.cfg"
    try:
        s_in = packing_to_cfg(sqs, in_cfg)
        cx, cy = max(2.5, s_in - 3.5), max(2.5, s_in - 3.5)
        cmd = [
            str(ANNEAL_BIN), "sched",
            "--in", str(in_cfg), "--out", str(out_cfg),
            "--cx", f"{cx:.3f}", "--cy", f"{cy:.3f}", "--rad", "8.5",
            "--sweeps", "8000",
            "--r", "0:0,0.18:0.26,0.78:0,1:0",
            "--bp", "0:400,0.2:80,0.8:2000,1:4500",
            "--lag-tol", "0.002", "--seed", str(seed),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120.0)
        if proc.returncode != 0 or not out_cfg.exists():
            return {"ok": False, "l_out": math.inf, "sqs": None, "tag": f"{tag}_cmelt_s{seed%100}"}
        _, sqs_mc = cfg_to_packing(out_cfg)
        res = run_fq_quench(sqs_mc, ["--loosen", "1.005", "--finish", "--deadline", "25"], wd, f"p38mfq_{n}_{seed}_{os.getpid()}", timeout=75.0)
        if res is None:
            return {"ok": False, "l_out": math.inf, "sqs": None, "tag": f"{tag}_cmelt_s{seed%100}"}
        return {"ok": True, "l_out": res[0], "sqs": res[1], "tag": f"{tag}_cmelt_s{seed%100}"}
    except Exception:
        return {"ok": False, "l_out": math.inf, "sqs": None, "tag": f"{tag}_cmelt_s{seed%100}"}
    finally:
        in_cfg.unlink(missing_ok=True)
        out_cfg.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-atlas", action="store_true")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--cands-per-n", type=int, default=6)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--store-dir", default="solutions/best")
    args = ap.parse_args()

    store_dir = ROOT / args.store_dir
    if args.build_atlas:
        return build_endcap_atlas(store_dir, args.workers)

    store = BestStore(store_dir)
    fars1, fars2 = _load_merged_endcaps(store_dir)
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
        f"CYCLE 38 [38A-STAGE2] HIGH-c (7..13) FORGE + BASIN POLISH START | targets={len(targets)} "
        f"f1_caps={sum(len(v) for v in fars1.values())} batches={args.batches} workers={args.workers} "
        f"start_score={start_score:.10f} (gap50={start_score - TOP50_LIVE:+.6f})",
        flush=True,
    )

    total_wins = 0
    total_invalid = 0
    total_polished = 0
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="c38hc_") as tmp_dir:
        td_p = Path(tmp_dir)
        for t_idx, (_, n, cur_l, ref_l) in enumerate(targets, 1):
            t_n = time.time()
            _, sqs_cur = load_store_packing(store_dir, n)
            found = gcf.read_two_arm_any_sym(sqs_cur)
            cur_pair = (found[2]["c1"], found[2]["c2"]) if found else None
            specs = enumerate_highc_topologies(n, cur_l - 0.002, cur_pair, fars1, fars2, max_cands=args.cands_per_n)
            if not specs:
                print(f"  [{t_idx:2d}/{len(targets)}] n={n:4d} no viable high-c topologies", flush=True)
                continue

            fjobs = []
            best_gov = math.inf
            for si, sp in enumerate(specs):
                all_reps = []
                for bi in range(args.batches):
                    reps, meta = cf.run_gpu_corner_batch(
                        sp["tpkt"], args.steps, 38200 + n * 31 + si * 7 + bi, 4, td_p, f"hc_{n}_{si}_{bi}",
                    )
                    if meta.get("gpu") and "5060" not in str(meta["gpu"]):
                        raise RuntimeError(f"GPU guard failed: {meta}")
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
                    fjobs.append((full, n, f"{tag}_lo1015", ["--loosen", "1.015", "--finish", "--deadline", "25"], tmp_dir, cur_l))
                    fjobs.append((full, n, f"{tag}_soft14", ["--soft-a0", "0.14", "--soft-steps", "18", "--soft-kick", "0.015", "--seed", str(38500 + n + si * 5 + ri), "--finish", "--deadline", "25"], tmp_dir, cur_l))

            best_l = math.inf
            best_sqs = None
            best_tag = "none"
            ok_cnt = 0
            polish_seeds: list[tuple[float, list[tuple[float, float, float]], str]] = []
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
                            if r["l_out"] < cur_l + 0.020:
                                polish_seeds.append((r["l_out"], r["sqs"], r["tag"]))

            # Immediate Deep Basin Polish on up to top 2 forged basins within dL < +0.020!
            p_cnt = 0
            if polish_seeds:
                polish_seeds.sort(key=lambda x: x[0])
                pjobs = []
                for pi, (_, psqs, ptag) in enumerate(polish_seeds[:2]):
                    pjobs.append(("gls", psqs, n, ptag, 38900 + n * 13 + pi * 2 + 0, cur_l, tmp_dir))
                    pjobs.append(("gls", psqs, n, ptag, 38900 + n * 13 + pi * 2 + 1, cur_l, tmp_dir))
                    pjobs.append(("cmelt", psqs, n, ptag, 38950 + n * 13 + pi * 2 + 0, cur_l, tmp_dir))
                    pjobs.append(("cmelt", psqs, n, ptag, 38950 + n * 13 + pi * 2 + 1, cur_l, tmp_dir))
                p_cnt = len(polish_seeds[:2])
                total_polished += p_cnt
                with ProcessPoolExecutor(max_workers=min(args.workers, len(pjobs))) as ex:
                    for fut in as_completed([ex.submit(_polish_basin_worker, j) for j in pjobs]):
                        pr = fut.result()
                        if pr["ok"] and pr["l_out"] < best_l:
                            best_l = pr["l_out"]
                            best_sqs = pr["sqs"]
                            best_tag = pr["tag"]

            w = 0
            if best_sqs is not None and best_l < cur_l - 1e-11:
                jp = td_p / f"c38a_win_{n}.jsonl"
                write_jsonl_candidate(jp, n, best_sqs, f"c38a_hc_{best_tag}")
                res = store.ingest_jsonl(jp, workers=args.workers, require_float64_roundtrip=True)
                w = int(res.get("accepted", res.get("improved", 0)))
                inv = int(res.get("invalid", 0))
                total_wins += w
                total_invalid += inv
                if inv > 0:
                    print(f"ABORT: invalid={inv}!", flush=True)
                    return 2
                if w > 0:
                    cl_path = Path("/tmp/c38a_closure.jsonl")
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
                f"gov={best_gov:.4f} fq={ok_cnt}/{len(fjobs)} pol={p_cnt} best_dL={dl_s} [{best_tag}] "
                f"win={w} wins={total_wins} dt={time.time()-t_n:.1f}s score={cur_score:.10f}",
                flush=True,
            )

    print(
        f"CYCLE 38 [38A-STAGE2] DONE in {time.time()-t0:.1f}s | polished={total_polished} "
        f"wins={total_wins} invalid={total_invalid} delta={cur_score - start_score:+.6e} "
        f"score={cur_score:.10f} gap50={cur_score - TOP50_LIVE:+.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
