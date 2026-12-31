#!/usr/bin/env python3
"""Cycle 24 Step 1: Mine proven (Before -> After) corner & local geometric patches from historical CSVs vs solutions/best."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent.parent

PRIORITY_NS = {970, 901, 637, 640, 741, 643, 796, 753, 655, 604, 856, 303, 962, 730, 785, 332}


def discover_before_csvs() -> list[Path]:
    csvs: list[Path] = []
    for sub in ("public_cache/submissions", "public_cache/submissions_sync"):
        d = ROOT / sub
        if d.exists():
            csvs.extend(sorted(d.glob("*.csv")))
    return sorted(csvs, key=lambda p: p.name)


def load_last_synced_ns() -> set[int]:
    p = ROOT / "scratch/last_synced_ns.json"
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text())
        if isinstance(data, list):
            return {int(x) for x in data}
        if isinstance(data, dict):
            return {int(x) for x in data.get("ns", data.get("synced_ns", []))}
    except Exception:
        return set()
    return set()


def norm_box(q: np.ndarray) -> tuple[np.ndarray, float]:
    z = q.astype(np.float64).copy()
    c, s = np.cos(z[:, 2]), np.sin(z[:, 2])
    h = 0.5 * (np.abs(c) + np.abs(s))
    lo_x, hi_x = (z[:, 0] - h).min(), (z[:, 0] + h).max()
    lo_y, hi_y = (z[:, 1] - h).min(), (z[:, 1] + h).max()
    z[:, 0] -= 0.5 * (lo_x + hi_x)
    z[:, 1] -= 0.5 * (lo_y + hi_y)
    L = float(max(hi_x - lo_x, hi_y - lo_y))
    z[:, 2] = (z[:, 2] + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0
    return z, L


def oriented(q: np.ndarray, sym: int) -> np.ndarray:
    z = q.copy()
    if sym & 1:
        z[:, [0, 1]] = z[:, [1, 0]]
        z[:, 2] = -z[:, 2]
    if sym & 2:
        z[:, 0] = -z[:, 0]
        z[:, 2] = -z[:, 2]
    if sym & 4:
        z[:, 1] = -z[:, 1]
        z[:, 2] = -z[:, 2]
    return z


def best_align(qb: np.ndarray, qa: np.ndarray) -> tuple[float, int, np.ndarray]:
    best_d = 1e99
    best_sym = 0
    best_z = qa
    for sym in range(8):
        z = oriented(qa, sym)
        D = cdist(qb[:, :2], z[:, :2])
        _, c = linear_sum_assignment(D)
        d = float(D[np.arange(len(qb)), c].mean())
        if d < best_d:
            best_d = d
            best_sym = sym
            best_z = z[c]
    return best_d, best_sym, best_z


def main() -> int:
    man = json.loads((ROOT / "solutions/best/manifest.json").read_text())["puzzles"]
    best_L = {int(k): float(v["L_str"]) for k, v in man.items()}

    # Load all candidate (n, qb, qa, Lb, La) transitions
    trans_by_key: dict[tuple[int, float], tuple[int, float, float, float, np.ndarray, np.ndarray]] = {}
    after_cache: dict[int, tuple[np.ndarray, float]] = {}

    def get_after(n: int) -> tuple[np.ndarray, float]:
        if n not in after_cache:
            d = json.loads((ROOT / "solutions/best" / f"n_{n:04d}.json").read_text())
            q = np.array([[float(s["x"]), float(s["y"]), float(s["angle"])] for s in d["squares"]], dtype=np.float64)
            after_cache[n] = norm_box(q)
        return after_cache[n]

    for cp in discover_before_csvs():
        if not cp.exists():
            continue
        try:
            df = pd.read_csv(cp)
        except Exception as exc:
            print(f"[skip] failed {cp.name}: {exc}")
            continue
        if not {"n", "x", "y", "angle"}.issubset(df.columns):
            print(f"[skip] missing cols {cp.name}")
            continue
        ns = df["n"].to_numpy()
        vals = df[["x", "y", "angle"]].to_numpy(dtype=np.float64)
        starts = np.r_[0, np.flatnonzero(np.diff(ns)) + 1]
        ends = np.r_[starts[1:], len(ns)]
        hits = 0
        for s, e in zip(starts, ends):
            n = int(ns[s])
            if n < 40 or (e - s) != n:
                continue
            qb, Lb = norm_box(vals[s:e])
            if not math.isfinite(Lb):
                continue
            dl = Lb - best_L[n]
            if dl < 0.00035:
                continue
            key = (n, round(Lb, 4))
            if key in trans_by_key:
                continue
            qa, La = get_after(n)
            trans_by_key[key] = (n, dl, Lb, La, qb, qa)
            hits += 1
        print(f"Scanned {cp.name}: +{hits} transitions (dL >= 0.00035)")

    # Sort so sharp real-regime breakthroughs (0.00035 <= dL <= 0.04, especially priority/newly synced ns) come first
    last_synced = load_last_synced_ns()
    all_trans = list(trans_by_key.values())
    all_trans.sort(
        key=lambda t: (
            0 if (0.00035 <= t[1] <= 0.04) else 1,
            0 if (t[0] in PRIORITY_NS or t[0] in last_synced) else 1,
            -t[1],
        )
    )
    chosen = all_trans[:160]
    print(
        f"Total unique transitions={len(all_trans)}, mining top {len(chosen)} "
        f"(last_synced={len(last_synced)})"
    )

    patches: list[dict] = []
    n_corner = 0
    n_local = 0
    n_rejected = 0

    def is_active_tilted(idxs: np.ndarray, qb: np.ndarray, z: np.ndarray, dt: np.ndarray, mv: np.ndarray) -> float | None:
        cnt = len(idxs)
        if cnt == 0:
            return None
        ba = qb[idxs, 2]
        aa = z[idxs, 2]
        n_tilt_b = int((np.abs(ba) > 0.05).sum())
        n_tilt_a = int((np.abs(aa) > 0.05).sum())
        if max(n_tilt_b, n_tilt_a) < 2:
            return None
        if max(n_tilt_b, n_tilt_a) / cnt < 0.12:
            return None
        max_dt = float(dt[idxs].max())
        sum_dt = float(dt[idxs].sum())
        if max_dt < 0.08 and sum_dt < 0.25 and n_tilt_a == n_tilt_b:
            return None
        sum_mv = float(mv[idxs].sum())
        return float(sum_dt + 0.25 * sum_mv)

    for idx, (n, dl, Lb, La, qb, qa) in enumerate(chosen, 1):
        mean_d, _sym, z = best_align(qb, qa)
        dt = np.abs(np.sin(2.0 * (qb[:, 2] - z[:, 2]))) * 0.5
        mv = np.linalg.norm(qb[:, :2] - z[:, :2], axis=1)
        chg = dt + 0.1 * mv

        # 1. Corner patches (exact uzmayounas Cell 11) + strict active-tilted filter
        for rot in (0, 2, 4, 6):
            u = oriented(qb, rot).copy()
            w = oriented(z, rot).copy()
            u[:, :2] += 0.5 * Lb
            w[:, :2] += 0.5 * La
            for r in (5.0, 7.5, 10.5):
                if r > Lb:
                    continue
                m = np.max(u[:, :2], axis=1) < r
                cnt = int(m.sum())
                if cnt < 6 or cnt > 110:
                    continue
                idxs = np.flatnonzero(m)
                activity = is_active_tilted(idxs, qb, z, dt, mv)
                if activity is None:
                    n_rejected += 1
                    continue
                idxs = idxs[np.argsort(-chg[idxs])]
                tiles = [
                    [float(u[i, 0]), float(u[i, 1]), float(u[i, 2]),
                     float(w[i, 0]), float(w[i, 1]), float(w[i, 2])]
                    for i in idxs
                ]
                patches.append({
                    "donor_n": int(n),
                    "kind": "corner",
                    "gain": float(dl),
                    "r": float(r),
                    "activity": activity,
                    "tiles": tiles,
                })
                n_corner += 1

        # 2. Local neighborhood patches (up to 8 anchor centers) + strict active-tilted filter
        centers: list[int] = []
        order = np.argsort(-(dt + 0.15 * mv))
        for j in order:
            if len(centers) >= 8:
                break
            if dt[j] < 0.02 and mv[j] < 0.08:
                break
            if any(float(np.linalg.norm(qb[j, :2] - qb[k, :2])) < 2.4 for k in centers):
                continue
            centers.append(int(j))
            for r in (2.6, 4.4, 6.2):
                dists = np.linalg.norm(qb[:, :2] - qb[j, :2], axis=1)
                m = dists < r
                cnt = int(m.sum())
                if cnt < 5 or cnt > 90:
                    continue
                idxs = [int(i) for i in np.flatnonzero(m) if int(i) != int(j)]
                idxs.sort(key=lambda i: -float(chg[i]))
                idxs = [int(j)] + idxs
                idxs_arr = np.asarray(idxs, dtype=np.int64)
                activity = is_active_tilted(idxs_arr, qb, z, dt, mv)
                if activity is None:
                    n_rejected += 1
                    continue
                cx, cy = float(qb[j, 0]), float(qb[j, 1])
                tiles = [
                    [float(qb[i, 0] - cx), float(qb[i, 1] - cy), float(qb[i, 2]),
                     float(z[i, 0] - cx), float(z[i, 1] - cy), float(z[i, 2])]
                    for i in idxs
                ]
                patches.append({
                    "donor_n": int(n),
                    "kind": "local",
                    "gain": float(dl),
                    "r": float(r),
                    "activity": activity,
                    "tiles": tiles,
                })
                n_local += 1

    # Balanced library cap (3,000 patches): interleave (donor_n, kind) buckets sorted by gain*(0.25+min(act,4))
    CAP = 3000
    if len(patches) > CAP:
        by_bucket: dict[tuple[int, str], list[dict]] = {}
        for p in patches:
            by_bucket.setdefault((p["donor_n"], p["kind"]), []).append(p)
        for lst in by_bucket.values():
            lst.sort(key=lambda p: -(p["gain"] * (0.25 + min(p["activity"], 4.0))))

        def bucket_score(key: tuple[int, str]) -> float:
            top = by_bucket[key][0]
            return top["gain"] * (0.25 + min(top["activity"], 4.0))

        corner_keys = sorted([k for k in by_bucket if k[1] == "corner"], key=lambda k: -bucket_score(k))
        local_keys = sorted([k for k in by_bucket if k[1] == "local"], key=lambda k: -bucket_score(k))
        # Interleave corner and local keys so both families get balanced coverage
        ordered_keys: list[tuple[int, str]] = []
        for i in range(max(len(corner_keys), len(local_keys))):
            if i < len(corner_keys):
                ordered_keys.append(corner_keys[i])
            if i < len(local_keys):
                ordered_keys.append(local_keys[i])

        kept: list[dict] = []
        round_i = 0
        while len(kept) < CAP:
            added = 0
            for key in ordered_keys:
                lst = by_bucket[key]
                if round_i < len(lst):
                    kept.append(lst[round_i])
                    added += 1
                    if len(kept) >= CAP:
                        break
            if added == 0:
                break
            round_i += 1
        patches = kept

    out_path = ROOT / "scratch/patch_library.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(patches), encoding="utf-8")
    donors_used = len({p["donor_n"] for p in patches})
    fc = sum(1 for p in patches if p["kind"] == "corner")
    fl = sum(1 for p in patches if p["kind"] == "local")
    acts = [p["activity"] for p in patches]
    print(
        f"SAVED {len(patches)} active-tilted patches (rejected_upright={n_rejected}; "
        f"raw corner={n_corner}, local={n_local}; kept corner={fc}, local={fl}; "
        f"act min/med/max={min(acts):.2f}/{float(np.median(acts)):.2f}/{max(acts):.2f}) "
        f"from {donors_used} unique donors -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
