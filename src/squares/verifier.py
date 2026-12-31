"""Exact verifier wrapping verbatim reference/official_metric.py."""
from __future__ import annotations

import csv
import importlib.util
import math
import multiprocessing
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_METRIC_PATH = PROJECT_ROOT / "reference" / "official_metric.py"

_METRIC_MODULE: Any = None


def load_official_metric() -> Any:
    """Load reference/official_metric.py verbatim without modifying it."""
    global _METRIC_MODULE
    if _METRIC_MODULE is not None:
        return _METRIC_MODULE
    spec = importlib.util.spec_from_file_location("official_metric", OFFICIAL_METRIC_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load official metric from {OFFICIAL_METRIC_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _METRIC_MODULE = mod
    return mod


def fast_float_side(rows: list[dict[str, str]]) -> float:
    """Fast O(n) float64 bounding side estimate for pre-filtering candidates."""
    min_x = float("inf")
    max_x = float("-inf")
    min_y = float("inf")
    max_y = float("-inf")
    for row in rows:
        cx = float(row["x"])
        cy = float(row["y"])
        ang = float(row["angle"])
        r = 0.5 * (abs(math.cos(ang)) + abs(math.sin(ang)))
        if cx - r < min_x:
            min_x = cx - r
        if cx + r > max_x:
            max_x = cx + r
        if cy - r < min_y:
            min_y = cy - r
        if cy + r > max_y:
            max_y = cy + r
    if not math.isfinite(min_x):
        return float("inf")
    return max(max_x - min_x, max_y - min_y)


def verify_puzzle_rows(n: int, rows: list[dict[str, str]]) -> tuple[bool, float, str | None, str]:
    """Run exact official_metric.evaluate_single_puzzle on one puzzle.

    Returns (feasible, score, L_50dec_str_or_None, reason).
    """
    mod = load_official_metric()
    _, puzzle_score, l_str, reason = mod.evaluate_single_puzzle(n, rows)
    return (l_str is not None, float(puzzle_score), l_str, reason)


def verify_puzzle_rows_dual_route(
    n: int,
    rows: list[dict[str, str]],
) -> tuple[bool, float, str | None, str]:
    """Verify both exact decimal strings AND float64 repr() round-trip strings.

    Guards against Kaggle's float64 round-trip trap where exact decimals pass
    but float64-rounded values overlap under mpmath.iv certification.
    """
    mod = load_official_metric()
    _, exact_score, exact_l_str, exact_reason = mod.evaluate_single_puzzle(n, rows)
    if exact_l_str is None:
        return (False, float(exact_score), None, f"exact route failed: {exact_reason}")

    rows_f64: list[dict[str, str]] = []
    for r in rows:
        try:
            x_rt = repr(float(r["x"]))
            y_rt = repr(float(r["y"]))
            a_rt = repr(float(r["angle"]))
        except Exception as exc:  # noqa: BLE001
            return (False, float(exact_score), None, f"float64 round-trip parse failed: {exc}")
        rows_f64.append(
            {
                "n": r["n"],
                "square_id": r["square_id"],
                "x": x_rt,
                "y": y_rt,
                "angle": a_rt,
            }
        )

    _, _, f64_l_str, f64_reason = mod.evaluate_single_puzzle(n, rows_f64)
    if f64_l_str is None:
        return (False, float(exact_score), None, f"float64 round-trip failed: {f64_reason}")

    return (True, float(exact_score), exact_l_str, "ok_dual")


def verify_puzzle_coords(
    n: int,
    xs: list[str],
    ys: list[str],
    angles: list[str],
) -> tuple[bool, float, str | None, str]:
    """Verify a puzzle from parallel lists of decimal strings."""
    if not (len(xs) == n and len(ys) == n and len(angles) == n):
        return (False, math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0, None, "length mismatch")
    rows = [
        {"n": str(n), "square_id": str(i), "x": xs[i], "y": ys[i], "angle": angles[i]}
        for i in range(n)
    ]
    return verify_puzzle_rows(n, rows)


def parse_submission_csv_fast(csv_path: Path) -> dict[int, list[dict[str, str]]]:
    """Parse a submission CSV quickly using csv.reader."""
    puzzles: dict[int, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV: {csv_path}")
        col_idx = {name.strip(): i for i, name in enumerate(header)}
        required = ("n", "square_id", "x", "y", "angle")
        missing = [c for c in required if c not in col_idx]
        if missing:
            raise ValueError(f"Missing columns {missing} in {csv_path}")
        i_n = col_idx["n"]
        i_sid = col_idx["square_id"]
        i_x = col_idx["x"]
        i_y = col_idx["y"]
        i_a = col_idx["angle"]
        for row in reader:
            if not row:
                continue
            n = int(row[i_n])
            puzzles[n].append(
                {
                    "n": row[i_n],
                    "square_id": row[i_sid],
                    "x": row[i_x].strip(),
                    "y": row[i_y].strip(),
                    "angle": row[i_a].strip(),
                }
            )
    return dict(puzzles)


def _worker_eval(args: tuple[int, list[dict[str, str]]]) -> tuple[int, bool, float, str | None, str]:
    n, rows = args
    try:
        ok, sc, l_str, reason = verify_puzzle_rows(n, rows)
        return (n, ok, sc, l_str, reason)
    except Exception as exc:  # noqa: BLE001
        return (n, False, math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0, None, f"worker error: {exc}")


def verify_csv(
    csv_path: Path,
    workers: int = 24,
    ns: set[int] | None = None,
) -> dict[str, Any]:
    """Verify puzzles in a submission CSV in parallel using official_metric.py."""
    puzzles = parse_submission_csv_fast(csv_path)
    target_ns = sorted(ns) if ns is not None else sorted(puzzles.keys())
    work = [(n, puzzles[n]) for n in target_ns if n in puzzles]

    if workers <= 1 or len(work) < 4:
        results = [_worker_eval(w) for w in work]
    else:
        with multiprocessing.Pool(processes=min(workers, len(work))) as pool:
            results = pool.map(_worker_eval, work, chunksize=max(1, len(work) // (workers * 4)))

    by_n: dict[int, dict[str, Any]] = {}
    feasible_count = 0
    infeasible_count = 0
    total_score = 0.0
    for n, ok, sc, l_str, reason in results:
        by_n[n] = {"n": n, "feasible": ok, "score": sc, "L_str": l_str, "reason": reason}
        total_score += sc
        if ok:
            feasible_count += 1
        else:
            infeasible_count += 1

    # Penalize missing puzzles if evaluating full range or explicit ns
    missing_ns = [n for n in target_ns if n not in puzzles]
    for n in missing_ns:
        sc = math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0
        by_n[n] = {"n": n, "feasible": False, "score": sc, "L_str": None, "reason": "missing"}
        total_score += sc
        infeasible_count += 1

    return {
        "csv_path": str(csv_path),
        "total_puzzles": len(target_ns),
        "feasible": feasible_count,
        "infeasible": infeasible_count,
        "missing": len(missing_ns),
        "total_score": total_score,
        "results": by_n,
    }
