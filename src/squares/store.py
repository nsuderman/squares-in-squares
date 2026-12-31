"""Monotonic per-n best-solution store backed by exact official_metric verification."""
from __future__ import annotations

import csv
import json
import math
import multiprocessing
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from .verifier import (
    fast_float_side,
    parse_submission_csv_fast,
    verify_puzzle_rows,
    verify_puzzle_rows_dual_route,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE_DIR = PROJECT_ROOT / "solutions" / "best"
MAX_N = 1000


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _rows_to_squares(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: int(r["square_id"]))
    return [
        {
            "square_id": int(r["square_id"]),
            "x": str(r["x"]).strip(),
            "y": str(r["y"]).strip(),
            "angle": str(r["angle"]).strip(),
        }
        for r in ordered
    ]


def _squares_to_rows(n: int, squares: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "n": str(n),
            "square_id": str(sq["square_id"]),
            "x": str(sq["x"]).strip(),
            "y": str(sq["y"]).strip(),
            "angle": str(sq["angle"]).strip(),
        }
        for sq in squares
    ]


def grid_rows(n: int) -> list[dict[str, str]]:
    """Trivial axis-aligned grid packing of side ceil(sqrt(n))."""
    k = math.ceil(math.sqrt(n))
    rows: list[dict[str, str]] = []
    for i in range(n):
        r, c = divmod(i, k)
        rows.append(
            {
                "n": str(n),
                "square_id": str(i),
                "x": f"{c + 0.5}",
                "y": f"{r + 0.5}",
                "angle": "0",
            }
        )
    return rows


def _verify_worker(
    args: tuple[int, list[dict[str, str]], str, bool],
) -> tuple[int, bool, float, str | None, str, list[dict[str, str]], str]:
    n, rows, source, require_dual = args
    try:
        if require_dual:
            ok, sc, l_str, reason = verify_puzzle_rows_dual_route(n, rows)
        else:
            ok, sc, l_str, reason = verify_puzzle_rows(n, rows)
        return (n, ok, sc, l_str, reason, rows, source)
    except Exception as exc:  # noqa: BLE001
        return (n, False, math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0, None, f"worker error: {exc}", rows, source)


class BestStore:
    """Monotonic per-puzzle store enforcing exact official_metric verification."""

    def __init__(self, store_dir: Path = DEFAULT_STORE_DIR) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.store_dir / "manifest.json"
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict[str, Any]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"updated_at": _now_iso(), "count": 0, "total_score": 0.0, "puzzles": {}}

    def puzzle_path(self, n: int) -> Path:
        return self.store_dir / f"n_{n:04d}.json"

    def get_meta(self, n: int) -> dict[str, Any] | None:
        return self.manifest.get("puzzles", {}).get(str(n))

    def load_puzzle(self, n: int) -> dict[str, Any] | None:
        p = self.puzzle_path(n)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def _save_verified(self, n: int, l_str: str, score: float, source: str, rows: list[dict[str, str]]) -> bool:
        """Atomically store an already-verified candidate if it strictly improves on existing best."""
        key = str(n)
        puzzles_meta = self.manifest.setdefault("puzzles", {})
        cur = puzzles_meta.get(key)
        if cur is not None and Decimal(l_str) >= Decimal(cur["L_str"]):
            return False
        ts = _now_iso()
        record = {
            "n": n,
            "L_str": l_str,
            "score": score,
            "source": source,
            "updated_at": ts,
            "squares": _rows_to_squares(rows),
        }
        _atomic_write_json(self.puzzle_path(n), record)
        puzzles_meta[key] = {
            "L_str": l_str,
            "score": score,
            "source": source,
            "updated_at": ts,
        }
        return True

    def flush_manifest(self) -> dict[str, Any]:
        puzzles_meta = self.manifest.setdefault("puzzles", {})
        total = sum(float(v["score"]) for v in puzzles_meta.values())
        self.manifest["count"] = len(puzzles_meta)
        self.manifest["total_score"] = total
        self.manifest["updated_at"] = _now_iso()
        _atomic_write_json(self.manifest_path, self.manifest)
        return self.manifest

    def rebuild_manifest(self) -> dict[str, Any]:
        puzzles_meta: dict[str, Any] = {}
        for p in sorted(self.store_dir.glob("n_*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            n = int(rec["n"])
            puzzles_meta[str(n)] = {
                "L_str": rec["L_str"],
                "score": float(rec["score"]),
                "source": rec.get("source", "unknown"),
                "updated_at": rec.get("updated_at", ""),
            }
        self.manifest = {
            "updated_at": _now_iso(),
            "count": len(puzzles_meta),
            "total_score": sum(v["score"] for v in puzzles_meta.values()),
            "puzzles": puzzles_meta,
        }
        _atomic_write_json(self.manifest_path, self.manifest)
        return self.manifest

    def try_ingest_puzzle(
        self,
        n: int,
        rows: list[dict[str, str]],
        source: str,
        flush: bool = True,
        require_float64_roundtrip: bool = True,
    ) -> dict[str, Any]:
        """Verify one puzzle with official_metric.py and store iff strictly better."""
        if require_float64_roundtrip:
            ok, sc, l_str, reason = verify_puzzle_rows_dual_route(n, rows)
        else:
            ok, sc, l_str, reason = verify_puzzle_rows(n, rows)
        if not ok or l_str is None:
            return {"n": n, "accepted": False, "reason": f"invalid: {reason}", "L_str": None, "score": sc}

        cur = self.get_meta(n)
        old_l = cur["L_str"] if cur else None
        accepted = self._save_verified(n, l_str, sc, source, rows)
        if flush and accepted:
            self.flush_manifest()
        return {
            "n": n,
            "accepted": accepted,
            "reason": "improved" if (accepted and old_l is not None) else ("initial" if accepted else "not_better"),
            "old_L": old_l,
            "new_L": l_str,
            "score": sc,
        }

    def ingest_csv(
        self,
        csv_path: Path,
        source: str,
        workers: int = 24,
        prefilter_current: bool = True,
        prefilter_tol: float = 1e-9,
        require_float64_roundtrip: bool = False,
    ) -> dict[str, Any]:
        """Verify and monotonically merge all improving puzzles from a submission CSV."""
        puzzles = parse_submission_csv_fast(csv_path)
        candidates: list[tuple[int, list[dict[str, str]], str, bool]] = []
        skipped_prefilter = 0

        for n in sorted(puzzles.keys()):
            rows = puzzles[n]
            if prefilter_current:
                cur = self.get_meta(n)
                if cur is not None:
                    cur_l = float(cur["L_str"])
                    est_l = fast_float_side(rows)
                    if est_l > cur_l + prefilter_tol:
                        skipped_prefilter += 1
                        continue
            candidates.append((n, rows, source, require_float64_roundtrip))

        if not candidates:
            return {
                "source": source,
                "csv_path": str(csv_path),
                "total_in_csv": len(puzzles),
                "skipped_prefilter": skipped_prefilter,
                "verified": 0,
                "accepted": 0,
                "invalid": 0,
                "not_better": 0,
                "total_score": self.manifest.get("total_score", 0.0),
                "delta_score": 0.0,
            }

        if workers <= 1 or len(candidates) < 4:
            results = [_verify_worker(c) for c in candidates]
        else:
            with multiprocessing.Pool(processes=min(workers, len(candidates))) as pool:
                results = pool.map(_verify_worker, candidates, chunksize=max(1, len(candidates) // (workers * 4)))

        accepted = 0
        invalid = 0
        not_better = 0
        delta_score = 0.0
        invalid_examples: list[str] = []

        for n, ok, sc, l_str, reason, rows, src in results:
            if not ok or l_str is None:
                invalid += 1
                if len(invalid_examples) < 10:
                    invalid_examples.append(f"n={n}: {reason}")
                continue
            cur = self.get_meta(n)
            old_sc = float(cur["score"]) if cur is not None else (math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0)
            if self._save_verified(n, l_str, sc, src, rows):
                accepted += 1
                delta_score += sc - old_sc
            else:
                not_better += 1

        manifest = self.flush_manifest()
        return {
            "source": source,
            "csv_path": str(csv_path),
            "total_in_csv": len(puzzles),
            "skipped_prefilter": skipped_prefilter,
            "verified": len(candidates),
            "accepted": accepted,
            "invalid": invalid,
            "not_better": not_better,
            "invalid_examples": invalid_examples,
            "total_score": manifest["total_score"],
            "delta_score": delta_score,
        }

    def ingest_jsonl(
        self,
        jsonl_path: Path,
        default_source: str = "rust_solver",
        workers: int = 16,
        prefilter_current: bool = True,
        prefilter_tol: float = 1e-12,
        require_float64_roundtrip: bool = True,
    ) -> dict[str, Any]:
        """Verify and monotonically merge candidate records from a solver JSONL file."""
        best_per_n: dict[int, tuple[float, list[dict[str, str]], str]] = {}
        total_lines = 0
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_lines += 1
                rec = json.loads(line)
                n = int(rec["n"])
                src = str(rec.get("source", default_source))
                squares = rec["squares"]
                rows = _squares_to_rows(n, squares)
                est = float(rec.get("L_est", fast_float_side(rows)))
                prev = best_per_n.get(n)
                if prev is None or est < prev[0]:
                    best_per_n[n] = (est, rows, src)

        candidates: list[tuple[int, list[dict[str, str]], str, bool]] = []
        skipped_prefilter = 0
        for n in sorted(best_per_n.keys()):
            est, rows, src = best_per_n[n]
            if prefilter_current:
                cur = self.get_meta(n)
                if cur is not None and est > float(cur["L_str"]) + prefilter_tol:
                    skipped_prefilter += 1
                    continue
            candidates.append((n, rows, src, require_float64_roundtrip))

        if not candidates:
            return {
                "jsonl_path": str(jsonl_path),
                "total_lines": total_lines,
                "unique_ns": len(best_per_n),
                "skipped_prefilter": skipped_prefilter,
                "verified": 0,
                "accepted": 0,
                "invalid": 0,
                "not_better": 0,
                "delta_score": 0.0,
                "improvements": [],
                "total_score": self.manifest.get("total_score", 0.0),
            }

        if workers <= 1 or len(candidates) < 4:
            results = [_verify_worker(c) for c in candidates]
        else:
            with multiprocessing.Pool(processes=min(workers, len(candidates))) as pool:
                results = pool.map(_verify_worker, candidates, chunksize=1)

        accepted = 0
        invalid = 0
        not_better = 0
        delta_score = 0.0
        improvements: list[dict[str, Any]] = []
        invalid_examples: list[str] = []

        for n, ok, sc, l_str, reason, rows, src in results:
            if not ok or l_str is None:
                invalid += 1
                if len(invalid_examples) < 10:
                    invalid_examples.append(f"n={n}: {reason}")
                continue
            cur = self.get_meta(n)
            old_l = cur["L_str"] if cur else None
            old_sc = float(cur["score"]) if cur is not None else (math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0)
            if self._save_verified(n, l_str, sc, src, rows):
                accepted += 1
                d = sc - old_sc
                delta_score += d
                improvements.append(
                    {
                        "n": n,
                        "old_L": old_l,
                        "new_L": l_str,
                        "delta_L": float(Decimal(l_str) - Decimal(old_l)) if old_l else None,
                        "delta_score": d,
                        "source": src,
                    }
                )
            else:
                not_better += 1

        manifest = self.flush_manifest()
        return {
            "jsonl_path": str(jsonl_path),
            "total_lines": total_lines,
            "unique_ns": len(best_per_n),
            "skipped_prefilter": skipped_prefilter,
            "verified": len(candidates),
            "accepted": accepted,
            "invalid": invalid,
            "not_better": not_better,
            "invalid_examples": invalid_examples,
            "delta_score": delta_score,
            "improvements": improvements,
            "total_score": manifest["total_score"],
        }

    def export_submission(self, out_csv: Path, max_n: int = MAX_N) -> dict[str, Any]:
        """Export exact Kaggle submission CSV preserving stored decimal strings."""
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
        row_id = 0
        missing_ns: list[int] = []
        total_score = 0.0

        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "n", "square_id", "x", "y", "angle"])
            for n in range(1, max_n + 1):
                rec = self.load_puzzle(n)
                if rec is None:
                    missing_ns.append(n)
                    rows = grid_rows(n)
                    total_score += math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0
                    for r in rows:
                        writer.writerow([row_id, n, r["square_id"], r["x"], r["y"], r["angle"]])
                        row_id += 1
                else:
                    total_score += float(rec["score"])
                    squares = sorted(rec["squares"], key=lambda s: int(s["square_id"]))
                    for sq in squares:
                        writer.writerow([row_id, n, sq["square_id"], sq["x"], sq["y"], sq["angle"]])
                        row_id += 1

        os.replace(tmp, out_csv)
        return {
            "out_csv": str(out_csv),
            "rows": row_id,
            "missing_ns": missing_ns,
            "total_score": total_score,
        }

    def summary(self) -> dict[str, Any]:
        puzzles = self.manifest.get("puzzles", {})
        by_source: dict[str, int] = {}
        for v in puzzles.values():
            s = v.get("source", "unknown")
            by_source[s] = by_source.get(s, 0) + 1
        return {
            "count": len(puzzles),
            "total_score": sum(float(v["score"]) for v in puzzles.values()),
            "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1])),
        }
