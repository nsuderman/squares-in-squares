from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

from squares.store import BestStore, grid_rows
from squares.verifier import verify_puzzle_coords, verify_puzzle_rows, verify_puzzle_rows_dual_route


def test_dual_route_verification() -> None:
    # Exact strings are separated (1.3 - 0.3 == 1.0 exact, plus +1e-20),
    # whereas IEEE-754 float64 gives float("1.3") - float("0.3") < 1.0 (overlapping!).
    borderline = [
        {"n": "2", "square_id": "0", "x": "0.3", "y": "0.5", "angle": "0"},
        {"n": "2", "square_id": "1", "x": "1.30000000000000000001", "y": "0.5", "angle": "0"},
    ]
    ok_exact, _, _, _ = verify_puzzle_rows(2, borderline)
    ok_dual, _, l_dual, reason = verify_puzzle_rows_dual_route(2, borderline)
    assert ok_exact is True
    assert ok_dual is False
    assert l_dual is None
    assert "float64 round-trip" in reason

    # Safe margin passes both routes
    safe = [
        {"n": "2", "square_id": "0", "x": "0.3", "y": "0.5", "angle": "0"},
        {"n": "2", "square_id": "1", "x": "1.3000000000002", "y": "0.5", "angle": "0"},
    ]
    ok_dual2, _, l_dual2, reason2 = verify_puzzle_rows_dual_route(2, safe)
    assert ok_dual2 is True, reason2
    assert l_dual2 is not None


def test_known_exact_packings() -> None:
    # n=1: L=1, score=0.0
    ok, sc, l_str, reason = verify_puzzle_coords(1, ["0.5"], ["0.5"], ["0"])
    assert ok, reason
    assert l_str is not None and Decimal(l_str) == Decimal("1")
    assert sc == 0.0

    # n=2: side-by-side L=2, score=sqrt(2)-1
    ok, sc, l_str, reason = verify_puzzle_coords(2, ["0.5", "1.5"], ["0.5", "0.5"], ["0", "0"])
    assert ok, reason
    assert l_str is not None and Decimal(l_str) == Decimal("2")
    assert abs(sc - (math.sqrt(2.0) - 1.0)) < 1e-12

    # n=4: 2x2 grid L=2, score=0.0
    ok, sc, l_str, reason = verify_puzzle_rows(4, grid_rows(4))
    assert ok, reason
    assert l_str is not None and Decimal(l_str) == Decimal("2")
    assert sc == 0.0


def test_overlapping_rejected() -> None:
    ok, _, l_str, reason = verify_puzzle_coords(2, ["0.5", "1.2"], ["0.5", "0.5"], ["0", "0"])
    assert not ok
    assert l_str is None
    assert "overlap" in reason.lower()


def test_monotonic_store(tmp_path: Path) -> None:
    store = BestStore(tmp_path / "best")

    # Initial grid for n=2 (L=2.0)
    r1 = store.try_ingest_puzzle(2, grid_rows(2), source="grid")
    assert r1["accepted"] is True
    assert r1["reason"] == "initial"

    # Regression rejected (L=3.0)
    worse = [
        {"n": "2", "square_id": "0", "x": "0.5", "y": "0.5", "angle": "0"},
        {"n": "2", "square_id": "1", "x": "2.5", "y": "0.5", "angle": "0"},
    ]
    r2 = store.try_ingest_puzzle(2, worse, source="worse")
    assert r2["accepted"] is False
    assert r2["reason"] == "not_better"

    # Overlapping rejected
    bad = [
        {"n": "2", "square_id": "0", "x": "0.5", "y": "0.5", "angle": "0"},
        {"n": "2", "square_id": "1", "x": "0.6", "y": "0.5", "angle": "0"},
    ]
    r3 = store.try_ingest_puzzle(2, bad, source="bad")
    assert r3["accepted"] is False
    assert "invalid" in r3["reason"]

    # Strict improvement accepted for n=5 (known diamond packing beats grid L=3.0)
    r4 = store.try_ingest_puzzle(5, grid_rows(5), source="grid")
    assert r4["accepted"] is True
    s = 1.0 / math.sqrt(2.0)
    L5 = 2.0 + s + 1e-9
    c = 0.5 * L5
    better_n5 = [
        {"n": "5", "square_id": "0", "x": "0.5", "y": "0.5", "angle": "0"},
        {"n": "5", "square_id": "1", "x": f"{L5 - 0.5:.15f}", "y": "0.5", "angle": "0"},
        {"n": "5", "square_id": "2", "x": "0.5", "y": f"{L5 - 0.5:.15f}", "angle": "0"},
        {"n": "5", "square_id": "3", "x": f"{L5 - 0.5:.15f}", "y": f"{L5 - 0.5:.15f}", "angle": "0"},
        {"n": "5", "square_id": "4", "x": f"{c:.15f}", "y": f"{c:.15f}", "angle": f"{math.pi/4:.15f}"},
    ]
    r5 = store.try_ingest_puzzle(5, better_n5, source="diamond")
    assert r5["accepted"] is True, r5
    assert r5["reason"] == "improved"
    assert Decimal(r5["new_L"]) < Decimal("2.71")

    # Export subset submission
    out_csv = tmp_path / "sub.csv"
    info = store.export_submission(out_csv, max_n=5)
    assert info["rows"] == 15
    assert out_csv.exists()
