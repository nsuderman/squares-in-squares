#!/usr/bin/env python3
"""Seed solutions/best/ monotonically from downloaded public submissions and write AUDIT.md."""
from __future__ import annotations

import csv
import json
import math
import time
from decimal import Decimal
from pathlib import Path

from squares.store import BestStore, DEFAULT_STORE_DIR, PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "public_cache"
SUB_DIR = CACHE_DIR / "submissions"
SCRATCH_DIR = PROJECT_ROOT / "scratch"


def main() -> int:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)

    # Order from broadest/newest best to secondary merges so prefilter skips redundant mpmath calls
    sources = [
        ("goodpjw2008/hopper-records", SUB_DIR / "goodpjw2008__squares-in-squares-hopper-records-lb-22-04384.csv"),
        ("leoprovorov/room-for-one-more", SUB_DIR / "leoprovorov__room-for-one-more-lb-22-04384.csv"),
        ("proamari/anatomy-of-best", SUB_DIR / "proamari__anatomy-of-the-best-packings-lb-22-04385.csv"),
        ("jonathan1506/fault-dp-fq-stretch", SUB_DIR / "jonathan1506__155-top-4-1-22-04389-fault-dp-fq-stretch.csv"),
        ("jinusun/bank-merge-hopper", SUB_DIR / "jinusun__bank-merge-hopper.csv"),
    ]

    ingest_reports = []
    for label, path in sources:
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        t0 = time.time()
        rep = store.ingest_csv(path, source=label, workers=24, prefilter_current=True, prefilter_tol=1e-9)
        dt = time.time() - t0
        print(
            f"[{dt:5.1f}s] {label}: verified={rep['verified']} skipped={rep['skipped_prefilter']} "
            f"accepted={rep['accepted']} invalid={rep['invalid']} total={rep['total_score']:.10f} "
            f"delta={rep['delta_score']:.3e}"
        )
        if rep.get("invalid_examples"):
            for ex in rep["invalid_examples"][:3]:
                print(f"    invalid: {ex}")
        ingest_reports.append((label, rep))

    summary = store.summary()
    print(f"\nStore summary: count={summary['count']} total_score={summary['total_score']:.10f}")
    print("By source:", summary["by_source"])

    # Load leaderboard & per-puzzle best.json
    lb = json.loads((CACHE_DIR / "leaderboard.json").read_text(encoding="utf-8"))
    lb_subs = lb.get("submissions", [])
    lb_top1 = float(lb_subs[0]["score"]) if lb_subs else float("nan")
    lb_top10 = float(lb_subs[9]["score"]) if len(lb_subs) >= 10 else float("nan")
    lb_top50 = float(lb_subs[49]["score"]) if len(lb_subs) >= 50 else float("nan")
    lb_top100 = float(lb_subs[99]["score"]) if len(lb_subs) >= 100 else float("nan")
    lb_top150 = float(lb_subs[149]["score"]) if len(lb_subs) >= 150 else float("nan")
    lb_top200 = float(lb_subs[199]["score"]) if len(lb_subs) >= 200 else float("nan")

    best_json = json.loads((CACHE_DIR / "jonathan1506/joegun-squares-packings/best.json").read_text(encoding="utf-8"))
    assert len(best_json) == 1000, f"Expected 1000 entries in best.json, got {len(best_json)}"
    per_puzzle_best = {n: float(best_json[n - 1]) for n in range(1, 1001)}
    per_puzzle_best_score = sum(per_puzzle_best[n] / math.sqrt(n) - 1.0 for n in range(1, 1001))

    # Build gap table
    puzzles_meta = store.manifest["puzzles"]
    grid_total = sum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0 for n in range(1, 1001))

    rows = []
    for n in range(1, 1001):
        meta = puzzles_meta[str(n)]
        l_ours = float(meta["L_str"])
        l_board = per_puzzle_best[n]
        sc_ours = float(meta["score"])
        sc_board = l_board / math.sqrt(n) - 1.0
        gap_l = l_ours - l_board
        gap_sc = gap_l / math.sqrt(n)
        k = math.isqrt(n)
        rem = n - k * k
        # Step to n+1
        l_next = float(puzzles_meta[str(n + 1)]["L_str"]) if n < 1000 else float("nan")
        step_next = l_next - l_ours if n < 1000 else float("nan")
        rows.append(
            {
                "n": n,
                "k": k,
                "rem": rem,
                "L_ours": l_ours,
                "L_board": l_board,
                "gap_L": gap_l,
                "score_ours": sc_ours,
                "score_board": sc_board,
                "gap_score": gap_sc,
                "step_to_next": step_next,
                "frac_L": l_ours - math.floor(l_ours),
                "source": meta["source"],
            }
        )

    gap_csv = SCRATCH_DIR / "gap_table.csv"
    with gap_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregations
    total_gap_pos = sum(r["gap_score"] for r in rows if r["gap_score"] > 1e-12)
    ahead_of_board = [r for r in rows if r["gap_score"] < -1e-9]
    behind_board = [r for r in rows if r["gap_score"] > 1e-9]
    monotonic_violations = [r for r in rows if r["n"] < 1000 and r["step_to_next"] < -1e-12]
    tight_next = sorted([r for r in rows if r["n"] < 1000 and r["gap_score"] > 1e-7], key=lambda r: r["step_to_next"])[:20]

    bands = [(1, 50), (51, 100), (101, 250), (251, 500), (501, 750), (751, 1000)]
    band_lines = []
    for lo, hi in bands:
        sub = [r for r in rows if lo <= r["n"] <= hi]
        g = sum(r["gap_score"] for r in sub if r["gap_score"] > 0)
        cnt = sum(1 for r in sub if r["gap_score"] > 1e-9)
        band_lines.append(f"| {lo}–{hi} | {len(sub)} | {cnt} | {g:.6f} | {100.0 * g / max(total_gap_pos, 1e-12):.1f}% |")

    # Remainder class breakdown
    def rem_class(r):
        n = r["n"]
        k = r["k"]
        if k * k == n:
            return "k^2 (exact)"
        if r["rem"] == 1:
            return "k^2 + 1"
        if r["rem"] == 2:
            return "k^2 + 2"
        if r["rem"] <= 5:
            return "k^2 + 3..5"
        if n >= (k + 1) * (k + 1) - 3:
            return "(k+1)^2 - 1..3"
        if r["rem"] <= k:
            return "k^2 + 6..k"
        return "k^2 + k+1..mid"

    classes = {}
    for r in rows:
        c = rem_class(r)
        classes.setdefault(c, []).append(r)
    class_lines = []
    for c, sub in sorted(classes.items(), key=lambda kv: -sum(x["gap_score"] for x in kv[1] if x["gap_score"] > 0)):
        g = sum(x["gap_score"] for x in sub if x["gap_score"] > 0)
        cnt = sum(1 for x in sub if x["gap_score"] > 1e-9)
        class_lines.append(f"| `{c}` | {len(sub)} | {cnt} | {g:.6f} | {100.0 * g / max(total_gap_pos, 1e-12):.1f}% |")

    top50 = sorted(rows, key=lambda r: -r["gap_score"])[:50]
    top_lines = []
    for r in top50:
        sn = f"{r['step_to_next']:.6f}" if r["n"] < 1000 else "—"
        top_lines.append(
            f"| {r['n']} | {r['k']}²+{r['rem']} | {r['L_ours']:.8f} | {r['L_board']:.8f} | "
            f"{r['gap_L']:.6f} | {r['gap_score']:.6e} | {sn} | {r['source']} |"
        )

    src_lines = [f"| `{s}` | {c} |" for s, c in summary["by_source"].items()]
    ingest_lines = [
        f"| `{lbl}` | {rep['total_in_csv']} | {rep['verified']} | {rep['accepted']} | {rep['invalid']} | {rep['total_score']:.10f} |"
        for lbl, rep in ingest_reports
    ]

    # Check joegun gaps.json (structural gap notes)
    gaps_meta = json.loads((CACHE_DIR / "jonathan1506/joegun-squares-packings/gaps.json").read_text(encoding="utf-8"))
    gaps_lines = [
        f"- **n={g['n']}**: L={g['L']:.6f} vs best={g['best']:.6f} (ΔL={g['L']-g['best']:.6f}) — {g.get('kind','')}"
        for g in gaps_meta[:15]
    ]

    audit_md = f"""# Squares in Squares — Public Board & Gap Audit

Generated: `2026-12-29`

## 1. Scoreboard Snapshot

| Benchmark | Total Score | Δ vs Our Certified Store |
|---|---:|---:|
| Trivial grid baseline (`sample_submission.csv`) | `{grid_total:.10f}` | `+{grid_total - summary['total_score']:.6f}` |
| **Our certified merged public store (`solutions/best/`)** | **`{summary['total_score']:.10f}`** | `0.000000` |
| Kaggle Leaderboard #200 | `{lb_top200:.10f}` | `{lb_top200 - summary['total_score']:+.6f}` |
| Kaggle Leaderboard #150 | `{lb_top150:.10f}` | `{lb_top150 - summary['total_score']:+.6f}` |
| Kaggle Leaderboard #100 | `{lb_top100:.10f}` | `{lb_top100 - summary['total_score']:+.6f}` |
| Kaggle Leaderboard #50 | `{lb_top50:.10f}` | `{lb_top50 - summary['total_score']:+.6f}` |
| Kaggle Leaderboard #10 | `{lb_top10:.10f}` | `{lb_top10 - summary['total_score']:+.6f}` |
| **Kaggle Leaderboard #1 ({lb_subs[0]['teamName'] if lb_subs else 'n/a'})** | **`{lb_top1:.10f}`** | **`{lb_top1 - summary['total_score']:+.6f}`** |
| Per-puzzle LB composite (`joegun/best.json`) | `{per_puzzle_best_score:.10f}` | `{per_puzzle_best_score - summary['total_score']:+.6f}` |

- **Puzzles certified in `solutions/best/`:** `{summary['count']} / 1000`
- **Behind per-puzzle LB composite (`gap > 1e-9`):** `{len(behind_board)}` puzzles (sum positive gap = `{total_gap_pos:.6f}`)
- **Ahead of `joegun/best.json` snapshot:** `{len(ahead_of_board)}` puzzles
- **Monotonicity violations (`L(n) > L(n+1)`):** `{len(monotonic_violations)}`

## 2. Public Submissions Ingested (Monotonic + `official_metric.py` Certified)

| Source | Rows/Puzzles | Verified | Accepted | Invalid | Store Score After |
|---|---:|---:|---:|---:|---:|
{chr(10).join(ingest_lines)}

### Per-Puzzle Source Attribution (`solutions/best/`)

| Source | Best Puzzles Owned |
|---|---:|
{chr(10).join(src_lines)}

## 3. Gap Breakdown by `n` Band

| Band | Puzzles | Behind Board | Sum Positive Gap | Share |
|---|---:|---:|---:|---:|
{chr(10).join(band_lines)}

## 4. Gap Breakdown by Remainder Class (`n - floor(sqrt(n))^2`)

| Class | Puzzles | Behind Board | Sum Positive Gap | Share |
|---|---:|---:|---:|---:|
{chr(10).join(class_lines)}

## 5. Top 50 Highest-Gap Puzzles vs Per-Puzzle LB (`joegun/best.json`)

| n | Form | L_ours | L_board | ΔL | Δscore | L(n+1)-L(n) | Source |
|---:|---|---:|---:|---:|---:|---:|---|
{chr(10).join(top_lines)}

## 6. Key Structural Gaps Noted in Public Intel (`joegun/gaps.json`)

{chr(10).join(gaps_lines)}

## 7. Algorithmic Findings from Public Leaders (`NOTES.md` & Top Notebooks)

1. **The `22.0438 -> 22.0204` gap (`~0.0234`) is dominated by:**
   - **Tilted-band / multi-band geometries** in large `n` (especially `n = 501..1000`, `band at 19°-27°`, `2 × band`), and `k^2 + 1` / `k^2 + 2` families where leaders beat the single-45°-block analytic bound (`f = 0.5`).
   - **Two-band layouts (`f = 0.6..0.97`, `n > 400`)** where **cluster/basin hopping** discovers new discrete contact basins (jumps of `5e-5` to `2e-4` in score at single `n` values like `n=654`, `n=695`, `n=740`, `n=992`).
2. **Highest-ROI moves demonstrated publicly:**
   - **Neighbour transfer + compaction (`n+1 -> n` removal):** Removing a near-band or wall-blocking square from `n+1` and compacting directly seeds major jumps (e.g., `n=654` from `n=655`, `n=992` from `n=993`, `n=694` from `n=695`).
   - **Closure / Window Peel:** Adding or removing an upright L-shaped border (`n ± (2*floor(L) + 1)`) propagates every `n=842` win immediately to `n=901, 962` (and vice versa).
   - **Contact LP / smooth continuous compaction polish:** Tightens existing basins by `1e-7` to `1e-5` once a good topology is found; crucial to keep strict positive clearance so `mpmath.iv` interval certification always passes.
3. **Full per-puzzle table:** [`scratch/gap_table.csv`](scratch/gap_table.csv).
"""
    (PROJECT_ROOT / "AUDIT.md").write_text(audit_md, encoding="utf-8")
    print(f"\nWrote {PROJECT_ROOT / 'AUDIT.md'} and {gap_csv}")
    print(f"Summary: ours={summary['total_score']:.10f} | #1={lb_top1:.10f} | board_composite={per_puzzle_best_score:.10f}")
    print(f"Monotonic violations (L(n) > L(n+1)): {len(monotonic_violations)}")
    if monotonic_violations:
        for mv in monotonic_violations[:10]:
            print(f"  n={mv['n']}: L={mv['L_ours']:.8f} > L({mv['n']+1})={mv['L_ours']+mv['step_to_next']:.8f}")
    print("Top 15 gap puzzles:", [(r["n"], round(r["gap_score"], 7), round(r["gap_L"], 5)) for r in top50[:15]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
