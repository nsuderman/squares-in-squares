# Squares in Squares — Agent Guide

Repository guide for AI coding agents working on **[Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares)**.

## Competition Summary

- **Objective:** For each $n \in \{1, \dots, 1000\}$, pack $n$ non-overlapping unit squares (side length $1$) into the smallest axis-aligned bounding square of side length $L_n$. Lower is better.
- **Metric:**
  $$\text{Total Score} = \sum_{n=1}^{1000} \left(\frac{L_n}{\sqrt{n}} - 1\right)$$
  where $L_n = \max(\max_x - \min_x,\; \max_y - \min_y)$ over all $4n$ corners.
- **Trivial grid baseline:** `28.9376699166` (`L_0 = ceil(sqrt(n))`).
- **Format:** `id,n,square_id,x,y,angle` (500,500 data rows, `square_id` in `0..n-1`).

## Exact Constraints & Interval Certification

Every candidate solution MUST satisfy the verbatim official metric in [`reference/official_metric.py`](reference/official_metric.py):

- Plain decimal literals (optional scientific notation), length `<= 100` characters per field.
- Coordinate bounds: `|x|, |y| <= 1e4`.
- Angle bounds: `|angle| <= 100` radians.
- **Interval certification (`mpmath.iv`):** Escalates precision `50 -> 100 -> 200 -> 500` decimal digits.
  - Touching or undecidable pairs at max precision are **REJECTED** (scored as trivial grid penalty).
  - Always solve/polish with a strict positive clearance margin (e.g., effective square side `1.0 + 1e-11` during Rust polishing) before serializing decimal strings.
- **Measurement:** `L` is computed at 60-digit `mpmath` precision directly from the submitted decimal strings and formatted to 50 decimal places.
- **Fault isolation:** Invalid or missing puzzles incur the trivial grid penalty `ceil(sqrt(n))/sqrt(n) - 1` for that `n`.

## Monotonic Best-Solution Store

- Stored in `solutions/best/`:
  - `n_XXXX.json`: individual certified packing (`n`, `L_str`, `score`, `source`, `updated_at`, `squares`).
  - `manifest.json`: summary index mapping `str(n)` to metadata plus `total_score`.
- **Invariant:** `store.try_ingest_puzzle` / `store.ingest_csv` / `store.ingest_jsonl` ALWAYS run `reference/official_metric.py:evaluate_single_puzzle` and only overwrite atomically when `Decimal(new_L_str) < Decimal(old_L_str)` (or `n` is absent). Never accept unverified candidates.

## Toolchain & Hardware

- Python venv: `.venv/` (managed with `uv` at `~/.local/bin/uv`, Python 3.12).
- Rust toolchain: `~/.cargo/bin/rustc` and `~/.cargo/bin/cargo` (prepend `export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"`).
- CPU: 32 cores (default 24 workers for batch verification/solving).
- **GPU rule:** GPU 0 (`RTX 5060 Ti`) is safe for local workloads; **never** use or touch GPU 1 (`RTX 3060`).
- **Kaggle submissions:** Never submit automatically unless the user explicitly asks.
- **Optimization strategy:** When stuck and small tweaks are not meaningfully improving the score, make large structural or algorithmic changes rather than incremental micro-tweaks.
