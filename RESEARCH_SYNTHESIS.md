# Squares in Squares — Research Synthesis & Algorithm Design (v2)

Synthesized from 4 parallel specialist agents (Geometric Anatomy, `NOTES.md` SOTA mining, Continuous Opt / Contact-LP, Discrete Band Constructors) plus 2025–2026 arXiv / preprint literature (`arXiv:2508.04603v2`, `arXiv:2602.01484`, `arXiv:2504.09489`, Karimi & de Winter).

## 1. Exact Diagnosis of v1 Pilot (`0` Wins in 12s)

1. **Systematic soft-min / `eps_abs` bias:** `geom.rs` used shifted `smin = m - tau*ln(sum) + tau*ln(4)`, which inflates *every* active contact by `0.693*tau .. 1.386*tau`. Across ~29 squares in series at `n=819`, that added **`~4e-6`** (`tau=1e-7`) to **`~4e-7`** (`tau=1e-8`) of phantom box inflation — larger than the precision margin of the public frontier (`~1e-13`).
2. **Post-check `canonicalize()` drift:** Shifting coordinates after `certify_clearance()` introduced ~`7e-15` ulp jitter.
3. **Pure-grid rotational saddle trap:** `n=820` is a 100% upright `29x29` grid; removing 1 square to seed `n=819` gives identically zero angle gradient `dE/dtheta == 0`.
4. **Coarse bisection & L-BFGS stiffness:** `bisect_steps=8` only resolved `7.8e-5`, and `push_pair` dropped history whenever `sy <= 1e-24`.

## 2. Where the `22.0438435 -> 22.0204661` (`0.023377`) Gap Lives

- **83.3% (`0.0195`) — Wide-Band Two-Band Wedge (`f = L - k ∈ [0.62, 0.77]`, `k = 20..31`, `r = 6..18`).**
- **~11% (`0.0027`) — Single Full-Span Oblique Band (`k² + 1..5`, `f ∈ [0.489, 0.56]`).**
- Above `f = 0.78` and below `f = 0.60` (for `r >= 2`), `solutions/best/` is mostly already on-board.

### Unifying Geometric Principle: Twin-Boundary Law (`dev ≈ ±θ/2`)
- Across on-board packings, a tilted lattice at angle `±θ` meets an upright `0°` grid with minimal sawtooth waste along a grain boundary tilted by **`dev ≈ ±θ/2`** (mirroring Hong Duc Bui's `arXiv:2508.04603v2` slanted-corridor stack interface).
- On-board vs big-gap 2-band comparison (`k >= 24, f ∈ [0.60, 0.78]`):
  - Angle symmetry `||θ₁| - |θ₂||`: ON-BOARD **`0.93°`** vs BIG-GAP **`3.28°`**
  - Bisector alignment `|dev/θ - 0.5|`: ON-BOARD **`0.18`** vs BIG-GAP **`0.27`**
  - Corner overlap area: ON-BOARD **`2.58`** (many disjoint `0×0`, or same-sign L-merged single crystals) vs BIG-GAP **`3.43`**
- **Proof that single 45° blocks cannot beat `f = 0.5`:** `f >= 1/2 + 1/(2D)` (`0.520815` at `k=26`). Our own `n=962` (`L = 31.49097`, `θ = +23.34°`, `dev ≈ 11.3°`, 294 tilted sq + 4-quadrant fault-shifted upright grids) already achieves `f < 0.5`, while `n=842, 901` are still L-border-padded copies of `n=730` (`f = 0.50124`).

## 3. Winning Rust v2 Architecture

1. **Dual-Route Certification (`official_metric.py`):** Every accepted solver candidate must pass BOTH exact decimal strings AND float64 `repr` round-trip strings (avoiding Kaggle's float64 round-trip rejection).
2. **SLP Contact-LP Compactor (`rust/src/slp.rs` + `rust/src/dd_sat.rs`):**
   - Variable-scaled (`ṽ = v / δ`) Sequential Linear Programming using exact kink-free **dual-branch wall constraints** (`h_w = 0.5`) and **vertex-against-edge pair constraints** (`h_p = 0.5*(1 + clearance)`), plus **Second-Order Correction (SOC)** for quadratic convergence down to `~1.5e-13` clearance.
   - Zero-dependency **Double-Double (`~31` digit) SAT** check + closed-form center dilation safety net + lossless `format!("{}", val)` serialization with NO post-certification `canonicalize()`.
   - Extracts exact **KKT dual contact forces** `F_i = sum λ_e + sum μ_w` and pinning split `(F_x, F_y)`.
3. **Force-Guided Wider-Move Hopper (`rust/src/hopper.rs`):**
   - Uses `lbfgs` strictly for fast coarse untangling (`max_ov > 0.015`), then `slp_compact`.
   - 50% standard (`k=3..10`), 50% wider-move (`k=10..24`, room insertion up to `0.28`): force-chain buckling clusters (seeded `∝ F_i^1.5`), distance-transform void jumps, anisotropic slack-spending shears, alternating Hopper ↔ SLP Polish.
4. **Twin-Boundary Parametric Constructors & Surgery (`rust/src/band_gen.rs`):**
   - Exact-SAT 1D row slicer + Dual Upright 4-Quadrant Split-DP + overstuffed seeding (`δ ∈ {0.0, 0.03, 0.06}`).
   - **1B Full-Span Oblique Band** (`θ ∈ [20.5°, 24.5°], dev ≈ θ/2`).
   - **Oblique-Ribbon Period Surgery** (`962 → 901 → 842 → 785 → 730`).
   - **2B Twin-Boundary Generator** (Disjoint-Corner Symmetric, Same-Sign L-Merged, Wide Asymmetric Transition `18°+21°` escaping the `m=5 @ 27.4°` trap).
   - **Cross-`k` Band-Gadget Donor Transfer** (e.g., `976 → 797, 914`, `688 → 797`, `978/918 → 979`, `910/973 → 851`, `973 → 685`, `972 → 738`, `971 → 970`, `260 → 229`).
5. **Cross-`n` Closure (`rust/src/closure.rs`) & Screened Transfer (`rust/src/transfer.rs`):**
   - Monotone deletion, L-border extension (`n + 2k + 1`), 4-corner window peel, interior fault-line upright strip removal.
   - Compaction-screened `(n+1) → n` removal promoting top distinct hole-basins up to `cur_L + 6e-3` into Wider-Move Force-Guided Hopper; upward `(n-1) → n` distance-transform insertion.

## 4. Documented Dead Ends to Avoid

- Uphill Metropolis moves over jammed packings (`0` wins in 8×600s from pre-jump layouts).
- Evan Daniel's `fq` quench on large two-band layouts (`0` wins in 6×15 min).
- Unscreened random `(n+1) → n` removals (`0` wins in 102+104 runs).
- Rigid-block compaction on already-polished rows (`0` wins on 608 sizes `n=300..1000`).
- Single `45°`-block scans for `k²+1..4` (capped at `f >= 0.520815`).
- Removing a square from a pure integer axis-aligned grid (`n=820 → 819`).

## 5. Relevant Literature

- Hong Duc Bui, *Square packing with $O(x^{0.6})$ wasted area* (`arXiv:2508.04603v2`, Mar 2026) — slanted-corridor tilted stacks transitioning to vertical stacks.
- Rory McClenagan, *Optimally Packing a Large Square by Unit Squares* (`arXiv:2602.01484`, Feb 2026) — independent $O(x^{3/5})$ proof via stacks + trapezoids.
- Hong Duc Bui, *Square Packing with Asymptotically Smallest Waste Only Needs Good Squares* (`arXiv:2504.09489`, Apr 2025).
- Mohsen Karimi & Joost de Winter, *Square Packing with a Window Bound and Tilted Bands* (`JoostdeWinter/square-packing`).
- Erdős & Graham (1975); Chung & Graham (2009); Gensane & Ryckelynck (2005); Erich Friedman.
