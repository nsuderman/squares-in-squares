# Squares in Squares

[![CI](https://github.com/nsuderman/squares-in-squares/actions/workflows/ci.yml/badge.svg)](https://github.com/nsuderman/squares-in-squares/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/rust-2021-DEA584.svg?logo=rust&logoColor=black)](rust/Cargo.toml)
[![CUDA](https://img.shields.io/badge/CUDA-sm__120-76B900.svg?logo=nvidia&logoColor=white)](cuda/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An interval-certified **Rust + CUDA + Python** optimization suite for the Kaggle **[Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares)** competition: for every $n \in \{1, \dots, 1000\}$, pack $n$ non-overlapping unit squares into the smallest axis-aligned bounding square of side length $L_n$, minimizing:

$$\text{Total Score} = \sum_{n=1}^{1000} \left(\frac{L_n}{\sqrt{n}} - 1\right)$$

- **Certified store status:** `1,000 / 1,000` puzzles verified feasible (`0` invalid) under the verbatim official `mpmath.iv` interval-arithmetic metric (precision escalating `50 -> 100 -> 200 -> 500` decimal digits).
- **Trivial grid baseline:** `28.9376699166` ($L_0 = \lceil \sqrt{n} \rceil$).
- **Current certified score:** **`22.0413860367`** (a **`-6.8963`** reduction vs. the trivial baseline; live Kaggle confirmed submission `ref: 60784367` at **`22.0417517037`** prior to Cycle 33).

---

## Architecture

```mermaid
flowchart TD
    subgraph Generators["Optimization Engines"]
        RS["Rust Solver Suite<br/>(rust/src/ — 27 modules + HiGHS SLP/MILP + Rayon)"]
        EV["evand_packer Bridge<br/>(fq / anneal / harden via fq_bridge.py)"]
        CU["CUDA Kernels<br/>(cuda/*.cu — 15 sm_120 shared-memory kernels)"]
    end

    subgraph Orchestration["Campaign Orchestrators (scripts/)"]
        GLS["Multi-Ring GLS Shrink-Teleport<br/>(pillar_a_gls.py)"]
        GRP["Reduced-DOF Groups & Modular Recombiner<br/>(c33_groups_corner_forge.py, pillar_b_modules.py)"]
        HRD["Soft-to-Rigid Re-Hardening & Sync<br/>(c33_harden_campaign.py, sync_and_harvest.py)"]
    end

    subgraph Certification["Exact Verification & Monotonic Store (src/squares/)"]
        VER["Official Metric Verifier<br/>(reference/official_metric.py + mpmath.iv)"]
        STR["Atomic Monotonic Store<br/>(solutions/best/n_XXXX.json + manifest.json)"]
        EXP["Submission Builder & Parallel Audit<br/>(build_submission.py, verify_store.py)"]
    end

    RS --> GLS & GRP & HRD
    EV --> GLS & GRP & HRD
    CU --> HRD
    GLS & GRP & HRD --> VER
    VER -->|"strict float64 roundtrip + L_new < L_old"| STR
    STR --> EXP
```

---

## Repository Map

| Path | Purpose |
| --- | --- |
| [`src/squares/`](src/squares/) | Core Python package: `.env` config (`config.py`), `mpmath.iv` verifier (`verifier.py`), atomic monotonic store (`store.py`), `fq`/`anneal`/`harden` subprocess bridge (`fq_bridge.py`), and Kaggle REST helper (`kaggle_api.py`). |
| [`rust/`](rust/) | Primary Rust solver (`squares-solver`, 27 modules): continuous `f64` L-BFGS & HiGHS SLP/MILP refinement, basin hopping, family scaling, seam forging, closure cascading, and `27` unit tests. |
| [`cuda/`](cuda/) | 15 standalone CUDA C++ kernels (`sm_120` shared-memory soft-to-rigid forges, parallel tempering, cyclic NPT-SA, and end-zone melting). Compiled binaries are gitignored. |
| [`third_party/evand_packer/`](third_party/evand_packer/) | MIT-licensed Rust `fq`, `anneal`, and `harden` engines by Evan Daniel (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). |
| [`scripts/`](scripts/) | Campaign runners, public frontier sync, secret/hygiene scanner (`check_secrets.py`), GitHub sync (`sync_github.py`), submission builder/validator, and parallel verifier. |
| [`reference/`](reference/) | Verbatim official Kaggle evaluation metric (`official_metric.py` & source notebook) — never modified. |
| [`solutions/best/`](solutions/best/) | Monotonic archive of all 1,000 interval-certified packings (`n_0001.json`–`n_1000.json`) and `manifest.json`. |
| [`tests/`](tests/) | Automated `pytest` suite covering verifier invariants, atomic monotonic store guarantees, `.env` configuration precedence, and secret-hygiene scanning. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Detailed module-by-module design reference. |

---

## Key Engineering Highlights

1. **Zero-trust interval certification:** Every candidate packing must clear `reference/official_metric.py:evaluate_single_puzzle` with `require_float64_roundtrip=True` before entering `solutions/best/`. Pairs that touch or remain undecidable at 500-digit `mpmath.iv` precision are rejected outright.
2. **Atomic monotonic best-solution store:** `BestStore` writes individual `n_XXXX.json` files atomically and overwrites only when `Decimal(new_L_str) < Decimal(old_L_str)`. `manifest.json` stays consistent with the 1,000 verified puzzles at all times.
3. **Multi-paradigm solver diversity:** Combines smooth separating-line PHR/ALM (`fq`), Guided Local Search shrink-teleportation (`anneal gls --ring 1,2`), reduced-DOF `--groups` melting, D4-symmetrized modular end-zone recombination, HiGHS exact SLP/MILP polishing, and Blackwell `sm_120` GPU trajectory search.
4. **Configuration & secret hygiene:** Zero secrets, tokens, or IP addresses are stored in code. Local credentials and hardware guards live in a gitignored `.env` (documented in [`.env.example`](.env.example)), enforced by [`scripts/check_secrets.py`](scripts/check_secrets.py), a local `pre-push` hook, and GitHub Actions CI.

---

## Quickstart

### 1. Configure environment

```bash
cp .env.example .env
# Optionally edit .env (e.g. KAGGLE_API_TOKEN, SQUARES_WORKERS, CUDA_VISIBLE_DEVICES)
```

`.env` is gitignored. If `KAGGLE_API_TOKEN` is left blank, [`squares.config`](src/squares/config.py) transparently falls back to `~/.kaggle/access_token` when running Kaggle API helpers.

### 2. Install & build

```bash
python3 -m venv .venv
source .venv/bin/activate
make install       # installs Python package + pytest
make build-rust    # compiles rust/target/release/squares-solver
make build-evand   # compiles third_party/evand_packer fq/anneal/harden
```

To compile a CUDA kernel (replace arch/compat flags for your toolchain):

```bash
nvcc -O3 -arch=sm_120 -use_fast_math cuda/gpu_endzone_melt.cu -o cuda/gpu_endzone_melt
```

### 3. Test & verify

```bash
make test          # runs pytest + cargo test
make check-secrets # scans tracked files for secrets, IPs, personal paths, ELF binaries
make build-sub     # exports solutions/best/ -> submissions/latest.csv (500,500 rows)
make verify        # parallel official-metric audit across all 1,000 puzzles
```

### 4. Keep GitHub in sync

```bash
make sync-git      # runs secret check -> pytest -> stages -> re-scans -> commits -> pushes
```

---

## Selected Breakthrough Techniques

| Technique | Entry Point | Notable Certified Impact |
| --- | --- | --- |
| **Multi-Ring GLS Shrink-Teleport (`--ring 1,2`)** | [`scripts/pillar_a_gls.py`](scripts/pillar_a_gls.py) | Broke entrenched basins across all gap tiers: `n=490 (-4.544e-04)`, `n=901 (-3.200e-04)`, `n=683 (-1.629e-04)`, `n=582 (-3.439e-05)`, `n=459 (-2.918e-05)`, `n=655 (-2.053e-05)`, `n=643 (-2.025e-05)`. |
| **Smooth PHR/ALM Soft-Quench (`fq --soft-a0`)** | [`src/squares/fq_bridge.py`](src/squares/fq_bridge.py) | Unlocked tight tilted-band local minima: `n=914 (-2.539e-04)`, `n=917 (-2.122e-04)`, `n=915 (-1.510e-04)`, `n=405 (-1.252e-04)`, `n=459 (-2.869e-05)`, `n=851 (-2.687e-05)`, `n=901 (-1.676e-05)`. |
| **Exact `k-2m` Two-Arm Stack Stepper** | [`scripts/fq_family_step.py`](scripts/fq_family_step.py) | Exact geometric family step `n=978 -> 915`: **`dL = -1.199348e-03`** (`-3.965e-05` total score). |
| **Windowed GPU End-Cap Healer** | [`cuda/gpu_cavity_forge.cu`](cuda/gpu_cavity_forge.cu) | Corner-window donor graft + `sm_120` soft-to-rigid repair: `n=901 (-4.447e-04)`. |

Full experiment history and architecture notes are documented in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## License

MIT License — see [`LICENSE`](LICENSE). Third-party credits and licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
