# Architecture & Module Reference

This document summarizes how the Python certification layer, Rust solver suite, third-party `evand_packer` bridge, and CUDA kernels fit together.

## 1. Exact Certification Invariant

Every packing accepted into `solutions/best/` satisfies the verbatim official competition metric in [`reference/official_metric.py`](../reference/official_metric.py):

1. **String & bound checks:** Decimal literals `<= 100` chars, `|x|, |y| <= 1e4`, `|angle| <= 100` rad.
2. **Interval certification (`mpmath.iv`):** Escalating precision `50 -> 100 -> 200 -> 500` decimal digits. Any touching or undecidable pair at 500 digits is rejected.
3. **Dual-route float64 safety:** Ingestion enforces `require_float64_roundtrip=True` in [`src/squares/store.py`](../src/squares/store.py) so values serialized for Kaggle submissions remain strictly disjoint after rounding.
4. **Atomic monotonic updates:** `BestStore` writes temporary files and replaces `n_XXXX.json` atomically only when `Decimal(new_L_str) < Decimal(old_L_str)`.
5. **High-precision side length:** $L_n$ is measured at 60-digit `mpmath` precision and formatted to 50 decimal places.

Because `fq`, `anneal`, `harden`, and Rust optimizers run in `f64` (with strict clearance margins such as `1.0 + 1e-11` or minimal center dilation `ensure_float64_safe`), they act strictly as candidate generators; `reference/official_metric.py` is the sole gatekeeper.

## 2. Python Core Package (`src/squares/`)

| Module | Responsibility |
| --- | --- |
| `config.py` | Zero-dependency `.env` loader (`load_dotenv`) and typed getters (`get_kaggle_token`, `get_competition`, `get_default_workers`, `get_cuda_device`, `get_gpu_name_filter`, `get_cuda_compat_include`). |
| `verifier.py` | Multiprocessing wrapper around `reference/official_metric.py:evaluate_single_puzzle`. |
| `store.py` | `BestStore` atomic monotonic persistence, CSV/JSONL batch ingestion, and summary index (`manifest.json`). |
| `fq_bridge.py` | Subprocess bridge to `third_party/evand_packer/target/release/{fq,anneal,harden}` with minimal center dilation (`ensure_float64_safe`) and compact-side guards. |
| `kaggle_api.py` | Minimal Kaggle REST client using `config.get_kaggle_token()` with safe redirect header stripping for signed URLs. |

## 3. Rust Solver Suite (`rust/src/`, 27 Modules)

Built with `cargo build --release --manifest-path rust/Cargo.toml` (`opt-level = 3`, `lto = "thin"`, `rayon` parallelism, `highs-sys` LP/MILP backend).

- **Core geometry & exactness:** `model.rs`, `geom.rs`, `dd_sat.rs`, `construct.rs`, `closure.rs`, `transfer.rs`
- **Continuous optimization & polishing:** `lbfgs.rs`, `polish.rs`, `slp.rs`, `fq_alm.rs`, `hopper.rs`
- **Discrete & structural synthesis:** `band_gen.rs`, `band_factory.rs`, `band_seeds.rs`, `fault_dp.rs`, `forge.rs`, `shear_forge.rs`, `family_scale.rs`, `oblique_stretch.rs`, `periodic_forge.rs`, `window_cap.rs`, `graft_milp.rs`, `module_forge.rs`, `cavity_forge.rs`, `patch_transfer.rs`, `rfom_full.rs`
- **CLI entrypoint:** `main.rs` (`squares-solver`)

## 4. CUDA Kernels (`cuda/*.cu`, 16 Standalone Kernels)

Designed for shared-memory batch execution on NVIDIA Blackwell (`sm_120`) GPUs (`CUDA_VISIBLE_DEVICES` configured via `.env`). Compiled binaries are excluded via `.gitignore`.

| Family | Kernels |
| --- | --- |
| Soft-to-rigid & continuation | `gpu_soft_rigid.cu`, `gpu_soft_melt.cu`, `gpu_ls_inflate.cu`, `gpu_endzone_melt.cu` |
| Cavity / corner / module / periodic forging | `gpu_cavity_forge.cu`, `gpu_corner_forge.cu`, `gpu_module_forge.cu`, `gpu_periodic_forge.cu` |
| Parallel tempering & Monte Carlo | `gpu_ptsa.cu`, `gpu_ptsa_v2.cu`, `gpu_band_ptsa.cu`, `gpu_warp_l1_ptsa.cu`, `gpu_l2_cyclic_sa.cu`, `gpu_lns.cu` |
| Fluid / general box relaxation | `gpu_fluid.cu`, `gpu_pack.cu` |

## 5. Key Campaign Orchestrators (`scripts/`)

| Script | Role |
| --- | --- |
| `pillar_a_gls.py` | Multi-ring (`--ring 1,2`) Guided Local Search shrink-teleport -> `fq` quench across gap tiers. |
| `pillar_a_endzone_melt.py` | Localized corner and arm far-end rounded-square melting -> `fq`. |
| `pillar_b_modules.py` | Exact two-arm modular `C + F1 + F2 + flush stacks` library extractor & recombiner. |
| `c33_harden_campaign.py` | Ostashev-style soft-to-rigid momentum re-hardening (`harden reharden` -> `fq`). |
| `c33_groups_corner_forge.py` | Two-stage `fq --groups` reduced-DOF corner/end-zone melting + D4-symmetrized wide modular recombiner. |
| `fq_family_step.py` | Exact `k - 2m = const` two-arm stack stepper (`n -> n ± (2m + 1..3)`). |
| `fq_top50_campaign.py` | Multi-schedule `fq` soft-quench campaign runner. |
| `sync_and_harvest.py` | Downloads public Kaggle CSV outputs, verifies monotonically, and runs closure/harvest. |
| `build_submission.py` | Exports `solutions/best/` to `submissions/latest.csv` (500,500 rows). |
| `verify_store.py` | Fast parallel official-metric verification (`--csv submissions/latest.csv --workers 24`). |
| `check_secrets.py` | Pre-push & CI scanner rejecting `.env`, tokens, IPv4 addresses, personal paths, ELF binaries, and blobs `> 25 MB`. |
| `sync_github.py` | One-command check -> test -> stage -> re-scan -> commit -> push synchronization tool. |

## 6. Configuration & Secret Hygiene

1. Process environment variables take precedence over `.env`.
2. `.env` is strictly gitignored; [`.env.example`](../.env.example) documents all supported variables.
3. [`scripts/check_secrets.py`](../scripts/check_secrets.py) runs automatically in:
   - local `.git/hooks/pre-push`,
   - `make sync-git` / `scripts/sync_github.py`, and
   - GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)).
