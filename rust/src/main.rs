mod band_factory;
mod band_gen;
mod band_seeds;
mod cavity_forge;
mod closure;
mod construct;
mod dd_sat;
mod family_scale;
mod fault_dp;
mod forge;
mod fq_alm;
mod geom;
mod graft_milp;
mod hopper;
mod konig_block_search;
mod lbfgs;
mod model;
mod module_forge;
mod oblique_stretch;
mod patch_transfer;
mod periodic_forge;
mod polish;
mod re_ecmc;
mod rfom_full;
mod shear_forge;
mod slp;
mod smooth_gls;
mod transfer;
mod trapezoid_stack;
mod window_cap;

use clap::{Parser, Subcommand};
use rayon::prelude::*;
use std::path::PathBuf;
use std::time::Instant;

use crate::band_factory::run_band_factory;
use crate::band_gen::{cross_k_donor_transfer, oblique_ribbon_surgery, search_one_band, search_two_band};
use crate::band_seeds::run_band_seeds;
use crate::cavity_forge::{run_cavity_seeds, run_rfom_cavities, run_window_cavities};
use crate::closure::run_full_closure;
use crate::construct::{diamond_5_packing, grid_packing, tilted_seed};
use crate::family_scale::run_family_scale;
use crate::fault_dp::run_fault_dp;
use crate::forge::run_forge;
use crate::fq_alm::run_fq_alm_search;
use crate::geom::{max_overlap, measure_side};
use crate::graft_milp::run_graft_milp;
use crate::hopper::run_hopper;
use crate::konig_block_search::{run_konig_evo, run_konig_search};
use crate::model::{append_candidate_jsonl, Packing};
use crate::module_forge::run_rect_forge_promote;
use crate::oblique_stretch::run_oblique_stretch;
use crate::patch_transfer::run_patch_transfer;
use crate::periodic_forge::{run_periodic_compact, run_periodic_promote};
use crate::re_ecmc::run_re_ecmc;
use crate::rfom_full::run_rfom_full;
use crate::shear_forge::run_shear_forge;
use crate::slp::{slp_compact_with_ctx, slp_creep_with_ctx, slp_polish, HighsCtx};
use crate::smooth_gls::run_smooth_gls;
use crate::transfer::{run_insertion_transfer, run_removal_transfer};
use crate::trapezoid_stack::run_trap_stack;
use crate::window_cap::run_window_cap;

#[derive(Parser)]
#[command(name = "squares-solver", about = "Rust v2 solver: HiGHS SLP Contact-LP + Force-Guided Hopper + Twin-Boundary Constructors")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Measure side L and exact max overlap of a store JSON file
    Verify {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = 0.0)]
        clearance: f64,
    },
    /// Extract exact KKT dual contact loads (forces[i], fx, fy) for a list of store puzzles
    ForceMap {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_json: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
    },
    /// SLP Contact-LP polish a comma-separated list of store puzzles
    SlpPolish {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Long-horizon unscaled-trajectory Contact-LP creep (alpha=0.5 half-step & alpha=1.0 full-step + 6 closing steps)
    SlpCreep {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value_t = 128)]
        steps: usize,
        #[arg(long, default_value_t = 0.002)]
        radius: f64,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// KKT-Guided Smooth-GLS with rounded-square relaxation, rigid cluster moves, and virial breathing
    SmoothGls {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value_t = 16)]
        replicas: usize,
        #[arg(long, default_value = "0.002,0.005,0.009")]
        shrinks: String,
        #[arg(long, default_value_t = 8000)]
        ms: u64,
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 41000)]
        seed: u64,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// Rejection-free Replica-Exchange Event-Chain Monte Carlo (RE-ECMC) for unit squares
    ReEcmc {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value_t = 12)]
        replicas: usize,
        #[arg(long, default_value_t = 600)]
        sweeps: usize,
        #[arg(long, default_value_t = 12000)]
        ms: u64,
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 42000)]
        seed: u64,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// König MIS v2: Oblique-split upright + wall-aligned brickwork + zero-overlap SA annealing
    KonigEvo {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 96)]
        restarts: usize,
        #[arg(long, default_value_t = 24)]
        max_out: usize,
        #[arg(long, default_value_t = 52)]
        seed: u64,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value = "-0.004,-0.001,0.001,0.005")]
        l_deltas: String,
        #[arg(long, default_value_t = 0.032)]
        phase1_ov: f64,
    },
    /// Exact Bipartite König MIS Rotated-Lattice Block Search
    KonigSearch {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 8000)]
        trials: usize,
        #[arg(long, default_value_t = 24)]
        max_out: usize,
        #[arg(long, default_value_t = 51)]
        seed: u64,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value = "-0.006,-0.0025,-0.0005,0.001")]
        l_deltas: String,
        #[arg(long, default_value = "0.0,0.025,0.055")]
        ov_tols: String,
    },
    /// Exact finite-n Bui-McClenagan curved right-trapezoid stack constructor
    TrapStack {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value = "0.001,0.004,0.008")]
        deltas: String,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// Run full bidirectional closure (monotone del, L-border, window peel, fault strips)
    Closure {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = true)]
        polish_wins: bool,
    },
    /// Oblique-ribbon period surgery (e.g. 962 -> 901 -> 842 -> 785 -> 730)
    Surgery {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        from: usize,
        #[arg(long)]
        to: usize,
        #[arg(long, default_value_t = 15.0)]
        seconds: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Parametric twin-boundary 1B / 2B tilted-ribbon search
    BandSearch {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value = "both")]
        mode: String,
        #[arg(long, default_value_t = 15.0)]
        seconds_per_n: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Cross-k band-gadget donor transfer (donor -> target)
    DonorTransfer {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        donor: usize,
        #[arg(long)]
        target: usize,
        #[arg(long, default_value_t = 12.0)]
        seconds: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Solve a small puzzle from scratch (benchmark / self-test)
    SolveScratch {
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 5.0)]
        seconds: f64,
        #[arg(long, default_value_t = 8)]
        threads: usize,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Upgraded (n+1) -> n removal transfer + force-guided hopper promotion
    Transfer {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = false)]
        all_removals: bool,
        #[arg(long, default_value_t = 120)]
        max_candidates: usize,
        #[arg(long, default_value_t = 15.0)]
        hopper_seconds: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Upward (n-1) -> n distance-transform void insertion transfer
    Insert {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Run Force-Guided Wider-Move Hopper on a single n
    Hopper {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 20.0)]
        seconds: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Batch-compact GPU survivor candidates from JSONL via HiGHS SLP + dd_sat certification
    SlpCompactJsonl {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        in_jsonl: PathBuf,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        top_k: usize,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Multi-gadget Fault-Line DP + Rectangular Contact-LP Stretcher
    FaultDp {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        extra_csvs: Option<PathBuf>,
        #[arg(long)]
        ns: Option<String>,
        #[arg(long, default_value_t = 0.015)]
        near_margin: f64,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, default_value_t = 240)]
        stretch_top: usize,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// Periodic Band-Factory + Parametric Strip Synthesizer + Fixed 2-Band Fault-DP
    BandFactory {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        extra_csvs: Option<PathBuf>,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 0.030)]
        near_margin: f64,
        #[arg(long, default_value_t = 12)]
        top_k: usize,
        #[arg(long, default_value_t = 1200)]
        stretch_synth: usize,
        #[arg(long, default_value_t = false)]
        skip_whole: bool,
        #[arg(long, default_value_t = false)]
        skip_dp: bool,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Smooth float64 Hestenes-Powell ALM + L-BFGS joint-(x,y,theta,L) quench & macro hopper
    FqAlm {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value_t = 15.0)]
        seconds_per_n: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Topological seed factory (1B/2B sheared bands + dual-band surgery + cur_melt) -> binary for CUDA
    BandSeeds {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long)]
        l_target: f64,
        #[arg(long, default_value_t = 32)]
        num_seeds: usize,
        #[arg(long)]
        out_bin: PathBuf,
        #[arg(long)]
        out_meta: Option<PathBuf>,
    },
    /// Exact HiGHS 4-corner clique MILP upright refill + row-step / mirror / cross-donor graft
    GraftMilp {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 0.012)]
        ov_tol: f64,
        #[arg(long, default_value_t = 0.004)]
        l_headroom: f64,
        #[arg(long, default_value_t = 400)]
        max_milp_per_n: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// De-novo 1-band & 2-band sheared-lane staircase discovery engine
    Forge {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        pub_best: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value = "both")]
        mode: String,
        #[arg(long, default_value_t = 150000)]
        steps: usize,
        #[arg(long, default_value_t = 48)]
        max_slp: usize,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long)]
        export_smlt: Option<PathBuf>,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Universal 2D lane-normal period splicing + 2-arm L-band stretch/shrink + HiGHS MILP refill
    ObliqueStretch {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 0.018)]
        ov_tol: f64,
        #[arg(long, default_value_t = 400)]
        max_milp: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Soft sub-window clipping & L-border expand + multi-tau L-BFGS cap relaxation + SLP
    WindowCap {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 6)]
        max_need: usize,
        #[arg(long, default_value_t = 48)]
        max_seeds: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
    },
    /// Generate CAVF curved-angle-field cavity seeds for Blackwell gpu_cavity_forge
    CavitySeeds {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        pub_best: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 32)]
        num_cavities: usize,
        #[arg(long, default_value_t = false)]
        wipe_only: bool,
        #[arg(long)]
        out_bin: PathBuf,
    },
    /// Generate CAVF end-cap healing cavities from cropped donor corner sub-windows
    WindowCavities {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        pub_best: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 32)]
        num_cavities: usize,
        #[arg(long)]
        out_bin: PathBuf,
    },
    /// Cross-packing geometric patch transfer (8-symmetry spatial matching -> full-box f64 L-BFGS -> HiGHS SLP)
    PatchTransfer {
        #[arg(long)]
        library: PathBuf,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 48)]
        top_k: usize,
        #[arg(long, default_value_t = 0.14)]
        max_match_err: f64,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// Donor-free sheared-lane global topology constructor (L-miter, diagonal corridor, dual-angle 2-band -> HiGHS MILP -> f64 L-BFGS -> SLP)
    ShearForge {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 240)]
        max_milp: usize,
        #[arg(long, default_value_t = 64)]
        max_relax: usize,
        #[arg(long, default_value_t = 0.002)]
        l_margin: f64,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
        #[arg(long)]
        export_smlt: Option<PathBuf>,
    },
    /// Curved-band k -> k +/- s family scaler (swept-width cross-cut shrink & split-clone grow)
    FamilyScale {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long, default_value_t = 96)]
        max_relax: usize,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// Full-box unfrozen f64 L-BFGS + HiGHS SLP: Room-For-One-More (n-1->n), Drop-One (n+1->n), Teleport (n->n)
    RfomFull {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 40)]
        max_voids: usize,
        #[arg(long, default_value_t = 32)]
        max_drops: usize,
        #[arg(long, default_value_t = 60)]
        max_teleports: usize,
        #[arg(long, default_value_t = false)]
        blind_only_grow: bool,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
    },
    /// Generate CAVF Room-For-One-More cavities by growing n-1 / n-2 -> n
    RfomCavities {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        pub_best: PathBuf,
        #[arg(long)]
        n: usize,
        #[arg(long, default_value_t = 12)]
        num_cavities: usize,
        #[arg(long)]
        out_bin: PathBuf,
    },
    /// Compact GPU-forged periodic strip cells (PSTR) via exact HiGHS Periodic Contact-LP
    PeriodicCompact {
        #[arg(long)]
        in_bin: PathBuf,
        #[arg(long)]
        out_json: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
    },
    /// Tile certified periodic crystals into target gap boxes + MILP upright refill -> CAVF
    PeriodicPromote {
        #[arg(long)]
        atlas: PathBuf,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        pub_best: PathBuf,
        #[arg(long)]
        ns: String,
        #[arg(long)]
        out_cav_dir: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
    },
    /// Promote GPU-forged rectangular modules via HiGHS rect-LP + stacked full-box SLP
    RectForgePromote {
        #[arg(long)]
        in_bin: PathBuf,
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        target_n: usize,
        #[arg(long)]
        copies: usize,
        #[arg(long)]
        u_cols: usize,
        #[arg(long)]
        k_rows: usize,
        #[arg(long)]
        w_tgt: f64,
        #[arg(long)]
        out_jsonl: PathBuf,
        #[arg(long, default_value_t = 24)]
        threads: usize,
        #[arg(long, default_value_t = 1.5e-13)]
        clearance: f64,
        #[arg(long, default_value_t = false)]
        skip_rect: bool,
    },
}

fn parse_ns(spec: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        if let Some((a, b)) = s.split_once('-') {
            let lo: usize = a.parse().map_err(|e| format!("bad range {:?}: {}", s, e))?;
            let hi: usize = b.parse().map_err(|e| format!("bad range {:?}: {}", s, e))?;
            out.extend(lo..=hi);
        } else {
            let n: usize = s.parse().map_err(|e| format!("bad n {:?}: {}", s, e))?;
            out.push(n);
        }
    }
    Ok(out)
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Verify { input, clearance } => {
            let (p, l_stored) = Packing::load_store_json(&input)?;
            let l_meas = measure_side(&p);
            let ov = max_overlap(&p.squares, clearance);
            println!(
                "n={} L_stored={:.12} L_meas={:.12} max_overlap(clr={:.1e})={:.3e}",
                p.n, l_stored, l_meas, clearance, ov
            );
        }
        Command::ForceMap {
            store,
            ns,
            out_json,
            threads,
        } => {
            let target_ns: Vec<usize> = if ns.trim().eq_ignore_ascii_case("all") {
                (1..=1000).collect()
            } else {
                parse_ns(&ns)?
            };
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            let t0 = Instant::now();
            let entries: Vec<(usize, serde_json::Value)> = target_ns
                .par_iter()
                .filter_map(|&n| {
                    let (p, cur_l) = Packing::load_from_store_dir(&store, n).ok()?;
                    let mut ctx = HighsCtx::new();
                    ctx.set_time_limit(10.0);
                    let res = slp_compact_with_ctx(&mut ctx, &p, 0.0, 3, 1e-4, 1e-10)
                        .filter(|r| r.forces.iter().copied().fold(0.0f64, f64::max) > 0.0)
                        .or_else(|| {
                            slp_compact_with_ctx(&mut ctx, &p, 1e-13, 3, 1e-4, 1e-10)
                        })?;
                    let forces = &res.forces;
                    // Shifted coordinates matching python fq_bridge.packing_to_cfg
                    let mut min_x = f64::INFINITY;
                    let mut min_y = f64::INFINITY;
                    for s in &res.packing.squares {
                        let (sa, ca) = s.angle.sin_cos();
                        let he = 0.5 * (ca.abs() + sa.abs());
                        min_x = min_x.min(s.x - he);
                        min_y = min_y.min(s.y - he);
                    }
                    let max_force = forces.iter().copied().fold(0.0f64, f64::max);
                    let active_count = forces.iter().filter(|&&f| f > 1e-6 * max_force.max(1e-12)).count();
                    let mut order: Vec<usize> = (0..forces.len()).collect();
                    order.sort_by(|&a, &b| forces[b].partial_cmp(&forces[a]).unwrap_or(std::cmp::Ordering::Equal));
                    order.truncate(30);
                    let top_loaded: Vec<serde_json::Value> = order
                        .into_iter()
                        .map(|i| {
                            let s = &res.packing.squares[i];
                            serde_json::json!([i, s.x - min_x, s.y - min_y, s.angle, forces[i]])
                        })
                        .collect();
                    let val = serde_json::json!({
                        "L": cur_l,
                        "L_slp": res.l_side,
                        "fx": res.fx,
                        "fy": res.fy,
                        "active_count": active_count,
                        "max_force": max_force,
                        "forces": forces,
                        "top_loaded": top_loaded,
                    });
                    Some((n, val))
                })
                .collect();
            let mut map = serde_json::Map::new();
            for (n, val) in entries {
                map.insert(n.to_string(), val);
            }
            let count = map.len();
            if let Some(parent) = out_json.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            let payload = serde_json::to_string(&serde_json::Value::Object(map)).map_err(|e| e.to_string())?;
            std::fs::write(&out_json, payload).map_err(|e| e.to_string())?;
            println!(
                "force-map: requested={} computed={} dt={:.2}s out={}",
                target_ns.len(),
                count,
                t0.elapsed().as_secs_f64(),
                out_json.display()
            );
        }
        Command::SlpPolish {
            store,
            ns,
            out_jsonl,
            threads,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            let t0 = Instant::now();
            let wins: Vec<(Packing, f64, f64)> = target_ns
                .par_iter()
                .filter_map(|&n| {
                    let (p, cur_l) = Packing::load_from_store_dir(&store, n).ok()?;
                    let res = slp_polish(&p, clearance)?;
                    let delta = res.l_side - cur_l;
                    if delta < -1e-11 {
                        eprintln!(
                            "[slp-polish WIN n={:4}] {:.12} -> {:.12} (delta={:+.3e}, steps={}, Fx={:.2}/Fy={:.2})",
                            n, cur_l, res.l_side, delta, res.steps, res.fx, res.fy
                        );
                        Some((res.packing, res.l_side, delta))
                    } else {
                        None
                    }
                })
                .collect();
            for (p, _, _) in &wins {
                let cand = p.to_candidate_record_verbatim("rust_slp_polish");
                append_candidate_jsonl(&out_jsonl, &cand)?;
            }
            println!(
                "slp-polish: checked={} wins={} dt={:.2}s",
                target_ns.len(),
                wins.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        Command::SlpCreep {
            store,
            ns,
            steps,
            radius,
            threads,
            clearance,
            out_jsonl,
        } => {
            let target_ns = parse_ns(&ns)?;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build()
                .map_err(|e| format!("rayon build: {}", e))?;
            let t0 = Instant::now();
            let wins: Vec<(Packing, f64, f64, &'static str)> = pool.install(|| {
                target_ns
                    .par_iter()
                    .map_init(
                        || {
                            let mut c = HighsCtx::new();
                            c.set_time_limit(8.0);
                            c
                        },
                        |ctx, &n| {
                            let (p, cur_l) = Packing::load_from_store_dir(&store, n).ok()?;
                            let r05 = slp_creep_with_ctx(ctx, &p, clearance, steps, radius, 0.5);
                            let r10 = slp_creep_with_ctx(ctx, &p, clearance, steps, radius, 1.0);
                            let best = match (r05, r10) {
                                (Some(a), Some(b)) => {
                                    if a.l_side <= b.l_side {
                                        Some((a, "slp_creep_a05"))
                                    } else {
                                        Some((b, "slp_creep_a10"))
                                    }
                                }
                                (Some(a), None) => Some((a, "slp_creep_a05")),
                                (None, Some(b)) => Some((b, "slp_creep_a10")),
                                (None, None) => None,
                            }?;
                            let (res, tag) = best;
                            let delta = res.l_side - cur_l;
                            if delta < -1e-11 {
                                eprintln!(
                                    "[slp-creep WIN n={:4}] {:.12} -> {:.12} (delta={:+.3e}, {})",
                                    n, cur_l, res.l_side, delta, tag
                                );
                                Some((res.packing, cur_l, res.l_side, tag))
                            } else {
                                None
                            }
                        },
                    )
                    .filter_map(|x| x)
                    .collect()
            });
            let mut best_delta = 0.0f64;
            for (p, cur_l, new_l, tag) in &wins {
                let d = *new_l - *cur_l;
                if d < best_delta {
                    best_delta = d;
                }
                let cand = p.to_candidate_record_verbatim(tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
            }
            println!(
                "slp-creep: checked={} wins={} best_delta={:+.3e} dt={:.2}s",
                target_ns.len(),
                wins.len(),
                best_delta,
                t0.elapsed().as_secs_f64()
            );
        }
        Command::SmoothGls {
            store,
            ns,
            replicas,
            shrinks,
            ms,
            top_k,
            threads,
            seed,
            out_jsonl,
        } => {
            let target_ns = parse_ns(&ns)?;
            let sh_vec: Vec<f64> = shrinks
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f64>().map_err(|e| format!("bad shrink {:?}: {}", s, e)))
                .collect::<Result<Vec<_>, _>>()?;
            if sh_vec.is_empty() {
                return Err("shrinks must not be empty".to_string());
            }
            run_smooth_gls(&store, &target_ns, replicas, &sh_vec, ms, top_k, threads, seed, &out_jsonl)?;
        }
        Command::ReEcmc {
            store,
            ns,
            replicas,
            sweeps,
            ms,
            top_k,
            threads,
            seed,
            out_jsonl,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_re_ecmc(&store, &target_ns, replicas, sweeps, ms, top_k, threads, seed, &out_jsonl)?;
        }
        Command::KonigEvo {
            store,
            ns,
            out_jsonl,
            restarts,
            max_out,
            seed,
            threads,
            l_deltas,
            phase1_ov,
        } => {
            let target_ns = parse_ns(&ns)?;
            let ld: Vec<f64> = l_deltas
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f64>().map_err(|e| format!("bad l_delta {:?}: {}", s, e)))
                .collect::<Result<Vec<_>, _>>()?;
            run_konig_evo(&store, &target_ns, &out_jsonl, restarts, max_out, seed, threads, &ld, phase1_ov)?;
        }
        Command::KonigSearch {
            store,
            ns,
            out_jsonl,
            trials,
            max_out,
            seed,
            threads,
            l_deltas,
            ov_tols,
        } => {
            let target_ns = parse_ns(&ns)?;
            let ld: Vec<f64> = l_deltas
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f64>().map_err(|e| format!("bad l_delta {:?}: {}", s, e)))
                .collect::<Result<Vec<_>, _>>()?;
            let ovt: Vec<f64> = ov_tols
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f64>().map_err(|e| format!("bad ov_tol {:?}: {}", s, e)))
                .collect::<Result<Vec<_>, _>>()?;
            run_konig_search(&store, &target_ns, &out_jsonl, trials, max_out, seed, threads, &ld, &ovt)?;
        }
        Command::TrapStack {
            store,
            ns,
            deltas,
            top_k,
            threads,
            out_jsonl,
        } => {
            let target_ns = parse_ns(&ns)?;
            let d_vec: Vec<f64> = deltas
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse::<f64>().map_err(|e| format!("bad delta {:?}: {}", s, e)))
                .collect::<Result<Vec<_>, _>>()?;
            if d_vec.is_empty() {
                return Err("deltas must not be empty".to_string());
            }
            run_trap_stack(&store, &target_ns, &d_vec, top_k, threads, &out_jsonl)?;
        }
        Command::Closure {
            store,
            out_jsonl,
            polish_wins,
        } => {
            let t0 = Instant::now();
            let wins = run_full_closure(&store, polish_wins);
            for (p, _, tag) in &wins {
                let cand = p.to_candidate_record_verbatim(tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
            }
            println!("closure: wins={} dt={:.2}s", wins.len(), t0.elapsed().as_secs_f64());
        }
        Command::Surgery {
            store,
            from,
            to,
            seconds,
            out_jsonl,
            threads,
            clearance,
        } => {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            if let Some((p, l, tag)) =
                oblique_ribbon_surgery(&store, from, to, seconds, threads, clearance)?
            {
                let cand = p.to_candidate_record_verbatim(&tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
                println!("IMPROVED n={} L={:.12} tag={}", to, l, tag);
            } else {
                println!("no surgery win for {}->{}", from, to);
            }
        }
        Command::BandSearch {
            store,
            ns,
            mode,
            seconds_per_n,
            out_jsonl,
            threads,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            let mut wins = 0usize;
            for n in target_ns {
                let (_, cur_l) = Packing::load_from_store_dir(&store, n)?;
                if mode == "1b" || mode == "both" {
                    if let Some((p, l, tag)) = search_one_band(n, cur_l, seconds_per_n, threads, clearance) {
                        let cand = p.to_candidate_record_verbatim(&tag);
                        append_candidate_jsonl(&out_jsonl, &cand)?;
                        println!("IMPROVED 1B n={} L={:.12} tag={}", n, l, tag);
                        wins += 1;
                    }
                }
                if mode == "2b" || mode == "both" {
                    if let Some((p, l, tag)) = search_two_band(n, cur_l, seconds_per_n, threads, clearance) {
                        let cand = p.to_candidate_record_verbatim(&tag);
                        append_candidate_jsonl(&out_jsonl, &cand)?;
                        println!("IMPROVED 2B n={} L={:.12} tag={}", n, l, tag);
                        wins += 1;
                    }
                }
            }
            println!("band-search done: wins={}", wins);
        }
        Command::DonorTransfer {
            store,
            donor,
            target,
            seconds,
            out_jsonl,
            threads,
            clearance,
        } => {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            if let Some((p, l, tag)) =
                cross_k_donor_transfer(&store, donor, target, seconds, threads, clearance)?
            {
                let cand = p.to_candidate_record_verbatim(&tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
                println!("IMPROVED donor {}->{} L={:.12} tag={}", donor, target, l, tag);
            } else {
                println!("no donor win for {}->{}", donor, target);
            }
        }
        Command::SolveScratch {
            n,
            seconds,
            threads,
            out_jsonl,
            clearance,
        } => {
            let mut seeds = vec![
                grid_packing(n),
                tilted_seed(n, 0.25, 1.05),
                tilted_seed(n, 0.785398, 1.05),
            ];
            if n == 5 {
                seeds.insert(0, diamond_5_packing());
            }
            let base_l = seeds.iter().map(measure_side).fold(f64::INFINITY, f64::min);
            let res = run_hopper(seeds, base_l, seconds, threads, 777, clearance);
            let cand = res
                .best_packing
                .to_candidate_record_verbatim(&format!("rust_v2_scratch_{}", n));
            append_candidate_jsonl(&out_jsonl, &cand)?;
            println!(
                "scratch n={} L={:.12} runs={} imps={} ov={:.3e}",
                n,
                res.best_l,
                res.total_runs,
                res.improvements,
                max_overlap(&res.best_packing.squares, 0.0)
            );
        }
        Command::Transfer {
            store,
            n,
            all_removals,
            max_candidates,
            hopper_seconds,
            out_jsonl,
            threads,
            clearance,
        } => {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            let t0 = Instant::now();
            if let Some((best_p, best_l, tag)) = run_removal_transfer(
                &store,
                n,
                all_removals,
                max_candidates,
                hopper_seconds,
                threads,
                clearance,
            )? {
                let cand = best_p.to_candidate_record_verbatim(&tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
                println!("IMPROVED n={} L={:.12} tag={} dt={:.2}s", n, best_l, tag, t0.elapsed().as_secs_f64());
            } else {
                println!("no transfer win for n={} (dt={:.2}s)", n, t0.elapsed().as_secs_f64());
            }
        }
        Command::Insert {
            store,
            n,
            out_jsonl,
            threads,
            clearance,
        } => {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            if let Some((best_p, best_l, tag)) = run_insertion_transfer(&store, n, clearance)? {
                let cand = best_p.to_candidate_record_verbatim(&tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
                println!("IMPROVED insert n={} L={:.12} tag={}", n, best_l, tag);
            } else {
                println!("no insert win for n={}", n);
            }
        }
        Command::Hopper {
            store,
            n,
            seconds,
            out_jsonl,
            threads,
            seed,
            clearance,
        } => {
            let (cur_p, cur_l) = Packing::load_from_store_dir(&store, n)?;
            let res = run_hopper(vec![cur_p], cur_l, seconds, threads, seed, clearance);
            println!(
                "pthopper n={} base_L={:.12} best_L={:.12} delta={:+.3e} runs={} slp_ok={} ({:.1}%) acc={} basins={} closest_L={:.10} imps={} ({:.1} runs/s)",
                n,
                cur_l,
                res.best_l,
                res.best_l - cur_l,
                res.total_runs,
                res.slp_ok,
                if res.total_runs > 0 { 100.0 * res.slp_ok as f64 / res.total_runs as f64 } else { 0.0 },
                res.chain_accepts,
                res.distinct_basins,
                res.closest_miss_l,
                res.improvements,
                res.total_runs as f64 / seconds.max(0.1)
            );
            if res.improved {
                let cand = res.best_packing.to_candidate_record_verbatim(&res.best_tag);
                append_candidate_jsonl(&out_jsonl, &cand)?;
            }
        }
        Command::SlpCompactJsonl {
            store,
            in_jsonl,
            out_jsonl,
            top_k,
            threads,
            clearance,
        } => {
            use std::collections::BTreeMap;
            use std::io::{BufRead, BufReader};
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .build_global()
                .ok();
            let clr = clearance.max(1.5e-13);
            let t0 = Instant::now();
            let file = std::fs::File::open(&in_jsonl)
                .map_err(|e| format!("open {} failed: {}", in_jsonl.display(), e))?;
            let mut by_n: BTreeMap<usize, Vec<(f64, String, Packing)>> = BTreeMap::new();
            let mut total_in = 0usize;
            for line in BufReader::new(file).lines() {
                let line = line.map_err(|e| e.to_string())?;
                if line.trim().is_empty() {
                    continue;
                }
                let v: serde_json::Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
                let n = v["n"].as_u64().ok_or("missing n")? as usize;
                let l_est = v["L_est"].as_f64().unwrap_or(f64::INFINITY);
                let src = v["source"].as_str().unwrap_or("gpu_pack").to_string();
                let sq_arr = v["squares"].as_array().ok_or("missing squares")?;
                let mut sqs = Vec::with_capacity(sq_arr.len());
                for sq in sq_arr {
                    let x: f64 = sq["x"].as_str().ok_or("bad x")?.parse().map_err(|_| "parse x")?;
                    let y: f64 = sq["y"].as_str().ok_or("bad y")?.parse().map_err(|_| "parse y")?;
                    let a: f64 = sq["angle"].as_str().ok_or("bad angle")?.parse().map_err(|_| "parse a")?;
                    sqs.push(crate::model::Square { x, y, angle: a });
                }
                by_n.entry(n).or_default().push((l_est, src, Packing { n, squares: sqs }));
                total_in += 1;
            }

            let mut total_wins = 0usize;
            let mut work: Vec<(usize, f64, String, Packing)> = Vec::new();
            for (n, mut cands) in by_n {
                let cur_l = Packing::load_from_store_dir(&store, n)
                    .map(|(_, l)| l)
                    .unwrap_or(f64::INFINITY);
                cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                // Deduplicate only near-identical (source, L_est) within 1e-7 so fixed-box PT-SA replicas are all tested
                let mut kept = Vec::new();
                for (le, src, p) in cands {
                    if kept.len() >= top_k {
                        break;
                    }
                    let dup = kept
                        .iter()
                        .any(|(kl, ks, _): &(f64, String, Packing)| ks == &src && (le - *kl).abs() < 1e-7);
                    if !dup || kept.is_empty() {
                        kept.push((le, src, p));
                    }
                }
                for (_, src, p) in kept {
                    work.push((n, cur_l, src, p));
                }
            }

            let results: Vec<(usize, f64, f64, String, Packing)> = work
                .par_iter()
                .filter_map(|(n, cur_l, src, p)| {
                    let mut cand = p.clone();
                    crate::dd_sat::center_packing(&mut cand);
                    let ov0 = max_overlap(&cand.squares, 0.0);
                    let mut lbfgs = crate::lbfgs::Lbfgs::new(10);
                    let l_est = measure_side(&cand);
                    let mut ctx = crate::slp::HighsCtx::new();
                    ctx.set_time_limit(8.0);
                    // Zero-inflation SLP path: try direct SLP first when ov0 <= 0.003!
                    let res = if ov0 <= 0.003 {
                        crate::slp::slp_compact_with_ctx(&mut ctx, &cand, clr, 28, 0.008, 1e-11)
                            .or_else(|| {
                                let c1 = crate::polish::coarse_untangle(&cand, &mut lbfgs, l_est + 0.012, 220);
                                crate::slp::slp_compact_with_ctx(&mut ctx, &c1, clr, 24, 0.012, 1e-11)
                            })
                            .or_else(|| {
                                let c2 = crate::polish::coarse_untangle(&cand, &mut lbfgs, l_est + 0.030, 280);
                                crate::slp::slp_compact_with_ctx(&mut ctx, &c2, clr, 24, 0.018, 1e-11)
                            })?
                    } else {
                        let c1 = crate::polish::coarse_untangle(&cand, &mut lbfgs, l_est + 0.012, 220);
                        crate::slp::slp_compact_with_ctx(&mut ctx, &c1, clr, 24, 0.012, 1e-11)
                            .or_else(|| {
                                let c2 = crate::polish::coarse_untangle(&cand, &mut lbfgs, l_est + 0.030, 280);
                                crate::slp::slp_compact_with_ctx(&mut ctx, &c2, clr, 24, 0.018, 1e-11)
                            })?
                    };
                    let final_res = if res.l_side < *cur_l + 2e-3 {
                        crate::slp::slp_compact_with_ctx(&mut ctx, &res.packing, clr, 18, 1e-3, 1e-12)
                            .unwrap_or(res)
                    } else {
                        res
                    };
                    Some((*n, *cur_l, final_res.l_side, src.clone(), final_res.packing))
                })
                .collect();

            let mut best_by_n: BTreeMap<usize, (f64, f64, String, Packing)> = BTreeMap::new();
            let mut best_noncur_by_n: BTreeMap<usize, (f64, f64, String)> = BTreeMap::new();
            for (n, cur_l, fl, src, p) in results {
                let entry = best_by_n.entry(n).or_insert((cur_l, f64::INFINITY, String::new(), p.clone()));
                if fl < entry.1 {
                    entry.1 = fl;
                    entry.2 = src.clone();
                    entry.3 = p;
                }
                if !src.contains("cur_") {
                    let nc = best_noncur_by_n.entry(n).or_insert((cur_l, f64::INFINITY, String::new()));
                    if fl < nc.1 {
                        nc.1 = fl;
                        nc.2 = src;
                    }
                }
            }
            for (n, (cur_l, best_l, src, p)) in best_by_n {
                let delta = best_l - cur_l;
                if delta < -1e-11 {
                    let cand = p.to_candidate_record_verbatim(&format!("gpu_slp_{}", src));
                    append_candidate_jsonl(&out_jsonl, &cand)?;
                    eprintln!("[gpu-slp WIN n={:4}] {:.12} -> {:.12} (delta={:+.3e}) via {}", n, cur_l, best_l, delta, src);
                    total_wins += 1;
                } else {
                    eprintln!("[gpu-slp miss n={:4}] cur={:.8} best_slp={:.8} (gap={:+.3e}) via {}", n, cur_l, best_l, delta, src);
                }
                if let Some((nc_cur, nc_best, nc_src)) = best_noncur_by_n.get(&n) {
                    eprintln!("[gpu-slp noncur n={:4}] cur={:.8} best_slp={:.8} (gap={:+.3e}) via {}", n, nc_cur, nc_best, nc_best - nc_cur, nc_src);
                }
            }
            println!(
                "slp-compact-jsonl: in={} tried={} wins={} dt={:.2}s",
                total_in,
                work.len(),
                total_wins,
                t0.elapsed().as_secs_f64()
            );
        }
        Command::FaultDp {
            store,
            extra_csvs,
            ns,
            near_margin,
            top_k,
            stretch_top,
            threads,
            out_jsonl,
        } => {
            let target_ns = match ns {
                Some(spec) => parse_ns(&spec)?,
                None => (15..=1000).collect(),
            };
            run_fault_dp(
                &store,
                extra_csvs.as_deref(),
                &target_ns,
                near_margin,
                top_k,
                stretch_top,
                threads,
                &out_jsonl,
            )?;
        }
        Command::BandFactory {
            store,
            extra_csvs,
            ns,
            out_jsonl,
            near_margin,
            top_k,
            stretch_synth,
            skip_whole,
            skip_dp,
            threads,
            clearance,
        } => {
            let target_ns = if ns.trim() == "gaps" {
                (200..=1000).collect()
            } else {
                parse_ns(&ns)?
            };
            run_band_factory(
                &store,
                extra_csvs.as_deref(),
                &target_ns,
                near_margin,
                top_k,
                stretch_synth,
                skip_whole,
                skip_dp,
                threads,
                clearance,
                &out_jsonl,
            )?;
        }
        Command::FqAlm {
            store,
            ns,
            seconds_per_n,
            out_jsonl,
            threads,
            seed,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            for (i, n) in target_ns.into_iter().enumerate() {
                run_fq_alm_search(
                    &store,
                    n,
                    seconds_per_n,
                    threads,
                    seed.wrapping_add(i as u64 * 97),
                    clearance,
                    &out_jsonl,
                )?;
            }
        }
        Command::BandSeeds {
            store,
            n,
            l_target,
            num_seeds,
            out_bin,
            out_meta,
        } => {
            run_band_seeds(&store, n, l_target, num_seeds, &out_bin, out_meta.as_deref())?;
        }
        Command::GraftMilp {
            store,
            ns,
            out_jsonl,
            threads,
            ov_tol,
            l_headroom,
            max_milp_per_n,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_graft_milp(
                &store,
                &target_ns,
                ov_tol,
                l_headroom,
                max_milp_per_n,
                threads,
                clearance,
                &out_jsonl,
            )?;
        }
        Command::Forge {
            store,
            pub_best,
            ns,
            mode,
            steps,
            max_slp,
            out_jsonl,
            export_smlt,
            threads,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_forge(
                &store,
                &pub_best,
                &target_ns,
                &mode,
                steps,
                max_slp,
                threads,
                clearance,
                export_smlt.as_deref(),
                &out_jsonl,
            )?;
        }
        Command::ObliqueStretch {
            store,
            ns,
            out_jsonl,
            threads,
            ov_tol,
            max_milp,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_oblique_stretch(
                &store,
                &target_ns,
                ov_tol,
                max_milp,
                threads,
                clearance,
                &out_jsonl,
            )?;
        }
        Command::WindowCap {
            store,
            ns,
            out_jsonl,
            threads,
            max_need,
            max_seeds,
            clearance,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_window_cap(
                &store,
                &target_ns,
                max_need,
                max_seeds,
                threads,
                clearance,
                &out_jsonl,
            )?;
        }
        Command::CavitySeeds {
            store,
            pub_best,
            n,
            num_cavities,
            wipe_only,
            out_bin,
        } => {
            run_cavity_seeds(&store, &pub_best, n, num_cavities, wipe_only, &out_bin)?;
        }
        Command::WindowCavities {
            store,
            pub_best,
            n,
            num_cavities,
            out_bin,
        } => {
            run_window_cavities(&store, &pub_best, n, num_cavities, &out_bin)?;
        }
        Command::PatchTransfer {
            library,
            store,
            n,
            top_k,
            max_match_err,
            threads,
            clearance,
            out_jsonl,
        } => {
            run_patch_transfer(
                &library,
                &store,
                n,
                top_k,
                max_match_err,
                threads,
                clearance,
                &out_jsonl,
            )?;
        }
        Command::ShearForge {
            store,
            ns,
            out_jsonl,
            threads,
            max_milp,
            max_relax,
            l_margin,
            clearance,
            export_smlt,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_shear_forge(
                &store,
                &target_ns,
                max_milp,
                max_relax,
                l_margin,
                threads,
                clearance,
                export_smlt.as_deref(),
                &out_jsonl,
            )?;
        }
        Command::FamilyScale {
            store,
            ns,
            max_relax,
            threads,
            clearance,
            out_jsonl,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_family_scale(&store, &target_ns, max_relax, threads, clearance, &out_jsonl)?;
        }
        Command::RfomFull {
            store,
            n,
            max_voids,
            max_drops,
            max_teleports,
            blind_only_grow,
            threads,
            clearance,
            out_jsonl,
        } => {
            run_rfom_full(
                &store,
                n,
                max_voids,
                max_drops,
                max_teleports,
                blind_only_grow,
                threads,
                clearance,
                &out_jsonl,
            )?;
        }
        Command::RfomCavities {
            store,
            pub_best,
            n,
            num_cavities,
            out_bin,
        } => {
            run_rfom_cavities(&store, &pub_best, n, num_cavities, &out_bin)?;
        }
        Command::PeriodicCompact {
            in_bin,
            out_json,
            threads,
        } => {
            run_periodic_compact(&in_bin, &out_json, threads)?;
        }
        Command::PeriodicPromote {
            atlas,
            store,
            pub_best,
            ns,
            out_cav_dir,
            threads,
        } => {
            let target_ns = parse_ns(&ns)?;
            run_periodic_promote(&atlas, &store, &pub_best, &target_ns, &out_cav_dir, threads)?;
        }
        Command::RectForgePromote {
            in_bin,
            store,
            target_n,
            copies,
            u_cols,
            k_rows,
            w_tgt,
            out_jsonl,
            threads,
            clearance,
            skip_rect,
        } => {
            run_rect_forge_promote(
                &in_bin,
                &store,
                target_n,
                copies,
                u_cols,
                k_rows,
                w_tgt,
                threads,
                clearance,
                skip_rect,
                &out_jsonl,
            )?;
        }
    }
    Ok(())
}
