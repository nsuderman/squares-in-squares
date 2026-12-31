# Squares in Squares — Public Board & Gap Audit

Generated: `2026-12-29`

## 1. Scoreboard Snapshot

| Benchmark | Total Score | Δ vs Our Certified Store |
|---|---:|---:|
| Trivial grid baseline (`sample_submission.csv`) | `28.9376699166` | `+6.893826` |
| **Our certified merged public store (`solutions/best/`)** | **`22.0438435179`** | `0.000000` |
| Kaggle Leaderboard #200 | `22.0438435201` | `+0.000000` |
| Kaggle Leaderboard #150 | `22.0435599713` | `-0.000284` |
| Kaggle Leaderboard #100 | `22.0407796581` | `-0.003064` |
| Kaggle Leaderboard #50 | `22.0321402157` | `-0.011703` |
| Kaggle Leaderboard #10 | `22.0208109095` | `-0.023033` |
| **Kaggle Leaderboard #1 (Valentin Nikotin)** | **`22.0204661430`** | **`-0.023377`** |
| Per-puzzle LB composite (`joegun/best.json`) | `22.0204661045` | `-0.023377` |

- **Puzzles certified in `solutions/best/`:** `1000 / 1000`
- **Behind per-puzzle LB composite (`gap > 1e-9`):** `267` puzzles (sum positive gap = `0.023377`)
- **Ahead of `joegun/best.json` snapshot:** `0` puzzles
- **Monotonicity violations (`L(n) > L(n+1)`):** `0`

## 2. Public Submissions Ingested (Monotonic + `official_metric.py` Certified)

| Source | Rows/Puzzles | Verified | Accepted | Invalid | Store Score After |
|---|---:|---:|---:|---:|---:|
| `goodpjw2008/hopper-records` | 1000 | 1000 | 1000 | 0 | 22.0438435179 |
| `leoprovorov/room-for-one-more` | 1000 | 996 | 327 | 0 | 22.0438435179 |
| `proamari/anatomy-of-best` | 1000 | 992 | 116 | 0 | 22.0438435179 |
| `jonathan1506/fault-dp-fq-stretch` | 1000 | 984 | 0 | 0 | 22.0438435179 |
| `jinusun/bank-merge-hopper` | 1000 | 984 | 10 | 0 | 22.0438435179 |

### Per-Puzzle Source Attribution (`solutions/best/`)

| Source | Best Puzzles Owned |
|---|---:|
| `goodpjw2008/hopper-records` | 604 |
| `leoprovorov/room-for-one-more` | 274 |
| `proamari/anatomy-of-best` | 112 |
| `jinusun/bank-merge-hopper` | 10 |

## 3. Gap Breakdown by `n` Band

| Band | Puzzles | Behind Board | Sum Positive Gap | Share |
|---|---:|---:|---:|---:|
| 1–50 | 50 | 0 | 0.000000 | 0.0% |
| 51–100 | 50 | 0 | 0.000000 | 0.0% |
| 101–250 | 150 | 3 | 0.000488 | 2.1% |
| 251–500 | 250 | 55 | 0.005379 | 23.0% |
| 501–750 | 250 | 93 | 0.008087 | 34.6% |
| 751–1000 | 250 | 116 | 0.009422 | 40.3% |

## 4. Gap Breakdown by Remainder Class (`n - floor(sqrt(n))^2`)

| Class | Puzzles | Behind Board | Sum Positive Gap | Share |
|---|---:|---:|---:|---:|
| `k^2 + 6..k` | 351 | 198 | 0.019466 | 83.3% |
| `k^2 + 1` | 31 | 13 | 0.001331 | 5.7% |
| `k^2 + k+1..mid` | 385 | 39 | 0.001251 | 5.4% |
| `k^2 + 3..5` | 89 | 12 | 0.001078 | 4.6% |
| `k^2 + 2` | 31 | 5 | 0.000251 | 1.1% |
| `k^2 (exact)` | 31 | 0 | 0.000000 | 0.0% |
| `(k+1)^2 - 1..3` | 82 | 0 | 0.000000 | 0.0% |

## 5. Top 50 Highest-Gap Puzzles vs Per-Puzzle LB (`joegun/best.json`)

| n | Form | L_ours | L_board | ΔL | Δscore | L(n+1)-L(n) | Source |
|---:|---|---:|---:|---:|---:|---:|---|
| 797 | 28²+13 | 28.72812090 | 28.71671714 | 0.011404 | 4.039421e-04 | 0.008119 | proamari/anatomy-of-best |
| 585 | 24²+9 | 24.69741180 | 24.68808527 | 0.009327 | 3.856043e-04 | 0.009695 | proamari/anatomy-of-best |
| 685 | 26²+9 | 26.68135768 | 26.67128546 | 0.010072 | 3.848396e-04 | 0.005366 | proamari/anatomy-of-best |
| 914 | 30²+14 | 30.72039457 | 30.70947737 | 0.010917 | 3.611088e-04 | 0.011366 | leoprovorov/room-for-one-more |
| 979 | 31²+18 | 31.76466341 | 31.75367595 | 0.010987 | 3.511608e-04 | 0.005872 | proamari/anatomy-of-best |
| 632 | 25²+7 | 25.63703693 | 25.62860367 | 0.008433 | 3.354569e-04 | 0.019817 | leoprovorov/room-for-one-more |
| 229 | 15²+4 | 15.64981808 | 15.64474799 | 0.005070 | 3.350409e-04 | 0.033109 | proamari/anatomy-of-best |
| 738 | 27²+9 | 27.66549237 | 27.65697007 | 0.008522 | 3.137100e-04 | 0.018651 | leoprovorov/room-for-one-more |
| 401 | 20²+1 | 20.53223147 | 20.52613533 | 0.006096 | 3.044267e-04 | 0.003302 | proamari/anatomy-of-best |
| 851 | 29²+10 | 29.66282997 | 29.65418541 | 0.008645 | 2.963318e-04 | 0.014404 | goodpjw2008/hopper-records |
| 449 | 21²+8 | 21.70674427 | 21.70052443 | 0.006220 | 2.935324e-04 | 0.017628 | leoprovorov/room-for-one-more |
| 584 | 24²+8 | 24.67663630 | 24.66990852 | 0.006728 | 2.783975e-04 | 0.020775 | leoprovorov/room-for-one-more |
| 410 | 20²+10 | 20.76271259 | 20.75717694 | 0.005536 | 2.733864e-04 | 0.011457 | leoprovorov/room-for-one-more |
| 853 | 29²+12 | 29.69549644 | 29.68756032 | 0.007936 | 2.717276e-04 | 0.010386 | leoprovorov/room-for-one-more |
| 901 | 30²+1 | 30.50124139 | 30.49316532 | 0.008076 | 2.690529e-04 | 0.012837 | goodpjw2008/hopper-records |
| 637 | 25²+12 | 25.74242651 | 25.73596340 | 0.006463 | 2.560778e-04 | 0.013082 | leoprovorov/room-for-one-more |
| 638 | 25²+13 | 25.75550823 | 25.74914858 | 0.006360 | 2.517808e-04 | 0.014552 | leoprovorov/room-for-one-more |
| 970 | 31²+9 | 31.63376910 | 31.62594683 | 0.007822 | 2.511582e-04 | 0.003020 | proamari/anatomy-of-best |
| 796 | 28²+12 | 28.70588235 | 28.69898016 | 0.006902 | 2.446419e-04 | 0.022239 | goodpjw2008/hopper-records |
| 538 | 23²+9 | 23.70588235 | 23.70032511 | 0.005557 | 2.395897e-04 | 0.018444 | proamari/anatomy-of-best |
| 793 | 28²+9 | 28.65142153 | 28.64473837 | 0.006683 | 2.373260e-04 | 0.018501 | leoprovorov/room-for-one-more |
| 636 | 25²+11 | 25.72466480 | 25.71874499 | 0.005920 | 2.347357e-04 | 0.017762 | leoprovorov/room-for-one-more |
| 856 | 29²+15 | 29.74158017 | 29.73497014 | 0.006610 | 2.259263e-04 | 0.008821 | goodpjw2008/hopper-records |
| 743 | 27²+14 | 27.74834962 | 27.74247602 | 0.005874 | 2.154813e-04 | 0.009134 | leoprovorov/room-for-one-more |
| 305 | 17²+16 | 17.94575584 | 17.94201131 | 0.003745 | 2.144110e-04 | 0.017142 | proamari/anatomy-of-best |
| 588 | 24²+12 | 24.75022630 | 24.74517738 | 0.005049 | 2.082139e-04 | 0.014531 | goodpjw2008/hopper-records |
| 799 | 28²+15 | 28.75030693 | 28.74447744 | 0.005829 | 2.062323e-04 | 0.014180 | leoprovorov/room-for-one-more |
| 690 | 26²+14 | 26.76073991 | 26.75536782 | 0.005372 | 2.045120e-04 | 0.013252 | leoprovorov/room-for-one-more |
| 842 | 29²+1 | 29.50124139 | 29.49534041 | 0.005901 | 2.033610e-04 | 0.017238 | goodpjw2008/hopper-records |
| 540 | 23²+11 | 23.74742180 | 23.74271513 | 0.004707 | 2.025429e-04 | 0.014115 | leoprovorov/room-for-one-more |
| 495 | 22²+11 | 22.75672835 | 22.75227771 | 0.004451 | 2.000414e-04 | 0.007764 | leoprovorov/room-for-one-more |
| 450 | 21²+9 | 21.72437271 | 21.72021026 | 0.004162 | 1.962196e-04 | 0.025752 | leoprovorov/room-for-one-more |
| 739 | 27²+10 | 27.68414361 | 27.67883064 | 0.005313 | 1.954406e-04 | 0.013951 | goodpjw2008/hopper-records |
| 303 | 17²+14 | 17.89930496 | 17.89592616 | 0.003379 | 1.941073e-04 | 0.018701 | goodpjw2008/hopper-records |
| 855 | 29²+14 | 29.72809081 | 29.72257374 | 0.005517 | 1.886797e-04 | 0.013489 | leoprovorov/room-for-one-more |
| 417 | 20²+17 | 20.89393759 | 20.89008483 | 0.003853 | 1.886705e-04 | 0.020023 | leoprovorov/room-for-one-more |
| 582 | 24²+6 | 24.62669160 | 24.62214853 | 0.004543 | 1.883161e-04 | 0.020078 | leoprovorov/room-for-one-more |
| 921 | 30²+21 | 30.80931480 | 30.80380012 | 0.005515 | 1.817148e-04 | 0.011983 | leoprovorov/room-for-one-more |
| 546 | 23²+17 | 23.83957665 | 23.83536233 | 0.004214 | 1.803562e-04 | 0.015411 | goodpjw2008/hopper-records |
| 492 | 22²+8 | 22.69256622 | 22.68858981 | 0.003976 | 1.792703e-04 | 0.014541 | proamari/anatomy-of-best |
| 754 | 27²+25 | 27.89880197 | 27.89399040 | 0.004812 | 1.752269e-04 | 0.008505 | goodpjw2008/hopper-records |
| 915 | 30²+15 | 30.73176075 | 30.72651717 | 0.005244 | 1.733476e-04 | 0.013374 | leoprovorov/room-for-one-more |
| 339 | 18²+15 | 18.89830010 | 18.89513076 | 0.003169 | 1.721348e-04 | 0.018194 | leoprovorov/room-for-one-more |
| 916 | 30²+16 | 30.74513428 | 30.73995958 | 0.005175 | 1.709767e-04 | 0.009964 | leoprovorov/room-for-one-more |
| 906 | 30²+6 | 30.59137815 | 30.58629390 | 0.005084 | 1.689127e-04 | 0.007423 | leoprovorov/room-for-one-more |
| 698 | 26²+22 | 26.87227752 | 26.86784808 | 0.004429 | 1.676569e-04 | 0.012068 | leoprovorov/room-for-one-more |
| 977 | 31²+16 | 31.73482025 | 31.72958378 | 0.005236 | 1.675295e-04 | 0.008975 | leoprovorov/room-for-one-more |
| 266 | 16²+10 | 16.82302875 | 16.82040088 | 0.002628 | 1.611252e-04 | 0.015787 | goodpjw2008/hopper-records |
| 420 | 20²+20 | 20.95627787 | 20.95297593 | 0.003302 | 1.611179e-04 | 0.010876 | leoprovorov/room-for-one-more |
| 800 | 28²+16 | 28.76448691 | 28.75995400 | 0.004533 | 1.602625e-04 | 0.014447 | leoprovorov/room-for-one-more |

## 6. Key Structural Gaps Noted in Public Intel (`joegun/gaps.json`)

- **n=797**: L=28.728121 vs best=28.716717 (ΔL=0.011404) — band at 24°
- **n=979**: L=31.764663 vs best=31.753676 (ΔL=0.010987) — 2 × band at 27°
- **n=914**: L=30.720395 vs best=30.709477 (ΔL=0.010917) — band at 19° + band at 26°
- **n=685**: L=26.681358 vs best=26.671285 (ΔL=0.010072) — band at 22° + band at 26°
- **n=585**: L=24.697412 vs best=24.688085 (ΔL=0.009327) — band at 22° + band at 35°
- **n=851**: L=29.662830 vs best=29.654185 (ΔL=0.008645) — 2 × band at 24°
- **n=738**: L=27.665492 vs best=27.656970 (ΔL=0.008522) — band at 24° + band at 28°
- **n=632**: L=25.637037 vs best=25.628604 (ΔL=0.008433) — band at 24° + band at 25°
- **n=901**: L=30.501241 vs best=30.493165 (ΔL=0.008076) — band at 23°
- **n=853**: L=29.695496 vs best=29.687560 (ΔL=0.007936) — band at 23°
- **n=970**: L=31.633769 vs best=31.625947 (ΔL=0.007822) — band at 25° + band at 24°
- **n=856**: L=29.742489 vs best=29.734970 (ΔL=0.007518) — band at 19°
- **n=796**: L=28.705882 vs best=28.698980 (ΔL=0.006902) — 2 × band at 23°
- **n=584**: L=24.676636 vs best=24.669909 (ΔL=0.006728) — band at 27°
- **n=793**: L=28.651422 vs best=28.644738 (ΔL=0.006683) — band at 24° + band at 25°

## 7. Algorithmic Findings from Public Leaders (`NOTES.md` & Top Notebooks)

1. **The `22.0438 -> 22.0204` gap (`~0.0234`) is dominated by:**
   - **Tilted-band / multi-band geometries** in large `n` (especially `n = 501..1000`, `band at 19°-27°`, `2 × band`), and `k^2 + 1` / `k^2 + 2` families where leaders beat the single-45°-block analytic bound (`f = 0.5`).
   - **Two-band layouts (`f = 0.6..0.97`, `n > 400`)** where **cluster/basin hopping** discovers new discrete contact basins (jumps of `5e-5` to `2e-4` in score at single `n` values like `n=654`, `n=695`, `n=740`, `n=992`).
2. **Highest-ROI moves demonstrated publicly:**
   - **Neighbour transfer + compaction (`n+1 -> n` removal):** Removing a near-band or wall-blocking square from `n+1` and compacting directly seeds major jumps (e.g., `n=654` from `n=655`, `n=992` from `n=993`, `n=694` from `n=695`).
   - **Closure / Window Peel:** Adding or removing an upright L-shaped border (`n ± (2*floor(L) + 1)`) propagates every `n=842` win immediately to `n=901, 962` (and vice versa).
   - **Contact LP / smooth continuous compaction polish:** Tightens existing basins by `1e-7` to `1e-5` once a good topology is found; crucial to keep strict positive clearance so `mpmath.iv` interval certification always passes.
3. **Full per-puzzle table:** [`scratch/gap_table.csv`](scratch/gap_table.csv).
