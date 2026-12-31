# Third-Party Notices

This repository incorporates or references the following third-party works:

## `third_party/evand_packer/`
- **Source:** [`evand/square-packing`](https://github.com/evand/square-packing) by Evan Daniel
- **License:** MIT License (full license text preserved in [`third_party/evand_packer/LICENSE`](third_party/evand_packer/LICENSE))
- **Usage:** Provides the Rust `fq` (smooth separating-line PHR/ALM + LP polish), `anneal` (localized rounded-square MC & GLS shrink-teleport), and `harden` (soft-to-rigid momentum dynamics) binaries invoked via `src/squares/fq_bridge.py`.

## `reference/official_metric.py`
- **Source:** Official Kaggle **Squares in Squares** competition evaluation metric (`metric_squares_in_squares.ipynb`).
- **Usage:** Retained verbatim to guarantee exact interval-arithmetic certification (`mpmath.iv`, precision escalating `50 -> 100 -> 200 -> 500` decimal digits) before any candidate packing enters `solutions/best/`.
