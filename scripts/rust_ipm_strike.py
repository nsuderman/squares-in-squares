#!/usr/bin/env python3
"""Systematic 6-engine HiGHS IPM-SLP Rust v2 strike orchestrator.

Stages:
  1: slp-polish     (Top 50 biggest-gap puzzles)
  2: surgery        (Oblique-ribbon period surgery: 962->901->842->785, 962->842)
  3: donor-transfer (Cross-k band-gadget transfer for top gap pairs)
  4: band-search    (Parametric twin-boundary 1B/2B search)
  5: transfer+insert ((n+1)->n screened removal + (n-1)->n void insertion)
  6: hopper         (KKT Force-Guided Wider-Move Hopper)

Every stage dual-route verifies wins (`require_float64_roundtrip=True`, aborts if
`invalid > 0`), cascades via `closure`, and exports `submissions/latest.csv`.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from squares.store import BestStore, DEFAULT_STORE_DIR
from gpu_top50_campaign import RUST_BIN, SCRATCH, TOP50_SCORE, _fmt_dur, _gpu_env, format_progress_bar


def _top_gap_ns(store: BestStore, k: int = 50) -> list[int]:
    gap_csv = SCRATCH / "gap_table.csv"
    rows = []
    with gap_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gs = float(r["gap_score"])
            if gs > 1e-6:
                rows.append((gs, int(r["n"])))
    rows.sort(reverse=True)
    return [n for _, n in rows[:k]]


def _run_cmd(cmd: list[str], label: str) -> str:
    res = subprocess.run(cmd, env=_gpu_env(), capture_output=True, text=True)
    out_parts = []
    if res.stdout.strip():
        out_parts.append(res.stdout.strip())
    if res.stderr.strip():
        out_parts.append(res.stderr.strip())
    combined = "\n".join(out_parts)
    if combined:
        print(combined, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"[{label}] failed with rc={res.returncode}")
    return combined


def _ingest_and_cascade(stage: str, store: BestStore, out_jsonl: Path) -> tuple[int, float]:
    if not out_jsonl.exists() or out_jsonl.stat().st_size == 0:
        return 0, 0.0
    rep = store.ingest_jsonl(out_jsonl, workers=16, require_float64_roundtrip=True)
    acc = int(rep["accepted"])
    dscore = float(rep["delta_score"])
    print(
        f"[{stage}] Dual-route ingest: accepted={acc} invalid={rep['invalid']} "
        f"delta_score={dscore:+.3e} total={rep['total_score']:.10f}",
        flush=True,
    )
    if rep["invalid"] > 0:
        raise RuntimeError(f"ABORT: [{stage}] invalid={rep['invalid']} during dual-route ingest!")
    if acc > 0:
        c_jsonl = SCRATCH / f"ipm_{stage}_closure.jsonl"
        if c_jsonl.exists():
            c_jsonl.unlink()
        _run_cmd(
            [str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)],
            f"{stage}_closure",
        )
        if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
            crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
            acc += int(crep["accepted"])
            dscore += float(crep["delta_score"])
            print(
                f"[{stage}] Closure cascade: accepted={crep['accepted']} invalid={crep['invalid']} "
                f"delta_score={crep['delta_score']:+.3e} total={crep['total_score']:.10f}",
                flush=True,
            )
            if crep["invalid"] > 0:
                raise RuntimeError(f"ABORT: [{stage}] closure invalid={crep['invalid']}!")
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")
    return acc, dscore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--threads", type=int, default=24)
    args = ap.parse_args()

    wanted = {int(x.strip()) for x in args.stages.split(",") if x.strip()}
    SCRATCH.mkdir(parents=True, exist_ok=True)
    store = BestStore(DEFAULT_STORE_DIR)
    bin_s = str(RUST_BIN)
    store_s = str(DEFAULT_STORE_DIR)
    thr_s = str(args.threads)

    t_all = time.time()
    summary: list[tuple[str, float, int, float, float]] = []
    ordered = sorted(wanted)
    total_stages = len(ordered)

    def _finish_stage(idx: int, name: str, t0: float, out_jsonl: Path) -> None:
        acc, dsc = _ingest_and_cascade(name, store, out_jsonl)
        dt = time.time() - t0
        cur_sc = store.summary()["total_score"]
        summary.append((name, dt, acc, dsc, cur_sc))
        print(
            format_progress_bar(idx, total_stages, time.time() - t_all, acc, cur_sc, width=20),
            flush=True,
        )

    for si, st in enumerate(ordered, 1):
        t0 = time.time()
        if st == 1:
            name = "slp-polish"
            top50 = _top_gap_ns(store, 50)
            out_j = SCRATCH / "ipm_s1_polish.jsonl"
            if out_j.exists():
                out_j.unlink()
            print(f"\n================ STAGE 1: slp-polish (Top {len(top50)} gaps) ================", flush=True)
            _run_cmd(
                [bin_s, "slp-polish", "--store", store_s, "--ns", ",".join(map(str, top50)), "--out-jsonl", str(out_j), "--threads", thr_s],
                name,
            )
            _finish_stage(si, name, t0, out_j)

        elif st == 2:
            name = "surgery"
            pairs = [(962, 901), (901, 842), (842, 785), (962, 842)]
            out_j = SCRATCH / "ipm_s2_surgery.jsonl"
            if out_j.exists():
                out_j.unlink()
            print(f"\n================ STAGE 2: surgery ({len(pairs)} pairs) ================", flush=True)
            for pi, (fr, to) in enumerate(pairs, 1):
                print(f"  [{pi}/{len(pairs)}] surgery {fr} -> {to}", flush=True)
                _run_cmd(
                    [bin_s, "surgery", "--store", store_s, "--from", str(fr), "--to", str(to), "--seconds", "10", "--out-jsonl", str(out_j), "--threads", thr_s],
                    f"{name}_{fr}_{to}",
                )
            _finish_stage(si, name, t0, out_j)

        elif st == 3:
            name = "donor-transfer"
            pairs = [
                (976, 797), (976, 914), (688, 797), (973, 685), (973, 853),
                (972, 738), (972, 851), (918, 979), (684, 585), (260, 229),
            ]
            out_j = SCRATCH / "ipm_s3_donor.jsonl"
            if out_j.exists():
                out_j.unlink()
            print(f"\n================ STAGE 3: donor-transfer ({len(pairs)} pairs) ================", flush=True)
            for pi, (dn, tg) in enumerate(pairs, 1):
                print(f"  [{pi}/{len(pairs)}] donor {dn} -> {tg}", flush=True)
                _run_cmd(
                    [bin_s, "donor-transfer", "--store", store_s, "--donor", str(dn), "--target", str(tg), "--seconds", "8", "--out-jsonl", str(out_j), "--threads", thr_s],
                    f"{name}_{dn}_{tg}",
                )
            _finish_stage(si, name, t0, out_j)

        elif st == 4:
            name = "band-search"
            ns = "797,979,585,685,914,632,738,851,401,229"
            out_j = SCRATCH / "ipm_s4_band.jsonl"
            if out_j.exists():
                out_j.unlink()
            print(f"\n================ STAGE 4: band-search ({ns}) ================", flush=True)
            _run_cmd(
                [bin_s, "band-search", "--store", store_s, "--ns", ns, "--mode", "both", "--seconds-per-n", "8", "--out-jsonl", str(out_j), "--threads", thr_s],
                name,
            )
            _finish_stage(si, name, t0, out_j)

        elif st == 5:
            name = "transfer+insert"
            targets = [229, 401, 585, 632, 685, 797]
            out_j = SCRATCH / "ipm_s5_transfer.jsonl"
            if out_j.exists():
                out_j.unlink()
            print(f"\n================ STAGE 5: transfer & insert ({targets}) ================", flush=True)
            for ti, n in enumerate(targets, 1):
                print(f"  [{ti}/{len(targets)}] transfer/insert n={n}", flush=True)
                _run_cmd(
                    [bin_s, "transfer", "--store", store_s, "--n", str(n), "--max-candidates", "80", "--hopper-seconds", "10", "--out-jsonl", str(out_j), "--threads", thr_s],
                    f"transfer_{n}",
                )
                _run_cmd(
                    [bin_s, "insert", "--store", store_s, "--n", str(n), "--out-jsonl", str(out_j), "--threads", thr_s],
                    f"insert_{n}",
                )
            _finish_stage(si, name, t0, out_j)

        elif st == 6:
            name = "hopper"
            targets = [229, 401, 585, 632, 685, 797]
            out_j = SCRATCH / "ipm_s6_hopper.jsonl"
            if out_j.exists():
                out_j.unlink()
            print(f"\n================ STAGE 6: hopper ({targets}) ================", flush=True)
            for hi, n in enumerate(targets, 1):
                print(f"  [{hi}/{len(targets)}] hopper n={n} (20s)", flush=True)
                _run_cmd(
                    [bin_s, "hopper", "--store", store_s, "--n", str(n), "--seconds", "20", "--out-jsonl", str(out_j), "--threads", thr_s],
                    f"hopper_{n}",
                )
            _finish_stage(si, name, t0, out_j)

    print("\n================ IPM STRIKE SUMMARY ================", flush=True)
    print(f"{'stage':<18s} {'elapsed':>8s} {'accepted':>8s} {'delta_score':>13s} {'total_score':>15s} {'gap_Top50':>11s}", flush=True)
    tot_acc = 0
    tot_dsc = 0.0
    for name, dt, acc, dsc, sc in summary:
        tot_acc += acc
        tot_dsc += dsc
        print(f"{name:<18s} {_fmt_dur(dt):>8s} {acc:8d} {dsc:+13.3e} {sc:15.10f} {sc - TOP50_SCORE:+11.6f}", flush=True)
    final_sc = store.summary()["total_score"]
    print(
        f"{'TOTAL':<18s} {_fmt_dur(time.time() - t_all):>8s} {tot_acc:8d} {tot_dsc:+13.3e} {final_sc:15.10f} {final_sc - TOP50_SCORE:+11.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
