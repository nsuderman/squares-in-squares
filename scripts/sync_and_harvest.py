#!/usr/bin/env python3
"""Pillar 1: Sync today's latest public Kaggle releases + immediate hopper/IPM-SLP harvest.

Downloads latest submission.csv outputs from top public notebooks, dual-route
verifies every improving puzzle (`require_float64_roundtrip=True`), cascades via
`closure`, runs fresh-basin `hopper --seconds 25` + `slp-polish` on newly upgraded
puzzles, refreshes `scratch/gap_table.csv`, and exports `submissions/latest.csv`.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from squares.kaggle_api import api_get_json, download_url
from squares.store import BestStore, DEFAULT_STORE_DIR
from gpu_top50_campaign import RUST_BIN, SCRATCH, TOP50_SCORE, _fmt_dur, _gpu_env, format_progress_bar

SYNC_DIR = PROJECT_ROOT / "public_cache" / "submissions_sync"
KERNELS = [
    "jonathan1506/34-top-0-9-22-02245-fault-dp-fq-stretch",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-02268",
    "avazaku/370-squares-chasing-the-last-decimal",
    "proamari/anatomy-of-the-best-packings-lb-22-02268",
    "leoprovorov/room-for-one-more-lb-22-02268",
    "katsudonchan/road-to-48th-22-0227-squares-public-lab",
    "jonathan1506/40-top-1-0-22-02268-fault-dp-fq-stretch",
    "penguin069/squares-v27-verified-packings",
    "jonathan1506/175-top-4-5-22-04025-fault-dp-fq-stretch",
    "proamari/anatomy-of-the-best-packings-lb-22-04023",
    "leoprovorov/room-for-one-more-lb-22-04023",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04023",
    "jazivxt/boxed-in-sub",
    "prvsiyan/a-square-deal-research-to-verified-packings",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04030",
    "proamari/anatomy-of-the-best-packings-lb-22-04030",
    "jonathan1506/182-top-4-7-22-04030-fault-dp-fq-stretch",
    "leoprovorov/room-for-one-more-lb-22-04030",
    "katsudonchan/road-to-55th-22-0403-squares-public-lab",
    "jonathan1506/squares-in-squares-how-my-packings-are-built",
    "jonathan1506/183-top-4-7-22-04033-fault-dp-fq-stretch",
    "proamari/anatomy-of-the-best-packings-lb-22-04033",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04033",
    "leoprovorov/room-for-one-more-lb-22-04033",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04035",
    "dosssi4nzk/how-to-hit-22-04036-verified-squares-in-squares",
    "leoprovorov/room-for-one-more-lb-22-04036",
    "proamari/anatomy-of-the-best-packings-lb-22-04036",
    "jonathan1506/171-top-4-4-22-04036-fault-dp-fq-stretch",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04036",
    "leoprovorov/room-for-one-more-lb-22-04039",
    "proamari/anatomy-of-the-best-packings-lb-22-04039",
    "jonathan1506/163-top-4-2-22-04039-fault-dp-fq-stretch",
    "emanuelemiranda/squares-in-squares-check-repair-merge-22-0405",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04073",
    "avazaku/851-squares-what-half-steps-leave-behind",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04126",
    "jonathan1506/177-top-4-6-22-04126-fault-dp-fq-stretch",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04142",
    "jonathan1506/174-top-4-5-22-04142-fault-dp-fq-stretch",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04145",
    "jonathan1506/164-top-4-3-22-04145-fault-dp-fq-stretch",
    "alikarbala/merge-and-polish-from-kaggle-and-githubs",
    "emanuelemiranda/squares-in-squares-check-repair-merge-22-0415",
    "jonathan1506/183-top-4-8-22-04170-fault-dp-fq-stretch",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04171",
    "akibshaikh07/squares-in-squares-22-041708-contact-search",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04177",
    "leoprovorov/room-for-one-more-lb-22-04177",
    "proamari/anatomy-of-the-best-packings-lb-22-04219",
    "jonathan1506/159-top-4-1-22-04203-fault-dp-fq-stretch",
    "avazaku/405-squares-let-square-133-turn",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04240",
    "leoprovorov/room-for-one-more-lb-22-04240",
    "proamari/anatomy-of-the-best-packings-lb-22-04240",
    "samanyu1808/sis-submit-v2-certified-search",
    "avazaku/858-squares-one-long-lp-run-or-three-short-ones",
    "jonathan1506/169-top-4-4-22-04306-fault-dp-fq-stretch",
    "kmmmvs/squares-public-merge-daily-261231",
    "lucifer19/think-select-reclose",
    "alessandrodaldossi/a-few-hints-from-1000-square-packings",
    "sameershaikh27/squares-in-squares-contact-force-hopper-lab",
    "akibshaikh07/squares-in-squares-1-000-boxes-pictures-first",
    "akibshaikh07/squares-in-squares-22-043843-contact-search",
    "goodpjw2008/squares-in-squares-hopper-records-lb-22-04384",
    "leoprovorov/room-for-one-more-lb-22-04384",
    "proamari/anatomy-of-the-best-packings-lb-22-04385",
    "jonathan1506/155-top-4-1-22-04389-fault-dp-fq-stretch",
    "seddiktrk/squares-in-squares-best-packings",
]


def _download_best_csv(ref: str, dest: Path) -> Path | None:
    user, slug = ref.split("/")
    try:
        info = api_get_json(f"kernels/output?userName={user}&kernelSlug={slug}")
    except Exception as e:
        print(f"  [skip] {ref}: output list error: {e}", flush=True)
        return None
    files = info.get("files", [])
    pick = None
    for f in files:
        fn = f.get("fileName", "")
        if fn == "submission.csv" and f.get("url"):
            pick = f
            break
    if pick is None:
        for f in files:
            fn = f.get("fileName", "")
            if fn.endswith(".csv") and "detail" not in fn.lower() and f.get("url"):
                pick = f
                break
    if pick is None:
        print(f"  [skip] {ref}: no CSV output ({[f.get('fileName') for f in files][:5]})", flush=True)
        return None
    try:
        download_url(pick["url"], dest, auth=False, timeout=180)
        return dest
    except Exception as e:
        print(f"  [skip] {ref}: download error: {e}", flush=True)
        return None


def refresh_gap_table(store: BestStore) -> None:
    best_path = PROJECT_ROOT / "public_cache" / "jonathan1506" / "joegun-squares-packings" / "best.json"
    if not best_path.exists():
        print("  [warn] best.json missing; leaving gap_table.csv unchanged", flush=True)
        return
    best_json = json.loads(best_path.read_text(encoding="utf-8"))
    per_puzzle_best = {n: float(best_json[n - 1]) for n in range(1, 1001)}
    puzzles_meta = store.manifest["puzzles"]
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
        l_next = float(puzzles_meta[str(n + 1)]["L_str"]) if n < 1000 else float("nan")
        rows.append({
            "n": n,
            "k": k,
            "rem": rem,
            "L_ours": l_ours,
            "L_board": l_board,
            "gap_L": gap_l,
            "score_ours": sc_ours,
            "score_board": sc_board,
            "gap_score": gap_sc,
            "step_to_next": (l_next - l_ours) if n < 1000 else float("nan"),
            "frac_L": l_ours - math.floor(l_ours),
            "source": meta["source"],
        })
    gap_csv = SCRATCH / "gap_table.csv"
    with gap_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def discover_kernels(fallback: list[str], page_size: int = 25) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    try:
        ks = api_get_json(f"kernels/list?competition=squares-in-squares&sortBy=scoreAscending&pageSize={page_size}")
        for k in ks:
            ref = str(k.get("ref", "")).strip()
            if ref and "/" in ref and ref not in seen:
                seen.add(ref)
                found.append(ref)
    except Exception as e:
        print(f"  [warn] dynamic kernel discovery failed ({e}); using fallback list", flush=True)
    for ref in fallback:
        if ref not in seen:
            seen.add(ref)
            found.append(ref)
    return found


def main() -> int:
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    kernels = discover_kernels(KERNELS, page_size=25)
    store = BestStore(DEFAULT_STORE_DIR)
    start_score = store.summary()["total_score"]
    t0 = time.time()

    print(
        f"================ PILLAR 1: SYNC & HARVEST ({len(kernels)} kernels, start={start_score:.10f}, gap Top50={start_score - TOP50_SCORE:+.6f}) ================",
        flush=True,
    )

    downloaded = 0
    accepted_sync = 0
    fresh_gains: dict[int, float] = {}

    for ki, ref in enumerate(kernels, 1):
        user, slug = ref.split("/")
        dest = SYNC_DIR / f"{user}__{slug}.csv"
        p = _download_best_csv(ref, dest)
        if p is not None:
            downloaded += 1
            before = {k: v["L_str"] for k, v in store.manifest["puzzles"].items()}
            rep = store.ingest_csv(
                p,
                source=f"sync_{user}",
                workers=24,
                prefilter_current=True,
                prefilter_tol=-1e-12,
                require_float64_roundtrip=True,
            )
            acc = int(rep["accepted"])
            accepted_sync += acc
            print(
                f"  [{ki:2d}/{len(kernels)}] {ref}: verified={rep['verified']} skipped={rep['skipped_prefilter']} "
                f"accepted={acc} invalid={rep['invalid']} delta={rep['delta_score']:+.3e} total={rep['total_score']:.10f}",
                flush=True,
            )
            if rep["invalid"] > 0:
                print(f"    [warn] skipped {rep['invalid']} invalid rows from {ref}: {rep.get('invalid_examples', [])[:2]}", flush=True)
            if acc > 0:
                for k, v in store.manifest["puzzles"].items():
                    if v["L_str"] != before.get(k):
                        n = int(k)
                        gain = float(Decimal(before[k]) - Decimal(v["L_str"]))
                        fresh_gains[n] = max(fresh_gains.get(n, 0.0), gain)
        print(format_progress_bar(ki, len(kernels), time.time() - t0, accepted_sync, store.summary()["total_score"]), flush=True)

    # Run closure cascade after sync
    accepted_closure = 0
    if accepted_sync > 0:
        c_jsonl = SCRATCH / "sync_closure1.jsonl"
        if c_jsonl.exists():
            c_jsonl.unlink()
        subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c_jsonl)], env=_gpu_env())
        if c_jsonl.exists() and c_jsonl.stat().st_size > 0:
            crep = store.ingest_jsonl(c_jsonl, workers=16, require_float64_roundtrip=True)
            if crep["invalid"] > 0:
                raise RuntimeError(f"ABORT: sync closure invalid={crep['invalid']}")
            accepted_closure += int(crep["accepted"])
            print(f"[sync closure] accepted={crep['accepted']} delta={crep['delta_score']:+.3e} total={crep['total_score']:.10f}", flush=True)

    # Fresh-basin harvest on top 12 newly improved puzzles (by dScore = gain / sqrt(n))
    accepted_harvest = 0
    if fresh_gains:
        fresh_ns = [n for n, _ in sorted(fresh_gains.items(), key=lambda kv: -(kv[1] / math.sqrt(kv[0])))[:12]]
        (SCRATCH / "last_synced_ns.json").write_text(json.dumps(sorted(fresh_gains.keys())), encoding="utf-8")
        print(f"\n--- Fresh-basin harvest (45s hopper) on top {len(fresh_ns)}/{len(fresh_gains)} newly synced puzzles: {fresh_ns} ---", flush=True)
        h_jsonl = SCRATCH / "sync_harvest_hopper.jsonl"
        p_jsonl = SCRATCH / "sync_harvest_polish.jsonl"
        for jf in (h_jsonl, p_jsonl):
            if jf.exists():
                jf.unlink()
        for hi, n in enumerate(fresh_ns, 1):
            r = subprocess.run(
                [str(RUST_BIN), "hopper", "--store", str(DEFAULT_STORE_DIR), "--n", str(n), "--seconds", "45", "--out-jsonl", str(h_jsonl), "--threads", "24"],
                env=_gpu_env(),
                capture_output=True,
                text=True,
            )
            if r.stdout.strip():
                print(f"  [{hi:2d}/{len(fresh_ns)}] {r.stdout.strip()}", flush=True)
        if h_jsonl.exists() and h_jsonl.stat().st_size > 0:
            hrep = store.ingest_jsonl(h_jsonl, workers=16, require_float64_roundtrip=True)
            if hrep["invalid"] > 0:
                raise RuntimeError(f"ABORT: harvest hopper invalid={hrep['invalid']}")
            accepted_harvest += int(hrep["accepted"])
            print(f"[harvest hopper] accepted={hrep['accepted']} delta={hrep['delta_score']:+.3e}", flush=True)

        subprocess.run(
            [str(RUST_BIN), "slp-polish", "--store", str(DEFAULT_STORE_DIR), "--ns", ",".join(map(str, fresh_ns)), "--out-jsonl", str(p_jsonl), "--threads", "24"],
            env=_gpu_env(),
        )
        if p_jsonl.exists() and p_jsonl.stat().st_size > 0:
            prep = store.ingest_jsonl(p_jsonl, workers=16, require_float64_roundtrip=True)
            if prep["invalid"] > 0:
                raise RuntimeError(f"ABORT: harvest polish invalid={prep['invalid']}")
            accepted_harvest += int(prep["accepted"])
            print(f"[harvest polish] accepted={prep['accepted']} delta={prep['delta_score']:+.3e}", flush=True)

        if accepted_harvest > 0:
            c2 = SCRATCH / "sync_closure2.jsonl"
            if c2.exists():
                c2.unlink()
            subprocess.run([str(RUST_BIN), "closure", "--store", str(DEFAULT_STORE_DIR), "--out-jsonl", str(c2)], env=_gpu_env())
            if c2.exists() and c2.stat().st_size > 0:
                crep2 = store.ingest_jsonl(c2, workers=16, require_float64_roundtrip=True)
                if crep2["invalid"] > 0:
                    raise RuntimeError(f"ABORT: harvest closure invalid={crep2['invalid']}")
                accepted_closure += int(crep2["accepted"])
                print(f"[harvest closure] accepted={crep2['accepted']} delta={crep2['delta_score']:+.3e}", flush=True)

    refresh_gap_table(store)
    if accepted_sync + accepted_harvest + accepted_closure > 0:
        store.export_submission(PROJECT_ROOT / "submissions" / "latest.csv")

    end_score = store.summary()["total_score"]
    print(
        f"\nPILLAR 1 DONE in {_fmt_dur(time.time() - t0)} | downloaded={downloaded} "
        f"accepted_sync={accepted_sync} accepted_harvest={accepted_harvest} accepted_closure={accepted_closure} "
        f"delta_score={end_score - start_score:+.3e} total={end_score:.10f} (gap Top50: {end_score - TOP50_SCORE:+.6f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
