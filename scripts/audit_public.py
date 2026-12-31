#!/usr/bin/env python3
"""Download public leaderboard, metadata, and top public notebook submissions."""
from __future__ import annotations

import json
import urllib.error
from pathlib import Path

from squares.kaggle_api import (
    api_get_json,
    download_dataset_file,
    download_kernel_output,
    fetch_leaderboard,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "public_cache"


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Leaderboard
    lb_path = CACHE_DIR / "leaderboard.json"
    print("=== Fetching leaderboard ===")
    try:
        lb = fetch_leaderboard(page_size=200)
        lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")
        subs = lb.get("submissions", [])
        print(f"Saved {len(subs)} leaderboard entries to {lb_path}")
        for i, row in enumerate(subs[:10], 1):
            print(f"  #{i:2d} {row.get('teamName')}: {row.get('score')}")
    except Exception as exc:
        print(f"  ERR leaderboard: {exc}")

    # 2. Metadata files from joegun-squares-packings & goodpjw2008
    meta_targets = [
        ("jonathan1506", "joegun-squares-packings", "board.json"),
        ("jonathan1506", "joegun-squares-packings", "best.json"),
        ("jonathan1506", "joegun-squares-packings", "gaps.json"),
        ("jonathan1506", "joegun-squares-packings", "bands.json"),
        ("jonathan1506", "joegun-squares-packings", "ahead.json"),
        ("jonathan1506", "joegun-squares-packings", "history.json"),
        ("goodpjw2008", "squares-in-squares-union-register-packings", "campaign.json"),
        ("goodpjw2008", "squares-in-squares-union-register-packings", "NOTES.md"),
    ]
    print("\n=== Downloading public metadata ===")
    for owner, slug, fname in meta_targets:
        dest = CACHE_DIR / owner / slug / fname
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  [cached] {owner}/{slug}/{fname} ({dest.stat().st_size:,} B)")
            continue
        try:
            download_dataset_file(owner, slug, fname, dest)
            print(f"  [ok]     {owner}/{slug}/{fname} ({dest.stat().st_size:,} B)")
        except Exception as exc:
            print(f"  [ERR]    {owner}/{slug}/{fname}: {exc}")

    # 3. Check jinusun dataset file list
    print("\n=== Checking jinusun/squares-in-squares-bank-merge-hopper ===")
    try:
        jinfo = api_get_json("datasets/list/jinusun/squares-in-squares-bank-merge-hopper")
        jfiles = jinfo.get("datasetFiles", jinfo) if isinstance(jinfo, dict) else jinfo
        for jf in jfiles[:20]:
            print(f"  - {jf.get('name')} ({jf.get('totalBytes')} B)")
    except Exception as exc:
        print(f"  ERR jinusun: {exc}")

    # 4. Top public notebook submission.csv outputs
    kernels = [
        ("goodpjw2008", "squares-in-squares-hopper-records-lb-22-04384"),
        ("leoprovorov", "room-for-one-more-lb-22-04384"),
        ("proamari", "anatomy-of-the-best-packings-lb-22-04385"),
        ("jonathan1506", "155-top-4-1-22-04389-fault-dp-fq-stretch"),
    ]
    print("\n=== Downloading public kernel submission.csv outputs ===")
    for user, slug in kernels:
        dest = CACHE_DIR / "submissions" / f"{user}__{slug}.csv"
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"  [cached] {dest.name} ({dest.stat().st_size:,} B)")
            continue
        try:
            download_kernel_output(user, slug, "submission.csv", dest)
            print(f"  [ok]     {dest.name} ({dest.stat().st_size:,} B)")
        except urllib.error.HTTPError as exc:
            print(f"  [ERR {exc.code}] {user}/{slug}: {exc.reason}")
        except Exception as exc:
            print(f"  [ERR]    {user}/{slug}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
