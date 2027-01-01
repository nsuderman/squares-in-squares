"""Bridge between Squares in Squares store/JSONL and Evan Daniel's MIT Rust `fq` engine.

Important unit convention:
- Store JSON (`solutions/best/n_XXXX.json`) and Kaggle CSV store angles in **RADIANS**.
- `fq` `.cfg` files store angles in **DEGREES** (`x y theta_degrees`).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FQ_BIN = PROJECT_ROOT / "third_party" / "evand_packer" / "target" / "release" / "fq"
ANNEAL_BIN = PROJECT_ROOT / "third_party" / "evand_packer" / "target" / "release" / "anneal"
HARDEN_BIN = PROJECT_ROOT / "third_party" / "evand_packer" / "target" / "release" / "harden"
PACKER_BIN = PROJECT_ROOT / "third_party" / "evand_packer" / "target" / "release" / "packer"

_MIN_GAP_RE = re.compile(r"min_gap\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
_MIN_WALL_RE = re.compile(r"min_wall\s+([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def _corners(x: float, y: float, angle_rad: float) -> list[tuple[float, float]]:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    hc = 0.5 * c
    hs = 0.5 * s
    return [
        (x - hc + hs, y - hs - hc),
        (x + hc + hs, y + hs - hc),
        (x + hc - hs, y + hs + hc),
        (x - hc - hs, y - hs + hc),
    ]


def bounding_box_and_side(squares_rad: Iterable[tuple[float, float, float]]) -> tuple[float, float, float, float, float]:
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf
    for x, y, a in squares_rad:
        c = abs(math.cos(a))
        s = abs(math.sin(a))
        he = 0.5 * (c + s)
        if x - he < min_x:
            min_x = x - he
        if x + he > max_x:
            max_x = x + he
        if y - he < min_y:
            min_y = y - he
        if y + he > max_y:
            max_y = y + he
    side = max(max_x - min_x, max_y - min_y)
    return min_x, min_y, max_x, max_y, side


def load_store_packing(store_dir: Path, n: int) -> tuple[float, list[tuple[float, float, float]]]:
    data = json.loads((store_dir / f"n_{n:04d}.json").read_text(encoding="utf-8"))
    sqs = [(float(s["x"]), float(s["y"]), float(s["angle"])) for s in data["squares"]]
    return float(data["L_str"]), sqs


def packing_to_cfg(squares_rad: list[tuple[float, float, float]], cfg_path: Path) -> float:
    """Shift packing into [0, s]^2 and write `fq` format (`n s` then `x y theta_degrees`)."""
    min_x, min_y, _, _, s = bounding_box_and_side(squares_rad)
    n = len(squares_rad)
    lines = [f"{n} {s:.17g}\n"]
    for x, y, a in squares_rad:
        lines.append(f"{x - min_x:.17g} {y - min_y:.17g} {math.degrees(a):.17g}\n")
    cfg_path.write_text("".join(lines), encoding="utf-8")
    return s


def cfg_to_packing(cfg_path: Path) -> tuple[float, list[tuple[float, float, float]]]:
    """Parse `fq` format (`n s` then `x y theta_degrees`) back to radians."""
    text = cfg_path.read_text(encoding="utf-8").splitlines()
    if not text:
        raise ValueError(f"Empty cfg: {cfg_path}")
    head = text[0].split()
    n = int(head[0])
    s_hdr = float(head[1])
    sqs: list[tuple[float, float, float]] = []
    for line in text[1:]:
        line = line.strip()
        if not line:
            continue
        xs, ys, ds = line.split()[:3]
        sqs.append((float(xs), float(ys), math.radians(float(ds))))
    if len(sqs) != n:
        raise ValueError(f"Expected {n} squares in {cfg_path}, got {len(sqs)}")
    _, _, _, _, s_meas = bounding_box_and_side(sqs)
    return max(s_hdr, s_meas), sqs


def dilate_for_float64(
    squares_rad: list[tuple[float, float, float]],
    margin: float = 2.5e-11,
) -> list[tuple[float, float, float]]:
    """Dilate centers outward around box center by `1 + margin` to guarantee float64-safe gaps."""
    min_x, min_y, max_x, max_y, _ = bounding_box_and_side(squares_rad)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    scale = 1.0 + margin
    out = [
        (cx + (x - cx) * scale, cy + (y - cy) * scale, a)
        for x, y, a in squares_rad
    ]
    n_min_x, n_min_y, _, _, _ = bounding_box_and_side(out)
    return [(x - n_min_x, y - n_min_y, a) for x, y, a in out]


def fq_check_cfg(cfg_path: Path, timeout: float = 15.0) -> tuple[float, float] | None:
    try:
        r = subprocess.run(
            [str(FQ_BIN), "check", "--in", str(cfg_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None
    if r.returncode != 0:
        return None
    m_gap = _MIN_GAP_RE.search(r.stdout)
    m_wall = _MIN_WALL_RE.search(r.stdout)
    if not m_gap or not m_wall:
        return None
    return float(m_gap.group(1)), float(m_wall.group(1))


def ensure_float64_safe(
    squares_rad: list[tuple[float, float, float]],
    chk_cfg: Path,
    min_gap_target: float = 2e-11,
) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Apply minimal center dilation until `fq check` confirms `min_gap >= min_gap_target`."""
    for margin in (2.5e-11, 5e-11, 1e-10, 2.5e-10, 1e-9):
        cand = dilate_for_float64(squares_rad, margin=margin)
        s = packing_to_cfg(cand, chk_cfg)
        chk = fq_check_cfg(chk_cfg)
        if chk is not None and chk[0] >= min_gap_target and chk[1] >= -1e-12:
            return s, cand
    return None


def run_fq_quench(
    squares_rad: list[tuple[float, float, float]],
    extra_args: list[str],
    work_dir: Path,
    tag: str,
    timeout: float = 120.0,
    min_gap_target: float = 2e-11,
) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Run `fq quench` on a packing, ensure float64-safe clearance, and clean temp files."""
    if not FQ_BIN.exists():
        raise FileNotFoundError(f"fq binary missing at {FQ_BIN}")
    work_dir.mkdir(parents=True, exist_ok=True)
    in_cfg = work_dir / f"{tag}.in.cfg"
    out_cfg = work_dir / f"{tag}.out.cfg"
    chk_cfg = work_dir / f"{tag}.chk.cfg"
    try:
        packing_to_cfg(squares_rad, in_cfg)
        cmd = [str(FQ_BIN), "quench", "--in", str(in_cfg), "--out", str(out_cfg), *extra_args]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not out_cfg.exists() or out_cfg.stat().st_size == 0:
            return None
        _, raw_sqs = cfg_to_packing(out_cfg)
        # First check un-dilated output just in case; then apply minimal float64-safe margin
        chk = fq_check_cfg(out_cfg)
        if chk is not None and chk[0] >= min_gap_target and chk[1] >= -1e-12:
            _, _, _, _, s_ok = bounding_box_and_side(raw_sqs)
            return s_ok, raw_sqs
        return ensure_float64_safe(raw_sqs, chk_cfg, min_gap_target=min_gap_target)
    except Exception:
        return None
    finally:
        for p in (in_cfg, out_cfg, chk_cfg):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def run_anneal_then_fq(
    squares_rad: list[tuple[float, float, float]] | None,
    anneal_subcmd: str,
    anneal_args: list[str],
    fq_args: list[str],
    work_dir: Path,
    tag: str,
    timeout_anneal: float = 60.0,
    timeout_fq: float = 60.0,
    min_gap_target: float = 2e-11,
    max_mid_side: float | None = None,
) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Run `anneal <subcmd>` (from `squares_rad` or from scratch if None), then quench with `fq`."""
    if not ANNEAL_BIN.exists():
        raise FileNotFoundError(f"anneal binary missing at {ANNEAL_BIN}")
    work_dir.mkdir(parents=True, exist_ok=True)
    in_cfg = work_dir / f"{tag}.ain.cfg"
    mid_cfg = work_dir / f"{tag}.amid.cfg"
    try:
        cmd = [str(ANNEAL_BIN), anneal_subcmd]
        if squares_rad is not None:
            packing_to_cfg(squares_rad, in_cfg)
            cmd += ["--in", str(in_cfg)]
        cmd += ["--out", str(mid_cfg), *anneal_args]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_anneal)
        if r.returncode != 0 or not mid_cfg.exists() or mid_cfg.stat().st_size == 0:
            return None
        mid_s, mid_sqs = cfg_to_packing(mid_cfg)
        if max_mid_side is not None and mid_s > max_mid_side:
            return None
        return run_fq_quench(
            mid_sqs,
            fq_args,
            work_dir,
            f"{tag}_fq",
            timeout=timeout_fq,
            min_gap_target=min_gap_target,
        )
    except Exception:
        return None
    finally:
        for p in (in_cfg, mid_cfg):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def run_harden_then_fq(
    squares_rad: list[tuple[float, float, float]],
    harden_args: list[str],
    fq_args: list[str],
    work_dir: Path,
    tag: str,
    timeout_harden: float = 90.0,
    timeout_fq: float = 60.0,
    min_gap_target: float = 2e-11,
) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Run `harden reharden` on `squares_rad`, then quench with `fq`."""
    if not HARDEN_BIN.exists():
        raise FileNotFoundError(f"harden binary missing at {HARDEN_BIN}")
    work_dir.mkdir(parents=True, exist_ok=True)
    in_cfg = work_dir / f"{tag}.hin.cfg"
    mid_cfg = work_dir / f"{tag}.hmid.cfg"
    max_mid_side = math.sqrt(len(squares_rad)) * 1.15
    try:
        packing_to_cfg(squares_rad, in_cfg)
        cmd = [str(HARDEN_BIN), "reharden", "--in", str(in_cfg), "--out", str(mid_cfg), *harden_args]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_harden)
        if r.returncode != 0 or not mid_cfg.exists() or mid_cfg.stat().st_size == 0:
            return None
        mid_s, mid_sqs = cfg_to_packing(mid_cfg)
        if not math.isfinite(mid_s) or mid_s > max_mid_side:
            return None
        return run_fq_quench(
            mid_sqs,
            fq_args,
            work_dir,
            f"{tag}_fq",
            timeout=timeout_fq,
            min_gap_target=min_gap_target,
        )
    except Exception:
        return None
    finally:
        for p in (in_cfg, mid_cfg):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def run_packer_hop_then_fq(
    squares_rad: list[tuple[float, float, float]],
    target_s: float,
    packer_args: list[str],
    fq_args: list[str],
    work_dir: Path,
    tag: str,
    timeout_packer: float = 90.0,
    timeout_fq: float = 60.0,
    min_gap_target: float = 2e-11,
) -> tuple[float, list[tuple[float, float, float]]] | None:
    """Run `packer hop` (jam-line row-breaker + cluster moves), then quench `<out>` or `<out>.inf` via `fq`."""
    if not PACKER_BIN.exists():
        raise FileNotFoundError(f"packer binary missing at {PACKER_BIN}")
    work_dir.mkdir(parents=True, exist_ok=True)
    in_cfg = work_dir / f"{tag}.pin.cfg"
    mid_cfg = work_dir / f"{tag}.pmid.cfg"
    inf_cfg = work_dir / f"{tag}.pmid.cfg.inf"
    max_mid_side = math.sqrt(len(squares_rad)) * 1.15
    try:
        packing_to_cfg(squares_rad, in_cfg)
        cmd = [
            str(PACKER_BIN), "hop",
            "--in", str(in_cfg),
            "--s", f"{target_s:.12f}",
            "--out", str(mid_cfg),
            *packer_args,
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_packer)
        cand_cfg = mid_cfg if (mid_cfg.exists() and mid_cfg.stat().st_size > 0) else inf_cfg
        if not cand_cfg.exists() or cand_cfg.stat().st_size == 0:
            return None
        mid_s, mid_sqs = cfg_to_packing(cand_cfg)
        if not math.isfinite(mid_s) or mid_s > max_mid_side:
            return None
        return run_fq_quench(
            mid_sqs,
            fq_args,
            work_dir,
            f"{tag}_fq",
            timeout=timeout_fq,
            min_gap_target=min_gap_target,
        )
    except Exception:
        return None
    finally:
        for p in (in_cfg, mid_cfg, inf_cfg):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def write_jsonl_candidate(path: Path, n: int, squares_rad: list[tuple[float, float, float]], source: str) -> None:
    rec = {
        "n": int(n),
        "source": source,
        "squares": [
            {"square_id": i, "x": repr(x), "y": repr(y), "angle": repr(a)}
            for i, (x, y, a) in enumerate(squares_rad)
        ],
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
