#!/usr/bin/env python3
"""Benchmark `famsad` (`OP_BATCH`) on `orthological` Milestone-0 homolog groups
(or any directory of FASTA files) and optionally verify SHA-256 parity against
`pyfamsa` reference hashes.

Example (run when machine is idle for clean wall-clock timings):
    python3 bench/bench_m0_groups.py --threads 16 --refine off
    python3 bench/bench_m0_groups.py --threads 16 --refine auto
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from famsad_client import AlignOptions, FamsadClient  # noqa: E402

DEFAULT_PKL = Path.home() / "Projects/orthological/scratch/m0/probe_align/out/bench_cap512.pkl"
DEFAULT_REF_HASHES = (
    Path.home() / "Projects/orthological/scratch/m0-famsa/out/arm_c_16w_run1.hashes.json"
)


def _hash_rows(rows: list[bytes]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(r)
        h.update(b"\n")
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pkl", type=Path, default=DEFAULT_PKL, help="Path to bench_cap512.pkl")
    ap.add_argument("--limit", type=int, default=0, help="Optional max number of groups (0 = all)")
    ap.add_argument("--threads", type=int, default=16, help="Total batch worker threads")
    ap.add_argument("--refine", choices=["off", "auto", "on"], default="off")
    ap.add_argument(
        "--guide-tree",
        choices=["sl", "slink", "upgma", "nj"],
        default="sl",
    )
    ap.add_argument(
        "--verify-hashes",
        type=Path,
        default=DEFAULT_REF_HASHES,
        help="Reference SHA-256 JSON (checked automatically when --refine off & --guide-tree sl)",
    )
    args = ap.parse_args()

    t_load0 = time.perf_counter()
    with args.pkl.open("rb") as f:
        data = pickle.load(f)
    if args.limit > 0:
        data = data[: args.limit]
    gids = [str(g["meta"]["group_id"]) for g in data]
    groups: list[list[bytes]] = [g["seqs"] for g in data]
    t_load1 = time.perf_counter()

    opts = AlignOptions(
        guide_tree=args.guide_tree,  # type: ignore[arg-type]
        refine_mode=args.refine,  # type: ignore[arg-type]
    )

    with FamsadClient(options=opts, threads=1) as client:
        info = client.ping()
        t0 = time.perf_counter()
        matrices = client.align_many(groups, n_threads=args.threads)
        t1 = time.perf_counter()

    wall_s = t1 - t0
    restore_failures = 0
    for seqs, mat in zip(groups, matrices):
        if mat.n_rows != len(seqs):
            restore_failures += 1
            continue
        for orig, aligned in zip(seqs, mat.rows()):
            if aligned.replace(b"-", b"") != orig:
                restore_failures += 1
                break

    hash_msg = "skipped"
    if (
        args.refine == "off"
        and args.guide_tree == "sl"
        and args.verify_hashes.is_file()
    ):
        ref = json.loads(args.verify_hashes.read_text(encoding="utf-8"))
        matched = sum(
            1 for gid, mat in zip(gids, matrices) if _hash_rows(mat.rows()) == ref.get(gid)
        )
        hash_msg = f"{matched}/{len(matrices)} byte-identical to pyfamsa"

    total_seqs = sum(len(g) for g in groups)
    print(
        f"famsad {info.daemon_version} (FAMSA {info.famsa_version}, SIMD={info.simd_isa})\n"
        f"  groups:           {len(groups)} ({total_seqs} sequences, load={t_load1 - t_load0:.3f}s)\n"
        f"  options:          gt={args.guide_tree}, refine={args.refine}, threads={args.threads}\n"
        f"  batch wall time:  {wall_s:.3f}s ({len(groups) / max(wall_s, 1e-9):.1f} groups/s)\n"
        f"  restore failures: {restore_failures}\n"
        f"  hash parity:      {hash_msg}"
    )


if __name__ == "__main__":
    main()
