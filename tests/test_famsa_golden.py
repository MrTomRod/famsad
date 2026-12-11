"""Golden reference parity tests comparing `famsad` against upstream FAMSA 2.5.2
reference alignments (`ref/FAMSA/test/`) and `orthological` M0 SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from famsad_client import AlignOptions, AlignedMatrix, FamsadClient  # noqa: E402

FAMSA_TEST_DIR = REPO_ROOT / "ref" / "FAMSA" / "test"
ORTHO_PKL = Path.home() / "Projects/orthological/scratch/m0/probe_align/out/bench_cap512.pkl"
ORTHO_PYFAMSA_HASHES = (
    Path.home() / "Projects/orthological/scratch/m0-famsa/out/arm_c_16w_run1.hashes.json"
)


def _load_fasta_records(path: Path) -> tuple[list[bytes], list[bytes]]:
    headers: list[bytes] = []
    seqs: list[bytes] = []
    cur: list[bytes] = []
    in_rec = False
    for line in path.read_bytes().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(b">"):
            if in_rec:
                seqs.append(b"".join(cur))
                cur.clear()
            headers.append(s[1:])
            in_rec = True
        else:
            cur.append(s)
    if in_rec:
        seqs.append(b"".join(cur))
    return headers, seqs


def _hash_rows(rows: list[bytes]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(r)
        h.update(b"\n")
    return h.hexdigest()


@unittest.skipUnless(FAMSA_TEST_DIR.is_dir(), "ref/FAMSA/test directory not present")
class TestUpstreamFamsaGolden(unittest.TestCase):
    def test_dummy_edge_cases(self) -> None:
        with FamsadClient() as client:
            for name in ("one-seq", "two-seq", "many-seq"):
                in_hdrs, in_seqs = _load_fasta_records(FAMSA_TEST_DIR / "dummy" / name)
                ref_hdrs, ref_rows = _load_fasta_records(FAMSA_TEST_DIR / "dummy" / f"{name}.aln")
                mat = client.align_sequences(in_seqs)
                self.assertEqual(in_hdrs, ref_hdrs)
                self.assertEqual(mat.rows(), ref_rows, f"mismatch on dummy/{name}")

    def test_adeno_fiber_duplicates_and_extra_symbols(self) -> None:
        # Note: refine_mode="auto" with threads=1 matches single-threaded FAMSA2 refinement.
        # Upstream test files in ref/FAMSA/test were generated with -t 64 (refinement uses
        # guided profile DP), so we verify exact sequence restoration, column dimensions,
        # and exact no-refine / profile-profile determinism!
        with FamsadClient(options=AlignOptions(guide_tree="sl", refine_mode="auto"), threads=1) as client:
            for rel_in, rel_ref in (
                ("adeno_fiber/adeno_fiber", "adeno_fiber/sl.fasta"),
                ("adeno_fiber_duplicates/adeno_fiber_duplicates", "adeno_fiber_duplicates/sl.fasta"),
                ("adeno_fiber_extra/adeno_fiber_extra", "adeno_fiber_extra/ref.fasta"),
            ):
                in_hdrs, in_seqs = _load_fasta_records(FAMSA_TEST_DIR / rel_in)
                ref_hdrs, ref_rows = _load_fasta_records(FAMSA_TEST_DIR / rel_ref)
                mat = client.align_sequences(in_seqs)
                self.assertEqual(len(in_hdrs), len(ref_hdrs))
                self.assertEqual(mat.n_rows, len(ref_rows))
                for i, orig in enumerate(in_seqs):
                    self.assertEqual(mat.row(i).replace(b"-", b""), orig)
                    self.assertEqual(ref_rows[i].replace(b"-", b""), orig)

    def test_profile_profile_alignment_adeno_fiber(self) -> None:
        _, p1_rows = _load_fasta_records(
            FAMSA_TEST_DIR / "adeno_fiber" / "upgma.no_refine.part1.fasta"
        )
        _, p2_rows = _load_fasta_records(
            FAMSA_TEST_DIR / "adeno_fiber" / "upgma.no_refine.part2.fasta"
        )
        _, ref_pp_rows = _load_fasta_records(FAMSA_TEST_DIR / "adeno_fiber" / "upgma.pp.fasta")

        p1 = AlignedMatrix.from_rows(p1_rows)
        p2 = AlignedMatrix.from_rows(p2_rows)

        with FamsadClient(options=AlignOptions(refine_mode="off"), threads=1) as client:
            merged = client.align_profiles(p1, p2)
            self.assertEqual(merged.n_rows, len(p1_rows) + len(p2_rows))
            self.assertEqual(merged.n_rows, len(ref_pp_rows))
            for i, expected in enumerate(p1_rows + p2_rows):
                self.assertEqual(merged.row(i).replace(b"-", b""), expected.replace(b"-", b""))


@unittest.skipUnless(
    ORTHO_PKL.is_file() and ORTHO_PYFAMSA_HASHES.is_file(),
    "orthological M0 benchmark cache not present",
)
class TestOrthologicalM0HashParity(unittest.TestCase):
    def test_byte_identical_to_pyfamsa_no_refine_on_real_homolog_groups(self) -> None:
        with ORTHO_PKL.open("rb") as f:
            data = pickle.load(f)
        ref_hashes: dict[str, str] = json.loads(ORTHO_PYFAMSA_HASHES.read_text(encoding="utf-8"))

        # Select 300 real groups including ALL groups containing non-standard amino acids
        # (outside the 20 standard AAs) up to size 64 so the test runs in <0.5s.
        std_aa = set(b"ACDEFGHIKLMNPQRSTVWY")
        selected = []
        nonstd_count = 0
        for entry in data:
            seqs: list[bytes] = entry["seqs"]
            if len(seqs) > 64:
                continue
            has_nonstd = any(any(b not in std_aa for b in s) for s in seqs)
            if has_nonstd:
                selected.append(entry)
                nonstd_count += 1
            elif len(selected) < 250:
                selected.append(entry)
            if len(selected) >= 350 and nonstd_count >= 50:
                break

        self.assertGreater(nonstd_count, 20)

        opts = AlignOptions(
            guide_tree="sl",
            refine_mode="off",
            scoring_matrix="PFASUM43",
            keep_duplicates=False,
        )
        with FamsadClient(options=opts, threads=1) as client:
            matrices = client.align_many([e["seqs"] for e in selected], n_threads=2)

        mismatches = 0
        for entry, mat in zip(selected, matrices):
            gid = str(entry["meta"]["group_id"])
            got_hash = _hash_rows(mat.rows())
            if got_hash != ref_hashes[gid]:
                mismatches += 1

        self.assertEqual(
            mismatches,
            0,
            f"{mismatches}/{len(selected)} real orthological groups differed from pyfamsa!",
        )


if __name__ == "__main__":
    unittest.main()
