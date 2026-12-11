"""Integration tests for the permissive Python `famsad_client` package."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from famsad_client import (  # noqa: E402
    AddJob,
    AlignOptions,
    AlignProfilesJob,
    AlignedMatrix,
    CleanMsaJob,
    CleanOptions,
    FamsadClient,
    FamsadDaemon,
    FamsadError,
    ScratchJob,
)


def _ungap(b: bytes) -> bytes:
    return b.replace(b"-", b"")


class TestPythonFamsadClient(unittest.TestCase):
    def test_stdio_lifecycle_and_all_operations(self) -> None:
        opts = AlignOptions(guide_tree="sl", refine_mode="off")
        with FamsadClient(options=opts, threads=2) as client:
            info = client.ping()
            self.assertEqual(info.daemon_version, "0.1.0")
            self.assertEqual(info.famsa_version, "2.5.2")
            self.assertGreaterEqual(info.hw_threads, 1)

            seqs = [
                b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLR",
                b"MKTVRQERLKSVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLR",
                b"MKTVRQERLKSUORILERSKEPVSGAQLAEEVSRQVIVQDIAYLRBZX*",
            ]
            msa = client.align_sequences(seqs)
            self.assertEqual(msa.n_rows, 3)
            for i, s in enumerate(seqs):
                self.assertEqual(_ungap(msa.row(i)), s)

            # FASTA round-trip
            fasta = msa.to_fasta(["s0", "s1", "s2"])
            hdrs, parsed = AlignedMatrix.from_fasta(fasta)
            self.assertEqual(hdrs, [b"s0", b"s1", b"s2"])
            self.assertEqual(parsed, msa)

            # --add and --addfragments
            for use_frags in (False, True):
                extended = client.add_sequences(
                    msa,
                    [b"MKTVRQERLKSWWWIVRILERSKEPVSGAQ"],
                    use_fragments=use_frags,
                )
                self.assertEqual(extended.n_rows, 4)
                self.assertEqual(
                    _ungap(extended.row(3)),
                    b"MKTVRQERLKSWWWIVRILERSKEPVSGAQ",
                )

            # Post-deletion cleanup: drop added row 3 and reorder row 2 to anchor #0
            cleaned = client.clean_msa(
                extended,
                keep_rows=[2, 0, 1],
                condense=True,
                optimize_gaps=True,
                refine=True,
                n_refinements=10,
            )
            self.assertEqual(cleaned.n_rows, 3)
            self.assertEqual(_ungap(cleaned.row(0)), seqs[2])
            self.assertEqual(_ungap(cleaned.row(1)), seqs[0])
            self.assertEqual(_ungap(cleaned.row(2)), seqs[1])

            # Distances & guide tree
            pids = client.compute_distances(
                [b"ACDEFGHIKL", b"ACDEFGHIKL", b"ACDEFAAAAA"],
                as_pid=True,
            )
            self.assertEqual(len(pids), 3)
            self.assertAlmostEqual(pids[0], 1.0, places=5)
            self.assertAlmostEqual(pids[1], 0.5, places=5)

            tree = client.build_tree(seqs)
            self.assertTrue(tree.endswith(";"))
            self.assertIn("0:", tree)
            self.assertIn("2:", tree)

            # Validation errors
            with self.assertRaises(FamsadError):
                client.align_sequences([b"AC-DE", b"ACDE"])

    def test_socket_daemon_batch_and_threadpool(self) -> None:
        with FamsadDaemon() as daemon:
            with daemon.client(options=AlignOptions(refine_mode="off")) as client:
                base = client.align_sequences([b"ACDEFGHIKLMNP", b"ACDEFHIKLMNP"])
                jobs = [
                    ScratchJob([b"MKTVRQERLK", b"MKTVRRLK"]),
                    AddJob(base, [b"ACDEFGWWWIKLMNP"]),
                    AlignProfilesJob(base, base),
                    CleanMsaJob(base, CleanOptions(keep_rows=[1])),
                ]
                out = client.align_batch(jobs, use_fragments=True, n_threads=4)
                self.assertEqual([m.n_rows for m in out], [2, 3, 4, 1])
                self.assertEqual(out[3].row(0), b"ACDEFHIKLMNP")

                def work(idx: int) -> AlignedMatrix:
                    s1 = b"MKTVRQERLKSIVRILERSK" + (b"A" * (idx % 4))
                    return client.align_sequences([s1, b"MKTVRQERLKSVRILERSK"])

                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(work, range(32)))
                self.assertEqual(len(results), 32)
                for idx, mat in enumerate(results):
                    self.assertEqual(
                        _ungap(mat.row(0)),
                        b"MKTVRQERLKSIVRILERSK" + (b"A" * (idx % 4)),
                    )


if __name__ == "__main__":
    unittest.main()
