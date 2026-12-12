"""Integration tests for the permissive Python `famsad_client` package."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import sys
from unittest import mock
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


def _mutated_family(n: int, length: int, seed: int) -> list[bytes]:
    """Deterministic family of long related proteins (wide enough for FAMSA's parallel DP)."""
    import random

    rng = random.Random(seed)
    aa = b"ACDEFGHIKLMNPQRSTVWY"
    root = bytes(rng.choice(aa) for _ in range(length))
    out = []
    for _ in range(n):
        s = bytearray()
        for c in root:
            r = rng.random()
            if r < 0.03:
                continue  # deletion
            s.append(rng.choice(aa) if r < 0.15 else c)
            if r > 0.98:
                s.extend(rng.choice(aa) for _ in range(rng.randint(1, 4)))  # insertion
        out.append(bytes(s))
    return out


@unittest.skipIf(os.environ.get("FAMSAD_SOCKET"), "needs private --stdio servers")
class TestJobThreadCap(unittest.TestCase):
    def test_output_independent_of_thread_cap(self) -> None:
        seqs = _mutated_family(60, 1400, seed=7)
        opts = AlignOptions(guide_tree="upgma", refine_mode="on")
        results = {}
        for cap in (None, "1", "0"):
            env = dict(os.environ)
            env.pop("FAMSAD_JOB_THREAD_CAP", None)
            if cap is not None:
                env["FAMSAD_JOB_THREAD_CAP"] = cap
            with mock.patch.dict(os.environ, env, clear=True):
                for threads in (1, 4):
                    with FamsadClient(options=opts, threads=threads) as client:
                        results[(cap, threads)] = client.align_sequences(seqs)
                        dists = client.compute_distances(seqs[:20], as_pid=True)
                        results[(cap, threads, "pid")] = list(dists)
        ref = results[(None, 1)]
        for key, val in results.items():
            if len(key) == 2:
                self.assertEqual(val, ref, f"alignment differs for cap/threads={key}")
            else:
                self.assertEqual(val, results[(None, 1, "pid")], f"distances differ for {key}")


if __name__ == "__main__":
    unittest.main()
