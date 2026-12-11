"""Permissively licensed (MIT OR Apache-2.0) Python IPC client for ``famsad``.

Communicates with the standalone GPLv3 ``famsad`` binary over an OS process
boundary via length-framed binary ``FMS1`` messages on either:
- persistent ``stdin``/``stdout`` pipes (``famsad --stdio``, auto-spawned), or
- a Unix domain stream socket (``famsad --socket <path>``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from typing import Literal

__all__ = [
    "AlignOptions",
    "AlignedMatrix",
    "AddJob",
    "AlignProfilesJob",
    "BatchJob",
    "CleanMsaJob",
    "CleanOptions",
    "DaemonInfo",
    "FamsadClient",
    "FamsadDaemon",
    "FamsadError",
    "GuideTreeMethod",
    "RefineMode",
    "ScoringMatrix",
    "ScratchJob",
    "TreeHeuristic",
]

__version__ = "0.1.0"

_MAGIC = b"FMS1"
_HDR_STRUCT = struct.Struct("<4sB3sII")
_PARAMS_STRUCT = struct.Struct("<IBBBBIIII")

_OP_PING = 0x01
_OP_ALIGN = 0x02
_OP_ADD = 0x03
_OP_ALIGN_PROFILES = 0x04
_OP_CLEAN_MSA = 0x05
_OP_BATCH = 0x06
_OP_DISTANCES = 0x07
_OP_GUIDE_TREE = 0x08

_STATUS_OK = 0x00

_FLAG_KEEP_DUPLICATES = 0x01
_FLAG_NEUTRAL_X = 0x02
_FLAG_DISABLE_GAP_RESCALING = 0x04
_FLAG_DISABLE_GAP_OPT = 0x08
_FLAG_REFINE_PROFILE_MERGE = 0x10

_CLEAN_CONDENSE = 0x01
_CLEAN_OPTIMIZE_GAPS = 0x02
_CLEAN_REFINE = 0x04
_CLEAN_TRIM_COLUMNS = 0x08

GuideTreeMethod = Literal["sl", "slink", "upgma", "nj"]
TreeHeuristic = Literal["medoid", "parttree"] | None
RefineMode = Literal["auto", "off", "on"]
ScoringMatrix = Literal["PFASUM43", "PFASUM31", "PFASUM60", "MIQS"]

_GT_MAP: dict[str, int] = {"sl": 0, "slink": 1, "upgma": 2, "nj": 3}
_HEUR_MAP: dict[str | None, int] = {None: 0, "medoid": 1, "parttree": 2}
_REFINE_MAP: dict[str, int] = {"auto": 0, "off": 1, "on": 2}
_MATRIX_MAP: dict[str, int] = {"PFASUM43": 0, "PFASUM31": 1, "PFASUM60": 2, "MIQS": 3}


class FamsadError(RuntimeError):
    """Error raised on validation, transport, or ``famsad`` backend failures."""


@dataclass(frozen=True, slots=True)
class DaemonInfo:
    """Runtime metadata reported by ``famsad`` on ``PING``."""

    daemon_version: str
    famsa_version: str
    simd_isa: str
    hw_threads: int


@dataclass(frozen=True, slots=True)
class AlignedMatrix:
    """Row-major multiple sequence alignment matrix in input sequence order."""

    n_rows: int
    n_cols: int
    data: bytes

    def __post_init__(self) -> None:
        if self.n_rows < 0 or self.n_cols < 0:
            raise ValueError("n_rows and n_cols must be non-negative")
        if len(self.data) != self.n_rows * self.n_cols:
            raise ValueError(
                f"data length ({len(self.data)}) != n_rows * n_cols ({self.n_rows} * {self.n_cols})"
            )

    @classmethod
    def from_rows(cls, rows: Sequence[bytes | str]) -> AlignedMatrix:
        if not rows:
            return cls(0, 0, b"")
        encoded = [r.encode("ascii") if isinstance(r, str) else bytes(r) for r in rows]
        n_cols = len(encoded[0])
        for i, row in enumerate(encoded):
            if len(row) != n_cols:
                raise ValueError(
                    f"inconsistent aligned row length at row {i}: got {len(row)}, expected {n_cols}"
                )
        return cls(len(encoded), n_cols, b"".join(encoded))

    def row(self, index: int) -> bytes:
        if index < 0 or index >= self.n_rows:
            raise IndexError(index)
        start = index * self.n_cols
        return self.data[start : start + self.n_cols]

    def rows(self) -> list[bytes]:
        if self.n_rows == 0:
            return []
        if self.n_cols == 0:
            return [b"" for _ in range(self.n_rows)]
        nc = self.n_cols
        return [self.data[r * nc : (r + 1) * nc] for r in range(self.n_rows)]

    def to_fasta(self, headers: Sequence[str | bytes] | None = None) -> bytes:
        if headers is not None and len(headers) != self.n_rows:
            raise ValueError(f"expected {self.n_rows} headers, got {len(headers)}")
        parts: list[bytes] = []
        for r in range(self.n_rows):
            if headers is None:
                hdr = str(r).encode("ascii")
            else:
                h = headers[r]
                hdr = h.encode("utf-8") if isinstance(h, str) else bytes(h)
            parts.append(b">" + hdr + b"\n" + self.row(r) + b"\n")
        return b"".join(parts)

    @classmethod
    def from_fasta(cls, fasta: bytes | str) -> tuple[list[bytes], AlignedMatrix]:
        raw = fasta.encode("utf-8") if isinstance(fasta, str) else bytes(fasta)
        headers: list[bytes] = []
        seqs: list[bytes] = []
        cur_chunks: list[bytes] = []
        in_record = False
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(b">"):
                if in_record:
                    seqs.append(b"".join(cur_chunks))
                    cur_chunks.clear()
                headers.append(line[1:])
                in_record = True
            else:
                if not in_record:
                    raise ValueError("FASTA content missing leading '>' header")
                cur_chunks.append(line)
        if in_record:
            seqs.append(b"".join(cur_chunks))
        return headers, cls.from_rows(seqs)


@dataclass(frozen=True, slots=True)
class AlignOptions:
    """FAMSA2 algorithmic parameters."""

    guide_tree: GuideTreeMethod = "sl"
    tree_heuristic: TreeHeuristic = None
    refine_mode: RefineMode = "auto"
    scoring_matrix: ScoringMatrix = "PFASUM43"
    keep_duplicates: bool = False
    neutral_x: bool = False
    enable_gap_rescaling: bool = True
    enable_gap_optimization: bool = True
    refine_profile_merge: bool = False
    n_refinements: int = 0
    thr_refinement: int = 0
    medoid_threshold: int = 0

    def encode(self, n_threads: int) -> bytes:
        if self.guide_tree not in _GT_MAP:
            raise ValueError(f"invalid guide_tree: {self.guide_tree!r}")
        if self.tree_heuristic not in _HEUR_MAP:
            raise ValueError(f"invalid tree_heuristic: {self.tree_heuristic!r}")
        if self.refine_mode not in _REFINE_MAP:
            raise ValueError(f"invalid refine_mode: {self.refine_mode!r}")
        if self.scoring_matrix not in _MATRIX_MAP:
            raise ValueError(f"invalid scoring_matrix: {self.scoring_matrix!r}")

        flags = 0
        if self.keep_duplicates:
            flags |= _FLAG_KEEP_DUPLICATES
        if self.neutral_x:
            flags |= _FLAG_NEUTRAL_X
        if not self.enable_gap_rescaling:
            flags |= _FLAG_DISABLE_GAP_RESCALING
        if not self.enable_gap_optimization:
            flags |= _FLAG_DISABLE_GAP_OPT
        if self.refine_profile_merge:
            flags |= _FLAG_REFINE_PROFILE_MERGE

        return _PARAMS_STRUCT.pack(
            n_threads,
            _GT_MAP[self.guide_tree],
            _HEUR_MAP[self.tree_heuristic],
            _REFINE_MAP[self.refine_mode],
            _MATRIX_MAP[self.scoring_matrix],
            flags,
            self.n_refinements,
            self.thr_refinement,
            self.medoid_threshold,
        )


@dataclass(frozen=True, slots=True)
class CleanOptions:
    """Post-deletion MSA cleanup options (``Condense`` + ``OptimizeGaps`` + optional ``Refine``)."""

    keep_rows: Sequence[int] | None = None
    condense: bool = True
    optimize_gaps: bool = True
    refine: bool = False
    n_refinements: int = 0
    min_occupancy: float | None = None


@dataclass(frozen=True, slots=True)
class ScratchJob:
    seqs: Sequence[bytes | str]


@dataclass(frozen=True, slots=True)
class AddJob:
    base: AlignedMatrix
    new_seqs: Sequence[bytes | str]


@dataclass(frozen=True, slots=True)
class AlignProfilesJob:
    profile1: AlignedMatrix
    profile2: AlignedMatrix


@dataclass(frozen=True, slots=True)
class CleanMsaJob:
    msa: AlignedMatrix
    options: CleanOptions = field(default_factory=CleanOptions)


BatchJob = ScratchJob | AddJob | AlignProfilesJob | CleanMsaJob


def _resolve_default_bin() -> Path:
    env_bin = os.environ.get("FAMSAD_BIN")
    if env_bin:
        return Path(env_bin)
    repo_bin = Path(__file__).resolve().parents[2] / "bin" / "famsad"
    if repo_bin.is_file():
        return repo_bin
    cwd_bin = Path.cwd() / "bin" / "famsad"
    if cwd_bin.is_file():
        return cwd_bin
    found = shutil.which("famsad")
    if found:
        return Path(found)
    return Path("famsad")


def _normalize_seqs(seqs: Iterable[bytes | str]) -> list[bytes]:
    out: list[bytes] = []
    for i, s in enumerate(seqs):
        b = s.encode("ascii") if isinstance(s, str) else bytes(s)
        if not b:
            raise FamsadError(f"sequence at row {i} is empty")
        if b"-" in b:
            raise FamsadError(f"sequence at row {i} contains a gap character ('-')")
        out.append(b)
    return out


def _encode_seq_list(seqs: Sequence[bytes]) -> bytes:
    n = len(seqs)
    if n == 0:
        return struct.pack("<I", 0)
    header = struct.pack(f"<I{n}I", n, *(len(s) for s in seqs))
    return header + b"".join(seqs)


def _encode_matrix(mat: AlignedMatrix) -> bytes:
    return struct.pack("<II", mat.n_rows, mat.n_cols) + mat.data


def _decode_matrix(buf: memoryview, pos: int) -> tuple[AlignedMatrix, int]:
    if len(buf) - pos < 8:
        raise FamsadError("truncated matrix header in response")
    n_rows, n_cols = struct.unpack_from("<II", buf, pos)
    pos += 8
    total = n_rows * n_cols
    if len(buf) - pos < total:
        raise FamsadError("truncated matrix body in response")
    data = bytes(buf[pos : pos + total])
    return AlignedMatrix(n_rows, n_cols, data), pos + total


class _RawConn:
    """Single framed connection over either stdio pipes or a Unix stream socket."""

    def close(self) -> None:
        raise NotImplementedError

    def roundtrip(self, op: int, req_id: int, payload: bytes) -> bytes:
        raise NotImplementedError


class _StdioConn(_RawConn):
    def __init__(self, bin_path: Path) -> None:
        try:
            self._proc = subprocess.Popen(
                [os.fspath(bin_path), "--stdio"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=None,
            )
        except OSError as exc:
            raise FamsadError(f"failed to spawn famsad '{bin_path}': {exc}") from exc
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        self._stdin = self._proc.stdin
        self._stdout = self._proc.stdout

    def _read_exact(self, n: int) -> bytes:
        chunks: list[bytes] = []
        rem = n
        while rem > 0:
            chunk = self._stdout.read(rem)
            if not chunk:
                raise EOFError("unexpected EOF from famsad --stdio")
            chunks.append(chunk)
            rem -= len(chunk)
        return b"".join(chunks)

    def roundtrip(self, op: int, req_id: int, payload: bytes) -> bytes:
        hdr = _HDR_STRUCT.pack(_MAGIC, op, b"\x00\x00\x00", req_id, len(payload))
        self._stdin.write(hdr)
        if payload:
            self._stdin.write(payload)
        self._stdin.flush()

        rhdr = self._read_exact(16)
        magic, status, _, got_id, rlen = _HDR_STRUCT.unpack(rhdr)
        if magic != _MAGIC:
            raise FamsadError("invalid FMS1 magic in famsad response")
        if got_id != req_id:
            raise FamsadError(f"mismatched req_id: got {got_id}, expected {req_id}")
        body = self._read_exact(rlen) if rlen > 0 else b""
        if status != _STATUS_OK:
            raise FamsadError(f"famsad error (status {status}): {body.decode('utf-8', 'replace')}")
        return body

    def close(self) -> None:
        try:
            self._stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        try:
            self._stdout.close()
        except Exception:
            pass


class _SocketConn(_RawConn):
    def __init__(self, socket_path: Path) -> None:
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._sock.connect(os.fspath(socket_path))
        except OSError as exc:
            self._sock.close()
            raise FamsadError(f"failed to connect to famsad socket '{socket_path}': {exc}") from exc

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            rc = self._sock.recv_into(view[got:], n - got)
            if rc == 0:
                raise EOFError("unexpected EOF from famsad socket")
            got += rc
        return bytes(buf)

    def roundtrip(self, op: int, req_id: int, payload: bytes) -> bytes:
        hdr = _HDR_STRUCT.pack(_MAGIC, op, b"\x00\x00\x00", req_id, len(payload))
        self._sock.sendall(hdr + payload)

        rhdr = self._recv_exact(16)
        magic, status, _, got_id, rlen = _HDR_STRUCT.unpack(rhdr)
        if magic != _MAGIC:
            raise FamsadError("invalid FMS1 magic in famsad response")
        if got_id != req_id:
            raise FamsadError(f"mismatched req_id: got {got_id}, expected {req_id}")
        body = self._recv_exact(rlen) if rlen > 0 else b""
        if status != _STATUS_OK:
            raise FamsadError(f"famsad error (status {status}): {body.decode('utf-8', 'replace')}")
        return body

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class FamsadDaemon:
    """Context manager launching a background ``famsad --socket <path>`` server."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str] | None = None,
        *,
        bin_path: str | os.PathLike[str] | None = None,
        startup_timeout: float = 5.0,
    ) -> None:
        self._bin_path = Path(bin_path) if bin_path is not None else _resolve_default_bin()
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if socket_path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="famsad-")
            self.socket_path = Path(self._tmpdir.name) / "famsad.sock"
        else:
            self.socket_path = Path(socket_path)
        self._startup_timeout = startup_timeout
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self) -> FamsadDaemon:
        if self._proc is not None:
            return self
        self._proc = subprocess.Popen(
            [os.fspath(self._bin_path), "--socket", os.fspath(self.socket_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=None,
        )
        deadline = time.monotonic() + self._startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise FamsadError(
                    f"famsad socket daemon exited prematurely with code {self._proc.returncode}"
                )
            if self.socket_path.exists():
                try:
                    client = FamsadClient(socket_path=self.socket_path)
                    client.ping()
                    client.close()
                    return self
                except FamsadError:
                    pass
            time.sleep(0.01)
        self.stop()
        raise FamsadError(f"timed out waiting for famsad socket '{self.socket_path}'")

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def client(self, **kwargs: object) -> FamsadClient:
        return FamsadClient(socket_path=self.socket_path, **kwargs)  # type: ignore[arg-type]

    def __enter__(self) -> FamsadDaemon:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


class FamsadClient:
    """Thread-safe persistent IPC client for ``famsad``."""

    def __init__(
        self,
        *,
        socket_path: str | os.PathLike[str] | None = None,
        bin_path: str | os.PathLike[str] | None = None,
        options: AlignOptions | None = None,
        threads: int = 1,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be >= 1")
        self._socket_path = Path(socket_path) if socket_path is not None else None
        self._bin_path = Path(bin_path) if bin_path is not None else None
        self.options = options if options is not None else AlignOptions()
        self.threads = threads
        self._lock = threading.Lock()
        self._idle: list[_RawConn] = []
        self._next_id = 1
        self._closed = False

    def _open_conn(self) -> _RawConn:
        if self._socket_path is not None:
            return _SocketConn(self._socket_path)
        if self._bin_path is not None:
            return _StdioConn(self._bin_path)
        env_sock = os.environ.get("FAMSAD_SOCKET")
        if env_sock:
            return _SocketConn(Path(env_sock))
        return _StdioConn(_resolve_default_bin())

    def _request(self, op: int, payload: bytes) -> bytes:
        with self._lock:
            if self._closed:
                raise FamsadError("FamsadClient is closed")
            req_id = self._next_id
            self._next_id = (self._next_id + 1) & 0xFFFFFFFF
            conn = self._idle.pop() if self._idle else None

        reused = conn is not None
        if conn is None:
            conn = self._open_conn()

        try:
            resp = conn.roundtrip(op, req_id, payload)
        except (EOFError, BrokenPipeError, ConnectionResetError):
            conn.close()
            if not reused:
                raise FamsadError("connection to famsad closed unexpectedly") from None
            conn = self._open_conn()
            try:
                resp = conn.roundtrip(op, req_id, payload)
            except Exception as exc:
                conn.close()
                raise FamsadError(str(exc)) from exc
        except Exception:
            conn.close()
            raise

        with self._lock:
            if self._closed:
                conn.close()
            else:
                self._idle.append(conn)
        return resp

    def close(self) -> None:
        with self._lock:
            self._closed = True
            conns = list(self._idle)
            self._idle.clear()
        for c in conns:
            c.close()

    def __enter__(self) -> FamsadClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def ping(self) -> DaemonInfo:
        resp = memoryview(self._request(_OP_PING, b""))
        pos = 0

        def read_str16() -> str:
            nonlocal pos
            (slen,) = struct.unpack_from("<H", resp, pos)
            pos += 2
            s = bytes(resp[pos : pos + slen]).decode("utf-8")
            pos += slen
            return s

        d_ver = read_str16()
        f_ver = read_str16()
        simd = read_str16()
        (hwt,) = struct.unpack_from("<I", resp, pos)
        return DaemonInfo(d_ver, f_ver, simd, hwt)

    def align_sequences(self, seqs: Sequence[bytes | str]) -> AlignedMatrix:
        norm = _normalize_seqs(seqs)
        if not norm:
            return AlignedMatrix(0, 0, b"")
        if len(norm) == 1:
            return AlignedMatrix(1, len(norm[0]), norm[0])
        payload = self.options.encode(self.threads) + _encode_seq_list(norm)
        resp = memoryview(self._request(_OP_ALIGN, payload))
        mat, _ = _decode_matrix(resp, 0)
        return mat

    def add_sequences(
        self,
        base: AlignedMatrix,
        new_seqs: Sequence[bytes | str],
        *,
        use_fragments: bool = False,
    ) -> AlignedMatrix:
        norm = _normalize_seqs(new_seqs)
        if base.n_rows == 0:
            return self.align_sequences(norm)
        if not norm:
            return base
        payload = (
            self.options.encode(self.threads)
            + struct.pack("<B3s", 1 if use_fragments else 0, b"\x00\x00\x00")
            + _encode_matrix(base)
            + _encode_seq_list(norm)
        )
        resp = memoryview(self._request(_OP_ADD, payload))
        mat, _ = _decode_matrix(resp, 0)
        return mat

    def align_profiles(self, profile1: AlignedMatrix, profile2: AlignedMatrix) -> AlignedMatrix:
        payload = (
            self.options.encode(self.threads)
            + _encode_matrix(profile1)
            + _encode_matrix(profile2)
        )
        resp = memoryview(self._request(_OP_ALIGN_PROFILES, payload))
        mat, _ = _decode_matrix(resp, 0)
        return mat

    def clean_msa(
        self,
        msa: AlignedMatrix,
        *,
        keep_rows: Sequence[int] | None = None,
        condense: bool = True,
        optimize_gaps: bool = True,
        refine: bool = False,
        n_refinements: int = 0,
        min_occupancy: float | None = None,
    ) -> AlignedMatrix:
        opts = CleanOptions(
            keep_rows=keep_rows,
            condense=condense,
            optimize_gaps=optimize_gaps,
            refine=refine,
            n_refinements=n_refinements,
            min_occupancy=min_occupancy,
        )
        payload = self._encode_clean_payload(msa, opts, self.threads)
        resp = memoryview(self._request(_OP_CLEAN_MSA, payload))
        mat, _ = _decode_matrix(resp, 0)
        return mat

    def _encode_clean_payload(
        self, msa: AlignedMatrix, opts: CleanOptions, n_threads: int
    ) -> bytes:
        local_align_opts = self.options
        if opts.n_refinements > 0:
            local_align_opts = AlignOptions(
                guide_tree=self.options.guide_tree,
                tree_heuristic=self.options.tree_heuristic,
                refine_mode=self.options.refine_mode,
                scoring_matrix=self.options.scoring_matrix,
                keep_duplicates=self.options.keep_duplicates,
                neutral_x=self.options.neutral_x,
                enable_gap_rescaling=self.options.enable_gap_rescaling,
                enable_gap_optimization=self.options.enable_gap_optimization,
                refine_profile_merge=self.options.refine_profile_merge,
                n_refinements=opts.n_refinements,
                thr_refinement=self.options.thr_refinement,
                medoid_threshold=self.options.medoid_threshold,
            )

        cflags = 0
        if opts.condense:
            cflags |= _CLEAN_CONDENSE
        if opts.optimize_gaps:
            cflags |= _CLEAN_OPTIMIZE_GAPS
        if opts.refine:
            cflags |= _CLEAN_REFINE
        if opts.min_occupancy is not None:
            cflags |= _CLEAN_TRIM_COLUMNS
            min_occ = float(opts.min_occupancy)
        else:
            min_occ = 0.0

        parts = [local_align_opts.encode(n_threads), struct.pack("<If", cflags, min_occ)]
        if opts.keep_rows is None:
            parts.append(struct.pack("<I", 0))
            parts.append(_encode_matrix(msa))
        elif len(opts.keep_rows) == 0:
            parts.append(struct.pack("<I", 0))
            parts.append(_encode_matrix(AlignedMatrix(0, 0, b"")))
        else:
            k = len(opts.keep_rows)
            for idx in opts.keep_rows:
                if idx < 0 or idx >= msa.n_rows:
                    raise FamsadError(f"keep_rows index {idx} out of range (n_rows={msa.n_rows})")
            parts.append(struct.pack(f"<I{k}I", k, *opts.keep_rows))
            parts.append(_encode_matrix(msa))
        return b"".join(parts)

    def align_many(
        self,
        groups: Sequence[Sequence[bytes | str]],
        *,
        n_threads: int = 0,
    ) -> list[AlignedMatrix]:
        return self.align_batch([ScratchJob(g) for g in groups], n_threads=n_threads)

    def align_batch(
        self,
        jobs: Sequence[BatchJob],
        *,
        use_fragments: bool = False,
        n_threads: int = 0,
    ) -> list[AlignedMatrix]:
        if n_threads < 0:
            raise ValueError("n_threads must be >= 0")
        if not jobs:
            return []

        parts = [struct.pack("<II", n_threads, len(jobs))]
        base_params = self.options.encode(1)
        for job in jobs:
            if isinstance(job, ScratchJob):
                norm = _normalize_seqs(job.seqs)
                jpay = base_params + _encode_seq_list(norm)
                jop = _OP_ALIGN
            elif isinstance(job, AddJob):
                norm = _normalize_seqs(job.new_seqs)
                jpay = (
                    base_params
                    + struct.pack("<B3s", 1 if use_fragments else 0, b"\x00\x00\x00")
                    + _encode_matrix(job.base)
                    + _encode_seq_list(norm)
                )
                jop = _OP_ADD
            elif isinstance(job, AlignProfilesJob):
                jpay = base_params + _encode_matrix(job.profile1) + _encode_matrix(job.profile2)
                jop = _OP_ALIGN_PROFILES
            elif isinstance(job, CleanMsaJob):
                jpay = self._encode_clean_payload(job.msa, job.options, 1)
                jop = _OP_CLEAN_MSA
            else:
                raise TypeError(f"unsupported BatchJob: {type(job)!r}")

            parts.append(struct.pack("<B3sI", jop, b"\x00\x00\x00", len(jpay)))
            parts.append(jpay)

        resp = memoryview(self._request(_OP_BATCH, b"".join(parts)))
        (count,) = struct.unpack_from("<I", resp, 0)
        if count != len(jobs):
            raise FamsadError(f"batch result count mismatch: got {count}, expected {len(jobs)}")
        pos = 4
        out: list[AlignedMatrix] = []
        for _ in range(count):
            mat, pos = _decode_matrix(resp, pos)
            out.append(mat)
        return out

    def compute_distances(
        self,
        seqs: Sequence[bytes | str],
        *,
        as_pid: bool = False,
    ) -> tuple[float, ...]:
        norm = _normalize_seqs(seqs)
        if len(norm) <= 1:
            return ()
        payload = (
            self.options.encode(self.threads)
            + struct.pack("<B3s", 1 if as_pid else 0, b"\x00\x00\x00")
            + _encode_seq_list(norm)
        )
        resp = memoryview(self._request(_OP_DISTANCES, payload))
        (n,) = struct.unpack_from("<I", resp, 0)
        n_pairs = n * (n - 1) // 2
        return struct.unpack_from(f"<{n_pairs}f", resp, 4)

    def build_tree(self, seqs: Sequence[bytes | str]) -> str:
        norm = _normalize_seqs(seqs)
        if not norm:
            return ""
        payload = self.options.encode(self.threads) + _encode_seq_list(norm)
        resp = memoryview(self._request(_OP_GUIDE_TREE, payload))
        (slen,) = struct.unpack_from("<I", resp, 0)
        return bytes(resp[4 : 4 + slen]).decode("utf-8")
