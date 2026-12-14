//! Permissively licensed (`MIT OR Apache-2.0`) IPC client for `famsad`.
//!
//! Communicates with the standalone GPLv3 `famsad` executable over an OS process
//! boundary via length-framed binary `FMS1` messages on either:
//! - persistent `stdin`/`stdout` pipes (`famsad --stdio`, auto-spawned on demand), or
//! - a Unix domain stream socket (`famsad --socket <path>`, via `FAMSAD_SOCKET` or explicit config).
//!
//! Types and signatures (`AlignedMatrix`, `AlignError`, `AlignerBackend`,
//! `AlignBatchJob`, `align_many_with_backend`, `align_batch_jobs`) mirror
//! `orthological`'s alignment abstraction directly, while also exposing
//! FAMSA2-specific capabilities (`clean_msa` post-deletion gap optimization &
//! refinement, `align_profiles`, `compute_distances`, `build_tree`, and Medoid
//! guide trees).

use std::env;
use std::fmt;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Backend identifier suitable for pinning in `orthological`'s `catalog.sqlite` `meta`.
pub const FAMSAD_BACKEND_NAME: &str = "famsad";

/// Default pre-flight sequence count guard (matches `orthological` default; raise via
/// [`FamsadBackend::with_max_rows`] for ultra-scale Medoid alignments).
pub const DEFAULT_MAX_ROWS: usize = 4_096;

/// Default maximum residue length of a single sequence accepted in an MSA call.
pub const DEFAULT_MAX_RESIDUE_LEN: usize = 50_000;

const MAGIC: [u8; 4] = *b"FMS1";
const MAX_FRAME_LEN: usize = 1024 * 1024 * 1024; // 1 GiB frame guard
const MAX_IDLE_CONNS: usize = 64;

const OP_PING: u8 = 0x01;
const OP_ALIGN: u8 = 0x02;
const OP_ADD: u8 = 0x03;
const OP_ALIGN_PROFILES: u8 = 0x04;
const OP_CLEAN_MSA: u8 = 0x05;
const OP_BATCH: u8 = 0x06;
const OP_DISTANCES: u8 = 0x07;
const OP_GUIDE_TREE: u8 = 0x08;

const STATUS_OK: u8 = 0x00;
const STATUS_INVALID_ARGUMENT: u8 = 0x01;
const STATUS_INTERNAL_ERROR: u8 = 0x03;

const FLAG_KEEP_DUPLICATES: u32 = 0x01;
const FLAG_NEUTRAL_X: u32 = 0x02;
const FLAG_DISABLE_GAP_RESCALING: u32 = 0x04;
const FLAG_DISABLE_GAP_OPT: u32 = 0x08;
const FLAG_REFINE_PROFILE_MERGE: u32 = 0x10;

const CLEAN_CONDENSE: u32 = 0x01;
const CLEAN_OPTIMIZE_GAPS: u32 = 0x02;
const CLEAN_REFINE: u32 = 0x04;
const CLEAN_TRIM_COLUMNS: u32 = 0x08;

/// Row-major multiple sequence alignment matrix in input sequence order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    /// Row-major aligned ASCII bytes (`data.len() == n_rows * n_cols`).
    pub data: Vec<u8>,
}

impl AlignedMatrix {
    /// Construct an [`AlignedMatrix`] from equal-length aligned rows.
    pub fn from_rows<R: AsRef<[u8]>>(rows: &[R]) -> Result<Self, AlignError> {
        if rows.is_empty() {
            return Ok(Self {
                n_rows: 0,
                n_cols: 0,
                data: Vec::new(),
            });
        }
        let n_rows = rows.len();
        let n_cols = rows[0].as_ref().len();
        let mut data = Vec::with_capacity(n_rows * n_cols);
        for (i, r) in rows.iter().enumerate() {
            let slice = r.as_ref();
            if slice.len() != n_cols {
                return Err(AlignError::BackendError(format!(
                    "inconsistent row length at row {i}: got {}, expected {n_cols}",
                    slice.len()
                )));
            }
            data.extend_from_slice(slice);
        }
        Ok(Self {
            n_rows,
            n_cols,
            data,
        })
    }

    /// Return aligned row `r` as a byte slice of length `n_cols`.
    #[inline]
    pub fn row(&self, r: usize) -> &[u8] {
        assert!(
            r < self.n_rows,
            "row index {r} out of bounds for n_rows={}",
            self.n_rows
        );
        let start = r * self.n_cols;
        &self.data[start..start + self.n_cols]
    }

    /// Iterate over all aligned rows in input order.
    pub fn rows(&self) -> impl Iterator<Item = &[u8]> {
        (0..self.n_rows).map(move |r| self.row(r))
    }

    /// Convert into a `Vec<Vec<u8>>` of aligned rows in input order.
    pub fn into_rows(self) -> Vec<Vec<u8>> {
        if self.n_rows == 0 {
            return Vec::new();
        }
        if self.n_cols == 0 {
            return vec![Vec::new(); self.n_rows];
        }
        self.data
            .chunks_exact(self.n_cols)
            .map(|row| row.to_vec())
            .collect()
    }
}

/// Errors returned by [`AlignerBackend::align_sequences`] and batch helpers.
///
/// Matches `orthological`'s `AlignError` enum variant-for-variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlignError {
    TooManySequences { count: usize, max: usize },
    SequenceTooLong { row: usize, len: usize, max: usize },
    EmptySequence { row: usize },
    GapInInput { row: usize },
    InvalidThreads { threads: usize },
    BackendError(String),
    BackendPanic(String),
    ThreadPoolError(String),
}

impl fmt::Display for AlignError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManySequences { count, max } => {
                write!(f, "too many sequences: {count} exceeds max_rows ({max})")
            }
            Self::SequenceTooLong { row, len, max } => {
                write!(
                    f,
                    "sequence at row {row} has length {len}, exceeding max_residue_len ({max})"
                )
            }
            Self::EmptySequence { row } => {
                write!(f, "sequence at row {row} is empty")
            }
            Self::GapInInput { row } => {
                write!(f, "sequence at row {row} contains a gap character ('-')")
            }
            Self::InvalidThreads { threads } => {
                write!(f, "invalid thread count {threads}: must be >= 1")
            }
            Self::BackendError(msg) => write!(f, "aligner backend error: {msg}"),
            Self::BackendPanic(msg) => write!(f, "aligner backend panicked: {msg}"),
            Self::ThreadPoolError(msg) => write!(f, "thread pool error: {msg}"),
        }
    }
}

impl std::error::Error for AlignError {}

/// Single-method alignment backend abstraction (`orthological` `plan/alignment.md`).
pub trait AlignerBackend {
    fn name(&self) -> &'static str;
    fn version(&self) -> &'static str;
    fn align_sequences(&self, seqs: &[&[u8]]) -> Result<AlignedMatrix, AlignError>;
}

/// Guide tree construction algorithm in FAMSA2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum GuideTreeMethod {
    /// Prim's minimum spanning tree single-linkage (`-gt sl`, FAMSA2 default).
    #[default]
    Sl = 0,
    /// SLINK single-linkage (`slink`).
    Slink = 1,
    /// Average-linkage UPGMA (`-gt upgma`).
    Upgma = 2,
    /// Neighbor-joining (`-gt nj`).
    Nj = 3,
}

/// Fast guide-tree approximation heuristic for large sequence sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum TreeHeuristic {
    #[default]
    None = 0,
    /// K-Medoid / CLARANS medoid tree (`-medoidtree`, `O(M N log N)`).
    Medoid = 1,
    /// PartTree heuristic (`-parttree`).
    PartTree = 2,
}

/// Iterative refinement mode in FAMSA2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum RefineMode {
    /// Enabled automatically when `n_seqs <= thr_refinement` (1000 by default).
    #[default]
    Auto = 0,
    /// Disabled (`-refine_mode off`; fastest and strictly deterministic across thread counts).
    Off = 1,
    /// Forced on (`-refine_mode on`).
    On = 2,
}

/// Amino acid substitution matrix in FAMSA2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum ScoringMatrix {
    /// PFASUM43 (FAMSA2 default since v2.3.0).
    #[default]
    Pfasum43 = 0,
    Pfasum31 = 1,
    Pfasum60 = 2,
    /// MIQS (FAMSA1 / early FAMSA2 default).
    Miqs = 3,
}

/// FAMSA2 algorithmic options serialized in every alignment request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignOptions {
    pub guide_tree: GuideTreeMethod,
    pub tree_heuristic: TreeHeuristic,
    pub refine_mode: RefineMode,
    pub scoring_matrix: ScoringMatrix,
    pub keep_duplicates: bool,
    /// Zero out `'X'` / non-20-AA substitution scores so wildcards score neutrally (`0`)
    /// rather than `-13.4` in PFASUM43.
    pub neutral_x: bool,
    pub enable_gap_rescaling: bool,
    pub enable_gap_optimization: bool,
    /// Run iterative refinement across the merged profile after `--add` (`add_mode = 0`).
    /// Off by default so `base` MSA internal relative column alignments are strictly preserved.
    pub refine_profile_merge: bool,
    /// Number of refinement iterations (`0` = FAMSA2 default `100`).
    pub n_refinements: u32,
    /// Auto-refinement sequence-count threshold (`0` = FAMSA2 default `1000`).
    pub thr_refinement: u32,
    /// Minimum sequence subset size for Medoid trees (`0` = FAMSA2 default `2000`).
    pub medoid_threshold: u32,
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self {
            guide_tree: GuideTreeMethod::Sl,
            tree_heuristic: TreeHeuristic::None,
            refine_mode: RefineMode::Auto,
            scoring_matrix: ScoringMatrix::Pfasum43,
            keep_duplicates: false,
            neutral_x: false,
            enable_gap_rescaling: true,
            enable_gap_optimization: true,
            refine_profile_merge: false,
            n_refinements: 0,
            thr_refinement: 0,
            medoid_threshold: 0,
        }
    }
}

impl AlignOptions {
    fn flags_bits(&self) -> u32 {
        let mut f = 0u32;
        if self.keep_duplicates {
            f |= FLAG_KEEP_DUPLICATES;
        }
        if self.neutral_x {
            f |= FLAG_NEUTRAL_X;
        }
        if !self.enable_gap_rescaling {
            f |= FLAG_DISABLE_GAP_RESCALING;
        }
        if !self.enable_gap_optimization {
            f |= FLAG_DISABLE_GAP_OPT;
        }
        if self.refine_profile_merge {
            f |= FLAG_REFINE_PROFILE_MERGE;
        }
        f
    }

    fn write_into(&self, n_threads: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&n_threads.to_le_bytes());
        out.push(self.guide_tree as u8);
        out.push(self.tree_heuristic as u8);
        out.push(self.refine_mode as u8);
        out.push(self.scoring_matrix as u8);
        out.extend_from_slice(&self.flags_bits().to_le_bytes());
        out.extend_from_slice(&self.n_refinements.to_le_bytes());
        out.extend_from_slice(&self.thr_refinement.to_le_bytes());
        out.extend_from_slice(&self.medoid_threshold.to_le_bytes());
    }
}

/// Options for post-deletion MSA cleanup (`OP_CLEAN_MSA`), leveraging FAMSA2's
/// `CProfile::Condense`, `CProfile::OptimizeGaps`, and score-monotone `RefineAlignment`.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanOptions {
    /// Optional row indices to retain (and optionally reorder, e.g. pinning a new
    /// median-length anchor at row `#0` after deleting genomes). `None` keeps all rows.
    pub keep_rows: Option<Vec<usize>>,
    /// Strip all-gap columns (`CProfile::Condense`). Default: `true`.
    pub condense: bool,
    /// Collapse staggered/exchangeable gap-open boundaries left behind by deleted
    /// sequences via FAMSA2's `CProfile::OptimizeGaps` (`O(R * C)`, preserves residue
    /// pairings without full realignment). Default: `true`.
    pub optimize_gaps: bool,
    /// Run FAMSA2's banded score-monotone iterative bipartition refinement
    /// (`CFAMSA::RefineAlignment`) on the surviving MSA. Default: `false`.
    pub refine: bool,
    /// Override number of refinement iterations when `refine == true` (`0` = default `100`).
    pub n_refinements: u32,
    /// Optional rare-column filter dropping columns with non-gap occupancy `< min_occupancy`.
    pub min_occupancy: Option<f32>,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            keep_rows: None,
            condense: true,
            optimize_gaps: true,
            refine: false,
            n_refinements: 0,
            min_occupancy: None,
        }
    }
}

/// Server metadata returned by [`FamsadBackend::ping`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonInfo {
    pub daemon_version: String,
    pub famsa_version: String,
    pub simd_isa: String,
    pub hw_threads: u32,
}

/// IPC transport configuration for reaching `famsad`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum FamsadTransport {
    /// Check `FAMSAD_SOCKET` first; if unset, spawn persistent `famsad --stdio` worker(s)
    /// resolved via `FAMSAD_BIN`, `PATH`, or relative `./bin/famsad`.
    #[default]
    Auto,
    /// Spawn persistent `famsad --stdio` child process(es) from `bin_path`.
    Stdio(PathBuf),
    /// Connect to an existing `famsad --socket <path>` Unix domain socket server.
    UnixSocket(PathBuf),
}

/// Borrowed zero-copy view of a row-major alignment matrix for [`AlignBatchJobRef`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixRef<'a> {
    pub n_rows: usize,
    pub n_cols: usize,
    pub data: &'a [u8],
}

impl<'a> MatrixRef<'a> {
    #[inline]
    pub const fn new(n_rows: usize, n_cols: usize, data: &'a [u8]) -> Self {
        Self {
            n_rows,
            n_cols,
            data,
        }
    }

    #[inline]
    pub fn row(&self, r: usize) -> &'a [u8] {
        assert!(
            r < self.n_rows,
            "row index {r} out of bounds for n_rows={}",
            self.n_rows
        );
        let start = r * self.n_cols;
        &self.data[start..start + self.n_cols]
    }
}

impl<'a> From<&'a AlignedMatrix> for MatrixRef<'a> {
    #[inline]
    fn from(m: &'a AlignedMatrix) -> Self {
        Self {
            n_rows: m.n_rows,
            n_cols: m.n_cols,
            data: &m.data,
        }
    }
}

/// Zero-clone borrowed counterpart to [`AlignBatchJob`] for callers (like `orthological`)
/// that hold their own matrix type and want to serialize directly to the IPC wire buffer
/// without cloning 512-row seed MSAs.
#[derive(Debug, Clone)]
pub enum AlignBatchJobRef<'a, S: AsRef<[u8]> + 'a = &'a [u8]> {
    Scratch(&'a [S]),
    AddToBase {
        base: MatrixRef<'a>,
        new_seqs: &'a [S],
    },
    AlignProfiles {
        profile1: MatrixRef<'a>,
        profile2: MatrixRef<'a>,
    },
    CleanMsa {
        msa: MatrixRef<'a>,
        options: &'a CleanOptions,
    },
}

/// Heterogeneous job item for [`align_batch_jobs`], drop-in compatible with
/// `orthological`'s `AlignBatchJob` plus native profile-merge and post-deletion cleanup.
#[derive(Debug, Clone)]
pub enum AlignBatchJob {
    /// Align unaligned sequences from scratch.
    Scratch(Vec<Vec<u8>>),
    /// Add unaligned `new_seqs` onto an already-aligned `base` MSA (`--add` or `--addfragments`).
    AddToBase {
        base: AlignedMatrix,
        new_seqs: Vec<Vec<u8>>,
    },
    /// Profile-profile align two existing MSAs preserving internal columns.
    AlignProfiles {
        profile1: AlignedMatrix,
        profile2: AlignedMatrix,
    },
    /// Clean up / compact / refine an existing MSA after row deletions.
    CleanMsa {
        msa: AlignedMatrix,
        options: CleanOptions,
    },
}

enum RawConn {
    Stdio {
        child: Child,
        stdin: BufWriter<ChildStdin>,
        stdout: BufReader<ChildStdout>,
    },
    Socket {
        reader: BufReader<UnixStream>,
        writer: BufWriter<UnixStream>,
    },
}

impl Drop for RawConn {
    fn drop(&mut self) {
        if let Self::Stdio { child, .. } = self {
            // Kill and reap immediately without flushing buffered stdin so Drop can never
            // block on a full kernel pipe buffer.
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl RawConn {
    fn spawn_stdio(bin: &Path) -> Result<Self, AlignError> {
        let mut child = Command::new(bin)
            .arg("--stdio")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                AlignError::BackendError(format!(
                    "failed to spawn famsad binary '{}': {e}",
                    bin.display()
                ))
            })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| AlignError::BackendError("missing famsad child stdin".to_string()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| AlignError::BackendError("missing famsad child stdout".to_string()))?;

        Ok(Self::Stdio {
            child,
            stdin: BufWriter::with_capacity(64 * 1024, stdin),
            stdout: BufReader::with_capacity(64 * 1024, stdout),
        })
    }

    fn connect_socket(sock: &Path) -> Result<Self, AlignError> {
        let stream = UnixStream::connect(sock).map_err(|e| {
            AlignError::BackendError(format!(
                "failed to connect to famsad socket '{}': {e}",
                sock.display()
            ))
        })?;
        let reader_stream = stream.try_clone().map_err(|e| {
            AlignError::BackendError(format!("failed to clone famsad UnixStream: {e}"))
        })?;
        Ok(Self::Socket {
            reader: BufReader::with_capacity(64 * 1024, reader_stream),
            writer: BufWriter::with_capacity(64 * 1024, stream),
        })
    }

    fn roundtrip(
        &mut self,
        op: u8,
        req_id: u32,
        payload: &[u8],
    ) -> Result<Result<Vec<u8>, String>, io::Error> {
        if payload.len() > MAX_FRAME_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "payload exceeds 1 GiB FMS1 frame limit",
            ));
        }
        let plen = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "payload exceeds u32"))?;

        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&MAGIC);
        hdr[4] = op;
        hdr[8..12].copy_from_slice(&req_id.to_le_bytes());
        hdr[12..16].copy_from_slice(&plen.to_le_bytes());

        match self {
            Self::Stdio { stdin, stdout, .. } => {
                stdin.write_all(&hdr)?;
                if !payload.is_empty() {
                    stdin.write_all(payload)?;
                }
                stdin.flush()?;
                Self::read_response(stdout, req_id)
            }
            Self::Socket { reader, writer } => {
                writer.write_all(&hdr)?;
                if !payload.is_empty() {
                    writer.write_all(payload)?;
                }
                writer.flush()?;
                Self::read_response(reader, req_id)
            }
        }
    }

    fn read_response<R: Read>(
        reader: &mut R,
        expected_req_id: u32,
    ) -> Result<Result<Vec<u8>, String>, io::Error> {
        let mut rhdr = [0u8; 16];
        reader.read_exact(&mut rhdr)?;
        if rhdr[0..4] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid FMS1 magic in famsad response",
            ));
        }
        let status = rhdr[4];
        let got_id = u32::from_le_bytes([rhdr[8], rhdr[9], rhdr[10], rhdr[11]]);
        let rlen = u32::from_le_bytes([rhdr[12], rhdr[13], rhdr[14], rhdr[15]]) as usize;
        if got_id != expected_req_id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("mismatched req_id from famsad: got {got_id}, expected {expected_req_id}"),
            ));
        }
        if rlen > MAX_FRAME_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("famsad response length {rlen} exceeds MAX_FRAME_LEN"),
            ));
        }
        let mut body = vec![0u8; rlen];
        if rlen > 0 {
            reader.read_exact(&mut body)?;
        }
        if status == STATUS_OK {
            return Ok(Ok(body));
        }
        let msg = String::from_utf8_lossy(&body).into_owned();
        if status == STATUS_INVALID_ARGUMENT || status == STATUS_INTERNAL_ERROR {
            // Stream framing remains completely synchronized; connection may be reused.
            return Ok(Err(format!("famsad error (status {status}): {msg}")));
        }
        Err(io::Error::other(format!("famsad protocol error (status {status}): {msg}")))
    }
}

#[derive(Default)]
struct ConnPool {
    idle: Mutex<Vec<RawConn>>,
    next_id: AtomicU32,
}

impl ConnPool {
    fn pop_idle(&self) -> Option<RawConn> {
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        guard.pop()
    }

    fn push_idle(&self, conn: RawConn) {
        let mut guard = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < MAX_IDLE_CONNS {
            guard.push(conn);
        }
    }
}

struct SharedAutoEntry {
    transport: FamsadTransport,
    pool: Arc<ConnPool>,
    version: Arc<OnceLock<&'static str>>,
}

fn resolve_auto_transport() -> FamsadTransport {
    if let Ok(sock) = env::var("FAMSAD_SOCKET") {
        if !sock.is_empty() {
            return FamsadTransport::UnixSocket(PathBuf::from(sock));
        }
    }
    FamsadTransport::Stdio(resolve_default_bin())
}

/// Return a process-wide shared `(FamsadTransport, ConnPool, cached_version)` keyed by
/// the resolved concrete transport (`UnixSocket` or `Stdio` binary path).
fn shared_auto_pool() -> (FamsadTransport, Arc<ConnPool>, Arc<OnceLock<&'static str>>) {
    static REGISTRY: OnceLock<Mutex<Vec<SharedAutoEntry>>> = OnceLock::new();
    let transport = resolve_auto_transport();
    let mtx = REGISTRY.get_or_init(|| Mutex::new(Vec::new()));
    let mut guard = mtx.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = guard.iter().find(|e| e.transport == transport) {
        return (
            transport,
            Arc::clone(&entry.pool),
            Arc::clone(&entry.version),
        );
    }
    let pool = Arc::new(ConnPool::default());
    let version = Arc::new(OnceLock::new());
    guard.push(SharedAutoEntry {
        transport: transport.clone(),
        pool: Arc::clone(&pool),
        version: Arc::clone(&version),
    });
    (transport, pool, version)
}

fn resolve_default_bin() -> PathBuf {
    if let Ok(p) = env::var("FAMSAD_BIN") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    // Check workspace-relative bin/famsad (useful during dev & tests).
    let manifest_bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bin/famsad");
    if manifest_bin.is_file() {
        return manifest_bin;
    }
    if let Ok(cwd) = env::current_dir() {
        let local_bin = cwd.join("bin/famsad");
        if local_bin.is_file() {
            return local_bin;
        }
    }
    PathBuf::from("famsad")
}

/// Persistent IPC alignment backend talking to `famsad`.
///
/// Cloning [`FamsadBackend`] shares the underlying persistent connection pool
/// (just like cloning configuration builders in `orthological`), so `with_threads(...)`
/// or `with_max_rows(...)` reuses already-warmed worker processes without re-spawning.
#[derive(Clone)]
pub struct FamsadBackend {
    transport: FamsadTransport,
    options: AlignOptions,
    threads: usize,
    max_rows: usize,
    max_residue_len: usize,
    pool: Arc<ConnPool>,
    cached_version: Arc<OnceLock<&'static str>>,
}

impl fmt::Debug for FamsadBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FamsadBackend")
            .field("transport", &self.transport)
            .field("options", &self.options)
            .field("threads", &self.threads)
            .field("max_rows", &self.max_rows)
            .field("max_residue_len", &self.max_residue_len)
            .finish()
    }
}

impl Default for FamsadBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl FamsadBackend {
    /// Create a single-threaded-per-call (`threads = 1`) backend with automatic
    /// `FAMSAD_SOCKET` / `famsad --stdio` transport discovery.
    ///
    /// Automatically shares a process-wide persistent worker pool so constructing
    /// `FamsadBackend::new()` repeatedly never cold-spawns or kills `famsad`.
    pub fn new() -> Self {
        let (transport, pool, cached_version) = shared_auto_pool();
        Self {
            transport,
            options: AlignOptions::default(),
            threads: 1,
            max_rows: DEFAULT_MAX_ROWS,
            max_residue_len: DEFAULT_MAX_RESIDUE_LEN,
            pool,
            cached_version,
        }
    }

    /// Connect to a specific Unix domain socket (`famsad --socket <path>`).
    pub fn with_socket<P: Into<PathBuf>>(mut self, socket_path: P) -> Self {
        self.transport = FamsadTransport::UnixSocket(socket_path.into());
        self.pool = Arc::new(ConnPool::default());
        self.cached_version = Arc::new(OnceLock::new());
        self
    }

    /// Spawn persistent `famsad --stdio` worker(s) using the given executable path.
    pub fn with_stdio_bin<P: Into<PathBuf>>(mut self, bin_path: P) -> Self {
        self.transport = FamsadTransport::Stdio(bin_path.into());
        self.pool = Arc::new(ConnPool::default());
        self.cached_version = Arc::new(OnceLock::new());
        self
    }

    /// Set FAMSA2 alignment options.
    pub fn with_options(mut self, options: AlignOptions) -> Self {
        self.options = options;
        self
    }

    /// Override internal thread count used for single-group calls.
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Override pre-flight maximum sequence count guard.
    pub fn with_max_rows(mut self, max_rows: usize) -> Self {
        self.max_rows = max_rows;
        self
    }

    /// Override pre-flight maximum sequence residue length guard.
    pub fn with_max_residue_len(mut self, max_residue_len: usize) -> Self {
        self.max_residue_len = max_residue_len;
        self
    }

    pub const fn threads(&self) -> usize {
        self.threads
    }

    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub const fn max_residue_len(&self) -> usize {
        self.max_residue_len
    }

    pub const fn options(&self) -> &AlignOptions {
        &self.options
    }

    fn threads_u32(&self) -> u32 {
        u32::try_from(self.threads).unwrap_or(u32::MAX)
    }

    fn open_fresh_conn(&self) -> Result<RawConn, AlignError> {
        match &self.transport {
            FamsadTransport::UnixSocket(p) => RawConn::connect_socket(p),
            FamsadTransport::Stdio(p) => RawConn::spawn_stdio(p),
            FamsadTransport::Auto => match resolve_auto_transport() {
                FamsadTransport::UnixSocket(p) => RawConn::connect_socket(&p),
                FamsadTransport::Stdio(p) => RawConn::spawn_stdio(&p),
                FamsadTransport::Auto => unreachable!(),
            },
        }
    }

    fn request(&self, op: u8, payload: &[u8]) -> Result<Vec<u8>, AlignError> {
        let req_id = self.pool.next_id.fetch_add(1, Ordering::Relaxed);

        let (mut conn, was_reused) = match self.pool.pop_idle() {
            Some(c) => (c, true),
            None => (self.open_fresh_conn()?, false),
        };

        match conn.roundtrip(op, req_id, payload) {
            Ok(Ok(resp)) => {
                self.pool.push_idle(conn);
                Ok(resp)
            }
            Ok(Err(app_err)) => {
                self.pool.push_idle(conn);
                Err(AlignError::BackendError(app_err))
            }
            Err(err)
                if was_reused
                    && matches!(
                        err.kind(),
                        io::ErrorKind::UnexpectedEof
                            | io::ErrorKind::BrokenPipe
                            | io::ErrorKind::ConnectionReset
                    ) =>
            {
                drop(conn);
                // Reconnect once if an idle connection was closed externally.
                let mut fresh = self.open_fresh_conn()?;
                match fresh.roundtrip(op, req_id, payload) {
                    Ok(Ok(resp)) => {
                        self.pool.push_idle(fresh);
                        Ok(resp)
                    }
                    Ok(Err(app_err)) => {
                        self.pool.push_idle(fresh);
                        Err(AlignError::BackendError(app_err))
                    }
                    Err(e) => Err(AlignError::BackendError(e.to_string())),
                }
            }
            Err(err) => Err(AlignError::BackendError(err.to_string())),
        }
    }

    /// Validate pre-flight guards on unaligned sequences before IPC.
    pub fn validate_inputs(&self, seqs: &[&[u8]]) -> Result<(), AlignError> {
        if self.threads == 0 {
            return Err(AlignError::InvalidThreads { threads: 0 });
        }
        if seqs.len() > self.max_rows {
            return Err(AlignError::TooManySequences {
                count: seqs.len(),
                max: self.max_rows,
            });
        }
        for (row, seq) in seqs.iter().enumerate() {
            if seq.is_empty() {
                return Err(AlignError::EmptySequence { row });
            }
            if seq.len() > self.max_residue_len {
                return Err(AlignError::SequenceTooLong {
                    row,
                    len: seq.len(),
                    max: self.max_residue_len,
                });
            }
            for &b in *seq {
                if b == b'-' {
                    return Err(AlignError::GapInInput { row });
                }
                if !(0x21..=0x7E).contains(&b) {
                    return Err(AlignError::BackendError(format!(
                        "sequence at row {row} contains invalid non-printable/non-ASCII byte (0x{b:02X})"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Ping `famsad` and return daemon + FAMSA2 + SIMD runtime details.
    pub fn ping(&self) -> Result<DaemonInfo, AlignError> {
        let resp = self.request(OP_PING, &[])?;
        let mut pos = 0usize;
        let daemon_version = read_str16(&resp, &mut pos)?;
        let famsa_version = read_str16(&resp, &mut pos)?;
        let simd_isa = read_str16(&resp, &mut pos)?;
        let hw_threads = read_u32(&resp, &mut pos)?;
        Ok(DaemonInfo {
            daemon_version,
            famsa_version,
            simd_isa,
            hw_threads,
        })
    }

    /// Add unaligned `new_seqs` onto an existing `base` MSA (`--add` when
    /// `use_fragments == false`, `--addfragments` when `use_fragments == true`).
    pub fn add_sequences(
        &self,
        base: &AlignedMatrix,
        new_seqs: &[&[u8]],
        use_fragments: bool,
    ) -> Result<AlignedMatrix, AlignError> {
        if self.threads == 0 {
            return Err(AlignError::InvalidThreads { threads: 0 });
        }
        validate_matrix_ref(MatrixRef::from(base))?;
        let total_rows = base.n_rows + new_seqs.len();
        if total_rows > self.max_rows {
            return Err(AlignError::TooManySequences {
                count: total_rows,
                max: self.max_rows,
            });
        }
        if base.n_rows == 0 {
            return self.align_sequences(new_seqs);
        }
        for r in 0..base.n_rows {
            if !base.row(r).iter().any(|&b| b != b'-') {
                return Err(AlignError::EmptySequence { row: r });
            }
        }
        if new_seqs.is_empty() {
            return Ok(base.clone());
        }
        self.validate_inputs(new_seqs)?;

        let mut payload = Vec::new();
        encode_add_payload(
            &self.options,
            self.threads_u32(),
            base,
            new_seqs,
            use_fragments,
            &mut payload,
        )?;
        let resp = self.request(OP_ADD, &payload)?;
        let mut pos = 0usize;
        decode_matrix(&resp, &mut pos)
    }

    /// Profile-profile align two existing MSAs preserving internal columns and
    /// returning `[profile1_rows..., profile2_rows...]`.
    pub fn align_profiles(
        &self,
        profile1: &AlignedMatrix,
        profile2: &AlignedMatrix,
    ) -> Result<AlignedMatrix, AlignError> {
        if self.threads == 0 {
            return Err(AlignError::InvalidThreads { threads: 0 });
        }
        validate_matrix_ref(MatrixRef::from(profile1))?;
        validate_matrix_ref(MatrixRef::from(profile2))?;
        let total = profile1.n_rows + profile2.n_rows;
        if total > self.max_rows {
            return Err(AlignError::TooManySequences {
                count: total,
                max: self.max_rows,
            });
        }
        for r in 0..profile1.n_rows {
            if !profile1.row(r).iter().any(|&b| b != b'-') {
                return Err(AlignError::EmptySequence { row: r });
            }
        }
        for r in 0..profile2.n_rows {
            if !profile2.row(r).iter().any(|&b| b != b'-') {
                return Err(AlignError::EmptySequence {
                    row: profile1.n_rows + r,
                });
            }
        }
        let mut payload = Vec::new();
        encode_align_profiles_payload(
            &self.options,
            self.threads_u32(),
            profile1,
            profile2,
            &mut payload,
        )?;
        let resp = self.request(OP_ALIGN_PROFILES, &payload)?;
        let mut pos = 0usize;
        decode_matrix(&resp, &mut pos)
    }

    /// Clean up an existing MSA after sequence deletions: optionally filter/reorder rows,
    /// remove all-gap columns (`Condense`), collapse staggered exchangeable gap-open
    /// boundaries (`OptimizeGaps`), optionally run score-monotone iterative refinement
    /// (`RefineAlignment`), and optionally trim low-occupancy columns.
    pub fn clean_msa(
        &self,
        msa: &AlignedMatrix,
        clean_opts: &CleanOptions,
    ) -> Result<AlignedMatrix, AlignError> {
        if self.threads == 0 {
            return Err(AlignError::InvalidThreads { threads: 0 });
        }
        validate_matrix_ref(MatrixRef::from(msa))?;
        let out_rows = clean_opts
            .keep_rows
            .as_ref()
            .map_or(msa.n_rows, Vec::len);
        if out_rows > self.max_rows {
            return Err(AlignError::TooManySequences {
                count: out_rows,
                max: self.max_rows,
            });
        }
        let mut payload = Vec::new();
        encode_clean_msa_payload(
            &self.options,
            self.threads_u32(),
            msa,
            clean_opts,
            &mut payload,
        )?;
        let resp = self.request(OP_CLEAN_MSA, &payload)?;
        let mut pos = 0usize;
        decode_matrix(&resp, &mut pos)
    }

    /// Compute FAMSA2 SIMD bit-parallel LCS condensed upper-triangular distance or
    /// pairwise-identity (`as_pid == true`, `LCS / min(len_i, len_j)` in `[0, 1]`) matrix.
    ///
    /// Output order `(0,1), (0,2), ..., (0,N-1), (1,2), ..., (N-2,N-1)` matches
    /// `kodama::linkage` and `scipy.spatial.distance.squareform`.
    pub fn compute_distances(&self, seqs: &[&[u8]], as_pid: bool) -> Result<Vec<f32>, AlignError> {
        self.validate_inputs(seqs)?;
        if seqs.len() <= 1 {
            return Ok(Vec::new());
        }
        let mut payload = Vec::new();
        self.options.write_into(self.threads_u32(), &mut payload);
        payload.push(u8::from(as_pid));
        payload.extend_from_slice(&[0u8; 3]);
        encode_seq_list(seqs, &mut payload)?;

        let resp = self.request(OP_DISTANCES, &payload)?;
        let mut pos = 0usize;
        let n = read_u32(&resp, &mut pos)? as usize;
        if n != seqs.len() {
            return Err(AlignError::BackendError(format!(
                "distance matrix size mismatch: got {n}, expected {}",
                seqs.len()
            )));
        }
        let n_pairs = n * (n - 1) / 2;
        if resp.len() - pos != n_pairs * 4 {
            return Err(AlignError::BackendError(
                "truncated distance matrix payload".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(n_pairs);
        for _ in 0..n_pairs {
            let bits = read_u32(&resp, &mut pos)?;
            out.push(f32::from_bits(bits));
        }
        Ok(out)
    }

    /// Build a FAMSA2 guide tree (`sl`, `slink`, `upgma`, `nj`, optionally with `medoid`)
    /// and return its Newick string (`0`-based sequence index leaf labels).
    pub fn build_tree(&self, seqs: &[&[u8]]) -> Result<String, AlignError> {
        self.validate_inputs(seqs)?;
        if seqs.is_empty() {
            return Ok(String::new());
        }
        let mut payload = Vec::new();
        self.options.write_into(self.threads_u32(), &mut payload);
        encode_seq_list(seqs, &mut payload)?;

        let resp = self.request(OP_GUIDE_TREE, &payload)?;
        let mut pos = 0usize;
        let len = read_u32(&resp, &mut pos)? as usize;
        if resp.len() - pos < len {
            return Err(AlignError::BackendError(
                "truncated guide tree payload".to_string(),
            ));
        }
        String::from_utf8(resp[pos..pos + len].to_vec())
            .map_err(|e| AlignError::BackendError(format!("invalid UTF-8 Newick tree: {e}")))
    }
}

impl AlignerBackend for FamsadBackend {
    fn name(&self) -> &'static str {
        FAMSAD_BACKEND_NAME
    }

    fn version(&self) -> &'static str {
        if let Some(&v) = self.cached_version.get() {
            return v;
        }
        match self.ping() {
            Ok(info) => {
                let leaked: &'static str = if info.famsa_version == "2.5.2" {
                    "2.5.2"
                } else {
                    Box::leak(info.famsa_version.into_boxed_str())
                };
                let _ = self.cached_version.set(leaked);
                leaked
            }
            Err(_) => "2.5.2",
        }
    }

    fn align_sequences(&self, seqs: &[&[u8]]) -> Result<AlignedMatrix, AlignError> {
        self.validate_inputs(seqs)?;

        if seqs.is_empty() {
            return Ok(AlignedMatrix {
                n_rows: 0,
                n_cols: 0,
                data: Vec::new(),
            });
        }
        if seqs.len() == 1 {
            let row = seqs[0];
            return Ok(AlignedMatrix {
                n_rows: 1,
                n_cols: row.len(),
                data: row.to_vec(),
            });
        }

        let mut payload = Vec::new();
        encode_align_payload(&self.options, self.threads_u32(), seqs, &mut payload)?;
        let resp = self.request(OP_ALIGN, &payload)?;
        let mut pos = 0usize;
        decode_matrix(&resp, &mut pos)
    }
}

/// Align multiple sequence groups using up to `n_threads` threads in `famsad`
/// via a single `OP_BATCH` IPC call.
pub fn align_many(
    groups: &[Vec<Vec<u8>>],
    n_threads: usize,
) -> Result<Vec<AlignedMatrix>, AlignError> {
    align_many_with_backend(groups, n_threads, &FamsadBackend::new())
}

/// Same as [`align_many`], using the provided `backend`'s options, transport, and guards.
pub fn align_many_with_backend(
    groups: &[Vec<Vec<u8>>],
    n_threads: usize,
    backend: &FamsadBackend,
) -> Result<Vec<AlignedMatrix>, AlignError> {
    align_many_ref(groups, n_threads, backend)
}

/// Zero-copy generic version of [`align_many_with_backend`] accepting any slice-of-slices.
pub fn align_many_ref<G, S>(
    groups: &[G],
    n_threads: usize,
    backend: &FamsadBackend,
) -> Result<Vec<AlignedMatrix>, AlignError>
where
    G: AsRef<[S]>,
    S: AsRef<[u8]>,
{
    if n_threads == 0 {
        return Err(AlignError::InvalidThreads { threads: 0 });
    }
    if groups.is_empty() {
        return Ok(Vec::new());
    }

    let check_backend = backend.clone().with_threads(1);
    let mut payload = Vec::new();
    let nt32 = u32::try_from(n_threads).unwrap_or(u32::MAX);
    payload.extend_from_slice(&nt32.to_le_bytes());
    let n_jobs = u32::try_from(groups.len())
        .map_err(|_| AlignError::BackendError("too many groups in batch".into()))?;
    payload.extend_from_slice(&n_jobs.to_le_bytes());

    let mut job_buf = Vec::new();
    let mut refs_buf: Vec<&[u8]> = Vec::new();
    for group in groups {
        refs_buf.clear();
        refs_buf.extend(group.as_ref().iter().map(AsRef::as_ref));
        check_backend.validate_inputs(&refs_buf)?;

        job_buf.clear();
        encode_align_payload(backend.options(), 1, &refs_buf, &mut job_buf)?;
        write_batch_entry(OP_ALIGN, &job_buf, &mut payload)?;
    }

    let resp = backend.request(OP_BATCH, &payload)?;
    decode_batch_response(&resp, groups.len())
}

/// Execute a batch of mixed scratch, add-to-base, profile-align, and post-deletion
/// cleanup jobs in a single `OP_BATCH` IPC round-trip.
///
/// Signature matches `orthological::align::align_batch_jobs` (`_retree` is accepted
/// for drop-in call compatibility with `mafft-core`).
pub fn align_batch_jobs(
    jobs: &[AlignBatchJob],
    use_fragments: bool,
    retree: usize,
    n_threads: usize,
    backend: &FamsadBackend,
) -> Result<Vec<AlignedMatrix>, AlignError> {
    let borrowed: Vec<AlignBatchJobRef<'_, Vec<u8>>> = jobs
        .iter()
        .map(|j| match j {
            AlignBatchJob::Scratch(seqs) => AlignBatchJobRef::Scratch(seqs.as_slice()),
            AlignBatchJob::AddToBase { base, new_seqs } => AlignBatchJobRef::AddToBase {
                base: MatrixRef::from(base),
                new_seqs: new_seqs.as_slice(),
            },
            AlignBatchJob::AlignProfiles { profile1, profile2 } => {
                AlignBatchJobRef::AlignProfiles {
                    profile1: MatrixRef::from(profile1),
                    profile2: MatrixRef::from(profile2),
                }
            }
            AlignBatchJob::CleanMsa { msa, options } => AlignBatchJobRef::CleanMsa {
                msa: MatrixRef::from(msa),
                options,
            },
        })
        .collect();
    align_batch_jobs_ref(&borrowed, use_fragments, retree, n_threads, backend)
}

/// Zero-clone counterpart to [`align_batch_jobs`] serializing directly from borrowed
/// [`MatrixRef`] and sequence slices without intermediate allocations.
pub fn align_batch_jobs_ref<'a, S>(
    jobs: &[AlignBatchJobRef<'a, S>],
    use_fragments: bool,
    _retree: usize,
    n_threads: usize,
    backend: &FamsadBackend,
) -> Result<Vec<AlignedMatrix>, AlignError>
where
    S: AsRef<[u8]> + 'a,
{
    if n_threads == 0 {
        return Err(AlignError::InvalidThreads { threads: 0 });
    }
    if jobs.is_empty() {
        return Ok(Vec::new());
    }

    let check_backend = backend.clone().with_threads(1);

    let mut payload = Vec::new();
    let nt32 = u32::try_from(n_threads).unwrap_or(u32::MAX);
    payload.extend_from_slice(&nt32.to_le_bytes());
    let n_jobs = u32::try_from(jobs.len())
        .map_err(|_| AlignError::BackendError("too many jobs in batch".into()))?;
    payload.extend_from_slice(&n_jobs.to_le_bytes());

    let mut job_buf = Vec::new();
    let mut refs_buf: Vec<&[u8]> = Vec::new();
    for job in jobs {
        job_buf.clear();
        refs_buf.clear();
        match job {
            AlignBatchJobRef::Scratch(seqs) => {
                refs_buf.extend(seqs.iter().map(AsRef::as_ref));
                check_backend.validate_inputs(&refs_buf)?;
                encode_align_payload(backend.options(), 1, &refs_buf, &mut job_buf)?;
                write_batch_entry(OP_ALIGN, &job_buf, &mut payload)?;
            }
            AlignBatchJobRef::AddToBase { base, new_seqs } => {
                validate_matrix_ref(*base)?;
                let total = base.n_rows + new_seqs.len();
                if total > check_backend.max_rows() {
                    return Err(AlignError::TooManySequences {
                        count: total,
                        max: check_backend.max_rows(),
                    });
                }
                for r in 0..base.n_rows {
                    if !base.row(r).iter().any(|&b| b != b'-') {
                        return Err(AlignError::EmptySequence { row: r });
                    }
                }
                refs_buf.extend(new_seqs.iter().map(AsRef::as_ref));
                if !refs_buf.is_empty() {
                    check_backend.validate_inputs(&refs_buf)?;
                }
                encode_add_payload_ref(
                    backend.options(),
                    1,
                    *base,
                    &refs_buf,
                    use_fragments,
                    &mut job_buf,
                )?;
                write_batch_entry(OP_ADD, &job_buf, &mut payload)?;
            }
            AlignBatchJobRef::AlignProfiles { profile1, profile2 } => {
                validate_matrix_ref(*profile1)?;
                validate_matrix_ref(*profile2)?;
                let total = profile1.n_rows + profile2.n_rows;
                if total > check_backend.max_rows() {
                    return Err(AlignError::TooManySequences {
                        count: total,
                        max: check_backend.max_rows(),
                    });
                }
                for r in 0..profile1.n_rows {
                    if !profile1.row(r).iter().any(|&b| b != b'-') {
                        return Err(AlignError::EmptySequence { row: r });
                    }
                }
                for r in 0..profile2.n_rows {
                    if !profile2.row(r).iter().any(|&b| b != b'-') {
                        return Err(AlignError::EmptySequence {
                            row: profile1.n_rows + r,
                        });
                    }
                }
                encode_align_profiles_payload_ref(
                    backend.options(),
                    1,
                    *profile1,
                    *profile2,
                    &mut job_buf,
                )?;
                write_batch_entry(OP_ALIGN_PROFILES, &job_buf, &mut payload)?;
            }
            AlignBatchJobRef::CleanMsa { msa, options } => {
                validate_matrix_ref(*msa)?;
                let out_rows = options.keep_rows.as_ref().map_or(msa.n_rows, Vec::len);
                if out_rows > check_backend.max_rows() {
                    return Err(AlignError::TooManySequences {
                        count: out_rows,
                        max: check_backend.max_rows(),
                    });
                }
                encode_clean_msa_payload_ref(backend.options(), 1, *msa, options, &mut job_buf)?;
                write_batch_entry(OP_CLEAN_MSA, &job_buf, &mut payload)?;
            }
        }
    }

    let resp = backend.request(OP_BATCH, &payload)?;
    decode_batch_response(&resp, jobs.len())
}

fn encode_seq_list(seqs: &[&[u8]], out: &mut Vec<u8>) -> Result<(), AlignError> {
    let n = u32::try_from(seqs.len())
        .map_err(|_| AlignError::BackendError("sequence count exceeds u32".into()))?;
    out.extend_from_slice(&n.to_le_bytes());
    let mut total = 0usize;
    for s in seqs {
        let l = u32::try_from(s.len())
            .map_err(|_| AlignError::BackendError("sequence length exceeds u32".into()))?;
        out.extend_from_slice(&l.to_le_bytes());
        total += s.len();
    }
    out.reserve(total);
    for s in seqs {
        out.extend_from_slice(s);
    }
    Ok(())
}

fn validate_matrix_ref(mat: MatrixRef<'_>) -> Result<(), AlignError> {
    if mat.n_rows == 0 && mat.n_cols != 0 {
        return Err(AlignError::BackendError(
            "matrix with 0 rows must have 0 cols".to_string(),
        ));
    }
    let expected = mat.n_rows.checked_mul(mat.n_cols).ok_or_else(|| {
        AlignError::BackendError(format!(
            "aligned matrix dimension overflow: {} * {}",
            mat.n_rows, mat.n_cols
        ))
    })?;
    if mat.data.len() != expected {
        return Err(AlignError::BackendError(format!(
            "corrupt AlignedMatrix: data.len()={} != {}*{}",
            mat.data.len(),
            mat.n_rows,
            mat.n_cols
        )));
    }
    for &b in mat.data {
        if !(0x21..=0x7E).contains(&b) {
            return Err(AlignError::BackendError(format!(
                "aligned matrix contains invalid non-printable/non-ASCII byte (0x{b:02X})"
            )));
        }
    }
    Ok(())
}

fn encode_matrix_ref(mat: MatrixRef<'_>, out: &mut Vec<u8>) -> Result<(), AlignError> {
    validate_matrix_ref(mat)?;
    let nr = u32::try_from(mat.n_rows)
        .map_err(|_| AlignError::BackendError("matrix n_rows exceeds u32".into()))?;
    let nc = u32::try_from(mat.n_cols)
        .map_err(|_| AlignError::BackendError("matrix n_cols exceeds u32".into()))?;
    out.extend_from_slice(&nr.to_le_bytes());
    out.extend_from_slice(&nc.to_le_bytes());
    out.extend_from_slice(mat.data);
    Ok(())
}

fn encode_align_payload(
    opts: &AlignOptions,
    n_threads: u32,
    seqs: &[&[u8]],
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    opts.write_into(n_threads, out);
    encode_seq_list(seqs, out)
}

fn encode_add_payload(
    opts: &AlignOptions,
    n_threads: u32,
    base: &AlignedMatrix,
    new_seqs: &[&[u8]],
    use_fragments: bool,
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    encode_add_payload_ref(opts, n_threads, MatrixRef::from(base), new_seqs, use_fragments, out)
}

fn encode_add_payload_ref(
    opts: &AlignOptions,
    n_threads: u32,
    base: MatrixRef<'_>,
    new_seqs: &[&[u8]],
    use_fragments: bool,
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    opts.write_into(n_threads, out);
    out.push(u8::from(use_fragments));
    out.extend_from_slice(&[0u8; 3]);
    encode_matrix_ref(base, out)?;
    encode_seq_list(new_seqs, out)
}

fn encode_align_profiles_payload(
    opts: &AlignOptions,
    n_threads: u32,
    p1: &AlignedMatrix,
    p2: &AlignedMatrix,
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    encode_align_profiles_payload_ref(opts, n_threads, MatrixRef::from(p1), MatrixRef::from(p2), out)
}

fn encode_align_profiles_payload_ref(
    opts: &AlignOptions,
    n_threads: u32,
    p1: MatrixRef<'_>,
    p2: MatrixRef<'_>,
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    opts.write_into(n_threads, out);
    encode_matrix_ref(p1, out)?;
    encode_matrix_ref(p2, out)
}

fn encode_clean_msa_payload(
    opts: &AlignOptions,
    n_threads: u32,
    msa: &AlignedMatrix,
    clean: &CleanOptions,
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    encode_clean_msa_payload_ref(opts, n_threads, MatrixRef::from(msa), clean, out)
}

fn encode_clean_msa_payload_ref(
    opts: &AlignOptions,
    n_threads: u32,
    msa: MatrixRef<'_>,
    clean: &CleanOptions,
    out: &mut Vec<u8>,
) -> Result<(), AlignError> {
    let mut local_opts = opts.clone();
    if clean.n_refinements > 0 {
        local_opts.n_refinements = clean.n_refinements;
    }
    local_opts.write_into(n_threads, out);

    let mut cflags = 0u32;
    if clean.condense {
        cflags |= CLEAN_CONDENSE;
    }
    if clean.optimize_gaps {
        cflags |= CLEAN_OPTIMIZE_GAPS;
    }
    if clean.refine {
        cflags |= CLEAN_REFINE;
    }
    let min_occ = match clean.min_occupancy {
        Some(v) => {
            cflags |= CLEAN_TRIM_COLUMNS;
            v
        }
        None => 0.0f32,
    };
    out.extend_from_slice(&cflags.to_le_bytes());
    out.extend_from_slice(&min_occ.to_bits().to_le_bytes());

    match &clean.keep_rows {
        None => {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        Some(rows) => {
            if rows.is_empty() {
                let empty = MatrixRef::new(0, 0, &[]);
                out.extend_from_slice(&0u32.to_le_bytes());
                return encode_matrix_ref(empty, out);
            }
            let k = u32::try_from(rows.len())
                .map_err(|_| AlignError::BackendError("keep_rows exceeds u32".into()))?;
            out.extend_from_slice(&k.to_le_bytes());
            for &idx in rows {
                if idx >= msa.n_rows {
                    return Err(AlignError::BackendError(format!(
                        "keep_rows index {idx} out of range (n_rows = {})",
                        msa.n_rows
                    )));
                }
                out.extend_from_slice(&(idx as u32).to_le_bytes());
            }
        }
    }

    encode_matrix_ref(msa, out)
}

fn write_batch_entry(op: u8, job_payload: &[u8], out: &mut Vec<u8>) -> Result<(), AlignError> {
    let jlen = u32::try_from(job_payload.len())
        .map_err(|_| AlignError::BackendError("batch job payload exceeds u32".into()))?;
    out.push(op);
    out.extend_from_slice(&[0u8; 3]);
    out.extend_from_slice(&jlen.to_le_bytes());
    out.extend_from_slice(job_payload);
    Ok(())
}

fn read_u16(buf: &[u8], pos: &mut usize) -> Result<u16, AlignError> {
    if buf.len() - *pos < 2 {
        return Err(AlignError::BackendError("truncated u16 in response".into()));
    }
    let v = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Result<u32, AlignError> {
    if buf.len() - *pos < 4 {
        return Err(AlignError::BackendError("truncated u32 in response".into()));
    }
    let v = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(v)
}

fn read_str16(buf: &[u8], pos: &mut usize) -> Result<String, AlignError> {
    let len = read_u16(buf, pos)? as usize;
    if buf.len() - *pos < len {
        return Err(AlignError::BackendError("truncated string in response".into()));
    }
    let s = String::from_utf8_lossy(&buf[*pos..*pos + len]).into_owned();
    *pos += len;
    Ok(s)
}

fn decode_matrix(buf: &[u8], pos: &mut usize) -> Result<AlignedMatrix, AlignError> {
    let n_rows = read_u32(buf, pos)? as usize;
    let n_cols = read_u32(buf, pos)? as usize;
    let total = n_rows.checked_mul(n_cols).ok_or_else(|| {
        AlignError::BackendError(format!("aligned matrix overflow: {n_rows} x {n_cols}"))
    })?;
    if buf.len() - *pos < total {
        return Err(AlignError::BackendError(
            "truncated matrix data in response".into(),
        ));
    }
    let data = buf[*pos..*pos + total].to_vec();
    *pos += total;
    Ok(AlignedMatrix {
        n_rows,
        n_cols,
        data,
    })
}

fn decode_batch_response(buf: &[u8], expected: usize) -> Result<Vec<AlignedMatrix>, AlignError> {
    let mut pos = 0usize;
    let count = read_u32(buf, &mut pos)? as usize;
    if count != expected {
        return Err(AlignError::BackendError(format!(
            "batch result count mismatch: got {count}, expected {expected}"
        )));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(decode_matrix(buf, &mut pos)?);
    }
    Ok(out)
}
