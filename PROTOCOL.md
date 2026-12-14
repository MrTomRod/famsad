# `famsad` Binary Wire Protocol (`FMS1`)

**Specification License:** `CC0-1.0 OR MIT OR Apache-2.0`

`famsad` isolates the GPLv3 FAMSA2 C++ alignment engine inside a standalone OS process. Permissively licensed callers (such as `orthological`) communicate with `famsad` exclusively over an OS process boundary using this length-framed binary protocol on either:

1. **Standard I/O pipes (`famsad --stdio`)** — persistent child worker process reading frames from `stdin` (fd `0`) and writing response frames to `stdout` (fd `1`); diagnostics go exclusively to `stderr` (fd `2`). Closing `stdin` (`EOF`) terminates `famsad` cleanly with exit code `0`.
2. **Unix domain stream socket (`famsad --socket /path/to/famsad.sock`)** — multi-client concurrent server (`AF_UNIX`, `SOCK_STREAM`). Each accepted connection processes sequential request/response frames until the client closes the stream.

All multi-byte integers and IEEE-754 floats are **little-endian**.

---

## 1. Frame Headers (16 bytes)

### Request Header

| Offset | Size | Type | Description |
|---:|---:|---|---|
| `0` | `4` | `[u8; 4]` | Magic bytes: `"FMS1"` (`0x46 0x4D 0x53 0x31`) |
| `4` | `1` | `u8` | Opcode (`Op`) |
| `5` | `3` | `[u8; 3]` | Reserved (`[0, 0, 0]`) |
| `8` | `4` | `u32` | Client correlation ID (`req_id`), echoed in response |
| `12` | `4` | `u32` | Byte length of request payload (`payload_len`) |

### Response Header

| Offset | Size | Type | Description |
|---:|---:|---|---|
| `0` | `4` | `[u8; 4]` | Magic bytes: `"FMS1"` (`0x46 0x4D 0x53 0x31`) |
| `4` | `1` | `u8` | Status code (`Status`) |
| `5` | `3` | `[u8; 3]` | Reserved (`[0, 0, 0]`) |
| `8` | `4` | `u32` | Echoed `req_id` |
| `12` | `4` | `u32` | Byte length of response payload (`payload_len`) |

### Opcodes (`Op`)

| Code | Name | Description |
|---:|---|---|
| `0x01` | `PING` | Query daemon version, FAMSA2 version, active SIMD set, and hardware concurrency |
| `0x02` | `ALIGN` | Align `N` unaligned sequences from scratch into an `AlignedMatrix` |
| `0x03` | `ADD` | Add `M` unaligned sequences onto an existing `B x W` base `AlignedMatrix` (`--add` or `--addfragments`) |
| `0x04` | `ALIGN_PROFILES` | Profile-profile align two existing `AlignedMatrix` MSAs preserving internal columns |
| `0x05` | `CLEAN_MSA` | Post-deletion MSA cleanup: optional row subset/reordering, empty-column condensation, exchangeable gap-open optimization (`OptimizeGaps`), optional iterative refinement, and optional column occupancy trimming |
| `0x06` | `BATCH` | Execute `K` heterogeneous jobs (`ALIGN`, `ADD`, `ALIGN_PROFILES`, `CLEAN_MSA`) in one round-trip using server-side straggler + parallel worker scheduling |
| `0x07` | `DISTANCES` | Compute condensed upper-triangular LCS distance or pairwise identity (`PID`) matrix (`N*(N-1)/2` `f32` values) |
| `0x08` | `GUIDE_TREE` | Compute FAMSA2 guide tree and return Newick bytes (`0`-based sequence index leaf names) |

### Status Codes (`Status`)

| Code | Name | Payload |
|---:|---|---|
| `0x00` | `OK` | Operation-specific binary result |
| `0x01` | `INVALID_ARGUMENT` | UTF-8 error message (`payload_len` bytes) |
| `0x02` | `PROTOCOL_ERROR` | UTF-8 error message (`payload_len` bytes) |
| `0x03` | `INTERNAL_ERROR` | UTF-8 error message (`payload_len` bytes) |

---

## 2. Common Wire Primitives

### `AlignParams` (24 bytes fixed)

| Offset | Size | Type | Description |
|---:|---:|---|---|
| `0` | `4` | `u32` | `n_threads` (`0` = server auto/1; `>= 1` = threads for this call; the server may cap it, e.g. at physical cores) |
| `4` | `1` | `u8` | `gt_method`: `0` = `MST_Prim` (`sl`, default), `1` = `SLINK`, `2` = `UPGMA`, `3` = `NJ` |
| `5` | `1` | `u8` | `gt_heuristic`: `0` = `None` (default), `1` = `Medoid` (`ClusterTree`), `2` = `PartTree` |
| `6` | `1` | `u8` | `refine_mode`: `0` = `Auto` (default, `<= thr_refinement`), `1` = `Off`, `2` = `On` |
| `7` | `1` | `u8` | `scoring_matrix`: `0` = `PFASUM43` (default), `1` = `PFASUM31`, `2` = `PFASUM60`, `3` = `MIQS` |
| `8` | `4` | `u32` | `flags` bitmask: `0x01` = `keep_duplicates`, `0x02` = `neutral_x` (zero substitution score for `X` and unmapped wildcard residues `U, O, J, ...`), `0x04` = `disable_gap_rescaling`, `0x08` = `disable_gap_optimization`, `0x10` = `refine_profile_merge` (enable post-merge iterative refinement in `ADD` `add_mode = 0`) |
| `12` | `4` | `u32` | `n_refinements` (`0` = FAMSA default `100`) |
| `16` | `4` | `u32` | `thr_refinement` (`0` = FAMSA default `1000`) |
| `20` | `4` | `u32` | `medoid_threshold` (`0` = FAMSA default `2000`) |

### `SequenceList`

```text
n_seqs:       u32
lengths:      [u32; n_seqs]
concat_bytes: [u8; sum(lengths)]
```

Unaligned sequences must be non-empty (`length >= 1`), must contain only printable ASCII bytes (`0x21..=0x7E`), and must not contain `'-'` (`0x2D`). All non-gap bytes (including non-standard residues `U, O, B, Z, J, X, *` and case) are restored verbatim onto the corresponding aligned non-gap positions in input row order.

### `Matrix` (`AlignedMatrix`)

```text
n_rows: u32
n_cols: u32
data:   [u8; n_rows * n_cols]   // row-major printable ASCII bytes (0x21..=0x7E), '-' (0x2D) for gaps
```

`n_rows == 0` requires `n_cols == 0`. Note that `CLEAN_MSA` (`CONDENSE` / `TRIM_COLUMNS`) may return `{n_rows > 0, n_cols == 0}` when every column is condensed or trimmed; `ADD` and `ALIGN_PROFILES` require at least 1 non-gap residue per row (`n_cols >= 1`).

---

## 3. Operation Payloads

### `0x01` `PING`
- **Request:** empty (`0` bytes).
- **Response:**
  - `daemon_version`: `u16` len + UTF-8 bytes
  - `famsa_version`: `u16` len + UTF-8 bytes
  - `simd_isa`: `u16` len + UTF-8 bytes (e.g. `"AVX2"`, `"AVX512"`, `"NEON"`, `"SSE42"`, `"NONE"`)
  - `hw_threads`: `u32`

### `0x02` `ALIGN`
- **Request:** `AlignParams (24B)` + `SequenceList` (`0` or `1` sequence handled trivially).
- **Response:** `Matrix` (`n_rows == n_seqs`, rows in exact input order).

### `0x03` `ADD`
- **Request:**
  - `AlignParams (24B)`
  - `add_mode: u8` (`0` = `Full` / `--add`; `1` = `Fragments` / `--addfragments`)
  - `reserved: [u8; 3]`
  - `base: Matrix`
  - `new_seqs: SequenceList`
- **Semantics:**
  - `add_mode == 0` (`Full` / `--add`): aligns `new_seqs` into a profile (if `M > 1`) via FAMSA2, then profile-profile aligns `base` and `new_profile` preserving internal relative alignments of `base`.
  - `add_mode == 1` (`Fragments` / `--addfragments`): scores `base` once as a fixed FAMSA2 `CProfile`, aligns each fragment in `new_seqs` independently against `base` via 3-state sequence-to-profile DP (`O(M * W * L_frag)`), and merges fragment insertion columns into `base` without altering any pairwise column relationships of `base`.
- **Response:** `Matrix` with `n_rows == base.n_rows + new_seqs.n_seqs` in `[base_rows..., new_seqs...]` order.

### `0x04` `ALIGN_PROFILES`
- **Request:** `AlignParams (24B)` + `profile1: Matrix` + `profile2: Matrix`.
- **Response:** `Matrix` with `n_rows == profile1.n_rows + profile2.n_rows` in `[profile1..., profile2...]` order.

### `0x05` `CLEAN_MSA`
- **Request:**
  - `AlignParams (24B)`
  - `clean_flags: u32`:
    - `0x01` = `CONDENSE` (strip all-gap columns)
    - `0x02` = `OPTIMIZE_GAPS` (iteratively run FAMSA2 `CProfile::OptimizeGaps` + `Condense` until convergence to collapse staggered/exchangeable gap opens left by deleted sequences)
    - `0x04` = `REFINE` (run score-monotone banded iterative bipartition refinement `CFAMSA::RefineAlignment` on the surviving MSA)
    - `0x08` = `TRIM_COLUMNS` (drop columns whose non-gap occupancy `< min_occupancy`)
  - `min_occupancy: f32` (`0.0..=1.0`, used when `0x08` is set)
  - `n_keep_rows: u32` (`0` = keep all `0..msa.n_rows` in order; `> 0` = keep/reorder the specified `0`-based row indices, e.g., dropping deleted genome seeds and pinning a new median-length anchor at row `#0`; to keep `0` rows, pass `n_keep_rows = 0` with an empty `0x0` `msa`)
  - `keep_rows: [u32; n_keep_rows]`
  - `msa: Matrix`
- **Response:** `Matrix`.

### `0x06` `BATCH`
- **Request:**
  - `n_threads: u32` (total threads across batch; `0` = hardware concurrency)
  - `n_jobs: u32`
  - `jobs`: `n_jobs` entries of:
    - `job_op: u8` (`0x02`, `0x03`, `0x04`, or `0x05`)
    - `reserved: [u8; 3]`
    - `job_payload_len: u32`
    - `job_payload: [u8; job_payload_len]`
- **Scheduling:** Estimates cost per job (`N * L_max^2`), executes stragglers (`cost > total_cost / T`) sequentially with `T` internal FAMSA2 threads (capped by the server, see the reference server's `FAMSAD_JOB_THREAD_CAP`), and executes remaining jobs across a `T`-worker pool with `1` internal thread each.
- **Response:**
  - `n_jobs: u32`
  - `matrices: [Matrix; n_jobs]` (in original `0..n_jobs` order).

### `0x07` `DISTANCES`
- **Request:** `AlignParams (24B)` + `as_pid: u8` (`0` = FAMSA2 indel/LCS distance, `1` = pairwise identity `LCS / min(len_i, len_j)` in `[0.0, 1.0]`) + `reserved: [u8; 3]` + `SequenceList`.
- **Response:** `n_seqs: u32` + `values: [f32; n_seqs * (n_seqs - 1) / 2]` in upper-triangular condensed order `(0,1), (0,2), ..., (0,N-1), (1,2), ..., (N-2,N-1)` (directly compatible with `kodama::linkage` and `scipy.spatial.distance.squareform`).

### `0x08` `GUIDE_TREE`
- **Request:** `AlignParams (24B)` + `SequenceList`.
- **Response:** `newick_len: u32` + `newick: [u8; newick_len]`.
