# `famsad` — Run FAMSA2 Out-of-Process from Rust or Python

`famsad` wraps the [**FAMSA 2.5.2**](https://github.com/refresh-bio/FAMSA) multiple sequence alignment engine in a standalone server binary (`bin/famsad`, `GPL-3.0-or-later`) and talks to lightweight **Rust** and **Python** client libraries (`MIT OR Apache-2.0`) over pipes (`stdin`/`stdout`) or a Unix socket.

### Why use `famsad`?
- **Clean license boundary:** Permissive applications (MIT / Apache-2.0 / proprietary) link only the zero-dependency `famsad-client` crate or `famsad_client` Python module and talk to `famsad` across a process boundary over an open binary protocol ([`PROTOCOL.md`](./PROTOCOL.md)).
- **No temporary FASTA files, no per-call startup cost:** A persistent `famsad` worker stays alive in the background and aligns sequences directly in RAM. Sending 1,000 small protein families in one batch call takes a single IPC round-trip (~1 ms overhead total).
- **Features beyond standard FAMSA CLI & MAFFT:**
  - **Align from scratch** (single family or server-scheduled multi-family batch).
  - **Add sequences or short fragments** to an existing alignment without disturbing existing columns (`--add` / `--addfragments`).
  - **Clean up an alignment after deleting sequences** (`clean_msa`: drops empty columns, merges split gap blocks in $O(R \cdot C)$ without changing residue pairings, and optionally runs local banded refinement).
  - **Merge two existing alignments** (`align_profiles`), **export pairwise distances / % identity**, or **build Newick guide trees**.
- **Portable single binary:** Automatically uses AVX-512, AVX2, AVX, or baseline SSE2 depending on the host CPU at runtime.

### Which tool / mode should I use?

| Option | License on your app | Temp files? | Extra features (`--addfragments`, `clean_msa`) | Best for |
|---|---|---|---|---|
| **`famsa` CLI** | Any (separate binary) | Yes (FASTA in/out) | No | Aligning a few large FASTA files from the shell |
| **`pyfamsa`** | **GPLv3** (linked in-process) | No | No | GPL-compatible Python scripts |
| **`famsad` (`--stdio`, default)** | **Any** (MIT/Apache-2.0 client) | No | Yes | Single Rust/Python app (e.g. `orthological`), HPC/SLURM jobs — zero setup |
| **`famsad` (`--socket`)** | **Any** (MIT/Apache-2.0 client) | No | Yes | Many separate OS processes (`multiprocessing`, Nextflow/Snakemake, web workers) sharing one server |

- **Use `famsa` CLI** if you just have a handful of FASTA files on disk.
- **Use `pyfamsa`** if you're writing a GPL-compatible Python script and only need basic `align` / `align_profiles`.
- **Use `famsad` (`--stdio`, default)** if you need permissive licensing (Rust or Python), `--addfragments` / post-deletion `clean_msa`, or fast batching of thousands of families with zero daemon management.
- **Use `famsad` (`--socket`)** only when *multiple separate OS processes* on the same machine need to share one warm `famsad` server.

### Performance across modes

`--stdio` and `--socket` perform identically (within <1%; both use Linux in-kernel buffers and the same C++ engine). Compared against upstream `famsa` CLI and `pyfamsa`:

| Workload | `famsa` CLI (v2.5.2) | `pyfamsa` (v0.7.0) | `famsad` (`--stdio` or `--socket`) |
|---|---|---|---|
| **Thousands of small families** (2–20 seqs) | **Slow** (~10–20 ms/family: process spawn + FASTA I/O + 5 ms spin calibration) | **Moderate** (~5 ms/family: thread-pool spin calibration per `Aligner` call) | **Fastest** (~0.01 ms/family batched — **100–500× faster**) |
| **Medium families w/ refinement** (e.g. 150 seqs × 1,200 aa, 8 threads) | **11.1 s** (`-t > 1` drops 50-col guided band) | **~1.9 s** (1-thread profile DP via `-DNO_PROFILE_PAR`) | **Fastest (~1.27 s)** (parallel DP + 50-col guided band preserved) |
| **One huge family** (>1,000 seqs, 8 threads, no refine) | **Tied fastest** (AVX-512 + parallel DP) | **~15–40% slower** on AVX-512 CPUs (capped at AVX2 + 1-thread profile DP) | **Tied fastest** (AVX-512 + parallel DP; IPC copy is <0.5%) |

---

## 1. Quickstart (Build & Test)

Requirements: CMake ($\ge 3.20$), a C++20 compiler (GCC / Clang), Python 3, and Rust (`cargo`) for the Rust client.

```bash
# If cloning fresh, pull the upstream FAMSA submodule:
git submodule update --init ref/FAMSA

# Build bin/famsad and the Rust client
make

# Run the Rust + Python integration and golden-reference test suites
make test
```

Check the compiled binary and detected CPU instruction set:

```bash
./bin/famsad --version
# famsad 0.1.0 (famsa 2.5.2, simd AVX512)
```

> **Note:** `ref/FAMSA` is never modified in place. At build time, [`daemon/scripts/prepare_famsa.py`](./daemon/scripts/prepare_famsa.py) copies FAMSA into `build/famsa_staged/` and applies in-memory library hooks and bug fixes there.

---

## 2. Usage

By default, both clients automatically spawn `famsad --stdio` on first use and keep a small worker pool alive for the life of your process — no daemon setup or socket files needed. (Make sure `bin/famsad` is on your `PATH`, in `./bin/famsad`, or pointed to via `FAMSAD_BIN=/path/to/famsad`.)

### Rust

Add to `Cargo.toml`:

```toml
famsad-client = { path = "../famsad/crates/famsad-client" }
```

```rust
use famsad_client::{
    AlignOptions, AlignerBackend, CleanOptions, FamsadBackend,
    GuideTreeMethod, RefineMode, align_many_ref,
};

let backend = FamsadBackend::new()
    .with_options(AlignOptions {
        guide_tree: GuideTreeMethod::Upgma, // or Sl (default), Slink, Nj
        refine_mode: RefineMode::Auto,      // Auto (<=1000 seqs), On, or Off
        ..AlignOptions::default()
    });

// 1. Align a single group
let msa = backend.align_sequences(&[
    b"MKTVRQERLKSIVRILERSKEPVSGAQ",
    b"MKTVRRLKSIVRILERSKEPVSGAQ",
])?;

// 2. Align thousands of groups in one batched IPC call (zero extra cloning)
let groups: Vec<Vec<&[u8]>> = vec![
    vec![b"MKTVRQERLKSIV", b"MKTVRRLKSIV"],
    vec![b"ACDEFGHIKLMNP", b"ACDEFGIKLMNP", b"ACDEFGHIKLMP"],
];
let batch_msas = align_many_ref(&groups, /*max_threads=*/ 8, &backend)?;

// 3. Add new sequences (or short fragments) into an existing alignment
let extended = backend.add_sequences(
    &msa,
    &[b"MKTVRQERLKWWWSIVRILERSKEPVSGAQ"],
    /*use_fragments=*/ true,
)?;

// 4. Clean up an MSA after deleting row 1 (strip empty cols + merge staggered gaps)
let cleaned = backend.clean_msa(
    &extended,
    &CleanOptions {
        keep_rows: Some(vec![0, 2]),
        condense: true,
        optimize_gaps: true,
        refine: false, // set true for an extra local polishing pass
        ..CleanOptions::default()
    },
)?;
```

### Python

```python
from famsad_client import AlignOptions, FamsadClient

opts = AlignOptions(guide_tree="upgma", refine_mode="auto")

with FamsadClient(options=opts) as client:
    # 1. Align from scratch
    msa = client.align_sequences([
        b"MKTVRQERLKSIVRILERSKEPVSGAQ",
        b"MKTVRRLKSIVRILERSKEPVSGAQ",
    ])

    # 2. Add a fragment to an existing MSA
    extended = client.add_sequences(msa, [b"MKTVRQERLKWWWSIVR"], use_fragments=True)

    # 3. Delete row 2 and clean up leftover split gaps
    cleaned = client.clean_msa(
        extended,
        keep_rows=[0, 1],
        condense=True,
        optimize_gaps=True,
    )
    print(cleaned.rows())
```

---

## 3. Repository Layout & Licensing

The repository and `famsad` server binary are licensed under **GNU GPLv3+** ([`LICENSE`](./LICENSE)), matching upstream FAMSA2. The IPC protocol specification and standalone Rust/Python client subpackages are permissively dual-licensed (`MIT OR Apache-2.0`) so non-GPL applications can talk to `famsad` across an OS process boundary without linking GPLv3 code:

| Path | License | What it is |
|---|---|---|
| [`LICENSE`](./LICENSE), [`daemon/`](./daemon/) (`bin/famsad`) | `GPL-3.0-or-later` | Repository root & standalone C++20 server wrapping FAMSA 2.5.2 |
| [`PROTOCOL.md`](./PROTOCOL.md) | `CC0-1.0 OR MIT OR Apache-2.0` | `FMS1` binary wire protocol specification |
| [`crates/famsad-client/`](./crates/famsad-client/) | `MIT OR Apache-2.0` | Zero-dependency pure-`std` Rust client crate |
| [`python/famsad_client/`](./python/famsad_client/) | `MIT OR Apache-2.0` | Zero-dependency pure-Python client package |

---

## 4. Optional: Shared Unix Socket Server

By default, clients spawn private `famsad --stdio` subprocesses automatically. If you prefer running one shared background server across multiple processes:

```bash
# Terminal 1: start shared socket server
./bin/famsad --socket /tmp/famsad.sock

# Terminal 2: any Rust or Python client automatically connects when FAMSAD_SOCKET is set
FAMSAD_SOCKET=/tmp/famsad.sock cargo test
```

Binary lookup order when `FAMSAD_SOCKET` is unset: `FAMSAD_BIN` $\to$ `./bin/famsad` $\to$ `famsad` on `PATH`.

**Threads per job:** FAMSA's parallel profile DP synchronises its threads on every DP row, so it slows down when its threads share cores via SMT. The server therefore caps the threads used *inside one job* at the number of physical cores in its CPU affinity mask. Batches still run their single-threaded jobs one per requested thread, and `distances` / the `--addfragments` worker pool (no per-row sync) are not capped. The cap is per job: several socket clients sending multi-threaded jobs at once can still oversubscribe the machine. CPU quotas from cgroups (e.g. `docker --cpus`) are not detected; pass explicit thread counts there. Set `FAMSAD_JOB_THREAD_CAP=<n>` in the server's environment to override the cap (`0` = no cap).
