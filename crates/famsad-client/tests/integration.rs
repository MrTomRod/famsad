use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use famsad_client::{
    AlignBatchJob, AlignBatchJobRef, AlignError, AlignOptions, AlignedMatrix, AlignerBackend,
    CleanOptions, FamsadBackend, GuideTreeMethod, MatrixRef, RefineMode, ScoringMatrix,
    TreeHeuristic, align_batch_jobs, align_batch_jobs_ref, align_many_with_backend,
};

fn famsad_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bin/famsad")
}

fn ungap(row: &[u8]) -> Vec<u8> {
    row.iter().copied().filter(|&b| b != b'-').collect()
}

fn strip_all_gap_cols(mat: &AlignedMatrix) -> AlignedMatrix {
    if mat.n_rows == 0 || mat.n_cols == 0 {
        return mat.clone();
    }
    let keep: Vec<usize> = (0..mat.n_cols)
        .filter(|&c| (0..mat.n_rows).any(|r| mat.row(r)[c] != b'-'))
        .collect();
    let mut data = Vec::with_capacity(mat.n_rows * keep.len());
    for r in 0..mat.n_rows {
        let row = mat.row(r);
        for &c in &keep {
            data.push(row[c]);
        }
    }
    AlignedMatrix {
        n_rows: mat.n_rows,
        n_cols: keep.len(),
        data,
    }
}

fn count_internal_gap_opens(mat: &AlignedMatrix) -> usize {
    let mut opens = 0usize;
    for r in 0..mat.n_rows {
        let row = mat.row(r);
        let Some(first) = row.iter().position(|&b| b != b'-') else {
            continue;
        };
        let last = row.iter().rposition(|&b| b != b'-').unwrap();
        let mut in_gap = false;
        for &b in &row[first..=last] {
            if b == b'-' {
                if !in_gap {
                    opens += 1;
                    in_gap = true;
                }
            } else {
                in_gap = false;
            }
        }
    }
    opens
}

struct SocketDaemonGuard {
    child: Child,
    sock_path: PathBuf,
}

impl SocketDaemonGuard {
    fn spawn(name: &str) -> Self {
        let sock_path = std::env::temp_dir().join(format!(
            "famsad-test-{}-{}.sock",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_file(&sock_path);
        let mut child = Command::new(famsad_bin())
            .arg("--socket")
            .arg(&sock_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("failed to spawn famsad --socket");

        let deadline = Instant::now() + Duration::from_secs(5);
        let backend = FamsadBackend::new().with_socket(&sock_path);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                panic!("famsad socket server exited early: {status}");
            }
            if sock_path.exists() && backend.ping().is_ok() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for famsad socket {}",
                sock_path.display()
            );
            thread::sleep(Duration::from_millis(10));
        }

        Self { child, sock_path }
    }
}

impl Drop for SocketDaemonGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.sock_path);
    }
}

#[test]
fn ping_and_backend_metadata_over_stdio() {
    let backend = FamsadBackend::new().with_stdio_bin(famsad_bin());
    let info = backend.ping().unwrap();
    assert_eq!(info.daemon_version, "0.1.0");
    assert_eq!(info.famsa_version, "2.5.2");
    assert!(!info.simd_isa.is_empty());
    assert!(info.hw_threads >= 1);

    assert_eq!(backend.name(), "famsad");
    assert_eq!(backend.version(), "2.5.2");
}

#[test]
fn empty_single_and_preflight_guards() {
    let backend = FamsadBackend::new()
        .with_stdio_bin(famsad_bin())
        .with_max_rows(2)
        .with_max_residue_len(6);

    let empty = backend.align_sequences(&[]).unwrap();
    assert_eq!(empty.n_rows, 0);
    assert_eq!(empty.n_cols, 0);

    let single = backend.align_sequences(&[b"ACDEFG"]).unwrap();
    assert_eq!(single.n_rows, 1);
    assert_eq!(single.row(0), b"ACDEFG");

    assert_eq!(
        backend.align_sequences(&[b"ACDE", b"ACDE", b"ACDE"]),
        Err(AlignError::TooManySequences { count: 3, max: 2 })
    );
    assert_eq!(
        backend.align_sequences(&[b"ACDE", b"ACDEFGH"]),
        Err(AlignError::SequenceTooLong {
            row: 1,
            len: 7,
            max: 6
        })
    );
    assert_eq!(
        backend.align_sequences(&[b"ACDE", b""]),
        Err(AlignError::EmptySequence { row: 1 })
    );
    assert_eq!(
        backend.align_sequences(&[b"AC-D", b"ACDE"]),
        Err(AlignError::GapInInput { row: 0 })
    );
    assert_eq!(
        FamsadBackend::new()
            .with_threads(0)
            .align_sequences(&[b"ACDE"]),
        Err(AlignError::InvalidThreads { threads: 0 })
    );
}

#[test]
fn scratch_msa_preserves_order_duplicates_and_nonstandard_bytes() {
    let backend = FamsadBackend::new().with_stdio_bin(famsad_bin());
    // Include duplicates (rows 0 and 4), variable lengths, and U/O/B/Z/J/X/*.
    let seqs: Vec<&[u8]> = vec![
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEEVSRQVIVQDIAYLRSLGYNIVATPRGYVL",
        b"MKTVRQERLKSUORILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNJVATPRGYVLBZX*",
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
    ];

    for gt in [
        GuideTreeMethod::Sl,
        GuideTreeMethod::Slink,
        GuideTreeMethod::Upgma,
        GuideTreeMethod::Nj,
    ] {
        let opts = AlignOptions {
            guide_tree: gt,
            refine_mode: RefineMode::Auto,
            scoring_matrix: ScoringMatrix::Pfasum43,
            ..AlignOptions::default()
        };
        let b = backend.clone().with_options(opts);
        let mat = b.align_sequences(&seqs).unwrap();
        assert_eq!(mat.n_rows, seqs.len());
        assert!(mat.n_cols >= 66);
        for (i, &orig) in seqs.iter().enumerate() {
            assert_eq!(ungap(mat.row(i)), orig, "mismatch at row {i} for {gt:?}");
        }
        // Duplicate rows 0 and 4 must align identically.
        assert_eq!(mat.row(0), mat.row(4));
    }

    // Also test all-nonstandard sequences and neutral_x wildcard probing.
    let nonstd = backend
        .align_sequences(&[b"UUUUU", b"XXXXX", b"OOOBZ"])
        .unwrap();
    assert_eq!(ungap(nonstd.row(0)), b"UUUUU");
    assert_eq!(ungap(nonstd.row(1)), b"XXXXX");
    assert_eq!(ungap(nonstd.row(2)), b"OOOBZ");

    let neutral_backend = backend.with_options(AlignOptions {
        neutral_x: true,
        ..AlignOptions::default()
    });
    let x_probe = neutral_backend
        .align_sequences(&[b"XACDEFGXIKLMNPQRSTVWYX", b"HACDEFGHIKLMNPQRSTVWYK"])
        .unwrap();
    assert_eq!(x_probe.row(0), b"XACDEFGXIKLMNPQRSTVWYX");
    assert_eq!(x_probe.row(1), b"HACDEFGHIKLMNPQRSTVWYK");
}

#[test]
fn add_sequences_full_and_fragments_preserve_base_columns() {
    let backend = FamsadBackend::new().with_stdio_bin(famsad_bin());

    let base_seqs: Vec<&[u8]> = vec![
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEEVSRQVIVQDIAYLRSLGYNIVATPRGYVL",
    ];
    let base_msa = strip_all_gap_cols(&backend.align_sequences(&base_seqs).unwrap());

    let new_frags: Vec<&[u8]> = vec![
        // Partial N-terminal fragment with a 3-residue insertion "WWW"
        b"MKTVRQERLKSWWWIVRILERSKEPVSGAQ",
        // Partial C-terminal fragment with non-standard residue 'U'
        b"AEELSVSRQVIVQDIAYLRSLGYNUVATPRGYVLAGGKK",
    ];

    for use_fragments in [false, true] {
        let combined = backend
            .add_sequences(&base_msa, &new_frags, use_fragments)
            .unwrap();
        assert_eq!(combined.n_rows, base_seqs.len() + new_frags.len());
        for (i, &orig) in base_seqs.iter().enumerate() {
            assert_eq!(ungap(combined.row(i)), orig);
        }
        for (k, &frag) in new_frags.iter().enumerate() {
            assert_eq!(ungap(combined.row(base_seqs.len() + k)), frag);
        }

        // Recovering the first 3 rows and stripping all-gap columns must reproduce base_msa!
        let base_only = AlignedMatrix::from_rows(&[
            combined.row(0),
            combined.row(1),
            combined.row(2),
        ])
        .unwrap();
        assert_eq!(
            strip_all_gap_cols(&base_only),
            base_msa,
            "base relative column alignment altered for use_fragments={use_fragments}"
        );
    }
}

#[test]
fn align_profiles_preserves_last_column_and_row_order() {
    let backend = FamsadBackend::new().with_stdio_bin(famsad_bin());

    let p1 = AlignedMatrix::from_rows(&[
        b"MKTVRQERLK-SIVRILERSK",
        b"MKTVRQERLKASIVRILERSK",
    ])
    .unwrap();
    let p2 = AlignedMatrix::from_rows(&[
        b"MKTVRQERLK-SIVRILERUW",
        b"MKTVRQERLK-SVVRILERUW",
    ])
    .unwrap();

    let merged = backend.align_profiles(&p1, &p2).unwrap();
    assert_eq!(merged.n_rows, 4);
    assert_eq!(ungap(merged.row(0)), b"MKTVRQERLKSIVRILERSK");
    assert_eq!(ungap(merged.row(1)), b"MKTVRQERLKASIVRILERSK");
    assert_eq!(ungap(merged.row(2)), b"MKTVRQERLKSIVRILERUW");
    assert_eq!(ungap(merged.row(3)), b"MKTVRQERLKSVVRILERUW");
    // Final column 'K' / 'W' must be aligned together in the last column (no off-by-one split!).
    let last = merged.n_cols - 1;
    assert_eq!(merged.row(0)[last], b'K');
    assert_eq!(merged.row(1)[last], b'K');
    assert_eq!(merged.row(2)[last], b'W');
    assert_eq!(merged.row(3)[last], b'W');
}

#[test]
fn clean_msa_post_deletion_condenses_optimizes_staggered_gaps_and_refines() {
    let backend = FamsadBackend::new().with_stdio_bin(famsad_bin());

    // Suppose row 0 was an outlier with insertions that split gap columns across rows 1..=3:
    // After deleting row 0:
    // - Column 4 is all-gap ('-') across rows 1..=3 -> Condense removes it.
    // - The remaining columns around the indel have staggered exchangeable gap blocks:
    //   row 1: A C D E - - P Q - - F G H I   (2 internal gap opens!)
    //   row 2: A C D E - - - - R S F G H I   (1 internal gap open)
    //   row 3: A C D E - - P Q - - F G H I   (2 internal gap opens!)
    // Wait: let's also include a flanking column so OptimizeGaps merges an internal split gap!
    // Look closely at:
    //   row 1: A C D - - K L M N   (gap on left of K, contiguous with gap if exchanged!)
    //   row 2: A C - X - - L M N   -> if col 3 ('D'/'-') and col 4 ('-'/'X') or multi-col block:
    // Let's trace FAMSA2's OptimizeGaps criterion (`n_gap_open_balance < 0`):
    //   row 1: A C D E - - G H I J   (1 gap open of len 2 at cols 5..6)
    //   row 2: A C - - F - G H I J   (1 gap open of len 2 at cols 3..4 AND 1 gap open of len 1 at col 6 = 2 gap opens!)
    //   row 3: A C - - F - G H I J   (2 gap opens!)
    // Notice NO column in rows 1..=3 is all-gap:
    //   col 3: D, -, -
    //   col 4: E, -, -
    //   col 5: -, F, F
    //   col 6: -, -, - (suppose row 0 had W at col 6!)
    // Wait: once row 0 is deleted and col 6 is condensed:
    //   row 1: A C D E - - G H I J  (wait: if col 6 had Y in row 1: A C D E - Y G H I J -> 1 gap open;
    //   what if row 1 is `A C - D E - G H I J` (2 gap opens: before D and after E!),
    //   row 2 is `A C - - - F G H I J` (1 gap open of len 3),
    //   row 3 is `A C - D E - G H I J` (2 gap opens: before D and after E!))?
    //   Check every column of rows 1..3:
    //     col 1: A, A, A
    //     col 2: C, C, C
    //     col 3: -, -, -  (was held by deleted row 0!)
    //     col 4: D, -, D
    //     col 5: E, -, E
    //     col 6: -, F, -
    //     col 7: G, G, G
    //   Even WITHOUT an all-gap col 3, look at:
    //     row 1: A C - D E - G H I J  (if row 4 has X at col 3: `A C X - - - G H I J` -> 1 gap open)
    //     Wait: with 3 surviving rows:
    //       row 1: A C D E - G H I J  (after condensing col 3, row 1 has 1 gap open at col 5)
    //     What if NO column is all-gap at all, yet gap opens are split?!
    //     Look:
    //       row 1 (surviving): A C - D E - G H I J   (2 gap opens!)
    //       row 2 (surviving): A C X - - - G H I J   (1 gap open!)
    //       row 3 (surviving): A C - D E - G H I J   (2 gap opens!)
    //       row 4 (surviving): A C X - - Y G H I J   (1 gap open!)
    //     Check columns 3..6 across rows 1..4:
    //       col 3: -, X, -, X  (NOT all-gap!)
    //       col 4: D, -, D, -  (NOT all-gap!)
    //       col 5: E, -, E, -  (NOT all-gap!)
    //       col 6: -, -, -, Y  (NOT all-gap!)
    //     Naive all-gap stripping CANNOT touch ANY column here — rows 1 & 3 keep TWO separate gap opens (`-DE-`)!
    //     Now watch what happens if FAMSA2 exchanges `(col 3: -/X)` with `(cols 4..5: DE/--)` -> `ACDE--GHIJ` vs `AC--XYGHIJ`:
    //       row 1 becomes: A C D E - - G H I J (1 gap open instead of 2!)
    //       row 2 becomes: A C - - X - G H I J -> wait, row 4 becomes: A C - - X Y G H I J (1 gap open!)
    //       Total gap opens drop from 6 down to 4!!
    let msa_with_deleted_row0 = AlignedMatrix::from_rows(&[
        b"ACXDEWGHIJ", // row 0: to be deleted!
        b"AC-DE-GHIJ", // row 1: 2 internal gap opens!
        b"ACX---GHIJ", // row 2: 1 internal gap open
        b"AC-DE-GHIJ", // row 3: 2 internal gap opens!
        b"ACX--YGHIJ", // row 4: 1 internal gap open
    ])
    .unwrap();

    // Reorder row 4 to row #0 (simulating new anchor promotion in `orthological remove`)
    // and keep rows [4, 1, 2, 3] (dropping row 0).
    let keep = vec![4, 1, 2, 3];

    let condense_only = backend
        .clean_msa(
            &msa_with_deleted_row0,
            &CleanOptions {
                keep_rows: Some(keep.clone()),
                condense: true,
                optimize_gaps: false,
                refine: false,
                ..CleanOptions::default()
            },
        )
        .unwrap();

    let gap_optimized = backend
        .clean_msa(
            &msa_with_deleted_row0,
            &CleanOptions {
                keep_rows: Some(keep.clone()),
                condense: true,
                optimize_gaps: true,
                refine: false,
                ..CleanOptions::default()
            },
        )
        .unwrap();

    assert_eq!(condense_only.n_rows, 4);
    assert_eq!(gap_optimized.n_rows, 4);
    // Verify exact sequence content & anchor-first row order [4, 1, 2, 3] are preserved:
    for (out_r, &orig_r) in keep.iter().enumerate() {
        assert_eq!(
            ungap(gap_optimized.row(out_r)),
            ungap(msa_with_deleted_row0.row(orig_r))
        );
    }

    let opens_before = count_internal_gap_opens(&condense_only);
    let opens_after = count_internal_gap_opens(&gap_optimized);
    assert!(
        opens_after < opens_before,
        "expected FAMSA2 OptimizeGaps to reduce internal gap opens: before={opens_before}, after={opens_after}\nbefore={:?}\nafter={:?}",
        condense_only.clone().into_rows(),
        gap_optimized.clone().into_rows()
    );

    // Also test full Refine + column occupancy trimming on surviving MSA:
    let refined_and_trimmed = backend
        .clean_msa(
            &msa_with_deleted_row0,
            &CleanOptions {
                keep_rows: Some(keep),
                condense: true,
                optimize_gaps: true,
                refine: true,
                n_refinements: 30,
                min_occupancy: Some(0.5),
            },
        )
        .unwrap();
    assert_eq!(refined_and_trimmed.n_rows, 4);
    assert!(refined_and_trimmed.n_cols <= gap_optimized.n_cols);
}

#[test]
fn batch_jobs_and_unix_socket_concurrency() {
    let daemon = SocketDaemonGuard::spawn("batch-socket");
    let backend = Arc::new(
        FamsadBackend::new()
            .with_socket(&daemon.sock_path)
            .with_options(AlignOptions {
                refine_mode: RefineMode::Off,
                ..AlignOptions::default()
            }),
    );

    let groups: Vec<Vec<Vec<u8>>> = vec![
        vec![b"ACDEFGHIKLMNP".to_vec(), b"ACDEFHIKLMNP".to_vec()],
        vec![b"MKTVRQERLKSIVRILERSKEPVSGAQ".to_vec()],
        vec![
            b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG".to_vec(),
            b"MKTVRQERLKSVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG".to_vec(),
            b"MKTVRQERLKSIVRILERSKEPVSGAQLAEEVSRQVIVQDIAYLRSLGYNIVATPRGYVL".to_vec(),
        ],
        vec![],
    ];

    let batch_1 = align_many_with_backend(&groups, 1, &backend).unwrap();
    let batch_4 = align_many_with_backend(&groups, 4, &backend).unwrap();
    assert_eq!(batch_1, batch_4);
    assert_eq!(batch_4[3].n_rows, 0);
    assert_eq!(batch_4[1].n_rows, 1);

    // Mixed AlignBatchJob batch (Scratch + AddToBase + AlignProfiles + CleanMsa).
    let base = batch_4[2].clone();
    let jobs = vec![
        AlignBatchJob::Scratch(groups[0].clone()),
        AlignBatchJob::AddToBase {
            base: base.clone(),
            new_seqs: vec![b"MKTVRQERLKSIVRILERSKEPVSGAQ".to_vec()],
        },
        AlignBatchJob::AlignProfiles {
            profile1: batch_4[0].clone(),
            profile2: batch_4[0].clone(),
        },
        AlignBatchJob::CleanMsa {
            msa: base,
            options: CleanOptions {
                keep_rows: Some(vec![2, 0]),
                ..CleanOptions::default()
            },
        },
    ];

    let mixed_out = align_batch_jobs(&jobs, true, 2, 4, &backend).unwrap();
    assert_eq!(mixed_out.len(), 4);
    assert_eq!(mixed_out[0].n_rows, 2);
    assert_eq!(mixed_out[1].n_rows, 4);
    assert_eq!(mixed_out[2].n_rows, 4);
    assert_eq!(mixed_out[3].n_rows, 2);

    // Hammer the Unix socket daemon from 8 concurrent client threads.
    let mut handles = Vec::new();
    for t in 0..8usize {
        let b = Arc::clone(&backend);
        handles.push(thread::spawn(move || {
            for iter in 0..10usize {
                let s1 = format!("MKTVRQERLKSIVRILERSKEPVSGAQ{}", "A".repeat((t + iter) % 5));
                let s2 = "MKTVRQERLKSVRILERSKEPVSGAQ";
                let m = b.align_sequences(&[s1.as_bytes(), s2.as_bytes()]).unwrap();
                assert_eq!(ungap(m.row(0)), s1.as_bytes());
                assert_eq!(ungap(m.row(1)), s2.as_bytes());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn distances_pid_guide_tree_and_medoid_mode() {
    let backend = FamsadBackend::new()
        .with_stdio_bin(famsad_bin())
        .with_threads(4);

    let seqs: Vec<&[u8]> = vec![
        b"ACDEFGHIKLMNPQRSTVWY",
        b"ACDEFGHIKLMNPQRSTVWY", // identical to 0
        b"ACDEFGHIKLMNPQRSAAAA", // 16/20 = 0.80 PID vs 0
        b"WWWWWWWWWWWWWWWWWWWW",
    ];

    let pids = backend.compute_distances(&seqs, true).unwrap();
    // Upper-triangle pairs for N=4: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) -> 6 entries.
    assert_eq!(pids.len(), 6);
    assert!((pids[0] - 1.0).abs() < 1e-6, "PID(0,1) should be 1.0, got {}", pids[0]);
    assert!((pids[1] - 0.8).abs() < 1e-6, "PID(0,2) should be 0.8, got {}", pids[1]);
    assert!((pids[3] - 0.8).abs() < 1e-6, "PID(1,2) should be 0.8, got {}", pids[3]);
    assert!(pids[2] < 0.2);

    let dists = backend.compute_distances(&seqs, false).unwrap();
    assert_eq!(dists.len(), 6);
    assert!(dists[0].abs() < 1e-6, "dist(0,1) should be 0.0, got {}", dists[0]);
    assert!(dists[1] > 0.0 && dists[1] < dists[2]);

    let newick = backend.build_tree(&seqs).unwrap();
    assert!(newick.ends_with(';'), "invalid Newick: {newick}");
    for leaf in ["0:", "1:", "2:", "3:"] {
        assert!(newick.contains(leaf), "missing leaf {leaf} in {newick}");
    }

    // Medoid tree heuristic with small medoid_threshold (20) on 40 synthetic homologs.
    let medoid_backend = FamsadBackend::new()
        .with_stdio_bin(famsad_bin())
        .with_threads(2)
        .with_options(AlignOptions {
            guide_tree: GuideTreeMethod::Sl,
            tree_heuristic: TreeHeuristic::Medoid,
            refine_mode: RefineMode::Off,
            medoid_threshold: 20,
            ..AlignOptions::default()
        });
    let synth: Vec<Vec<u8>> = (0..40usize)
        .map(|i| {
            format!(
                "MKTVRQERLKSIVRILERSKEPVSGAQ{}LAEELSVSRQVIVQDIAYLR",
                "A".repeat(i % 6)
            )
            .into_bytes()
        })
        .collect();
    let refs: Vec<&[u8]> = synth.iter().map(Vec::as_slice).collect();
    let msa = medoid_backend.align_sequences(&refs).unwrap();
    assert_eq!(msa.n_rows, 40);
    for (i, orig) in synth.iter().enumerate() {
        assert_eq!(&ungap(msa.row(i)), orig);
    }
}

#[test]
fn global_pool_reuse_zero_clone_batch_ref_and_multithread_refine_determinism() {
    // 1. Constructing and dropping FamsadBackend::new() 40 times reuses the warm process-wide
    //    worker pool instead of cold-spawning/killing famsad 40 times.
    let _warmup = FamsadBackend::new().ping().unwrap();
    let t0 = Instant::now();
    for _ in 0..40 {
        let ephemeral = FamsadBackend::new().with_options(AlignOptions {
            refine_mode: RefineMode::Off,
            ..AlignOptions::default()
        });
        let mat = ephemeral
            .align_sequences(&[b"MKTVRQERLKSIVRILERSK", b"MKTVRQERLKSVRILERSK"])
            .unwrap();
        assert_eq!(mat.n_rows, 2);
    }
    assert!(
        t0.elapsed() < Duration::from_millis(250),
        "40 ephemeral FamsadBackend::new() calls took {:?} (expected warm pool reuse)",
        t0.elapsed()
    );

    // 2. Zero-clone AlignBatchJobRef + MatrixRef + single-seq --add fast path.
    let backend = FamsadBackend::new().with_options(AlignOptions {
        refine_mode: RefineMode::Off,
        ..AlignOptions::default()
    });
    let base = backend
        .align_sequences(&[
            b"MKTVRQERLKSIVRILERSKEPVSGAQ",
            b"MKTVRQERLKSVRILERSKEPVSGAQ",
            b"MKTVRQERLKSIVRILEREPVSGAQ",
        ])
        .unwrap();
    let new_single: &[&[u8]] = &[b"MKTVRQERLKSWWWIVRILERSKEPVSGAQ"];
    let ref_jobs = [
        AlignBatchJobRef::Scratch(&[b"ACDEFGHIK".as_slice(), b"ACDEFHIK".as_slice()]),
        AlignBatchJobRef::AddToBase {
            base: MatrixRef::new(base.n_rows, base.n_cols, &base.data),
            new_seqs: new_single,
        },
    ];
    let res_full = align_batch_jobs_ref(&ref_jobs, false, 2, 2, &backend).unwrap();
    let res_frag = align_batch_jobs_ref(&ref_jobs, true, 2, 2, &backend).unwrap();
    assert_eq!(res_full[1], res_frag[1]);
    assert_eq!(ungap(res_full[1].row(3)), new_single[0]);

    // 3. 1-thread vs 8-thread refinement determinism (guided 50-col band preserved at nt > 1).
    let refine_seqs: Vec<&[u8]> = vec![
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEEVSRQVIVQDIAYLRSLGYNIVATPRGYVL",
        b"MKTVRQERLKSIVRILERSKEPVSGAQAAALAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGGK",
        b"TVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG",
        b"MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRGYNIVATPRGYVLAGG",
    ];
    let r_opts = AlignOptions {
        guide_tree: GuideTreeMethod::Upgma,
        refine_mode: RefineMode::On,
        n_refinements: 50,
        ..AlignOptions::default()
    };
    let m1 = FamsadBackend::new()
        .with_options(r_opts.clone())
        .with_threads(1)
        .align_sequences(&refine_seqs)
        .unwrap();
    let m8 = FamsadBackend::new()
        .with_options(r_opts)
        .with_threads(8)
        .align_sequences(&refine_seqs)
        .unwrap();
    assert_eq!(m1, m8, "refinement differed between 1 and 8 threads");
}

#[test]
fn review_regressions_zero_lcs_nul_bytes_terminal_gaps_and_zero_cols() {
    // 1. Disjoint sequences with zero shared amino acids (lcs == 0) across all guide trees
    //    (SL, SLINK, UPGMA, NJ) and heuristics (None, Medoid, PartTree).
    let disjoint: &[&[u8]] = &[b"AAAA", b"CCCC", b"GGGG", b"TTTT", b"XXXX", b"WWWW"];
    for gt in [
        GuideTreeMethod::Sl,
        GuideTreeMethod::Slink,
        GuideTreeMethod::Upgma,
        GuideTreeMethod::Nj,
    ] {
        for heur in [
            TreeHeuristic::None,
            TreeHeuristic::Medoid,
            TreeHeuristic::PartTree,
        ] {
            let backend = FamsadBackend::new()
                .with_stdio_bin(famsad_bin())
                .with_threads(2)
                .with_options(AlignOptions {
                    guide_tree: gt,
                    tree_heuristic: heur,
                    medoid_threshold: 2,
                    refine_mode: RefineMode::On,
                    n_refinements: 10,
                    ..AlignOptions::default()
                });
            let msa = backend.align_sequences(disjoint).unwrap();
            assert_eq!(msa.n_rows, disjoint.len());
            for (i, &orig) in disjoint.iter().enumerate() {
                assert_eq!(ungap(msa.row(i)), orig);
            }
            let nwk = backend.build_tree(disjoint).unwrap();
            assert!(nwk.ends_with(';'));
        }
    }

    // 2. Printable ASCII > 'Z' ('_', '~') preserved verbatim without -32 mangling,
    //    while NUL (0x00) and control characters are rejected cleanly.
    let backend = FamsadBackend::new().with_stdio_bin(famsad_bin());
    let punct = backend
        .align_sequences(&[b"ACDE_FG~HI", b"ACDE_FG~HK"])
        .unwrap();
    assert_eq!(ungap(punct.row(0)), b"ACDE_FG~HI");
    assert_eq!(ungap(punct.row(1)), b"ACDE_FG~HK");
    assert!(backend.align_sequences(&[b"A\0C", b"ADC"]).is_err());
    assert!(backend.align_sequences(&[b"A\nC", b"ADC"]).is_err());

    // 3. Thread counts > 256 are clamped safely without overflowing active_thread_pool_v2.
    let high_t = FamsadBackend::new()
        .with_stdio_bin(famsad_bin())
        .with_threads(512)
        .align_sequences(&[b"MKTVRQERLKSIV", b"MKTVRRLKSIV", b"MKTVRQERLKSII"])
        .unwrap();
    assert_eq!(high_t.n_rows, 3);

    // 4. Right-terminal gap penalty parity in --addfragments / 1-seq --add when base already
    //    contains trailing terminal gaps at base_width.
    let base_with_trailing_gaps =
        AlignedMatrix::from_rows(&[b"ACDEFG-", b"ACDEF--", b"ACDEFGH"]).unwrap();
    let single_overhang: &[&[u8]] = &[b"ACDEFGHIK"];
    let single_profile = AlignedMatrix::from_rows(single_overhang).unwrap();
    let no_ref_backend = FamsadBackend::new()
        .with_stdio_bin(famsad_bin())
        .with_options(AlignOptions {
            refine_mode: RefineMode::Off,
            ..AlignOptions::default()
        });
    let via_add = no_ref_backend
        .add_sequences(&base_with_trailing_gaps, single_overhang, false)
        .unwrap();
    let via_frag = no_ref_backend
        .add_sequences(&base_with_trailing_gaps, single_overhang, true)
        .unwrap();
    let via_prof = no_ref_backend
        .align_profiles(&base_with_trailing_gaps, &single_profile)
        .unwrap();
    assert_eq!(via_add, via_prof);
    assert_eq!(via_frag, via_prof);

    // 5. 0-column CLEAN_MSA output preserves row count when re-cleaned, and row() bounds-checks.
    let gappy = AlignedMatrix::from_rows(&[b"A-C", b"-BC", b"AB-"]).unwrap();
    let trimmed = backend
        .clean_msa(
            &gappy,
            &CleanOptions {
                min_occupancy: Some(1.0),
                ..CleanOptions::default()
            },
        )
        .unwrap();
    assert_eq!((trimmed.n_rows, trimmed.n_cols), (3, 0));
    let recleaned = backend
        .clean_msa(&trimmed, &CleanOptions::default())
        .unwrap();
    assert_eq!((recleaned.n_rows, recleaned.n_cols), (3, 0));
    assert_eq!(recleaned.row(2), b"");
    let oob = std::panic::catch_unwind(|| {
        let _ = recleaned.row(3);
    });
    assert!(oob.is_err(), "row(3) on 3x0 matrix must panic");
}
