/*
 * famsad — Standalone in-memory FAMSA2 worker & Unix socket daemon.
 *
 * License: GNU General Public License v3.0 or later (GPL-3.0-or-later).
 * Wraps the FAMSA2 C++ alignment engine (https://github.com/refresh-bio/FAMSA)
 * behind the binary length-framed FMS1 IPC protocol (see ../PROTOCOL.md) over
 * stdin/stdout pipes (--stdio) or a Unix domain stream socket (--socket <path>).
 */

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/defs.h"
#include "core/params.h"
#include "core/profile.h"
#include "core/scoring_matrix.h"
#include "core/sequence.h"
#include "core/version.h"
#include "lcs/lcsbp.h"
#include "msa.h"
#include "tree/AbstractTreeGenerator.hpp"
#include "tree/GuideTree.h"
#include "tree/NewickParser.h"
#include "utils/log.h"

namespace {

constexpr const char* FAMSAD_VERSION = "0.1.0";
constexpr uint8_t MAGIC[4] = {'F', 'M', 'S', '1'};
constexpr uint32_t MAX_PAYLOAD_LEN = 1024u * 1024u * 1024u; // 1 GiB frame guard
constexpr uint32_t MAX_FAMSA_THREADS = 256u; // refresh::active_thread_pool_v2 hard limit
constexpr size_t MAX_SOCKET_CLIENTS = 128u;

// Opcodes
constexpr uint8_t OP_PING           = 0x01;
constexpr uint8_t OP_ALIGN          = 0x02;
constexpr uint8_t OP_ADD            = 0x03;
constexpr uint8_t OP_ALIGN_PROFILES = 0x04;
constexpr uint8_t OP_CLEAN_MSA      = 0x05;
constexpr uint8_t OP_BATCH          = 0x06;
constexpr uint8_t OP_DISTANCES      = 0x07;
constexpr uint8_t OP_GUIDE_TREE     = 0x08;

// Response status codes
constexpr uint8_t STATUS_OK               = 0x00;
constexpr uint8_t STATUS_INVALID_ARGUMENT = 0x01;
constexpr uint8_t STATUS_PROTOCOL_ERROR   = 0x02;
constexpr uint8_t STATUS_INTERNAL_ERROR   = 0x03;

// AlignParams flags
constexpr uint32_t FLAG_KEEP_DUPLICATES       = 0x01;
constexpr uint32_t FLAG_NEUTRAL_X             = 0x02;
constexpr uint32_t FLAG_DISABLE_GAP_RESCALING = 0x04;
constexpr uint32_t FLAG_DISABLE_GAP_OPT       = 0x08;
constexpr uint32_t FLAG_REFINE_PROFILE_MERGE  = 0x10;

// CleanMsa flags
constexpr uint32_t CLEAN_CONDENSE     = 0x01;
constexpr uint32_t CLEAN_OPTIMIZE_GAP = 0x02;
constexpr uint32_t CLEAN_REFINE       = 0x04;
constexpr uint32_t CLEAN_TRIM_COLUMNS = 0x08;

struct InvalidArgumentError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ProtocolError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Little-endian binary reader over a byte slice.
class ByteReader {
    const uint8_t* ptr_;
    size_t len_;
    size_t pos_{0};

public:
    ByteReader(const uint8_t* ptr, size_t len) : ptr_(ptr), len_(len) {}

    size_t remaining() const { return len_ - pos_; }

    void require(uint64_t n) const {
        if (n > static_cast<uint64_t>(len_ - pos_)) {
            throw ProtocolError("truncated request payload");
        }
    }

    uint8_t read_u8() {
        require(1);
        return ptr_[pos_++];
    }

    uint32_t read_u32() {
        require(4);
        uint32_t v = static_cast<uint32_t>(ptr_[pos_]) |
                     (static_cast<uint32_t>(ptr_[pos_ + 1]) << 8) |
                     (static_cast<uint32_t>(ptr_[pos_ + 2]) << 16) |
                     (static_cast<uint32_t>(ptr_[pos_ + 3]) << 24);
        pos_ += 4;
        return v;
    }

    float read_f32() {
        uint32_t bits = read_u32();
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        return f;
    }

    void skip(size_t n) {
        require(n);
        pos_ += n;
    }

    std::string_view read_slice(size_t n) {
        require(n);
        std::string_view sv(reinterpret_cast<const char*>(ptr_ + pos_), n);
        pos_ += n;
        return sv;
    }
};

// Little-endian binary writer appending to a byte vector.
class ByteWriter {
    std::vector<uint8_t>& buf_;

public:
    explicit ByteWriter(std::vector<uint8_t>& buf) : buf_(buf) {}

    void reserve(size_t n) { buf_.reserve(buf_.size() + n); }

    void write_u8(uint8_t v) { buf_.push_back(v); }

    void write_u16(uint16_t v) {
        buf_.push_back(static_cast<uint8_t>(v & 0xFF));
        buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    }

    void write_u32(uint32_t v) {
        buf_.push_back(static_cast<uint8_t>(v & 0xFF));
        buf_.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        buf_.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        buf_.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    }

    void write_f32(float f) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(uint32_t));
        write_u32(bits);
    }

    void write_str16(std::string_view s) {
        if (s.size() > 65535) {
            throw std::runtime_error("string exceeds u16 length");
        }
        write_u16(static_cast<uint16_t>(s.size()));
        buf_.insert(buf_.end(), s.begin(), s.end());
    }

    void write_bytes(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf_.insert(buf_.end(), p, p + n);
    }
};

struct WireAlignParams {
    uint32_t n_threads{1};
    uint8_t gt_method{0};
    uint8_t gt_heuristic{0};
    uint8_t refine_mode{0};
    uint8_t scoring_matrix{0};
    uint32_t flags{0};
    uint32_t n_refinements{0};
    uint32_t thr_refinement{0};
    uint32_t medoid_threshold{0};
};

WireAlignParams parse_align_params(ByteReader& r) {
    WireAlignParams p;
    p.n_threads = r.read_u32();
    p.gt_method = r.read_u8();
    p.gt_heuristic = r.read_u8();
    p.refine_mode = r.read_u8();
    p.scoring_matrix = r.read_u8();
    p.flags = r.read_u32();
    p.n_refinements = r.read_u32();
    p.thr_refinement = r.read_u32();
    p.medoid_threshold = r.read_u32();
    return p;
}

inline bool is_valid_printable_residue_or_gap(uint8_t b, bool allow_gap) {
    if (b < 0x21u || b > 0x7Eu) {
        return false;
    }
    if (!allow_gap && b == static_cast<uint8_t>('-')) {
        return false;
    }
    return true;
}

std::vector<std::string_view> parse_sequence_list(ByteReader& r, bool forbid_empty_and_gaps = true) {
    uint32_t n_seqs = r.read_u32();
    r.require(static_cast<uint64_t>(n_seqs) * 4ull);
    std::vector<uint32_t> lengths(n_seqs);
    uint64_t total_bytes = 0;
    for (uint32_t i = 0; i < n_seqs; ++i) {
        lengths[i] = r.read_u32();
        total_bytes += lengths[i];
    }
    r.require(total_bytes);

    std::vector<std::string_view> seqs;
    seqs.reserve(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        std::string_view sv = r.read_slice(lengths[i]);
        if (forbid_empty_and_gaps && sv.empty()) {
            throw InvalidArgumentError("sequence at row " + std::to_string(i) + " is empty");
        }
        for (char ch : sv) {
            const auto b = static_cast<uint8_t>(ch);
            if (forbid_empty_and_gaps && b == static_cast<uint8_t>('-')) {
                throw InvalidArgumentError(
                    "sequence at row " + std::to_string(i) + " contains a gap character ('-')");
            }
            if (!is_valid_printable_residue_or_gap(b, /*allow_gap=*/!forbid_empty_and_gaps)) {
                throw InvalidArgumentError(
                    "sequence at row " + std::to_string(i) +
                    " contains invalid non-printable/non-ASCII byte (" + std::to_string(b) + ")");
            }
        }
        seqs.push_back(sv);
    }
    return seqs;
}

struct MatrixView {
    uint32_t n_rows{0};
    uint32_t n_cols{0};
    std::string_view data;

    std::string_view row(uint32_t r) const {
        return data.substr(static_cast<size_t>(r) * n_cols, n_cols);
    }
};

MatrixView parse_matrix_view(ByteReader& r) {
    MatrixView m;
    m.n_rows = r.read_u32();
    m.n_cols = r.read_u32();
    if (m.n_rows == 0 && m.n_cols != 0) {
        throw InvalidArgumentError("matrix with 0 rows must have 0 cols");
    }
    uint64_t total = static_cast<uint64_t>(m.n_rows) * static_cast<uint64_t>(m.n_cols);
    if (total > r.remaining()) {
        throw ProtocolError("matrix data exceeds payload bounds");
    }
    m.data = r.read_slice(static_cast<size_t>(total));
    for (char ch : m.data) {
        const auto b = static_cast<uint8_t>(ch);
        if (!is_valid_printable_residue_or_gap(b, /*allow_gap=*/true)) {
            throw InvalidArgumentError(
                "aligned matrix contains invalid non-printable/non-ASCII byte (" +
                std::to_string(b) + ")");
        }
    }
    return m;
}

struct OwnedMatrix {
    uint32_t n_rows{0};
    uint32_t n_cols{0};
    std::vector<uint8_t> data;
};

void write_matrix(ByteWriter& w, const OwnedMatrix& m) {
    w.write_u32(m.n_rows);
    w.write_u32(m.n_cols);
    if (!m.data.empty()) {
        w.write_bytes(m.data.data(), m.data.size());
    }
}

// Logical CPUs this process may run on (affinity mask, falls back to hardware_concurrency).
uint32_t default_hw_threads() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
        int c = CPU_COUNT(&set);
        if (c > 0) {
            return static_cast<uint32_t>(c);
        }
    }
    unsigned int hc = std::thread::hardware_concurrency();
    return hc > 0 ? hc : 1u;
}

// Physical cores in the affinity mask (SMT siblings counted once).
uint32_t physical_cores_in_affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) != 0) {
        return default_hw_threads();
    }
    std::set<std::string> cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &set)) {
            continue;
        }
        std::ifstream f(
            "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        std::string siblings;
        if (!(f >> siblings)) {
            siblings = "cpu" + std::to_string(cpu);
        }
        cores.insert(siblings);
    }
    return cores.empty() ? default_hw_threads() : static_cast<uint32_t>(cores.size());
}

// Upper bound on threads used *inside one FAMSA job*. FAMSA's parallel profile DP synchronises
// all its threads on every DP row, so threads sharing a core via SMT (or time-sliced on an
// oversubscribed CPU) slow the whole job down. Defaults to physical cores in the affinity mask;
// FAMSAD_JOB_THREAD_CAP=<n> overrides it (0 = no cap). Not applied to barrier-free work
// (OP_DISTANCES, the --addfragments worker pool, the batch pool of single-threaded jobs).
// The cap is per job: concurrent socket clients can still oversubscribe the machine.
uint32_t job_thread_cap() {
    static const uint32_t cap = [] {
        if (const char* env = std::getenv("FAMSAD_JOB_THREAD_CAP"); env != nullptr && *env != '\0') {
            char* end = nullptr;
            errno = 0;
            unsigned long v = std::strtoul(env, &end, 10);
            if (env[0] >= '0' && env[0] <= '9' && end != env && *end == '\0' && errno == 0) {
                return v == 0 ? std::numeric_limits<uint32_t>::max()
                              : static_cast<uint32_t>(std::min<unsigned long>(v, UINT32_MAX));
            }
            std::fprintf(stderr, "famsad: ignoring invalid FAMSAD_JOB_THREAD_CAP=%s\n", env);
        }
        return std::max<uint32_t>(1u, physical_cores_in_affinity());
    }();
    return cap;
}

const char* simd_name(instruction_set_t isa) {
    switch (isa) {
        case instruction_set_t::none:   return "NONE";
        case instruction_set_t::sse:    return "SSE";
        case instruction_set_t::sse2:   return "SSE2";
        case instruction_set_t::sse3:   return "SSE3";
        case instruction_set_t::sse3s:  return "SSSE3";
        case instruction_set_t::sse41:  return "SSE41";
        case instruction_set_t::sse42:  return "SSE42";
        case instruction_set_t::avx:    return "AVX";
        case instruction_set_t::avx2:   return "AVX2";
        case instruction_set_t::avx512: return "AVX512";
        case instruction_set_t::neon:   return "NEON";
    }
    return "UNKNOWN";
}

uint32_t requested_threads(const WireAlignParams& wp, uint32_t default_threads_if_zero) {
    return wp.n_threads > 0 ? wp.n_threads : default_threads_if_zero;
}

CParams build_cparams(
    const WireAlignParams& wp,
    uint32_t default_threads_if_zero = 1,
    bool apply_job_thread_cap = true) {
    CParams params;
    params.verbose_mode = false;
    params.very_verbose_mode = false;
    params.n_threads = requested_threads(wp, default_threads_if_zero);
    if (apply_job_thread_cap) {
        params.n_threads = std::min<uint32_t>(params.n_threads, job_thread_cap());
    }
    params.n_threads = std::clamp<uint32_t>(params.n_threads, 1u, MAX_FAMSA_THREADS);

    switch (wp.gt_method) {
        case 0: params.gt_method = GT::MST_Prim; break;
        case 1: params.gt_method = GT::SLINK; break;
        case 2: params.gt_method = GT::UPGMA; break;
        case 3: params.gt_method = GT::NJ; break;
        default:
            throw InvalidArgumentError("invalid gt_method code: " + std::to_string(wp.gt_method));
    }

    switch (wp.gt_heuristic) {
        case 0: params.gt_heuristic = GT::None; break;
        case 1: params.gt_heuristic = GT::ClusterTree; break;
        case 2: params.gt_heuristic = GT::PartTree; break;
        default:
            throw InvalidArgumentError(
                "invalid gt_heuristic code: " + std::to_string(wp.gt_heuristic));
    }

    switch (wp.refine_mode) {
        case 0: params.refinement_mode = Refinement::AUTO; break;
        case 1: params.refinement_mode = Refinement::OFF; break;
        case 2: params.refinement_mode = Refinement::ON; break;
        default:
            throw InvalidArgumentError(
                "invalid refine_mode code: " + std::to_string(wp.refine_mode));
    }

    switch (wp.scoring_matrix) {
        case 0: params.matrix_type = ScoringMatrices::matrix_type_t::PFASUM43; break;
        case 1: params.matrix_type = ScoringMatrices::matrix_type_t::PFASUM31; break;
        case 2: params.matrix_type = ScoringMatrices::matrix_type_t::PFASUM60; break;
        case 3: params.matrix_type = ScoringMatrices::matrix_type_t::MIQS; break;
        default:
            throw InvalidArgumentError(
                "invalid scoring_matrix code: " + std::to_string(wp.scoring_matrix));
    }

    params.keepDuplicates = (wp.flags & FLAG_KEEP_DUPLICATES) != 0;
    params.enable_gap_rescaling = (wp.flags & FLAG_DISABLE_GAP_RESCALING) == 0;
    params.enable_gap_optimization = (wp.flags & FLAG_DISABLE_GAP_OPT) == 0;

    if (wp.n_refinements > 0) {
        params.n_refinements = wp.n_refinements;
    }
    if (wp.thr_refinement > 0) {
        params.thr_refinement = wp.thr_refinement;
    }
    if (wp.medoid_threshold > 0) {
        const int m_thr = static_cast<int>(std::min<uint32_t>(
            wp.medoid_threshold, static_cast<uint32_t>(std::numeric_limits<int>::max())));
        if (m_thr < params.medoid.num_seeds) {
            params.medoid.num_seeds = std::max(2, m_thr);
        }
        params.medoid.threshold = m_thr;
        params.medoid.sample_size = std::max(params.medoid.sample_size, m_thr);
    }

    return params;
}

void apply_post_init_overrides(CFAMSA& famsa, const WireAlignParams& wp) {
    if ((wp.flags & FLAG_NEUTRAL_X) != 0) {
        const size_t x = static_cast<size_t>(UNKNOWN_SYMBOL);
        if (x < famsa.score_matrix.size()) {
            for (size_t i = 0; i < static_cast<size_t>(NO_AMINOACIDS); ++i) {
                famsa.score_matrix[x][i] = 0;
                famsa.score_matrix[i][x] = 0;
            }
            famsa.score_vector[x] = 0;
        }
    }
}

std::string extract_ungapped(std::string_view gapped_row, uint32_t row_idx, bool require_nonempty = true) {
    std::string out;
    out.reserve(gapped_row.size());
    for (char c : gapped_row) {
        if (c != '-') {
            out.push_back(c);
        }
    }
    if (require_nonempty && out.empty()) {
        throw InvalidArgumentError("aligned row " + std::to_string(row_idx) + " has 0 non-gap residues");
    }
    return out;
}

// Decode a CProfile into an OwnedMatrix in original_no (0..n_rows-1) row order,
// restoring exact original non-gap bytes without mutating CGappedSequence in place.
OwnedMatrix decode_profile_to_matrix(
    const std::vector<CGappedSequence*>& prof_rows,
    const std::vector<std::string_view>& orig_ungapped) {
    const size_t n_rows = orig_ungapped.size();
    if (prof_rows.size() != n_rows) {
        throw std::runtime_error(
            "FAMSA profile row count mismatch: got " + std::to_string(prof_rows.size()) +
            ", expected " + std::to_string(n_rows));
    }
    if (n_rows == 0) {
        return OwnedMatrix{0, 0, {}};
    }

    const size_t n_cols = prof_rows.front()->gapped_size;
    std::vector<const CGappedSequence*> by_orig(n_rows, nullptr);
    for (const CGappedSequence* gs : prof_rows) {
        if (!gs) {
            throw std::runtime_error("null CGappedSequence in FAMSA profile");
        }
        if (gs->gapped_size != n_cols) {
            throw std::runtime_error("inconsistent gapped_size across FAMSA profile rows");
        }
        int r = gs->original_no;
        if (r < 0 || static_cast<size_t>(r) >= n_rows) {
            throw std::runtime_error(
                "out-of-range original_no " + std::to_string(r) + " in FAMSA output");
        }
        if (by_orig[static_cast<size_t>(r)] != nullptr) {
            throw std::runtime_error(
                "duplicate original_no " + std::to_string(r) + " in FAMSA output");
        }
        by_orig[static_cast<size_t>(r)] = gs;
    }

    OwnedMatrix mat;
    mat.n_rows = static_cast<uint32_t>(n_rows);
    mat.n_cols = static_cast<uint32_t>(n_cols);
    mat.data.resize(n_rows * n_cols);

    for (size_t r = 0; r < n_rows; ++r) {
        const CGappedSequence* gs = by_orig[r];
        if (!gs) {
            throw std::runtime_error("missing row " + std::to_string(r) + " in FAMSA output");
        }
        std::string_view orig = orig_ungapped[r];
        if (gs->size != orig.size()) {
            throw std::runtime_error(
                "non-gap residue count mismatch at row " + std::to_string(r) + ": got " +
                std::to_string(gs->size) + ", expected " + std::to_string(orig.size()));
        }

        uint8_t* dst = mat.data.data() + r * n_cols;
        size_t pos = 0;

        uint32_t lead_gaps = gs->n_gaps[0];
        std::memset(dst + pos, '-', lead_gaps);
        pos += lead_gaps;

        for (size_t k = 1; k <= gs->size; ++k) {
            dst[pos++] = static_cast<uint8_t>(orig[k - 1]);
            uint32_t g = gs->n_gaps[k];
            if (g > 0) {
                std::memset(dst + pos, '-', g);
                pos += g;
            }
        }

        if (pos != n_cols) {
            throw std::runtime_error("decoded column length mismatch at row " + std::to_string(r));
        }
    }

    return mat;
}

// Execute scratch MSA on validated unaligned sequences.
OwnedMatrix execute_align_seqs(
    const WireAlignParams& wp,
    const std::vector<std::string_view>& seqs) {
    if (seqs.empty()) {
        return OwnedMatrix{0, 0, {}};
    }
    if (seqs.size() == 1) {
        OwnedMatrix single;
        single.n_rows = 1;
        single.n_cols = static_cast<uint32_t>(seqs[0].size());
        single.data.assign(seqs[0].begin(), seqs[0].end());
        return single;
    }

    CParams cparams = build_cparams(wp, 1);
    CFAMSA famsa(cparams);
    apply_post_init_overrides(famsa, wp);

    std::vector<CSequence> seqvec;
    seqvec.reserve(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        seqvec.emplace_back(std::to_string(i), seqs[i], static_cast<int>(i), nullptr);
    }

    if (!famsa.ComputeMSA(seqvec) || famsa.final_profile == nullptr) {
        throw std::runtime_error("CFAMSA::ComputeMSA failed");
    }

    return decode_profile_to_matrix(famsa.final_profile->data, seqs);
}

// Fast O(M * W * L_frag) --addfragments implementation using FAMSA2's exact
// 3-state sequence-to-profile DP scoring against a read-only pre-scored base CProfile.
OwnedMatrix execute_add_fragments(
    const WireAlignParams& wp,
    const MatrixView& base,
    const std::vector<std::string_view>& new_seqs) {
    const uint32_t n_base = base.n_rows;
    const uint32_t n_new = static_cast<uint32_t>(new_seqs.size());
    const size_t base_width = base.n_cols;

    CParams cparams = build_cparams(wp, 1);
    CFAMSA famsa(cparams);
    apply_post_init_overrides(famsa, wp);
    famsa.adjustParams(static_cast<int>(n_base + 1));

    CProfile base_prof(&famsa.params);
    for (uint32_t r = 0; r < n_base; ++r) {
        CGappedSequence gs(std::to_string(r), base.row(r), static_cast<int>(r), nullptr);
        base_prof.AppendRawSequence(gs);
    }
    base_prof.width = base_width;
    base_prof.CalculateCountersScores();

    const score_t gap_open = famsa.params.gap_open;
    const score_t gap_ext = famsa.params.gap_ext;
    const score_t gap_term_open = famsa.params.gap_term_open;
    const score_t gap_term_ext = famsa.params.gap_term_ext;
    const size_t prof2_card = n_base;

    struct GapCosts {
        score_t open{0};
        score_t ext{0};
        score_t term_open{0};
        score_t term_ext{0};
    };

    std::vector<GapCosts> prof2_gaps(base_width + 1);
    for (size_t j = 0; j <= base_width; ++j) {
        prof2_gaps[j].open = base_prof.scores.get_value(j, GAP_OPEN);
        prof2_gaps[j].ext = base_prof.scores.get_value(j, GAP_EXT);
        prof2_gaps[j].term_open = base_prof.scores.get_value(j, GAP_TERM_OPEN);
        prof2_gaps[j].term_ext = base_prof.scores.get_value(j, GAP_TERM_EXT);
    }

    // Replicate DP_SolveGapsProblemWhenStarting / WhenContinuing on read-only base_prof.counters.
    std::vector<score_t> gaps_prof2_change(base_width + 1, 0);
    std::vector<std::pair<score_t, score_t>> v_gap_corr(base_width + 1, {0, 0});

    for (size_t j = 1; j <= base_width; ++j) {
        counter_t s_open = 0, s_ext = 0, s_topen = 0, s_text = 0;
        if (j == base_width) {
            counter_t* col = base_prof.counters.get_column(base_width);
            s_text = col[static_cast<size_t>(GAP_TERM_OPEN)] + col[static_cast<size_t>(GAP_TERM_EXT)];
            s_topen = static_cast<counter_t>(prof2_card) - s_text;
        } else {
            s_topen += base_prof.counters.get_value(j + 1, GAP_TERM_OPEN);
            counter_t* col = base_prof.counters.get_column(j);
            s_text += col[static_cast<size_t>(GAP_TERM_OPEN)] + col[static_cast<size_t>(GAP_TERM_EXT)];
            s_ext = col[static_cast<size_t>(GAP_OPEN)] + col[static_cast<size_t>(GAP_EXT)];
            s_open = static_cast<counter_t>(prof2_card) - s_ext - s_topen - s_text;
        }

        counter_t c_ext = 0, c_text = 0;
        if (j == base_width) {
            c_text = static_cast<counter_t>(prof2_card);
        } else {
            c_text = base_prof.counters.get_value(j + 1, GAP_TERM_OPEN);
            counter_t* col = base_prof.counters.get_column(j);
            c_text += col[static_cast<size_t>(GAP_TERM_OPEN)] + col[static_cast<size_t>(GAP_TERM_EXT)];
            c_ext = static_cast<counter_t>(prof2_card) - c_text;
        }

        score_t n_to_change = base_prof.counters.get_value(j, GAP_OPEN);
        score_t n_term_to_change = base_prof.counters.get_value(j, GAP_TERM_OPEN);
        gaps_prof2_change[j] = n_to_change * (gap_ext - gap_open) +
                               n_term_to_change * (gap_term_ext - gap_term_open);

        v_gap_corr[j].first = gap_open * s_open + gap_ext * s_ext +
                              gap_term_open * s_topen + gap_term_ext * s_text;
        v_gap_corr[j].second = gap_ext * c_ext + gap_term_ext * c_text;
    }

    const score_t prof1_gap_term_open_card = gap_term_open * static_cast<score_t>(prof2_card);
    const score_t prof1_gap_term_ext_card = gap_term_ext * static_cast<score_t>(prof2_card);

    struct FragTrace {
        std::vector<uint8_t> matched;                // size = base_width
        std::vector<std::vector<uint8_t>> inserts;   // size = base_width + 1
    };

    std::vector<FragTrace> traces(n_new);

    auto align_one_fragment = [&](uint32_t k) {
        std::string_view raw = new_seqs[k];
        const size_t frag_len = raw.size();
        CSequence cseq("f", raw, static_cast<int>(k), nullptr);

        CDPMatrix matrix(frag_len + 1, base_width + 1);
        matrix.set_zeros(famsa.params.instruction_set);

        struct DpCell {
            score_t D{0};
            score_t H{0};
            score_t V{0};
        };
        std::vector<DpCell> curr_row(base_width + 1);
        std::vector<DpCell> prev_row(base_width + 1);

        prev_row[0] = {0, -infty, -infty};
        if (base_width >= 1) {
            prev_row[1] = {-infty, prof2_gaps[1].term_open, -infty};
            matrix.set_dir_all(0, 1, direction_t::H);
        }
        for (size_t j = 2; j <= base_width; ++j) {
            prev_row[j] = {-infty, prev_row[j - 1].H + prof2_gaps[j].term_ext, -infty};
            matrix.set_dir_all(0, j, direction_t::H);
        }
        if (base_width >= 1) {
            prev_row[base_width].H = -infty;
        }

        for (size_t i = 1; i <= frag_len; ++i) {
            curr_row[0].D = -infty;
            curr_row[0].H = -infty;
            matrix.set_dir_all(i, 0, direction_t::V);
            if (i < frag_len) {
                curr_row[0].V = std::max(prev_row[0].D, prev_row[0].V) +
                                (i == 1 ? prof1_gap_term_open_card : prof1_gap_term_ext_card);
            } else {
                curr_row[0].V = -infty;
            }

            symbol_t sym_i = cseq.data[i - 1];
            unsigned char* matrix_cell = matrix.get_cell(i, 0);

            for (size_t j = 1; j <= base_width; ++j) {
                ++matrix_cell;
                score_t* scores2_col = base_prof.scores.get_column(j);
                score_t t = scores2_col[static_cast<uint8_t>(sym_i)];

                // D state
                score_t t_D = prev_row[j - 1].D;
                score_t t_H = prev_row[j - 1].H;
                score_t t_V = prev_row[j - 1].V + gaps_prof2_change[j];
                if (t_D > t_H && t_D > t_V) {
                    curr_row[j].D = t_D + t;
                    matrix.set_dir_D(matrix_cell, direction_t::D);
                } else if (t_H > t_V) {
                    curr_row[j].D = t_H + t;
                    matrix.set_dir_D(matrix_cell, direction_t::H);
                } else {
                    curr_row[j].D = t_V + t;
                    matrix.set_dir_D(matrix_cell, direction_t::V);
                }

                // H state (gap in fragment at base column j)
                score_t gap_corr_h = (i < frag_len ? prof2_gaps[j].open : prof2_gaps[j].term_open);
                t_D = curr_row[j - 1].D + gap_corr_h;
                t_H = curr_row[j - 1].H + (i < frag_len ? prof2_gaps[j].ext : prof2_gaps[j].term_ext);
                if (i > 1 && j > 1) {
                    t_V = curr_row[j - 1].V + gap_corr_h;
                    if (t_D > t_H && t_D > t_V) {
                        curr_row[j].H = t_D;
                        matrix.set_dir_H(matrix_cell, direction_t::D);
                    } else if (t_V > t_H) {
                        curr_row[j].H = t_V;
                        matrix.set_dir_H(matrix_cell, direction_t::V);
                    } else {
                        curr_row[j].H = t_H;
                        matrix.set_dir_H(matrix_cell, direction_t::H);
                    }
                } else {
                    if (t_D > t_H) {
                        curr_row[j].H = t_D;
                        matrix.set_dir_H(matrix_cell, direction_t::D);
                    } else {
                        curr_row[j].H = t_H;
                        matrix.set_dir_H(matrix_cell, direction_t::H);
                    }
                }

                // V state (insertion in fragment after base column j)
                score_t gap_corr_v = v_gap_corr[j].first;
                t_D = prev_row[j].D + gap_corr_v;
                t_V = prev_row[j].V + v_gap_corr[j].second;
                if (i > 1 && j > 1) {
                    t_H = prev_row[j].H + gap_corr_v;
                    if (t_D > t_H && t_D > t_V) {
                        curr_row[j].V = t_D;
                        matrix.set_dir_V(matrix_cell, direction_t::D);
                    } else if (t_H > t_V) {
                        curr_row[j].V = t_H;
                        matrix.set_dir_V(matrix_cell, direction_t::H);
                    } else {
                        curr_row[j].V = t_V;
                        matrix.set_dir_V(matrix_cell, direction_t::V);
                    }
                } else {
                    if (t_D > t_V) {
                        curr_row[j].V = t_D;
                        matrix.set_dir_V(matrix_cell, direction_t::D);
                    } else {
                        curr_row[j].V = t_V;
                        matrix.set_dir_V(matrix_cell, direction_t::V);
                    }
                }
            }
            curr_row.swap(prev_row);
        }

        // Traceback
        const DpCell& last = prev_row[base_width];
        direction_t dir;
        if (last.D >= last.H && last.D >= last.V) {
            dir = direction_t::D;
        } else if (last.H > last.V) {
            dir = direction_t::H;
        } else {
            dir = direction_t::V;
        }

        FragTrace tr;
        tr.matched.assign(base_width, '-');
        tr.inserts.resize(base_width + 1);

        size_t i = frag_len;
        size_t j = base_width;
        while (i > 0 || j > 0) {
            if (dir == direction_t::D) {
                direction_t next = matrix.get_dir_D(i, j);
                tr.matched[j - 1] = static_cast<uint8_t>(raw[i - 1]);
                --i;
                --j;
                dir = next;
            } else if (dir == direction_t::H) {
                direction_t next = matrix.get_dir_H(i, j);
                tr.matched[j - 1] = '-';
                --j;
                dir = next;
            } else {
                direction_t next = matrix.get_dir_V(i, j);
                tr.inserts[j].push_back(static_cast<uint8_t>(raw[i - 1]));
                --i;
                dir = next;
            }
        }

        for (auto& ins : tr.inserts) {
            std::reverse(ins.begin(), ins.end());
        }
        traces[k] = std::move(tr);
    };

    const uint32_t worker_cnt = std::min<uint32_t>(
        std::min<uint32_t>(std::max<uint32_t>(1u, requested_threads(wp, 1)), MAX_FAMSA_THREADS),
        n_new);
    if (worker_cnt <= 1 || n_new <= 1) {
        for (uint32_t k = 0; k < n_new; ++k) {
            align_one_fragment(k);
        }
    } else {
        std::atomic<uint32_t> cursor{0};
        std::atomic<bool> failed{false};
        std::mutex exc_mtx;
        std::exception_ptr first_exc = nullptr;
        {
            std::vector<std::jthread> pool;
            pool.reserve(worker_cnt);
            for (uint32_t t = 0; t < worker_cnt; ++t) {
                pool.emplace_back([&]() {
                    while (!failed.load(std::memory_order_relaxed)) {
                        uint32_t k = cursor.fetch_add(1, std::memory_order_relaxed);
                        if (k >= n_new) {
                            break;
                        }
                        try {
                            align_one_fragment(k);
                        } catch (...) {
                            failed.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!first_exc) {
                                first_exc = std::current_exception();
                            }
                            break;
                        }
                    }
                });
            }
        }
        if (first_exc) {
            std::rethrow_exception(first_exc);
        }
    }

    std::vector<size_t> max_ins(base_width + 1, 0);
    for (uint32_t k = 0; k < n_new; ++k) {
        for (size_t j = 0; j <= base_width; ++j) {
            max_ins[j] = std::max(max_ins[j], traces[k].inserts[j].size());
        }
    }

    size_t out_cols = base_width;
    for (size_t v : max_ins) {
        if (out_cols > std::numeric_limits<uint32_t>::max() - v) {
            throw InvalidArgumentError("resulting alignment width exceeds u32 limit");
        }
        out_cols += v;
    }

    const uint64_t total_rows64 = static_cast<uint64_t>(n_base) + n_new;
    if (total_rows64 > std::numeric_limits<uint32_t>::max() ||
        8ull + total_rows64 * static_cast<uint64_t>(out_cols) > MAX_PAYLOAD_LEN) {
        throw InvalidArgumentError("resulting alignment exceeds FMS1 frame payload limit");
    }
    const uint32_t total_rows = static_cast<uint32_t>(total_rows64);
    OwnedMatrix out;
    out.n_rows = total_rows;
    out.n_cols = static_cast<uint32_t>(out_cols);
    out.data.assign(static_cast<size_t>(total_rows) * out_cols, '-');

    // Fill base rows
    for (uint32_t r = 0; r < n_base; ++r) {
        std::string_view brow = base.row(r);
        uint8_t* dst = out.data.data() + static_cast<size_t>(r) * out_cols;
        size_t col_out = 0;
        for (size_t j = 0; j < base_width; ++j) {
            col_out += max_ins[j];
            dst[col_out++] = static_cast<uint8_t>(brow[j]);
        }
    }

    // Fill fragment rows
    for (uint32_t k = 0; k < n_new; ++k) {
        const FragTrace& tr = traces[k];
        uint8_t* dst = out.data.data() + static_cast<size_t>(n_base + k) * out_cols;
        size_t col_out = 0;
        for (size_t j = 0; j < base_width; ++j) {
            const auto& ins = tr.inserts[j];
            if (!ins.empty()) {
                std::memcpy(dst + col_out, ins.data(), ins.size());
            }
            col_out += max_ins[j];
            dst[col_out++] = tr.matched[j];
        }
        const auto& tail_ins = tr.inserts[base_width];
        if (!tail_ins.empty()) {
            std::memcpy(dst + col_out, tail_ins.data(), tail_ins.size());
        }
    }

    return out;
}

// Profile-profile alignment of two existing MSAs preserving [p1..., p2...] order.
OwnedMatrix execute_align_profiles_impl(
    const WireAlignParams& wp,
    const MatrixView& p1,
    const MatrixView& p2,
    bool force_disable_post_merge_refine) {
    if (p1.n_rows == 0 && p2.n_rows == 0) {
        return OwnedMatrix{0, 0, {}};
    }
    if (p1.n_rows == 0) {
        OwnedMatrix m;
        m.n_rows = p2.n_rows;
        m.n_cols = p2.n_cols;
        m.data.assign(p2.data.begin(), p2.data.end());
        return m;
    }
    if (p2.n_rows == 0) {
        OwnedMatrix m;
        m.n_rows = p1.n_rows;
        m.n_cols = p1.n_cols;
        m.data.assign(p1.data.begin(), p1.data.end());
        return m;
    }

    const uint64_t total_rows64 = static_cast<uint64_t>(p1.n_rows) + p2.n_rows;
    if (total_rows64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw InvalidArgumentError("combined profile row count exceeds limit");
    }
    const uint32_t total_rows = static_cast<uint32_t>(total_rows64);
    std::vector<std::string> ungapped_store;
    ungapped_store.reserve(total_rows);
    for (uint32_t r = 0; r < p1.n_rows; ++r) {
        ungapped_store.push_back(extract_ungapped(p1.row(r), r));
    }
    for (uint32_t r = 0; r < p2.n_rows; ++r) {
        ungapped_store.push_back(extract_ungapped(p2.row(r), p1.n_rows + r));
    }

    std::vector<std::string_view> orig_views;
    orig_views.reserve(total_rows);
    for (const auto& s : ungapped_store) {
        orig_views.emplace_back(s);
    }

    WireAlignParams merge_wp = wp;
    if (force_disable_post_merge_refine && (wp.flags & FLAG_REFINE_PROFILE_MERGE) == 0) {
        merge_wp.refine_mode = 1; // Refinement::OFF so base columns stay intact
    }

    CParams cparams = build_cparams(merge_wp, 1);
    CFAMSA famsa(cparams);
    apply_post_init_overrides(famsa, merge_wp);
    famsa.adjustParams(static_cast<int>(total_rows));

    std::vector<CGappedSequence> prof1_seqs;
    std::vector<CGappedSequence> prof2_seqs;
    prof1_seqs.reserve(p1.n_rows);
    prof2_seqs.reserve(p2.n_rows);

    for (uint32_t r = 0; r < p1.n_rows; ++r) {
        prof1_seqs.emplace_back(std::to_string(r), p1.row(r), static_cast<int>(r), nullptr);
    }
    for (uint32_t r = 0; r < p2.n_rows; ++r) {
        uint32_t idx = p1.n_rows + r;
        prof2_seqs.emplace_back(std::to_string(idx), p2.row(r), static_cast<int>(idx), nullptr);
    }

    if (!famsa.alignProfiles(prof1_seqs, prof2_seqs) || famsa.final_profile == nullptr) {
        throw std::runtime_error("CFAMSA::alignProfiles failed");
    }

    return decode_profile_to_matrix(famsa.final_profile->data, orig_views);
}

OwnedMatrix execute_op_align(ByteReader& r, std::optional<uint32_t> thread_override = std::nullopt) {
    WireAlignParams wp = parse_align_params(r);
    if (thread_override.has_value()) {
        wp.n_threads = *thread_override;
    }
    auto seqs = parse_sequence_list(r, true);
    return execute_align_seqs(wp, seqs);
}

OwnedMatrix execute_op_add(ByteReader& r, std::optional<uint32_t> thread_override = std::nullopt) {
    WireAlignParams wp = parse_align_params(r);
    if (thread_override.has_value()) {
        wp.n_threads = *thread_override;
    }
    uint8_t add_mode = r.read_u8();
    r.skip(3);
    if (add_mode > 1) {
        throw InvalidArgumentError("invalid add_mode: " + std::to_string(add_mode));
    }
    MatrixView base = parse_matrix_view(r);
    auto new_seqs = parse_sequence_list(r, true);

    // Validate base rows have >= 1 non-gap residue when non-empty.
    for (uint32_t i = 0; i < base.n_rows; ++i) {
        (void)extract_ungapped(base.row(i), i);
    }

    if (base.n_rows == 0) {
        return execute_align_seqs(wp, new_seqs);
    }
    if (new_seqs.empty()) {
        OwnedMatrix copy;
        copy.n_rows = base.n_rows;
        copy.n_cols = base.n_cols;
        copy.data.assign(base.data.begin(), base.data.end());
        return copy;
    }

    if (add_mode == 1 ||
        (new_seqs.size() == 1 && base.n_rows >= 2 && (wp.flags & FLAG_REFINE_PROFILE_MERGE) == 0)) {
        return execute_add_fragments(wp, base, new_seqs);
    }

    // add_mode == 0 (--add): align new_seqs into a profile first (if > 1), then profile-align to base.
    OwnedMatrix new_aligned = execute_align_seqs(wp, new_seqs);
    MatrixView new_view{
        new_aligned.n_rows,
        new_aligned.n_cols,
        std::string_view(reinterpret_cast<const char*>(new_aligned.data.data()), new_aligned.data.size()),
    };
    return execute_align_profiles_impl(wp, base, new_view, /*force_disable_post_merge_refine=*/true);
}

OwnedMatrix execute_op_align_profiles(
    ByteReader& r,
    std::optional<uint32_t> thread_override = std::nullopt) {
    WireAlignParams wp = parse_align_params(r);
    if (thread_override.has_value()) {
        wp.n_threads = *thread_override;
    }
    MatrixView p1 = parse_matrix_view(r);
    MatrixView p2 = parse_matrix_view(r);
    return execute_align_profiles_impl(wp, p1, p2, /*force_disable_post_merge_refine=*/false);
}

OwnedMatrix trim_matrix_columns(const OwnedMatrix& m, float min_occupancy) {
    if (m.n_rows == 0 || m.n_cols == 0 || min_occupancy <= 0.0f) {
        return m;
    }
    if (min_occupancy > 1.0f) {
        throw InvalidArgumentError("min_occupancy must be in [0.0, 1.0]");
    }

    const double thr = static_cast<double>(min_occupancy) * static_cast<double>(m.n_rows) - 1e-9;
    std::vector<uint32_t> keep_cols;
    keep_cols.reserve(m.n_cols);
    for (uint32_t c = 0; c < m.n_cols; ++c) {
        uint32_t non_gap = 0;
        for (uint32_t r = 0; r < m.n_rows; ++r) {
            if (m.data[static_cast<size_t>(r) * m.n_cols + c] != '-') {
                ++non_gap;
            }
        }
        if (static_cast<double>(non_gap) >= thr) {
            keep_cols.push_back(c);
        }
    }

    if (keep_cols.size() == m.n_cols) {
        return m;
    }
    if (keep_cols.empty()) {
        return OwnedMatrix{m.n_rows, 0, {}};
    }

    OwnedMatrix out;
    out.n_rows = m.n_rows;
    out.n_cols = static_cast<uint32_t>(keep_cols.size());
    out.data.resize(static_cast<size_t>(out.n_rows) * out.n_cols);
    for (uint32_t r = 0; r < m.n_rows; ++r) {
        const uint8_t* src = m.data.data() + static_cast<size_t>(r) * m.n_cols;
        uint8_t* dst = out.data.data() + static_cast<size_t>(r) * out.n_cols;
        for (size_t k = 0; k < keep_cols.size(); ++k) {
            dst[k] = src[keep_cols[k]];
        }
    }
    return out;
}

OwnedMatrix execute_op_clean_msa(
    ByteReader& r,
    std::optional<uint32_t> thread_override = std::nullopt) {
    WireAlignParams wp = parse_align_params(r);
    if (thread_override.has_value()) {
        wp.n_threads = *thread_override;
    }
    uint32_t clean_flags = r.read_u32();
    float min_occupancy = r.read_f32();
    uint32_t n_keep_rows = r.read_u32();
    r.require(static_cast<uint64_t>(n_keep_rows) * 4ull);
    std::vector<uint32_t> keep_rows(n_keep_rows);
    for (uint32_t i = 0; i < n_keep_rows; ++i) {
        keep_rows[i] = r.read_u32();
    }
    MatrixView msa = parse_matrix_view(r);

    if ((clean_flags & CLEAN_TRIM_COLUMNS) != 0 &&
        (std::isnan(min_occupancy) || min_occupancy < 0.0f || min_occupancy > 1.0f)) {
        throw InvalidArgumentError("min_occupancy must be in [0.0, 1.0]");
    }

    if (!keep_rows.empty()) {
        for (uint32_t idx : keep_rows) {
            if (idx >= msa.n_rows) {
                throw InvalidArgumentError(
                    "keep_rows index " + std::to_string(idx) + " >= n_rows (" +
                    std::to_string(msa.n_rows) + ")");
            }
        }
    }

    const uint32_t out_row_count = keep_rows.empty() ? msa.n_rows : static_cast<uint32_t>(keep_rows.size());
    if (out_row_count == 0) {
        return OwnedMatrix{0, 0, {}};
    }
    if (msa.n_cols == 0) {
        return OwnedMatrix{out_row_count, 0, {}};
    }

    if (keep_rows.empty()) {
        keep_rows.resize(msa.n_rows);
        std::iota(keep_rows.begin(), keep_rows.end(), 0u);
    }

    const size_t n_out_rows = keep_rows.size();

    std::vector<std::string> ungapped_store;
    ungapped_store.reserve(n_out_rows);
    for (size_t i = 0; i < n_out_rows; ++i) {
        ungapped_store.push_back(extract_ungapped(msa.row(keep_rows[i]), keep_rows[i], /*require_nonempty=*/false));
    }

    // Handle single surviving row directly.
    if (n_out_rows == 1) {
        OwnedMatrix single;
        single.n_rows = 1;
        if ((clean_flags & CLEAN_CONDENSE) != 0) {
            single.n_cols = static_cast<uint32_t>(ungapped_store[0].size());
            single.data.assign(ungapped_store[0].begin(), ungapped_store[0].end());
        } else {
            std::string_view sv = msa.row(keep_rows[0]);
            single.n_cols = static_cast<uint32_t>(sv.size());
            single.data.assign(sv.begin(), sv.end());
        }
        if ((clean_flags & CLEAN_TRIM_COLUMNS) != 0) {
            single = trim_matrix_columns(single, min_occupancy);
        }
        return single;
    }

    // If any surviving row is completely all-gaps, we cannot put a 0-symbol sequence into
    // CProfile's DPS structures; fall back to pure column condensation if requested.
    bool any_all_gap_row = false;
    for (const auto& s : ungapped_store) {
        if (s.empty()) {
            any_all_gap_row = true;
            break;
        }
    }
    if (any_all_gap_row) {
        OwnedMatrix sliced;
        sliced.n_rows = static_cast<uint32_t>(n_out_rows);
        sliced.n_cols = msa.n_cols;
        sliced.data.resize(n_out_rows * msa.n_cols);
        for (size_t i = 0; i < n_out_rows; ++i) {
            std::string_view sv = msa.row(keep_rows[i]);
            std::memcpy(sliced.data.data() + i * msa.n_cols, sv.data(), msa.n_cols);
        }
        if ((clean_flags & CLEAN_CONDENSE) != 0) {
            // Keep columns with >= 1 non-gap byte.
            sliced = trim_matrix_columns(sliced, 1.0f / static_cast<float>(n_out_rows) * 0.5f);
        }
        if ((clean_flags & CLEAN_TRIM_COLUMNS) != 0) {
            sliced = trim_matrix_columns(sliced, min_occupancy);
        }
        return sliced;
    }

    std::vector<std::string_view> orig_views;
    orig_views.reserve(n_out_rows);
    for (const auto& s : ungapped_store) {
        orig_views.emplace_back(s);
    }

    CParams cparams = build_cparams(wp, 1);
    cparams.enable_gap_optimization = true;
    cparams.enable_total_score_calculation = true;
    if ((clean_flags & CLEAN_REFINE) != 0) {
        cparams.refinement_mode = Refinement::ON;
    }

    CFAMSA famsa(cparams);
    apply_post_init_overrides(famsa, wp);
    famsa.adjustParams(static_cast<int>(n_out_rows));

    auto* prof = new CProfile(&famsa.params, &famsa.atp);
    for (size_t i = 0; i < n_out_rows; ++i) {
        CGappedSequence gs(
            std::to_string(i),
            msa.row(keep_rows[i]),
            static_cast<int>(i),
            nullptr);
        prof->AppendRawSequence(gs);
    }
    prof->width = msa.n_cols;
    prof->CalculateCountersScores();

    std::unique_ptr<CProfile, void (*)(CProfile*)> prof_guard(
        prof, [](CProfile* p) { delete p; });

    const bool do_condense = (clean_flags & CLEAN_CONDENSE) != 0;
    const bool do_opt_gaps = (clean_flags & CLEAN_OPTIMIZE_GAP) != 0;
    const bool do_refine = (clean_flags & CLEAN_REFINE) != 0;

    if (do_condense) {
        std::vector<int> col_map;
        prof->Condense(col_map);
    }

    if (do_opt_gaps && prof->width > 0) {
        // Iterate OptimizeGaps + Condense until convergence (bounded to 16 passes).
        for (int pass = 0; pass < 16; ++pass) {
            bool changed = prof->OptimizeGaps();
            if (changed) {
                if (do_condense) {
                    std::vector<int> col_map;
                    prof->Condense(col_map);
                } else {
                    prof->CalculateCountersScores();
                }
            }
            if (!changed) {
                break;
            }
        }
    }

    if (do_refine && prof->Size() >= 2 && prof->width > 0) {
        CProfile* raw_prof = prof_guard.release();
        struct RawProfOwner {
            CProfile*& ref;
            bool engaged{true};
            ~RawProfOwner() {
                if (engaged) {
                    delete ref;
                }
            }
        } raw_owner{raw_prof};
        bool ok = famsa.RefineAlignment(raw_prof, famsa.params.n_threads);
        raw_owner.engaged = false;
        prof_guard.reset(raw_prof);
        if (!ok) {
            throw std::runtime_error("CFAMSA::RefineAlignment failed during CLEAN_MSA");
        }
        if (do_condense) {
            std::vector<int> col_map;
            prof_guard->Condense(col_map);
        }
    }

    OwnedMatrix out = decode_profile_to_matrix(prof_guard->data, orig_views);
    if ((clean_flags & CLEAN_TRIM_COLUMNS) != 0) {
        out = trim_matrix_columns(out, min_occupancy);
    }
    return out;
}

uint64_t saturate_cost(unsigned __int128 c) {
    constexpr unsigned __int128 kMax = std::numeric_limits<uint64_t>::max();
    return c > kMax ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(c);
}

// Estimate job cost (N * L_max^2) without full execution for straggler scheduling.
uint64_t estimate_job_cost(uint8_t op, ByteReader r) {
    (void)parse_align_params(r);
    if (op == OP_ALIGN) {
        uint32_t n = r.read_u32();
        r.require(static_cast<uint64_t>(n) * 4ull);
        uint64_t max_len = 0;
        for (uint32_t i = 0; i < n; ++i) {
            max_len = std::max<uint64_t>(max_len, r.read_u32());
        }
        return saturate_cost(static_cast<unsigned __int128>(n) * max_len * max_len);
    }
    if (op == OP_ADD) {
        uint8_t add_mode = r.read_u8();
        r.skip(3);
        MatrixView base = parse_matrix_view(r);
        uint32_t m = r.read_u32();
        r.require(static_cast<uint64_t>(m) * 4ull);
        uint64_t max_new = 0;
        for (uint32_t i = 0; i < m; ++i) {
            max_new = std::max<uint64_t>(max_new, r.read_u32());
        }
        uint64_t len = std::max<uint64_t>(base.n_cols, max_new);
        uint64_t eff_rows = add_mode == 1 ? std::max<uint64_t>(1, m) : std::max<uint64_t>(1, 2ull * m);
        return saturate_cost(static_cast<unsigned __int128>(eff_rows) * len * len);
    }
    if (op == OP_ALIGN_PROFILES) {
        MatrixView p1 = parse_matrix_view(r);
        MatrixView p2 = parse_matrix_view(r);
        uint64_t len = std::max<uint64_t>(p1.n_cols, p2.n_cols);
        uint64_t rows = static_cast<uint64_t>(p1.n_rows) + static_cast<uint64_t>(p2.n_rows);
        return saturate_cost(static_cast<unsigned __int128>(rows) * len * len);
    }
    if (op == OP_CLEAN_MSA) {
        uint32_t clean_flags = r.read_u32();
        (void)r.read_f32();
        uint32_t n_keep = r.read_u32();
        r.require(static_cast<uint64_t>(n_keep) * 4ull);
        r.skip(static_cast<size_t>(n_keep) * 4);
        MatrixView msa = parse_matrix_view(r);
        uint64_t rows = n_keep > 0 ? n_keep : msa.n_rows;
        uint64_t mult = (clean_flags & CLEAN_REFINE) != 0 ? 4ull : 1ull;
        return saturate_cost(static_cast<unsigned __int128>(mult) * rows * msa.n_cols);
    }
    throw InvalidArgumentError("unsupported batch job opcode: " + std::to_string(op));
}

OwnedMatrix execute_single_batch_job(uint8_t op, ByteReader r, uint32_t threads) {
    OwnedMatrix out;
    switch (op) {
        case OP_ALIGN:          out = execute_op_align(r, threads); break;
        case OP_ADD:            out = execute_op_add(r, threads); break;
        case OP_ALIGN_PROFILES: out = execute_op_align_profiles(r, threads); break;
        case OP_CLEAN_MSA:      out = execute_op_clean_msa(r, threads); break;
        default:
            throw InvalidArgumentError("unsupported batch job opcode: " + std::to_string(op));
    }
    if (r.remaining() != 0) {
        throw ProtocolError("unexpected trailing bytes in batch job payload");
    }
    return out;
}

void execute_op_batch(ByteReader& r, ByteWriter& w) {
    uint32_t req_threads = r.read_u32();
    uint32_t n_threads = std::clamp<uint32_t>(
        req_threads > 0 ? req_threads : default_hw_threads(), 1u, MAX_FAMSA_THREADS);
    uint32_t n_jobs = r.read_u32();
    if (r.remaining() != 0 || n_jobs > 0) {
        r.require(static_cast<uint64_t>(n_jobs) * 8ull);
    }

    struct JobSlice {
        uint8_t op;
        const uint8_t* ptr;
        size_t len;
        uint64_t cost;
    };

    std::vector<JobSlice> jobs;
    jobs.reserve(n_jobs);
    unsigned __int128 total_cost = 0;

    for (uint32_t i = 0; i < n_jobs; ++i) {
        uint8_t op = r.read_u8();
        r.skip(3);
        uint32_t plen = r.read_u32();
        std::string_view slice = r.read_slice(plen);
        const auto* p = reinterpret_cast<const uint8_t*>(slice.data());
        uint64_t cost = estimate_job_cost(op, ByteReader(p, plen));
        jobs.push_back(JobSlice{op, p, plen, cost});
        total_cost += cost;
    }

    if (n_jobs == 0) {
        w.write_u32(0);
        return;
    }

    std::vector<uint32_t> order(n_jobs);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (jobs[a].cost != jobs[b].cost) {
            return jobs[a].cost > jobs[b].cost;
        }
        return a < b;
    });

    std::vector<uint32_t> stragglers;
    std::vector<uint32_t> parallel;
    if (n_threads <= 1) {
        parallel = std::move(order);
    } else {
        unsigned __int128 threshold = total_cost / n_threads;
        for (uint32_t idx : order) {
            if (static_cast<unsigned __int128>(jobs[idx].cost) > threshold) {
                stragglers.push_back(idx);
            } else {
                parallel.push_back(idx);
            }
        }
    }

    std::vector<OwnedMatrix> results(n_jobs);

    // Phase 1: run stragglers sequentially with full n_threads.
    for (uint32_t idx : stragglers) {
        try {
            results[idx] = execute_single_batch_job(
                jobs[idx].op, ByteReader(jobs[idx].ptr, jobs[idx].len), n_threads);
        } catch (const InvalidArgumentError& e) {
            throw InvalidArgumentError("job " + std::to_string(idx) + ": " + e.what());
        } catch (const ProtocolError& e) {
            throw ProtocolError("job " + std::to_string(idx) + ": " + e.what());
        } catch (const std::exception& e) {
            throw std::runtime_error("job " + std::to_string(idx) + ": " + e.what());
        }
    }

    // Phase 2: run remaining jobs across worker pool with 1 thread per job.
    if (!parallel.empty()) {
        uint32_t workers = std::min<uint32_t>(n_threads, static_cast<uint32_t>(parallel.size()));
        if (workers <= 1) {
            for (uint32_t idx : parallel) {
                try {
                    results[idx] = execute_single_batch_job(
                        jobs[idx].op, ByteReader(jobs[idx].ptr, jobs[idx].len), 1);
                } catch (const InvalidArgumentError& e) {
                    throw InvalidArgumentError("job " + std::to_string(idx) + ": " + e.what());
                } catch (const ProtocolError& e) {
                    throw ProtocolError("job " + std::to_string(idx) + ": " + e.what());
                } catch (const std::exception& e) {
                    throw std::runtime_error("job " + std::to_string(idx) + ": " + e.what());
                }
            }
        } else {
            std::atomic<size_t> cursor{0};
            std::atomic<bool> failed{false};
            std::mutex err_mtx;
            uint32_t best_err_idx = std::numeric_limits<uint32_t>::max();
            uint8_t err_kind = STATUS_OK;
            std::string err_msg;

            {
                std::vector<std::jthread> pool;
                pool.reserve(workers);
                for (uint32_t t = 0; t < workers; ++t) {
                    pool.emplace_back([&]() {
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t k = cursor.fetch_add(1, std::memory_order_relaxed);
                            if (k >= parallel.size()) {
                                break;
                            }
                            uint32_t idx = parallel[k];
                            try {
                                results[idx] = execute_single_batch_job(
                                    jobs[idx].op, ByteReader(jobs[idx].ptr, jobs[idx].len), 1);
                            } catch (const InvalidArgumentError& e) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (idx < best_err_idx) {
                                    best_err_idx = idx;
                                    err_kind = STATUS_INVALID_ARGUMENT;
                                    err_msg = "job " + std::to_string(idx) + ": " + e.what();
                                }
                            } catch (const ProtocolError& e) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (idx < best_err_idx) {
                                    best_err_idx = idx;
                                    err_kind = STATUS_PROTOCOL_ERROR;
                                    err_msg = "job " + std::to_string(idx) + ": " + e.what();
                                }
                            } catch (const std::exception& e) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (idx < best_err_idx) {
                                    best_err_idx = idx;
                                    err_kind = STATUS_INTERNAL_ERROR;
                                    err_msg = "job " + std::to_string(idx) + ": " + e.what();
                                }
                            } catch (...) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (idx < best_err_idx) {
                                    best_err_idx = idx;
                                    err_kind = STATUS_INTERNAL_ERROR;
                                    err_msg = "job " + std::to_string(idx) + ": unknown non-std exception";
                                }
                            }
                        }
                    });
                }
            }

            if (err_kind == STATUS_INVALID_ARGUMENT) {
                throw InvalidArgumentError(err_msg);
            }
            if (err_kind == STATUS_PROTOCOL_ERROR) {
                throw ProtocolError(err_msg);
            }
            if (err_kind != STATUS_OK) {
                throw std::runtime_error(err_msg);
            }
        }
    }

    uint64_t total_resp_bytes = 4;
    for (const auto& mat : results) {
        total_resp_bytes += 8ull + static_cast<uint64_t>(mat.data.size());
    }
    if (total_resp_bytes > MAX_PAYLOAD_LEN) {
        throw InvalidArgumentError("batch response exceeds FMS1 frame payload limit");
    }
    w.reserve(static_cast<size_t>(total_resp_bytes));
    w.write_u32(n_jobs);
    for (const auto& mat : results) {
        write_matrix(w, mat);
    }
}

// Helper exposing AbstractTreeGenerator::calculateDistanceVector for in-memory condensed matrix.
class InMemoryDistanceHelper : public AbstractTreeGenerator {
public:
    InMemoryDistanceHelper(int nt, instruction_set_t isa) : AbstractTreeGenerator(nt, isa) {}
    void run(std::vector<CSequence*>&, tree_structure&) override {}
};

void execute_op_distances(ByteReader& r, ByteWriter& w) {
    WireAlignParams wp = parse_align_params(r);
    uint8_t as_pid = r.read_u8();
    r.skip(3);
    if (as_pid > 1) {
        throw InvalidArgumentError("invalid as_pid flag: " + std::to_string(as_pid));
    }
    auto seqs = parse_sequence_list(r, true);
    const uint32_t n = static_cast<uint32_t>(seqs.size());
    if (n <= 1) {
        w.write_u32(n);
        return;
    }

    const uint64_t n_pairs64 = (static_cast<uint64_t>(n) * (n - 1)) / 2ull;
    if (4ull + n_pairs64 * 4ull > MAX_PAYLOAD_LEN) {
        throw InvalidArgumentError("distance matrix exceeds FMS1 frame payload limit");
    }
    const size_t n_pairs = static_cast<size_t>(n_pairs64);

    // Lock-free row cursor, no per-row barrier: SMT threads help here, so no job thread cap.
    CParams cparams = build_cparams(wp, default_hw_threads(), /*apply_job_thread_cap=*/false);
    CFAMSA famsa(cparams);

    std::vector<CSequence> seqvec;
    seqvec.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        seqvec.emplace_back(std::to_string(i), seqs[i], static_cast<int>(i), nullptr);
    }
    // Pad sequence buffers to max_seq_len with UNKNOWN_SYMBOL so SIMD 8-way LCS reads safely.
    famsa.extendSequences(seqvec);

    std::vector<CSequence*> ptrs(n);
    for (uint32_t i = 0; i < n; ++i) {
        ptrs[i] = &seqvec[i];
    }

    std::vector<float> condensed(n_pairs, 0.0f);

    // Upper-triangle condensed offset for (i, j) with 0 <= i < j < n:
    auto pair_index = [n](uint32_t i, uint32_t j) -> size_t {
        return static_cast<size_t>(i) * (2ull * n - i - 1) / 2 + (j - i - 1);
    };

    const uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1u, cparams.n_threads), n);
    InMemoryDistanceHelper helper(static_cast<int>(nt), cparams.instruction_set);
    std::atomic<uint32_t> row_cursor{1};
    std::atomic<bool> failed{false};
    std::mutex exc_mtx;
    std::exception_ptr first_exc = nullptr;

    auto worker_fn = [&]() {
        try {
            CLCSBP lcsbp(cparams.instruction_set);
            std::vector<float> row_vals;
            Transform<float, Distance::pairwise_identity> pid_tf;
            Transform<double, Distance::indel075_div_lcs> dist_tf;

            while (!failed.load(std::memory_order_relaxed)) {
                uint32_t row = row_cursor.fetch_add(1, std::memory_order_relaxed);
                if (row >= n) {
                    break;
                }
                row_vals.resize(row);
                if (as_pid == 1) {
                    helper.calculateDistanceVector<CSequence*, float, decltype(pid_tf)>(
                        pid_tf, ptrs[row], ptrs.data(), static_cast<int>(row), row_vals.data(), lcsbp);
                } else {
                    helper.calculateDistanceVector<CSequence*, float, decltype(dist_tf)>(
                        dist_tf, ptrs[row], ptrs.data(), static_cast<int>(row), row_vals.data(), lcsbp);
                }
                for (uint32_t col = 0; col < row; ++col) {
                    condensed[pair_index(col, row)] = row_vals[col];
                }
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(exc_mtx);
            if (!first_exc) {
                first_exc = std::current_exception();
            }
        }
    };

    if (nt <= 1) {
        worker_fn();
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(nt);
        for (uint32_t t = 0; t < nt; ++t) {
            pool.emplace_back(worker_fn);
        }
    }
    if (first_exc) {
        std::rethrow_exception(first_exc);
    }

    w.reserve(4 + n_pairs * 4);
    w.write_u32(n);
    for (float v : condensed) {
        w.write_f32(v);
    }
}

void execute_op_guide_tree(ByteReader& r, ByteWriter& w) {
    WireAlignParams wp = parse_align_params(r);
    auto seqs = parse_sequence_list(r, true);
    const size_t n = seqs.size();
    if (n == 0) {
        w.write_u32(0);
        return;
    }
    if (n == 1) {
        std::string single = "0:1.0;";
        w.write_u32(static_cast<uint32_t>(single.size()));
        w.write_bytes(single.data(), single.size());
        return;
    }

    CParams cparams = build_cparams(wp, 1);
    CFAMSA famsa(cparams);
    famsa.adjustParams(static_cast<int>(n));

    std::vector<CSequence> seqvec;
    seqvec.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        seqvec.emplace_back(std::to_string(i), seqs[i], static_cast<int>(i), nullptr);
    }

    famsa.sortAndExtendSequences(seqvec);

    std::vector<CSequence*> ptrvec(n);
    std::vector<int> og2map(n);
    for (size_t i = 0; i < n; ++i) {
        og2map[i] = static_cast<int>(i);
        ptrvec[i] = &seqvec[i];
    }

    if (!famsa.params.keepDuplicates) {
        famsa.removeDuplicates(ptrvec, og2map);
    }
    for (size_t i = 0; i < ptrvec.size(); ++i) {
        ptrvec[i]->sequence_no = static_cast<int>(i);
    }

    GuideTree tree;
    if (ptrvec.size() > 1) {
        auto gen = famsa.createTreeGenerator(famsa.params);
        (*gen)(ptrvec, tree.raw());
    } else {
        tree.raw().emplace_back(-1, -1);
    }
    famsa.shrinkSequences(seqvec);
    tree.fromUnique(og2map);

    std::string newick;
    NewickParser nw(false);
    nw.store(seqvec, tree.raw(), newick);

    w.write_u32(static_cast<uint32_t>(newick.size()));
    w.write_bytes(newick.data(), newick.size());
}

// Low-level POSIX fd helpers handling EINTR and partial reads/writes.
bool read_exact_fd(int fd, uint8_t* dst, size_t n, bool& clean_eof_at_start) {
    clean_eof_at_start = false;
    size_t got = 0;
    while (got < n) {
        ssize_t rc = ::read(fd, dst + got, n - got);
        if (rc == 0) {
            if (got == 0) {
                clean_eof_at_start = true;
            }
            return false;
        }
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        got += static_cast<size_t>(rc);
    }
    return true;
}

bool write_all_fd(int fd, const uint8_t* src, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t rc = ::write(fd, src + sent, n - sent);
        if (rc <= 0) {
            if (rc < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        sent += static_cast<size_t>(rc);
    }
    return true;
}

bool send_response_frame(
    int out_fd,
    uint8_t status,
    uint32_t req_id,
    const uint8_t* payload,
    size_t payload_len) {
    if (payload_len > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    uint8_t hdr[16];
    std::memcpy(hdr, MAGIC, 4);
    hdr[4] = status;
    hdr[5] = 0;
    hdr[6] = 0;
    hdr[7] = 0;
    hdr[8] = static_cast<uint8_t>(req_id & 0xFF);
    hdr[9] = static_cast<uint8_t>((req_id >> 8) & 0xFF);
    hdr[10] = static_cast<uint8_t>((req_id >> 16) & 0xFF);
    hdr[11] = static_cast<uint8_t>((req_id >> 24) & 0xFF);
    uint32_t plen = static_cast<uint32_t>(payload_len);
    hdr[12] = static_cast<uint8_t>(plen & 0xFF);
    hdr[13] = static_cast<uint8_t>((plen >> 8) & 0xFF);
    hdr[14] = static_cast<uint8_t>((plen >> 16) & 0xFF);
    hdr[15] = static_cast<uint8_t>((plen >> 24) & 0xFF);

    if (!write_all_fd(out_fd, hdr, 16)) {
        return false;
    }
    if (plen > 0 && !write_all_fd(out_fd, payload, plen)) {
        return false;
    }
    return true;
}

// Serve sequential FMS1 frames on (in_fd, out_fd) until clean EOF or fatal I/O error.
int serve_stream(int in_fd, int out_fd) {
    std::vector<uint8_t> req_buf;
    std::vector<uint8_t> resp_buf;

    while (true) {
        uint8_t hdr[16];
        bool clean_eof = false;
        if (!read_exact_fd(in_fd, hdr, 16, clean_eof)) {
            return clean_eof ? 0 : 1;
        }

        uint32_t req_id = static_cast<uint32_t>(hdr[8]) |
                          (static_cast<uint32_t>(hdr[9]) << 8) |
                          (static_cast<uint32_t>(hdr[10]) << 16) |
                          (static_cast<uint32_t>(hdr[11]) << 24);
        uint32_t payload_len = static_cast<uint32_t>(hdr[12]) |
                               (static_cast<uint32_t>(hdr[13]) << 8) |
                               (static_cast<uint32_t>(hdr[14]) << 16) |
                               (static_cast<uint32_t>(hdr[15]) << 24);

        if (std::memcmp(hdr, MAGIC, 4) != 0) {
            const char* msg = "invalid FMS1 magic";
            (void)send_response_frame(
                out_fd, STATUS_PROTOCOL_ERROR, req_id,
                reinterpret_cast<const uint8_t*>(msg), std::strlen(msg));
            return 1;
        }

        if (payload_len > MAX_PAYLOAD_LEN) {
            const char* msg = "payload_len exceeds maximum frame limit";
            (void)send_response_frame(
                out_fd, STATUS_PROTOCOL_ERROR, req_id,
                reinterpret_cast<const uint8_t*>(msg), std::strlen(msg));
            return 1;
        }

        req_buf.resize(payload_len);
        if (payload_len > 0) {
            bool dummy_eof = false;
            if (!read_exact_fd(in_fd, req_buf.data(), payload_len, dummy_eof)) {
                return 1;
            }
        }

        const uint8_t op = hdr[4];
        resp_buf.clear();
        ByteReader reader(req_buf.data(), req_buf.size());
        ByteWriter writer(resp_buf);

        uint8_t status = STATUS_OK;
        std::string err_text;

        try {
            switch (op) {
                case OP_PING: {
                    CParams probe;
                    writer.write_str16(FAMSAD_VERSION);
                    writer.write_str16(FAMSA_VER);
                    writer.write_str16(simd_name(probe.instruction_set));
                    writer.write_u32(default_hw_threads());
                    break;
                }
                case OP_ALIGN: {
                    OwnedMatrix mat = execute_op_align(reader);
                    write_matrix(writer, mat);
                    break;
                }
                case OP_ADD: {
                    OwnedMatrix mat = execute_op_add(reader);
                    write_matrix(writer, mat);
                    break;
                }
                case OP_ALIGN_PROFILES: {
                    OwnedMatrix mat = execute_op_align_profiles(reader);
                    write_matrix(writer, mat);
                    break;
                }
                case OP_CLEAN_MSA: {
                    OwnedMatrix mat = execute_op_clean_msa(reader);
                    write_matrix(writer, mat);
                    break;
                }
                case OP_BATCH: {
                    execute_op_batch(reader, writer);
                    break;
                }
                case OP_DISTANCES: {
                    execute_op_distances(reader, writer);
                    break;
                }
                case OP_GUIDE_TREE: {
                    execute_op_guide_tree(reader, writer);
                    break;
                }
                default:
                    throw ProtocolError("unknown opcode: " + std::to_string(op));
            }
            if (reader.remaining() != 0) {
                throw ProtocolError("unexpected trailing bytes in request payload");
            }
            if (resp_buf.size() > MAX_PAYLOAD_LEN) {
                throw InvalidArgumentError("response payload exceeds FMS1 frame limit");
            }
        } catch (const InvalidArgumentError& e) {
            status = STATUS_INVALID_ARGUMENT;
            err_text = e.what();
        } catch (const ProtocolError& e) {
            status = STATUS_PROTOCOL_ERROR;
            err_text = e.what();
        } catch (const std::exception& e) {
            status = STATUS_INTERNAL_ERROR;
            err_text = e.what();
        } catch (...) {
            status = STATUS_INTERNAL_ERROR;
            err_text = "unknown non-std exception in famsad";
        }

        if (status == STATUS_OK) {
            if (!send_response_frame(out_fd, STATUS_OK, req_id, resp_buf.data(), resp_buf.size())) {
                return 1;
            }
        } else {
            if (!send_response_frame(
                    out_fd, status, req_id,
                    reinterpret_cast<const uint8_t*>(err_text.data()), err_text.size())) {
                return 1;
            }
        }
    }
}

std::atomic<bool> g_stop_requested{false};
std::atomic<int> g_wakeup_write_fd{-1};

void handle_term_signal(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
    int wfd = g_wakeup_write_fd.load(std::memory_order_relaxed);
    if (wfd >= 0) {
        const uint8_t b = 1;
        ssize_t ignored = ::write(wfd, &b, 1);
        (void)ignored;
    }
}

int serve_unix_socket(const std::string& sock_path) {
    if (sock_path.empty()) {
        std::fprintf(stderr, "famsad: empty socket path\n");
        return 2;
    }

    sockaddr_un addr{};
    if (sock_path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "famsad: socket path too long (%zu bytes)\n", sock_path.size());
        return 2;
    }
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path.data(), sock_path.size());

    // Check existing path: refuse to unlink non-sockets or hijack a live listening socket.
    struct stat st{};
    if (::lstat(sock_path.c_str(), &st) == 0) {
        if (!S_ISSOCK(st.st_mode)) {
            std::fprintf(stderr, "famsad: refusing to unlink non-socket path %s\n", sock_path.c_str());
            return 2;
        }
        int probe_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (probe_fd >= 0) {
            int crc = ::connect(probe_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
            int cerr = errno;
            ::close(probe_fd);
            if (crc == 0 || cerr == EAGAIN || cerr == EACCES) {
                std::fprintf(
                    stderr,
                    "famsad: another server is already active on socket %s\n",
                    sock_path.c_str());
                return 2;
            }
        }
        ::unlink(sock_path.c_str());
    }

    int pipe_fds[2] = {-1, -1};
    if (::pipe2(pipe_fds, O_NONBLOCK | O_CLOEXEC) < 0) {
        std::perror("famsad: pipe2");
        return 1;
    }

    int listen_fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (listen_fd < 0) {
        std::perror("famsad: socket");
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        return 1;
    }

    mode_t old_umask = ::umask(0077);
    int bind_rc = ::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    ::umask(old_umask);
    if (bind_rc < 0) {
        std::perror("famsad: bind");
        ::close(listen_fd);
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        return 1;
    }

    if (::listen(listen_fd, 128) < 0) {
        std::perror("famsad: listen");
        ::close(listen_fd);
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        ::unlink(sock_path.c_str());
        return 1;
    }

    g_stop_requested.store(false, std::memory_order_relaxed);
    g_wakeup_write_fd.store(pipe_fds[1], std::memory_order_relaxed);

    struct sigaction sa{};
    sa.sa_handler = handle_term_signal;
    sigemptyset(&sa.sa_mask);
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    std::mutex client_mtx;
    std::condition_variable client_cv;
    size_t active_clients = 0;

    while (!g_stop_requested.load(std::memory_order_relaxed)) {
        pollfd pfds[2]{};
        pfds[0].fd = listen_fd;
        pfds[0].events = POLLIN;
        pfds[1].fd = pipe_fds[0];
        pfds[1].events = POLLIN;

        int prc = ::poll(pfds, 2, -1);
        if (prc < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if ((pfds[1].revents & POLLIN) != 0 || g_stop_requested.load(std::memory_order_relaxed)) {
            break;
        }
        if ((pfds[0].revents & POLLIN) == 0) {
            continue;
        }

        int client_fd = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
        if (client_fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK ||
                errno == ECONNABORTED || errno == EPROTO) {
                continue;
            }
            if (errno == EMFILE || errno == ENFILE) {
                ::usleep(10000);
                continue;
            }
            break;
        }

        {
            std::unique_lock<std::mutex> lk(client_mtx);
            client_cv.wait(lk, [&]() {
                return active_clients < MAX_SOCKET_CLIENTS ||
                       g_stop_requested.load(std::memory_order_relaxed);
            });
            if (g_stop_requested.load(std::memory_order_relaxed)) {
                ::close(client_fd);
                break;
            }
            ++active_clients;
        }

        try {
            std::thread([client_fd, &client_mtx, &client_cv, &active_clients]() {
                (void)serve_stream(client_fd, client_fd);
                ::close(client_fd);
                std::lock_guard<std::mutex> lk(client_mtx);
                --active_clients;
                client_cv.notify_all();
            }).detach();
        } catch (...) {
            ::close(client_fd);
            std::lock_guard<std::mutex> lk(client_mtx);
            --active_clients;
            client_cv.notify_all();
        }
    }

    g_wakeup_write_fd.store(-1, std::memory_order_relaxed);
    ::close(listen_fd);
    ::unlink(sock_path.c_str());

    // Wait for all in-flight client threads to finish before C++ static destructors run.
    {
        std::unique_lock<std::mutex> lk(client_mtx);
        client_cv.wait(lk, [&]() { return active_clients == 0; });
    }

    ::close(pipe_fds[0]);
    ::close(pipe_fds[1]);
    return 0;
}

void print_usage(FILE* out) {
    CParams probe;
    std::fprintf(
        out,
        "famsad %s (FAMSA %s, SIMD=%s, threads=%u) [GPL-3.0-or-later]\n\n"
        "Usage:\n"
        "  famsad [--stdio]                Serve FMS1 binary frames on stdin/stdout (default)\n"
        "  famsad --socket <path.sock>     Serve concurrent FMS1 connections on a Unix socket\n"
        "  famsad --version                Print version & build capabilities\n"
        "  famsad --help                   Show this help message\n",
        FAMSAD_VERSION,
        FAMSA_VER,
        simd_name(probe.instruction_set),
        default_hw_threads());
}

} // namespace

int main(int argc, char** argv) {
    ::signal(SIGPIPE, SIG_IGN);

    // Silence all FAMSA internal stdout loggers so stdout stays 100% binary-clean in --stdio mode.
    Log::getInstance(Log::LEVEL_NORMAL).disable();
    Log::getInstance(Log::LEVEL_VERBOSE).disable();
    Log::getInstance(Log::LEVEL_DEBUG).disable();

    bool stdio_mode = true;
    std::string socket_path;

    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--stdio") {
            stdio_mode = true;
        } else if (arg == "--socket") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "famsad: --socket requires a path argument\n");
                return 2;
            }
            stdio_mode = false;
            socket_path = argv[++i];
        } else if (arg == "--version" || arg == "-V") {
            CParams probe;
            std::printf(
                "famsad %s (famsa %s, simd %s)\n",
                FAMSAD_VERSION, FAMSA_VER, simd_name(probe.instruction_set));
            return 0;
        } else if (arg == "--help" || arg == "-h") {
            print_usage(stdout);
            return 0;
        } else {
            std::fprintf(stderr, "famsad: unknown option '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        }
    }

    if (stdio_mode) {
        // Redirect stdout fd (1) exclusively to the frame channel; move fd 1 to a private dup
        // and point fd 1 -> fd 2 (stderr) so any accidental library printf/cout cannot corrupt frames!
        int frame_out_fd = ::dup(STDOUT_FILENO);
        if (frame_out_fd < 0) {
            std::perror("famsad: dup(STDOUT_FILENO)");
            return 1;
        }
        ::fcntl(frame_out_fd, F_SETFD, FD_CLOEXEC);
        if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            std::perror("famsad: dup2(STDERR_FILENO, STDOUT_FILENO)");
            ::close(frame_out_fd);
            return 1;
        }
        int rc = serve_stream(STDIN_FILENO, frame_out_fd);
        ::close(frame_out_fd);
        return rc;
    }

    return serve_unix_socket(socket_path);
}
