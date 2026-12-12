#!/usr/bin/env python3
"""Copy FAMSA2 C++ sources from ref/FAMSA into a build staging tree and apply
in-memory library patches (without modifying ref/FAMSA in-place).

Patches applied:
1. Guard `io_service.h` include in `msa.cpp` so gzip file-I/O deps are unused.
2. Expose `CFAMSA` internals (`public:`) and fix upstream `alignProfiles`:
   - return `true` instead of `0` (`false`) on success,
   - respect `params.n_threads` during profile-profile DP.
3. Fix upstream `CProfile::AppendRawSequence` off-by-one width bug when
   appending `CGappedSequence` rows that already carry a leading `GUARD`
   (`gapped_size` never includes `GUARD`), and sync `width` in
   `RefineMostEmptyAndFullColumn`.
4. Allow `CSequence` / `CGappedSequence` construction directly from
   `std::string_view`, add default/copy/move operations on `CSequence`, and
   make `original_no` assignable.
5. Add default constructors to `refresh::memory_monotonic_*` and `NewickParser`.
6. Remove misplaced `alignas(...)` qualifiers on local SIMD variables in
   `lcsbp_avx2_intr.h` and `lcsbp_avx512_intr.h` for GCC 15/16 compatibility.
7. Harden runtime CPUID/XCR0 SIMD detection; run thread-pool-free paths inline when
   `n_threads <= 1`; cache thread-pool spin calibration; keep guided banded refinement DP
   with multiple threads (see numbered comments in `patch_tree`).
8. (patch 12 in `patch_tree`) Spin-then-yield backoff in `refresh::spin_barrier`, the
   thread-pool busy waits and the MSTPrim worker sync, so the per-row-synchronised parallel
   profile DP and guide-tree construction do not collapse when their threads are descheduled
   (oversubscription, SMT siblings, other load).
9. (patch 13) Fix an uninitialised read in `CProfile::CalculateTotalScore` that made
   refinement results depend on leftover heap contents (upstream PR refresh-bio/FAMSA#67).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil


def replace_exact(
    path: Path,
    old: str,
    new: str,
    *,
    already_present: tuple[str, ...] = (),
    encoding: str = "utf-8",
) -> None:
    text = path.read_text(encoding=encoding)
    if old not in text:
        if new in text or any(marker in text for marker in already_present):
            return
        raise RuntimeError(f"Expected snippet not found in {path}:\n{old}")
    if old in new and new in text:
        return
    path.write_text(text.replace(old, new, 1), encoding=encoding)


def patch_tree(dst: Path) -> None:
    # 1. msa.h: make protected members public so famsad can drive CFAMSA in-memory.
    replace_exact(
        dst / "src/msa.h",
        "class CFAMSA \n{\nprotected:",
        "class CFAMSA \n{\npublic:",
    )

    # 2. msa.cpp: guard io_service.h, skip active_thread_pool_v2 when n_threads <= 1,
    #    avoid spawning std::thread in ComputeAlignment when n_threads <= 1, and fix
    #    alignProfiles return value + threads + reuse this->atp.
    replace_exact(
        dst / "src/msa.cpp",
        '#include "./core/io_service.h"\n#include "./utils/log.h"',
        '#include "./utils/log.h"\n#ifdef DEVELOPER_MODE\n#include "./core/io_service.h"\n#endif',
    )
    replace_exact(
        dst / "src/msa.cpp",
        "\tatp(_params.n_threads, _params.n_threads)",
        "\tatp(_params.n_threads > 1 ? _params.n_threads : 0, _params.n_threads > 1 ? _params.n_threads : 0)",
    )
    replace_exact(
        dst / "src/msa.cpp",
        """\tfor(uint32_t i = 0; i < params.n_threads; ++i)
\t\tworkers[i] = new thread([&]{""",
        """\tauto worker_fn = [&]{""",
    )
    replace_exact(
        dst / "src/msa.cpp",
        """\t\t\t}
\t\t});

\tfor(auto p : workers)
\t{
\t\tp->join();
\t\tdelete p;
\t}
\tworkers.clear();""",
        """\t\t\t}
\t\t};

\tif (params.n_threads <= 1) {
\t\tworker_fn();
\t} else {
\t\tfor (uint32_t i = 0; i < params.n_threads; ++i)
\t\t\tworkers[i] = new thread(worker_fn);
\t\tfor (auto p : workers) {
\t\t\tp->join();
\t\t\tdelete p;
\t\t}
\t\tworkers.clear();
\t}""",
        already_present=("if (params.n_threads <= 1)",),
    )
    replace_exact(
        dst / "src/msa.cpp",
        """\tuint32_t no_rows_per_box = 4;

\trefresh::active_thread_pool_v2 atp(1, 1);

\tfinal_profile = new CProfile(&prof_1, &prof_2, &params, 1, no_rows_per_box, &atp);
\tif (!final_profile) {
\t\treturn false;
\t}
\tLOG_VERBOSE << "[OK]" << endl;
\ttimers[TIMER_ALIGNMENT].StopTimer();


\ttimers[TIMER_REFINMENT].StartTimer();
\tLOG_VERBOSE << "Computing refinement...";
\tif (!RefineAlignment(final_profile, 1))
\t\treturn false;
\tLOG_VERBOSE << "[OK]" << endl;
\ttimers[TIMER_REFINMENT].StopTimer();

\tif (params.verbose_mode || params.very_verbose_mode) {
\t\tstatistics.put("time.alignment", timers[TIMER_ALIGNMENT].GetElapsedTime());
\t\tstatistics.put("time.refinement", timers[TIMER_REFINMENT].GetElapsedTime());
\t}

\treturn 0;""",
        """\tuint32_t no_rows_per_box = 4;
\tuint32_t nt = params.n_threads > 0 ? params.n_threads : 1;

\tfinal_profile = new CProfile(&prof_1, &prof_2, &params, nt, no_rows_per_box, &atp);
\tif (!final_profile) {
\t\treturn false;
\t}
\tLOG_VERBOSE << "[OK]" << endl;
\ttimers[TIMER_ALIGNMENT].StopTimer();

\ttimers[TIMER_REFINMENT].StartTimer();
\tLOG_VERBOSE << "Computing refinement...";
\tif (!RefineAlignment(final_profile, nt))
\t\treturn false;
\tLOG_VERBOSE << "[OK]" << endl;
\ttimers[TIMER_REFINMENT].StopTimer();

\tif (params.verbose_mode || params.very_verbose_mode) {
\t\tstatistics.put("time.alignment", timers[TIMER_ALIGNMENT].GetElapsedTime());
\t\tstatistics.put("time.refinement", timers[TIMER_REFINMENT].GetElapsedTime());
\t}

\treturn true;""",
        already_present=("uint32_t nt = params.n_threads > 0 ? params.n_threads : 1;",),
    )

    # 3. profile.cpp: fix AppendRawSequence off-by-one width when symbols[0] == GUARD.
    replace_exact(
        dst / "src/core/profile.cpp",
        """\tif(data.empty())
\t{
\t\tif(*(gs.symbols) != GUARD)
\t\t\twidth = gs.gapped_size;
\t\telse
\t\t\twidth = gs.gapped_size - 1;
\t\tcounters.resize(width + 1);
\t\tcounters.set_zeros(params->instruction_set);
\t\tscores.resize(width + 1);
\t\tscores.set_zeros(params->instruction_set);
\t}
\telse
\t{
\t\tsize_t curr_size;
\t\tif(*(gs.symbols) != GUARD)
\t\t\tcurr_size = gs.gapped_size;
\t\telse
\t\t\tcurr_size = gs.gapped_size - 1;
\t\tif (curr_size != width)
\t\t\tassert(0);
\t}""",
        """\tif(data.empty())
\t{
\t\twidth = gs.gapped_size;
\t\tcounters.resize(width + 1);
\t\tcounters.set_zeros(params->instruction_set);
\t\tscores.resize(width + 1);
\t\tscores.set_zeros(params->instruction_set);
\t}
\telse
\t{
\t\tsize_t curr_size = gs.gapped_size;
\t\tif (curr_size != width)
\t\t\tassert(0);
\t}""",
    )

    # 4. msa_refinement.cpp: ensure profile_to_refine->width matches gapped_size.
    replace_exact(
        dst / "src/msa_refinement.cpp",
        "\tif (!valid_gap_stats)\n\t\tprofile_to_refine->GetGapStats(gap_stats);",
        "\tif (!valid_gap_stats)\n\t{\n\t\tprofile_to_refine->width = size;\n\t\tprofile_to_refine->GetGapStats(gap_stats);\n\t}",
    )

    # 5. sequence.h & sequence.cpp: string_view constructors, mutable original_no, move/copy.
    replace_exact(
        dst / "src/core/sequence.h",
        "#include <string>",
        "#include <string>\n#include <string_view>",
    )
    replace_exact(
        dst / "src/core/sequence.h",
        "class CSequence\n{\n\tstatic char mapping_table[25];",
        "class CSequence\n{\npublic:\n\tstatic char mapping_table[25];",
    )
    replace_exact(
        dst / "src/core/sequence.h",
        "\tconst int original_no;",
        "\tint original_no;",
    )
    replace_exact(
        dst / "src/core/sequence.h",
        """\tCSequence() = delete;
\tCSequence(const string& _id, const string& seq, int sequence_no = -1, memory_monotonic_safe *mma = nullptr);
\t
\t// sequences are not copyable
\tCSequence(const CSequence& x) noexcept = delete;
\tCSequence& operator=(const CSequence& x) noexcept = delete;

\tCSequence(CSequence&& x) noexcept;
\tCSequence& operator=(CSequence&& x) noexcept = delete;""",
        """\tCSequence();
\tCSequence(const string& _id, std::string_view seq, int sequence_no = -1, memory_monotonic_safe *mma = nullptr);
\t
\tCSequence(const CSequence& x);
\tCSequence& operator=(const CSequence& x) noexcept = delete;

\tCSequence(CSequence&& x) noexcept;
\tCSequence& operator=(CSequence&& x) noexcept;""",
    )
    replace_exact(
        dst / "src/core/sequence.h",
        "class CGappedSequence\n{\n\tstatic char mapping_table[25];",
        "class CGappedSequence\n{\npublic:\n\tstatic char mapping_table[25];\nprivate:",
    )
    replace_exact(
        dst / "src/core/sequence.h",
        "\tCGappedSequence(const string& _id, const string& seq, int seq_no=-1, memory_monotonic_safe *mma=nullptr);",
        "\tCGappedSequence(const string& _id, std::string_view seq, int seq_no=-1, memory_monotonic_safe *mma=nullptr);",
    )

    replace_exact(
        dst / "src/core/sequence.cpp",
        "CSequence::CSequence(const string& _id, const string& seq, int sequence_no, memory_monotonic_safe* mma)",
        """CSequence::CSequence()
\t:
\tlength(0),
\tdata_size(0),
\tdata(nullptr),
\tp_bit_masks(nullptr),
\tp_bv_len(0),
\toriginal_no(-1),
\tsequence_no(-1),
\tmma(nullptr)
{}

CSequence::CSequence(const string& _id, std::string_view seq, int sequence_no, memory_monotonic_safe* mma)""",
    )
    replace_exact(
        dst / "src/core/sequence.cpp",
        "/*\nCSequence& CSequence::operator=(CSequence&& x) noexcept",
        """CSequence::CSequence(const CSequence& x)
{
\tlength = x.length;
\tdata_size = x.data_size;
\tsequence_no = x.sequence_no;
\toriginal_no = x.original_no;
\tmma = x.mma;
\tid = x.id;
\tuppercase = x.uppercase;
\tp_bv_len = x.p_bv_len;
\textra_symbols = x.extra_symbols;

\tif (length)
\t{
\t\tif (mma)
\t\t\tdata = (symbol_t*)mma->allocate(data_size + 1);
\t\telse
\t\t\tdata = new symbol_t[data_size + 1];
\t\tcopy_n(x.data, data_size, data);
\t}
\telse
\t\tdata = nullptr;

\tif (p_bv_len && x.p_bit_masks)
\t{
\t\tp_bit_masks = new bit_vec_t[p_bv_len * NO_SYMBOLS];
\t\tcopy_n(x.p_bit_masks, p_bv_len * NO_SYMBOLS, p_bit_masks);
\t}
\telse
\t\tp_bit_masks = nullptr;
}

CSequence& CSequence::operator=(CSequence&& x) noexcept""",
    )
    replace_exact(
        dst / "src/core/sequence.cpp",
        """\tthis->sequence_no = move(x.sequence_no);
\tthis->length = move(x.length);
\tthis->id = move(x.id);

\tdelete_arr_ptr(this->data);
\tthis->data = x.data;
\tx.data = nullptr;
\tdata_size = x.data_size;
\tthis->mma = x.mma;
\tx.mma = nullptr;

\tthis->uppercase = move(x.uppercase);

\tthis->p_bit_masks = x.p_bit_masks;
\tx.p_bit_masks = nullptr;
\tthis->p_bv_len = x.p_bv_len;

\treturn *this;
}\n*/""",
        """\tthis->sequence_no = move(x.sequence_no);
\tthis->original_no = move(x.original_no);
\tthis->length = move(x.length);
\tthis->id = move(x.id);

\tdelete_arr_ptr(this->data);
\tthis->data = x.data;
\tx.data = nullptr;
\tdata_size = x.data_size;
\tthis->mma = x.mma;
\tx.mma = nullptr;

\tthis->uppercase = move(x.uppercase);
\tthis->extra_symbols = move(x.extra_symbols);

\tdelete_arr_ptr(this->p_bit_masks);
\tthis->p_bit_masks = x.p_bit_masks;
\tx.p_bit_masks = nullptr;
\tthis->p_bv_len = x.p_bv_len;

\treturn *this;
}""",
    )
    replace_exact(
        dst / "src/core/sequence.cpp",
        """CGappedSequence::CGappedSequence(const string& _id, const string& seq, int seq_no, memory_monotonic_safe* mma) 
\t: mma(mma), sequence_no(seq_no), id(_id)""",
        """CGappedSequence::CGappedSequence(const string& _id, std::string_view seq, int seq_no, memory_monotonic_safe* mma) 
\t: mma(mma), original_no(seq_no), sequence_no(seq_no), id(_id)""",
    )

    # 6. memory_monotonic.h & NewickParser.h default constructors.
    mm_path = dst / "src/utils/memory_monotonic.h"
    mm_txt = mm_path.read_text(encoding="utf-8")
    mm_txt = mm_txt.replace(
        "\t\tmemory_monotonic_base() = delete;",
        "\t\tmemory_monotonic_base() : memory_monotonic_base(1ull << 20, 64) {}",
    )
    mm_txt = mm_txt.replace(
        "\t\tmemory_monotonic_unsafe() = delete;",
        "",
    )
    mm_txt = mm_txt.replace(
        "\t\tmemory_monotonic_safe() = delete;",
        "",
    )
    mm_path.write_text(mm_txt, encoding="utf-8")

    replace_exact(
        dst / "src/tree/NewickParser.h",
        "\tNewickParser(bool verbose) : verbose(verbose) {}",
        "\tNewickParser() : verbose(false) {}\n\tNewickParser(bool verbose) : verbose(verbose) {}",
    )

    # 7. Harden runtime CPUID + OSXSAVE/XCR0 detection in params.cpp so a single x86-64
    #    binary safely falls back across AVX-512 -> AVX2 -> AVX -> baseline SSE2 even in
    #    hypervisors/VMs where XSAVE is masked off.
    replace_exact(
        dst / "src/core/params.cpp",
        "#include <thread>",
        """#include <cstdint>
#include <thread>

#if defined(SIMD_AVX) || defined(SIMD_AVX2) || defined(SIMD_AVX512)
static inline uint64_t read_xcr0()
{
#if defined(_MSC_VER)
\treturn _xgetbv(0);
#else
\tuint32_t eax = 0, edx = 0;
\tasm volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
\treturn (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}
#endif""",
        already_present=("read_xcr0()",),
    )
    replace_exact(
        dst / "src/core/params.cpp",
        """\t// verify instruction sets
#if defined(SIMD_AVX) || defined(SIMD_AVX2) || defined(SIMD_AVX512)
\tif ((CPUID(1).ECX() >> 28) & 1)
\t{
\t\tinstruction_set = instruction_set_t::avx;
\t}
#endif

#if defined(SIMD_AVX2) || defined(SIMD_AVX512)
\tif ((CPUID(7).EBX() >> 5) & 1)
\t{
\t\tinstruction_set = instruction_set_t::avx2;
\t}
#endif

#if defined(SIMD_AVX512)
\tif (((CPUID(7).EBX() >> 16) & 3) == 3)\t// bit 16 (AVX512f) and 17 (AVX512dq) set 
\t{
\t\tuint64_t xcr0 = _xgetbv(0);
\t\tif((xcr0 & 0xE0) == 0xE0)
\t\t\tinstruction_set = instruction_set_t::avx512;
\t}
#endif""",
        """\t// verify instruction sets (check max CPUID leaf + OSXSAVE + XCR0 OS register state)
#if defined(SIMD_AVX) || defined(SIMD_AVX2) || defined(SIMD_AVX512)
\t{
\t\tconst uint32_t max_leaf = CPUID(0).EAX();
\t\tconst uint32_t ecx1 = CPUID(1).ECX();
\t\tconst bool osxsave = ((ecx1 >> 27) & 1u) != 0;
\t\tconst uint64_t xcr0 = osxsave ? read_xcr0() : 0ull;
\t\tconst bool os_avx = (xcr0 & 0x06ull) == 0x06ull;
\t\tconst bool os_avx512 = (xcr0 & 0xE6ull) == 0xE6ull;

\t\tif (os_avx && ((ecx1 >> 28) & 1u))
\t\t{
\t\t\tinstruction_set = instruction_set_t::avx;
\t\t}
#if defined(SIMD_AVX2) || defined(SIMD_AVX512)
\t\tif (os_avx && max_leaf >= 7)
\t\t{
\t\t\tconst uint32_t ebx7 = CPUID(7).EBX();
\t\t\tif ((ebx7 >> 5) & 1u)
\t\t\t{
\t\t\t\tinstruction_set = instruction_set_t::avx2;
\t\t\t}
#if defined(SIMD_AVX512)
\t\t\tif (os_avx512 && (((ebx7 >> 16) & 3u) == 3u))
\t\t\t{
\t\t\t\tinstruction_set = instruction_set_t::avx512;
\t\t\t}
#endif
\t\t}
#endif
\t}
#endif""",
        already_present=("os_avx512",),
    )

    # 8. GCC 15/16 misplaced alignas(...) on local SIMD vectors in AVX2/AVX512 headers.
    for simd_hdr in ("src/simd/lcsbp_avx2_intr.h", "src/simd/lcsbp_avx512_intr.h"):
        p = dst / simd_hdr
        txt = p.read_text(encoding="utf-8")
        txt = re.sub(r"\b(__m128i|__m256i|__m512i|__mmask8)\s+alignas\(\d+\)\s+", r"\1 ", txt)
        p.write_text(txt, encoding="utf-8")

    # 9. active_thread_pool.h: skip busy-tick spin calibration entirely when max_pool_size == 0,
    #    and cache the calibrated busy_ticks in a process-wide static so multi-threaded straggler
    #    alignments pay 0 ms calibration overhead after the first call.
    replace_exact(
        dst / "libs/refresh/active_thread_pool/lib/active_thread_pool.h",
        """\t\tactive_thread_pool_v2(size_t init_pool_size, size_t max_pool_size, std::chrono::duration<double> busy_time = std::chrono::milliseconds(2)) :
\t\t\tmax_pool_size(max_pool_size)
\t\t{
\t\t\tadjust_busy_time(busy_time);

#ifdef REFRESH_ATP_DEBUG
\t\t\tstd::cout << "atp busy_ticks: " << busy_ticks << std::endl;
#endif

\t\t\tinit_workers(init_pool_size);
\t\t}""",
        """\t\tactive_thread_pool_v2(size_t init_pool_size, size_t max_pool_size, std::chrono::duration<double> busy_time = std::chrono::milliseconds(2)) :
\t\t\tmax_pool_size(max_pool_size)
\t\t{
\t\t\tif (max_pool_size == 0)
\t\t\t{
\t\t\t\tbusy_ticks = 0;
\t\t\t\treturn;
\t\t\t}
\t\t\tstatic const size_t cached_busy_ticks = [this, busy_time]() {
\t\t\t\tadjust_busy_time(busy_time);
\t\t\t\treturn busy_ticks;
\t\t\t}();
\t\t\tbusy_ticks = cached_busy_ticks;

#ifdef REFRESH_ATP_DEBUG
\t\t\tstd::cout << "atp busy_ticks: " << busy_ticks << std::endl;
#endif

\t\t\tinit_workers(init_pool_size);
\t\t}""",
    )

    # 10. profile.cpp: preserve guided banded DP (radius = 50) during RefineAlignment even when
    #     no_threads > 1, keeping refinement fast (O(50*W) vs O(W^2)) and thread-count deterministic.
    prof_path = dst / "src/core/profile.cpp"
    prof_txt = prof_path.read_text(encoding="utf-8")
    if "is_guided" not in prof_txt and "column_mapping1 != nullptr && column_mapping2 != nullptr" not in prof_txt:
        old_guided_guard = "\t\tif (no_threads > 1)"
        new_guided_guard = "\t\tif (no_threads > 1 && !(column_mapping1 != nullptr && column_mapping2 != nullptr))"
        if prof_txt.count(old_guided_guard) < 2:
            raise RuntimeError("Expected CProfile::Align thread guards not found in profile.cpp")
        prof_txt = prof_txt.replace(old_guided_guard, new_guided_guard)
        prof_txt = prof_txt.replace(
            "\t\t\tif (no_threads > 1)",
            "\t\t\tif (no_threads > 1 && !(column_mapping1 != nullptr && column_mapping2 != nullptr))",
        )
        prof_path.write_text(prof_txt, encoding="utf-8")

    # 11. UPGMA.cpp & MSTPrim.cpp: run inline on calling thread when n_threads <= 1
    #     instead of spawning and joining a std::thread per small homolog group.
    replace_exact(
        dst / "src/tree/UPGMA.cpp",
        """\t// Calculation of similarities is made in working threads
\tfor (int i = 0; i < n_threads; ++i)
\t\tworkers[i] = new thread([&] {""",
        """\t// Calculation of similarities is made in working threads
\tauto worker_fn = [&] {""",
    )
    replace_exact(
        dst / "src/tree/UPGMA.cpp",
        """\t\t}
\t});

\tfor (auto p : workers)
\t{
\t\tp->join();
\t\tdelete p;
\t}
\tworkers.clear();""",
        """\t\t}
\t};

\tif (n_threads <= 1) {
\t\tworker_fn();
\t} else {
\t\tfor (int i = 0; i < n_threads; ++i)
\t\t\tworkers[i] = new thread(worker_fn);
\t\tfor (auto p : workers) {
\t\t\tp->join();
\t\t\tdelete p;
\t\t}
\t\tworkers.clear();
\t}""",
        already_present=("if (n_threads <= 1)",),
    )

    mst_path = dst / "src/tree/MSTPrim.cpp"
    mst_txt = mst_path.read_text(encoding="utf-8")
    if "run_mst_worker" not in mst_txt:
        old_mst_spawn = "\tfor (int i = 0; i < n_threads; ++i)\n\t{\n\t\tworkers.push_back(thread([&, i] {"
        new_mst_spawn = "\tauto run_mst_worker = [&](int i) {"
        if mst_txt.count(old_mst_spawn) < 2:
            raise RuntimeError("Expected MSTPrim worker loops not found")
        mst_txt = mst_txt.replace(old_mst_spawn, new_mst_spawn)
        mst_txt = mst_txt.replace(
            """\t\t\t}));
\t}

\tfor (auto& t : workers)
\t\tt.join();
\tworkers.clear();""",
            """\t\t};
\tif (n_threads <= 1) {
\t\trun_mst_worker(0);
\t} else {
\t\tfor (int i = 0; i < n_threads; ++i)
\t\t\tworkers.emplace_back(run_mst_worker, i);
\t\tfor (auto& t : workers)
\t\t\tt.join();
\t\tworkers.clear();
\t}""",
        )
        mst_path.write_text(mst_txt, encoding="utf-8")

    # 12. Spin-then-yield backoff for unbounded spin waits. Upstream spin_barrier (synchronised
    #     on every DP row in CProfile::ParAlign*), active_thread_pool_state::busy_wait (caller
    #     waiting for launched DP tasks) and the worker code-loading wait only issue `pause` and
    #     never give up the CPU. When the waited-on thread is descheduled (more runnable threads
    #     than CPUs, e.g. T DP threads + the spinning caller, or other load on the machine) every
    #     waiter burns its full timeslice per row: a 375-seq x 7.6 kaa family went from 1.7 s to
    #     ~90 s with 16 threads on 8 CPUs. After SPIN_BACKOFF_PAUSES pauses we call
    #     std::this_thread::yield() so the lagging thread can run (2048 pauses is roughly
    #     5-100 us depending on the CPU's pause latency). `noop()` itself is unchanged because
    #     the busy-tick calibration loop depends on it.
    utils_h = dst / "libs/refresh/active_thread_pool/lib/utils.h"
    replace_exact(
        utils_h,
        "#include <atomic>\n#include <cinttypes>\n",
        "#include <atomic>\n#include <cinttypes>\n#include <thread>\n",
    )
    replace_exact(
        utils_h,
        "\t\t\t//\t\t\t_mm_pause();\n#endif\n\t\t}\n\t}\n",
        """\t\t\t//\t\t\t_mm_pause();
#endif
\t\t}

\t\t// famsad: spin briefly, then yield the CPU on every further iteration.
\t\tclass spin_backoff
\t\t{
\t\t\tstatic constexpr uint32_t SPIN_BACKOFF_PAUSES = 2048;
\t\t\tuint32_t n = 0;
\t\tpublic:
\t\t\tinline void pause()
\t\t\t{
\t\t\t\tif (n < SPIN_BACKOFF_PAUSES)
\t\t\t\t{
\t\t\t\t\t++n;
\t\t\t\t\tnoop();
\t\t\t\t}
\t\t\t\telse
\t\t\t\t\tstd::this_thread::yield();
\t\t\t}
\t\t};
\t}
""",
    )
    replace_exact(
        utils_h,
        """            else 
            {
\t\t\t\twhile (generation.load(std::memory_order_acquire) == gen)
\t\t\t\t\tutils::noop();
            }""",
        """            else 
            {
\t\t\t\tutils::spin_backoff bo;
\t\t\t\twhile (generation.load(std::memory_order_acquire) == gen)
\t\t\t\t\tbo.pause();
            }""",
    )
    replace_exact(
        utils_h,
        """            int64_t gen = generation.load(std::memory_order_acquire);
            while (generation.load(std::memory_order_acquire) == gen)
\t\t\t\tutils::noop();""",
        """            int64_t gen = generation.load(std::memory_order_acquire);
\t\t\tutils::spin_backoff bo;
            while (generation.load(std::memory_order_acquire) == gen)
\t\t\t\tbo.pause();""",
    )
    atp_h = dst / "libs/refresh/active_thread_pool/lib/active_thread_pool.h"
    replace_exact(
        atp_h,
        """\t\t\twhile (no_working.load() != 0) [[likely]]
\t\t\t\trefresh::utils::noop();""",
        """\t\t\trefresh::utils::spin_backoff bo;
\t\t\twhile (no_working.load() != 0) [[likely]]
\t\t\t\tbo.pause();""",
    )
    replace_exact(
        atp_h,
        """\t\t\t\t\twhile (my_state.load() != thread_state_working)
\t\t\t\t\t{
\t\t\t\t\t\tutils::noop();
\t\t\t\t\t}""",
        """\t\t\t\t\tutils::spin_backoff bo;
\t\t\t\t\twhile (my_state.load() != thread_state_working)
\t\t\t\t\t{
\t\t\t\t\t\tbo.pause();
\t\t\t\t\t}""",
    )
    # MSTPrim (default guide tree) synchronises its n_threads workers once per added sequence
    # with a bare `while (flag) ;` spin (no pause, no yield): same treatment.
    mst_path = dst / "src/tree/MSTPrim.cpp"
    mst_txt = mst_path.read_text(encoding="utf-8")
    if "spin_backoff" not in mst_txt:
        mst_spin = re.compile(
            r"\n(\t+)while \(b_flag0\.test\(memory_order_relaxed\) == flag_value\)\n\t+;"
        )
        mst_txt, n_sub = mst_spin.subn(
            lambda m: (
                f"\n{m.group(1)}{{\n{m.group(1)}\trefresh::utils::spin_backoff bo;\n"
                f"{m.group(1)}\twhile (b_flag0.test(memory_order_relaxed) == flag_value)\n"
                f"{m.group(1)}\t\tbo.pause();\n{m.group(1)}}}"
            ),
            mst_txt,
        )
        if n_sub != 3:
            raise RuntimeError(f"Expected 3 MSTPrim spin loops, found {n_sub}")
        mst_path.write_text(mst_txt, encoding="utf-8")

    # 13. profile.cpp CalculateTotalScore: the length-2 gap step read gap_matrix[1], whose rows
    #     are only zeroed when length-1 gaps occur (gap_len_active[1]). Otherwise it read stale
    #     heap data, so refinement (which keeps/rejects candidates by total_score) could give
    #     different alignments for the same input depending on earlier jobs in the process.
    #     gap_ranges[1] is always set (gap_matrix[1] or 0). Upstream PR refresh-bio/FAMSA#67.
    replace_exact(
        dst / "src/core/profile.cpp",
        "\t\t\tgap_ranges[2][i] = gap_matrix[1][i] + gap_matrix[1][i + 1] + gap_matrix[2][i];",
        "\t\t\tgap_ranges[2][i] = gap_ranges[1][i] + gap_ranges[1][i + 1] + gap_matrix[2][i];",
    )
    replace_exact(
        dst / "src/core/profile.cpp",
        "\t\t\tgap_ranges[2][i] = gap_matrix[1][i] + gap_matrix[1][i + 1];",
        "\t\t\tgap_ranges[2][i] = gap_ranges[1][i] + gap_ranges[1][i + 1];",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--famsa-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    src_root: Path = args.famsa_root.resolve()
    out_dir: Path = args.out_dir.resolve()

    marker = out_dir / ".patched_v1"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copytree(src_root / "src", out_dir / "src")
    (out_dir / "libs").mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_root / "libs/refresh/active_thread_pool",
        out_dir / "libs/refresh/active_thread_pool",
    )

    patch_tree(out_dir)
    marker.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
