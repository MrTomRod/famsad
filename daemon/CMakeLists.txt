cmake_minimum_required(VERSION 3.20)
project(famsad VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)

set(FAMSA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../ref/FAMSA" CACHE PATH "Path to FAMSA2 checkout")
set(FAMSA_STAGED "${CMAKE_CURRENT_BINARY_DIR}/famsa_staged")

# Stage and patch FAMSA2 sources at configure time so source files exist for CMake
# dependency tracking without touching ref/FAMSA.
execute_process(
    COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/prepare_famsa.py"
            --famsa-root "${FAMSA_ROOT}"
            --out-dir "${FAMSA_STAGED}"
    RESULT_VARIABLE PREP_RES
)
if(NOT PREP_RES EQUAL 0)
    message(FATAL_ERROR "prepare_famsa.py failed with code ${PREP_RES}")
endif()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/prepare_famsa.py"
)

include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-funroll-loops" HAVE_UNROLL_LOOPS)

set(FAMSA_CORE_SOURCES
    "${FAMSA_STAGED}/src/msa.cpp"
    "${FAMSA_STAGED}/src/msa_refinement.cpp"
    "${FAMSA_STAGED}/src/tree/AbstractTreeGenerator.cpp"
    "${FAMSA_STAGED}/src/tree/Clustering.cpp"
    "${FAMSA_STAGED}/src/tree/DistanceCalculator.cpp"
    "${FAMSA_STAGED}/src/tree/FastTree.cpp"
    "${FAMSA_STAGED}/src/tree/GuideTree.cpp"
    "${FAMSA_STAGED}/src/tree/MSTPrim.cpp"
    "${FAMSA_STAGED}/src/tree/NeighborJoining.cpp"
    "${FAMSA_STAGED}/src/tree/NewickParser.cpp"
    "${FAMSA_STAGED}/src/tree/SingleLinkage.cpp"
    "${FAMSA_STAGED}/src/tree/UPGMA.cpp"
    "${FAMSA_STAGED}/src/utils/timer.cpp"
    "${FAMSA_STAGED}/src/utils/log.cpp"
    "${FAMSA_STAGED}/src/utils/utils.cpp"
    "${FAMSA_STAGED}/src/core/params.cpp"
    "${FAMSA_STAGED}/src/core/profile.cpp"
    "${FAMSA_STAGED}/src/core/profile_par.cpp"
    "${FAMSA_STAGED}/src/core/profile_seq.cpp"
    "${FAMSA_STAGED}/src/core/sequence.cpp"
    "${FAMSA_STAGED}/src/core/queues.cpp"
    "${FAMSA_STAGED}/src/lcs/lcsbp.cpp"
    "${FAMSA_STAGED}/src/lcs/lcsbp_classic.cpp"
)

set(FAMSA_SIMD_DEFS "")
set(FAMSA_SIMD_SOURCES "")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    check_cxx_compiler_flag("-mavx" HAVE_FLAG_AVX)
    check_cxx_compiler_flag("-mavx2" HAVE_FLAG_AVX2)
    check_cxx_compiler_flag("-mavx512f -mavx512dq" HAVE_FLAG_AVX512)
    check_cxx_compiler_flag("-mpopcnt" HAVE_FLAG_POPCNT)
    check_cxx_compiler_flag("-mxsave" HAVE_FLAG_XSAVE)

    list(APPEND FAMSA_SIMD_DEFS ARCH_X64)

    if(HAVE_FLAG_AVX)
        list(APPEND FAMSA_SIMD_SOURCES
            "${FAMSA_STAGED}/src/simd/lcsbp_avx_intr.cpp"
            "${FAMSA_STAGED}/src/simd/utils_avx.cpp"
        )
        set_source_files_properties(
            "${FAMSA_STAGED}/src/simd/lcsbp_avx_intr.cpp"
            "${FAMSA_STAGED}/src/simd/utils_avx.cpp"
            PROPERTIES COMPILE_OPTIONS "-mavx;-mpopcnt"
        )
    endif()

    if(HAVE_FLAG_AVX2)
        list(APPEND FAMSA_SIMD_SOURCES
            "${FAMSA_STAGED}/src/simd/lcsbp_avx2_intr.cpp"
            "${FAMSA_STAGED}/src/simd/utils_avx2.cpp"
        )
        set_source_files_properties(
            "${FAMSA_STAGED}/src/simd/lcsbp_avx2_intr.cpp"
            "${FAMSA_STAGED}/src/simd/utils_avx2.cpp"
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mpopcnt"
        )
    endif()

    if(HAVE_FLAG_AVX512)
        list(APPEND FAMSA_SIMD_SOURCES
            "${FAMSA_STAGED}/src/simd/lcsbp_avx512_intr.cpp"
        )
        set_source_files_properties(
            "${FAMSA_STAGED}/src/simd/lcsbp_avx512_intr.cpp"
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mpopcnt"
        )
        list(APPEND FAMSA_SIMD_DEFS SIMD_AVX512)
        if(HAVE_FLAG_XSAVE)
            set_source_files_properties(
                "${FAMSA_STAGED}/src/core/params.cpp"
                PROPERTIES COMPILE_OPTIONS "-mxsave"
            )
        endif()
    elseif(HAVE_FLAG_AVX2)
        list(APPEND FAMSA_SIMD_DEFS SIMD_AVX2)
    elseif(HAVE_FLAG_AVX)
        list(APPEND FAMSA_SIMD_DEFS SIMD_AVX)
    else()
        list(APPEND FAMSA_SIMD_DEFS SIMD_SSE2)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    list(APPEND FAMSA_SIMD_DEFS ARCH_ARM SIMD_NEON)
    list(APPEND FAMSA_SIMD_SOURCES
        "${FAMSA_STAGED}/src/simd/lcsbp_neon_intr.cpp"
        "${FAMSA_STAGED}/src/simd/utils_neon.cpp"
    )
endif()

add_library(famsa_engine STATIC ${FAMSA_CORE_SOURCES} ${FAMSA_SIMD_SOURCES})
target_include_directories(famsa_engine SYSTEM PUBLIC
    "${FAMSA_STAGED}/src"
    "${FAMSA_STAGED}/libs"
)
target_compile_definitions(famsa_engine PUBLIC ${FAMSA_SIMD_DEFS})
target_compile_options(famsa_engine PRIVATE -O3 -DNDEBUG -Wno-unused-result -Wno-sign-compare)
if(HAVE_UNROLL_LOOPS)
    target_compile_options(famsa_engine PRIVATE -funroll-loops)
endif()
target_link_libraries(famsa_engine PUBLIC Threads::Threads)

add_executable(famsad src/famsad.cpp)
target_compile_options(famsad PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(famsad PRIVATE famsa_engine Threads::Threads)

set_target_properties(famsad PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../bin"
)
