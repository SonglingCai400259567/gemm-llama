CMAKE_MINIMUM_REQUIRED(VERSION 3.28)

list(APPEND CMAKE_MODULE_PATH
        ${CMAKE_CURRENT_LIST_DIR}/cmake
        "${CMAKE_CURRENT_LIST_DIR}/cmake/third_party"
        )
include(DownloadProject)

get_directory_property(HAS_PARENT PARENT_DIRECTORY)


project(project C CXX)

set(CMAKE_MODULE_PATH "${CMAKE_MODULE_PATH};${CMAKE_CURRENT_SOURCE_DIR}/cmake")

## Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# fetch google benchmark
option(PROFILING_ENABLED "Enables Modules for Profiling, needs LIBFPM4" OFF)
option(OPENMP "Enables OpenMP" OFF)

# Find OpenMP
if(OPENMP)
    find_package(OpenMP REQUIRED)
endif()

# Find Intel MKL
option(USE_MKL "Use Intel MKL for reference implementations" OFF)
if(USE_MKL)
    find_package(MKL CONFIG REQUIRED)
    message(STATUS "MKL found: ${MKL_ROOT}")
endif()

#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -mavx")
include(FetchContent)


FetchContent_Declare(
        googlebenchmark
        GIT_REPOSITORY https://github.com/google/benchmark.git
        GIT_TAG v1.9.4
)
# enable BENCHMARK_DOWNLOAD_DEPENDENCIES
set(BENCHMARK_DOWNLOAD_DEPENDENCIES ON)
if (PROFILING_ENABLED)
    # enable PFM
    set(BENCHMARK_ENABLE_LIBPFM ON)
endif()

FetchContent_MakeAvailable(googlebenchmark)

# enable google test
set(BENCHMARK_ENABLE_TESTS ON)
set(BENCHMARK_ENABLE_GTEST_TESTS ON)


# Add FFTW
#find_package(FFTW REQUIRED)
#if(FFTW_FOUND)
#    message(STATUS "FFTW found: ${FFTW_VERSION}")
#else()
#    FetchContent_Declare(
#            fftw3
#            GIT_REPOSITORY https://github.com/FFTW/fftw3.git
#            GIT_TAG 7947c101a5b724fe8b9784218388b46d7e247132
#    )
#    FetchContent_MakeAvailable(fftw3)
#endif()



include_directories(
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(gemm_bench
        src/utils.cpp
        src/gemm.cpp
        gemm_bench.cpp
)
if (COMPILER_SUPPORTS_MAVX2)
    target_compile_options(gemm_bench PRIVATE -mavx2)
endif()
if (COMPILER_SUPPORTS_MFMA)
    target_compile_options(gemm_bench PRIVATE -mfma)
endif()

target_include_directories(gemm_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
# 启用优化与指令集
if (MSVC)
  target_compile_options(gemm_bench PRIVATE /O2 /arch:AVX2 /fp:fast)
else()
  # GCC/Clang 的等价项（以防在 Linux 上复用）
  target_compile_options(gemm_bench PRIVATE -O3 -march=native -ffast-math)
endif()

# 启用 OpenMP
find_package(OpenMP)

if (OpenMP_CXX_FOUND)
  target_link_libraries(gemm_bench PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(gemm_bench PRIVATE _OPENMP)
  # MSVC 2022 需要 experimental 标志
  if (MSVC)
    target_compile_options(gemm_bench PRIVATE /openmp:experimental)
  endif()
endif()

target_link_libraries(gemm_bench PRIVATE
        benchmark::benchmark
)

add_executable(cholesky_bench
        src/utils.cpp
        src/cholesky.cpp
        cholesky_bench.cpp
)
if (COMPILER_SUPPORTS_MAVX2)
    target_compile_options(cholesky_bench PRIVATE -mavx2)
endif()
if (COMPILER_SUPPORTS_MFMA)
    target_compile_options(cholesky_bench PRIVATE -mfma)
endif()
target_link_libraries(cholesky_bench PRIVATE
        benchmark::benchmark
)

add_executable(fft_bench
        src/utils.cpp
        src/fft.cpp
        fft_bench.cpp
)
if (COMPILER_SUPPORTS_MAVX2)
    target_compile_options(fft_bench PRIVATE -mavx2)
endif()
if (COMPILER_SUPPORTS_MFMA)
    target_compile_options(fft_bench PRIVATE -mfma)
endif()
target_link_libraries(fft_bench PRIVATE
        benchmark::benchmark)

add_executable(gemm_bench_json
    src/utils.cpp
    src/gemm.cpp
    gemm_bench_json.cpp
)
target_include_directories(gemm_bench_json PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(gemm_bench_json PRIVATE benchmark::benchmark)
if (OpenMP_CXX_FOUND)
  target_link_libraries(gemm_bench_json PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(gemm_bench_json PRIVATE _OPENMP)
endif()
if (USE_MKL)
  target_link_libraries(gemm_bench_json PRIVATE MKL::MKL)
  target_compile_definitions(gemm_bench_json PRIVATE USE_MKL)
endif()

if(USE_MKL)
    target_link_libraries(gemm_bench MKL::MKL)
    target_compile_definitions(gemm_bench PRIVATE USE_MKL)
    target_link_libraries(cholesky_bench MKL::MKL)
    target_compile_definitions(cholesky_bench PRIVATE USE_MKL)
    target_link_libraries(fft_bench MKL::MKL)
    target_compile_definitions(fft_bench PRIVATE USE_MKL)
endif(USE_MKL)

add_subdirectory(test)


