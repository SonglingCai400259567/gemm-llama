

# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

# TODO: add tests for cholesky, ...

add_executable( project_gemm_test
        gemm_test.cpp
        ${CMAKE_SOURCE_DIR}/src/gemm.cpp
)
if (COMPILER_SUPPORTS_MAVX2)
    target_compile_options(project_gemm_test PRIVATE -mavx2)
endif()
if (COMPILER_SUPPORTS_MFMA)
    target_compile_options(project_gemm_test PRIVATE -mfma)
endif()
target_link_libraries( project_gemm_test
        PRIVATE
        GTest::gtest_main
)
if(OPENMP)
    target_link_libraries(project_gemm_test PRIVATE OpenMP::OpenMP_CXX)
endif()


include(GoogleTest)
gtest_discover_tests(project_gemm_test)


add_executable( project_cholesky_test
        cholesky_test.cpp
        ${CMAKE_SOURCE_DIR}/src/cholesky.cpp
)

if (COMPILER_SUPPORTS_MAVX2)
    target_compile_options(project_cholesky_test PRIVATE -mavx2)
endif()
if (COMPILER_SUPPORTS_MFMA)
    target_compile_options(project_cholesky_test PRIVATE -mfma)
endif()
target_link_libraries( project_cholesky_test
        PRIVATE
        GTest::gtest_main
)
if(OPENMP)
    target_link_libraries(project_cholesky_test PRIVATE OpenMP::OpenMP_CXX)
endif()