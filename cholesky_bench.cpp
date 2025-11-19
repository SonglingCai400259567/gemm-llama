// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.


#include "benchmark/benchmark.h"
#include <iostream>
#include "cholesky.h"
#include "utils.h"


static void BM_CHOLESKY(benchmark::State &state) {
  auto m = state.range(0);
  double *A = new double[m * m];
  // Initialize A as a positive definite matrix
  swiftware::hpp::generateSPDMatrix(A, m);

  for (auto _: state) {
    // Make a copy of A since cholesky_decomposition modifies the matrix in place
    double *A_copy = new double[m * m];
    std::copy(A, A + m * m, A_copy);
    swiftware::hpp::cholesky_decomposition(A_copy, m);
    delete[] A_copy;
  }
  delete[] A;
}

#if defined(USE_MKL)
static void BM_CHOLESKY_MKL(benchmark::State &state) {
  auto m = state.range(0);
  double *A = new double[m * m];
  // Initialize A as a positive definite matrix
  swiftware::hpp::generateSPDMatrix(A, m);
  for (auto _: state) {
    // Make a copy of A since cholesky_decomposition_mkl modifies the matrix in place
    double *A_copy = new double[m * m];
    std::copy(A, A + m * m, A_copy);
    swiftware::hpp::cholesky_decomposition_mkl(A_copy, m);
    delete[] A_copy;
  }
  delete[] A;
}
#endif


#define MAXSIZE 1024

BENCHMARK(BM_CHOLESKY)->ArgsProduct({benchmark::CreateRange(64, MAXSIZE, /*multi=*/2), {1}})
    ->Unit(benchmark::kMicrosecond)->Iterations(1)->Repetitions(10);
#if defined(USE_MKL)
BENCHMARK(BM_CHOLESKY_MKL)->ArgsProduct({benchmark::CreateRange(64, MAXSIZE, /*multi=*/2), {1}})
    ->Unit(benchmark::kMicrosecond)->Iterations(1)->Repetitions(10);
#endif



BENCHMARK_MAIN();

