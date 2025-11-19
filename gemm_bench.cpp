// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

#include "benchmark/benchmark.h"
#include "utils.h"
#include "gemm.h"
#include <iostream>
#include <random>
#include "utils_schedule.h"

static void BM_GEMM(benchmark::State &state) {
  int m = state.range(0);
  int n = state.range(1);
  int k = state.range(2);
  int t1 = state.range(3);
  int t2 = state.range(4);
  auto *A = new swiftware::hpp::DenseMatrix(m, k);
  auto *B = new swiftware::hpp::DenseMatrix(k, n);
  auto *C = new swiftware::hpp::DenseMatrix(m, n);

  std::mt19937_64 rng(std::random_device{}());
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  for (int i = 0; i < m * k; ++i) {
    A->data[i] = dist(rng);
  }
  for (int i = 0; i < k * n; ++i) {
    B->data[i] = dist(rng);
  }
std::cerr << "[DBG] enter BM_GEMM\n";
swiftware::hpp::ScheduleParams sp;
if (!swiftware::hpp::LoadScheduleFromJSON(sp, "gen/gemm/variant_001.json")) {
    std::cerr << "[INFO] Using default schedule.\n";
}
// 关键：确认能进入 for 迭代
std::cerr << "[DBG] enter for liter\n";
int iter_cnt = 0;
for (auto _ : state) {
    ++iter_cnt;
    std::fill(C->data.begin(), C->data.end(), 0.f);
    swiftware::hpp::gemm(m, n, k, A->data.data(), B->data.data(), C->data.data(), sp);
}
std::cerr << "[DBG] exit BM_GEMM, iters=" << iter_cnt << "\n";
  delete A;
  delete B;
  delete C;

}

#if defined(USE_MKL)
static void BM_GEMM_MKL(benchmark::State &state) {
  int m = state.range(0);
  int n = state.range(1);
  int k = state.range(2);
  int t1 = state.range(3);
  int t2 = state.range(4);
  auto *A = new swiftware::hpp::DenseMatrix(m, k);
  auto *B = new swiftware::hpp::DenseMatrix(k, n);
  auto *C = new swiftware::hpp::DenseMatrix(m, n);

  std::mt19937_64 rng(std::random_device{}());
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  for (int i = 0; i < m * k; ++i) {
    A->data[i] = dist(rng);
  }
  for (int i = 0; i < k * n; ++i) {
    B->data[i] = dist(rng);
  }

  for (auto _: state) {
    swiftware::hpp::gemmMKL(m, n, k, A->data.data(), B->data.data(), C->data.data(),
                            swiftware::hpp::ScheduleParams(t1, t2));
  }
  delete A;
  delete B;
  delete C;

}
#endif



// For baseline and simd where tile sizes are not used
BENCHMARK(BM_GEMM)
->Args({1024, 1024, 1024, -1, -1})
->Args({2048, 2048, 2048, -1, -1})
->Unit(benchmark::kMicrosecond)
//->Iterations(1)
->Repetitions(10);

#if defined(USE_MKL)
BENCHMARK(BM_GEMM_MKL)
->Args({1024, 1024, 1024, -1, -1})
->Args({2048, 2048, 2048, -1, -1})
->Unit(benchmark::kMicrosecond)
->Iterations(1)
->Repetitions(10);
#endif



BENCHMARK_MAIN();
