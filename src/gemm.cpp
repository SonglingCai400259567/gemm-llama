// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

/*#include "gemm.h"
#include <iostream>

#ifdef __AVX2__
#include <immintrin.h>
#endif


#ifdef USE_MKL
#include <mkl.h>
#endif

namespace swiftware::hpp {

  void gemm(int m, int n, int k, const float *A, const float *B, float *C, ScheduleParams Sp) {
    // Simple baseline GEMM: C = A*B + C
    // Since C may have initial values, we accumulate into C
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        float sum = 0.0f;
        for (int p = 0; p < k; ++p) {
          sum += A[i * k + p] * B[p * n + j];
        }
        C[i * n + j] += sum;
      }
    }
  }

#ifdef USE_MKL
  void gemmMKL(int m, int n, int k, const float *A, const float *B, float *C, ScheduleParams Sp) {
        // MKL GEMM: C = alpha*A*B + beta*C
        // Since C may have initial values, we use beta=1.0 to accumulate
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    m, n, k,
                    1.0f,        // alpha
                    A, k,        // A is m x k
                    B, n,        // B is k x n
                    1.0f,        // beta (accumulate into C)
                    C, n);       // C is m x n
    }
#endif

//TODO: add necessary source for your AI-generated code
}*/

#include "gemm.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef __AVX2__
  #include <immintrin.h>
#endif

#ifdef _OPENMP
  #include <omp.h>
#endif

namespace swiftware::hpp {

// ---------- 内部工具 ----------

namespace {

// 将 B 的 (kb x nb) 面板打包为“行优先（row-major）”布局：
// 第 p 行（长度 nb）在打包后内存中连续，便于 B[p*ldb + jj] 连续访存；打包后的 ldb=nb。
static void pack_panel_B(const float* B, int ldb_src, int kb, int nb,
                         float* Bp, int /*align_bytes*/) {
  for (int p = 0; p < kb; ++p) {
    const float* src = B + p * ldb_src;  // 源矩阵第 p 行起点（行主）
    float*       dst = Bp + p * nb;      // 打包后第 p 行起点（行主）
    std::memcpy(dst, src, sizeof(float) * nb);
  }
}

// 标量微内核：C[im x jn] += A[im x K] * B[K x jn]
// A 行长 lda=k，B 行长 ldb，C 行长 ldc
static inline void micro_kernel_scalar(int im, int jn, int K,
                                       const float* A, int lda,
                                       const float* B, int ldb,
                                       float* C, int ldc,
                                       int unroll_k)
{
  for (int ii = 0; ii < im; ++ii) {
    for (int jj = 0; jj < jn; ++jj) {
      float sum = 0.f;
      int p = 0;
      const int step = std::max(1, unroll_k);

      for (; p + step - 1 < K; p += step) {
        float tmp = 0.f;
        for (int t = 0; t < step; ++t) {
          tmp += A[ii*lda + (p+t)] * B[(p+t)*ldb + jj];
        }
        sum += tmp;
      }
      for (; p < K; ++p) {
        sum += A[ii*lda + p] * B[p*ldb + jj];
      }
      C[ii*ldc + jj] += sum;
    }
  }
}

#ifdef __AVX2__
// AVX2 微内核：固定 MR=4, NR=8（与默认 Sp 匹配）
// A 行长 lda=k，B 行长 ldb（打包后为 nb），C 行长 ldc=n
static inline void micro_kernel_avx2_m4n8(int K,
                                          const float* A, int lda,
                                          const float* B, int ldb,
                                          float* C, int ldc,
                                          int unroll_k)
{
  __m256 c0 = _mm256_setzero_ps();
  __m256 c1 = _mm256_setzero_ps();
  __m256 c2 = _mm256_setzero_ps();
  __m256 c3 = _mm256_setzero_ps();

  int p = 0;
  const int step = std::max(1, unroll_k);

  for (; p + step - 1 < K; p += step) {
    for (int t = 0; t < step; ++t) {
      __m256 b = _mm256_loadu_ps(B + (p+t)*ldb); // 同一行上连续 8 个元素
      __m256 a0 = _mm256_broadcast_ss(A + 0*lda + (p+t));
      __m256 a1 = _mm256_broadcast_ss(A + 1*lda + (p+t));
      __m256 a2 = _mm256_broadcast_ss(A + 2*lda + (p+t));
      __m256 a3 = _mm256_broadcast_ss(A + 3*lda + (p+t));
      c0 = _mm256_fmadd_ps(a0, b, c0);
      c1 = _mm256_fmadd_ps(a1, b, c1);
      c2 = _mm256_fmadd_ps(a2, b, c2);
      c3 = _mm256_fmadd_ps(a3, b, c3);
    }
  }
  for (; p < K; ++p) {
    __m256 b = _mm256_loadu_ps(B + p*ldb);
    __m256 a0 = _mm256_broadcast_ss(A + 0*lda + p);
    __m256 a1 = _mm256_broadcast_ss(A + 1*lda + p);
    __m256 a2 = _mm256_broadcast_ss(A + 2*lda + p);
    __m256 a3 = _mm256_broadcast_ss(A + 3*lda + p);
    c0 = _mm256_fmadd_ps(a0, b, c0);
    c1 = _mm256_fmadd_ps(a1, b, c1);
    c2 = _mm256_fmadd_ps(a2, b, c2);
    c3 = _mm256_fmadd_ps(a3, b, c3);
  }

  _mm256_storeu_ps(C + 0*ldc, _mm256_add_ps(_mm256_loadu_ps(C + 0*ldc), c0));
  _mm256_storeu_ps(C + 1*ldc, _mm256_add_ps(_mm256_loadu_ps(C + 1*ldc), c1));
  _mm256_storeu_ps(C + 2*ldc, _mm256_add_ps(_mm256_loadu_ps(C + 2*ldc), c2));
  _mm256_storeu_ps(C + 3*ldc, _mm256_add_ps(_mm256_loadu_ps(C + 3*ldc), c3));
}
#endif // __AVX2__

} // anonymous namespace

// ---------- 对外 GEMM（块→微内核） ----------

void gemm(int m, int n, int k,
          const float *A, const float *B, float *C,
          ScheduleParams sp)
{
  // 基本参数安全钳制，避免 0/负值导致 UB
  auto clamp1 = [](int& x){ if (x <= 0) x = 1; };
  clamp1(sp.MB); clamp1(sp.NB); clamp1(sp.KB);
  clamp1(sp.MR); clamp1(sp.NR);
  clamp1(sp.UNROLL_K); clamp1(sp.VEC_WIDTH);
  if (sp.NUM_THREADS < 0) sp.NUM_THREADS = 0;

  // 并行度
  int T = sp.NUM_THREADS;
#ifdef _OPENMP
  if (T <= 0) T = omp_get_max_threads();
#else
  if (T <= 0) T = 1;
#endif

  // 外层分块：MB×NB×KB
#ifdef _OPENMP
  if (sp.OMP_COLLAPSE_IJ) {
    #pragma omp parallel for collapse(2) num_threads(T) schedule(static)
    for (int i0 = 0; i0 < m; i0 += sp.MB)
      for (int j0 = 0; j0 < n; j0 += sp.NB) {

        // 线程私有打包缓冲（最大一个 KB×NB 面板）
        std::vector<float> packB;
        if (sp.PACK_B) packB.resize(size_t(sp.KB) * size_t(sp.NB));

        const int iMax = std::min(i0 + sp.MB, m);
        const int jMax = std::min(j0 + sp.NB, n);

        for (int p0 = 0; p0 < k; p0 += sp.KB) {
          const int pMax = std::min(p0 + sp.KB, k);
          const int kb   = pMax - p0;

          const float* Bblk = B + size_t(p0) * n + j0;

          // 打包 B 面板（kb x nb），行优先；nb = jMax - j0
          const float* Bpanel = Bblk;
          if (sp.PACK_B) {
            pack_panel_B(Bblk, n, kb, (jMax - j0), packB.data(), sp.ALIGN_BYTES);
            Bpanel = packB.data(); // 行长 = nb = (jMax - j0)
          }

          // 内层微块：MR×NR
          for (int i = i0; i < iMax; i += sp.MR) {
            const int im = std::min(sp.MR, iMax - i);
            const float* Ap = A + size_t(i) * k + p0;
            float*       Cp = C + size_t(i) * n + j0;

            for (int j = j0; j < jMax; j += sp.NR) {
              const int jn = std::min(sp.NR, jMax - j);

              const float* Bp;
              int ldb;
              if (sp.PACK_B) {
                // 行优先面板：行长 ldb = 面板总宽 nb = (jMax - j0)
                // 子块列偏移 (j - j0)
                Bp  = Bpanel + (j - j0);
                ldb = (jMax - j0);
              } else {
                // 未打包：原矩阵行主，ldb = n
                Bp  = B + size_t(p0) * n + j;
                ldb = n;
              }

#ifdef __AVX2__
              if (sp.USE_AVX2 && im == 4 && jn == 8) {
                micro_kernel_avx2_m4n8(kb, Ap, k, Bp, ldb, Cp, n, sp.UNROLL_K);
              } else
#endif
              {
                micro_kernel_scalar(im, jn, kb, Ap, k, Bp, ldb, Cp, n, sp.UNROLL_K);
              }

              // 前进到下一 NR 列
              Cp += sp.NR;
            } // j
          }   // i
        }     // p0
      }       // i0, j0
  } else
#endif
  {
    // 非并行路径（也保持 packB 局部私有）
    for (int i0 = 0; i0 < m; i0 += sp.MB)
      for (int j0 = 0; j0 < n; j0 += sp.NB) {

        std::vector<float> packB;
        if (sp.PACK_B) packB.resize(size_t(sp.KB) * size_t(sp.NB));

        const int iMax = std::min(i0 + sp.MB, m);
        const int jMax = std::min(j0 + sp.NB, n);

        for (int p0 = 0; p0 < k; p0 += sp.KB) {
          const int pMax = std::min(p0 + sp.KB, k);
          const int kb   = pMax - p0;

          const float* Bblk = B + size_t(p0) * n + j0;

          const float* Bpanel = Bblk;
          if (sp.PACK_B) {
            pack_panel_B(Bblk, n, kb, (jMax - j0), packB.data(), sp.ALIGN_BYTES);
            Bpanel = packB.data();
          }

          for (int i = i0; i < iMax; i += sp.MR) {
            const int im = std::min(sp.MR, iMax - i);
            const float* Ap = A + size_t(i) * k + p0;
            float*       Cp = C + size_t(i) * n + j0;

            for (int j = j0; j < jMax; j += sp.NR) {
              const int jn = std::min(sp.NR, jMax - j);

              const float* Bp;
              int ldb;
              if (sp.PACK_B) {
                Bp  = Bpanel + (j - j0);
                ldb = (jMax - j0);
              } else {
                Bp  = B + size_t(p0) * n + j;
                ldb = n;
              }

#ifdef __AVX2__
              if (sp.USE_AVX2 && im == 4 && jn == 8) {
                micro_kernel_avx2_m4n8(kb, Ap, k, Bp, ldb, Cp, n, sp.UNROLL_K);
              } else
#endif
              {
                micro_kernel_scalar(im, jn, kb, Ap, k, Bp, ldb, Cp, n, sp.UNROLL_K);
              }

              Cp += sp.NR;
            } // j
          }   // i
        }     // p0
      }       // i0, j0
  }
}

#ifdef USE_MKL
void gemmMKL(int m, int n, int k,
             const float *A, const float *B, float *C,
             ScheduleParams /*Sp*/) {
  // 这里保持累加：C = A*B + C
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
              m, n, k,
              1.0f, A, k,
              B, n,
              1.0f, C, n);
}
#endif

} // namespace swiftware::hpp
