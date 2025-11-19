#pragma once
#include <cstddef>

namespace swiftware::hpp {

// 固定首批可调字段（先给出安全默认值）
struct ScheduleParams {
  // 外层块（cache 友好）
  int MB = 128;   // block size along M
  int NB = 128;   // block size along N
  int KB = 64;    // block size along K

  // 微内核（寄存器块）
  int MR = 4;     // rows handled by micro-kernel
  int NR = 8;     // cols handled by micro-kernel

  // 循环/向量化
  int  UNROLL_K   = 4;
  int  VEC_WIDTH  = 8;    // AVX2: 8 x float
  bool USE_AVX2   = true; // 允许日后切到标量

  // 并行
  int  NUM_THREADS   = 0;     // 0=使用 omp_get_max_threads()
  bool OMP_COLLAPSE_IJ = true;

  // 访存/对齐
  bool PACK_B        = true;  // 是否打包B的panel
  int  ALIGN_BYTES   = 64;
  int  PREFETCH_DIST = 2;

  // 安全尾处理
  bool HANDLE_TAILS  = true;
};

} // namespace swftware::hpp
