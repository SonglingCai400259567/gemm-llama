// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.


#include <cmath>
#include "cholesky.h"
namespace swiftware::hpp{

  void cholesky_decomposition(double *A, int n) {
    for (int k = 0; k < n; k++) {
      A[k * n + k] = std::sqrt(A[k * n + k]);
      for (int i = k + 1; i < n; i++) {
        A[i * n + k] /= A[k * n + k];
      }
      for (int j = k + 1; j < n; j++) {
        for (int i = j; i < n; i++) {
          A[i * n + j] -= A[i * n + k] * A[j * n + k];
        }
      }
    }
  }

#ifdef USE_MKL
  int cholesky_decomposition_mkl(double *A, int n) {
    // call chol from mkl
    auto info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', n, A, n);
    return info;
  }
#endif

//TODO: add necessary source for your AI-generated code
}
