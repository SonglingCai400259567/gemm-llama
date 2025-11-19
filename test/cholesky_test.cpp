// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

#include "cholesky.h"
#include <gtest/gtest.h>
#include <cmath>

namespace swiftware::hpp {
//TODO: Add more test

// Test basic gemm
  TEST(CholeskyTest, BasicTest) {
      int n = 3;
      double A[9] = {4,12,-16, 12,37,-43, -16,-43,98};
      double L[9] = {0};

      cholesky_decomposition(A, n);

      double expectedL[9] = {2,0,0, 6,1,0, -8,5,3};

      for (int i = 0; i < 9; ++i) {
          EXPECT_NEAR(A[i], expectedL[i], 1e-5);
      }
  }


}

