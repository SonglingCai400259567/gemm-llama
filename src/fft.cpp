// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

#define _USE_MATH_DEFINES
#include "fft.h"
#include <cmath>
#include <vector>

using namespace std;

namespace swiftware::hpp {

// Recursive function of FFT from https://www.geeksforgeeks.org/dsa/fast-fourier-transformation-poynomial-multiplication/
  vector<cd> fft(vector<cd>& a)
  {
    int n = a.size();

    // if input contains just one element
    if (n == 1)
      return vector<cd>(1, a[0]);

    // For storing n complex nth roots of unity
    vector<cd> w(n);
    for (int i = 0; i < n; i++) {
      double alpha = -2 * M_PI * i / n;
      w[i] = cd(cos(alpha), sin(alpha));
    }

    vector<cd> A0(n / 2), A1(n / 2);
    for (int i = 0; i < n / 2; i++) {

      // even indexed coefficients
      A0[i] = a[i * 2];

      // odd indexed coefficients
      A1[i] = a[i * 2 + 1];
    }

    // Recursive call for even indexed coefficients
    vector<cd> y0 = fft(A0);

    // Recursive call for odd indexed coefficients
    vector<cd> y1 = fft(A1);

    // for storing values of y0, y1, y2, ..., yn-1.
    vector<cd> y(n);

    for (int k = 0; k < n / 2; k++) {
      y[k] = y0[k] + w[k] * y1[k];
      y[k + n / 2] = y0[k] - w[k] * y1[k];
    }
    return y;
  }

}