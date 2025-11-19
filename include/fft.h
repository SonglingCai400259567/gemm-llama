// Created by SwiftWare Lab on 2025-09-25.
// Course: CE 4SP4 - High Performance Programming
// Copyright (c) 2025 SwiftWare Lab. All rights reserved.
//
// Distribution of this code is not permitted in any form
// without express written permission from SwiftWare Lab.

#ifndef PROJECT_FFT_H
#define PROJECT_FFT_H

#include <complex>
#include <vector>

namespace swiftware::hpp {
  // For storing complex values of nth roots
// of unity we use complex<double>
  typedef std::complex<double> cd;

// Recursive function of FFT
  std::vector<cd> fft(std::vector<cd>& a);

  //TODO: add necessary includes for your AI-generated code
}
#endif //PROJECT_FFT_H
