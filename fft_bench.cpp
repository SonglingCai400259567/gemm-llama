//
// Created by Kazem on 2025-11-03.
//

#include "fft.h"
#include <cmath>
#include "benchmark/benchmark.h"
#include <vector>

static void BM_FFT(benchmark::State &state) {
  int n = state.range(0);
  std::vector<swiftware::hpp::cd> data(n);
  for (int i = 0; i < n; ++i) {
    data[i] = swiftware::hpp::cd(i, 0); // Initialize with real values
  }

  for (auto _: state) {
    auto result = swiftware::hpp::fft(data);
    benchmark::DoNotOptimize(result);
  }

}

#if defined(USE_MKL)
static void BM_FFT_MKL(benchmark::State &state) {
  int n = state.range(0);
  std::vector<swiftware::hpp::cd> data(n);
  for (int i = 0; i < n; ++i) {
    data[i] = swiftware::hpp::cd(i, 0); // Initialize with real values
  }

  MKL_LONG N = 8; // Length of the 1D transform
    DFTI_DESCRIPTOR_HANDLE descriptor = NULL;
    MKL_LONG status;

    // Allocate input and output vectors
    std::vector<MKL_Complex16> input(N);
    std::vector<MKL_Complex16> output(N);

    // Initialize input data (e.g., a simple impulse)
    input[0] = {1.0, 0.0};
    for (MKL_LONG i = 1; i < N; ++i) {
        input[i] = {0.0, 0.0};
    }

    std::cout << "Original Signal:\n";
    print_complex(input);

    // 2. Create the Descriptor
    // DFTI_DOUBLE: Double precision
    // DFTI_COMPLEX: Complex data domain (C2C transform)
    // 1: One-dimensional transform
    // N: Length of the transform
    status = DftiCreateDescriptor(&descriptor, DFTI_DOUBLE, DFTI_COMPLEX, 1, N);
    if (status != DFTI_NO_ERROR) {
        std::cerr << "Error in DftiCreateDescriptor\n";
        return 1;
    }

    // Set Placement to Out-Of-Place (optional, but recommended for clarity)
    // DFTI_NOT_INPLACE: Output is written to a separate array (output)
    DftiSetValue(descriptor, DFTI_PLACEMENT, DFTI_NOT_INPLACE);

    // 3. Commit the Descriptor
    // This phase is where MKL determines and optimizes the best algorithm for the given parameters.
    status = DftiCommitDescriptor(descriptor);
    if (status != DFTI_NO_ERROR) {
        std::cerr << "Error in DftiCommitDescriptor\n";
        return 1;
    }

    // 4. Compute the Forward Transform (FFT)
    // The arguments are: descriptor, input array, output array
    status = DftiComputeForward(descriptor, input.data(), output.data());
    if (status != DFTI_NO_ERROR) {
        std::cerr << "Error in DftiComputeForward\n";
        return 1;
    }

    std::cout << "\nFFT Result (Forward Transform):\n";
    print_complex(output);

    // 5. Compute the Backward Transform (IFFT)
    // The IFFT uses the output of the forward transform as its input
    std::vector<MKL_Complex16> inverse_output(N);
    status = DftiComputeBackward(descriptor, output.data(), inverse_output.data());
    if (status != DFTI_NO_ERROR) {
        std::cerr << "Error in DftiComputeBackward\n";
        return 1;
    }

    // Note: The inverse transform result is scaled by N (the size of the transform).
    // The DftiComputeBackward function applies the default scale factor.

    std::cout << "\nIFFT Result (Backward Transform, scaled by N=8):\n";
    print_complex(inverse_output);

      for (auto _: state) {
    status = DftiComputeForward(descriptor, input.data(), output.data());
  }

    // 6. Free the Descriptor
    DftiFreeDescriptor(&descriptor);

}
#endif

#define MAXSIZE 1048576
BENCHMARK(BM_FFT)->ArgsProduct({benchmark::CreateRange(1024, MAXSIZE, /*multi=*/2)})
    ->Unit(benchmark::kMicrosecond)->Iterations(1)->Repetitions(10);

#if defined(USE_MKL)
BENCHMARK(BM_FFT_MKL)->ArgsProduct({benchmark::CreateRange(1024, MAXSIZE, /*multi=*/2)})
    ->Unit(benchmark::kMicrosecond)->Iterations(1)->Repetitions(10);
#endif


BENCHMARK_MAIN();