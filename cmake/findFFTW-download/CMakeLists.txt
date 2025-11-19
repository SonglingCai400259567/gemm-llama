cmake_minimum_required(VERSION 2.8.2)

project(findFFTW-download NONE)

include(ExternalProject)

ExternalProject_Add(findFFTW_download
    GIT_REPOSITORY    "https://github.com/FFTW/fftw3.git"
    CONFIGURE_COMMAND ""
    BUILD_COMMAND     ""
    INSTALL_COMMAND   ""
    TEST_COMMAND      ""
    SOURCE_DIR        "/Users/kazem/developement/high-performance-compiler-design/cmake-build-release/findFFTW-src"
    BINARY_DIR        ""
    INSTALL_DIR       ""
)
