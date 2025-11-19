#!/bin/bash

##################### SLURM (do not change) v  #####################
#SBATCH --export=ALL
#SBATCH --job-name="project"
#SBATCH --nodes=1
#SBATCH --output="project.%j.%N.out"
#SBATCH -t 00:45:00
##################### SLURM (do not change) ^  #####################


echo "----- Building -----"

# Source Intel MKL environment (MKL should be installed on the system)
source /opt/intel/oneapi/setvars.sh --force
export MKL_NUM_THREADS=1
export MKL_DOMAIN_ALL=1

# if mac, use brew installed fftw3
# if mac, use brew installed fftw3
#if [[ "$(uname)" == "Darwin" ]]; then
#  if ! command -v brew >/dev/null 2>&1; then
#    echo "Homebrew not found. Please install Homebrew to install fftw."
#  else
#    brew install pkg-config fftw
#  fi
#fi

cmake -S . -B $(pwd)/build -DCMAKE_BUILD_TYPE=Release  -DPROFILING_ENABLED=OFF -DUSE_MKL=ON -DOPENMP=OFF
#cmake -S . -B $(pwd)/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=${SHAREDDIR}/libpfm4/ -DPROFILING_ENABLED=ON -DUSE_MKL=ON -DOPENMP=ON -DGPU_ENABLED=ON
cmake --build $(pwd)/build -- -j8


echo "---- Running NN, Python----"
# create python virtual environment
python3 -m venv $(pwd)/venv
source $(pwd)/venv/bin/activate
pip install -r $(pwd)/script/requirements.txt

# TODO : run your AI experiments here


echo "---- Running CPU ----"

mkdir -p $(pwd)/logs
$(pwd)/build/gemm_bench --benchmark_out="$(pwd)/logs/gemm.json" --benchmark_out_format=json
$(pwd)/build/cholesky_bench --benchmark_out="$(pwd)/logs/cholesky.json" --benchmark_out_format=json
$(pwd)/build/fft_bench --benchmark_out="$(pwd)/logs/fft.json" --benchmark_out_format=json

echo "---- Running Tests ----"

$(pwd)/build/test/gemm_test
$(pwd)/build/test/cholesky_test


echo "---- Plotting ----"

mkdir -p $(pwd)/plots
python3 $(pwd)/script/plot.py $(pwd)/logs/project.json
