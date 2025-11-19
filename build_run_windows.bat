@echo off
setlocal

echo ----- Building -----

:: （可选）如果已安装 oneAPI/MKL，请取消下一行注释并改成你的实际路径
:: call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat"

:: 选择生成器（VS 2022）。若你用 Ninja/MinGW，请改成 -G "Ninja"
cmake -S . -B build -G "Visual Studio 17 2022" -DCMAKE_BUILD_TYPE=Release -DPROFILING_ENABLED=OFF -DUSE_MKL=OFF -DOPENMP=OFF
cmake --build build --config Release -- /m

echo ---- Python venv ----
python -m venv venv
call venv\Scripts\activate
pip install -r script\requirements.txt

echo ---- Running CPU ----
if not exist logs mkdir logs

:: 注意：VS 多配置生成器的输出在 build\Release\
@echo off
set TARGET=%1
if "%TARGET%"=="" set TARGET=gemm

echo Running benchmark for %TARGET% ...

if exist build\Release\%TARGET%_bench.exe (
  build\Release\%TARGET%_bench.exe --benchmark_out="logs\%TARGET%.json" --benchmark_out_format=json --benchmark_counters_tabular=true --benchmark_repetitions=10 --benchmark_min_time=3
) else (
  build\%TARGET%_bench.exe --benchmark_out="logs\%TARGET%.json" --benchmark_out_format=json
)


echo ---- Running Tests ----
build\test\Release\project_gemm_test.exe
 :: build\test\Release\project_cholesky_test.exe

echo ---- Plotting ----
if not exist plots mkdir plots
:: ⚠ 你原脚本写的是 project.json，但上面生成的是 gemm/cholesky/fft.json
:: 请按实际绘图脚本需要修改：
python script\plot.py logs\gemm.json

echo Done.
