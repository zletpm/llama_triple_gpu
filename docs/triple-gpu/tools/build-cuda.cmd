@echo off
rem Builds ggml-cuda.dll (and ggml-base.dll, which it needs) for RTX 50 cards only (sm_120a). build-cuda.cmd [configure]
rem Fill in the <...> placeholders first. EXTRA_INCLUDE_DIR is only needed if your CUDA folder has no nvml.h.
call "<VCVARS64_BAT>" >nul
if errorlevel 1 exit /b 1
set "CUDA_PATH=<CUDA_TOOLKIT_DIR>"
set "PATH=%CUDA_PATH%\bin;<CMAKE_NINJA_DIR>;%PATH%"
set "CL=/bigobj"
set "INCLUDE=<EXTRA_INCLUDE_DIR>;%INCLUDE%"
if /i "%1"=="configure" (
  cmake -G Ninja -S "<LLAMA_SRC_DIR>" -B "<BUILD_DIR>" -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF "-DCMAKE_CUDA_ARCHITECTURES=120a-real" "-DCMAKE_CUDA_FLAGS=-Xcompiler /Zc:preprocessor" "-DCMAKE_CUDA_COMPILER=%CUDA_PATH:\=/%/bin/nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH:\=/%"
  if errorlevel 1 exit /b 1
)
cmake --build "<BUILD_DIR>" -j 8 --target ggml-cuda
exit /b %errorlevel%
