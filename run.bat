@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "UV_CACHE_DIR=%CD%\.venv\uv-cache"
set "HF_XET_CACHE=%CD%\checkpoints\.xet"
set "HF_HUB_DOWNLOAD_TIMEOUT=120"
set "ENV_DIR=.venv\windows"
set "PY=%ENV_DIR%\Scripts\python.exe"
if defined CUDA_PATH_V13_2 (
    set "CUDA_PATH=%CUDA_PATH_V13_2%"
    set "CUDA_HOME=%CUDA_PATH_V13_2%"
    set "PATH=%CUDA_PATH_V13_2%\bin;%CUDA_PATH_V13_2%\bin\x64;%PATH%"
)

set "PATH=%CD%\.venv\bootstrap\Scripts;%CD%\.venv\bootstrap\bin;%USERPROFILE%\.local\bin;%PATH%"
where uv.exe >nul 2>nul
if errorlevel 1 (
    echo Installing uv into the project...
    py -m pip install --target ".venv\bootstrap" uv || goto :failed
)
if not exist "%PY%" (
    echo Preparing Python 3.11.13...
    uv venv --no-project --python 3.11.13 "%ENV_DIR%" || goto :failed
)
echo Checking CUDA 13.2 dependencies...
uv pip install --python "%PY%" -r requirements-windows.txt || goto :failed
if /i not "%~1"=="--pytorch" if /i not "%~2"=="--pytorch" (
    uv pip install --python "%PY%" tensorrt-cu13==11.5.0.63
    if errorlevel 1 echo TensorRT installation failed. PyTorch attention is available.
)
"%PY%" -m sensenova_realita.local %*
if errorlevel 1 goto :failed
popd
if "%~1"=="" pause
exit /b 0

:failed
echo SenseNova-Realita failed. See the message above.
popd
if "%~1"=="" pause
exit /b 1
