@echo off
rem Builds the hormuz_core Python module and the C++ tests with MSVC, then runs the tests.
setlocal
set ROOT=%~dp0..
set PY=%ROOT%\.venv\Scripts\python.exe
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set PB=%ROOT%\.venv\Lib\site-packages\pybind11\share\cmake\pybind11
cmake -S "%~dp0." -B "%ROOT%\build" -G Ninja -DPython_EXECUTABLE="%PY%" -Dpybind11_DIR="%PB%" || exit /b 1
cmake --build "%ROOT%\build" || exit /b 1
"%ROOT%\build\test_core.exe"
