@echo off
REM Build 1_sim.cpp (CPU CUDA simulator) with debug symbols for VS Code F5 debugging.
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cd /d "%~dp0"
cl /nologo /EHsc /std:c++17 /utf-8 /Zi /Od 1_sim.cpp /Fe:1_sim.exe
exit /b %errorlevel%
