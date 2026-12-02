@echo off
rem Rebuild the browser search core from the C++ source.
rem Requires zig on PATH; override with: set ZIG=C:\path\to\zig.exe
setlocal
cd /d "%~dp0"
if "%ZIG%"=="" set ZIG=zig
"%ZIG%" c++ -target wasm32-freestanding -O3 -fno-exceptions -fno-rtti -nostdlib -Wl,--no-entry solver.cpp -o solver.wasm
if errorlevel 1 exit /b 1
certutil -hashfile solver.wasm SHA256
