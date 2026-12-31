@echo off
setlocal
cd /d "%~dp0"
where cl.exe >nul 2>&1
if not errorlevel 1 goto msvc
where g++.exe >nul 2>&1
if not errorlevel 1 goto gnu
echo Use x64 Native Tools Command Prompt for Visual Studio or install 64-bit MinGW g++.
exit /b 1
:msvc
cl /nologo /O2 /MT /LD /EHsc sheetcut_core.cpp /link /OUT:sheetcut_core.dll
exit /b %errorlevel%
:gnu
g++ -O3 -shared -static -o sheetcut_core.dll sheetcut_core.cpp
exit /b %errorlevel%
