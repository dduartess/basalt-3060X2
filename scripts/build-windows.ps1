param(
    [string]$BuildDir = "build",
    [string]$Models = "qwen4exp",
    [int]$Jobs = 12
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vcvars = @(
    "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "$env:ProgramFiles\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "$env:ProgramFiles\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "$env:ProgramFiles\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    "$env:ProgramFiles\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $vcvars -and (Test-Path $vswhere)) {
    $found = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find "VC\Auxiliary\Build\vcvars64.bat" 2>$null
    if ($found) { $vcvars = ($found | Select-Object -First 1) }
}
if (-not $vcvars) { throw "vcvars64.bat not found. Install VS 2022 Build Tools or run from an x64 Native Tools prompt." }

$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) {
    $cmake = "C:\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    if (-not (Test-Path $cmake)) { throw "cmake not found on PATH or in Build Tools." }
}
$ninja = (Get-Command ninja -ErrorAction SilentlyContinue).Source
if (-not $ninja) {
    $ninja = "C:\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
    if (-not (Test-Path $ninja)) { throw "ninja not found on PATH or in Build Tools." }
}

$cuda = $env:CUDAToolkit_ROOT
if (-not $cuda) { $cuda = $env:CUDA_PATH }
if (-not $cuda) {
    $cuda = Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName "bin\nvcc.exe") } |
        Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $cuda) { throw "CUDA toolkit not found; set CUDAToolkit_ROOT or CUDA_PATH." }

Write-Host "vcvars : $vcvars"
Write-Host "cmake  : $cmake"
Write-Host "ninja  : $ninja"
Write-Host "cuda   : $cuda"
Write-Host "arch   : sm_86, models: $Models"

$cmd = @"
call "$vcvars"
if errorlevel 1 exit /b 1
set "CUDA_PATH=$cuda"
set "CUDAToolkit_ROOT=$cuda"
set "PATH=%CUDA_PATH%\bin;%PATH%"
"$cmake" -S . -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=$Models -DCMAKE_MAKE_PROGRAM="$ninja" -DCUDAToolkit_ROOT="$cuda"
if errorlevel 1 exit /b 1
"$cmake" --build $BuildDir -j $Jobs
"@
$tmp = Join-Path $env:TEMP "basalt-build-3060.cmd"
Set-Content -Path $tmp -Value $cmd -Encoding ASCII
cmd /c $tmp
if ($LASTEXITCODE -ne 0) { throw "build failed (exit $LASTEXITCODE)" }

Write-Host ""
Write-Host "Built: $root\bin"
Get-ChildItem (Join-Path $root "bin") -File | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } } | Format-Table -Auto
