param(
    [switch]$Clean,
    [string]$MingwPath = ""
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

if (-not $MingwPath) {
    $candidates = @(
        (Join-Path $root "..\tools\mingw64\bin"),
        "D:\mingw64\bin",
        "C:\mingw64\bin",
        "D:\msys64\mingw64\bin",
        "C:\msys64\mingw64\bin"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path (Join-Path $candidate "x86_64-w64-mingw32-gcc.exe")) {
            $MingwPath = $candidate
            break
        }
    }
    if (-not $MingwPath) {
        $gcc = Get-Command x86_64-w64-mingw32-gcc -ErrorAction SilentlyContinue
        if ($gcc) {
            $MingwPath = Split-Path $gcc.Source
        }
    }
}

if (-not $MingwPath -or -not (Test-Path (Join-Path $MingwPath "x86_64-w64-mingw32-gcc.exe"))) {
    throw "MinGW-w64 not found. Pass -MingwPath or add it to PATH."
}

if ($MingwPath -match " ") {
    throw "MinGW path contains spaces: $MingwPath. WinLibs gcc fails to link from such paths. Copy mingw64 to D:\mingw64 (or D:\Apps\removeBg\tools\mingw64) and use that path."
}

$env:Path = "$MingwPath;$env:USERPROFILE\.cargo\bin;$env:Path"
$log = Join-Path $root "build.log"
if (Test-Path $log) {
    Remove-Item $log -Force
}

foreach ($name in @("reMoveBG", "tach-nen-egui")) {
    Get-Process -Name $name -ErrorAction SilentlyContinue | Stop-Process -Force
}
Start-Sleep -Milliseconds 300

Push-Location $root
try {
    if ($Clean) {
        cmd.exe /d /c "cargo clean 2>&1" | Tee-Object -FilePath $log
        if ($LASTEXITCODE -ne 0) {
            exit 1
        }
    }
    cmd.exe /d /c "cargo build --release 2>&1" | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "BUILD FAILED. Last log lines:" -ForegroundColor Red
        Get-Content $log -Tail 50
        Write-Host ""
        Write-Host "Full log: $log" -ForegroundColor Yellow
        exit 1
    }
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "BUILD OK" -ForegroundColor Green
Write-Host "Run: $root\target\x86_64-pc-windows-gnu\release\reMoveBG.exe"
