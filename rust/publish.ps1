param(
    [string]$MingwPath = "",
    [string]$Configuration = "release"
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
    throw "Không tìm thấy MinGW-w64. Truyền -MingwPath hoặc thêm vào PATH."
}

if ($MingwPath -match " ") {
    throw "MinGW đang nằm ở đường dẫn có dấu cách: $MingwPath. WinLibs gcc sẽ lỗi linker. Hãy dùng D:\mingw64\bin hoặc D:\Apps\removeBg\tools\mingw64\bin."
}

$env:Path = "$MingwPath;$env:USERPROFILE\.cargo\bin;$env:Path"
foreach ($name in @("reMoveBG", "tach-nen-egui")) {
    Get-Process -Name $name -ErrorAction SilentlyContinue | Stop-Process -Force
}
Start-Sleep -Milliseconds 300
Push-Location $root
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build thất bại."
    }
} finally {
    Pop-Location
}

$targetDir = Join-Path $root "target\x86_64-pc-windows-gnu\release"
$output = Join-Path $root "publish"
New-Item -ItemType Directory -Force -Path $output | Out-Null

Copy-Item (Join-Path $targetDir "reMoveBG.exe") $output -Force

$legacyExe = Join-Path $output "tach-nen-egui.exe"
if (Test-Path $legacyExe) {
    Remove-Item $legacyExe -Force
}

$onnx = Join-Path $root "onnxruntime.dll"
if (-not (Test-Path $onnx)) {
    $onnx = Join-Path $root "..\publish\onnxruntime.dll"
}
if (Test-Path $onnx) {
    Copy-Item $onnx $output -Force
} else {
    Write-Host "CẢNH BÁO: không thấy onnxruntime.dll — cần chép thủ công." -ForegroundColor Yellow
}

foreach ($dll in @("libgcc_s_seh-1.dll", "libwinpthread-1.dll")) {
    $path = Join-Path $MingwPath $dll
    if (Test-Path $path) {
        Copy-Item $path $output -Force
    }
}

Copy-Item (Join-Path $root "README.md") $output -Force
$readmeOut = Join-Path $output "README.md"
$readmeText = Get-Content $readmeOut -Raw -Encoding UTF8
if ($readmeText) {
    $readmeText = $readmeText.Replace("../docs/", "docs/").Replace("../THIRD-PARTY-NOTICES.md", "THIRD-PARTY-NOTICES.md")
    Set-Content -Path $readmeOut -Value $readmeText -Encoding UTF8
}
$docsOut = Join-Path $output "docs"
$docsSrc = Join-Path $root "..\docs"
if (Test-Path $docsSrc) {
    New-Item -ItemType Directory -Force -Path $docsOut | Out-Null
    Copy-Item (Join-Path $docsSrc "*") $docsOut -Recurse -Force
}
Copy-Item (Join-Path $root "..\THIRD-PARTY-NOTICES.md") $output -Force

$bannerJson = Join-Path $root "banner.json"
if (Test-Path $bannerJson) {
    Copy-Item $bannerJson $output -Force
}
$bannerImage = Join-Path $root "assets\banner.png"
if (Test-Path $bannerImage) {
    $assetsOut = Join-Path $output "assets"
    New-Item -ItemType Directory -Force -Path $assetsOut | Out-Null
    Copy-Item $bannerImage $assetsOut -Force
}

$vcRedist = Join-Path $root "vendor\vc_redist.x64.exe"
if (Test-Path $vcRedist) {
    Copy-Item $vcRedist $output -Force
} else {
    Write-Host "CANH BAO: khong thay vendor\vc_redist.x64.exe - bo qua VC++ Runtime installer." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Đã xuất bản Rust vào: $output" -ForegroundColor Green
Write-Host "Chạy: $output\reMoveBG.exe"
Write-Host "Mô hình dùng chung: %LOCALAPPDATA%\RemoveBg\models" -ForegroundColor Yellow
