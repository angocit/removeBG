param(
    [ValidateSet("u2netp", "u2net", "isnet", "realesr", "all")]
    [string]$Model = "all"
)

# Tải sẵn mô hình để chép sang máy chạy offline (không cần Internet ở máy đích).
$ErrorActionPreference = "Stop"
$rembg = "https://github.com/danielgatis/rembg/releases/download/v0.0.0"
$destination = Join-Path $env:LOCALAPPDATA "RemoveBg\models\builtin"
New-Item -ItemType Directory -Force -Path $destination | Out-Null

$models = @(
    @{ Id = "u2netp"; File = "u2netp.onnx"; Md5 = "8e83ca70e441ab06c318d82300c84806"; Url = "$rembg/u2netp.onnx" },
    @{ Id = "u2net"; File = "u2net.onnx"; Md5 = "60024c5c889badc19c04ad937298a77b"; Url = "$rembg/u2net.onnx" },
    @{ Id = "isnet"; File = "isnet-general-use.onnx"; Md5 = "fc16ebd8b0c10d971d3513d564d01e29"; Url = "$rembg/isnet-general-use.onnx" },
    @{ Id = "realesr"; File = "realesr-general-x4v3.onnx"; Md5 = "6a42e217b2fef9d39078fa811c8427c6"; Url = "https://huggingface.co/vlad-grig/realesr-general-x4v3-onnx/resolve/main/onnx/model.onnx" }
)

$selected = if ($Model -eq "all") { $models } else { $models | Where-Object { $_.Id -eq $Model } }

foreach ($item in $selected) {
    $target = Join-Path $destination $item.File
    if (Test-Path $target) {
        Write-Host "Đã có: $($item.File)" -ForegroundColor DarkGray
        continue
    }

    Write-Host "Đang tải $($item.File) ..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $item.Url -OutFile "$target.part" -UseBasicParsing
    $actual = (Get-FileHash "$target.part" -Algorithm MD5).Hash.ToLowerInvariant()
    if ($actual -ne $item.Md5) {
        Remove-Item "$target.part" -Force
        throw "Checksum không khớp cho $($item.File)."
    }

    Move-Item "$target.part" $target -Force
    Write-Host "OK: $target" -ForegroundColor Green
}

Write-Host ""
Write-Host "Thư mục mô hình: $destination" -ForegroundColor Green
Write-Host "Để chạy offline trên máy khác, chép cả thư mục này vào cùng đường dẫn trên máy đích." -ForegroundColor Yellow
