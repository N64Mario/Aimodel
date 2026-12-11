# Build the AI Presenter installer (docs/PACKAGING.md).
#   powershell -File installer\build.ps1 [-Version 0.1.0] [-StageOnly]
# Needs: Inno Setup 6 (iscc.exe) unless -StageOnly; the softcam files in third_party\softcam
# (tools\build_softcam.ps1). Downloads the pinned uv.exe and checks its SHA-256.
param(
    [string]$Version = "",
    [switch]$StageOnly
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Inst = Join-Path $Root "installer"
$Stage = Join-Path $Inst "stage"
$UvVersion = "0.13.13"
$UvSha256 = $env:AIP_UV_SHA256  # optional pin; otherwise the release's own .sha256 file is used

if (-not $Version) {
    $Version = (Select-String -Path (Join-Path $Root "pyproject.toml") -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
}
Write-Host "AI Presenter $Version"

# 1. a clean copy of exactly what the installed app needs
if (Test-Path $Stage) { Remove-Item -Recurse -Force $Stage }
New-Item -ItemType Directory -Force $Stage | Out-Null
$packages = "aip", "app", "common", "engine", "cloud", "worker", "license_server", "training"
foreach ($p in $packages) {
    robocopy (Join-Path $Root $p) (Join-Path $Stage $p) /E /XD __pycache__ /XF *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "copy $p failed" }
}
New-Item -ItemType Directory -Force (Join-Path $Stage "config"), (Join-Path $Stage "docs") | Out-Null
Copy-Item (Join-Path $Root "config\default.yaml") (Join-Path $Stage "config\")
foreach ($f in "pyproject.toml", "uv.lock", "README.md", "LICENSE") {
    if (Test-Path (Join-Path $Root $f)) { Copy-Item (Join-Path $Root $f) $Stage }
}
Copy-Item (Join-Path $Root "docs\USER_GUIDE.md") (Join-Path $Stage "docs\")
foreach ($f in "launcher.pyw", "prepare.cmd", "uninstall_vcam.py") { Copy-Item (Join-Path $Inst $f) $Stage }
$cam = Join-Path $Root "third_party\softcam"
foreach ($f in "softcam.dll", "softcam_installer.exe", "LICENSE.softcam.txt") {
    if (-not (Test-Path (Join-Path $cam $f))) { throw "third_party\softcam\$f missing: run tools\build_softcam.ps1 first" }
}
New-Item -ItemType Directory -Force (Join-Path $Stage "third_party\softcam") | Out-Null
Copy-Item (Join-Path $cam "*") (Join-Path $Stage "third_party\softcam\")

# 2. uv.exe (pinned version, checksum checked)
$zipName = "uv-x86_64-pc-windows-msvc.zip"
$base = "https://github.com/astral-sh/uv/releases/download/$UvVersion"
$tmp = Join-Path $env:TEMP "aip-uv-$UvVersion"
New-Item -ItemType Directory -Force $tmp | Out-Null
$zip = Join-Path $tmp $zipName
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
if (-not (Test-Path $zip)) { Invoke-WebRequest -UseBasicParsing "$base/$zipName" -OutFile $zip }
if (-not $UvSha256) {
    $shaFile = "$zip.sha256"
    Invoke-WebRequest -UseBasicParsing "$base/$zipName.sha256" -OutFile $shaFile
    $UvSha256 = ((Get-Content $shaFile -Raw).Trim() -split '\s+')[0]
}
$got = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
if ($got -ne $UvSha256.ToLower()) { Remove-Item $zip; throw "uv download checksum mismatch" }
Expand-Archive $zip -DestinationPath $tmp -Force
Copy-Item (Join-Path $tmp "uv.exe") $Stage

$size = "{0:N1}" -f ((Get-ChildItem $Stage -Recurse | Measure-Object Length -Sum).Sum / 1MB)
Write-Host "staged: $Stage ($size MB)"
if ($StageOnly) { exit 0 }

# 3. the installer
$iscc = (Get-Command iscc.exe -ErrorAction SilentlyContinue).Source
if (-not $iscc) { $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" }
if (-not (Test-Path $iscc)) { throw "Inno Setup 6 not found (iscc.exe)" }
& $iscc "/DAppVersion=$Version" "/DStageDir=$Stage" (Join-Path $Inst "AIPresenter.iss")
if ($LASTEXITCODE -ne 0) { throw "iscc failed" }
Get-ChildItem (Join-Path $Inst "output") | ForEach-Object { Write-Host "built: $($_.FullName) ($('{0:N1}' -f ($_.Length / 1MB)) MB)" }
