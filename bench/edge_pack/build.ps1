# Dung synedge.exe (SynVec + synGraph) vao thu muc -Out. Can Python co venv; lan dau tai pyinstaller va numpy.
#   powershell -ExecutionPolicy Bypass -File bench\edge_pack\build.ps1 -Out .lcagent\tmp\edge
param(
    [Parameter(Mandatory)][string]$Out,
    # Mac dinh: ba thu muc ma nam canh nhau. ($PSScriptRoot rong trong khoi param cua PowerShell 5.1.)
    [string]$SynBit, [string]$SynVec, [string]$SynGraph
)
$ErrorActionPreference = "Stop"
if (-not $SynBit) { $SynBit = "$PSScriptRoot\..\.." }
$SynBit = (Resolve-Path $SynBit).Path
if (-not $SynVec) { $SynVec = Join-Path (Split-Path $SynBit) "SynVec" }
if (-not $SynGraph) { $SynGraph = Join-Path (Split-Path $SynBit) "synGraph" }
$SynVec, $SynGraph = (Resolve-Path $SynVec).Path, (Resolve-Path $SynGraph).Path
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
if (-not (Test-Path "$Out\venv")) {
    python -m venv "$Out\venv"
    & "$Out\venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check pyinstaller numpy
    if ($LASTEXITCODE) { throw "pip" }
}
$options = @(
    "--noconfirm", "--log-level", "ERROR", "--onefile", "--name", "synedge",
    # synGraph truoc SynBit: ca hai co thu muc ten "server".
    "--paths", $SynGraph, "--paths", $SynVec, "--paths", $SynBit,
    "--add-binary", "$SynBit\rust\target\release\synbit_core.dll;synbit",
    "--collect-submodules", "synbit",
    "--exclude-module", "torch", "--exclude-module", "transformers",
    "--workpath", "$Out\build", "--distpath", "$Out\dist", "--specpath", $Out)
# Ma may quet cua SynVec la tuy chon: dung truoc bang `python -m synvec build-native`.
$scan = "$SynVec\synvec\native\synvec_scan.dll"
if (Test-Path $scan) { $options += "--add-binary", "$scan;synvec/native" }
else { Write-Warning "khong co synvec_scan.dll: exe quet bang NumPy (cham hon, ket qua nhu nhau)" }
& "$Out\venv\Scripts\pyinstaller.exe" @options "$PSScriptRoot\launcher.py"
if ($LASTEXITCODE) { throw "pyinstaller" }
Get-Item "$Out\dist\synedge.exe" | Select-Object FullName, Length
