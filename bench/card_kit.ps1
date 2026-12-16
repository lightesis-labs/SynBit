# Pack bench\card_check.py and the core library into one program, synbit_card_check.exe, that
# runs on a Windows machine with no Python. Needs `python -m synbit.rust_core build` first; the
# first run downloads pyinstaller and numpy into -Out.
#   powershell -ExecutionPolicy Bypass -File bench\card_kit.ps1 -Out .lcagent\tmp\card_kit
param([Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..").Path
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
if (-not (Test-Path "$Out\venv")) {
    python -m venv "$Out\venv"
    & "$Out\venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check pyinstaller numpy
    if ($LASTEXITCODE) { throw "pip" }
}
& "$Out\venv\Scripts\pyinstaller.exe" --noconfirm --log-level ERROR --onefile --name synbit_card_check `
    --paths $root --add-binary "$root\rust\target\release\synbit_core.dll;synbit" `
    --collect-submodules synbit --exclude-module torch --exclude-module transformers `
    --workpath "$Out\build" --distpath "$Out\dist" --specpath $Out "$root\bench\card_check.py"
if ($LASTEXITCODE) { throw "pyinstaller" }
Set-Content -Encoding ascii "$Out\dist\run.cmd" @(
    "@echo off", 'cd /d "%~dp0"', '"%~dp0synbit_card_check.exe" --out card_check.json', "pause")
Get-Item "$Out\dist\*" | Select-Object FullName, Length
