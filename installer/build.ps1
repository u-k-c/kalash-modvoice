# Gera o instalador do Windows. Requer: venv do projeto ativo com .[neural,build] instalado,
# modelos já baixados (tools\setup_models.py) e vozes geradas (tools\build_voices.py).
# Uso: powershell -ExecutionPolicy Bypass -File installer\build.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)

# 1) VB-CABLE (pacote oficial; redistribuição permitida com crédito - ver docs/CREDITOS.md)
$vb = "installer\redist\vbcable"
if (-not (Test-Path "$vb\VBCABLE_Setup_x64.exe")) {
    New-Item -ItemType Directory -Force $vb | Out-Null
    Invoke-WebRequest "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip" -OutFile "$env:TEMP\vbcable.zip"
    Expand-Archive "$env:TEMP\vbcable.zip" -DestinationPath $vb -Force
}

# 2) Limpa pesos que só servem para gerar vozes (WavLM ~1,2 GB) e não vão no app
$skip = @("third_party\MeanVC2\preprocess\ckpts\wavlm_large.pt", "third_party\MeanVC2\preprocess\ckpts\wavlm_large_finetune.pth")
$moved = @()
foreach ($f in $skip) { if (Test-Path $f) { Move-Item $f "$f.skip" -Force; $moved += $f } }

try {
    # 3) Empacota
    pyinstaller --noconfirm installer\modvoice.spec
} finally {
    foreach ($f in $moved) { Move-Item "$f.skip" $f -Force }
}

# 4) Instalador
$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) { winget install -e --id JRSoftware.InnoSetup --silent; }
& $iscc installer\modvoice.iss
Write-Host "Pronto: installer\Output\"
