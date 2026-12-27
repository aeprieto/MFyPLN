# ─────────────────────────────────────────────────────────────────────────────
# MFyPLN · Crea (o repara) el entorno virtual .venv con Python 3.12 y las mismas
# versiones de librerías que usa el profesor. Para Windows (PowerShell).
#
# Uso, desde la carpeta de tu repositorio:
#     powershell -ExecutionPolicy Bypass -File .\configurar_entorno.ps1
#     powershell -ExecutionPolicy Bypass -File .\configurar_entorno.ps1 -Tema4   # además, Lab5_S3
# Se puede repetir sin miedo: si .venv ya existe, solo instala lo que falte.
# ─────────────────────────────────────────────────────────────────────────────
param([switch]$Tema4)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Paso($t)  { Write-Host "`n> $t" -ForegroundColor Cyan }
function Fallo($t) { Write-Host "`nX $t" -ForegroundColor Red; exit 1 }

# 1 · Equipo compatible
Paso "1/5 · Comprobando el equipo"
$arq = $env:PROCESSOR_ARCHITECTURE
Write-Host "Arquitectura: $arq"
if ($arq -eq "ARM64") {
  Fallo "Windows en procesador ARM: PyTorch no publica la versión del curso para este equipo.`n  Trabaja en Google Colab (ver «Guía de instalación», plan B) o en otro equipo."
}

# 2 · Python 3.12 (con el lanzador py de python.org)
Paso "2/5 · Buscando Python 3.12"
$py = $null
try { & py -3.12 -c "import sys" 2>$null; if ($LASTEXITCODE -eq 0) { $py = @("py", "-3.12") } } catch {}
if (-not $py) {
  try { $v = & python -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null; if ($v -eq "3.12") { $py = @("python") } } catch {}
}
if (-not $py) { Fallo "No encuentro Python 3.12. Instálalo desde python.org (paso 1 de la «Guía de instalación») y vuelve a ejecutar este script." }
Write-Host ("Usaré: " + ($py -join " "))

# 3 · Entorno virtual
Paso "3/5 · Entorno virtual .venv"
$vpy = ".venv\Scripts\python.exe"
if (Test-Path $vpy) {
  $vv = & $vpy -c "import sys; print('%d.%d' % sys.version_info[:2])"
  if ($vv -ne "3.12") { Fallo "Ya existe .venv con Python $vv. Bórrala y repite:   Remove-Item -Recurse -Force .venv" }
  Write-Host "Ya existe .venv con Python 3.12: se reutiliza."
} else {
  if ($py.Length -gt 1) { & $py[0] $py[1] -m venv .venv } else { & $py[0] -m venv .venv }
  if ($LASTEXITCODE -ne 0) { Fallo "No se pudo crear .venv." }
  Write-Host "Creado .venv"
}

# 4 · Librerías
Paso "4/5 · Instalando librerías (la primera vez tarda varios minutos)"
& $vpy -m pip install --upgrade pip -q
& $vpy -m pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fallo "Falló la instalación de requirements.txt (mira el mensaje de arriba)." }
if ($Tema4) {
  if (-not (Test-Path requirements_tema4.txt)) { Fallo "No está requirements_tema4.txt: llega con el material del Tema 4 (haz git pull)." }
  & $vpy -m pip install -q -r requirements_tema4.txt
  if ($LASTEXITCODE -ne 0) { Fallo "Falló la instalación de requirements_tema4.txt." }
}

# 5 · Kernel de Jupyter y comprobación
Paso "5/5 · Registrando el kernel y comprobando"
& $vpy -m ipykernel install --user --name mfpnl --display-name "MFyPLN (.venv, Python 3.12)" | Out-Null
& $vpy -c "import sys, torch, numpy, matplotlib, sklearn; d='cuda' if torch.cuda.is_available() else 'cpu'; print(f'Python {sys.version.split()[0]} · PyTorch {torch.__version__} · NumPy {numpy.__version__} · Matplotlib {matplotlib.__version__} · scikit-learn {sklearn.__version__} · dispositivo: {d}')"

Write-Host "`nOK Entorno listo." -ForegroundColor Green
Write-Host "Siguiente paso: abre prueba_entorno.ipynb en VS Code, elige el kernel «.venv» o «MFyPLN (.venv, Python 3.12)»"
Write-Host "y pulsa Restart + Run All. En la terminal, actívalo con:  .venv\Scripts\Activate.ps1"
