#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# MFyPLN · Crea (o repara) el entorno virtual .venv con Python 3.12 y las mismas
# versiones de librerías que usa el profesor. Para macOS y Linux.
#
# Uso, desde la carpeta de tu repositorio:
#     bash configurar_entorno.sh            # entorno del curso (Temas 0–3, 5 y Lab5_S1/S2)
#     bash configurar_entorno.sh --tema4    # además, librerías de Lab5_S3 (transformers, peft, trl…)
#     bash configurar_entorno.sh --cpu      # Linux sin GPU NVIDIA: PyTorch solo CPU (descarga mucho menor)
# Se puede repetir sin miedo: si .venv ya existe, solo instala lo que falte.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

TEMA4=0; CPU=0
for arg in "$@"; do
  case "$arg" in
    --tema4) TEMA4=1 ;;
    --cpu)   CPU=1 ;;
    *) echo "Opción desconocida: $arg (usa --tema4 y/o --cpu)"; exit 1 ;;
  esac
done

paso() { printf "\n\033[1m▶ %s\033[0m\n" "$1"; }
fallo() { printf "\n\033[31m✗ %s\033[0m\n" "$1"; exit 1; }

# 1 · Equipo compatible
paso "1/5 · Comprobando el equipo"
SO="$(uname -s)"; ARQ="$(uname -m)"
echo "Sistema: $SO · arquitectura: $ARQ"
if [ "$SO" = "Darwin" ] && [ "$ARQ" = "x86_64" ] && ! sysctl -n sysctl.proc_translated 2>/dev/null | grep -q 1; then
  fallo "Mac con procesador Intel: PyTorch ya no publica versiones para él.
  Trabaja en Google Colab (ver «Guía de instalación», plan B) o en otro equipo."
fi

# 2 · Python 3.12
paso "2/5 · Buscando Python 3.12"
PY=""
for c in python3.12 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || fallo "No encuentro Python 3.12. Instálalo (paso 1 de la «Guía de instalación») y vuelve a ejecutar este script."
echo "Usaré: $(command -v "$PY") ($("$PY" --version))"

# 3 · Entorno virtual
paso "3/5 · Entorno virtual .venv"
if [ -x .venv/bin/python ]; then
  if ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,12) else 1)'; then
    fallo "Ya existe una carpeta .venv con otra versión de Python ($(.venv/bin/python --version)).
  Bórrala y vuelve a ejecutar el script:   rm -rf .venv"
  fi
  echo "Ya existe .venv con Python 3.12: se reutiliza."
else
  "$PY" -m venv .venv || fallo "No se pudo crear .venv. En Ubuntu/Debian instala antes: sudo apt install python3.12-venv"
  echo "Creado .venv"
fi
VPY=".venv/bin/python"

# 4 · Librerías
paso "4/5 · Instalando librerías (la primera vez tarda varios minutos)"
"$VPY" -m pip install --upgrade pip -q
if [ "$CPU" = 1 ]; then
  TORCH="$(grep -E '^torch==' requirements.txt)"
  echo "PyTorch solo CPU: $TORCH"
  "$VPY" -m pip install -q "$TORCH" --index-url https://download.pytorch.org/whl/cpu \
    || fallo "No se pudo instalar PyTorch solo CPU. Repite sin --cpu."
fi
"$VPY" -m pip install -q -r requirements.txt || fallo "Falló la instalación de requirements.txt (mira el mensaje de arriba)."
if [ "$TEMA4" = 1 ]; then
  [ -f requirements_tema4.txt ] || fallo "No está requirements_tema4.txt: se añade a tu repositorio con el material del Tema 4 (haz git pull)."
  "$VPY" -m pip install -q -r requirements_tema4.txt || fallo "Falló la instalación de requirements_tema4.txt."
fi

# 5 · Kernel de Jupyter y comprobación
paso "5/5 · Registrando el kernel y comprobando"
"$VPY" -m ipykernel install --user --name mfpnl --display-name "MFyPLN (.venv, Python 3.12)" >/dev/null
"$VPY" - <<'PYEOF'
import sys, torch, numpy, matplotlib, sklearn
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Python {sys.version.split()[0]} · PyTorch {torch.__version__} · NumPy {numpy.__version__} · "
      f"Matplotlib {matplotlib.__version__} · scikit-learn {sklearn.__version__} · dispositivo: {dev}")
PYEOF

printf "\n\033[32m✓ Entorno listo.\033[0m\n"
echo "Siguiente paso: abre prueba_entorno.ipynb en VS Code, elige el kernel «.venv» o «MFyPLN (.venv, Python 3.12)»"
echo "y pulsa Restart + Run All. En la terminal, actívalo con:  source .venv/bin/activate"
