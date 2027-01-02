# Guía de instalación del entorno de trabajo

**Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)**
Máster en Ingeniería Informática · Universidad de Extremadura

**Cuándo:** antes de la primera sesión online. **Tiempo:** entre 45 y 60 minutos, casi todo esperando
descargas.

Al terminar tendrás lo mismo con lo que trabajarás todo el curso: tu propio repositorio privado con
los laboratorios, un entorno virtual de Python con las librerías del curso, VS Code ejecutando
cuadernos Jupyter y Git listo para hacer las dos entregas. Sigue los pasos **en orden**. Si algo se
atasca, mira la tabla de problemas del final y, si persiste, pregunta en el foro del campus: es
probable que otra persona tenga la misma duda.

---

## 0 · Qué necesitas antes de empezar

| Necesitas | Detalle |
|---|---|
| Un ordenador | Windows 10/11, macOS (Intel o Apple Silicon) o Linux. Con 8 GB de memoria basta para casi todo el curso. |
| Espacio libre | Unos **10 GB**: ~2–3 GB para el entorno virtual, ~3 GB para el modelo de `Lab5_S3` y margen para resultados. |
| Cuenta de GitHub | Gratuita. Si aún no tienes, créala en github.com (puedes usar tu correo de la UEx). |
| Cuenta de Google | Para usar **Google Colab** y su GPU gratuita en `Lab5_S3`. |
| Conexión a internet | Para descargar librerías y, en el Tema 4, los pesos del modelo desde Hugging Face. |

**No necesitas GPU en tu ordenador.** Todos los cuadernos funcionan en CPU salvo `Lab5_S3` (modelo
real de 1.500 millones de parámetros), que harás en Google Colab o en un Mac con Apple Silicon.

---

## 1 · Python 3.12

El curso usa **exactamente Python 3.12**: el script del entorno (paso 5) y `prueba_entorno.ipynb` no
aceptan otra versión, ni anterior ni posterior. Si ya tienes otro Python instalado no pasa nada:
instala también la 3.12; pueden convivir.

- **Windows:** descarga el instalador de Python 3.12 desde python.org. **Muy importante:** en la
  primera pantalla marca **«Add python.exe to PATH»** antes de pulsar *Install Now*.
- **macOS (Apple Silicon):** descarga el instalador de Python 3.12 desde python.org, o con Homebrew:
  `brew install python@3.12`. (Si tu Mac tiene procesador Intel, lee antes el aviso del paso 5.)
- **Linux:** comprueba la versión con `python3 --version`. Si no tienes la 3.12, instálala con el
  gestor de paquetes de tu distribución (en Ubuntu, por ejemplo, `sudo apt install python3.12 python3.12-venv`).

**Comprobación** (en una terminal nueva):

Windows (PowerShell):

```powershell
py -3.12 --version
```

macOS y Linux:

```bash
python3.12 --version
```

Debe responder `Python 3.12.x`.

---

## 2 · Git

- **Windows:** instala *Git for Windows* desde git-scm.com con las opciones por defecto. Incluye
  *Git Credential Manager*, que gestiona tu inicio de sesión en GitHub.
- **macOS:** ejecuta `git --version` en la terminal; si no está, el sistema te ofrecerá instalar las
  *Command Line Tools*. También puedes usar `brew install git`.
- **Linux:** `sudo apt install git` (o el equivalente en tu distribución).

Configúralo **una sola vez** con tu nombre y tu correo (el mismo de tu cuenta de GitHub):

```bash
git config --global user.name "Nombre Apellido"
git config --global user.email "tu_correo@alumnos.unex.es"
```

Para que GitHub te deje subir cambios sin pedirte la contraseña en cada `push` (GitHub ya no acepta
contraseñas desde la terminal), elige una de estas dos opciones:

- **GitHub CLI (recomendado en macOS y Linux):** instala `gh` desde cli.github.com y ejecuta
  `gh auth login` (elige *GitHub.com → HTTPS → Login with a web browser*).
- **Git Credential Manager (Windows):** viene con Git for Windows; la primera vez que hagas `push` se
  abrirá el navegador para iniciar sesión en GitHub.

---

## 3 · VS Code y sus extensiones

1. Instala VS Code desde code.visualstudio.com.
2. En la pestaña de extensiones (`Ctrl+Shift+X`, en Mac `Cmd+Shift+X`) instala estas dos, ambas de
   Microsoft:
   - **Python** (incluye Pylance).
   - **Jupyter** (abre y ejecuta los cuadernos `.ipynb` dentro de VS Code).

Si prefieres trabajar con JupyterLab en el navegador, también puedes: las librerías del curso lo
incluyen. Esta guía usa VS Code porque es lo que se usa en las sesiones.

---

## 4 · Tu repositorio del curso

Cada estudiante trabaja en **su propio repositorio privado**, `mfpnl-uex/mfpnl-<tu-usuario>`, que solo
veis tú y el profesor. Para tenerlo en tu ordenador, sigue los **pasos 1 a 3** de la guía
[«Recibir el material y entregar»](02_Recibir_y_entregar.md): enviar tu usuario de GitHub en el
formulario del campus, aceptar la invitación y clonar el repositorio. Después vuelve aquí y sigue con el
paso 5.

> **No hagas *fork* del repositorio público del curso**: un *fork* es público y cualquiera vería tus
> soluciones.

Dentro de tu repositorio encontrarás esta estructura. **No cambies nombres de carpetas ni de
cuadernos:** los laboratorios leen archivos de laboratorios anteriores con rutas relativas (por
ejemplo, `../Lab1/corpus.txt` o `../Lab5/checkpoint_lab5_s1.pt`).

```
Lab0/, Lab1/ …          cuadernos sin resolver (y los datos que necesitan); llegan por fases
presentaciones/         PDF de las sesiones (GG1 y GG2 al principio)
guias/                  esta guía y las demás guías del curso
memorias/               donde irán tus memorias en PDF
corpus_wikipedia/       script con el que se preparó Lab1/corpus.txt
prueba_entorno.ipynb    comprobación del entorno (paso 7)
configurar_entorno.*    script que crea el entorno (paso 5)
requirements.txt        librerías del curso, con sus versiones exactas
.gitignore              lo que NO se sube (entorno, pesos, adaptadores…)
```

---

## 5 · Entorno virtual e instalación de librerías (con el script del curso)

**Regla de oro:** nunca instales librerías en el Python del sistema. Todo va en un entorno virtual
`.venv` **dentro de la carpeta de tu repositorio** (el `.gitignore` ya evita que se suba), con
**Python 3.12** y **exactamente las mismas versiones** de librerías que usa el profesor
(`requirements.txt`). Así evitas los problemas de compatibilidad.

Tu repositorio trae un script que lo hace todo: comprueba tu equipo, busca Python 3.12, crea `.venv`,
instala las librerías con sus versiones exactas y registra el entorno en Jupyter. Abre la carpeta
del repositorio en VS Code (*Archivo → Abrir carpeta*), abre el terminal integrado (`Ctrl+ñ`; en Mac
`Ctrl+``) y ejecuta **una** de estas órdenes:

**macOS y Linux:**

```bash
bash configurar_entorno.sh
```

**Linux sin tarjeta NVIDIA** (descarga mucho menor: PyTorch solo para CPU, unos 0,3 GB en lugar de
varios GB):

```bash
bash configurar_entorno.sh --cpu
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy Bypass -File .\configurar_entorno.ps1
```

La primera vez tarda varios minutos (PyTorch es grande). Al final debe aparecer **`✓ Entorno listo`**
(en Windows, `OK Entorno listo`) con las versiones de Python y PyTorch y tu dispositivo. Si aparece
un mensaje con **`✗`**, léelo: dice exactamente qué falta (por ejemplo, instalar Python 3.12) y basta
con corregirlo y **volver a ejecutar el script**, que se puede repetir sin miedo.

> **Equipos no compatibles con el entorno local:** los Mac con procesador **Intel** y los portátiles
> Windows con procesador **ARM** (Snapdragon) no tienen la versión de PyTorch del curso. El script lo
> detecta y te lo dice. En ese caso, trabaja en **Google Colab** (sección 9) o en otro equipo.
>
> **Si trabajas en Colab todo el curso**, ten en cuenta dos cosas. Colab borra los archivos al cerrar la
> sesión, y abrir un cuaderno suelto desde GitHub no trae las demás carpetas. Varios laboratorios usan
> archivos que crea otro:
> - `Lab2_S1` y `Lab2_S2` leen `../Lab1/embeddings.npy` y `../Lab1/word2id.json` (los crea `Lab1_S1`);
>   `Lab2_S2` y `Lab4` leen `../Lab1/corpus.txt`.
> - `Lab5_S2`, `Lab5_S3` y `Lab6` usan `checkpoint_lab5_s1.pt` (lo crea `Lab5_S1`; `Lab6` lo busca en
>   `../Lab5/`). Ese archivo no se sube a GitHub.
>
> Trabaja con una copia completa de tu repositorio (por ejemplo, en tu Google Drive montado en Colab),
> ejecuta cada cuaderno desde su carpeta y guarda esos archivos al terminar cada sesión. A tu
> repositorio solo van los cuadernos y resultados que se piden, nunca los pesos. Esta forma de trabajar
> no está ensayada de principio a fin: si algo no encaja, pregunta en el foro.

Para usar el entorno en la terminal (por ejemplo, para instalar algo a mano), actívalo:

- macOS y Linux: `source .venv/bin/activate`
- Windows: `.venv\Scripts\Activate.ps1`

Cuando está activo, aparece `(.venv)` al principio de la línea.

<details>
<summary>Instalación manual (solo si el script no funciona en tu equipo)</summary>

```bash
python3.12 -m venv .venv          # Windows: py -3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name mfpnl --display-name "MFyPLN (.venv, Python 3.12)"
```

</details>

## 6 · Conectar VS Code con el entorno

1. `Ctrl+Shift+P` (en Mac `Cmd+Shift+P`) → **Python: Select Interpreter** → elige el que está dentro
   de `.venv`.
2. Al abrir un cuaderno, comprueba arriba a la derecha que el **kernel** también es el de `.venv`. Si
   no lo es, pulsa sobre él y selecciónalo.

Casi todos los errores de «no encuentra el módulo» en la primera semana vienen de un kernel
equivocado.

---

## 7 · Comprobación final: `prueba_entorno.ipynb`

1. Abre `prueba_entorno.ipynb` en VS Code.
2. Pulsa **Restart** y después **Run All** (*Reiniciar* y *Ejecutar todo*). Este es el ritual de la
   asignatura: todo cuaderno debe funcionar de arriba abajo en un kernel limpio, y lo harás antes de
   cada entrega.
3. Mira la **última celda (Resumen)**. Debe decir **`✓ Entorno listo`** con tu versión de Python,
   PyTorch y tu dispositivo: `cuda` (NVIDIA), `mps` (Mac con Apple Silicon) o `cpu`. **Cualquiera de
   los tres es válido.** Si dice `✗`, enumera qué arreglar: casi siempre es elegir el kernel `.venv`
   (paso 6) o volver a ejecutar el script del paso 5. El cuaderno también compara cada librería con la
   versión exacta de `requirements.txt`.
4. Haz tu primer *commit* y súbelo para comprobar que Git y GitHub funcionan:

```bash
git add prueba_entorno.ipynb
git commit -m "Compruebo el entorno"
git push
```

Si ves el cambio en la web de tu repositorio, el entorno está listo.

Si necesitas repasar matrices, *softmax*, entropía cruzada o *backpropagation* antes del Tema 1,
abre `Lab0/Lab0_Nivelacion.ipynb`.

---

## 8 · Git en el día a día, material nuevo y entregas

Todo lo que necesitas de Git durante el curso (guardar y subir tu trabajo, recibir el material de
cada tema con `git pull`, entregar con una etiqueta y comprobar lo que verá el profesor) está explicado
paso a paso en la guía [«Recibir el material y entregar»](02_Recibir_y_entregar.md).

**Qué no se sube.** El `.gitignore` ya excluye el entorno virtual, los pesos (`*.pt`, `*.safetensors`),
los adaptadores (`adaptador_*/`) y las salidas de entrenamiento (`salida_sft_*/`). GitHub rechaza
archivos de más de 100 MB: si `git push` falla por tamaño, es casi seguro que has añadido algo que no
debías (ver la tabla de problemas).

---

## 9 · Antes del Tema 4: `Lab5_S3` con un modelo real

`Lab5_S1`, `Lab5_S2` y `Lab6` funcionan en cualquier equipo. `Lab5_S3` carga `Qwen2.5-1.5B-Instruct`
(unos 3 GB) y **necesita GPU**. Tienes dos opciones; el detalle está en `Lab5/README.md`.

**Opción A · Google Colab (recomendada si no tienes un Mac con Apple Silicon)**

1. En colab.research.google.com: *Archivo → Abrir cuaderno → GitHub*, autoriza el acceso a tus
   repositorios privados y abre `Lab5/Lab5_S3_modelo_real_qlora_esqueleto.ipynb` de tu repositorio.
2. *Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU* (la T4 gratuita sirve; tarda
   unos 35 minutos en total).
3. Ejecuta el cuaderno: la primera celda de código detecta Colab e instala sola las dependencias. Si
   `pip` avisa de un conflicto con paquetes de Colab que el cuaderno no usa (por ejemplo, `cudf` o
   `pyarrow`) y las celdas siguientes importan sin error, puedes seguir; si la instalación falla o algo
   no se puede importar, lee el error y pide ayuda.
4. **Al terminar, descarga los resultados antes de cerrar la sesión** (Colab borra los archivos al
   desconectarse): desde el panel de archivos, `curvas_sft.png`, `comparativa_modelo_real.png`,
   `confusion_modelo_real.png` y `resultados_lab5_s3_cuda.json`; y el propio cuaderno ejecutado con
   *Archivo → Descargar → Descargar .ipynb*.
5. Copia todo en la carpeta `Lab5/` de tu repositorio y haz *commit*. Los adaptadores no hace falta
   guardarlos.

**Opción B · Mac con Apple Silicon y al menos 16 GB de memoria**

Cuando llegue el material del Tema 4, añade sus librerías con las versiones exactas del curso:

```bash
bash configurar_entorno.sh --tema4
```

y vuelve a ejecutar `prueba_entorno.ipynb` (su sección 6 las comprueba).

El cuaderno detecta MPS y carga el modelo en `fp16` (LoRA en lugar de QLoRA; `Lab5/README.md` explica
la diferencia). La primera ejecución descarga los pesos desde Hugging Face; no necesitas cuenta ni
token, porque el modelo es abierto.

---

## 10 · Problemas típicos

| Síntoma | Solución |
|---|---|
| `ModuleNotFoundError` (pero lo instalaste) | Intérprete o kernel equivocado: **Python: Select Interpreter** → el de `.venv`, y revisa el kernel del cuaderno (arriba a la derecha). |
| `python` no se reconoce (Windows) | No marcaste *Add python.exe to PATH*: usa `py -3.12` o reinstala marcando la casilla. |
| PowerShell no deja activar `.venv` | Ejecuta una vez `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` y abre un terminal nuevo. |
| El script dice que no encuentra Python 3.12 | Instálalo (paso 1) y abre una terminal **nueva** antes de repetir el script. |
| El script dice que `.venv` tiene otra versión de Python | Borra la carpeta `.venv` (macOS/Linux: `rm -rf .venv`; Windows: `Remove-Item -Recurse -Force .venv`) y repite el script. |
| Falla la instalación de `torch` | Comprueba el espacio libre y la conexión y repite el script. En Linux sin NVIDIA, usa `--cpu`. |
| La instalación se corta por falta de espacio o de red | Libera espacio y repite el script: continúa donde se quedó. |
| Git pide usuario y contraseña en cada `push`, o rechaza la contraseña | GitHub no acepta contraseñas desde la terminal: usa `gh auth login` o Git Credential Manager (paso 2). |
| `git push` rechazado (*non-fast-forward*) | Hay cambios en GitHub que no tienes (material nuevo del profesor, o subiste desde otro equipo): `git pull --rebase` y vuelve a hacer `git push`. |
| `git push` falla con `RPC failed; HTTP 401` o `unexpected disconnect` al subir cuadernos grandes | Ejecuta una vez `git config --global http.postBuffer 524288000` y repite el `git push`. Si persiste, vuelve a iniciar sesión (`gh auth login`). |
| `git push` falla: archivo de más de 100 MB | Has añadido pesos o un adaptador. Quítalo del *commit* con `git rm --cached <archivo>`, comprueba que el `.gitignore` lo cubre y haz un *commit* nuevo. Si ya estaba en un *commit* anterior, pide ayuda en el foro antes de seguir. |
| En Mac (MPS), la pérdida de `Lab5_S3` sale `nan` | Cambia `DTYPE_MPS` a `torch.float32` en la primera celda (necesita unos 6 GB de memoria). |
| Colab se desconecta a mitad de `Lab5_S3` | Para probar, usa `TEST_POR_AREA = 10` y una sola configuración en `CONFIGS`; para el informe, ejecuta la versión completa sin dejar la pestaña inactiva mucho tiempo. |
| El cuaderno «funciona» pero solo en tu orden de ejecución | Es estado oculto del kernel: **Restart** + **Run All** y arregla lo que falle. Antes de entregar, siempre. |

---

## 11 · Lista de verificación: listo para el Tema 1

- [ ] `python --version`, con `.venv` activo, responde `Python 3.12.x`.
- [ ] Has aceptado la invitación a `mfpnl-uex/mfpnl-<tu-usuario>` y has clonado **tu** repositorio privado.
- [ ] El script `configurar_entorno` terminó con «Entorno listo».
- [ ] VS Code abre los cuadernos con el kernel de `.venv`.
- [ ] `prueba_entorno.ipynb` termina con «✓ Entorno listo» tras *Restart* + *Run All*.
- [ ] Has hecho tu primer `commit` + `push` y lo ves en GitHub.
- [ ] Sabes crear y subir una etiqueta (`git tag …` + `git push origin …`).
- [ ] (Opcional) Has abierto un cuaderno en Colab y sabes activar la GPU.

Con todo marcado, ya puedes abrir `Lab1/Lab1_S1_skipgram_esqueleto.ipynb`.
