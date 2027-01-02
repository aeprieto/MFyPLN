# Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)

**Máster en Ingeniería Informática · Módulo de Inteligencia Artificial · Universidad de Extremadura**

Este repositorio contiene el material de la asignatura para el alumnado: los laboratorios **sin
resolver** y las presentaciones de cada sesión en PDF. Las instrucciones de cada laboratorio están
dentro de los propios cuadernos.

**El material se publica por fases:** cada laboratorio y sus presentaciones aparecen
**aproximadamente una semana antes** de la sesión de su tema, y en ese momento se añaden también a tu
repositorio privado. Haz `git pull` al empezar cada
sesión para tenerlos.

## Guías

Léelas en este orden antes de la primera sesión:

| Guía | Para qué sirve |
|---|---|
| [01 · Instalación del entorno](guias/01_Instalacion.md) | Python 3.12, Git, VS Code y el entorno virtual `.venv`, paso a paso |
| [02 · Recibir el material y entregar](guias/02_Recibir_y_entregar.md) | Clonar tu repositorio, recibir los laboratorios nuevos, guardar tu trabajo y entregar con etiquetas |
| [03 · Entregas y evaluación](guias/03_Evaluacion.md) | Qué se entrega, cuándo y cómo se califica |
| [04 · Guion de la memoria](guias/04_Guion_memoria.md) | Qué contar en la mini-memoria de la Entrega 1 y en el informe de la Entrega 2 |
| [05 · Lecturas de ampliación](guias/05_Lecturas_ampliacion.md) | **Opcional.** Si quieres profundizar: qué leer de cada recurso abierto, tema a tema |
| [Preguntas frecuentes](guias/FAQ.md) | Dudas habituales sobre entorno, git, entregas y evaluación |

## Cómo empezar

1. Envía tu usuario de GitHub en el formulario del campus virtual. Recibirás una invitación a tu
   propio repositorio **privado**, `MFyPLN-UEx/MFyPLN-<tu-usuario>`, con una copia de este material.
   Acéptala y trabaja siempre en él, nunca en este (y no hagas *fork* de este repositorio: sería
   público).
2. Clona tu repositorio (guía [02](guias/02_Recibir_y_entregar.md)) y, desde su carpeta, crea el entorno virtual con Python 3.12 y las mismas
   versiones de librerías que usa el profesor:
   - macOS / Linux: `bash configurar_entorno.sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy Bypass -File .\configurar_entorno.ps1`
3. Ejecuta `prueba_entorno.ipynb` para comprobar que todo funciona y detectar tu dispositivo
   (`cuda`, `mps` o `cpu`).
4. Haz el **cuestionario de autodiagnóstico del Tema 0** en el campus virtual y, si necesitas
   repasar (o si nunca has estudiado redes neuronales), empieza por
   [`Lab0/README.md`](Lab0/README.md) (Bloque 0.0 si partes de cero: reserva entre 6 y 8 horas
   antes de la primera sesión) y practica en `Lab0/Lab0_Nivelacion.ipynb`.

Para el Tema 4, `Lab5/README.md` explica qué hardware necesita `Lab5_S3`; si lo haces en tu equipo,
añade sus librerías con `bash configurar_entorno.sh --tema4` (o `-Tema4` en Windows).

## Laboratorios

Calendario orientativo de publicación (una semana antes de cada sesión): Temas 0 y 1 desde el
inicio; Lab2 hacia el 9 de febrero; Lab3 hacia el 23 de febrero; Lab4 hacia el 9 de marzo; Lab5 hacia
el 30 de marzo y Lab6 hacia el 13 de abril.

| Tema | Carpeta | Cuadernos | Entrega |
|---|---|---|---|
| 0 · Nivelación | `Lab0/` | `Lab0_Nivelacion` | — |
| 1 · *Embeddings* | `Lab1/` | `Lab1_S1_skipgram`, `Lab1_S2_analisis` | Entrega 1 |
| 2 · Modelos de secuencia | `Lab2/` | `Lab2_S1_clasificador`, `Lab2_S2_generacion` | Entrega 1 |
| 3 · Transformer | `Lab3/`, `Lab4/` | `Lab3_S1_atencion`, `Lab3_S2_multicabeza_bloque`, `Lab4_minigpt` | Entrega 2 |
| 4 · Preentrenamiento y ajuste fino | `Lab5/` | `Lab5_S1_lora`, `Lab5_S2_comparativa_adaptacion`, `Lab5_S3_modelo_real_qlora` | Entrega 2 |
| 5 · Evaluación, ética y regulación | `Lab6/` | `Lab6_auditoria_etica_gpai` | Entrega 2 |

Algunas reglas que conviene tener presentes desde el primer día:

- **No cambies los nombres de carpetas ni de cuadernos.** Los laboratorios leen archivos de
  laboratorios anteriores con rutas relativas (por ejemplo, `../Lab1/corpus.txt` o
  `../Lab5/checkpoint_lab5_s1.pt`).
- Ejecuta cada cuaderno **de arriba abajo** (*Restart & Run All*) antes de entregarlo, con todos los
  *sanity checks* en verde.
- Cada entrega se marca con una **etiqueta de git** en tu repositorio (`entrega-1` y `entrega-2`).
  Los cuadernos indican en su lista final qué debe estar guardado en cada una.
- El `.gitignore` ya excluye pesos, adaptadores y entornos virtuales: no los subas.

## Presentaciones

En `presentaciones/` están `GG0` (el contrato de la asignatura: evaluación, calendario y política de IA) y se van añadiendo los PDF de las sesiones GG1–GG10 (dos por tema). La sesión
GG10 incluye el Anexo 1 con el calendario de aplicación del Reglamento Europeo de IA; antes de citar
una fecha, comprueba que usas la versión más reciente de este repositorio.

## Corpus

`Lab1/corpus.txt` es un recorte de unos 20 MB de la Wikipedia en español, preparado con
`corpus_wikipedia/construye_corpus_wikipedia.py`. Su contenido procede de Wikipedia y se distribuye
bajo la licencia [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.es).

## Autoría y licencia

- **Autor:** Álvaro Enmanuel Prieto Ramos – Universidad de Extremadura.
- **Licencia:** salvo las excepciones indicadas en [`LICENCIA.md`](LICENCIA.md) (el corpus de
  Wikipedia, el material de terceros citado y el trabajo de cada estudiante), el material de este
  repositorio se publica bajo
  [Creative Commons Reconocimiento-NoComercial-CompartirIgual 4.0 Internacional (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.es).
  Texto legal completo en [`LICENSE`](LICENSE).
- **Uso de IA:** este material se ha elaborado con ayuda de herramientas de IA generativa (Claude
  Opus y Gemini Neon), bajo la revisión y la responsabilidad del autor. Los detalles están en
  [`LICENCIA.md`](LICENCIA.md).

## Dudas

Mira primero las [preguntas frecuentes](guias/FAQ.md). Después, usa los foros del campus virtual. Las cuestiones sobre evaluación y plazos se publican allí.
