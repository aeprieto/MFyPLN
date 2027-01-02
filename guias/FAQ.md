# Preguntas frecuentes

**Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)**
Máster en Ingeniería Informática · Universidad de Extremadura · 3 ECTS

Léelas antes de preguntar: es probable que tu duda ya esté aquí. Lo que no esté, al foro del campus.
Si algo de este documento contradice el **plan docente** de la asignatura, manda el plan docente.
Las reglas completas de evaluación están en la [Guía de entregas y evaluación](03_Evaluacion.md).

---

## Uso de inteligencia artificial

### 1 · ¿Puedo usar ChatGPT, Claude, Copilot u otras herramientas de IA?

Sí, como apoyo, y **declarando su uso en cada entrega**. Sería incoherente prohibir la herramienta que
es el objeto de estudio de la asignatura. La única excepción son los componentes marcados como de
**implementación propia** (pregunta 2), que deben salir de tus manos.

### 2 · ¿Qué es exactamente «implementación propia»?

Los retos de código marcados con `TU CÓDIGO AQUÍ` en los núcleos del curso:

- `Lab1_S1`: el modelo *skip-gram* con *negative sampling* (SGNS).
- `Lab3_S1` y `Lab3_S2`: la atención causal, la atención multi-cabeza y el bloque Transformer.
- `Lab4`: el ensamblado y entrenamiento del `MiniGPT`.
- `Lab5_S1`: `LoRALinear` e `inyectar_lora`.

`Lab4` trae resueltas la atención multi-cabeza y el bloque de `Lab3_S2` como **implementación de
referencia**, para que nadie se quede bloqueado. Eso no cambia nada en `Lab3_S2`: allí se evalúa tu
implementación, y copiar la de `Lab4` cuenta igual que copiarla de cualquier otro sitio.

En esos componentes puedes usar la IA para **entender** (pedir explicaciones, ejemplos o que te aclare
un error), pero no para que escriba o complete el código. La prueba oral sirve precisamente para
verificar la autoría: tendrás que explicar y razonar cualquier línea.

### 3 · ¿Declarar que usé IA me baja la nota?

No. La declaración honesta nunca penaliza: es información sobre tu proceso de trabajo. Lo que sí es una
falta de integridad académica es ocultar o falsear el uso. Si dudas de si algo es declarable,
decláralo.

### 4 · ¿Cómo hago la declaración?

Al final de la mini-memoria (Entrega 1) y del informe técnico (Entrega 2), indica **qué herramienta**
usaste, **para qué** (entender un concepto, depurar, redactar un borrador…), **en qué partes** y
**por qué crees que lo que te devolvió es correcto**: cómo lo comprobaste (una prueba, una comprobación
del cuaderno, la teoría de las sesiones o una fuente) y qué corregiste si no lo era. Indica además qué
implementaste por tu cuenta en los componentes de implementación propia: el *skip-gram* de `Lab1_S1` en
la Entrega 1; la atención, el mini-GPT y LoRA en la Entrega 2.

### 5 · ¿Y en la memoria y el informe?

Puedes usar IA para borradores y para pulir la redacción, declarándolo. Pero la interpretación, los
argumentos y, sobre todo, los resultados (tus cifras, tus gráficas, tus experimentos) tienen que ser
tuyos. Un texto genéricamente correcto que no se apoya en tus propios resultados no demuestra nada.

---

## Evaluación

### 6 · ¿Cómo se evalúa la asignatura?

| Instrumento | Peso | Qué es |
|---|---|---|
| **Entrega 1** (Temas 1–2) | 25 % | Labs 1 y 2 + mini-memoria técnica |
| **Entrega 2** (Temas 3–5) | 40 % | Labs 3 a 6 + informe técnico, *model card* y análisis crítico |
| **Prueba oral** | 35 % | Individual y presencial, sobre tus propios trabajos |

En el plan docente, las dos entregas forman el bloque de «trabajos dirigidos y evidencias» (65 %):
trabajos prácticos con su documentación técnica (50 %) y análisis crítico y argumentación escrita
(15 %, dentro de la Entrega 2).

### 7 · ¿Qué necesito para aprobar?

En cualquiera de las dos modalidades (continua o global):

- una **media ponderada ≥ 5** sobre 10;
- un **mínimo de 4** sobre 10 en la **prueba oral**;
- un **mínimo de 4** sobre 10 en **cada trabajo práctico** (Entrega 1 y Entrega 2).

**La prueba oral es obligatoria.**

### 8 · ¿Cómo es la prueba oral?

Es una prueba **individual y presencial** sobre los trabajos que has entregado. No se pide recitar
definiciones: se valora que sepas **razonar y justificar tus decisiones técnicas**, **explicar el
fundamento** de los componentes que implementaste y **predecir y argumentar qué pasaría** si se
modificaran. Antes de empezar se comprueba tu identidad con un documento oficial.

Se celebra el **27 de mayo** en el centro, con turnos de unos **10 minutos por estudiante** que se
publicarán en el campus. Te preguntaré sobre tus propios cuadernos, memoria y *model card* de las dos
entregas: por qué tomaste una decisión, qué hace una parte concreta de tu código o qué pasaría si se
cambiara.

Si has hecho tus laboratorios entendiendo lo que hacías, es una conversación natural sobre tu propio
trabajo. La mejor preparación es repasar tu repositorio: tus resultados, tus experimentos y el porqué
de cada decisión.

### 9 · ¿Qué pasa si una entrega no llega al 4?

En evaluación continua tienes **una única reentrega** en todo el semestre, para **una** de las entregas
que no haya alcanzado el mínimo **y que se hubiera presentado en plazo**. La calificación máxima de la
reentrega está limitada.

La reentrega se califica con un **máximo de 7** y se hace en los **10 días siguientes** a la
publicación de la nota de esa entrega, con la etiqueta `reentrega-1` o `reentrega-2` en tu repositorio
y su commit declarado en la tarea de Moodle de la reentrega.

### 10 · No puedo seguir la evaluación continua. ¿Qué hago?

Puedes acogerte a la **evaluación global** conforme a la normativa de la UEx: entregas la totalidad de
los trabajos en la fecha oficial de la convocatoria y haces la prueba oral ese mismo día, sobre toda la
asignatura. Los instrumentos, los pesos y los mínimos son los mismos.

### 11 · ¿Y en la convocatoria extraordinaria?

Completas o mejoras el trabajo pendiente y haces la prueba oral sobre el conjunto de la asignatura.

### 12 · ¿Qué pasa si entrego tarde?

La entrega es la **etiqueta de Git** (`entrega-1` o `entrega-2`) en tu repositorio **más el envío de
su commit en la tarea de Moodle**, dentro del plazo (paso 6.5 de la guía «Recibir el material y
entregar»). Moodle no admite envíos después de las 23:59: **sin envío en Moodle en plazo no hay
entrega**. Además, una entrega fuera de plazo no puede acogerse a la
reentrega (pregunta 9). Si prevés un problema real (salud, un solapamiento grave), escríbeme **antes**
de la fecha, no después.

### 13 · ¿Cómo se corrigen las entregas?

Cada cuaderno incluye **comprobaciones automáticas** (*sanity checks*). Tu entrega debe estar ejecutada
de principio a fin. Hay dos tipos de comprobaciones: las **estructurales** (formas, máscaras,
contratos de funciones) se exigen, y si una está en rojo ese apartado no alcanza el mínimo; las de
**resultado experimental** (umbrales que dependen de los datos o del equipo) se valoran con tu análisis
(pregunta 19). Así la corrección se centra en lo importante: tu comprensión, tus análisis y tus decisiones,
que están en la memoria y el informe. Después de la Entrega 1 recibirás un *feedback* colectivo con los
errores más frecuentes del grupo, antes de la sesión online del Tema 4.

---

## Las entregas

### 14 · ¿Qué entrego en la Entrega 1?

Todo en tu repositorio, con la etiqueta `entrega-1` (la lista detallada está al final de `Lab2_S2`):

1. **Cuatro cuadernos** ejecutados de arriba abajo en modo `"real"`: `Lab1_S1`, `Lab1_S2`, `Lab2_S1` y
   `Lab2_S2`, con sus *sanity checks* (1, 2, 3, A1, A2, B1, B2 y C).
2. **Las gráficas** que piden los cuadernos (`curva_perdida.png`, `tsne_perp5.png`, `tsne_perp30.png`,
   `curva_clasificador.png`, `curva_puente_lab1.png`, `dependencia_larga.png`…).
3. **Una mini-memoria técnica conjunta** con un **tope estricto de 1.200–1.500 palabras**, con los
   experimentos obligados, la pregunta puente hacia el Tema 3 y la declaración de uso de IA.

### 15 · ¿Qué entrego en la Entrega 2?

Todo en tu repositorio, con la etiqueta `entrega-2` (la lista detallada está al final de `Lab6`):

1. **Siete cuadernos** ejecutados: `Lab3_S1`, `Lab3_S2`, `Lab4`, `Lab5_S1`, `Lab5_S2`, `Lab5_S3` y `Lab6`,
   con sus *sanity checks* en verde y los avisos experimentales (L5-6 y L5-8) analizados.
2. **Las gráficas y resultados** que enumera `Lab6`, incluido `resultados_lab5_s3_<dispositivo>.json`.
3. **El informe técnico**, la **`model_card.md`** de tu `MiniGPT` y el **análisis crítico** (capacidades,
   límites, riesgos y obligaciones del Reglamento Europeo de IA).
4. **La declaración de uso de IA.**

### 16 · ¿Cuáles son las fechas?

| Qué | Fecha límite |
|---|---|
| **Entrega 1** (etiqueta `entrega-1`) | **lunes 8 de marzo de 2027, 23:59** |
| **Entrega 2** (etiqueta `entrega-2`) | **lunes 17 de mayo de 2027, 23:59** |
| **Prueba oral** | **jueves 27 de mayo de 2027** (turnos en el campus) |

Cualquier cambio se anunciará en el campus virtual.

### 17 · ¿En qué formato van la mini-memoria y el informe?

En **PDF**, dentro de la carpeta `memorias/` de tu repositorio, con estos nombres exactos:

- Entrega 1: `memorias/mini_memoria_entrega1.pdf`
- Entrega 2: `memorias/informe_entrega2.pdf`

La *model card* de la Entrega 2 va en **`Lab6/model_card.md`** (Markdown).

### 18 · ¿Puedo entregar los resultados del modo «juguete»?

No. El modo `"juguete"` sirve para comprobar en segundos que tu código funciona; sus resultados no
dicen nada sobre el lenguaje y **no van a la memoria**. Las entregas se hacen en modo `"real"`. La única
excepción está indicada en el propio cuaderno: en `Lab4`, el *sanity check* L4-3 se comprueba en modo
juguete.

### 19 · Un *sanity check* sale en rojo o avisa. ¿Qué significa?

- **Rojo en una comprobación estructural** (formas, máscaras, sumas, contratos de funciones): hay un
  error de código que corregir antes de seguir. No depende del equipo ni de los datos.
- **Rojo o aviso en un resultado experimental** (por ejemplo, L5-6 o L5-8, un umbral de `Lab1` con tu
  corpus real o el rango del canario en `Lab6`): no tiene por qué ser un error de código, sino un
  resultado que no ha salido como se esperaba, por los datos o por el equipo. Revisa tu código y, si
  está bien, **analízalo en la memoria** con tu entorno (equipo, versiones) y la explicación: explicar por
  qué ocurre vale tanto como que salga a la primera. El profesor revisará código, datos y entorno antes
  de decidir.

### 20 · Mis cifras no coinciden con las de un compañero. ¿Lo tengo mal?

No necesariamente. La semilla hace que los resultados se repitan en **tu** equipo con las mismas
versiones; no garantiza cifras idénticas entre equipos distintos (CPU, Mac con MPS, GPU de Colab), donde
cambian las operaciones numéricas, sobre todo en `Lab5_S3`, ni con otro corpus. Lo que importa es que los *sanity checks* estructurales pasen y que interpretes
tus resultados con rigor: compara intervalos de confianza, no decimales.

---

## Trabajo y aspectos técnicos

### 21 · ¿El trabajo es individual o en grupo?

Individual: cada estudiante tiene su propio repositorio. Podéis (y debéis) discutir, ayudaros a depurar
y comparar resultados, pero el código, la memoria y el informe de tu repositorio son tuyos. Cuando un
cuaderno propone comparar resultados con «otro grupo», se refiere a comparar tus resultados con los de
otra persona que haya usado un equipo distinto.

### 22 · ¿Tengo que usar PyTorch?

Sí. Los cuadernos, los *sanity checks* y la ayuda están construidos sobre PyTorch (y, en `Lab5_S3`, sobre
`transformers`, `peft` y `trl`). Cambiar de *framework* te deja sin red y no aporta nada.

### 23 · ¿Puedo usar `nn.MultiheadAttention` o `nn.Transformer` en el Lab 3?

No. La atención y el bloque Transformer son de implementación propia, con tensores y capas básicas. La
función de referencia de PyTorch (`F.scaled_dot_product_attention`) se usa **solo para verificar** que
tu implementación coincide: es uno de los *sanity checks*.

### 24 · No tengo GPU. ¿Es un problema?

No. Todos los cuadernos funcionan en CPU salvo `Lab5_S3`, que harás en Google Colab con su GPU gratuita
(o en un Mac con Apple Silicon y al menos 16 GB). La [guía de instalación](01_Instalacion.md) lo explica paso a paso.

### 25 · ¿Puedo usar mi propio Python, Anaconda u otra versión de las librerías?

Puedes, pero no tendrás ayuda si algo falla. El curso está probado con **Python 3.12** y las versiones
exactas de `requirements.txt`; el script `configurar_entorno` te deja el entorno igual que el del
profesor en unos minutos, y `prueba_entorno.ipynb` comprueba que coincide. Con otras versiones, los
resultados pueden cambiar o algún cuaderno puede fallar.

### 26 · Tengo un Mac con procesador Intel (o un portátil Windows con procesador ARM)

Esos equipos no tienen la versión de PyTorch que usa el curso: el script te lo avisará. Trabaja en
**Google Colab** (gratuito; la [guía de instalación](01_Instalacion.md) explica cómo) o en otro equipo. Si
usas Colab para todo, lee en esa guía qué archivos pasan de un laboratorio a otro y cómo conservarlos.

### 27 · ¿Por qué mi `Lab5_S3` dice LoRA y el de otra persona QLoRA?

Porque depende del equipo: en Colab (GPU NVIDIA) la base se carga cuantizada a 4 bits (**QLoRA**); en un
Mac (MPS) se carga en `fp16` sin cuantizar (**LoRA**). Las dos opciones son válidas; el nombre del archivo
de resultados incluye el dispositivo para no mezclarlas. `Lab5/README.md` explica las diferencias.

### 28 · ¿Puedo usar mi propio corpus?

Sí, si quieres. El repositorio trae `Lab1/corpus.txt` (unos 20 MB de Wikipedia en español), pero puedes
usar otro corpus **en español de 10–30 MB**, con origen y licencia declarados en la memoria. Usa el mismo
`corpus.txt` en `Lab1`, `Lab2_S2` y `Lab4`, y comprueba que los *sanity checks* siguen en verde.

### 29 · ¿Puedo copiar código de un tutorial de internet?

Fuera de los componentes de implementación propia, sí: citando la fuente (un comentario con el enlace
basta) y entendiéndolo, porque en la prueba oral es tan tuyo como lo demás. En los componentes de
implementación propia, no: ni de internet, ni de IA, ni de un compañero.

### 30 · ¿Puedo reorganizar las carpetas o renombrar los cuadernos?

No. Los cuadernos leen archivos de laboratorios anteriores con rutas relativas (`../Lab1/corpus.txt`,
`../Lab5/checkpoint_lab5_s1.pt`…) y las listas de verificación dependen de esos nombres.

---

## Logística

### 31 · ¿Cuántas horas me va a llevar?

La asignatura tiene **3 ECTS**: unas **75 horas** en total, incluidas las sesiones. Se reparten en
12 h de sesiones online (seis de 2 h), 15 h asíncronas (siete sesiones de práctica de 2 h y 1 h de cuestionarios de
autoevaluación), 45 h de trabajo autónomo (incluida la preparación de la prueba oral) y 3 h de evaluación presencial
(la prueba oral), como fija el plan docente.
El Tema 0 de nivelación cuenta dentro del trabajo autónomo del Tema 1. Los picos de trabajo son el `Lab4`
(mini-GPT) y el Lab 5 (adaptación con un modelo real): resérvate tiempo esas semanas. Trabajar un poco
cada semana es mucho más eficaz que intentar recuperar al final.

### 32 · Me he perdido una sesión. ¿Qué hago?

Cada cuaderno es autocontenido y explica lo que necesitas de las sesiones anteriores. Tienes los PDF de
las presentaciones en `presentaciones/` y los vídeos en el campus virtual. Las dudas, al foro. Si la
ausencia es larga y justificada, escríbeme para ver los plazos.

### 33 · Git me impone respeto. ¿Necesito ser experto?

No. Con media docena de comandos (`clone`, `add`, `commit`, `push`, `tag` y `push origin <etiqueta>`)
tienes todo lo que pide la asignatura, y están explicados paso a paso en la guía [«Recibir el material y entregar»](02_Recibir_y_entregar.md). Haz
*commits* pequeños y frecuentes: es tu copia de seguridad.

### 34 · ¿Mi repositorio debe ser público o privado?

**Privado.** Tu repositorio de `MFyPLN-UEx` se crea privado y solo lo veis tú y el profesor. No hagas un *fork*
público del repositorio del curso ni copies tus soluciones en un repositorio público.

**Tampoco al terminar el curso**: los laboratorios se reutilizan en cursos siguientes y publicar tus
soluciones facilitaría que otros las copiaran. Si quieres mostrar tu trabajo (por ejemplo, en una
entrevista), enséñalo desde tu repositorio privado o prepara un resumen sin las soluciones.

### 35 · ¿Por qué no están todos los laboratorios desde el principio? ¿Cómo me llegan los nuevos?

El material se publica **por fases**: cada laboratorio y sus presentaciones se añaden a tu repositorio
aproximadamente una semana antes de la sesión de su tema, ya revisados. Al empezar cada sesión, guarda tus cambios (`git commit`) y haz
`git pull`.

Si se corrige un cuaderno que ya tienes y **no lo habías tocado**, `git pull` te trae la versión
corregida. Si **ya lo habías modificado o ejecutado**, tu trabajo no se toca: aparece a su lado una copia
`….actualizado.ipynb` y el aviso del campus indica qué cambia, para que lo apliques tú.

### 36 · ¿Dónde pregunto mis dudas?

En los **foros del campus virtual**: tu duda puede ser la de varias personas más y la respuesta queda
para todos. Para cuestiones personales (evaluación, plazos, situaciones particulares), en tutoría o por
correo.
