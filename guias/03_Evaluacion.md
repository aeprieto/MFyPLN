# MFyPLN — Guía de entregas y evaluación

**Para el estudiante · Curso 2026/27** · Máster en Ingeniería Informática · 3 ECTS

Este documento resume cómo se evalúa la asignatura y qué tienes que entregar. Léelo en la primera
semana. Si algo de aquí contradice el **plan docente**, manda el plan docente.

---

## Cómo se evalúa

| Instrumento | Peso | Cuándo |
|---|---|---|
| **Entrega 1** — Labs 1 y 2 + mini-memoria | 25 % | lunes 8 de marzo de 2027, 23:59 |
| **Entrega 2** — Labs 3 a 6 + informe técnico, *model card* y análisis crítico | 40 % | lunes 17 de mayo de 2027, 23:59 |
| **Prueba oral** — individual y presencial, sobre tus propios trabajos | 35 % | jueves 27 de mayo de 2027 |

En el plan docente, las dos entregas forman el bloque de «trabajos dirigidos y evidencias» (65 %):
trabajos prácticos con su documentación técnica (50 %) y análisis crítico y argumentación escrita
(15 %, dentro de la Entrega 2).

**Para aprobar** necesitas, en evaluación continua o global:

- una media ponderada **≥ 5** sobre 10;
- un mínimo de **4** sobre 10 en la **prueba oral**, que es **obligatoria**;
- un mínimo de **4** sobre 10 en **cada entrega**.

---

## Cómo se entrega

Cada estudiante tiene un repositorio **privado** en GitHub, `MFyPLN-UEx/MFyPLN-<tu-usuario>`, que solo
veis tú y el profesor. **Entregar es poner una etiqueta** (`entrega-1` o `entrega-2`) en el estado de
tu repositorio que quieres que se corrija **y declarar ese commit en la tarea de Moodle** de la
entrega, antes del plazo. Moodle registra la hora y no admite envíos tardíos; después del plazo se
descarga exactamente el commit declarado: **sin envío en Moodle en plazo no hay entrega**, aunque la
etiqueta exista. Antes del plazo puedes mover la etiqueta si te equivocas, y entonces actualizas el
envío de Moodle.

Los pasos exactos están en la guía [«Recibir el material y entregar»](02_Recibir_y_entregar.md).

---

## Cómo se corrigen las entregas

Cada cuaderno incluye **comprobaciones automáticas** (*sanity checks*). Tu entrega debe estar
**ejecutada de arriba abajo** (*Restart* + *Run All*) en modo `"real"`, con todas las comprobaciones en
verde y los avisos experimentales analizados. Si una comprobación de código (formas, máscaras,
contratos de funciones) está en rojo, ese apartado no alcanza el mínimo. Algunas comprobaciones fijan
umbrales experimentales que pueden variar entre equipos (CPU, Mac o Colab) aunque la semilla sea la
misma, o con los datos (por ejemplo, algunos umbrales de `Lab1` con tu corpus real): la semilla hace los resultados reproducibles en tu equipo, no idénticos en todos. Si una de ellas
sale en rojo con tu código correcto, indícalo en la memoria con tu entorno y tu análisis: se revisará el
código y, si hace falta, se reejecutará en un entorno equivalente antes de penalizar. Así la corrección
se centra en tu comprensión: tus análisis, tus decisiones y la calidad de la memoria.

**Qué se valora:** corrección técnica (comprobaciones en verde y código coherente con lo que cuentas),
comprensión demostrada (interpretas los resultados, no los transcribes), análisis crítico y honestidad
técnica (reconocer límites puntúa a favor) y claridad. Lo marcado como opcional (🟢 en los cuadernos) puede sumar,
pero no hace falta para la nota máxima y su ausencia no resta.

---

## Entrega 1 — Temas 1 y 2 (25 %)

Qué escribir en la mini-memoria y en el informe: [Guion de la memoria](04_Guion_memoria.md).

En tu repositorio, con la etiqueta **`entrega-1`** (la lista detallada está al final de `Lab2_S2`):

1. **Cuatro cuadernos** ejecutados en modo `"real"`: `Lab1_S1`, `Lab1_S2`, `Lab2_S1` y `Lab2_S2`, con
   sus *sanity checks* (1, 2, 3, A1, A2, B1, B2 y C).
2. **Las gráficas** que piden los cuadernos, en la carpeta de cada laboratorio.
3. **Mini-memoria técnica conjunta**, `memorias/mini_memoria_entrega1.pdf`, con un **tope estricto de
   1.200–1.500 palabras**: los experimentos obligados, la pregunta puente hacia el Tema 3 y la
   declaración de uso de IA.

Recibirás un *feedback* colectivo con los errores más frecuentes antes de la sesión online del Tema 4.

## Entrega 2 — Temas 3, 4 y 5 (40 %)

En tu repositorio, con la etiqueta **`entrega-2`** (la lista detallada está al final de `Lab6`):

1. **Siete cuadernos** ejecutados: `Lab3_S1`, `Lab3_S2`, `Lab4`, `Lab5_S1`, `Lab5_S2`, `Lab5_S3` y `Lab6`,
   con sus *sanity checks* en verde y los avisos experimentales (L5-6 y L5-8) analizados.
2. **Las gráficas y resultados** que enumera `Lab6`, incluido `resultados_lab5_s3_<dispositivo>.json`.
3. **Informe técnico**, `memorias/informe_entrega2.pdf`, con el bloque Transformer, el de adaptación y
   el de auditoría y regulación, incluido el **análisis crítico** (capacidades, límites, riesgos y
   obligaciones del Reglamento Europeo de IA).
4. **Model card** de tu `MiniGPT`, en `Lab6/model_card.md`.
5. **Declaración de uso de IA**, indicando qué implementaste por tu cuenta en la atención, el
   mini-GPT y LoRA.

`Lab4` incluye resueltas las clases de atención multi-cabeza y bloque de `Lab3_S2` como implementación
de referencia; en `Lab3_S2` se evalúa la tuya, y en la prueba oral tendrás que explicarla.

**El 15 % de análisis crítico dentro de la Entrega 2.** De los 10 puntos de la Entrega 2, **3,75** (el
15 % de la asignatura) corresponden al análisis crítico y la argumentación, y cada evidencia cuenta una
sola vez:

| Qué se valora | Puntos |
|---|---|
| Contenido del análisis crítico (sección 5.4): capacidades frente a límites, sesgo y contexto de despliegue, responsabilidad y cumplimiento | 1,50 |
| *Model card* (evaluación, riesgos medidos y límites de tu variante) y lectura crítica de la matriz multidimensional y la calibración | 1,50 |
| Calidad de la argumentación: tesis clara, apoyada en tus cifras, que considera la objeción contraria y declara sus límites | 0,75 |

Los otros **6,25** puntos son el resto del trabajo (cuadernos, bloques Transformer y adaptación,
claridad y declaración de uso de IA). El mínimo de 4 se aplica a la nota completa de la Entrega 2.

---

## Prueba oral (35 %)

**Jueves 27 de mayo de 2027**, presencial, con turnos de unos **10 minutos** por estudiante que se
publicarán en el campus. Se identificará a cada estudiante con un documento oficial.

No se pide recitar definiciones: se valora que sepas **razonar y justificar tus decisiones técnicas**,
**explicar el fundamento** de los componentes que implementaste y **predecir y argumentar qué pasaría**
si se modificaran. Las preguntas parten de tus propios cuadernos, memoria y *model card*. Si has hecho
los laboratorios entendiendo lo que hacías, es una conversación natural sobre tu trabajo; la mejor
preparación es repasar tu repositorio.

---

## Reentrega

En evaluación continua dispones de **una única reentrega** en el semestre, para **una** de las
entregas que se presentó en plazo y no alcanzó el 4. Se hace con la etiqueta `reentrega-1` o
`reentrega-2`, declarada en su tarea de Moodle, en los **10 días siguientes** a la publicación de la nota, y se califica con un
**máximo de 7**. Si tienes la bonificación del foro de cierre (+0,25 en la Entrega 2) y reentregas la
Entrega 2, la bonificación se suma una sola vez y el máximo de 7 la incluye: `min(7; nota de la reentrega + 0,25)`.

## Evaluación global

Si no sigues la evaluación continua, puedes acogerte a la **evaluación global** conforme a la
normativa de la UEx: entregas los dos trabajos completos en la fecha oficial de la convocatoria y haces
la prueba oral ese mismo día, sobre toda la asignatura. Instrumentos, pesos y mínimos son los mismos.

## Convocatoria extraordinaria

Completas o mejoras el trabajo pendiente y haces la prueba oral sobre el conjunto de la asignatura.

## Uso de inteligencia artificial

Se admite el uso de herramientas de IA generativa como apoyo, **declarando su uso en cada entrega**,
salvo en los componentes de **implementación propia**: el *skip-gram* con *negative sampling*
(`Lab1_S1`), la atención y el bloque Transformer (`Lab3_S1` y `Lab3_S2`), el `MiniGPT` (`Lab4`) y
`LoRALinear` con `inyectar_lora` (`Lab5_S1`). En esos componentes **el código lo escribes tú**: puedes
usar la IA para entender conceptos o aclarar un error, pero no para que escriba o complete el código, y
ese uso también se declara. La prueba oral verifica la autoría del trabajo presentado.

En la declaración no basta con decir que usaste IA: explica **por qué crees que lo que te devolvió es
correcto** y cómo lo comprobaste (una prueba, una comprobación del cuaderno, la teoría o una fuente).
Cómo hacerla: pregunta 4 del [FAQ](FAQ.md).
