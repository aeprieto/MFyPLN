# MFyPLN — Guion de la mini-memoria y del informe técnico

**Para el estudiante · Curso 2026/27**

La memoria es donde demuestras que entiendes lo que has implementado. Responde con **tus propios
resultados** (tus cifras, tus gráficas, tus experimentos) y con tus palabras. No copies la salida del
cuaderno: **interprétala**. Este guion sigue punto por punto las listas de verificación del final de
`Lab2_S2` (Entrega 1) y de `Lab6` (Entrega 2); si alguna vez no coinciden, mandan los cuadernos.

| Entrega | Archivo (PDF) | Extensión |
|---|---|---|
| Entrega 1 | `memorias/mini_memoria_entrega1.pdf` | **tope estricto de 1.200–1.500 palabras** (sin contar tablas, figuras ni la declaración de IA) |
| Entrega 2 | `memorias/informe_entrega2.pdf` + `Lab6/model_card.md` | informe orientativo de 6–8 páginas más figuras; análisis crítico ~1 página; *model card* máx. 2 páginas |

---

## Reglas comunes (valen para las dos entregas)

1. **Cada afirmación, con su número o su figura.** «La pérdida bajó» no basta; «la pérdida pasó de
   4,16 a 2,31 en 4 épocas (Figura 1)» sí.
2. **Cita tus figuras** por su nombre de archivo o con «Figura n», e inclúyelas en el PDF.
3. **Hipótesis antes de ejecutar** en los experimentos que lo piden (ablaciones): escribe qué
   esperabas y después qué salió.
4. **Prudencia al interpretar.** Con la atención, escribe «la cabeza 2 *parece* atender a…», nunca
   «el modelo mira a X *porque*…». Con pocas semillas, compara medias **y** desviaciones típicas.
5. **Honestidad técnica.** Un resultado inesperado bien explicado vale más que uno «bonito» sin
   explicación. Un aviso experimental (L5-6, L5-8) se analiza, no se esconde.
6. **Solo resultados del modo `"real"`.** Los del modo juguete no van a la memoria. En `Lab2`, «real»
   es el `resenas.csv` suministrado, que también es sintético: limita tus conclusiones a ese conjunto.
7. **Declaración de uso de IA** al final (pregunta 4 del [FAQ](FAQ.md)).

---

## Entrega 1 · Mini-memoria (Temas 1 y 2)

Aproximadamente **un párrafo por punto**. Ve al grano: con 1.200–1.500 palabras no hay espacio para
repetir la teoría de las presentaciones.

### Bloque Lab 1 · *Embeddings* (`Lab1_S1`, `Lab1_S2`)

1. **Tokenización e hipótesis distribucional.** Qué decisiones de preprocesado tomaste (minúsculas,
   puntuación, umbral de frecuencia, submuestreo) y por qué. Muestra 2–3 vecindarios de tu espacio y
   explica si la similitud es semántica o solo distribucional.
2. **Pérdida frente a calidad del espacio.** ¿Coincidió la pérdida inicial con el valor teórico del
   Sanity Check 1? ¿Garantiza la bajada de la pérdida (Sanity Check 2) que el espacio sea bueno?
   Justifícalo con tus vecinos, tus analogías y los t-SNE (`curva_perdida.png`).
3. **Puente conceptual (obligatorio).** Relaciona SGNS con la factorización de la matriz PMI y con
   los factores latentes de los sistemas de recomendación (Levy y Goldberg, 2014). Precisa las hipótesis:
   la forma `PMI − log k` aparece en el óptimo ideal si el ruido de los negativos es la marginal de
   contexto; con el ruido suavizado del laboratorio y dimensión finita es una aproximación.
4. **Experimento obligado: euclídea frente a coseno.** Vecinos de 2–3 palabras con distancia
   euclídea sobre `E` **sin normalizar**: qué se rompe y por qué. *(Opcional: qué palabras de consulta
   se cuelan con `analogia(..., excluir=False)`.)*
5. **Lectura honesta de los dos t-SNE** (`tsne_perp5.png`, `tsne_perp30.png`): qué cambia con la
   perplejidad y qué **no** se puede concluir de un t-SNE.
6. **WEAT.** Tu *d* de WEAT y tu *p*; distingue sesgo estadístico de daño en un contexto de uso, y
   comenta el efecto del género gramatical del español en la medición.

### Bloque Lab 2 · Modelos de secuencia (`Lab2_S1`, `Lab2_S2`)

7. **Experimento obligado: *clipping*.** `lr=1e-1, clip=None` frente a `clip=1.0`: evolución de la
   pérdida y de la norma máxima del gradiente. ¿Qué es la explosión de gradientes y por qué el
   *clipping* la controla sin cambiar la dirección del gradiente? ¿Observasteis explosión o
   diferencias apreciables? Proponed explicaciones para lo que visteis (pensad en la LSTM, en la longitud
   de las reseñas y en Adam) y decid en qué casos sí sería imprescindible. Recordad que, con `clip=1.0`,
   la norma mostrada es la previa al recorte.
8. **Evaluación extrínseca: el puente con el Lab 1.** *Accuracy*, F1 y matriz de confusión en test de
   `clf_azar` frente a `clf_lab1` (`curva_clasificador.png`, `curva_puente_lab1.png`). ¿Ayudaron tus
   *embeddings*? ¿Por qué sí o por qué no? Con 75 reseñas de test, un solo error mueve la *accuracy* 1,3 puntos:
   antes de concluir, comparad la diferencia con la dispersión entre semillas (experimento opcional de `Lab2_S1`).
9. **Generación.** Perplejidad en validación y diagnóstico de las tres temperaturas (τ = 0,3, 0,8 y
   1,5), con un fragmento de cada salida.
10. **RNN frente a LSTM.** Conteo de parámetros a igual `d_h` (control de capacidad) y lectura de
    `dependencia_larga.png`.
11. **Experimento obligado: sesgo de olvido.** `sesgo_olvido=0.0` a T = 60 con las 3 semillas frente
    a `sesgo_olvido=1.0`: media, desviación y explicación.

### Pregunta puente hacia el Tema 3 (obligatoria)

12. ¿Qué muestran vuestras medias y dispersiones de `dependencia_larga.png` en T = 60 y T = 80 para
    la RNN y la LSTM, con el mismo presupuesto de 20 épocas? Si la LSTM aguanta más pero también acaba
    degradándose, ¿es un límite de lo que la red puede representar o de lo que consigue aprender en ese
    presupuesto? ¿Qué limitación estructural de la recurrencia habría que romper para acceder a
    información lejana sin que tenga que viajar paso a paso?

### Declaración de uso de IA

Incluye qué implementaste por tu cuenta en el *skip-gram* con *negative sampling* de `Lab1_S1`
(componente de implementación propia) y, para cada uso de IA, por qué crees que lo que te devolvió es
correcto y cómo lo comprobaste (pregunta 4 del [FAQ](FAQ.md)).

---

## Entrega 2 · Informe técnico (Temas 3, 4 y 5)

> **Si vas justo de tiempo (Temas 3 y 4).** Cada cuaderno de `Lab3`, `Lab4` y `Lab5` empieza con un cuadro 🗺️ que
> separa lo imprescindible (🔴) de lo opcional (🟢). Lo opcional puede sumar, pero **no hace falta para la nota
> máxima** y su ausencia no resta. En este guion es opcional: la intervención de anular cabezas (punto 4), la tarea
> de copia de la sección 11b de `Lab4` (punto 6), la energía SVD de la sección 8c de `Lab5_S2` (punto 10), las
> preguntas 7 y 8 de `Lab5_S3` y `Lab5_S3b` (punto 12). Todo lo demás es imprescindible.

### Bloque Transformer (Tema 3 · `Lab3_S1`, `Lab3_S2`, `Lab4`)

1. **Las tres comprobaciones de `Lab3_S1`**, con tus mediciones:
   - por qué se divide por √d_k (desviación típica de los *logits* con y sin escalar para
     d_k ∈ {8, 64, 512}, y qué le pasa al *softmax*);
   - por qué −∞ y no `0` en la máscara (fracción de probabilidad que se fuga al futuro);
   - qué se rompe si el *softmax* va por columnas (sumas de las filas e invarianza causal).
2. **Caracteres frente a subpalabras.** La compresión del BPE en miniatura de `Lab4` y qué ganaría y
   perdería tu MiniGPT con BPE.
3. **Entrenamiento del mini-GPT (corpus real).** Hiperparámetros, presupuesto de cómputo (hardware,
   pasos, tiempo), pérdida inicial frente a ln |V|, curvas (`curva_minigpt.png`), perplejidad de
   validación y muestras generadas.
4. **Atención.** Interpretación **cautelosa** de al menos 3 cabezas de al menos dos capas, comparando
   la frase de entrenamiento, la de validación y el modelo sin entrenar (`mapas_atencion*.png`): qué
   impone la máscara y qué aprende el modelo (Jain y Wallace, 2019). Si hicisteis la intervención opcional
   de anular cabezas, contrastadla con lo que sugerían los mapas.
5. **Ablaciones.** La posicional (resuelta) y **la tuya** (cabezas, profundidad o contexto): hipótesis
   escrita **antes** de ejecutar, media ± desviación con 3 semillas, parámetros, tiempo e interpretación.
6. **Posición.** Diferencia entre los *embeddings* posicionales absolutos de tu MiniGPT (una tabla
   aprendida de `ctx` filas que se suma a los *tokens*) y RoPE (rotar $Q$ y $K$ según la posición, GG6).
   ¿Por qué con los primeros el modelo no puede procesar secuencias más largas que `ctx`, y qué cambia
   con RoPE? Si ejecutasteis la tarea de copia opcional (sección 11b de `Lab4`), usadla para responder
   también a la pregunta puente del Tema 2: ¿por qué con el alfabeto compartido hacen falta las posiciones
   y con el original no?

### Bloque adaptación (Tema 4 · `Lab5_S1`, `Lab5_S2`, `Lab5_S3`)

7. **Objetivos autosupervisados** (`Lab5_S1`, sección 1b): qué información usa cada objetivo, por qué
   el causal permite continuar un prefijo token a token, cómo genera T5 y por qué el enmascarado de BERT
   no sirve directamente para generar, y qué arquitectura encaja con cada uno.
8. **Coste de preentrenar** (sección 2b): ¿es Qwen2.5-1.5B Chinchilla-óptimo y por qué se elige así?
   El cuaderno usa D = 18T, la escala comunicada para la familia, no un recuento de este modelo: ¿cambia
   la conclusión si vio bastantes menos tokens?;
   por qué la regla de 20 tokens por parámetro no aplica a tu corpus; qué implica para preentrenar o
   adaptar.
9. **LoRA desde cero.** Las tres decisiones de diseño (B = 0 y A aleatoria, escala α/r, `forward`
   frente a `fusionar`) y la **tabla del barrido de r** con sus tres preguntas (crecimiento de
   parámetros, saturación en B, olvido en A y qué r elegirías).
10. **Comparativa con tres semillas** (`Lab5_S2`, `comparativa_adaptacion.png`, `frontera_rehearsal.png`):
   las preguntas 1–5 de la sección 8 (diferencias frente a la desviación entre semillas, por qué el
   *1-shot* no funciona en MiniGPT, por qué LoRA olvida aunque la base esté intacta, qué proporción de
   *rehearsal* elegirías, coste y justicia de la comparación, y la hipótesis de rango bajo si hiciste
   8c) y el **aviso L5-6** si apareció.
11. **Tabla de decisión** (obligatoria, `Lab5_S2`): *zero-shot*, *few-shot*, RAG, LoRA/QLoRA, *full
    fine-tuning* y *data rehearsal*, con un caso de uso por fila.
12. **Modelo real** (`Lab5_S3`): las preguntas 1–6 de su sección 5 (significación con intervalos y
    McNemar, errores en la matriz de confusión, qué ahorra QLoRA, por qué el adaptador compensa la
    cuantización, NF4, cuándo desplegar en local frente a una API), la **retención**, la pérdida
    **DPO** y tu recorrido por el **árbol de decisión de GG8**. Indica si lo ejecutaste en Colab
    (QLoRA) o en Mac (LoRA fp16).

### Bloque auditoría y regulación (Tema 5 · `Lab6`)

13. **Matriz de evaluación multidimensional** (sección 5.2): la de MiniGPT, la comparativa con tres
    semillas de `Lab5_S2` y, **claramente separada como otro modelo**, la de Qwen2.5-1.5B (exactitud con
    IC, JSON estricto, retención y coste). Incluye `calibracion_lab6.png`.
14. **Análisis crítico argumentado** (sección 5.4, **~1 página**, con tus cifras):
    - **Capacidades frente a límites:** ¿en qué punto una métrica alta te habría engañado
      (contaminación, confianza fuera de dominio, ECE)?
    - **Sesgo y contexto de despliegue:** un contexto aceptable con supervisión humana y otro con
      daño inaceptable, y las mitigaciones que exigirías.
    - **Responsabilidad y cumplimiento:** si publicaras en la UE el adaptador de `Lab5_S3` y lo
      integraras en un asistente web para el alumnado, ¿serías proveedor de un modelo GPAI? Qué
      obligaciones aplicarían (Art. 50, Art. 53, excepción del Art. 53.2, RGPD) y cuáles no; ¿cambia
      algo si fuera un clasificador interno?

### *Model card* (`Lab6/model_card.md`, máx. 2 páginas)

Parte del borrador que genera `Lab6` (sección 5.3), completa todos los `[COMPLETAR]` de sus siete
apartados (detalles, uso previsto y desaconsejado, datos, evaluación, riesgos medidos, coste y marco
regulatorio) y guárdala como `model_card.md`. Describe **un solo modelo**: la variante de MiniGPT
adaptada al dominio B que fijes en `MODELO_FICHA` (*full FT* o LoRA), identificada por su variante y
su receta de entrenamiento (indica el fichero local de pesos solo si lo has guardado; `Lab6` no lo guarda). La comparativa entre variantes y con Qwen va en el informe. El experimento de sesgo de la
sección 3 de `Lab6` usa dos modelos de control distintos: no atribuyas sus cifras a tu variante.

### Declaración de uso de IA

Incluye qué implementaste por tu cuenta en la atención, el mini-GPT y LoRA (componentes de
implementación propia) y, para cada uso de IA, por qué crees que lo que te devolvió es correcto y cómo
lo comprobaste (pregunta 4 del [FAQ](FAQ.md)).

---

## Cómo se valora

- **Comprensión, no descripción:** interpretas tus resultados en lugar de transcribirlos.
- **Conexión con tu código y tus cifras:** las respuestas remiten a tu implementación concreta.
- **Rigor experimental:** hipótesis previas, semillas, comparaciones justas, prudencia al concluir.
- **Honestidad técnica:** reconocer límites y resultados inesperados suma.
- **Claridad y concisión:** respetar la extensión forma parte de la tarea.
- **En la Entrega 2**, el análisis crítico (punto 14), la *model card* con la lectura crítica del punto 13
  y la calidad de su argumentación valen **3,75 de los 10 puntos**: desglose en la guía de
  [evaluación](03_Evaluacion.md).

Recuerda que en la **prueba oral** se te preguntará sobre lo que has escrito aquí: escribe solo lo que
sepas defender.
