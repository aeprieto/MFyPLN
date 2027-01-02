# Tema 0: nivelación práctica en matrices, *softmax*, entropía cruzada y *backpropagation*

**Asignatura:** Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)  
**Dedicación estimada:** 2,5 horas si ya has estudiado redes neuronales; entre 6 y 8 horas si partes de cero (lectura, vídeos del Bloque 0.0 y comprobación con `Lab0_Nivelacion.ipynb`). Cuenta dentro de las horas de trabajo autónomo del Tema 1

## Cómo usar este documento

Este módulo reúne **únicamente** las herramientas matemáticas y las convenciones de PyTorch que vas a usar de forma continua desde el primer laboratorio (`Lab1_S1`). No es un curso de álgebra lineal ni de aprendizaje profundo: todo lo que no aparece aquí (determinantes, matrices inversas, formas canónicas o demostraciones formales de teoría de la información) se ha dejado fuera a propósito.

**Si nunca has estudiado redes neuronales** (es habitual si tu grado se orientó a la ingeniería del software), empieza por el **Bloque 0.0**, que explica qué es una red neuronal, cómo se entrena y cómo se evalúa, con una ruta de vídeos y lecturas para ampliar. Los bloques 0.1 a 0.5 dan por sabido lo que se explica en él.

Si has hecho el **cuestionario de autodiagnóstico del Tema 0** del campus virtual (una pregunta inicial sin nota y 14 preguntas, unos 25 minutos) antes de abrir este texto, ve directamente a los bloques correspondientes a las preguntas que hayas fallado o en las que hayas dudado:

| Bloque de este documento | Preguntas del autodiagnóstico | Celda en `Lab0_Nivelacion.ipynb` |
| :--- | :--- | :--- |
| **0.0** Qué es una red neuronal y cómo aprende | Preguntas 13 y 14 (y la pregunta inicial) | Celda 7 (al final del cuaderno) |
| **0.1** Matrices, vectores, comprobación de formas y difusión | Preguntas 1, 2, 3 y 11 | Celdas 1, 2 (coseno) y 5 (difusión) |
| **0.2** De *logits* a probabilidades: *softmax* estable | Preguntas 4 y 5 | Celda 2 |
| **0.3** Medir el error: entropía cruzada en PyTorch | Preguntas 6 y 7 | Celda 3 |
| **0.4** Gradiente, regla de la cadena y *backpropagation* | Preguntas 8, 9 y 10 | Celda 4 |
| **0.5** Del cálculo suelto a un modelo: `nn.Module` y el optimizador | Pregunta 12 | Celda 6 |

---

## Bloque 0.0: qué es una red neuronal y cómo aprende

> **Para quién es este bloque.** Si en el grado o en el primer cuatrimestre ya estudiaste redes neuronales (perceptrón multicapa, entrenamiento con *backpropagation*, conjuntos de entrenamiento y validación), basta con leerlo en diagonal. Si **nunca** has estudiado redes neuronales, empieza por aquí y sigue la ruta del final del bloque **antes** de los bloques 0.1 a 0.5. Cuenta con **6 a 8 horas** para todo el Tema 0 y empieza en cuanto se abra la asignatura, no la víspera de la primera sesión.

Todo lo que harás en la asignatura, desde los *embeddings* de `Lab1` hasta el ajuste fino de `Lab5`, es una variación de una misma idea: **aprendizaje supervisado con una red neuronal**. Este bloque la explica de principio a fin con un ejemplo pequeño, sin texto todavía.

### La idea en cuatro piezas



Supón que queremos un programa que, dadas las dos coordenadas $(x_1, x_2)$ de un punto, diga si está **dentro de un círculo de radio 1 centrado en el origen** (clase 0) o **fuera** (clase 1). En programación tradicional lo resolverías escribiendo la regla (`0 if x1**2 + x2**2 < 1 else 1`). En aprendizaje automático **no escribimos la regla**: la aprendemos a partir de ejemplos. Hacen falta cuatro piezas:

| Pieza | Qué es | En el ejemplo del círculo | En un modelo de lenguaje (desde `Lab4`) |
| :--- | :--- | :--- | :--- |
| **Datos** | Pares (entrada, respuesta correcta) | 60 puntos con su clase | Textos: cada token es la respuesta correcta para los anteriores |
| **Modelo** | Una función con **parámetros** ajustables (pesos) | Un MLP con 642 parámetros | Un *Transformer*: cientos de miles de parámetros en el MiniGPT del Lab4 y unos 1.500 millones en el Qwen del Lab5_S3 |
| **Pérdida** | Un número que mide lo mal que lo hace el modelo | Entropía cruzada de las 2 clases | Entropía cruzada sobre todo el vocabulario |
| **Optimización** | Un procedimiento que cambia los pesos para que la pérdida baje | Descenso por gradiente (`Adam`) | El mismo |

**Aprender** significa exactamente esto: ajustar los pesos para que la pérdida sea pequeña en los datos. Los bloques 0.2 y 0.3 explican la pérdida, el 0.4 cómo se calcula el gradiente para optimizar y el 0.5 cómo se escribe el modelo en PyTorch.

#### Ejemplo concreto paso a paso: un filtro de *spam* con las cuatro piezas

Para ver las cuatro piezas en movimiento con números pequeños, imagina que quieres construir un **filtro de *spam*** (clase `1` = *spam*, clase `0` = correo normal) fijándote solo en **dos pistas numéricas** de cada correo:

* $x_1$: cuántas palabras como «gratis» u «oferta» contiene.
* $x_2$: cuántos enlaces sospechosos trae.

En programación tradicional escribirías tú la regla (`1 if x1 >= 2 or x2 >= 1 else 0`). En aprendizaje automático montas las cuatro piezas y dejas que la regla salga de los ejemplos:

1. **Datos (ejemplos con respuesta conocida):** reúnes correos antiguos ya etiquetados por humanos:
   * Correo A: `(x1 = 0, x2 = 0)` → respuesta correcta `y = 0` (normal).
   * Correo B: `(x1 = 3, x2 = 2)` → respuesta correcta `y = 1` (*spam*).
   * Correo C: `(x1 = 1, x2 = 0)` → respuesta correcta `y = 0` (normal).
   *(Y así cientos o miles de correos.)*
2. **Modelo (una fórmula con «ruedas» ajustables = pesos):** el modelo es una caja con **parámetros (pesos)** que se pueden girar como las ruedas de un ecualizador. En este ejemplo mínimo tiene solo **3 ruedas**: $w_1$, $w_2$ y un sesgo $b$:

   $$z = w_1 \cdot x_1 + w_2 \cdot x_2 + b \quad \longrightarrow \quad p = \sigma(z) = \frac{1}{1 + e^{-z}} \text{ (probabilidad de spam)}$$

   *(La función sigmoide $\sigma(z)$ convierte cualquier número real en una probabilidad entre `0` y `1`.)*
   * **Al empezar, las ruedas están al azar** (el modelo no sabe nada), por ejemplo: $w_1 = 0{,}1$, $w_2 = -0{,}2$, $b = 0$.
   * Le pasamos el **Correo B** (`x1 = 3, x2 = 2`, que sabemos que SÍ es *spam*, `y = 1`):
     $$z = 0{,}1 \cdot 3 + (-0{,}2) \cdot 2 + 0 = -0{,}1 \quad \Rightarrow \quad p = \sigma(-0{,}1) \approx 0{,}48$$
   * El modelo dice: *«Creo solo al 48 % que esto es spam»*. Todavía lo hace mal.
3. **Pérdida (un número único que mide cuánto se ha equivocado):** la función de pérdida traduce ese error a **una nota de castigo** (cuanto más baja, mejor). Con la entropía cruzada, $L = -\ln(p_{\text{correcta}})$:
   * Como el correo era *spam* y el modelo solo le dio `0,48`: $L = -\ln(0{,}48) \approx 0{,}73$.
   * Si hubiera acertado con seguridad (`0,99`), el castigo sería casi cero: $-\ln(0{,}99) \approx 0{,}01$.
   * Si se hubiera equivocado con mucha seguridad (`0,05`), el castigo se dispararía: $-\ln(0{,}05) \approx 3{,}00$.
4. **Optimización (girar las ruedas para bajar ese castigo):** el optimizador (`SGD` o `Adam`), usando los gradientes de *backpropagation*, calcula **hacia dónde mover cada rueda ($w_1, w_2, b$) para que $L$ baje**:
   * Como queremos que $p$ suba hacia `1` (y $x_1 = 3, x_2 = 2$ son positivos), el optimizador **aumenta un poco** $w_1$, $w_2$ y $b$.
   * Por ejemplo, tras un paso las ruedas pasan a: $w_1 = 0{,}25$, $w_2 = -0{,}10$, $b = 0{,}05$.
   * Si volvemos a evaluar el mismo Correo B:
     $$z = 0{,}25 \cdot 3 + (-0{,}10) \cdot 2 + 0{,}05 = +0{,}60 \quad \Rightarrow \quad p = \sigma(0{,}60) \approx 0{,}65 \quad \Rightarrow \quad L = -\ln(0{,}65) \approx 0{,}44$$
   * **La pérdida ha bajado de `0,73` a `0,44`.** Repitiendo este ciclo cientos de veces sobre muchos correos, $w_1$ y $w_2$ acaban siendo positivos y grandes: el modelo ha «aprendido» la regla sin que nadie la programara.

**Dónde volverás a ver exactamente estas cuatro piezas en la asignatura:**

* **En `Lab0` (ejemplo del círculo, celda 7):** son las mismas cuatro piezas, solo que en vez de 3 ruedas el MLP tiene **642 ruedas** (una capa oculta de 128 neuronas con ReLU) para poder aprender una frontera circular en lugar de una recta.
* **En `Lab1` (Word2Vec):** las ruedas son las tablas de *embeddings* de las palabras; los datos son pares *(palabra centro, palabra vecina)*; la pérdida castiga no distinguir vecinos reales de impostores.
* **En `Lab4` (MiniGPT) y `Lab5` (Qwen):** siguen siendo las mismas cuatro piezas —los datos son *«lo anterior → lo siguiente»* (caracteres en el MiniGPT, *tokens* en Qwen), el modelo es un *Transformer* con cientos de miles de ruedas (MiniGPT) o unos 1.500 millones (Qwen), la pérdida es la entropía cruzada sobre el vocabulario y el optimizador (`Adam`) gira todas las ruedas un poquito tras cada minilote.

### La neurona: una combinación lineal y una activación

Una **neurona** recibe un vector de entrada $\mathbf{x}$, lo multiplica por un vector de pesos $\mathbf{w}$, suma un sesgo $b$ y aplica una función de **activación** $f$:

$$
h = f(\mathbf{w} \cdot \mathbf{x} + b)
$$

Con $\mathbf{x} = (0{,}5;\ -1)$, $\mathbf{w} = (2;\ 1)$ y $b = 0{,}3$, la parte lineal vale $2 \cdot 0{,}5 + 1 \cdot (-1) + 0{,}3 = 0{,}3$. Con la activación más usada, la **ReLU**, $f(z) = \max(0, z)$, la neurona da $h = 0{,}3$; si la parte lineal hubiera salido negativa, daría $0$.

> **¿Por qué antes usamos sigmoide ($\sigma$) y aquí ReLU?** No se contradicen: cumplen funciones distintas en partes distintas de la red. La **ReLU** (o la **GELU** en los *Transformers*) se usa **por dentro** (en las capas ocultas) para introducir no linealidad sin apagar los gradientes; no pretende producir probabilidades. La **sigmoide** (para una salida binaria, como el filtro de *spam* o `Lab1_S1`) y el ***softmax*** (para varias clases, Bloque 0.2) se usan **al final**, cuando quieres interpretar la salida como probabilidad. *(La excepción que verás son las redes recurrentes con puertas del Tema 2 (LSTM, GRU), que usan sigmoides por dentro como «puertas» que deben valer entre 0 y 1.)*

Una **capa** son muchas neuronas que reciben la misma entrada, cada una con sus pesos. Si apilamos sus vectores de pesos como filas de una matriz $W$, toda la capa se calcula con un único producto matricial: $\mathbf{h} = f(W\mathbf{x} + \mathbf{b})$. Por eso el Bloque 0.1 insiste tanto en las formas: **una capa de una red neuronal es un producto de matrices seguido de una activación**. En PyTorch, la parte lineal es `nn.Linear` y la activación, `F.relu`.

### Por qué hace falta la no linealidad: el perceptrón multicapa (MLP)

Un **perceptrón multicapa** (MLP, *multilayer perceptron*) encadena capas: la entrada pasa por una o varias **capas ocultas** y termina en una **capa de salida** que produce un *logit* por clase (una puntuación sin acotar que aún no es una probabilidad; el Bloque 0.2 la convierte en una):

```python
h = F.relu(capa_oculta(x))   # (B, 2) -> (B, 128): 128 neuronas ocultas
logits = capa_salida(h)      # (B, 128) -> (B, 2): un logit por clase
```

La activación no es un detalle. **Sin ella, dos capas lineales seguidas equivalen a una sola**: $W_2(W_1\mathbf{x}) = (W_2W_1)\mathbf{x}$, que sigue siendo una matriz por $\mathbf{x}$. Un modelo lineal solo puede separar las clases con una **recta** (un hiperplano en general), y ninguna recta separa el interior de un círculo de su exterior. La ReLU «dobla» el espacio en cada neurona, y con suficientes neuronas el MLP puede aproximar fronteras tan curvas como haga falta. En la celda 7 del cuaderno comprobarás que, en el problema del círculo, el modelo lineal se queda en torno al 60 % de aciertos y el MLP se acerca al 80 %.

#### ¿Cómo se llega a esas dos líneas? Un ejemplo con 4 neuronas ocultas

Para ver qué está haciendo exactamente el código de arriba en el problema del círculo, imagina primero solo **4 neuronas ocultas** (en lugar de 128). Cada neurona de `capa_oculta(x)` plantea una pregunta lineal sencilla, y **`F.relu`** actúa como un **interruptor de alarma** (si el número es negativo se apaga a `0`; si es positivo se enciende):

1. Neurona 1: `F.relu(x1 - 1)` → se enciende solo si el punto se sale **por la derecha** ($x_1 > 1$).
2. Neurona 2: `F.relu(-x1 - 1)` → se enciende solo si se sale **por la izquierda** ($x_1 < -1$).
3. Neurona 3: `F.relu(x2 - 1)` → se enciende solo si se sale **por arriba** ($x_2 > 1$).
4. Neurona 4: `F.relu(-x2 - 1)` → se enciende solo si se sale **por abajo** ($x_2 < -1$).

Detrás viene `capa_salida = nn.Linear(4, 2)` (**sin función de activación**), que contiene solo **2 neuronas lineales** conectadas a esas 4 alarmas: una calcula la puntuación (*logit*) de «dentro» y la otra la de «fuera». Supón que el entrenamiento ha dejado sus pesos y sesgos así:

* **Neurona de salida 0 (voto por «dentro»):** pesos `[-5, -5, -5, -5]` y sesgo **`+1,5`** (*por defecto apuesta a favor de «dentro», pero cada alarma encendida le resta puntos*).
* **Neurona de salida 1 (voto por «fuera»):** pesos `[+7, +7, +7, +7]` y sesgo **`-1,5`** (*por defecto apuesta en contra de «fuera», pero cada alarma encendida le suma puntos*).

Mira qué ocurre al pasar dos puntos concretos por las dos líneas del MLP:

* **Punto dentro del círculo**, $x = (0{,}3;\ 0{,}2)$:
  1. `capa_oculta(x)` devuelve `[-0,7, -1,3, -0,8, -1,2]` (todas negativas).
  2. `F.relu(...)` apaga los negativos → **`h = [0, 0, 0, 0]`** (ninguna alarma encendida).
  3. `capa_salida(h)` calcula $\mathbf{w} \cdot \mathbf{h} + b$ en sus dos neuronas. Como `h` solo contiene ceros, todas las multiplicaciones se anulan y solo queda el sesgo (la «opinión por defecto»):
     * *Logit* de clase `0` (dentro): $(-5 \cdot 0) + (-5 \cdot 0) + (-5 \cdot 0) + (-5 \cdot 0) + 1{,}5 = \mathbf{+1{,}5}$
     * *Logit* de clase `1` (fuera): $(+7 \cdot 0) + (+7 \cdot 0) + (+7 \cdot 0) + (+7 \cdot 0) - 1{,}5 = \mathbf{-1{,}5}$

     Devuelve **`[+1,5, -1,5]`** → como $+1{,}5 > -1{,}5$, gana la clase `0` (**dentro**).
* **Punto fuera del círculo**, $x = (1{,}5;\ 0{,}2)$:
  1. `capa_oculta(x)` devuelve `[+0,5, -2,5, -0,8, -1,2]`.
  2. `F.relu(...)` deja solo la positiva → **`h = [0,5, 0, 0, 0]`** (salta la alarma de «fuera por la derecha»).
  3. `capa_salida(h)` vuelve a calcular $\mathbf{w} \cdot \mathbf{h} + b$, y ahora la alarma activa da la vuelta al marcador:
     * *Logit* de clase `0` (dentro): $(-5 \cdot 0{,}5) + 0 + 0 + 0 + 1{,}5 = -2{,}5 + 1{,}5 = \mathbf{-1{,}0}$
     * *Logit* de clase `1` (fuera): $(+7 \cdot 0{,}5) + 0 + 0 + 0 - 1{,}5 = +3{,}5 - 1{,}5 = \mathbf{+2{,}0}$

     Devuelve **`[-1,0, +2,0]`** → como $+2{,}0 > -1{,}0$, gana la clase `1` (**fuera**).

     *(Con estos pesos, una alarma muy débil no basta: la salida ve la **suma** $s$ de las alarmas encendidas, y «fuera» gana cuando $1{,}5 - 5s < -1{,}5 + 7s$, es decir, cuando $s > 0{,}25$. Si solo hay una alarma encendida, eso ocurre a partir de $1{,}25$; si hay dos, se suman: en $(1{,}2;\ 1{,}2)$ cada una vale $0{,}2$, la suma $0{,}4$ y gana «fuera». Por eso la zona «dentro» no es exactamente un cuadrado de lado $2{,}5$, sino un polígono con las esquinas recortadas. El entrenamiento ajusta pesos y sesgos para que esa frontera quede donde mejor separa los datos.)*

A partir de esos dos *logits* en crudo, para **predecir** basta quedarse con el mayor (`argmax`); para **entrenar**, se pasan directamente a `F.cross_entropy(logits, y)`, que internamente aplica *softmax* —aquí esa diferencia de 3 puntos equivale aproximadamente a un 95 % para la clase ganadora frente a un 5 % para la otra— y mide el error. Usamos dos salidas en lugar de una porque es el mismo patrón general de clasificación multiclase que emplearás en el resto de la asignatura (ya haya 2 clases, 10 o todo un vocabulario en un LLM: un *logit* por clase). Y, por supuesto, nadie escribe `-5`, `+7`, `+1,5` ni `-1,5` a mano: en la celda 7 las dos capas empiezan con pesos aleatorios y el optimizador aprende a la vez dónde colocar las alarmas (`capa_oculta`) y cuánto caso hacerles (`capa_salida`).

Con 4 neuronas ya encierras el círculo en algo **parecido a un cuadrado** (4 rectas de alarma), aunque el modelo se equivoca con algunos puntos de las esquinas: un punto como $(0{,}9;\ 0{,}9)$ está fuera del círculo y no enciende ninguna alarma. Al subir de 4 a **128 neuronas** (`nn.Linear(2, 128)`), el optimizador puede colocar 128 pequeñas fronteras en todos los ángulos para rodear el círculo con suavidad: eso es `h = F.relu(capa_oculta(x))`, que transforma un lote de `B` puntos `(B, 2)` en 128 activaciones por punto `(B, 128)`. Después, `logits = capa_salida(h)` (`nn.Linear(128, 2)`) combina esas 128 pistas en **dos puntuaciones en bruto** `(B, 2)` (una por clase, sin sigmoide ni *softmax* porque `F.cross_entropy` los espera crudos). *(De ahí salen los **642 pesos** mencionados arriba: `2 × 128 + 128 = 384` en `capa_oculta` y `128 × 2 + 2 = 258` en `capa_salida`.)*

Verás este mismo bloque «lineal, ReLU (o GELU), lineal» dentro de cada capa del *Transformer* (la *feed-forward network* de `Lab3_S2`), y verás capas lineales que se adaptan en `Lab5_S1` (LoRA).

### Entrenar: épocas, minilotes e hiperparámetros

Calcular la pérdida con **todos** los datos a la vez para dar un solo paso sería lento con conjuntos grandes. Por eso:

* Se baraja el conjunto de entrenamiento y se divide en **minilotes** (*minibatches*) de $B$ ejemplos (16, 32, 64…). Con cada minilote se da **un paso** del bucle de entrenamiento del Bloque 0.4: `zero_grad`, *forward*, pérdida, `backward`, `step`.
* Una **época** es una pasada completa por todos los datos de entrenamiento. Con 60 ejemplos y $B = 16$, una época son 4 pasos (16 + 16 + 16 + 12).
* Los **hiperparámetros** son lo que decides tú y no aprende el modelo: la tasa de aprendizaje (`lr`), el tamaño del minilote, el número de épocas, el número de neuronas ocultas… Los pesos los aprende el optimizador; los hiperparámetros los eliges probando.

**Siguiendo con nuestro MLP de 4 neuronas ocultas en el círculo** *(2 coordenadas de entrada y 4 neuronas ocultas = `2 × 4 + 4 = 12` pesos en `capa_oculta` y `4 × 2 + 2 = 10` en `capa_salida`: **22 pesos** en total)*:

* Imagina que tienes **60 puntos etiquetados** $(x_1, x_2, y)$ y eliges minilotes de $B = 16$. Al empezar la época, los 60 puntos se barajan y se dividen en 4 bloques de `16, 16, 16 y 12` puntos.
* En el **primer paso**, entran los 16 primeros puntos juntos como una matriz `x` de forma `(16, 2)`. Pasan por las 4 alarmas (`h`, forma `(16, 4)`) y por la capa de salida (`logits`, forma `(16, 2)`), `F.cross_entropy` calcula la pérdida media de esos 16 puntos, `backward()` calcula hacia dónde girar cada uno de los **22 parámetros** (sus gradientes) y `step()` los mueve un poquito.
* Al terminar los 4 minilotes se completa **1 época** (los 60 puntos se han visto una vez y los 22 pesos se han actualizado 4 veces). Si entrenas durante 50 épocas, el optimizador hará $50 \times 4 = 200$ ajustes.
* Observa la frontera entre lo que aprende el modelo y lo que decides tú: los **22 pesos** (dónde se colocan las 4 rectas de alarma y los pesos `-5/+7` y sesgos `+1,5/-1,5` de la salida) son **parámetros** que ajusta el optimizador; el número de neuronas ocultas (`4` frente a `128`), `B = 16`, `lr = 0,01` y las `50` épocas son **hiperparámetros** que eliges tú.

### Entrenamiento, validación y prueba

El objetivo no es acertar en los datos que el modelo ya ha visto, sino en **datos nuevos**. Por eso los ejemplos se reparten en tres conjuntos disjuntos:

| Conjunto | Para qué se usa | ¿Influye en los pesos? |
| :--- | :--- | :--- |
| **Entrenamiento** (*train*) | Calcular la pérdida y los gradientes en cada paso | Sí, directamente |
| **Validación** (*validation*, *dev*) | Medir cada cierto tiempo cómo generaliza; elegir hiperparámetros y en qué época parar | Indirectamente: lo usas tú para decidir |
| **Prueba** (*test*) | Dar la cifra final, **una sola vez**, al terminar | No. Si lo consultas para decidir, deja de ser una medida honesta |

Durante el entrenamiento se mide la pérdida en validación con el modelo en modo evaluación (`modelo.eval()` y `torch.no_grad()`, Bloque 0.5), sin dar ningún paso de optimización.

**En el ejemplo del círculo:** supón que dispones de **100 puntos etiquetados** y los repartes en **60 de entrenamiento**, **20 de validación** y **20 de prueba**:

* Con los **60 de entrenamiento**, el optimizador ajusta los 22 pesos del MLP de 4 neuronas ocultas (o los 642 si pruebas con 128).
* Con los **20 de validación** (que nunca entran en `backward()` ni en `step()`), compruebas al final de cada época cómo clasifica puntos nuevos. Ahí es donde descubres que con **4 neuronas ocultas** el modelo falla en las esquinas —como $(0{,}9;\ 0{,}9)$—, decides probar si **16 o 128 neuronas** mejoran la validación y eliges en qué época parar.
* Con los **20 de prueba** (guardados bajo llave hasta el final), evalúas **una sola vez** el modelo definitivo que ya has elegido, para obtener una medida honesta de cómo rendirá con puntos que nunca influyeron en ninguna decisión.

### Sobreajuste y generalización

Un modelo con muchos parámetros y pocos datos puede **memorizar** el conjunto de entrenamiento, ruido incluido, en lugar de aprender la regla general. Es el **sobreajuste** (*overfitting*), y suele reconocerse por este patrón en las curvas de entrenamiento y validación:

* la pérdida de **entrenamiento** sigue bajando, época tras época;
* la pérdida de **validación** baja al principio, llega a un mínimo y **empieza a subir**;
* la exactitud en entrenamiento acaba muy por encima de la exactitud en validación.

En la celda 7 lo verás en directo: con solo 60 ejemplos, el MLP alcanza su mínimo de pérdida de validación en las primeras épocas (hacia la 16); a partir de ahí la pérdida de validación llega a más que duplicarse, y al final el modelo acierta más del 90 % de los ejemplos de entrenamiento y solo en torno al 70 % de los de validación. La **generalización** es lo contrario: la capacidad de obtener buenos resultados con datos que el modelo no ha visto durante el entrenamiento.

**Por qué pasa esto en el ejemplo del círculo (4 neuronas ocultas frente a 128):** imagina que en los 60 puntos de entrenamiento hay **ruido** en las etiquetas (como ocurre en datos reales y en la celda 7): algún punto en $(0{,}95;\ 0{,}10)$ que geométricamente está dentro viene etiquetado como `1` («fuera»), otro en $(1{,}05;\ 0{,}05)$ viene como `0` («dentro») o, como en la celda 7, un 15 % de los puntos, elegidos al azar, llega con la etiqueta cambiada.

* Con **4 neuronas ocultas** (22 parámetros), el modelo solo puede poner 4 rectas: no tiene libertad para retorcer la frontera alrededor de esos casos sueltos. Su problema no suele ser memorizar el ruido, sino quedarse demasiado simple en las esquinas (*infraajuste* o *underfitting*).
* Con **128 neuronas ocultas** (642 parámetros) entrenando muchas épocas sobre solo 60 puntos, tiene tantas alarmas disponibles que puede dedicar varias a dibujar «bolsillos» artificiales alrededor de cada punto ruidoso de entrenamiento. Así supera el 90 % de aciertos en entrenamiento (¡se ha aprendido hasta el ruido!), pero cuando llega un punto nuevo de validación cerca de uno de esos bolsillos, lo clasifica mal y la pérdida de validación se dispara.

Las defensas habituales son estas (en `Lab4` usarás *dropout* y *weight decay*, y en `Lab5_S1`, LoRA):

* **más datos** (la mejor, cuando se puede: con 6.000 puntos del círculo en vez de 60, los pocos puntos ruidosos dejan de engañar a la frontera);
* **parada temprana** (*early stopping*): quedarse con los pesos de la época con menor pérdida de validación (en la celda 7, hacia la época 16, antes de que el MLP empiece a dibujar bolsillos para el ruido);
* **regularización**: técnicas que dificultan memorizar, como el *dropout* (apagar al azar una parte de las neuronas ocultas solo al entrenar para que ninguna se especialice en un único punto ruidoso; por eso existen `modelo.train()` y `modelo.eval()`) o el *weight decay* (penalizar pesos grandes);
* **menos parámetros entrenables** (por ejemplo, reducir neuronas ocultas en este problema, o adaptar solo unas pocas matrices de bajo rango con LoRA en `Lab5_S1`).

En los laboratorios también usarás el sobreajuste a propósito como **prueba de humo**: si un modelo no es capaz de sobreajustar un único minilote (bajar su pérdida casi a cero), lo más probable es que haya un error en el código.

### Medir: exactitud, precisión, exhaustividad y F1

La pérdida sirve para optimizar, pero para evaluar el modelo y comunicar sus resultados se usan **métricas** que se interpretan directamente. En clasificación:

* **Exactitud** (*accuracy*): fracción de ejemplos bien clasificados. Es engañosa con clases desequilibradas: si el 95 % de los correos no son *spam*, un modelo que diga siempre «no es *spam*» tiene un 95 % de exactitud y no sirve para nada.
* Para una clase concreta (la «positiva»), con VP = verdaderos positivos, FP = falsos positivos y FN = falsos negativos:
  * **Precisión** = VP / (VP + FP): de los ejemplos que el modelo marcó como positivos, qué proporción lo era realmente.
  * **Exhaustividad** (*recall*, sensibilidad) = VP / (VP + FN): de los ejemplos realmente positivos, qué proporción detectó el modelo.
  * **F1** = $2 \cdot \dfrac{\text{precisión} \cdot \text{exhaustividad}}{\text{precisión} + \text{exhaustividad}}$, la media armónica de ambas.

**Siguiendo con nuestro MLP de 4 neuronas ocultas sobre los 20 puntos de prueba del círculo:** supón que la clase «positiva» que queremos detectar es **«fuera del círculo» (clase `1`)** —como si vigiláramos un perímetro de seguridad— y que en el conjunto de prueba hay **10 puntos realmente fuera** y **10 realmente dentro** (sin ruido en las etiquetas de prueba). Al evaluar el modelo exacto de las 4 alarmas en $\pm 1$:

* De los 10 puntos que realmente están **fuera**, detecta **7** (**VP = 7**) y se le escapan **3** (**FN = 3**): puntos que cayeron en las esquinas del cuadrado —como $(0{,}9;\ 0{,}9)$, donde no salta ninguna alarma— o muy pegados a la frontera del cuadrado, donde la alarma es demasiado débil para vencer al sesgo de «dentro» *(con los pesos del ejemplo, «fuera» solo gana cuando la suma de las alarmas supera $0{,}25$; con una sola alarma encendida, por encima de $1{,}25$)*.
* De los 10 puntos que realmente están **dentro**, acierta los **10** (**VN = 10**, **FP = 0**): todo punto dentro del círculo cumple $|x_1| < 1$ y $|x_2| < 1$, así que nunca puede encender ninguna de las 4 alarmas.

Con esas cuatro cuentas salen todas las métricas:

* **Exactitud:** $(7 + 10) / 20 = 17 / 20 = \mathbf{0{,}85}$ (acierta el 85 % de los puntos).
* **Precisión:** $7 / (7 + 0) = 7 / 7 = \mathbf{1{,}00}$ (cuando salta la alarma y dice «fuera», acierta siempre: 100 %).
* **Exhaustividad:** $7 / (7 + 3) = 7 / 10 = \mathbf{0{,}70}$ (solo detecta el 70 % de los puntos que estaban fuera: aquí es donde se ven los 3 que se escapan).
* **F1:** $2 \cdot \dfrac{1{,}00 \cdot 0{,}70}{1{,}00 + 0{,}70} = \dfrac{1{,}40}{1{,}70} \approx \mathbf{0{,}82}$.

*(Fíjate en lo útil que es separar precisión y exhaustividad: el modelo no da ni una sola falsa alarma —precisión `1,00`—, pero deja escapar 3 de cada 10 puntos que están fuera —exhaustividad `0,70`—. Un solo número como «85 % de exactitud» oculta esa asimetría.)*

Con varias clases se calcula la F1 de cada una y se promedia (**F1 macro**); en `Lab2_S1` calcularás todas estas métricas para un clasificador de reseñas.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 7, la última del cuaderno porque reúne lo de todos los bloques. Completarás el `forward` de un MLP (TODO 7.1), la exactitud (TODO 7.2) y el paso de entrenamiento dentro del bucle de épocas y minilotes (TODO 7.3), y verás en una gráfica cómo el MLP supera al modelo lineal y cómo aparece el sobreajuste. Si partes de cero, haz la celda 7 al final, después de las celdas 1 a 6.

### Ruta previa si nunca has estudiado redes neuronales

Este bloque es un resumen. Si los conceptos son nuevos para ti, lee o mira **primero** una explicación más pausada y vuelve después:

1. **Vídeos de 3Blue1Brown sobre redes neuronales**, capítulos 1 a 4 (en inglés, con subtítulos en castellano; alrededor de una hora en total): qué es una red neuronal, cómo aprende con descenso por gradiente y qué hace *backpropagation*, con animaciones muy claras. [3blue1brown.com/topics/neural-networks](https://www.3blue1brown.com/topics/neural-networks) o [en YouTube, con doblaje al castellano](https://youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
2. **Curso intensivo de aprendizaje automático de Google** (*Machine Learning Crash Course*), módulos de regresión lineal, regresión logística, clasificación (incluye exactitud, precisión y exhaustividad), datos (conjuntos de entrenamiento, validación y prueba; sobreajuste) y redes neuronales. Interfaz disponible en español. [developers.google.com/machine-learning/crash-course](https://developers.google.com/machine-learning/crash-course?hl=es)
3. **Apuntes de CC6205 de la Universidad de Chile**, en castellano, capítulos 5 (*Modelos lineales*) y 6 (*Redes neuronales*), si prefieres una exposición escrita con más detalle matemático. [Apuntes en PDF](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf)

Con los vídeos de 3Blue1Brown y este bloque tienes suficiente para seguir; los otros dos son para quien quiera más.

---

## Bloque 0.1: matrices, vectores y comprobación de formas

En PLN casi todos los fallos iniciales al programar no vienen de la teoría, sino de perder la pista de qué representa cada eje de un tensor. Acostúmbrate desde hoy a escribir en un comentario la forma (`shape`) de cada tensor que crees.

### Compatibilidad de dimensiones, lotes y transpuesta

En aprendizaje profundo rara vez procesamos un ejemplo aislado: apilamos $B$ ejemplos por filas formando un **lote** (*batch*). Si tienes un lote de entradas $X$ de forma $(B, d_{\text{in}})$ y una matriz de transformación $W$ de forma $(d_{\text{in}}, d_{\text{out}})$, el producto matricial produce una matriz de forma:

$$(B, d_{\text{in}}) \times (d_{\text{in}}, d_{\text{out}}) \to (B, d_{\text{out}})$$

**Cómo leer esta fórmula.** Cada paréntesis es la **forma** (tamaño) de una matriz, escrita como (filas, columnas):

* **$B$** (*batch*, lote): cuántos ejemplos procesas a la vez. Si pasas 32 frases juntas por la red, $B = 32$.
* **$d_{\text{in}}$** (dimensión de entrada): cuántos números describen cada ejemplo al entrar. Si cada palabra es un vector de 128 números, $d_{\text{in}} = 128$.
* **$d_{\text{out}}$** (dimensión de salida): cuántos números describen cada ejemplo al salir de la capa. Si la capa los resume en 64, $d_{\text{out}} = 64$.
* **$X$**, de forma $(B, d_{\text{in}})$: la tabla de entradas. Cada **fila** es un ejemplo y cada **columna**, una característica.
* **$W$**, de forma $(d_{\text{in}}, d_{\text{out}})$: la matriz de pesos de la capa, lo que la red aprende. Tiene una fila por cada número de entrada y una columna por cada número de salida.
* **$\times$** es el producto de matrices, y **$\to$** indica la forma del resultado: siguen siendo $B$ filas, una por ejemplo, pero ahora cada una tiene $d_{\text{out}}$ números.

**La regla:** dos matrices solo se pueden multiplicar si el número de **columnas** de la primera coincide con el número de **filas** de la segunda. Esa dimensión común ($d_{\text{in}}$) «desaparece» y quedan las de fuera. Con números: $(32, 128) \times (128, 64) \to (32, 64)$; entran 32 ejemplos de 128 números y salen los mismos 32 ejemplos, cada uno con 64.

**Qué le pasa a cada ejemplo:** cada número de salida es una suma ponderada de los $d_{\text{in}}$ números de entrada de ese ejemplo, con los pesos de una columna de $W$; como $W$ tiene $d_{\text{out}}$ columnas, salen $d_{\text{out}}$ números por ejemplo. Los ejemplos del lote **no se mezclan** entre sí: la fila 5 de la salida solo depende de la fila 5 de la entrada. Por eso se puede procesar un lote entero de una vez, lo que en una GPU es mucho más rápido que ir ejemplo a ejemplo.

Las dos dimensiones interiores deben coincidir exactamente. Cuando una matriz está almacenada con las dimensiones al revés, usamos la **transpuesta** ($W^T$, que intercambia filas por columnas) para hacerlas encajar.

**Qué es la transpuesta, con números.** Transponer una matriz convierte sus filas en columnas, sin cambiar ningún
número, solo su colocación:

```
A = [[1, 2, 3],          A.T = [[1, 4],
     [4, 5, 6]]                 [2, 5],
                                [3, 6]]
forma (2, 3)             forma (3, 2)
```

La fila 0 de `A`, `[1, 2, 3]`, pasa a ser la columna 0 de `A.T`, y la fila 1, `[4, 5, 6]`, la columna 1. La forma
se da la vuelta: `(2, 3)` pasa a `(3, 2)`. En PyTorch se escribe `A.T` (o `A.transpose(0, 1)`, que intercambia los
ejes 0 y 1).

* **Ejemplo real en PyTorch (`nn.Linear`):** supón que tienes un lote $X$ de forma `(32, 128)` (32 ejemplos de dimensión 128) y quieres proyectarlo a dimensión 64. Por convención interna, `nn.Linear(128, 64)` guarda su matriz de pesos `weight` con forma `(64, 128)`. El producto $X W$ fallaría (`128` no coincide con `64`), pero transponiendo $W$:

$$X W^T : \quad (32, 128) \times (128, 64) \to (32, 64)$$

**¿Por qué PyTorch guarda los pesos «al revés», `(64, 128)`?** Es una convención: así **cada fila de `weight` son
los 128 pesos de una neurona de salida**, igual que en el Bloque 0.0, donde apilábamos los vectores de pesos de las
neuronas como filas de una matriz. No tienes que hacer nada: `nn.Linear` calcula internamente `x @ weight.T + bias`.
Solo tenlo en cuenta cuando mires `capa.weight.shape` y veas las dos dimensiones en orden inverso al que escribiste
en `nn.Linear(128, 64)`.

Ese mismo encaje mediante transpuesta lo volverás a ver al puntuar la palabra central contra sus candidatas de contexto en Skip-gram y en el producto $QK^T$ de los Transformers.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celdas 1 y 2, en las comprobaciones de forma de `h_matmul` (TODO 1.2) y de `logits` (TODO 2.2).

### Multiplicar por un vector *one-hot* es leer una fila

**El problema.** Una red neuronal solo sabe operar con números. Antes de darle una palabra hay que convertirla en
números.

**La solución: una tabla con un vector por palabra.** Numeramos las palabras del vocabulario (de tamaño $V$) con
índices $0, 1, \dots, V-1$ y guardamos una tabla $W$ con **una fila por palabra** y $D$ columnas. Por ejemplo, con
$V = 5$ palabras y $D = 3$ números por palabra:

| Índice | Palabra | Su fila en $W$ (su vector) |
|---|---|---|
| 0 | rey | (1, 2, −1) |
| 1 | reina | (0, 3, 1) |
| 2 | hombre | (−2, 1, 0) |
| 3 | mujer | (4, −1, 2) |
| 4 | corona | (1, 0, 3) |

$W$ tiene forma $(5, 3)$: 5 filas y 3 columnas. Para obtener el vector de «rey» basta **leer su fila**:
`W[0]` = (1, 2, −1). Es como consultar un diccionario de Python, `vector = tabla["rey"]`. Los números de la tabla no
los escribe nadie a mano: empiezan al azar y la red los **aprende** durante el entrenamiento. Esa tabla aprendida es
un ***embedding***; en el `Lab1` entrenaréis una.

**La misma lectura, escrita como multiplicación.** Para escribir «leer la fila» como una operación matemática,
representamos la palabra con un vector ***one-hot***: tantas posiciones como palabras hay en el vocabulario, todo
ceros salvo un `1` en la posición de esa palabra. «rey» es (1, 0, 0, 0, 0); «reina», (0, 1, 0, 0, 0); «corona»,
(0, 0, 0, 0, 1). Su forma es $(1, V)$, una fila.

Multiplicamos el *one-hot* de «rey» por $W$: las formas encajan, $(1, 5) \times (5, 3) \to (1, 3)$, y sale un vector
de 3 números. Cada uno se obtiene multiplicando el *one-hot*, posición a posición, por una **columna** de $W$ y
sumando:

* 1.º número, con la columna 0 de $W$, (1, 0, −2, 4, 1): $1 \cdot 1 + 0 \cdot 0 + 0 \cdot (-2) + 0 \cdot 4 + 0 \cdot 1 = 1$
* 2.º número, con la columna 1, (2, 3, 1, −1, 0): $1 \cdot 2 + 0 \cdot 3 + 0 \cdot 1 + 0 \cdot (-1) + 0 \cdot 0 = 2$
* 3.º número, con la columna 2, (−1, 1, 0, 2, 3): $1 \cdot (-1) + 0 \cdot 1 + 0 \cdot 0 + 0 \cdot 2 + 0 \cdot 3 = -1$

El resultado, (1, 2, −1), es **exactamente la fila de «rey»**. En cada suma solo sobrevive el término que va
multiplicado por el `1`; los demás se multiplican por `0` y desaparecen. En general, **el `1` en la posición $i$
selecciona la fila $i$**.

**¿Para qué verlo como multiplicación, si leer la fila es más fácil?** Para **entrenar**. La red aprende
ajustando cada número de $W$ según cuánto influye en el resultado, y esa influencia se calcula con derivadas, que
solo existen para fórmulas, no para «buscar en una tabla». En la fórmula se ve enseguida quién influye: los números
de la fila de «rey» van multiplicados por `1` (si cambian, cambia el resultado) y los de las demás filas, por `0`
(no influyen nada). Consecuencia práctica: **al entrenar con una frase que contiene «rey», solo se corrige la fila
de «rey»**. Además, escrita así, la tabla es una capa lineal más («entrada × matriz», como en el apartado
anterior), y PyTorch la entrena con el mismo mecanismo que el resto de la red.

**En la práctica: `nn.Embedding`.** Nadie multiplica de verdad por el *one-hot*: con 50.000 palabras y $D = 300$
serían 15 millones de productos, casi todos por cero, para acabar copiando una fila. `nn.Embedding(V, D)` guarda la
tabla $W$ y, cuando le das el índice $i$ de una palabra, devuelve directamente `W[i]`; PyTorch sabe que eso equivale
a la multiplicación y la entrena como tal. **Se piensa como multiplicación y se calcula como lectura.**

Un detalle de formas: `W[i]` tiene forma `(D,)`, sin dimensión de lote. Si tu código espera `(1, D)`, como sale de
la multiplicación, usa `W[i].unsqueeze(0)`.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 1, TODO 1.1 a 1.3 (la comprobación final verifica que `one-hot @ W` coincide con la fila extraída).

### Producto escalar frente a similitud del coseno

Dados dos vectores $\mathbf{u}, \mathbf{v} \in \mathbb{R}^D$, su **producto escalar** (*dot product*) mide a la vez cuánto apuntan en la misma dirección y cuán largos son:

$$\mathbf{u} \cdot \mathbf{v} = \sum_{k=1}^{D} u_k v_k = \|\mathbf{u}\| \, \|\mathbf{v}\| \cos(\theta)$$

donde $\|\mathbf{u}\| = \sqrt{\sum_k u_k^2}$ es la norma euclídea (longitud) del vector y $\theta$ es el ángulo entre ambos. Si dividimos por las longitudes, eliminamos el efecto de la magnitud y obtenemos la **similitud del coseno**, siempre acotada en el intervalo $[-1, 1]$:

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \, \|\mathbf{v}\|}$$

**Cómo leer el resultado del coseno:**

* **Cerca de 1:** los dos vectores apuntan casi en la misma dirección (en *embeddings*: palabras que aparecen en
  contextos parecidos).
* **Cerca de 0:** son casi perpendiculares; no tienen nada en común.
* **Cerca de −1:** apuntan en direcciones opuestas.

**¿Por qué no basta con el producto escalar?** Porque también crece con la **longitud** de los vectores, y en un
*embedding* la longitud puede depender de cosas ajenas al significado, como lo frecuente que es una palabra en el
corpus. Con el producto escalar, un vector muy largo parecería «similar» a casi todo. El coseno divide por las dos
longitudes y se queda solo con la dirección, como muestra este ejemplo:

* **Comprobación numérica:** toma $\mathbf{u} = [3, 4]$ (norma $5$) y $\mathbf{v} = [4, 3]$ (norma $5$).
  * Producto escalar: $\mathbf{u} \cdot \mathbf{v} = 3 \cdot 4 + 4 \cdot 3 = 24$.
  * Similitud del coseno: $\cos(\mathbf{u}, \mathbf{v}) = \frac{24}{5 \cdot 5} = 0{,}96$.
  * Ahora triplica la longitud de $\mathbf{v}$ sin cambiar su dirección: $\mathbf{v}' = 3\mathbf{v} = [12, 9]$ (norma $15$).
    * El producto escalar se multiplica por 3: $\mathbf{u} \cdot \mathbf{v}' = 3 \cdot 12 + 4 \cdot 9 = 72$.
    * La similitud del coseno **no cambia**: $\cos(\mathbf{u}, \mathbf{v}') = \frac{72}{5 \cdot 15} = 0{,}96$.

En el Tema 1 usarás la similitud del coseno para buscar palabras vecinas y resolver analogías porque te interesa comparar **orientaciones semánticas** sin que la norma del vector influya directamente en la comparación.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 2, TODO 2.1.

### Difusión (*broadcasting*) y reducciones por eje

**El problema.** En los laboratorios hay que combinar continuamente tensores de formas distintas: dividir cada
fila de una matriz por su longitud, poner a cero las posiciones de relleno de un lote, aplicar la misma máscara a
todas las cabezas de atención… Con bucles `for` sería lento y fácil de equivocar. PyTorch lo hace en una línea con
dos herramientas: **reducir por un eje** y la **difusión**.

**Reducciones por eje: resumir filas o columnas.** Toma esta matriz de forma `(2, 3)`, 2 filas y 3 columnas:

```
M = [[1, 2, 3],
     [4, 5, 6]]
```

El eje 0 son las **filas** y el eje 1, las **columnas** (primero filas, luego columnas, como en la forma `(2, 3)`).
El eje que indicas en `dim` es el que **se suma y desaparece**:

* `M.sum(dim=0)` colapsa el eje de las **filas**: suma las dos filas entre sí, `[1, 2, 3] + [4, 5, 6]`, y queda
  **un número por columna**: `[5, 7, 9]`, forma `(3,)`.
* `M.sum(dim=1)` colapsa el eje de las **columnas**: suma los tres números de cada fila, `1 + 2 + 3` y `4 + 5 + 6`,
  y queda **un número por fila**: `[6, 15]`, forma `(2,)`.
**`keepdim=False` frente a `keepdim=True`: los mismos números, otra forma.** `keepdim` no cambia *qué* se suma ni
el resultado numérico; solo cambia *cómo te lo devuelve*:

* `M.sum(dim=1)` (es lo mismo que `keepdim=False`, el valor por defecto) devuelve un vector **plano**, forma `(2,)`:

  ```
  [6, 15]
  ```

* `M.sum(dim=1, keepdim=True)` devuelve **los mismos dos números, pero colocados en columna**, forma `(2, 1)`:
  2 filas y 1 columna.

  ```
  [[6],
   [15]]
  ```

Piensa en una hoja de cálculo: `[6, 15]` es una lista suelta de números; `[[6], [15]]` es una **columna** con una
celda por cada fila de `M`. El contenido es idéntico, pero la columna «recuerda» que cada número pertenece a una
fila concreta de `M`. Dicho en términos de formas: `keepdim=True` **conserva el eje que has sumado**, aunque ahora
mida `1`, en lugar de quitarlo. Parece un detalle sin importancia, pero decide si la operación siguiente funciona o
falla, como verás enseguida en la difusión.

La regla: el eje que indicas **se colapsa y desaparece** de la forma; con `keepdim=True` se queda con tamaño `1`.
Igual con `x.mean(dim=k)` o `torch.linalg.norm(x, dim=k)`, y con más ejes: un tensor `(B, T, d)` sumado con `dim=1`
queda `(B, d)`, o `(B, 1, d)` con `keepdim=True`. NumPy hace lo mismo, pero el argumento se llama `axis`.

**Difusión: operar con formas distintas sin escribir bucles.** Queremos que cada fila de `M` sume 1, dividiéndola por
su propia suma:

```
M / M.sum(dim=1, keepdim=True)      # (2, 3) / (2, 1)
```

La columna `[[6], [15]]` se **«estira»** a lo ancho, como si fuera `[[6, 6, 6], [15, 15, 15]]` (sin copiar memoria
de verdad), y se divide elemento a elemento:

```
[[1/6,  2/6,  3/6 ],
 [4/15, 5/15, 6/15]]                # forma (2, 3): cada fila suma 1
```

Para decidir si dos formas encajan, PyTorch sigue dos reglas:
1. **Alinea las formas por la derecha** y, si a una le faltan ejes, se los añade a la izquierda con tamaño `1`.
2. **En cada eje, los dos tamaños tienen que coincidir o uno de ellos valer `1`.** El que vale `1` se estira.

Aplicadas a dos casos:

| Operación | Alineadas por la derecha | Eje a eje | Resultado |
| :--- | :--- | :--- | :--- |
| `(2, 3) / (2, 1)` | `(2, 3)` y `(2, 1)` | 3 y 1 → se estira el 1 · 2 y 2 → coinciden | `(2, 3)` ✓ |
| `(2, 3) / (2,)`, sin `keepdim` | `(2, 3)` y `(1, 2)` | 3 y 2 → ni coinciden ni hay un 1 | **error** |

**Por qué `keepdim=True` importa tanto, visto con el mismo ejemplo.** Queremos dividir la fila 1 de `M` entre 6 y
la fila 2 entre 15:

* **Con `keepdim=True`:** `M / [[6], [15]]`, es decir, `(2, 3) / (2, 1)`. La columna tiene un número por cada fila de
  `M`, así que se estira a lo ancho y cada fila se divide por **su** número. Funciona y da el resultado que
  queríamos.
* **Con `keepdim=False`:** `M / [6, 15]`, es decir, `(2, 3) / (2,)`. PyTorch alinea por la derecha y coloca el
  vector **como si fuera una fila**, frente a las **columnas** de `M`. Pero `M` tiene 3 columnas y el vector, 2
  números: no encajan y da error. PyTorch avisa con un mensaje del tipo *«The size of tensor a must match the size
  of tensor b»*: es la difusión diciéndote que las formas no encajan.

Y hay un caso peor que el error: si la matriz fuera **cuadrada** (por ejemplo, 3 × 3), el vector de 3 sumas sí
encajaría con las 3 columnas, así que **no habría ningún error**… pero dividiría **cada columna** por un número, en
lugar de cada fila por el suyo. El resultado sería incorrecto y nada te avisaría.

**Regla práctica:** si vas a usar una suma, una media o una norma para operar después con el tensor original
(normalizar, centrar, dividir por la longitud…), pon **`keepdim=True`**: así el resultado queda «en su sitio», un
valor por fila, y la difusión lo reparte bien. Si solo quieres los números para mirarlos, imprimirlos o guardarlos,
`keepdim=False` está bien.

Estos son los casos que verás en los laboratorios:

| Operación | Formas | Resultado | Dónde la verás |
| :--- | :--- | :--- | :--- |
| Normalizar filas | `(V, D) / (V, 1)` | `(V, D)` | Vecinos y analogías en `Lab1_S2` |
| Aplicar una máscara de tokens reales | `(B, T, d) * (B, T, 1)` | `(B, T, d)` | Media que ignora el relleno en `Lab2_S1` |
| Dividir cada ejemplo por su longitud | `(B, d) / (B, 1)` | `(B, d)` | `Lab2_S1` |
| Máscara causal sobre un lote de atenciones | `(B, nh, T, T)` con `(T, T)` | `(B, nh, T, T)` | `Lab3_S1` y `Lab3_S2` |

* **El error silencioso clásico:** a veces las formas encajan **sin que tú quisieras**, y entonces no hay error.
  Con `a = [1, 2, 3]`, forma `(3,)`, y `b = [[10], [20], [30]]`, forma `(3, 1)`, esperarías `a + b = [11, 22, 33]`.
  Pero `(3,)` se alinea como `(1, 3)`, los dos se estiran y sale una matriz `(3, 3)`:

  ```
  [[11, 12, 13],
   [21, 22, 23],
   [31, 32, 33]]
  ```

  El programa no se detiene, y todo lo que venga después arrastrará esa forma equivocada. Cuando una forma te
  sorprenda, imprímela (`print(x.shape)`).

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 5, TODO 5.1 (normalizar filas y comparar con todas a la vez), 5.2 (media enmascarada) y 5.3 (predecir la forma de `(B,) + (B, 1)`).

---

## Bloque 0.2: de *logits* a probabilidades (*softmax* estable)

Una capa lineal devuelve un vector de puntuaciones reales sin acotar llamado vector de ***logits*** $\mathbf{z} = [z_1, z_2, \dots, z_V]$. Pueden ser negativos, positivos o enormes. Para interpretarlos como una distribución de probabilidad sobre el vocabulario aplicamos la función ***softmax***:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

**Cómo leer la fórmula:** a cada *logit* $z_i$ le aplicas la exponencial $e^{z_i}$ (un número siempre positivo) y
divides por la suma de todas las exponenciales, para que el total sea `1`.

**Ejemplo paso a paso** con tres clases y $\mathbf{z} = [1, 2, 3]$:

| Clase | *Logit* $z_i$ | $e^{z_i}$ | $e^{z_i}$ dividido por la suma ($30{,}193$) |
| :--- | :--- | :--- | :--- |
| 0 | 1 | 2,718 | **0,090** |
| 1 | 2 | 7,389 | **0,245** |
| 2 | 3 | 20,086 | **0,665** |

Las tres probabilidades suman `1`, y la clase con el *logit* más alto se lleva la mayor parte. Fíjate en que la
diferencia se agranda: el *logit* 3 no es «el triple» que el 1, pero su probabilidad es unas 7 veces mayor
($e^{3-1} = e^2 \approx 7{,}4$). Lo que cuenta en *softmax* son las **diferencias** entre *logits*.

**¿Por qué la exponencial y no dividir directamente por la suma?** Porque los *logits* pueden ser negativos. Con
$\mathbf{z} = [-1, 2]$, dividir por la suma ($1$) daría $[-1, 2]$: ni están entre 0 y 1 ni una «probabilidad» puede
ser negativa. La exponencial convierte cualquier número real en uno positivo y conserva el orden.

Propiedades esenciales:
1. Como $e^x$ es estrictamente positivo para cualquier número real, **ninguna probabilidad es negativa ni exactamente cero** en matemáticas puras.
2. Todas las salidas suman exactamente `1`.
3. Mantiene el orden: a mayor *logit*, mayor probabilidad.

### Invariancia por traslación y estabilidad numérica

En aritmética de punto flotante (`float32`), $e^{100}$ es ya inmenso y $e^{1000}$ se desborda y pasa a valer `inf`, produciendo `inf / inf = NaN`. Para evitarlo, aprovechamos que restar la misma constante $c$ a todos los *logits* **no cambia en absoluto el resultado matemático** (no es una aproximación):

$$\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c} e^{z_i}}{e^{-c} \sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Si elegimos $c = \max(\mathbf{z})$, el mayor exponente pasa a ser $0$ ($e^0 = 1$) y todos los demás son negativos o cero, así que nunca habrá desbordamiento. Ojo: esto **no** estandariza los *logits* (no fuerza media `0` ni varianza `1`).

* **Ejemplo numérico:** para $\mathbf{z} = [1000, 1002, 1000]$, restamos $\max(\mathbf{z}) = 1002$ y obtenemos $[-2, 0, -2]$.
  * Exponenciales: $[e^{-2},\, e^0,\, e^{-2}] \approx [0{,}1353,\, 1{,}0000,\, 0{,}1353]$ (suma $= 1{,}2707$).
  * Probabilidades (redondeadas a cuatro decimales): $[0{,}1065,\, 0{,}7870,\, 0{,}1065]$.

```python
import torch
import torch.nn.functional as F

def softmax_estable(z: torch.Tensor) -> torch.Tensor:
    # keepdim=True mantiene (..., 1) para que la resta y la división se propaguen bien
    max_z = z.max(dim=-1, keepdim=True).values
    exp_z = torch.exp(z - max_z)
    return exp_z / exp_z.sum(dim=-1, keepdim=True)

z = torch.tensor([[1000.0, 1002.0, 1000.0]])  # (1, 3)
print(softmax_estable(z))                     # [[0.1065, 0.7870, 0.1065]]
assert torch.allclose(softmax_estable(z), F.softmax(z, dim=-1))
```

**Qué significa `dim=-1`:** en Python, el índice `-1` es «el último». Aquí indica el **último eje**, el de las
clases: el máximo y la suma se calculan **dentro de cada fila** de *logits*, una distribución por ejemplo. Así la
misma función sirve para un vector `(V,)`, un lote `(B, V)` o un lote de secuencias `(B, T, V)`, sin cambiar nada.
Y `keepdim=True` deja el máximo y la suma como una columna, para que la resta y la división se difundan bien, como
viste en el Bloque 0.1.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 2, TODO 2.3 (la última comprobación prueba tu *softmax* con *logits* muy grandes).

### El efecto de escalar (multiplicar o dividir) los *logits*

*Softmax* es invariante a **sumar** una constante, pero **muy sensible a multiplicar o dividir** por una constante positiva:

| Vector de *logits* | Operación aplicada | Salida de *softmax* | Efecto visual |
| :--- | :--- | :--- | :--- |
| $[1,\, 2]$ | Base | $[0{,}27,\, 0{,}73]$ | Distribución moderada |
| $[10,\, 20]$ | Multiplicar por $10$ | $[0{,}00005,\, 0{,}99995]$ | Muy concentrada («picuda») |
| $[0{,}2,\, 0{,}4]$ | Dividir entre $5$ | $[0{,}45,\, 0{,}55]$ | Mucho más plana |

**Por qué pasa esto:** *softmax* depende de las **diferencias** entre *logits*. En $[1, 2]$ la diferencia es 1, y la
segunda clase es $e^1 \approx 2{,}7$ veces más probable que la primera. Al multiplicar por 10, la diferencia pasa a
10, y la segunda clase es $e^{10} \approx 22.000$ veces más probable: prácticamente se lo lleva todo. Al dividir
entre 5, la diferencia se queda en $0{,}2$, y la ventaja es solo $e^{0{,}2} \approx 1{,}2$ veces: casi un empate.

Quédate con esta intuición: en los Temas 3 y 4 reaparecerá dos veces —al dividir el producto $QK^T$ por $\sqrt{d_k}$ para evitar que *softmax* se sature con gradientes diminutos, y al ajustar la **temperatura** $T$ al generar texto con un LLM—.

> 🧪 **Sin ejercicio en el cuaderno:** lo pondrás en práctica con la temperatura de muestreo en `Lab2_S2` y con la división por $\sqrt{d_k}$ en `Lab3_S1`.

---

## Bloque 0.3: medir el error (entropía cruzada en PyTorch)

Predecir una palabra de contexto (en Word2Vec) o la siguiente palabra de una frase (en un modelo de lenguaje) es un problema de **clasificación multiclase** con $V$ clases posibles. Si el modelo produce probabilidades $\mathbf{p} = \text{softmax}(\mathbf{z})$ y la palabra correcta tiene índice $y$, la pérdida de **entropía cruzada** (*cross-entropy loss*) para ese ejemplo se reduce a:

$$L = -\ln(p_y)$$

Como $p_y \in (0, 1]$, su logaritmo natural es negativo o cero, de modo que el signo menos delante garantiza una pérdida **siempre mayor o igual que cero** ($L \ge 0$). Cuanto mayor es la probabilidad asignada a la clase correcta, menor es la pérdida:

| Probabilidad asignada a la palabra correcta ($p_y$) | Pérdida $L = -\ln(p_y)$ | Interpretación |
| :--- | :--- | :--- |
| $0{,}99$ | $0{,}01$ | Acierto con alta confianza (casi sin corrección) |
| $0{,}50$ | $0{,}69$ | Duda equilibrada |
| $0{,}10$ | $2{,}30$ | Error claro |
| $0{,}01$ | $4{,}61$ | Confianza alta en clases erróneas: castigo muy fuerte |

El castigo logarítmico es deliberadamente asimétrico: al acercarse $p_y$ a cero, la pérdida se dispara hacia $+\infty$, así que los errores cometidos con mucha seguridad son los que más se castigan.

### El contrato estricto de `CrossEntropyLoss` en PyTorch

Este es el error silencioso más habitual en los primeros laboratorios: en PyTorch, tanto `nn.CrossEntropyLoss()` como `F.cross_entropy(logits, targets)` aplican **`LogSoftmax` internamente** (es más estable que calcular *softmax* y luego el logaritmo por separado).

Por tanto, en esta asignatura seguiremos dos reglas:
1. **Primer argumento (`logits`):** pasa **siempre los *logits* crudos** de forma `(B, V)`. Si les aplicas `F.softmax` antes, PyTorch aplicará *softmax* dos veces sin lanzar error, aplanando la distribución y falseando tanto la pérdida como los gradientes.
2. **Segundo argumento (`targets`):** pasa un vector de **índices enteros** (`dtype=torch.long`) de forma `(B,)` con la clase correcta de cada ejemplo. PyTorch también admite probabilidades por clase en `float` de forma `(B, V)` (incluido un *one-hot* convertido a `float`), pero en el curso usaremos siempre índices. Un *one-hot* de enteros (`long`) da error.

```python
logits = torch.tensor([[0.5, 2.0, -1.0]])       # (1, 3) logits crudos
targets = torch.tensor([1], dtype=torch.long)   # (1,) índice de la clase correcta

# CORRECTO: pasamos logits crudos
loss_ok = F.cross_entropy(logits, targets)

# ERROR SILENCIOSO: pasar probabilidades provoca doble softmax
probs = F.softmax(logits, dim=-1)
loss_mal = F.cross_entropy(probs, targets)

print(f"Correcta: {loss_ok.item():.4f} | Doble softmax (mal): {loss_mal.item():.4f}")
```

* **Nota para `Lab1_S1` (*negative sampling*):** cuando el problema no sea elegir 1 palabra entre $V$ clases, sino decidir si un par `(palabra_central, palabra_candidata)` es positivo (`1`) o negativo (`0`), usarás clasificación binaria con la **sigmoide logarítmica**, `F.logsigmoid`: la pérdida de cada par es `-F.logsigmoid(logit)` para los positivos y `-F.logsigmoid(-logit)` para los negativos (es lo mismo que calcula `nn.BCEWithLogitsLoss()`). La regla es idéntica: se trabaja con el **logit crudo** (antes de la sigmoide), nunca con una probabilidad.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 3, TODO 3.1 (la pérdida a mano), 3.2 (con `F.cross_entropy`) y 3.3 (el error de pasarle probabilidades).

### De la entropía cruzada a `gather`: el logaritmo de la probabilidad (log-probabilidad) de la clase correcta

La entropía cruzada es, literalmente, **menos el logaritmo de la probabilidad de la clase correcta**:

$$
L = -\ln p_y = -\text{log-softmax}(\mathbf{z})_y
$$

Para un único ejemplo basta con indexar, pero cuando tienes una **secuencia** de $T$ posiciones (*logits* de forma `(T, V)` y un token correcto distinto en cada posición, forma `(T,)`) necesitas sacar, de cada fila, la columna de su token. Eso es lo que hace `gather`:

```python
logp = F.log_softmax(logits, dim=-1)                        # (T, V): log-probabilidades
logp_tokens = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1) # (T, 1) -> (T,)
logp_secuencia = logp_tokens.sum()                           # log p(secuencia completa)
```

**Ejemplo con números.** Una secuencia de $T = 3$ posiciones y un vocabulario de $V = 4$ *tokens*. Para verlo
mejor, usamos probabilidades en lugar de log-probabilidades (la idea es idéntica). El modelo da una fila de
probabilidades por posición, y los *tokens* correctos son `ids = [1, 0, 3]`:

```
              token 0  token 1  token 2  token 3    token correcto   se toma
posición 0:  [ 0.10,    0.60,    0.20,    0.10 ]    ids[0] = 1   →   0.60
posición 1:  [ 0.70,    0.10,    0.10,    0.10 ]    ids[1] = 0   →   0.70
posición 2:  [ 0.25,    0.25,    0.25,    0.25 ]    ids[2] = 3   →   0.25
```

`gather` hace justo eso: **de cada fila, saca la columna que indica su índice**. Con log-probabilidades, los tres
valores son $\ln 0{,}60 \approx -0{,}51$, $\ln 0{,}70 \approx -0{,}36$ y $\ln 0{,}25 \approx -1{,}39$, y su suma,
$-2{,}25$.

**¿Por qué sumar logaritmos?** La probabilidad de la secuencia completa es el **producto** de las probabilidades de
cada *token*: $0{,}60 \cdot 0{,}70 \cdot 0{,}25 = 0{,}105$. Y el logaritmo convierte productos en sumas:
$\ln 0{,}105 \approx -2{,}25$, el mismo número. Se trabaja con la suma de logaritmos porque, en una respuesta de
cientos de *tokens*, el producto sería un número tan diminuto que el ordenador lo redondearía a cero.

**Por qué `unsqueeze(-1)` y `squeeze(-1)`:** `ids = [1, 0, 3]` tiene forma `(3,)`; `ids.unsqueeze(-1)` lo convierte
en la columna `[[1], [0], [3]]`, forma `(3, 1)`: **un índice en cada fila**, la misma idea que `keepdim=True`.
`gather` devuelve también una columna, `[[-0.51], [-0.36], [-1.39]]`, y `squeeze(-1)` le quita ese eje de tamaño 1
para dejarla plana, `[-0.51, -0.36, -1.39]`, forma `(3,)`.

* `gather(-1, indices)` toma, en el último eje, la posición que indica cada índice. Exige que `indices` tenga **el mismo número de ejes** que el tensor: por eso `ids` `(T,)` pasa a `(T, 1)` con `unsqueeze(-1)`, y el resultado `(T, 1)` vuelve a `(T,)` con `squeeze(-1)`.
* La suma de `logp_tokens` es **menos la entropía cruzada sumada**: `-F.cross_entropy(logits, ids, reduction="sum")`.
* Usa `F.log_softmax` y no `torch.log(F.softmax(...))`: da lo mismo matemáticamente, pero es más estable cuando las probabilidades son diminutas.

Lo necesitarás en `Lab5_S3`, para calcular la log-probabilidad de una respuesta completa (la base del alineamiento con DPO). En `Lab6` verás la misma idea con `F.cross_entropy(..., reduction="sum")`: la pérdida sumada sobre una secuencia es menos su log-probabilidad, y sirve para estudiar contaminación y memorización.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 3, TODO 3.4.

---

## Bloque 0.4: gradiente, regla de la cadena y *backpropagation*

Entrenar una red consiste en ajustar sus matrices de pesos para que la pérdida $L$ baje. Para saber en qué dirección mover cada parámetro $w$, calculamos su derivada parcial $\frac{\partial L}{\partial w}$, que mide la **sensibilidad** de la pérdida ante un cambio mínimo en $w$:

* Si $\frac{\partial L}{\partial w}$ es **positiva**, subir $w$ hace subir el error $\to$ debemos **restar** a $w$.
* Si $\frac{\partial L}{\partial w}$ es **negativa**, subir $w$ hace bajar el error $\to$ debemos **sumar** a $w$.

Ambas situaciones se resumen en una única regla de **descenso por gradiente** con tasa de aprendizaje $\eta$ (un número pequeño positivo, por ejemplo $0{,}1$ o $0{,}001$):

$$w_{\text{nuevo}} = w - \eta \, \frac{\partial L}{\partial w}$$

Por ejemplo, si $\frac{\partial L}{\partial w} = +2{,}5$ y $\eta = 0{,}1$, actualizamos $w_{\text{nuevo}} = w - 0{,}1 \cdot 2{,}5 = w - 0{,}25$. La actualización modifica el peso de forma incremental (si sumáramos el gradiente haríamos *ascenso*, empeorando la pérdida). Si $\eta$ es demasiado grande, la actualización se pasa de largo y la pérdida oscila o diverge; si es demasiado pequeña, el aprendizaje avanza a paso de tortuga.

### Ejemplo numérico completo de *backpropagation* en 3 nodos

Para desmitificar qué hace `loss.backward()`, vamos a recorrer a mano un grafo mínimo de tres operaciones encadenadas: una capa lineal, una activación sigmoide $\sigma(z) = \frac{1}{1 + e^{-z}}$ y una pérdida logarítmica para etiqueta positiva ($y = 1$):

$$z = w \cdot x + b \quad \xrightarrow{\;\sigma\;} \quad p = \sigma(z) \quad \xrightarrow{\;-\ln\;} \quad L = -\ln(p)$$

Fijemos valores iniciales concretos: entrada $x = 2{,}0$, peso $w = 0{,}5$, sesgo $b = -1{,}0$ y tasa de aprendizaje $\eta = 0{,}1$.

#### Qué queremos conseguir

El ejemplo parte de un dato cuya etiqueta es **positiva** ($y = 1$): sabemos que pertenece a la clase 1, como el correo B del filtro de *spam* del Bloque 0.0, que sí era *spam*. El modelo devuelve $p$, la probabilidad que **él** asigna a que el dato sea de la clase 1. Lo ideal sería que estuviera completamente seguro de la respuesta correcta: **el objetivo es que $p$ llegue a 1**.

La pérdida $L = -\ln(p)$ mide lo lejos que está de ese ideal, así que acercar $p$ a 1 es lo mismo que acercar $L$ a 0:

| Probabilidad $p$ que da el modelo | Pérdida $L = -\ln(p)$ | Lectura |
| :--- | :--- | :--- |
| 0,5 (punto de partida de este ejemplo) | 0,6931 | Duda al 50 %: no sabe nada |
| 0,5622 (tras el paso de este ejemplo) | 0,5759 | Algo más seguro de la respuesta correcta |
| 0,9 | 0,105 | Bastante seguro |
| 0,99 | 0,010 | Casi perfecto |
| **1 (objetivo)** | **0** | Perfecto |

El ejemplo da **un solo paso** y comprueba que va en la dirección buena: $p$ sube de 0,5 a 0,56 y $L$ baja de 0,69 a 0,58. Repitiendo el paso muchas veces, $p$ seguiría subiendo hacia 1 y $L$ bajando hacia 0, aunque sin llegar nunca a ellos del todo.

**Ojo: no hay un valor objetivo para $w$ y $b$.** El objetivo está en $p$, no en los pesos. Con $x = 2$, sirve cualquier combinación que haga grande $z = w \cdot 2 + b$: por ejemplo, con $z = 5$, $p = \sigma(5) \approx 0{,}993$. Por eso las derivadas que calcularemos salen negativas, y el descenso por gradiente **sube** $w$ y $b$. El gradiente no dice «a qué valor ir», sino **hacia dónde moverse para que la pérdida baje**.

#### 1. Paso hacia delante (*forward*)
1. **Nodo lineal:** $z = 0{,}5 \cdot 2{,}0 + (-1{,}0) = 0{,}0$
2. **Nodo sigmoide:** $p = \sigma(0{,}0) = \frac{1}{1 + e^0} = \frac{1}{2} = 0{,}5$
3. **Nodo de pérdida:** $L = -\ln(0{,}5) = \ln(2) \approx 0{,}6931$

#### 2. Paso hacia atrás (*backward* mediante regla de la cadena)
Vamos propagando el gradiente desde $L$ hacia atrás multiplicando las derivadas locales de cada nodo:

1. **Derivada de la pérdida respecto a $p$:**
   $$\frac{\partial L}{\partial p} = -\frac{1}{p} = -\frac{1}{0{,}5} = -2{,}0$$
2. **Derivada de la sigmoide respecto a $z$:** $\frac{\partial p}{\partial z} = \sigma^{\prime}(z) = \sigma(z)(1 - \sigma(z)) = p(1 - p) = 0,5 \cdot (1 - 0,5) = 0,25$

   Encadenamos los dos primeros nodos: $\frac{\partial L}{\partial z} = \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial z} = (-2,0) \cdot 0,25 = -0,5$
3. **Derivadas del nodo lineal respecto a $w$ y $b$** ($\frac{\partial z}{\partial w} = x = 2{,}0$ y $\frac{\partial z}{\partial b} = 1{,}0$):
   $$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial w} = (-0{,}5) \cdot 2{,}0 = -1{,}0$$
   $$\frac{\partial L}{\partial b} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial b} = (-0{,}5) \cdot 1{,}0 = -0{,}5$$

#### 3. Actualización de parámetros ($\eta = 0{,}1$)
$$w_{\text{nuevo}} = 0{,}5 - 0{,}1 \cdot (-1{,}0) = 0{,}60$$
$$b_{\text{nuevo}} = -1{,}0 - 0{,}1 \cdot (-0{,}5) = -0{,}95$$

#### 4. Comprobación del siguiente paso *forward*
* $z_{\text{nuevo}} = 0{,}60 \cdot 2{,}0 + (-0{,}95) = 0{,}25$
* $p_{\text{nuevo}} = \sigma(0{,}25) = \frac{1}{1 + e^{-0{,}25}} \approx 0{,}5622$ (sube desde $0{,}5000$)
* $L_{\text{nuevo}} = -\ln(0{,}5622) \approx 0{,}5759$ (baja desde $0{,}6931$)

Comprobación exacta en 10 líneas de PyTorch:

```python
x = torch.tensor(2.0)
w = torch.tensor(0.5, requires_grad=True)
b = torch.tensor(-1.0, requires_grad=True)

z = w * x + b          # 0.0
p = torch.sigmoid(z)   # 0.5
loss = -torch.log(p)   # 0.6931
loss.backward()

print(f"dL/dw = {w.grad.item():.2f}, dL/db = {b.grad.item():.2f}")  # -1.00, -0.50
```

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 4, TODO 4.1 (`backward`) y 4.2 (actualización de los pesos), con el mismo esquema aplicado a un modelo de *embeddings*.

### Gradientes dispersos en tablas de *embeddings*

Supón ahora el modelo mínimo de `Lab0`: extraes una única fila `h = W[i]` de una matriz de *embeddings* $W$ de forma `(V, D)`, la proyectas con `logits = h @ U` y calculas `L = F.cross_entropy(logits, target)`.

La indexación `W[i]` es totalmente diferenciable en PyTorch (mantiene intacto el grafo de `autograd`). Al llamar a `L.backward()`, el gradiente fluye por la regla de la cadena desde `L` hacia `U`, de ahí hacia `h` y finalmente hacia `W`. Como las filas $j \neq i$ **no participaron en el cálculo de `h`**, su derivada parcial respecto a `L` es exactamente cero: en `W.grad`, **únicamente la fila $i$ consultada puede tener valores distintos de cero**. En `Lab1_S1` verás que, por esta misma propiedad, en cada lote de Skip-gram solo reciben gradiente distinto de cero los vectores de las palabras que aparecen en él. Ojo: eso no significa que las demás filas se queden quietas. Con `SGD` sí, pero `Adam` guarda una media de los gradientes de pasos anteriores (su «momento») y puede seguir moviendo una fila aunque su gradiente actual sea cero.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 4, en la comprobación «Solo la fila consultada debería recibir gradiente».

### Anatomía del bucle de entrenamiento en PyTorch

Todo el entrenamiento que escribirás en la asignatura sigue siempre estas cinco líneas (ya sea con un optimizador como `Adam` o actualizando pesos a mano dentro de `with torch.no_grad():` para no registrar la propia actualización en el grafo):

```python
for x_batch, y_batch in dataloader:
    optimizer.zero_grad()               # 1. Limpia los gradientes del paso anterior
    logits = modelo(x_batch)            # 2. Paso forward -> logits crudos
    loss = criterion(logits, y_batch)   # 3. Calcula la pérdida escalar
    loss.backward()                     # 4. Calcula y ACUMULA gradientes en .grad
    optimizer.step()                    # 5. Actualiza los pesos usando .grad
```

* **Por qué no puedes olvidar `optimizer.zero_grad()`:** PyTorch **nunca sobrescribe** `.grad` al llamar a `backward()`, ni `optimizer.step()` lo limpia. En su lugar, cada `backward()` **suma** el nuevo gradiente al que ya había guardado (una característica útil cuando se acumulan gradientes a propósito para simular lotes grandes). Si olvidas `zero_grad()`, el programa no lanza ningún error, pero los gradientes de lotes antiguos se van sumando en silencio y el entrenamiento se distorsiona o diverge.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 4, en la puesta a cero de los gradientes y en la comprobación final, que verifica que dos `backward()` seguidos sin ponerlos a cero acumulan el doble.

---

## Bloque 0.5: del cálculo suelto a un modelo (`nn.Module` y el optimizador)

**La idea, sin código.** Recuerda las «ruedas» del Bloque 0.0: los pesos de un modelo son como las ruedas de un ecualizador, y entrenar es girarlas un poco cada vez en la dirección que hace bajar la pérdida. Hasta ahora has tenido **dos** bloques de ruedas (los tensores `W` y `U` de la celda 4) y los has girado tú, a mano, uno por uno: calcular cuánto hay que girarlos (el gradiente), girarlos y volver a poner el contador a cero para el paso siguiente.

Ahora imagina la mesa de mezclas de un estudio de grabación, con cientos de controles. Nadie los gira uno a uno: la mesa los tiene todos **montados y etiquetados en un mismo panel**, y un sistema automático puede moverlos todos a la vez con la misma regla. Tu mini-GPT de `Lab4` es esa mesa: tiene 40 bloques de ruedas y unos 344.000 números que ajustar. En PyTorch:

* **`nn.Module` es el panel:** una clase donde montas las piezas del modelo (las capas) y que lleva la cuenta de todas sus ruedas, sin que tengas que apuntarlas tú.
* **El optimizador es el sistema automático:** recibe la lista completa de ruedas del panel (`modelo.parameters()`) y, en cada paso, las gira todas según su gradiente (`opt.step()`) y pone todos los contadores a cero (`opt.zero_grad()`).

Con el ejemplo concreto del cuaderno: en la celda 4 das un paso de entrenamiento para que el modelo, al ver «rey», prediga mejor «corona» (el par «rey» → «corona»). Para ello usa dos tablas de números: `W`, con un vector por palabra, y `U`, que convierte ese vector en una puntuación para cada palabra del vocabulario. La celda 6 hace **exactamente el mismo cálculo**; lo único que cambia es **quién lleva la cuenta de las tablas y quién las actualiza**: tú, a mano, o la clase y el optimizador. Veámoslo en código.

**El punto de partida: entrenar a mano.** En la celda 4 del cuaderno entrenas un modelo con dos tensores de pesos, `W` (la tabla de *embeddings*) y `U` (la matriz de salida), y lo haces todo tú. En esquema:

```python
W = torch.randn(V, D, requires_grad=True)   # 1. crear CADA tensor de pesos
U = torch.randn(D, V, requires_grad=True)

logits = W[idx] @ U                         # 2. escribir el cálculo
loss = F.cross_entropy(logits, target)
loss.backward()

with torch.no_grad():                       # 3. actualizar CADA tensor
    W -= lr * W.grad
    U -= lr * U.grad
W.grad.zero_()                              # 4. y vaciar CADA gradiente
U.grad.zero_()
```

**El problema: los modelos de verdad tienen muchos más tensores.** Con dos es manejable, pero piensa en los que vas a construir:

* el Skip-gram de `Lab1_S1`: 2 tablas de *embeddings*;
* el clasificador de `Lab2_S1`: un *embedding*, una LSTM (con 4 tensores de pesos) y una capa lineal;
* el mini-GPT de `Lab4`: 40 tensores de pesos, con unos 344.000 parámetros en total.

Crear, actualizar, vaciar, mover a la GPU y guardar en disco 40 tensores uno por uno sería larguísimo, y es muy fácil olvidar alguno. Y si olvidas actualizar uno, ese peso se queda congelado **sin que ningún error te avise**: el modelo simplemente aprende peor.

**La solución: agrupar el modelo en una clase.** PyTorch ofrece `nn.Module`. Escribes el modelo como una clase que hereda de él: en `__init__` creas las capas (cada una trae sus propios pesos) y en `forward` escribes el cálculo. PyTorch **registra automáticamente** todos los pesos de todas las capas, y a partir de ahí basta una línea para actualizarlos todos (`opt.step()`), vaciar todos sus gradientes (`opt.zero_grad()`) o moverlos todos a la GPU (`modelo.to(device)`). Es lo que harás en **todos** los laboratorios.

Este es el mismo modelo de la celda 4, escrito así (`nn.Embedding` hace el papel de `W`, y `nn.Linear`, el de `U`):

```python
import torch.nn as nn

class MiniModelo(nn.Module):
    def __init__(self, V, D):
        super().__init__()                         # obligatorio: prepara el registro de parámetros
        self.emb = nn.Embedding(V, D)              # capa con pesos (V, D)
        self.salida = nn.Linear(D, V, bias=False)  # capa con pesos (V, D): calcula h @ weight.T

    def forward(self, idx):                        # idx: (B,) índices de palabra
        h = self.emb(idx)                          # (B, D)
        return self.salida(h)                      # (B, V) logits crudos

modelo = MiniModelo(V=5, D=3)
logits = modelo(torch.tensor([0, 1]))              # llamar al modelo ejecuta forward -> (2, 5)
opt = torch.optim.SGD(modelo.parameters(), lr=0.1) # el optimizador recibe los parámetros registrados
```

**Qué cambia respecto a la versión a mano:**

| A mano (celda 4) | Con `nn.Module` y un optimizador (celda 6) |
| :--- | :--- |
| Crear `W` y `U` con `requires_grad=True` | `__init__` crea las capas, y PyTorch registra sus pesos |
| Escribir `W[idx] @ U` cada vez | `forward` escribe el cálculo una sola vez; se usa con `modelo(idx)` |
| `W -= lr * W.grad` y `U -= lr * U.grad` | `opt.step()` actualiza todos los pesos registrados |
| `W.grad.zero_()` y `U.grad.zero_()` | `opt.zero_grad()` los vacía todos |
| Mover cada tensor con `.to(device)` | `modelo.to(device)` mueve el modelo entero |

Las cuentas son exactamente las mismas: la celda 6 del cuaderno comprueba que un paso con la clase y el optimizador da el mismo resultado, número a número, que el paso a mano de la celda 4. La diferencia es que ahora el código funciona igual con 2 tensores que con 40.

* **`__init__` crea las capas; `forward` hace el cálculo.** Todo lo que asignas como `self.algo = nn.Capa(...)` queda registrado: aparece en `modelo.parameters()` (lo que optimiza el optimizador), en `print(modelo)` y al guardar el modelo. Nunca llames a `modelo.forward(x)` directamente: usa `modelo(x)`.
* **`nn.Linear(entrada, salida)` guarda sus pesos como `(salida, entrada)`** y calcula `x @ weight.T + bias` (es el caso de la transpuesta del Bloque 0.1).
* **El optimizador sustituye a la actualización a mano** de la celda 4: `opt.step()` hace `w -= lr * w.grad` para cada parámetro (con `SGD`; `Adam`, que usarás en los laboratorios, ajusta además el tamaño del paso de cada parámetro), y `opt.zero_grad()` pone los gradientes a cero.
* **`modelo.train()` y `modelo.eval()`** cambian el comportamiento de capas como *dropout*, que solo debe actuar al entrenar. Para evaluar, combina `modelo.eval()` con `torch.no_grad()`, que además evita construir el grafo de gradientes.

> 🧰 **CPU, GPU y `device`.** En `Lab0` todo se ejecuta en CPU, pero desde `Lab1_S1` cada cuaderno elige un dispositivo (`device`: `cuda`, `mps` en un Mac o `cpu`). La regla es una sola: **el modelo y todos los tensores que le pasas deben estar en el mismo `device`**; si no, PyTorch se detiene con `RuntimeError: Expected all tensors to be on the same device`. Un modelo se mueve con `modelo.to(device)`; un tensor hay que reasignarlo, `x = x.to(device)`, o crearlo ya allí, `torch.tensor([...], device=device)`. Y para imprimirlo con NumPy o dibujarlo con matplotlib, un tensor que está en la GPU o que lleva gradiente se pasa antes por `t.detach().cpu().numpy()`.

En uno de los retos de `Lab1_S1` te daremos `__init__` ya escrito y tendrás que escribir `forward`; en `Lab2`, `Lab3` y `Lab4` escribirás clases cada vez más completas, y en `Lab5_S1`, una capa propia (`LoRALinear`) con `nn.Parameter`.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 6, TODO 6.1 (`__init__`), 6.2 (`forward`) y 6.3 (un paso con el optimizador, que debe dar exactamente lo mismo que el paso a mano de la celda 4).

---

## Cierre práctico y lecturas complementarias

1. **Verifica que dominas los seis bloques:** abre `Lab0_Nivelacion.ipynb` y completa las celdas 1 a 7 (la celda 0 solo prepara el entorno) hasta pasar todos los bloques `assert` sin errores.
2. **Lectura de respaldo opcional en castellano:** si quieres una exposición más extensa de modelos lineales, *softmax* y redes neuronales clásicas, consulta los **capítulos 5 (*Modelos lineales*) y 6 (*Redes neuronales*)** de los [apuntes de CC6205 de la Universidad de Chile](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf).