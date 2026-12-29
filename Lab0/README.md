# Tema 0: nivelación práctica en matrices, *softmax*, entropía cruzada y *backpropagation*

**Asignatura:** Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)  
**Dedicación estimada:** 2 horas (lectura y comprobación con `Lab0_Nivelacion.ipynb`)

## Cómo usar este documento

Este módulo reúne **únicamente** las herramientas matemáticas y las convenciones de PyTorch que vas a usar de forma continua desde el primer laboratorio (`Lab1_S1`). No es un curso de álgebra lineal ni de aprendizaje profundo: todo lo que no aparece aquí (determinantes, matrices inversas, formas canónicas o demostraciones formales de teoría de la información) se ha dejado fuera a propósito.

Si has hecho el **cuestionario de autodiagnóstico del Tema 0** del campus virtual (10 preguntas, unos 15 minutos) antes de abrir este texto, ve directamente a los bloques correspondientes a las preguntas que hayas fallado o dejado en duda:

| Bloque de este documento | Preguntas del autodiagnóstico | Celda en `Lab0_Nivelacion.ipynb` |
| :--- | :--- | :--- |
| **0.1** Matrices, vectores y depuración de formas | Preguntas 1, 2 y 3 | Celda 1 (y parte de la 2) |
| **0.2** De *logits* a probabilidades: *softmax* estable | Preguntas 4 y 5 | Celda 2 |
| **0.3** Medir el error: entropía cruzada en PyTorch | Preguntas 6 y 7 | Celda 3 |
| **0.4** Gradiente, regla de la cadena y *backpropagation* | Preguntas 8, 9 y 10 | Celda 4 |

---

## Bloque 0.1: matrices, vectores y depuración de formas

En PLN casi todos los fallos iniciales al programar no vienen de la teoría, sino de perder la pista a qué representa cada eje de un tensor. Acostúmbrate desde hoy a escribir en comentario la forma (`shape`) de cada tensor que crees.

### Compatibilidad de dimensiones, lotes y transpuesta

En aprendizaje profundo rara vez procesamos un ejemplo aislado: apilamos $B$ ejemplos por filas formando un **lote** (*batch*). Si tienes un lote de entradas $X$ de forma $(B, d_{\text{in}})$ y una matriz de transformación $W$ de forma $(d_{\text{in}}, d_{\text{out}})$, el producto matricial produce una matriz de forma:

$$(B, d_{\text{in}}) \times (d_{\text{in}}, d_{\text{out}}) \to (B, d_{\text{out}})$$

Las dos dimensiones interiores deben coincidir exactamente. Cuando una matriz está almacenada con las dimensiones al revés, usamos la **transpuesta** ($W^T$, que intercambia filas por columnas) para hacerlas encajar.

* **Ejemplo real en PyTorch (`nn.Linear`):** supón que tienes un lote $X$ de forma `(32, 128)` (32 ejemplos de dimensión 128) y quieres proyectarlo a dimensión 64. Por convención interna, `nn.Linear(128, 64)` guarda su matriz de pesos `weight` con forma `(64, 128)`. El producto $X W$ fallaría (`128` no coincide con `64`), pero transponiendo $W$:

$$X W^T : \quad (32, 128) \times (128, 64) \to (32, 64)$$

Ese mismo encaje mediante transpuesta lo volverás a ver al calcular similitudes entre secuencias en Skip-gram y en el producto $QK^T$ de los Transformers.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celdas 1 y 2, en las comprobaciones de forma de `h_matmul` (TODO 1.2) y de `logits` (TODO 2.2).

### Multiplicar por un vector *one-hot* es leer una fila

Para introducir palabras en un modelo, asignamos a cada palabra del vocabulario (de tamaño $V$) un índice entero $i \in \{0, 1, \dots, V-1\}$. Su representación *one-hot* como vector fila $\mathbf{x}$ de forma $(1, V)$ tiene un `1` en la columna $i$ y `0` en todas las demás.

Sea un vocabulario de juguete de $V = 5$ palabras (`0: rey`, `1: reina`, `2: hombre`, `3: mujer`, `4: corona`) y una matriz de pesos $W$ de forma $(5, 3)$ donde cada fila guarda el vector de $D = 3$ números asociado a una palabra:

$$W = \begin{pmatrix} 1 & 2 & -1 \\ 0 & 3 & 1 \\ -2 & 1 & 0 \\ 4 & -1 & 2 \\ 1 & 0 & 3 \end{pmatrix}, \qquad \mathbf{x}_{\text{rey}} = \begin{pmatrix} 1 & 0 & 0 & 0 & 0 \end{pmatrix}$$

Al multiplicar $\mathbf{x}_{\text{rey}} W$ (forma `(1, 5) @ (5, 3) -> (1, 3)`), el `1` de la posición `0` selecciona la fila `0` y los ceros anulan el resto:

$$\mathbf{x}_{\text{rey}} W = \begin{pmatrix} 1 & 2 & -1 \end{pmatrix} = W[0]$$

**Idea clave para el Tema 1:** una capa de *embeddings* (`nn.Embedding(V, D)`) **es matemáticamente una multiplicación por un vector *one-hot***, implementada como un acceso directo por índice (`W[i]`) para no desperdiciar tiempo multiplicando miles de ceros. Si quieres conservar la dimensión de lote `(1, D)` al indexar una sola fila en PyTorch, usa `W[i].unsqueeze(0)`.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 1, TODO 1.1 a 1.3 (la comprobación final verifica que `one-hot @ W` coincide con la fila extraída).

### Producto escalar frente a similitud del coseno

Dados dos vectores $\mathbf{u}, \mathbf{v} \in \mathbb{R}^D$, su **producto escalar** (*dot product*) mide a la vez cuánto apuntan en la misma dirección y cuán largos son:

$$\mathbf{u} \cdot \mathbf{v} = \sum_{k=1}^{D} u_k v_k = \|\mathbf{u}\| \, \|\mathbf{v}\| \cos(\theta)$$

donde $\|\mathbf{u}\| = \sqrt{\sum_k u_k^2}$ es la norma euclídea (longitud) del vector y $\theta$ es el ángulo entre ambos. Si dividimos por las longitudes, eliminamos el efecto de la magnitud y obtenemos la **similitud del coseno**, siempre acotada en el intervalo $[-1, 1]$:

$$\cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \, \|\mathbf{v}\|}$$

* **Comprobación numérica:** toma $\mathbf{u} = [3, 4]$ (norma $5$) y $\mathbf{v} = [4, 3]$ (norma $5$).
  * Producto escalar: $\mathbf{u} \cdot \mathbf{v} = 3 \cdot 4 + 4 \cdot 3 = 24$.
  * Similitud del coseno: $\cos(\mathbf{u}, \mathbf{v}) = \frac{24}{5 \cdot 5} = 0{,}96$.
  * Ahora triplica la longitud de $\mathbf{v}$ sin cambiar su dirección: $\mathbf{v}' = 3\mathbf{v} = [12, 9]$ (norma $15$).
    * El producto escalar se multiplica por 3: $\mathbf{u} \cdot \mathbf{v}' = 3 \cdot 12 + 4 \cdot 9 = 72$.
    * La similitud del coseno **no cambia**: $\cos(\mathbf{u}, \mathbf{v}') = \frac{72}{5 \cdot 15} = 0{,}96$.

En el Tema 1 usarás la similitud del coseno para buscar palabras vecinas y resolver analogías porque te interesa comparar **orientaciones semánticas** con independencia de la frecuencia o norma del vector.

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 2, TODO 2.1.

---

## Bloque 0.2: de *logits* a probabilidades (*softmax* estable)

Una capa lineal devuelve un vector de puntuaciones reales sin acotar llamado vector de ***logits*** $\mathbf{z} = [z_1, z_2, \dots, z_V]$. Pueden ser negativos, positivos o enormes. Para interpretarlos como una distribución de probabilidad sobre el vocabulario aplicamos la función ***softmax***:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

Propiedades esenciales:
1. Como $e^x$ es estrictamente positivo para cualquier número real, **ninguna probabilidad es negativa ni exactamente cero** en matemáticas puras.
2. Todas las salidas suman exactamente `1`.
3. Mantiene el orden: a mayor *logit*, mayor probabilidad.

### Invariancia por traslación y estabilidad numérica

En aritmética de punto flotante (`float32`), $e^{100}$ es ya inmenso y $e^{1000}$ desborda directamente a `inf`, produciendo `inf / inf = NaN`. Para evitarlo, aprovechamos que restar la misma constante $c$ a todos los *logits* **no cambia en absoluto el resultado matemático** (no es una aproximación):

$$\frac{e^{z_i - c}}{\sum_j e^{z_j - c}} = \frac{e^{-c} e^{z_i}}{e^{-c} \sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Si elegimos $c = \max(\mathbf{z})$, el mayor exponente pasa a ser $0$ ($e^0 = 1$) y todos los demás son negativos o cero, así que nunca habrá desbordamiento. Ojo: esto **no** estandariza los *logits* (no fuerza media `0` ni varianza `1`).

* **Ejemplo numérico:** para $\mathbf{z} = [1000, 1002, 1000]$, restamos $\max(\mathbf{z}) = 1002$ y obtenemos $[-2, 0, -2]$.
  * Exponenciales: $[e^{-2},\, e^0,\, e^{-2}] \approx [0{,}1353,\, 1{,}0000,\, 0{,}1353]$ (suma $= 1{,}2707$).
  * Probabilidades exactas: $[0{,}1065,\, 0{,}7870,\, 0{,}1065]$.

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

> 🧪 **Practícalo en [`Lab0_Nivelacion.ipynb`](Lab0_Nivelacion.ipynb):** celda 2, TODO 2.3 (la última comprobación prueba tu *softmax* con *logits* muy grandes).

### El efecto de escalar (multiplicar o dividir) los *logits*

*Softmax* es invariante a **sumar** una constante, pero **muy sensible a multiplicar o dividir** por una constante positiva:

| Vector de *logits* | Operación aplicada | Salida de *softmax* | Efecto visual |
| :--- | :--- | :--- | :--- |
| $[1,\, 2]$ | Base | $[0{,}27,\, 0{,}73]$ | Distribución moderada |
| $[10,\, 20]$ | Multiplicar por $10$ | $[0{,}00005,\, 0{,}99995]$ | Muy concentrada («picuda») |
| $[0{,}2,\, 0{,}4]$ | Dividir entre $5$ | $[0{,}45,\, 0{,}55]$ | Mucho más plana |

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

El castigo logarítmico es deliberadamente asimétrico: al acercarse $p_y$ a cero, la pérdida se dispara hacia $+\infty$, produciendo gradientes grandes que empujan al modelo a corregir sus errores más seguros.

### El contrato estricto de `CrossEntropyLoss` en PyTorch

Este es el error silencioso más habitual en los primeros laboratorios: en PyTorch, tanto `nn.CrossEntropyLoss()` como `F.cross_entropy(logits, targets)` aplican **`LogSoftmax` internamente** (es más estable que calcular *softmax* y luego el logaritmo por separado).

Por tanto, su contrato tiene dos reglas innegociables:
1. **Primer argumento (`logits`):** pasa **siempre los *logits* crudos** de forma `(B, V)`. Si les aplicas `F.softmax` antes, PyTorch aplicará *softmax* dos veces sin lanzar error, aplastando la distribución y falseando tanto la pérdida como los gradientes.
2. **Segundo argumento (`targets`):** pasa un vector de **índices enteros** (`dtype=torch.long`) de forma `(B,)`, no una matriz *one-hot* ni la salida de `torch.argmax` (que además no es diferenciable).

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

---

## Bloque 0.4: gradiente, regla de la cadena y *backpropagation*

Entrenar una red consiste en ajustar sus matrices de pesos para que la pérdida $L$ baje. Para saber en qué dirección mover cada parámetro $w$, calculamos su derivada parcial $\frac{\partial L}{\partial w}$, que mide la **sensibilidad** de la pérdida ante un cambio mínimo en $w$:

* Si $\frac{\partial L}{\partial w}$ es **positiva**, subir $w$ hace subir el error $\to$ debemos **restar** a $w$.
* Si $\frac{\partial L}{\partial w}$ es **negativa**, subir $w$ hace bajar el error $\to$ debemos **sumar** a $w$.

Ambas situaciones se resumen en una única regla de **descenso por gradiente** con tasa de aprendizaje $\eta$ (un número pequeño positivo, por ejemplo $0{,}1$ o $0{,}001$):

$$w_{\text{nuevo}} = w - \eta \, \frac{\partial L}{\partial w}$$

Por ejemplo, si $\frac{\partial L}{\partial w} = +2{,}5$ y $\eta = 0{,}1$, actualizamos $w_{\text{nuevo}} = w - 0{,}1 \cdot 2{,}5 = w - 0{,}25$. La actualización modifica el peso de forma incremental (si sumáramos el gradiente haríamos *ascenso*, empeorando la pérdida). Si $\eta$ es demasiado grande, el paso se pasa de largo y la pérdida oscila o diverge; si es demasiado pequeña, el aprendizaje avanza a paso de tortuga.

### Ejemplo numérico completo de *backpropagation* en 3 nodos

Para desmitificar qué hace `loss.backward()`, vamos a recorrer a mano un grafo mínimo de tres operaciones encadenadas: una capa lineal, una activación sigmoide $\sigma(z) = \frac{1}{1 + e^{-z}}$ y una pérdida logarítmica para etiqueta positiva ($y = 1$):

$$z = w \cdot x + b \quad \xrightarrow{\;\sigma\;} \quad p = \sigma(z) \quad \xrightarrow{\;-\ln\;} \quad L = -\ln(p)$$

Fijemos valores iniciales concretos: entrada $x = 2{,}0$, peso $w = 0{,}5$, sesgo $b = -1{,}0$ y tasa de aprendizaje $\eta = 0{,}1$.

#### 1. Paso hacia delante (*forward*)
1. **Nodo lineal:** $z = 0{,}5 \cdot 2{,}0 + (-1{,}0) = 0{,}0$
2. **Nodo sigmoide:** $p = \sigma(0{,}0) = \frac{1}{1 + e^0} = \frac{1}{2} = 0{,}5$
3. **Nodo de pérdida:** $L = -\ln(0{,}5) = \ln(2) \approx 0{,}6931$

#### 2. Paso hacia atrás (*backward* mediante regla de la cadena)
Vamos propagando el gradiente desde $L$ hacia atrás multiplicando las derivadas locales de cada nodo:

1. **Derivada de la pérdida respecto a $p$:**
   $$\frac{\partial L}{\partial p} = -\frac{1}{p} = -\frac{1}{0{,}5} = -2{,}0$$
2. **Derivada de la sigmoide respecto a $z$** (recordando que $\sigma'(z) = \sigma(z)(1 - \sigma(z)) = p(1 - p)$):
   $$\frac{\partial p}{\partial z} = 0{,}5 \cdot (1 - 0{,}5) = 0{,}25$$
   Encadenamos los dos primeros nodos:
   $$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial z} = (-2{,}0) \cdot 0{,}25 = -0{,}5$$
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

La indexación `W[i]` es totalmente diferenciable en PyTorch (mantiene intacto el grafo de `autograd`). Al llamar a `L.backward()`, el gradiente fluye por la regla de la cadena desde `L` hacia `U`, de ahí hacia `h` y finalmente hacia `W`. Como las filas $j \neq i$ **no participaron en el cálculo de `h`**, su derivada parcial respecto a `L` es exactamente cero: en `W.grad`, **únicamente la fila $i$ consultada puede tener valores distintos de cero**. En `Lab1_S1` verás que esta misma propiedad hace que Skip-gram solo actualice los vectores de las palabras presentes en cada ventana.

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

## Cierre práctico y lecturas de respaldo

1. **Verifica que dominas los cuatro bloques:** abre `Lab0_Nivelacion.ipynb` y completa las celdas 1 a 4 (la celda 0 solo prepara el entorno) hasta pasar todos los bloques `assert` sin errores.
2. **Lectura de respaldo opcional en castellano:** si quieres una exposición más extensa de modelos lineales, *softmax* y redes neuronales clásicas, consulta los **capítulos 5 (*Modelos lineales*) y 6 (*Redes neuronales*)** de los [apuntes de CC6205 de la Universidad de Chile](https://raw.githubusercontent.com/dccuchile/CC6205/master/apunte/apunte.pdf).