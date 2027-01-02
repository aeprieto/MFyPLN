# Recibir el material y entregar: guía paso a paso

**Modelos Fundacionales y Procesamiento del Lenguaje Natural (MFyPLN)**

Esta guía explica cómo recibirás el material del curso y cómo tienes que entregar para que el
profesor pueda acceder a tus entregas. Sigue los pasos **en orden** y copia las órdenes tal cual.
La instalación de Python, Git y VS Code está en la [*Guía de instalación del entorno*](01_Instalacion.md).

**La idea en una frase:** tienes un repositorio privado en GitHub, `MFyPLN-UEx/MFyPLN-<tu-usuario>`,
que solo veis tú y el profesor. Ahí recibes el material, ahí trabajas y ahí entregas, poniendo una
**etiqueta** (`entrega-1`, `entrega-2`) en el estado que quieres que se corrija.

---

## Paso 1 · Crear tu cuenta de GitHub y enviar tu usuario (antes de empezar el curso)

1. Si no tienes cuenta, créala gratis en github.com.
2. Averigua tu **usuario**: es lo que aparece en la dirección de tu perfil,
   `https://github.com/TU-USUARIO`. **No es tu correo.**
3. Envía tu usuario en el **formulario del campus virtual** antes de la fecha indicada.

---

## Paso 2 · Aceptar la invitación (tienes 7 días)

Cuando el profesor cree tu repositorio te llegará un correo de GitHub con un asunto parecido a
*«aeprieto invited you to MFyPLN-UEx/MFyPLN-tu-usuario»*.

1. Pulsa **View invitation** en el correo (o entra en github.com/notifications, o directamente en
   `https://github.com/MFyPLN-UEx/MFyPLN-TU-USUARIO/invitations`).
2. Pulsa **Accept invitation**.
3. Comprueba que puedes abrir `https://github.com/MFyPLN-UEx/MFyPLN-TU-USUARIO`: verás el README del
   curso, `prueba_entorno.ipynb`, `Lab0/`, `Lab1/` y `presentaciones/`.

> Si la invitación caduca (7 días) o no te llega, avisa en el foro: se te reenvía.
>
> **No hagas *fork* del repositorio público del curso** (`aeprieto/MFyPLN`): un *fork* es público y
> cualquiera vería tus soluciones. Trabaja solo en tu repositorio de `MFyPLN-UEx`.

---

## Paso 3 · Descargar tu repositorio en tu ordenador (una sola vez)

En una terminal (en Windows, PowerShell; en Mac, Terminal), ve a la carpeta donde quieras guardarlo y
escribe, cambiando `TU-USUARIO` por el tuyo:

```bash
git clone https://github.com/MFyPLN-UEx/MFyPLN-TU-USUARIO.git
```

```bash
cd MFyPLN-TU-USUARIO
```

Si te pide iniciar sesión, sigue el paso 2 de la [*Guía de instalación*](01_Instalacion.md) (GitHub ya no acepta
contraseñas desde la terminal). Después crea el entorno virtual y comprueba que todo funciona
(pasos 5 a 7 de la *Guía de instalación*).

---

## Paso 4 · Trabajar y guardar tu trabajo en GitHub (cada día)

Cuando avances en un cuaderno, guarda y sube tus cambios:

```bash
git add -A
```

```bash
git commit -m "Lab1_S1: completada la función de pérdida"
```

```bash
git push
```

Hazlo a menudo: es tu copia de seguridad. **Lo que no está subido a GitHub, el profesor no lo ve.**

---

## Paso 5 · Recibir el material nuevo (al empezar cada sesión)

El material llega **por fases**: aproximadamente una semana antes de la sesión de cada tema, el
profesor añade a tu repositorio el laboratorio y las presentaciones nuevas. Para traerlos a tu
ordenador, primero guarda lo que tengas y después actualiza:

```bash
git add -A
```

```bash
git commit -m "Avance"
```

```bash
git pull
```

(Si `git commit` responde `nothing to commit`, no pasa nada: sigue con `git pull`.)

Si alguna vez aparece un archivo terminado en `.actualizado.ipynb`, es porque el profesor corrigió un
cuaderno que **tú ya habías empezado**: tu trabajo no se ha tocado, y el aviso del campus explica qué
celda cambia para que lo apliques tú.

---

## Paso 6 · Entregar

### 6.1 Qué debe estar en tu repositorio

La lista exacta está al final del último cuaderno de cada bloque (`Lab2_S2` para la Entrega 1 y
`Lab6` para la Entrega 2). Lo esencial:

- Los cuadernos **ejecutados de arriba abajo** (*Restart* + *Run All*) en modo `"real"`, sin errores y
  con los *sanity checks* en verde (o los avisos experimentales analizados).
- Las **gráficas** que piden los cuadernos, en la carpeta de cada laboratorio.
- La **memoria** y, en la Entrega 2, la `model_card.md`.

**Dónde va cada cosa (nombres exactos):**

| Entrega | Archivo |
|---|---|
| Entrega 1 | `memorias/mini_memoria_entrega1.pdf` |
| Entrega 2 | `memorias/informe_entrega2.pdf` y `Lab6/model_card.md` |

**Plazos:** Entrega 1 hasta el **lunes 8 de marzo de 2027 a las 23:59**; Entrega 2 hasta el **lunes 17
de mayo de 2027 a las 23:59**.

### 6.2 Subir todo

```bash
git add -A
```

```bash
git commit -m "Entrega 1"
```

```bash
git push
```

### 6.3 Poner la etiqueta de entrega

```bash
git tag entrega-1
```

```bash
git push origin entrega-1
```

(Para la segunda entrega, lo mismo con `entrega-2`.)

### 6.4 Comprobar que el profesor verá lo correcto (¡no te lo saltes!)

1. Abre en el navegador, cambiando tu usuario:
   `https://github.com/MFyPLN-UEx/MFyPLN-TU-USUARIO/tree/entrega-1`
2. Esa página muestra **exactamente lo que se va a corregir** (en cuanto declares ese commit en Moodle, 6.5). Comprueba que están todos los
   cuadernos con sus salidas, las gráficas y la memoria.
3. Si falta algo, **no crees otra etiqueta con otro nombre**: mira el apartado 6.7.

### 6.5 Declarar tu entrega en Moodle (obligatorio, antes de las 23:59)

La etiqueta se puede mover y GitHub no guarda cuándo se movió, así que **la prueba de que entregaste
en plazo es la tarea de Moodle** «Entrega 1» (o «Entrega 2»), en la sección «Entregas y evaluación». Cada commit
tiene un identificador de 40 caracteres (su *SHA*) que depende de todo su contenido: si declaras ese
identificador, queda fijado exactamente qué se corrige.

1. En la carpeta de tu repositorio, obtén el identificador del commit de tu etiqueta:

   ```bash
   git log -1 --format=%H entrega-1
   ```

   Sale una línea de 40 letras y números (por ejemplo, `3c35a46e51afb37048c9105a078ed1cc8ab99b8e`).
2. Escribe la dirección de ese commit cambiando tu usuario y pegando el identificador completo:
   `https://github.com/MFyPLN-UEx/MFyPLN-TU-USUARIO/commit/LOS-40-CARACTERES`
3. **Ábrela en el navegador.** Si GitHub muestra el commit, está subido; si da error 404, revisa el
   usuario o el identificador, o haz `git push` (paso 6.2).
4. Pega esa dirección en la tarea de Moodle y guárdala. Moodle registra la hora y **no admite envíos
   después de las 23:59**.

### 6.6 Cómo recibe el profesor tu entrega

Después del plazo, el profesor descarga de tu repositorio **exactamente el commit que declaraste en
Moodle**. Por eso:

- **Sin envío en Moodle en plazo, no hay entrega**, aunque la etiqueta exista.
- El commit tiene que estar **subido a GitHub antes del plazo** (la comprobación del punto 3 de 6.5).
- Puedes seguir trabajando y subiendo cambios después de entregar: no afectan a lo entregado.
- La etiqueta sigue siendo útil para comprobar qué entregas (6.4); si no coincide con lo declarado en
  Moodle, manda lo declarado en Moodle.

### 6.7 Me he equivocado al etiquetar (antes del plazo)

**Antes del plazo** puedes corregirlo: sube lo que faltaba (paso 6.2) y mueve la etiqueta al último
commit:

```bash
git tag -f entrega-1
```

```bash
git push -f origin entrega-1
```

vuelve a comprobarlo (6.4) y **actualiza el envío de Moodle** con el nuevo identificador (6.5): el
anterior ya no es el que quieres que se corrija. **Después del plazo** ya no sirve: se corrige el
commit que declaraste en Moodle.

### 6.8 Reentrega

Si una entrega presentada en plazo no llega al 4, tienes **una única reentrega** en el semestre: el
mismo procedimiento con la etiqueta `reentrega-1` (o `reentrega-2`) y su tarea de Moodle
(«Reentrega de la Entrega 1», o de la 2), en los **10 días siguientes** a la publicación de la nota. La reentrega se califica con un **máximo de 7**.

---

## Paso 7 · `Lab5_S3` en Google Colab: cómo llevar los resultados a tu repositorio

Colab no guarda nada en tu repositorio por sí solo. Al terminar `Lab5_S3` en Colab, descarga los
resultados (`curvas_sft.png`, `comparativa_modelo_real.png`, `confusion_modelo_real.png`,
`resultados_lab5_s3_cuda.json`) y el cuaderno ejecutado (*Archivo → Descargar → Descargar .ipynb*),
cópialos en la carpeta `Lab5/` de tu repositorio y súbelos (paso 4).

---

## Problemas frecuentes

| Situación | Qué hacer |
|---|---|
| No me llega la invitación | Mira la carpeta de spam y github.com/notifications. Comprueba que enviaste tu **usuario** (no tu correo). Si sigue sin llegar, avisa en el foro. |
| `Repository not found` al clonar | No has aceptado la invitación todavía (paso 2), o has escrito mal tu usuario en la orden. |
| `git pull` dice que tus cambios locales serían sobrescritos | Te faltó guardar: `git add -A`, `git commit -m "Avance"` y vuelve a hacer `git pull`. |
| `git push` rechazado (*non-fast-forward*) | Hay material nuevo en GitHub que no tienes: `git pull` y otra vez `git push`. |
| `git push` falla por un archivo de más de 100 MB | Has añadido pesos o un adaptador por error. Pregunta en el foro antes de seguir. |
| `git push origin entrega-1` dice `already exists` | Ya existe esa etiqueta en GitHub: mira el apartado 6.7. |
| No sé si mi entrega está bien | Apartado 6.4: lo que ves en `…/tree/entrega-1` es lo que se corrige, siempre que sea el commit que declaras en Moodle (6.5). |
| La dirección del commit que voy a pegar en Moodle da 404 | Revisa tu usuario y que el identificador tenga los 40 caracteres; si están bien, te falta `git push` (6.2). |
