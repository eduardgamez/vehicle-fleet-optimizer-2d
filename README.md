# Optimizador de flotas 2D [WIP]

Este proyecto estudia distintas maneras de resolver un mismo problema: coordinar
vehículos autónomos para que todos alcancen su destino con rapidez, respetando
su física y evitando colisiones. La intención es construir, medir y comparar
tres enfoques: planificación clásica, aprendizaje supervisado y aprendizaje por
refuerzo.

Cada etapa aprovecha la anterior. El planificador clásico sirve como solución
directa y también como profesor de la red supervisada. Después, el aprendizaje
por refuerzo buscará superar las limitaciones de imitar rutas ya calculadas.

# Parte I — Planificación clásica

Simulador de una flota de vehículos que deben ir cada uno de un punto a otro de
un mapa con obstáculos, **sin chocar entre ellos ni con obstáculos**, con física
realista. El programa calcula las rutas, las coordina en el tiempo y
las puede reproducir.

- **Prioridades:** se pueden asignar prioridades por vehículo y por grupos.
- **Personalización total:** es posible definir todas las características de cada vehículo, incluyendo el **ángulo de llegada** a la meta, y la velocidad inicial para posible encadenamiento de rutas. 
- **Mapas personalizados:** admite importar imágenes que se transforman en mapas de obstáculos, así como guardar y cargar estos entornos.
- **Control calidad-tiempo:** se puede ajustar el equilibrio entre la calidad de las rutas y el tiempo de cálculo del 1 al 5, modificando, entre otros factores, la cantidad de movimientos probados.

## Modos de ejecución

El proyecto ofrece dos formas principales de ejecutarse:

### 1. Aplicación de escritorio (Tkinter)

Ejecuta el simulador completo directamente en una ventana nativa de escritorio:

```bash
python3 multi_v_evo.py
```

### 2. Servidor e interfaz web

Para ejecutar el panel web en el navegador, inicia el servidor Flask:

```bash
python3 server.py
```

Abre tu navegador en `http://localhost:5050` para acceder a la interfaz web.

---

## Estructura del proyecto y descripción de archivos

El repositorio se compone de los siguientes archivos y carpetas:

### Núcleo de simulación
- **`multi_v_evo.py`** — Simulador principal e interfaz de Tkinter. Contiene todo el motor: física de bicicleta, planificación **Hybrid A\*** cooperativa con coordinación espacio-tiempo, colisiones exactas (OBB/SAT), optimización de flota en paralelo, compilación JIT con **Numba**...
- **`multi_vehiculo.py`** — Versión reducida y ligera del simulador de escritorio. Contiene el motor de física y planificación Hybrid A*, pero omite funciones avanzadas como importar mapas desde imágenes, modos de optimización por prioridades o ángulos de llegada personalizados.

### Servidor e interfaz web (`web/`)
- **`server.py`** — Servidor web basado en Flask y Gunicorn. Expone el motor de `multi_v_evo.py` mediante una API REST asíncrona (`/api/simular`, `/api/*/estado`, `/api/misiones`, etc.). Ejecuta las planificaciones en hilos de fondo con control de concurrencia y permite al navegador consultar el progreso en tiempo real.
- **`web/index.html`** — Incluye la estructura de la interfaz diseñada con más detalle, con el panel lateral de parámetros, controles segmentados para selección de modos, deslizador de calidad de ruta, controles de ejecución y el mapa (`<canvas>`) para visualizar la animación.
- **`web/script.js`** — Lógica del cliente web. Gestiona el renderizado y animación de la flota en el canvas HTML5 a 60 FPS, la comunicación asíncrona con el servidor, el seguimiento de la barra de progreso y la edición de vehículos en formato JSON.
- **`web/styles.css`** — Estilos visuales del panel web. Proporciona una interfaz limpia y responsiva con variables CSS, controles adaptados tanto para pantallas de escritorio como para dispositivos móviles.

### Mapas y datos
- **`mapas/`** — Directorio donde se almacenan y cargan los mapas de obstáculos exportados o importados desde imágenes en formato JSON.

### Configuración y despliegue
- **`requirements.txt`** — Lista de librerías de Python requeridas (`flask`, `numpy`, `numba`, `pillow`, `gunicorn`).
- **`render.yaml`** — Configuración de despliegue como servicio web en Render, configurando workers de Gunicorn, hilos de trabajo y la caché de compilación de Numba.
- **`runtime.txt`** — Especifica la versión del intérprete de Python (`python-3.12.4`) para entornos de despliegue en la nube.
- **`LICENSE`** — Archivo con la licencia de distribución del proyecto.

---

## Cómo funciona por dentro (resumen)

- Cada vehículo se mueve con el **modelo de bicicleta**: no puede girar sobre
  sí mismo, tiene un radio de giro mínimo, y su velocidad y aceleración están
  acotadas.
- Las rutas se buscan con **Hybrid A\***: una búsqueda que explora maniobras
  físicamente posibles (acelerar/frenar + girar más o menos) hasta llegar al
  destino, guiada por un campo de distancias que conoce los obstáculos.
  Hace crecer caminos parciales por turnos: en cada turno
  amplía un paso el **más prometedor** —el de menor **coste recorrido + peso ×
  estimación hasta la meta**— y sus ramas nuevas quedan en espera junto a las
  anteriores; el siguiente turno vuelve a elegir el mejor de todas (puede ser
  una aparcada hace rato). Así no se compromete con ningún camino hasta que uno
  llega a la meta.
- La coordinación es **espacio-tiempo**: cuando un vehículo ya tiene ruta, los
  demás la ven como un obstáculo móvil y la esquivan (o esperan).
- La búsqueda del mejor orden se **reparte entre todos los núcleos**: en los modos correspondientes, los órdenes
  candidatos se evalúan a la vez en **hornadas** de tantos como núcleos. Cada
  hornada se corta en cuanto ha llegado el **~95 %** de los vehículos (contando
  los de hornadas previas), descartando a los rezagados en lugar de esperar a los
  casos difíciles. 
- Las colisiones se comprueban con rectángulos orientados reales (SAT).
- El núcleo numérico se compila a **código nativo con Numba** al arrancar, así
  que el cálculo es rápido (la primera ejecución tarda un poco más por la
  compilación; luego queda en caché).

## Movimientos probados por calidad

En cada nodo la búsqueda prueba **3 aceleraciones × N ángulos de volante**:

- **Aceleraciones (siempre 3):** acelerar a tope, ni acelerar ni frenar, y frenar
  a tope.
- **Ángulos de volante (N según calidad del 1 al 5):** repartidos entre el giro máximo a
  izquierda y a derecha del vehículo, más densos cerca del recto (que siempre se
  incluye).

El **ángulo de poda** descarta caminos redundantes: la búsqueda agrupa los
estados en casillas (posición, orientación, velocidad e instante) y, de los que
caen en la misma, conserva solo el mejor. Ese ángulo es el ancho de la casilla en
orientación; más fino conserva más variantes. 

| Calidad | Ángulos de volante (N) | Movimientos totales (×3) | Ángulo de poda |
|:---:|:---:|:---:|:---:|
| 1 | 17 | 51 | 12° |
| 2 | 23 | 69 | 11° |
| 3 | 31 | 93 | 10° |
| 4 | 41 | 123 | 8° |
| 5 | 55 | 165 | 6° |

## Los tres modos de priorización

Los vehículos deben evitar a los que han planificado ruta antes para evitar colisión, por lo que el primero elige ruta a
sus anchas y los demás se van adaptando. El panel «Optimización de flota»
permite elegir cómo se decide ese orden:

- **Global:** el programa prueba muchos órdenes distintos (tantos como se indique en la entrada de texto), los evalúa en paralelo por hornadas como se ha explicado arriba, y se queda con la
  solución con más vehículos habiendo llegado al objetivo. Luego, a igualdad, escoje el que haya resultado en menor tiempo total para hacer llegar a los vehículos. 
- **Prioridades personalizadas:** cada vehículo lleva dos números en la
  entrada de texto: su `grupo` de prioridad y su `prioridad` dentro del grupo.
  - Los **grupos** se priorizan en orden ascendente (grupo 1 antes que grupo 2,
    etc.): un grupo entero se planifica antes de pasar al siguiente.
  - Dentro de un grupo, la **prioridad** ordena los vehículos (menor primero).
    Los que comparten el mismo número de prioridad se optimizan
    globalmente entre sí. 

- **Secuencial:** un único orden probado, sin explorar combinaciones: se
  planifica primero grupos por prioridad y, dentro de
  cada grupo, según la prioridad individual. Es el modo más rápido y
  predecible.

En los modos **global** y **prioridades**, el orden ganador puede tener vehículos sin ruta por falta de tiempo. Si es el caso, se planifica la ruta hasta el final sin
límite de tiempo (solo con el tope de nodos) para calcular su ruta completa.

## Los dos modos de vehículos

- **Aleatorios:** se genera una **lista de diccionarios** con características al azar
  (tamaño, velocidad, aceleración, capacidad de giro, punto inicial, orientación
  inicial, destino, ángulo de llegada, grupo y prioridad), se **vuelca en la caja de texto** y a
  partir de ahí se crean los vehículos. Como queda escrita, puedes revisarla y
  editar cualquier valor antes de simular. 
- **Manuales:** se definen en la caja de texto inferior como una
  **lista de diccionarios**, uno por vehículo (ángulos en grados). Cada vehículo
  admite identificador, punto inicial, orientación inicial, destino, ángulo de
  llegada, tamaño, velocidad máxima, velocidad inicial, aceleración, capacidad de
  giro, grupo y prioridad. Todas las claves salvo `inicio` y `meta` son
  opcionales y tienen valores por defecto razonables.

## Mapas desde una imagen

Además del mapa aleatorio tipo ciudad, cualquier imagen puede convertirse en
mapa: los píxeles cercanos al negro se
vuelven obstáculo y los cercanos al blanco, espacio libre(umbral en el
punto medio de brillo). La proporción de la imagen se ajusta al mundo de 5:3.

La imagen de entrada puede tener cualquier forma, curvas incluidas, pero el
programa reconstruye cada región de obstáculo como un polígono, siempre de lados
rectos: muestrea la imagen en una rejilla fina, traza su contorno, lo simplifica
(Douglas-Peucker) hasta quedarse solo con los vértices que definen la forma —una
pared diagonal pasa de escalera a línea limpia— y rellena el interior con
triángulos (ear clipping) para que quede macizo. Entonces una curva se aproxima por una sucesión de tramos rectos que son sus líneas de
colisión.

Al importar, el programa ofrece guardar el mapa en la carpeta `mapas/`
(ficheros JSON pequeños). El mismo mapa puede reutilizarse en cualquier otra ejecución del
programa. Se puede guardar en cualquier momento el mapa
importado que esté en pantalla.

## Controles restantes

- **Calidad de ruta (1–5):** equilibrio entre velocidad de cálculo y calidad
  de las rutas (más calidad = rutas más cortas y directas, más tiempo de
  cálculo).
- **Densidad de obstáculos:** obstáculos extra en el mapa aleatorio. Se
  deshabilita automáticamente cuando el mapa proviene de una imagen (ahí no
  tiene sentido).

## Relajación del ángulo de llegada

La tolerancia del ángulo de llegada del vehículo se ensancha de forma lineal
según los nodos explorados en la zona de meta. Parte de **±3°**; la etapa 1 la
abre hasta el tope del nivel y, si no basta, la etapa 2 sigue —al doble de
ritmo— hasta el ángulo libre (**±180°**), salvo en la calidad 5, que mantiene ese mismo
ritmo pero se detiene en **±90°**.

| Calidad | Llegada exacta (±3°) | Etapa 1: ±3° → tope | Etapa 2: tope → ángulo libre |
|:---:|:---:|:---:|:---:|
| 1 | 0 – 84 000 | 84 000 – 216 000 (hasta ±26°) | 216 000 – 658 000 |
| 2 | 0 – 98 000 | 98 000 – 252 000 (hasta ±21°) | 252 000 – 932 000 |
| 3 | 0 – 112 000 | 112 000 – 288 000 (hasta ±17°) | 288 000 – 1 313 000 |
| 4 | 0 – 140 000 | 140 000 – 361 000 (hasta ±13°) | 361 000 – 2 206 000 |
| 5 | 0 – 350 000 | 350 000 – 700 000 (hasta ±7°) | 700 000 – 4 454 000 (hasta ±90°) |

## Peso del heurístico por calidad

El **peso** de la fórmula de la búsqueda (**coste recorrido + peso × estimación
hasta la meta**) es ajustable. Con peso **1** también se dan turnos a caminos
laterales y se encuentra el más corto; con peso **> 1** casi todos los turnos van
al que apunta directo a la meta: se llega antes y con menos nodos, pero quizá no
por el más corto. Cada calidad fija ese peso:

| Calidad | 1 | 2 | 3 | 4 | 5 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Peso | 1,9 | 1,6 | 1,3 | 1,1 | 1,1 |

A más calidad, peso más cercano a 1: rutas más óptimas y más cálculo. A menos
calidad, peso mayor: más rápido y menos óptimo.

## Instalación

Para instalar todas las librerías necesarias tanto para la versión de escritorio como para la interfaz web y el servidor (`numpy`, `numba`, `pillow`, `flask`, `gunicorn`):

```bash
pip install -r requirements.txt
```

Si únicamente deseas ejecutar el simulador local en escritorio, puedes instalar solo las librerías base:

```bash
pip install numpy numba pillow
```

En Linux además hace falta tkinter para la versión de escritorio:

```bash
sudo apt install python3-tk      # Debian/Ubuntu
sudo dnf install python3-tkinter # Fedora
sudo pacman -S tk                # Arch
```

# Parte II — Aprendizaje supervisado

El segundo enfoque sustituye la búsqueda de una ruta por una red neuronal. El
planificador clásico resuelve muchos escenarios y deja ejemplos de cómo actuar;
la red aprende a reproducir esos controles y después conduce por sí sola, en
bucle cerrado. La meta es obtener decisiones mucho más rápidas que una búsqueda
completa. La robustez añade otro reto: recuperarse de los pequeños errores que
la propia red acumula mientras conduce.

## Primer planteamiento: generación y entrenamiento local

El primer pipeline está en `Apr Superv local/`. Usa un mapa fijo de entrenamiento
y sigue este proceso:

1. `generador.py` crea escenarios aleatorios con distintos vehículos, destinos,
   tamaños, velocidades, prioridades y modos de coordinación.
2. El planificador clásico resuelve cada flota hasta alcanzar los límites propios
   del algoritmo.
3. Cada trayectoria se guarda en CSV. En cada instante quedan registrados el
   estado del vehículo, su entorno y el control que aplicó el planificador.
4. `entrenar.py` convierte las trayectorias en pares de entrada y salida. La
   validación se separa por escenario completo, manteniendo juntos todos los
   instantes de una misma ruta.
5. La red predice los diez próximos pares de aceleración y giro. Para evaluarla
   se vuelve a introducir en el simulador y se observa el recorrido completo.

Este primer modelo era una red de cuatro capas ocultas de 512 neuronas, con
activación SiLU y dos vecinos como contexto. Su entrada tenía 46 valores y no
incluía rayos de distancia al mapa. Sirvió para comprobar que todo el recorrido
—generar, entrenar, cargar el modelo y conducir— funcionaba de extremo a extremo.
Se conserva como `Apr Superv local/modelos/politica_local_original.pt`; el
archivo `politica.pt` de esa carpeta es actualmente una copia del modelo publicado,
para que la interfaz antigua también pueda abrirlo.

## Ampliación de los datos en Google Cloud

La generación local era correcta, pero el planificador clásico necesita mucho
tiempo para producir miles de rutas. Por eso se preparó `Apr Superv nube/`: la
generación se repartió entre tareas, cada una encargada de planificar un conjunto
de escenarios independientes con semillas distintas. Los archivos de progreso y
la sincronización periódica permitían continuar desde lo ya guardado tras una
interrupción.

La nube se utilizó para **generar las rutas con el planificador clásico**. El
gasto real anotado al cerrar esa ejecución fue de **aproximadamente 364 € en
Google Cloud**. Se conserva como la cifra aproximada registrada al cerrar la
ejecución. Los entrenamientos de redes con GPU se hicieron después **en el
ordenador local**, dentro de `Apr Superv nube/`, con una NVIDIA RTX 5060 Ti de
16 GB.

Los CSV conservados contienen 1.101 runs y 4.312 trayectorias de vehículos. La
preparación seleccionó 924 runs útiles y produjo 612.770 muestras, repartidas en
64 lotes binarios. El vector más amplio posible tiene 277 valores. Los CSV
ocupan 60,73 MiB y los lotes preparados, unos 0,70 GiB.

También se generaron dos grupos independientes de 480 escenarios:

- **Selección:** se usó para decidir qué configuraciones continuaban.
- **Test:** se mantuvo fuera de todas las decisiones y se abrió una sola vez al
  final.

Esta separación importa porque elegir el modelo que mejor funciona en test
convertiría test en otro conjunto de selección y su resultado dejaría de medir
generalización.

## Qué información recibe la red

Cada muestra representa a un vehículo en un instante. La entrada contiene:

- su posición, orientación, velocidad, tamaño y límites físicos;
- la meta expresada desde el sistema de referencia del vehículo;
- los controles aplicados recientemente;
- los vecinos que podrían alcanzarlo dentro de un horizonte corto, con su
  posición, orientación, velocidad y prioridad;
- el modo de coordinación y el tamaño de la flota;
- distancias libres hasta los obstáculos, medidas mediante rayos.

La salida contiene diez pares de aceleración y giro. Durante el despliegue se
aplican esos controles al mismo modelo de bicicleta que usa el planificador.

## Los hiperparámetros en los dos planteamientos

Los **hiperparámetros** son decisiones que se fijan antes del entrenamiento:
definen la forma de la red, la información que recibe y la manera de actualizar
sus pesos. El planteamiento local usó una configuración pequeña para validar el
método. El ampliado trató esos valores como ejes de búsqueda y acabó con esta
comparación:

| Hiperparámetro | Qué controla | Primer modelo local | Modelo publicado (fase 8) |
|---|---|---:|---:|
| Capas ocultas | Cuántas transformaciones sucesivas hace la red | 4 | 5 |
| Anchura | Neuronas por capa; aumenta capacidad y coste | 512 | 2.048 |
| Activación | Función no lineal entre capas | SiLU | GELU |
| Normalización | Estabiliza la escala interna de cada capa | LayerNorm | LayerNorm |
| Dropout | Fracción de activaciones apagadas al entrenar para regularizar | 0 | 0,2 |
| Residual | Atajos entre capas para facilitar redes profundas | Desactivado | Desactivado |
| Vecinos | Máximo de otros vehículos descritos en la entrada | 2 | 3 |
| Horizonte vecinal | Hasta cuántos pasos se considera relevante un vecino | 15 | 20 |
| Controles pasados | Memoria de aceleraciones y giros anteriores | 3 | 1 |
| Fourier | Pares seno/coseno para codificar la posición en varias escalas | 0 | 0 |
| Rayos | Distancias al mapa medidas en distintas direcciones | 0 | 18 |
| Lote | Muestras procesadas antes de cada actualización | — | 2.048 |
| Tasa de aprendizaje | Tamaño de cada actualización de pesos | — | 0,003 |
| Optimizador | Regla que convierte el gradiente en una actualización | — | AdamW |
| Decaimiento de pesos | Penalización de pesos grandes | — | 0,01 |
| Mezcla | Peso relativo de los modos poco frecuentes | — | Raros ×4 |
| Épocas | Pasadas completas sobre los datos | — | 640 |

El primer `.pt` conserva los hiperparámetros de arquitectura y representación.
Los valores de optimización pertenecían al proceso externo de entrenamiento.

## Cómo se eligieron los hiperparámetros

La selección combinó el error de imitación o MSE con una evaluación en bucle
cerrado. En las primeras mediciones, la correlación entre MSE y colisiones fue
aproximadamente `-0,03`: una red podía copiar bien los controles medios y
conducir mal al acumular pequeños errores (la «Revisión de las etiquetas de
giro» añade una segunda causa). Cada candidata pasó por flotas
completas, con detección de colisiones y hasta 300 segundos simulados por
escenario.

La nota por vehículo se definió así:

- llegada limpia: entre 1 y 2 puntos, según el ángulo final;
- recorrido limpio que queda corto: hasta 0,5, según distancia y ángulo restantes;
- colisión: como máximo 0,1, reducida cuanto más tiempo permanece en contacto.

Una ruta limpia siempre puntúa por encima de una trayectoria con colisión. El
tiempo de contacto conserva además una señal gradual, útil para distinguir un
roce breve de un recorrido prolongado dentro de un obstáculo.

### Resultado de cada eje en la exploración grande

La primera exploración cruzó muchos ejes a la vez. La tabla muestra la **nota
media marginal** de cada valor: agrupa redes que también diferían en los demás
hiperparámetros. Por eso sirve para orientar la siguiente fase; una prueba
controlada permite atribuir después el efecto a un eje aislado. La columna de ruido es la
dispersión medida entre configuraciones comparables; cuando la diferencia queda
en ese orden, el resultado se considera ruidoso.

| Eje | Mejor media observada | Peor media observada | Ruido | Lectura usada |
|---|---:|---:|---:|---|
| Capas | 3: `0,0206` | 6: `0,0132` | `0,0025` | Tres capas superaron a seis; la profundidad se revisó aparte en fase 4. |
| Anchura | 512: `0,0195` | 4.096: `0,0130` | `0,0028` | 512 superó a 4.096 en esta media. |
| Dropout | 0,2: `0,0201` | 0,35: `0,0095` | `0,0018` | Se mantuvo 0,2 y se volvió a medir en fase 5. |
| Activación | GELU: `0,0179` | ReLU: `0,0161` | `0,0020` | Eje plano en esta fase. |
| Tasa de aprendizaje | 0,003: `0,0185` | 0,02: `0,0088` | `0,0031` | 0,02 era demasiado alta; se conservó 0,003. |
| Lote | 2.048: `0,0204` | 8.192: `0,0146` | `0,0022` | 2.048 dio el mejor equilibrio medido. |
| Vecinos | 4: `0,0180` | 5: `0,0156` | `0,0022` | Diferencia pequeña y ruidosa; el final acabó usando 3. |
| Controles pasados | 10: `0,0187` | 1: `0,0073` | `0,0042` | El mejor estaba en el límite superior y se amplió el eje; fases posteriores terminaron favoreciendo 1. |
| Horizonte vecinal | 20: `0,0186` | 30: `0,0076` | `0,0031` | Se fijó 20. |
| Decaimiento de pesos | 0: `0,0193` | 0,01: `0,0150` | `0,0020` | La primera media favoreció 0; la búsqueda posterior eligió 0,01. |
| Normalización | LayerNorm: `0,0169` | Base: `0,0167` | `0,0016` | Eje plano; LayerNorm permaneció entre las mejores. |
| Optimizador | AdamW: `0,0225` | SGD: `0,0122` | `0,0015` | Ventaja clara de AdamW. |
| Mezcla de modos | Raros ×4: `0,0200` | Recuperados limitados: `0,0144` | `0,0022` | Se eligió Raros ×4. |
| Fourier | 0 ondas: `0,0179` | 12 ondas: `0,0161` | `0,0019` | Eje plano; se eliminó del modelo final. |

Las 241 configuraciones de este bloque chocaban entre el 98,5 % y el 99,1 % de
media al agruparlas por tamaño, y usar 0, 6 o 12 ondas dejaba el choque entre el
98,7 % y el 99,0 %. Esto descartó que faltaran únicamente capacidad o una
codificación periódica de la posición.

Los rayos se añadieron después en 69 combinaciones. Sus medias agrupadas fueron
`0,02195` con 8 rayos, `0,02125` con 12 y `0,01801` con 18. También son datos
ruidosos y mezclan otras configuraciones. Las repeticiones posteriores acabaron
seleccionando 18 rayos para el modelo final. Todas las redes de esta exploración
se entrenaron durante 80 épocas; la fase 5 comparó después 480 y 640 de forma
controlada.

La búsqueda quedó registrada por fases:

| Fase | Qué se probó | Decisión obtenida |
|---|---|---|
| 1 | Exploración amplia aleatoria y barrido de rayos | Las agrupaciones por tamaño, Fourier y rayos mantuvieron tasas de choque muy parecidas. Se registraron 241 configuraciones iniciales y 69 pruebas adicionales de rayos. |
| 2 | Optuna sobre 15 ejes de búsqueda | El estudio actual conserva 895 pruebas: 448 completas, 437 podadas y 10 interrumpidas o pendientes. |
| 3 | Las 12 mejores configuraciones, repetidas con tres semillas y 320 épocas | Ganó una red de 4 capas y 2.048 neuronas, con media `0,11304`. Las repeticiones confirmaron que una sola nota era ruidosa. |
| 4 | Más anchura y redes de 7, 9 y 11 capas con conexiones residuales | Las redes profundas empeoraron. La referencia de 4 × 2.048 obtuvo `0,12495`; 7 × 2.048, `0,1031`; y 11 × 2.048, `0,0862`. |
| 5 | Rejilla de 3–5 capas, dropout `0,2–0,4` y 480/640 épocas | 640 épocas ganó en 7 de 9 comparaciones. La mejor medida aislada fue `0,1312` con 5 capas y dropout `0,2`. |
| 6 | Cuatro finalistas repetidas con tres semillas nuevas | Ganó `c5-d20-e640`: media `0,12509`, desviación `0,00687` y notas `0,12589`, `0,13307` y `0,11631`. |
| 8 | Publicación de la mejor instancia de la configuración ganadora y apertura única de test | La semilla 2 quedó elegida antes de medir test. |
| 9 | Doce configuraciones reentrenadas con las etiquetas de giro corregidas, tres semillas y 320 épocas | La nota pasa de `0,125` a `0,294` en la misma red. La mejor media es `0,3034`, con 5 capas y tasa de aprendizaje `0,001`. |
| 10 | Afinado con DART de las tres mejores de la fase 9, con un grupo de control | DART sube las tres a `0,356–0,373`; el control se queda en `0,301–0,310`. |
| 11 | Dosis de DART: fuerza de la perturbación y cantidad de muestras | El doble de muestras sube la media a `0,389–0,390`; la fuerza apenas importa y la doble empeora algo. |
| 12 | Afinado con DART a fondo: 3 y 4 muestras por instante, 100 épocas, tasa de aprendizaje y las otras dos redes | En curso. |

Las fases 5 y 6 sumaron respectivamente 29 h 19 min y 25 h 26 min de tiempo de
proceso medido. El tiempo de reloj dependió del paralelismo de hasta tres
entrenamientos y de las pausas realizadas.

## Modelo publicado al cerrar la fase 8

Este modelo es anterior a la corrección de las etiquetas de giro. Las redes de
las fases 9 a 11 lo superan en selección, y la que se elija al terminar el ajuste
de DART ocupará su lugar.

La configuración elegida tiene 5 capas ocultas de 2.048 neuronas, activación
GELU, LayerNorm, dropout `0,2` y 640 épocas. Se entrenó con AdamW, lote 2.048,
`lr=0,003`, `weight_decay=0,01` y una ponderación ×4 de los modos menos
frecuentes. Observa tres vecinos, un control pasado, un horizonte vecinal de 20
pasos y 18 rayos, con `n_fourier=0` y `residual=False`.

En los **480 escenarios de test**, con 2.150 vehículos, obtuvo:

| Medida | Resultado |
|---|---:|
| Nota media | 0,12851 |
| Vehículos que llegan | 2.048 / 2.150 — 95,3 % |
| Vehículos que chocan | 2.025 / 2.150 — 94,2 % |

La nota de test es coherente con las tres semillas de selección, por lo que no
aparece una caída clara al cambiar de escenarios. El resultado también muestra
el límite actual con claridad: casi todos los vehículos llegan, pero casi todos
tocan otro vehículo o el mapa. Es un modelo útil para estudiar la imitación y la
velocidad de inferencia. Su robustez frente a colisiones sigue siendo baja.

## Comparación entre el primer modelo y el modelo ampliado

La comparación usa exactamente los mismos escenarios, la misma física y el
mismo criterio de colisión. El tiempo se mide después de calentar la GPU y se
promedia sobre muchos escenarios, excluyendo la carga inicial de CUDA.

Se midieron 400 escenarios de selección —1.934 vehículos— tres veces en una
RTX 5060 Ti, tras un calentamiento de 8 escenarios:

| Modelo | Nota | Llegan | Chocan | Tiempo para 400 escenarios | Media por escenario |
|---|---:|---:|---:|---:|---:|
| Primer modelo local | 0,01236 | 869/1.934 — 44,9 % | 1.924/1.934 — 99,5 % | 29,23 ± 0,12 s | 73,06 ms |
| Modelo publicado (fase 8) | 0,12297 | 1.835/1.934 — 94,9 % | 1.831/1.934 — 94,7 % | 11,68 ± 0,03 s | 29,21 ms |

El modelo ampliado multiplica la nota por 9,95, duplica aproximadamente la tasa
de llegada y tarda 2,50 veces menos en completar este lote. El rollout deja de
consultar a los vehículos cuando llegan, mientras que el primer modelo mantiene
muchos más activos hasta el límite de 300 segundos simulados. La cifra mide el
sistema completo en este conjunto.

El modelo publicado está en `Apr Superv nube/datos/modelos/politica.pt`. La
interfaz visual se abre con `Apr Superv nube/gui.bat` y lo selecciona por
defecto.

## Diagnóstico del modelo en bucle cerrado

Para entender de dónde vienen las colisiones se midió el modelo publicado sobre 150
escenarios de selección y sobre 150 escenarios de las rutas generadas para
entrenar (incluido el ~10 % reservado para validar), comparando en estos últimos su recorrido con el del planificador
desde las mismas condiciones iniciales:

| Medida | Resultado |
|---|---:|
| Vehículos que chocan en escenarios de selección | 95,4 % |
| Vehículos que chocan en escenarios de las rutas generadas | 92,7 % |
| Desvío mediano respecto al planificador a 1 s / 2 s / 5 s | 0,12 m / 0,31 m / 0,88 m |
| Margen con el que conduce el planificador | 0,10 m al mapa, 0,15 m a otros vehículos |
| Instante mediano del primer contacto | 4,2 s |
| Primer contacto contra el mapa | 80 % de los casos |

Con este modelo la tasa de colisión es casi la misma en los dos grupos, lo que
señala a la propia conducción. Al corregir las etiquetas apareció además una
diferencia clara entre escenarios vistos y nuevos, que se mide en «Memoria y
generalización». A los dos segundos la red ya se ha separado de la ruta del
planificador más que el margen con el que este conduce, y a partir de ahí se
encuentra en estados que el conjunto de datos no contiene: todas las rutas
grabadas van centradas en su trayectoria ideal y ninguna muestra cómo volver a
ella.

También se midió cada cuántos pasos conviene volver a consultar a la red. El
modelo predice diez pasos y los ejecuta todos antes de preguntar de nuevo. Al
consultar en cada paso la tasa de colisión se mantiene en el 95,4 %, mientras
que la de llegada baja del 94,4 % al 42,3 %. El refresco de diez pasos se
conserva como referencia.

## Revisión de las etiquetas de giro

El diagnóstico destapó un error en las etiquetas. El giro del volante se
reconstruía a partir de dos poses consecutivas con una arcotangente de dos
argumentos, que con velocidad negativa devuelve el ángulo desplazado ±π. El
valor es físicamente equivalente, porque la tangente se repite cada π, pero
queda fuera del rango del volante, y al recortarlo en la simulación se
convertía en giro máximo en el sentido contrario.

| Medida sobre las 612.770 muestras | Antes | Después |
|---|---:|---:|
| Muestras en marcha atrás con giro fuera de rango | 100 % (18 % del total) | 0 % |
| Varianza de la etiqueta de giro normalizada | 4,35 | 0,22 |
| Parte de la energía del giro aportada por la marcha atrás | 97 % | — |

Esto afecta a tres cosas a la vez: al objetivo que copia la red en marcha
atrás, al error de imitación —dominado por esas muestras, lo que ayuda a
explicar que apenas guardase relación con las colisiones— y a la entrada de
controles pasados, que llevaba el mismo valor. Todos los resultados de las
fases 1 a 8, incluidas las lecturas por eje y el modelo publicado, son
anteriores a esta corrección.

La corrección se aplica en dos sitios: en la generación
(`nucleo.muestras_supervisadas`), para las rutas futuras, y en la lectura de
los CSV (`entrenar.corregir_giro`), para las ya calculadas. Un volante real
nunca alcanza los 90°, así que el valor original se recupera sin ambigüedad y
las rutas generadas en la nube se aprovechan tal cual. Las muestras corregidas
están en `Apr Superv nube/datos/muestras_giro`.

### Fase 9: reválida con los datos corregidos

Como el error pudo alterar el orden entre configuraciones, la fase 9
(`fase9.py`) reentrena doce desde cero, con tres semillas y 320 épocas, igual
que la fase 3:

- la campeona de la fase 6 (5 × 2.048) y la ganadora de la fase 3 (4 × 2.048);
- seis de las cuarenta mejores de la fase 2, elegidas para ser lo más distintas
  posible entre sí en capas, anchura, activación, tasa de aprendizaje, lote,
  vecinos, horizonte, mezcla, Fourier y rayos;
- cuatro variantes de la campeona en los ejes más expuestos al error: historia
  de controles de 3 y de 10 pasos, dropout `0,35` y tasa de aprendizaje `0,001`.

Se entrena desde cero para que la nota de cada configuración refleje solo la
configuración. Estas son las medias de las tres semillas:

| Configuración | Nota media | Peor – mejor semilla |
|---|---:|---:|
| 5 × 2.048, tasa de aprendizaje `0,001` | 0,3034 | 0,2987 – 0,3095 |
| 5 × 2.048, la campeona de la fase 6 | 0,2939 | 0,2901 – 0,3006 |
| 4 × 2.048, la ganadora de la fase 3 | 0,2906 | 0,2899 – 0,2917 |
| 5 × 2.048, 3 controles pasados | 0,2877 | 0,2787 – 0,3058 |
| 5 × 2.048, dropout `0,35` | 0,2760 | 0,2674 – 0,2841 |
| Seis configuraciones diversas de la fase 2 | 0,230 – 0,275 | 0,1989 – 0,2824 |
| 5 × 2.048, 10 controles pasados | 0,2129 | 0,2073 – 0,2182 |

La campeona anterior multiplica su nota por 2,35 con la mitad de épocas. Las tres
primeras quedan a una distancia parecida a la que separa unas semillas de otras,
así que las tres pasan a la fase siguiente.

### Memoria y generalización

`diagnostico.py` mide la mejor red de la fase 9 (semilla 2) en 150 escenarios de
cada grupo, ahora con las rutas de entrenamiento y las de validación separadas:

| Grupo | Nota | Llegan | Chocan | Desvío mediano a 1 s / 2 s / 5 s |
|---|---:|---:|---:|---:|
| Entrenamiento | 0,659 | 99,7 % | 66,8 % | 0,09 m / 0,19 m / 0,42 m |
| Validación | 0,342 | 99,4 % | 83,9 % | 0,22 m / 0,73 m / 2,39 m |
| Selección | 0,323 | 98,7 % | 84,2 % | — |

Hay dos límites a la vez. La red conduce bastante mejor en lo que ya ha visto, lo
que indica sobreajuste. Y aun ahí choca en dos de cada tres casos, porque los
errores pequeños se acumulan. Dentro de lo probado en la fase 9, las redes
menores y el dropout más alto quedaron por debajo.

## DART: enseñar a recuperarse

Las rutas del planificador solo muestran una conducción ideal. **DART** añade
ejemplos de corrección: perturba al vehículo a lo largo de esas rutas y enseña a
la red la maniobra con la que vuelve a su trayectoria. `dart.py` lo hace a partir
de las rutas ya calculadas, sin coste de nube:

1. En cada instante de cada ruta aplica los controles del planificador con un
   sesgo y un ruido aleatorios durante 0,3–2 s. El vehículo acaba desviado de
   forma físicamente posible.
2. Un optimizador en GPU calcula los controles que lo devuelven a la ruta en el
   instante que le corresponde, lo que conserva la coordinación con la flota.
3. Descarta los casos en los que el vehículo desviado o su recuperación tocan el
   mapa o a otro vehículo.

Salen 490.405 muestras de recuperación, tras descartar el 19,5 %, que se suman a
las 612.770 originales. El desvío mediano es de 0,13 m y uno de cada diez supera
los 0,85 m, en el orden del que comete la red en sus primeros segundos. Los
escenarios de validación siguen apartados también aquí.

### Fase 10: DART frente a un control

`dart_afinar.py` sigue entrenando las tres mejores redes de la fase 9 durante 60
épocas, con tasa de aprendizaje `0,0003` y sus tres semillas. El grupo de
**control** recibe ese mismo entrenamiento extra solo con las muestras
originales, para separar el efecto de DART del de entrenar más:

| Red | Antes | Control | Con DART |
|---|---:|---:|---:|
| 5 × 2.048, tasa `0,001` | 0,3034 | 0,3095 | **0,3726** |
| 5 × 2.048, tasa `0,003` | 0,2939 | 0,3009 | 0,3565 |
| 4 × 2.048 | 0,2906 | 0,3024 | 0,3555 |

DART supera al control en las nueve parejas de red y semilla, con una ventaja
media de 0,05 a 0,06 por red. La época de cada afinado se elige entre seis
mediciones sobre selección, lo que favorece un poco a ambos grupos por igual.

El mismo diagnóstico, sobre la mejor configuración y la semilla 2, muestra qué
cambia en la conducción:

| Grupo | Nota antes → con DART | Chocan | Segundos tocando | Desvío a 5 s |
|---|---:|---:|---:|---:|
| Entrenamiento | 0,659 → 0,732 | 66,8 % → 63,4 % | 2,0 → 1,1 | 0,42 → 0,38 m |
| Validación | 0,342 → 0,444 | 83,9 % → 79,1 % | 4,2 → 3,5 | 2,39 → 1,88 m |
| Selección | 0,323 → 0,405 | 84,2 % → 80,5 % | 5,0 → 2,6 | — |

La red choca menos y pasa menos tiempo en contacto. Cuatro de cada cinco
vehículos siguen tocando algo en escenarios nuevos, de modo que las colisiones
continúan siendo el problema principal.

### Fase 11: cuánto DART

La fase 10 usó una sola dosis. `dart_barrido.py` repite el afinado de la mejor
red con la perturbación a la mitad, igual y al doble, y con la mitad, las mismas
y el doble de muestras de recuperación, siempre con tres semillas. La dosis
normal reutiliza los tres afinados de la fase 10.

Media de tres semillas en selección (base sin DART: `0,299–0,310`):

| Perturbación \ Muestras | Mitad | Igual | Doble |
| --- | ---: | ---: | ---: |
| Mitad | 0,3451 | 0,3675 | 0,3889 |
| Igual | 0,3490 | 0,3726 | **0,3896** |
| Doble | 0,3446 | 0,3604 | 0,3775 |

La cantidad de muestras manda: con cualquier perturbación, más muestras dan
mejor nota, sin señales de techo todavía. La fuerza de la perturbación apenas
importa entre la mitad y la normal, y la doble queda algo peor. Nueve de los 27
afinados eligieron la última época evaluada (60), así que también podrían
aprovechar más épocas.

### Fase 12: afinado con DART a fondo

Sigue la tendencia de la fase 11, con la perturbación normal, 100 épocas y tres
semillas (`dart_barrido.py --tanda 12`). Son siete variantes y 21 entrenamientos:

- **Cantidad:** tres y cuatro muestras de recuperación por instante. La dosis
  doble se repite con 100 épocas para separar el efecto de las muestras del de
  las épocas.
- **Tasa de aprendizaje del afinado:** `0,0001` y `0,001`, además de la habitual
  `0,0003`, con cuatro muestras por instante.
- **Red:** las otras dos configuraciones de la fase 10, también con cuatro
  muestras por instante.

La época de cada afinado se elige aquí entre diez mediciones, frente a las seis de
la fase 11, y eso por sí solo sube un poco la nota. Las comparaciones entre
variantes de esta fase no se ven afectadas; para comparar 60 y 100 épocas se
usará también la nota de la última época.

Los resultados se añadirán aquí cuando termine la tanda.

**DAgger** —dejar conducir a la red y pedir al planificador la acción correcta en
los estados que ella misma visita— queda como alternativa para las situaciones
que DART no cubra.

El conjunto de test ya se abrió en la fase 8. Cuando se mida en él el modelo
nuevo, se presentará como una segunda apertura.

# Parte III — Aprendizaje por refuerzo

La red deja de copiar rutas: conduce en el simulador, recibe recompensa por lo que
consigue y repite más lo que sale bien. El método es PPO, y el código está en
`Apr Refor/`.

## Cómo está planteado

- **Todos deciden a la vez.** Cada vehículo usa la misma red y solo ve su propio
  entorno. No hay orden de planificación.
- **Flotas variadas.** De 1 a 20 vehículos de tamaños y límites distintos, sobre el
  mapa actual, con escenarios nuevos continuamente.
- **Decisión ajustable.** La red devuelve hasta 1 s de controles y `ejecuta` dice
  cuántos pasos se cumplen antes de volver a decidir.
- **Sin freno de emergencia.** Solo se añadirá si el aprendizaje no basta para
  dejar los choques en cero.

La red ve lo mismo que la supervisada, más quién manda sobre quién y una *guía*: la
distancia y la dirección del camino hasta la meta, calculadas sobre el mapa.

## Recompensa

| Qué ocurre | Efecto |
| --- | --- |
| Pasa un segundo sin llegar | Castigo pequeño. No hay otro por «no llegar» |
| Choca | Lo peor posible: siempre más caro que esperar para siempre |
| Llega | Premio, mayor cuanto más centrado y, después, mejor orientado |
| Se acerca a la meta | Premio ligero por metro, medido rodeando los muros. Alejarse lo resta |

El tiempo que se castiga tiene una parte **individual** y una **social**. Cada segundo,
el vehículo pierde en proporción a:

> α · (1 si aún no ha llegado, 0 si ya ha llegado) + (1 − α) · S

**S**, de 0 a 1, es la parte de la flota que sigue sin llegar. **α** es lo individual que es
el vehículo y depende de su grupo:

| Grupo | α predeterminado | S cuenta a |
| --- | --- | --- |
| No absoluto, puesto k de G | (G − k) / G | Toda la flota |
| Absoluto (ambulancias, policía), puesto m de M | 1 − m / (2M) | Solo los absolutos |
| Cualquiera que ya ha llegado | 0 | Toda la flota |

El último grupo es siempre del todo social: solo le importa el total. En S, cada
absoluto pesa tanto como la flota entera, y por eso los demás se apartan. El reparto se
puede cambiar a mano; no se busca con Optuna porque define qué es un buen resultado. En
el 70 % de las flotas de entrenamiento se sortea, para que la red sirva para cualquiera.

Aquí no hay modos de preferencia: todo se expresa con grupos. Los de Hybrid A* solo se
usan al comparar, traducidos así: global es una flota de un único grupo; secuencial y
prioridades, los grupos del escenario. La comparación es por grupos: el refuerzo no
tiene prioridades individuales dentro de cada uno.

Al llegar, el vehículo se queda parado mientras se bajan los pasajeros, unos 10 s de
media con mucha variación (desviación de 6 s). Después puede
apartarse si estorba y no tiene que volver. Hybrid A* no permite esto, así que para
compararlos la red se examina también sin moverse tras llegar.

## Experimentos

1. **Partir de la mejor red supervisada o desde cero** (`experimento.py`): misma
   red, misma recompensa y misma práctica, con tres semillas cada una.
2. **Hiperparámetros con Optuna** (`buscar_rl.py`): vecinos, frecuencia de decisión,
   dropout, recompensa y, desde cero, también el tamaño de la red.
3. **Generalización** (`evaluar_rl.py --grandes`): flotas de 10 a 30 vehículos
   comparadas con Hybrid A* en los mismos escenarios (`grandes.py`).
4. **Comparación por grupos** (`evaluar_rl.py`): cuántos llegan y cuánto tardan en cada
   grupo y en toda la flota, contra Hybrid A* en 100 escenarios de examen
   (`referencia.py`).

La práctica se mide en horas de vehículo conducidas, no en ajustes, para que la
comparación sea justa entre redes que deciden con distinta frecuencia.

## Archivos

| Archivo | Para qué |
| --- | --- |
| `simulador.py`, `mapa.py`, `casos.py` | Miles de flotas a la vez, choques, recompensa y sorteo de escenarios |
| `red.py`, `entrenar_rl.py` | La red y su entrenamiento, reanudable si se corta |
| **`interfaz.bat`**, `interfaz.py` | Todo en una pantalla: la lista de modelos según se entrenan, el mapa para verlos conducir y los botones de los trabajos |
| `trabajos.py` | Lo que hacen esos botones: empezar, pausar y medir el avance |
| `verificar_rl.py` | Comprueba que la física y las entradas son las del supervisado |
