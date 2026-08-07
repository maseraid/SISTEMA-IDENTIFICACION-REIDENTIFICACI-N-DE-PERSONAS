# Sistema de Identificación y Re-Identificación de Personas — HOG + SVM (+ YOLO)

Sistema de visión artificial que **identifica** a una persona por su **rostro** en
una cámara y la **re-identifica** por su **cuerpo** en otra cámara distinta, donde
la cara ya no es visible. Es una reimplementación, con arquitectura simplificada,
del sistema de una tesis de la **ESPE Sede Latacunga (2023)**.

La idea del escenario es la de la tesis: la **cámara 1** capta a la persona de
frente (se ve la cara → sirve para *identificar*) y la **cámara 2** la observa de
espaldas (no se ve la cara, solo el cuerpo → sirve para *re-identificar*).

En todo el sistema, **YOLO detecta** (localiza dónde está la cara o el cuerpo) y el
**reconocimiento siempre es HOG + SVM** (el descriptor y el clasificador nunca
cambian). Se eliminó por completo la característica de *forma de caminar (marcha)*
del sistema original.

---

## Arquitectura

| Etapa | Qué reconoce | Detección | Descriptor | Clasificador |
|---|---|---|---|---|
| **Identificación** (cámara 1) | la **cara** | YOLO (`yolov8n-face`) | HOG (128×128) | SVM |
| **Re-identificación** (cámara 2) | el **cuerpo** | YOLO (`yolov8n`, clase *person*) | HOG (64×128) | SVM |

Hay **dos modelos HOG + SVM independientes**: uno para rostro y otro para cuerpo,
cada uno entrenado y guardado por separado.

**Flujo de datos:**

```
   ENTRENAMIENTO
   Data/rostro/<persona>/ ─┐
   Data/cuerpo/<persona>/ ─┴─► 2_entrenar.py ─► HOG ─► SVM ─► modelos/*.joblib

   INFERENCIA
   Cámara 1 ─► 3_identificar.py    : YOLO(cara)   ─► HOG ─► SVM ─► nombre + %
   Cámara 2 ─► 4_reidentificar.py  : YOLO(cuerpo) ─► HOG ─► SVM ─► nombre + %

   VALIDACIÓN
   5_evaluar.py ─► accuracy / precisión / recall / F1 + matrices de confusión
```

---

## Tecnologías

- **Python 3.8+**
- **OpenCV** (`opencv-python`) — lectura de video, procesamiento de imagen y
  descriptor `cv2.HOGDescriptor`.
- **Ultralytics YOLOv8** + **PyTorch** — detección de rostros y de cuerpos.
- **scikit-learn** — clasificador `SVC` dentro de un `Pipeline` con `StandardScaler`.
- **scikit-image**, **NumPy**, **joblib**, **matplotlib**.

---

## Estructura del proyecto

```
ReID_HOG_SVM/
├── config.py                    # Configuración central (rutas, HOG, SVM, umbrales, YOLO)
├── main.py                      # Menú interactivo (flujo completo por consola)
│
├── 1_generar_dataset.py         # Crear dataset de UNA persona desde video/webcam
├── 2_entrenar.py                # Entrenar los modelos HOG + SVM (rostro y cuerpo)
├── 3_identificar.py             # Cámara 1: identificar por ROSTRO
├── 4_reidentificar.py           # Cámara 2: re-identificar por CUERPO
├── 5_evaluar.py                 # Validación: métricas + matrices de confusión
│
├── reconocer.py                 # Identifica (cara) y reidentifica (cuerpo) en un mismo video
├── id_reid.py                   # Identifica por cara y captura cuerpos etiquetados solos
├── generar_dataset_tracking.py  # Llena rostro Y cuerpo desde 1 video usando tracking (IDs)
├── recortar_dataset.py          # Convierte fotos completas en recortes de cara/cuerpo
├── aumentar_dataset.py          # Data augmentation de los datasets
│
├── src/
│   ├── caracteristicas.py       # ExtractorHOG (128×128 rostro / 64×128 cuerpo)
│   ├── deteccion.py             # DetectorPersonasYOLO (cuerpo, yolov8n)
│   ├── deteccion_rostro.py      # DetectorRostrosYOLO (cara, yolov8n-face)
│   ├── modelo.py                # ModeloReID (SVM: entrenar / predecir / guardar / cargar)
│   ├── dataset.py               # Carga y resumen de Data/<tipo>/<persona>/
│   ├── inferencia.py            # Bucle de inferencia común (identificar / reidentificar)
│   ├── visual.py                # Dibujo de recuadros, nombre y % de confianza
│   └── imagen_io.py             # Lectura/escritura de imágenes con rutas con tildes/ñ
│
├── Data/                        # Dataset (se genera):  Data/rostro/<persona>/  y  Data/cuerpo/<persona>/
├── modelos/                     # Modelos entrenados (.joblib) y pesos YOLO (.pt)
├── resultados/                  # Métricas y matrices de confusión (PNG)
├── Videos/                      # Videos de entrada (opcional)
└── requirements.txt
```

---

## Instalación

1. **Clonar / descargar** el proyecto y entrar en la carpeta:

```bash
   cd ReID_HOG_SVM
```

2. **(Recomendado) crear un entorno virtual:**

```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux / macOS:
   source venv/bin/activate
```

3. **Instalar dependencias:**

```bash
   pip install -r requirements.txt
```

4. **Descargar los pesos de YOLO** y colocarlos en `modelos/`:

   - `yolov8n-face.pt` — **obligatorio** para la identificación por rostro.
     Debes descargarlo manualmente y ponerlo en `modelos/yolov8n-face.pt`.
   - `yolov8n.pt` — para detectar cuerpos. Si no está, **Ultralytics lo descarga
     automáticamente** la primera vez.

---

## Organización de los datos

El dataset se organiza por **tipo** y luego por **persona**:

```
Data/
├── rostro/
│   ├── danilo/      ← recortes de la CARA de "danilo"
│   └── christopher/
└── cuerpo/
    ├── danilo/      ← recortes del CUERPO de "danilo"
    └── christopher/
```

Cada subcarpeta es una **clase** (una persona). El nombre de la carpeta es la
etiqueta que devolverá el sistema al reconocerla.

---

## Uso

La forma más simple es el **menú interactivo**:

```bash
python main.py
```

Muestra el estado del dataset y los modelos, y ofrece: generar dataset, entrenar,
identificar, re-identificar y validar. También puedes ejecutar cada paso por
separado, como se describe abajo.

### 1) Generar el dataset

Captura recortes de una persona desde un video o la webcam:

```bash
# Rostro (cámara 1, de frente)
python 1_generar_dataset.py --tipo rostro --nombre danilo --video Videos/danilo_cam1.mp4

# Cuerpo (cámara 2, de espaldas)
python 1_generar_dataset.py --tipo cuerpo --nombre danilo --video Videos/danilo_cam2.mp4

# Desde webcam
python 1_generar_dataset.py --tipo rostro --nombre danilo --camara 0
```

Los recortes se redimensionan a la ventana HOG correspondiente y se guardan en
`Data/<tipo>/<persona>/`. Por defecto se capturan hasta **300** imágenes por persona.

**Alternativas para armar el dataset más rápido:**

- **`generar_dataset_tracking.py`** — a partir de **un solo video**, usa
  **seguimiento (tracking) de YOLO** para asignar un ID estable a cada persona.
  Mientras la cara es visible guarda recortes de **rostro**; cuando deja de verse,
  guarda recortes de **cuerpo**. Así el mismo ID enlaza la cara (de frente) con el
  cuerpo (de espaldas) y llena `Data/rostro/` y `Data/cuerpo/` a la vez.
- **`id_reid.py`** — identifica por rostro y, mientras la cara sea visible, **captura
  automáticamente recortes del cuerpo etiquetados** con el nombre reconocido
  (sin nombrar carpetas a mano). Opcionalmente aplica *data augmentation* a los
  cuerpos recién capturados al terminar.
- **`recortar_dataset.py`** — si ya tienes **fotos completas**, las convierte en
  recortes de cara/cuerpo (guarda un respaldo de los originales), para que el
  entrenamiento coincida con lo que se ve en producción.
- **`aumentar_dataset.py`** — genera variantes (espejo, rotación, zoom,
  desplazamiento, brillo/contraste, desenfoque y ruido) para tener más ejemplos y
  modelos más robustos. Es **incremental** (solo aumenta las fotos nuevas); con
  `--rehacer` rehace todo.

### 2) Entrenar los modelos

```bash
# Entrena ambos modelos (si hay datos de rostro y de cuerpo)
python 2_entrenar.py

# Solo uno, o ajustando el SVM
python 2_entrenar.py --tipo rostro
python 2_entrenar.py --tipo cuerpo --kernel linear --C 1.0
```

Por cada tipo: carga el dataset, extrae el vector HOG de cada imagen, divide en
entrenamiento/prueba (**25 %** de prueba), entrena un **SVM**, muestra métricas
(accuracy, precisión, recall, F1) y guarda el modelo en:

- `modelos/reid_rostro_hog_svm.joblib`
- `modelos/reid_cuerpo_hog_svm.joblib`

### 3) Identificar por rostro (cámara 1)

```bash
python 3_identificar.py --video Videos/danilo_cam1.mp4
python 3_identificar.py --camara 0
```

YOLO detecta la cara → HOG la describe → SVM predice la identidad. Dibuja el
recuadro con el nombre y el **% de confianza** (o `desconocido` si la confianza es
menor que el umbral).

### 4) Re-identificar por cuerpo (cámara 2)

```bash
python 4_reidentificar.py --video Videos/danilo_cam2.mp4
python 4_reidentificar.py --camara 1
```

YOLO detecta el cuerpo → HOG lo describe → SVM predice a quién corresponde, usando
**únicamente HOG y SVM**.

### Identificar y re-identificar en un mismo video

```bash
python reconocer.py --video Videos/mi_video.mp4
python reconocer.py --camara 0 --umbral-rostro 0.7 --umbral-cuerpo 0.5
```

Por cada persona del fotograma: si se le ve la cara, la **identifica** (recuadro
verde); si no, **re-identifica** su cuerpo (recuadro azul).

### 5) Validar (métricas + matrices de confusión)

```bash
python 5_evaluar.py
python 5_evaluar.py --tipo cuerpo
```

Genera en `resultados/`, por cada tipo: métricas globales (accuracy, precisión,
recall, F1), reporte por clase, la **matriz de confusión multiclase** (PNG) y una
**matriz binaria one-vs-rest** por persona (VP / FN / FP / VN), como en la tesis.

**Opciones comunes de los scripts de video** (`3`, `4`, `reconocer`, `id_reid`):

| Opción | Efecto |
|---|---|
| `--video RUTA` / `--camara N` | Fuente: archivo de video o índice de webcam |
| `--umbral 0.7` | Umbral de confianza para aceptar la identidad |
| `--sin-deteccion` | Clasifica el fotograma completo (sin usar YOLO) |
| `--guardar salida.mp4` | Guarda el video anotado |
| `--no-mostrar` | No abre ventana (útil junto con `--guardar`) |
| `--pantalla-completa` | Abre la ventana de video a pantalla completa |

---

## ¿Cómo funciona por dentro?

- **HOG (Histogram of Oriented Gradients).** Cada recorte se pasa a escala de grises
  y se redimensiona a la ventana del tipo (**128×128** rostro, **64×128** cuerpo).
  Con bloques 16×16, paso 8×8, celdas 8×8 y 9 bins, `cv2.HOGDescriptor` produce un
  vector que describe la forma/estructura de la persona (referencia: Dalal &
  Triggs, 2005).
- **SVM (Support Vector Machine).** Los vectores HOG entran a un `Pipeline` de
  scikit-learn: `StandardScaler` + `SVC` (kernel **RBF**, `C=10`, `gamma=scale`,
  `probability=True`). En inferencia se usa `predict_proba`, se toma la clase con
  mayor probabilidad y, si esa confianza es menor que el umbral, se devuelve
  **`desconocido`** (referencia: Cortes & Vapnik, 1995).
- **Umbrales independientes.** Rostro (identificación) y cuerpo (re-identificación)
  tienen su propio umbral de confianza, ajustables por separado.
- **Persistencia.** Cada modelo se serializa con `joblib` e incluye el pipeline
  entrenado, la lista de clases (índice → nombre) y los parámetros HOG usados, para
  poder reconstruir el extractor exactamente igual al cargar.
- **Lectura/escritura Unicode.** `imagen_io.py` lee y escribe imágenes con `numpy`
  + `cv2.imdecode/imencode` para soportar rutas con acentos y `ñ`
  (p. ej. nombres como *"Christopher Guaña"*), donde `cv2.imread/imwrite` fallan.

---

## Parámetros configurables (`config.py`)

| Parámetro | Valor por defecto | Descripción |
|---|---|---|
| `HOG_ROSTRO_WIN_SIZE` | `(128, 128)` | Ventana HOG del rostro |
| `HOG_CUERPO_WIN_SIZE` | `(64, 128)` | Ventana HOG del cuerpo |
| `SVM_KERNEL` / `SVM_C` / `SVM_GAMMA` | `rbf` / `10.0` / `scale` | Configuración del SVM |
| `UMBRAL_ROSTRO` | `0.70` | Umbral de confianza para identificar (cara) |
| `UMBRAL_CUERPO` | `0.60` | Umbral de confianza para re-identificar (cuerpo) |
| `YOLO_CONF` / `YOLO_PERSONA_CONF` | `0.35` / `0.40` | Confianza mínima de YOLO (cara / cuerpo) |
| `NUM_IMAGENES_DATASET` | `300` | Imágenes a capturar por persona |
| `TEST_SIZE` | `0.25` | Proporción de datos para prueba |
| `PROC_ANCHO` | `960` | Ancho al que se procesa/muestra cada fotograma |

---

## Salidas

- `modelos/reid_rostro_hog_svm.joblib` y `modelos/reid_cuerpo_hog_svm.joblib` — los
  clasificadores entrenados.
- `resultados/` — matrices de confusión (multiclase y binarias one-vs-rest) y las
  métricas de cada modelo.
- Videos anotados `.mp4` cuando se usa `--guardar`.

---

## Créditos y referencias

- Basado en el sistema de la tesis de **re-identificación de personas** de la
  **Universidad de las Fuerzas Armadas ESPE — Sede Latacunga (2023)**.
- HOG: Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human
  Detection.*
- SVM: Cortes, C., & Vapnik, V. (1995). *Support-Vector Networks.*
- Detección: **Ultralytics YOLOv8**.
