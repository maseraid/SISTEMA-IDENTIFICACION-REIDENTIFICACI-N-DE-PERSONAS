# Sistema de Re-Identificación de personas — **Rostro (YOLO+HOG+SVM)** y **Cuerpo (HOG+SVM)**

Reimplementación del proyecto de la tesis *"Sistema de Re-Identificación de
personas a través de las características biométricas: facial y la forma de
caminar y softbiométricas..."* (ESPE Sede Latacunga, 2023), con la
**arquitectura solicitada:**

> - **IDENTIFICACIÓN (cámara 1) → por el ROSTRO:** **YOLO + HOG + SVM**
>   (YOLO detecta la cara, HOG la describe, SVM decide de quién es).
> - **RE-IDENTIFICACIÓN (cámara 2) → por el CUERPO:** **solo HOG + SVM**.
> - **Se elimina la "forma de caminar" (marcha).** Nos quedamos únicamente con
>   *identificar la cara* y *re-identificar el cuerpo*.

---

## 1. De la tesis a este proyecto

La tesis usaba dos cámaras no superpuestas: la **cámara 1** capta a la persona de
frente (se ve la cara) y la **cámara 2** la observa de espaldas (no se ve la
cara, solo el cuerpo). Combinaba varias técnicas (rostro con LBPH, marcha con
GEI+CNN, soft-biométrico con HSV/LBP, fusión por promedio ponderado).

Esta versión simplifica y reorganiza el sistema así:

| Etapa | Qué reconoce | Detección | Descriptor | Clasificador |
|---|---|---|---|---|
| **Identificación** (cámara 1) | la **cara** | **YOLO** (`yolov8n-face`) | **HOG** (128×128) | **SVM** |
| **Re-identificación** (cámara 2) | el **cuerpo** | **YOLO** (`yolov8n`) | **HOG** (64×128) | **SVM** |

- **La marcha (forma de caminar) se elimina** por completo.
- En ambos casos, **YOLO detecta** (dónde está la cara / el cuerpo) y el
  **reconocimiento es HOG + SVM** (el descriptor y el clasificador nunca cambian).
- La identificación usa `yolov8n-face` para la cara; la re-identificación usa
  `yolov8n` (clase `person`) para el cuerpo.

Hay por tanto **dos modelos HOG+SVM independientes**: uno para rostro y otro
para cuerpo.

---

## 2. Arquitectura

```
                       ┌──────────── ENTRENAMIENTO ────────────┐
 Video cámara 1  →  1_generar_dataset.py --tipo rostro  →  Data/rostro/<persona>/
 Video cámara 2  →  1_generar_dataset.py --tipo cuerpo  →  Data/cuerpo/<persona>/
                                    │
                                    ▼
             2_entrenar.py:  HOG(rostro)→SVM   y   HOG(cuerpo)→SVM
                                    │
                     modelos/reid_rostro_hog_svm.joblib
                     modelos/reid_cuerpo_hog_svm.joblib
                       └───────────────────────────────────────┘

                       ┌──────────── INFERENCIA ───────────────┐
 Cámara 1 → 3_identificar.py :  YOLO(cara) → HOG → SVM → nombre + %
 Cámara 2 → 4_reidentificar.py: HOG(cuerpo)+SVM → HOG → SVM → nombre + %
                       └───────────────────────────────────────┘

                       ┌──────────── VALIDACIÓN ───────────────┐
             5_evaluar.py → accuracy / precisión / recall + matrices de confusión
                       └───────────────────────────────────────┘
```

### Estructura de archivos

```
ReID_HOG_SVM/
├── config.py                 # Parámetros (rutas, HOG rostro/cuerpo, SVM, YOLO, umbrales)
├── src/
│   ├── caracteristicas.py    # ExtractorHOG (128×128 rostro / 64×128 cuerpo)
│   ├── deteccion.py          # DetectorPersonasYOLO → YOLO yolov8n (cuerpo)
│   ├── deteccion_rostro.py   # DetectorRostrosYOLO → YOLOv8-face (rostro)
│   ├── dataset.py            # Carga de Data/<tipo>/<persona>/
│   ├── imagen_io.py          # Lectura/escritura de imágenes con tildes/ñ
│   ├── modelo.py             # ModeloReID → SVM (entrenar/guardar/predecir)
│   ├── inferencia.py         # Bucle común identificar/re-identificar
│   └── visual.py             # Dibujo de recuadros y etiquetas
├── 1_generar_dataset.py      # Crear dataset desde video/cámara (--tipo rostro|cuerpo)
├── recortar_dataset.py       # Recortar caras/cuerpos desde fotos
├── generar_dataset_tracking.py # Dataset rostro+cuerpo desde un video con tracking
├── 2_entrenar.py             # Entrenar modelos HOG+SVM (--tipo rostro|cuerpo|ambos)
├── 3_identificar.py          # Cámara 1: IDENTIFICACIÓN por rostro (YOLO+HOG+SVM)
├── 4_reidentificar.py        # Cámara 2: RE-IDENTIFICACIÓN por cuerpo (YOLO+HOG+SVM)
├── reconocer.py              # Combinado: cara→identifica / sin cara→reidentifica
├── 5_evaluar.py              # Validación + matrices de confusión (--tipo)
├── main.py                   # Menú interactivo con todo el flujo
├── requirements.txt
├── modelos/
│   ├── yolov8n-face.pt       # Modelo YOLO de rostros (incluido)
│   └── yolov8n.pt            # Modelo YOLO de personas/cuerpo (incluido)
├── Data/                     # (se genera) Data/rostro/  y  Data/cuerpo/
├── Videos/                   # (se genera) videos de entrada
└── resultados/               # (se genera) matrices de confusión, reportes
```

---

## 3. Instalación

Requiere **Python 3.8+**.

```bash
cd ReID_HOG_SVM
pip install -r requirements.txt
```

Dependencias: `opencv-python`, `numpy`, `scikit-learn`, `scikit-image`,
`joblib`, `matplotlib`, y para la detección de rostros **`ultralytics`** +
**`torch`** (YOLOv8).

**Modelo YOLO de rostros:** el archivo `modelos/yolov8n-face.pt` ya viene
incluido. Si faltara, descarga un modelo YOLOv8-face (p. ej.
`yolov8n-face-lindevs.pt` desde los *releases* de
`github.com/lindevs/yolov8-face`) y guárdalo como `modelos/yolov8n-face.pt`.

---

## 4. Uso rápido

**1) Prepara el dataset** (elige una vía):
```bash
python recortar_dataset.py --tipo rostro                                   # desde fotos
python 1_generar_dataset.py --tipo rostro --nombre Juan --video Videos/juan.mp4   # desde video
python generar_dataset_tracking.py --video Videos/tres_personas.mp4        # varias personas (rostro+cuerpo)
```
**2) Entrena y valida:**
```bash
python 2_entrenar.py
python 5_evaluar.py
```
**3) Prueba en un video:**
```bash
python 3_identificar.py   --video Videos/prueba.mp4     # solo cara
python 4_reidentificar.py --video Videos/prueba.mp4     # solo cuerpo
python reconocer.py       --video Videos/prueba.mp4     # cara→identifica / sin cara→reidentifica
```

> **Necesitas al menos 2 personas** en el dataset (el SVM distingue entre
> identidades). Usa el **mismo nombre** de carpeta en `Data/rostro/` y
> `Data/cuerpo/` para la misma persona.

O ejecuta el menú:

```bash
python main.py
```

---

## 5. Uso con datos reales (2 cámaras)

### Paso 1 — Generar los datasets
La cámara 1 ve la cara → dataset de **rostro**. La cámara 2 ve el cuerpo →
dataset de **cuerpo**.

```bash
# Rostro (cámara 1): YOLO recorta la cara
python 1_generar_dataset.py --tipo rostro --nombre danilo --video Videos/danilo_cam1.mp4
python 1_generar_dataset.py --tipo rostro --nombre luis   --video Videos/luis_cam1.mp4

# Cuerpo (cámara 2): HOG+SVM recorta el cuerpo
python 1_generar_dataset.py --tipo cuerpo --nombre danilo --video Videos/danilo_cam2.mp4
python 1_generar_dataset.py --tipo cuerpo --nombre luis   --video Videos/luis_cam2.mp4
```
- `--n 300` controla cuántas imágenes capturar (300 como en la tesis).
- `--sin-deteccion` usa el fotograma completo (si el video ya viene recortado).

### Paso 2 — Entrenar los modelos HOG+SVM
```bash
python 2_entrenar.py                 # entrena rostro y cuerpo
python 2_entrenar.py --tipo rostro   # solo rostro
```

### Paso 3 — Identificar por rostro (Cámara 1)
```bash
python 3_identificar.py --video Videos/prueba_cam1.mp4
python 3_identificar.py --camara 0
```

### Paso 4 — Re-identificar por cuerpo (Cámara 2, **solo HOG+SVM**)
```bash
python 4_reidentificar.py --video Videos/prueba_cam2.mp4
python 4_reidentificar.py --camara 1
```
Cada persona se enmarca en **verde** (reconocida) o **rojo** (`desconocido`),
con el porcentaje de confianza del SVM. Si la confianza no supera el umbral del
tipo (`UMBRAL_ROSTRO` para identificar / `UMBRAL_CUERPO` para reidentificar), se
marca como `desconocido`. Cada uno se ajusta por separado en `config.py` o con
`--umbral` en la línea de comandos.

### Paso 5 — Validar
```bash
python 5_evaluar.py
```
Genera en `resultados/`, por cada modelo (rostro y cuerpo): matriz de confusión
multiclase, una matriz one-vs-rest por persona (VP/FN/FP/VN + accuracy, como en
la tesis) y un `reporte_evaluacion_<tipo>.txt`.

---

## 6. Detalle técnico

### Detección de rostros — YOLO (`src/deteccion_rostro.py`)
- Modelo **YOLOv8-face** (`ultralytics`), 1 clase: `face`.
- Devuelve las cajas de los rostros con su confianza; se añade un margen
  configurable (`ROSTRO_MARGEN`) antes de recortar.

### Detección de cuerpos — YOLO (`src/deteccion.py`)
- `DetectorPersonasYOLO`: modelo `yolov8n` (clase `person`) localiza el cuerpo.
  El reconocimiento posterior sigue siendo HOG + SVM.

### Descriptor HOG (`src/caracteristicas.py`)
- **Rostro:** ventana `64×64` → vector de **1764** dimensiones.
- **Cuerpo:** ventana `64×128` (Dalal & Triggs) → vector de **3780** dimensiones.

### Clasificador SVM (`src/modelo.py`)
- `Pipeline(StandardScaler → SVC(kernel='rbf', probability=True))` de
  scikit-learn, uno por tipo. `predict_proba` da la confianza; por debajo del
  umbral → `desconocido`.

---

## 7. Notas y limitaciones

- Los resultados dependen de la **calidad de captura**: iluminación, pose,
  nitidez y el tamaño aparente de la cara/cuerpo en el video.
- La identificación por rostro necesita que la cara sea visible y de tamaño
  suficiente para que YOLO la detecte (cámara frontal, como en la tesis).
- La re-identificación por cuerpo funciona mejor con la persona de cuerpo
  (más o menos) completo. Si tus videos ya vienen recortados por persona, usa
  `--sin-deteccion`.

---

### Créditos
Basado en la tesis de Chicaiza Chicaiza, B. S. y Arteaga Chapi, L. S. (2023),
Universidad de las Fuerzas Armadas ESPE – Sede Latacunga. Arquitectura adaptada
a: identificación de rostro con YOLO+HOG+SVM y re-identificación de cuerpo con
HOG+SVM (sin marcha), según lo solicitado.
