# -*- coding: utf-8 -*-
"""
config.py
=========
Configuracion central del sistema de Re-Identificacion de personas.

Reimplementacion del sistema de la tesis ESPE-L (2023) con esta arquitectura
(segun lo solicitado):

    IDENTIFICACION (camara 1)  ->  por el ROSTRO (cara)
        Deteccion : YOLO (yolov8n-face)
        Descriptor: HOG
        Clasificador: SVM

    RE-IDENTIFICACION (camara 2)  ->  por el CUERPO
        Deteccion : HOG + SVM (detector de peatones de OpenCV)
        Descriptor: HOG
        Clasificador: SVM

Se ELIMINA la caracteristica "forma de caminar" (marcha) del sistema original.
Nos quedamos unicamente con: identificar la cara y re-identificar el cuerpo.
"""

import os

# Tipos de modelo/caracteristica del sistema.
TIPO_ROSTRO = "rostro"
TIPO_CUERPO = "cuerpo"
TIPOS = (TIPO_ROSTRO, TIPO_CUERPO)

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "Data")            # Data/<tipo>/<persona>/*.jpg
VIDEOS_DIR = os.path.join(BASE_DIR, "Videos")
MODELOS_DIR = os.path.join(BASE_DIR, "modelos")
RESULTADOS_DIR = os.path.join(BASE_DIR, "resultados")

# Carpetas de datos por tipo (cada una contiene subcarpetas <persona>/).
DATA_ROSTRO_DIR = os.path.join(DATA_DIR, TIPO_ROSTRO)
DATA_CUERPO_DIR = os.path.join(DATA_DIR, TIPO_CUERPO)

# Modelos SVM entrenados por tipo.
RUTA_MODELO_ROSTRO = os.path.join(MODELOS_DIR, "reid_rostro_hog_svm.joblib")
RUTA_MODELO_CUERPO = os.path.join(MODELOS_DIR, "reid_cuerpo_hog_svm.joblib")

# Modelo YOLO para deteccion de rostros (identificacion).
RUTA_YOLO_ROSTRO = os.path.join(MODELOS_DIR, "yolov8n-face.pt")

# Modelo YOLO para deteccion/seguimiento de personas (torso/cuerpo con tracking).
RUTA_YOLO_PERSONA = os.path.join(MODELOS_DIR, "yolov8n.pt")
YOLO_PERSONA_CONF = 0.40   # Confianza minima para detectar una persona


def data_dir_de(tipo):
    return DATA_ROSTRO_DIR if tipo == TIPO_ROSTRO else DATA_CUERPO_DIR


def ruta_modelo_de(tipo):
    return RUTA_MODELO_ROSTRO if tipo == TIPO_ROSTRO else RUTA_MODELO_CUERPO


# ---------------------------------------------------------------------------
# Parametros del descriptor HOG
# ---------------------------------------------------------------------------
# CUERPO: ventana estandar de Dalal & Triggs (2005) para cuerpo completo.
#         Vector HOG resultante = 3780 dimensiones.
HOG_CUERPO_WIN_SIZE = (64, 128)   # (ancho, alto)

# ROSTRO: ventana cuadrada para la cara. Vector HOG = 8100 dimensiones.
HOG_ROSTRO_WIN_SIZE = (128, 128)

# Parametros comunes de bloque/celda para ambos.
HOG_BLOCK_SIZE = (16, 16)
HOG_BLOCK_STRIDE = (8, 8)
HOG_CELL_SIZE = (8, 8)
HOG_NBINS = 9


def hog_win_size_de(tipo):
    return HOG_ROSTRO_WIN_SIZE if tipo == TIPO_ROSTRO else HOG_CUERPO_WIN_SIZE


def tam_recorte_de(tipo):
    """Tamano (ancho, alto) al que se normaliza cada recorte antes del HOG."""
    return hog_win_size_de(tipo)


# ---------------------------------------------------------------------------
# Parametros del clasificador SVM
# ---------------------------------------------------------------------------
SVM_KERNEL = "rbf"       # 'linear' (clasico Dalal-Triggs) o 'rbf'
SVM_C = 10.0
SVM_GAMMA = "scale"

# ---------------------------------------------------------------------------
# Deteccion de rostros por YOLO (identificacion / rostro)
# ---------------------------------------------------------------------------
YOLO_CONF = 0.35         # Confianza minima de deteccion de rostro
YOLO_IMGSZ = 640         # Tamano de entrada de YOLO
# Margen (proporcion) que se anade alrededor del rostro al recortar.
ROSTRO_MARGEN = 0.15

# ---------------------------------------------------------------------------
# Parametros generales
# ---------------------------------------------------------------------------
# Umbral de confianza del SVM. Por debajo -> "desconocido".
# Separados para ajustar la identificacion (rostro) y la reidentificacion
# (cuerpo) de forma independiente.
UMBRAL_ROSTRO = 0.70   # identificacion (cara)
UMBRAL_CUERPO = 0.60   # reidentificacion (cuerpo)


def umbral_de(tipo):
    """Devuelve el umbral de confianza segun el tipo (rostro / cuerpo)."""
    return UMBRAL_ROSTRO if tipo == TIPO_ROSTRO else UMBRAL_CUERPO

# Numero de imagenes a capturar por persona al generar el dataset.
NUM_IMAGENES_DATASET = 300

TEST_SIZE = 0.25
RANDOM_STATE = 0

ETIQUETA_DESCONOCIDO = "desconocido"

# ---------------------------------------------------------------------------
# Visualizacion del video (identificar / reidentificar)
# ---------------------------------------------------------------------------
# Ancho (px) al que se procesa y muestra cada fotograma. El alto se calcula
# manteniendo la proporcion original del video (evita caras/cuerpos aplastados).
# Subelo (p.ej. 1280) para una ventana mas grande y nitida; bajalo si va lento.
PROC_ANCHO = 960
# Abrir la ventana de video directamente a pantalla completa.
VENTANA_PANTALLA_COMPLETA = False

# Tamano del texto en los recuadros de identificacion / reidentificacion.
# Afecta a 3_identificar, 4_reidentificar, reconocer e id_reid.
# Sube FUENTE_ESCALA para letra mas grande; baja para mas pequena.
FUENTE_ESCALA = 0.5    # tamano de la letra (p.ej. 0.4 pequena, 1.0 grande)
FUENTE_GROSOR = 1      # grosor del trazo de la letra


def asegurar_directorios():
    """Crea las carpetas del proyecto si no existen."""
    for d in (DATA_DIR, DATA_ROSTRO_DIR, DATA_CUERPO_DIR,
              VIDEOS_DIR, MODELOS_DIR, RESULTADOS_DIR):
        os.makedirs(d, exist_ok=True)
