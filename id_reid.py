# -*- coding: utf-8 -*-
"""
id_reid.py
==========
Identifica por ROSTRO y, mientras la cara sea visible, CAPTURA recortes del
CUERPO etiquetados automaticamente con el nombre de la persona identificada.
Cuando la cara NO es visible, RE-IDENTIFICA el cuerpo (solo muestra, no captura).

Idea: sirve para construir el dataset de cuerpo (torsos) sin nombrar carpetas a
mano: la CARA pone la etiqueta y se guardan N recortes del cuerpo en
    Data/cuerpo/<nombre_identificado>/

Modelos (los mismos que reconocer.py / 3_identificar.py):
    - Rostro: DetectorRostrosYOLO (yolov8n-face) + modelo reid_rostro_hog_svm.
    - Cuerpo: YOLO (yolov8n) + modelo reid_cuerpo_hog_svm.
    - Umbrales: config.UMBRAL_ROSTRO / config.UMBRAL_CUERPO.

Comportamiento por persona detectada en cada fotograma:
    - Si tiene CARA e IDENTIFICA (nombre != desconocido):
        guarda el recorte del cuerpo (hasta N=100) en Data/cuerpo/<nombre>/  (VERDE).
    - Si tiene CARA pero es 'desconocido': no captura (ROJO).
    - Si NO tiene cara: RE-IDENTIFICA el cuerpo y lo muestra (AZUL/ROJO), sin capturar.

Uso:
    python id_reid.py --video "Videos/mi_video.mp4"
    python id_reid.py --camara 0 --n 100
    python id_reid.py --video v.mp4 --salida DatasetPrueba --no-mostrar
"""

import os
import argparse
from collections import defaultdict

import cv2

import config
from src.inferencia import construir, _redimensionar
from src import visual, imagen_io

VERDE = (0, 200, 0)
AZUL = (255, 0, 0)
ROJO = (0, 0, 255)
GRIS = (150, 150, 150)

# ---------------------------------------------------------------------------
# INTERRUPTOR de data augmentation al terminar la captura.
# ---------------------------------------------------------------------------
# Si True: al acabar el video se genera data augmentation SOLO de los cuerpos
# recien capturados (reutiliza aumentar_dataset.py). Si False: no se aumenta.
AUMENTAR_AL_TERMINAR = True
N_AUG_CAPTURA = 3   # variantes generadas por cada cuerpo capturado


def _cara_dentro_de_cuerpo(cara, cuerpo):
    """True si el centro de la cara cae dentro de la caja del cuerpo."""
    cx = cara[0] + cara[2] / 2.0
    cy = cara[1] + cara[3] / 2.0
    x, y, w, h = cuerpo[:4]
    return x <= cx <= x + w and y <= cy <= y + h


def _dibujar(frame, caja, texto, color):
    x, y, w, h = caja[:4]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX,
                                  config.FUENTE_ESCALA, config.FUENTE_GROSOR)
    y_top = max(y + 4, 34) if (y - th - 8 < 32) else (y - th - 8)
    cv2.rectangle(frame, (x, y_top), (x + tw + 6, y_top + th + 10), color, -1)
    cv2.putText(frame, texto, (x + 3, y_top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, config.FUENTE_ESCALA,
                (255, 255, 255), config.FUENTE_GROSOR)


def _n_existentes(carpeta):
    if not os.path.isdir(carpeta):
        return 0
    return sum(1 for a in os.listdir(carpeta) if a.lower().endswith(".jpg"))


def procesar(fuente, usar_camara=False, n_captura=75, umbral_rostro=None,
             umbral_cuerpo=None, salida=None, salto=1, mostrar=True,
             guardar_salida=None, pantalla_completa=config.VENTANA_PANTALLA_COMPLETA):
    if umbral_rostro is None:
        umbral_rostro = config.UMBRAL_ROSTRO
    if umbral_cuerpo is None:
        umbral_cuerpo = config.UMBRAL_CUERPO

    dir_cuerpo = os.path.join(salida or config.DATA_DIR, config.TIPO_CUERPO)
    os.makedirs(dir_cuerpo, exist_ok=True)
    tam_cuerpo = config.tam_recorte_de(config.TIPO_CUERPO)

    # Modelo de rostro (obligatorio) y de cuerpo (para reidentificar).
    det_rostro, modelo_rostro, ext_rostro = construir(config.TIPO_ROSTRO)
    try:
        det_cuerpo, modelo_cuerpo, ext_cuerpo = construir(config.TIPO_CUERPO)
    except FileNotFoundError:
        print("[AVISO] No hay modelo de cuerpo: se podra CAPTURAR (por rostro) pero "
              "no reidentificar cuando la cara no sea visible.")
        from src.deteccion import crear_detector_cuerpo
        det_cuerpo, modelo_cuerpo, ext_cuerpo = crear_detector_cuerpo(), None, None

    cap = cv2.VideoCapture(int(fuente) if usar_camara else fuente)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video: %s" % fuente)

    etiqueta = "CAPTURA de CUERPOS (identifica cara -> guarda cuerpo)"
    escritor = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ventana_lista = False

    inicio = {}                       # nombre -> indice inicial de archivo
    guardadas = defaultdict(int)      # nombre -> capturas nuevas en esta corrida
    reids = defaultdict(int)          # nombre -> veces reidentificado
    nuevas_rutas = []                 # rutas de los cuerpos recien capturados

    print("[INFO] %s | tecnica: YOLO + HOG + SVM" % etiqueta)
    print("[INFO] Guardando en: %s  | objetivo: %d por persona" % (dir_cuerpo, n_captura))
    print("[INFO] Pulsa ESC para salir.")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if salto > 1 and frame_idx % salto != 0:
            continue
        frame = _redimensionar(frame, config.PROC_ANCHO)

        if not ventana_lista:
            alto, ancho = frame.shape[:2]
            if mostrar:
                cv2.namedWindow(etiqueta, cv2.WINDOW_NORMAL)
                if pantalla_completa:
                    cv2.setWindowProperty(etiqueta, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.resizeWindow(etiqueta, ancho, alto)
            if guardar_salida:
                escritor = cv2.VideoWriter(guardar_salida, fourcc, 20.0, (ancho, alto))
            ventana_lista = True

        rostros = det_rostro.detectar(frame)
        cuerpos = det_cuerpo.detectar(frame)
        usados = set()

        for cuerpo in cuerpos:
            idx_cara = next((i for i, r in enumerate(rostros)
                             if i not in usados
                             and _cara_dentro_de_cuerpo(r, cuerpo)), None)

            # --- CON cara: identificar y (si conocido) capturar el cuerpo ---
            if idx_cara is not None:
                usados.add(idx_cara)
                cara = rostros[idx_cara]
                rec_cara = det_rostro.recortar(frame, cara)
                if rec_cara is None or rec_cara.size == 0:
                    continue
                nombre, conf = modelo_rostro.predecir(ext_rostro.extraer(rec_cara),
                                                      umbral=umbral_rostro)

                if nombre == config.ETIQUETA_DESCONOCIDO:
                    _dibujar(frame, cara, "ID desconocido %.0f%%" % (conf * 100), ROJO)
                    continue

                if nombre not in inicio:
                    inicio[nombre] = _n_existentes(os.path.join(dir_cuerpo, nombre))

                if guardadas[nombre] < n_captura:
                    rec_cuerpo = det_cuerpo.recortar(frame, cuerpo)
                    if rec_cuerpo is not None and rec_cuerpo.size:
                        rec_cuerpo = cv2.resize(rec_cuerpo, tam_cuerpo,
                                                interpolation=cv2.INTER_CUBIC)
                        carpeta = os.path.join(dir_cuerpo, nombre)
                        os.makedirs(carpeta, exist_ok=True)
                        idx = inicio[nombre] + guardadas[nombre]
                        ruta_cuerpo = os.path.join(carpeta, "cuerpo_%d.jpg" % idx)
                        imagen_io.guardar(ruta_cuerpo, rec_cuerpo)
                        guardadas[nombre] += 1
                        nuevas_rutas.append(ruta_cuerpo)
                    _dibujar(frame, cuerpo,
                             "ID %s  capturando %d/%d"
                             % (nombre, guardadas[nombre], n_captura), VERDE)
                else:
                    _dibujar(frame, cuerpo,
                             "ID %s  (completo %d)" % (nombre, n_captura), VERDE)

            # --- SIN cara: reidentificar el cuerpo (no captura) ---
            elif modelo_cuerpo is not None:
                rec_cuerpo = det_cuerpo.recortar(frame, cuerpo)
                if rec_cuerpo is None or rec_cuerpo.size == 0:
                    continue
                nombre, conf = modelo_cuerpo.predecir(ext_cuerpo.extraer(rec_cuerpo),
                                                      umbral=umbral_cuerpo)
                color = AZUL if nombre != config.ETIQUETA_DESCONOCIDO else ROJO
                if nombre != config.ETIQUETA_DESCONOCIDO:
                    reids[nombre] += 1
                _dibujar(frame, cuerpo, "ReID %s %.0f%%" % (nombre, conf * 100), color)
            else:
                _dibujar(frame, cuerpo, "cuerpo", GRIS)

        visual.barra_titulo(frame, "%s  [YOLO + HOG + SVM]" % etiqueta)

        if escritor is not None:
            escritor.write(frame)
        if mostrar:
            cv2.imshow(etiqueta, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if escritor is not None:
        escritor.release()
    cv2.destroyAllWindows()

    print("\n[RESUMEN] Cuerpos capturados (por rostro identificado):")
    if guardadas:
        for nombre, n in sorted(guardadas.items(), key=lambda kv: kv[1], reverse=True):
            print("   %-20s %d nuevas -> %s" % (nombre, n, os.path.join(dir_cuerpo, nombre)))
    else:
        print("   (ninguno)")
    if reids:
        print("[RESUMEN] Reidentificaciones (sin cara):")
        for nombre, n in sorted(reids.items(), key=lambda kv: kv[1], reverse=True):
            print("   %-20s %d" % (nombre, n))

    # Data augmentation SOLO de los cuerpos recien capturados (si el interruptor
    # AUMENTAR_AL_TERMINAR esta activado). Reutiliza aumentar_dataset.py.
    if AUMENTAR_AL_TERMINAR and nuevas_rutas:
        import aumentar_dataset
        print("\n[AUG] Data augmentation de %d cuerpos nuevos (%d por imagen)..."
              % (len(nuevas_rutas), N_AUG_CAPTURA))
        n_gen = aumentar_dataset.aumentar_imagenes(
            nuevas_rutas, config.TIPO_CUERPO, n_aug=N_AUG_CAPTURA)
        print("[AUG] Generadas %d imagenes aumentadas." % n_gen)
    elif not AUMENTAR_AL_TERMINAR:
        print("\n[AUG] Data augmentation desactivada (AUMENTAR_AL_TERMINAR = False).")

    return guardadas


def main():
    ap = argparse.ArgumentParser(
        description="Identifica por rostro y captura cuerpos etiquetados; "
                    "reidentifica cuando no hay cara")
    ap.add_argument("--video", help="Ruta del video")
    ap.add_argument("--camara", type=int, help="Indice de la webcam")
    ap.add_argument("--n", type=int, default=75,
                    help="Cuerpos a capturar por persona (por defecto 75)")
    ap.add_argument("--umbral-rostro", type=float, default=config.UMBRAL_ROSTRO)
    ap.add_argument("--umbral-cuerpo", type=float, default=config.UMBRAL_CUERPO)
    ap.add_argument("--salida", default=config.DATA_DIR,
                    help="Carpeta base de salida (por defecto Data/ -> Data/cuerpo/)")
    ap.add_argument("--salto", type=int, default=1,
                    help="Procesar 1 de cada N fotogramas")
    ap.add_argument("--guardar", help="Ruta .mp4 para guardar el video anotado")
    ap.add_argument("--no-mostrar", action="store_true", help="No abrir ventana")
    ap.add_argument("--pantalla-completa", action="store_true",
                    help="Abrir la ventana a pantalla completa")
    args = ap.parse_args()

    comun = dict(n_captura=args.n, umbral_rostro=args.umbral_rostro,
                 umbral_cuerpo=args.umbral_cuerpo, salida=args.salida,
                 salto=args.salto, mostrar=not args.no_mostrar,
                 guardar_salida=args.guardar, pantalla_completa=args.pantalla_completa)

    if args.camara is not None:
        procesar(args.camara, usar_camara=True, **comun)
    elif args.video:
        procesar(args.video, usar_camara=False, **comun)
    else:
        ap.error("Debes indicar --video RUTA o --camara INDICE")


if __name__ == "__main__":
    main()
