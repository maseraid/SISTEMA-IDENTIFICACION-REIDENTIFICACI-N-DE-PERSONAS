# -*- coding: utf-8 -*-
"""
generar_dataset_tracking.py
===========================
Genera el dataset de ROSTRO y de CUERPO a partir de UN video, usando SEGUIMIENTO
(tracking) para asignar un ID a cada persona.

Pensado para un video donde varias personas caminan de frente a la camara (se
ve la cara) y luego se alejan de espaldas (no se ve la cara). Por cada persona
rastreada (ID):

    - Mientras la CARA sea detectable  -> guarda hasta N recortes de ROSTRO.
    - Cuando la cara NO es detectable   -> guarda hasta N recortes del CUERPO/torso.

Asi, un mismo video llena a la vez:
    Data/rostro/<prefijo>_<id>/   (para IDENTIFICACION)
    Data/cuerpo/<prefijo>_<id>/   (para RE-IDENTIFICACION)
y el mismo ID enlaza la cara (de frente) con el cuerpo (de espaldas).

Modelos y algoritmos:
    - Seguimiento + deteccion de PERSONAS: YOLO (yolov8n) con tracker (persist=True),
      que asigna un ID estable a cada persona.
    - Deteccion de ROSTRO: el mismo YOLO de rostros del proyecto (yolov8n-face),
      via DetectorRostrosYOLO.
    - El "torso/cuerpo" es la caja de la persona detectada por YOLO (contiene el
      torso); se guarda para la re-identificacion.

Uso:
    python generar_dataset_tracking.py --video Videos/tres_personas.mp4
    python generar_dataset_tracking.py --video v.mp4 --n 200 --prefijo persona
    python generar_dataset_tracking.py --video v.mp4 --salida DatasetPrueba --no-mostrar
"""

import os
import argparse
from collections import defaultdict

import cv2

import config
from src import imagen_io
from src.deteccion_rostro import DetectorRostrosYOLO


def _cargar_yolo_persona():
    """Carga el modelo YOLO de personas (descarga yolov8n.pt si hace falta)."""
    from ultralytics import YOLO
    if os.path.exists(config.RUTA_YOLO_PERSONA):
        return YOLO(config.RUTA_YOLO_PERSONA)
    return YOLO("yolov8n.pt")  # descarga automatica


def _cara_de_persona(rostros, caja_persona):
    """Devuelve el rostro cuyo centro cae dentro de la caja de la persona."""
    x1, y1, x2, y2 = caja_persona
    for r in rostros:
        cx = r[0] + r[2] / 2.0
        cy = r[1] + r[3] / 2.0
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return r
    return None


def _recortar(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def _mostrar(frame, ancho):
    """Redimension solo para mostrar, manteniendo proporcion."""
    h, w = frame.shape[:2]
    if w <= ancho:
        return frame
    return cv2.resize(frame, (ancho, int(round(h * ancho / float(w)))))


def generar(video, n_objetivo=200, prefijo="persona", salida=None,
            salto=1, mostrar=True):
    config.asegurar_directorios()
    salida = salida or config.DATA_DIR
    dir_rostro = os.path.join(salida, config.TIPO_ROSTRO)
    dir_cuerpo = os.path.join(salida, config.TIPO_CUERPO)
    tam_rostro = config.tam_recorte_de(config.TIPO_ROSTRO)
    tam_cuerpo = config.tam_recorte_de(config.TIPO_CUERPO)

    print("[INFO] Cargando modelos YOLO (personas + rostros) ...")
    modelo_persona = _cargar_yolo_persona()
    detector_rostro = DetectorRostrosYOLO()

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir el video: %s" % video)

    conteo_rostro = defaultdict(int)
    conteo_cuerpo = defaultdict(int)
    ventana = "Generacion de dataset con tracking (YOLO) - ESC para salir"
    if mostrar:
        cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)

    print("[INFO] Objetivo: %d rostros y %d cuerpos por persona. ESC para parar."
          % (n_objetivo, n_objetivo))
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        if salto > 1 and frame_idx % salto != 0:
            continue

        # 1) Seguimiento de personas (ID estable por persona).
        res = modelo_persona.track(frame, persist=True, classes=[0],
                                   conf=config.YOLO_PERSONA_CONF, verbose=False)[0]
        # 2) Deteccion de rostros en el fotograma completo.
        rostros = detector_rostro.detectar(frame)

        if res.boxes is not None and res.boxes.id is not None:
            ids = res.boxes.id.int().cpu().tolist()
            cajas = res.boxes.xyxy.int().cpu().tolist()

            for tid, (x1, y1, x2, y2) in zip(ids, cajas):
                cara = _cara_de_persona(rostros, (x1, y1, x2, y2))

                if cara is not None and conteo_rostro[tid] < n_objetivo:
                    # --- ROSTRO (cara visible) ---
                    recorte = detector_rostro.recortar(frame, cara)
                    if recorte is not None and recorte.size:
                        recorte = cv2.resize(recorte, tam_rostro,
                                             interpolation=cv2.INTER_CUBIC)
                        carpeta = os.path.join(dir_rostro, "%s_%d" % (prefijo, tid))
                        os.makedirs(carpeta, exist_ok=True)
                        imagen_io.guardar(
                            os.path.join(carpeta, "rostro_%d.jpg" % conteo_rostro[tid]),
                            recorte)
                        conteo_rostro[tid] += 1
                    color, tipo_txt = (0, 200, 0), "CARA"

                elif cara is None and conteo_cuerpo[tid] < n_objetivo:
                    # --- CUERPO/torso (cara no visible: de espaldas) ---
                    recorte = _recortar(frame, x1, y1, x2, y2)
                    if recorte is not None and recorte.size:
                        recorte = cv2.resize(recorte, tam_cuerpo,
                                             interpolation=cv2.INTER_CUBIC)
                        carpeta = os.path.join(dir_cuerpo, "%s_%d" % (prefijo, tid))
                        os.makedirs(carpeta, exist_ok=True)
                        imagen_io.guardar(
                            os.path.join(carpeta, "cuerpo_%d.jpg" % conteo_cuerpo[tid]),
                            recorte)
                        conteo_cuerpo[tid] += 1
                    color, tipo_txt = (255, 150, 0), "CUERPO"
                else:
                    color, tipo_txt = (150, 150, 150), "OK"

                if mostrar:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame,
                                "ID%d %s  r:%d/%d c:%d/%d" %
                                (tid, tipo_txt, conteo_rostro[tid], n_objetivo,
                                 conteo_cuerpo[tid], n_objetivo),
                                (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if mostrar:
            cv2.imshow(ventana, _mostrar(frame, config.PROC_ANCHO))
            if cv2.waitKey(1) & 0xFF == 27:
                print("[INFO] Detenido por el usuario (ESC).")
                break

    cap.release()
    cv2.destroyAllWindows()

    print("\n[RESUMEN] Personas rastreadas (ID -> imagenes guardadas):")
    ids_vistos = sorted(set(conteo_rostro) | set(conteo_cuerpo))
    for tid in ids_vistos:
        print("   %s_%d ->  rostro: %d   cuerpo: %d"
              % (prefijo, tid, conteo_rostro[tid], conteo_cuerpo[tid]))
    print("\nDatos en: %s  y  %s" % (dir_rostro, dir_cuerpo))
    print("Consejo: renombra las carpetas %s_<id> con el nombre real de cada persona."
          % prefijo)


def main():
    ap = argparse.ArgumentParser(
        description="Genera dataset de rostro y cuerpo con tracking (YOLO)")
    ap.add_argument("--video", required=True, help="Ruta del video de entrada")
    ap.add_argument("--n", type=int, default=200,
                    help="Objetivo de imagenes por persona (rostro y cuerpo)")
    ap.add_argument("--prefijo", default="persona",
                    help="Prefijo del nombre de carpeta por ID")
    ap.add_argument("--salida", default=config.DATA_DIR,
                    help="Carpeta base de salida (por defecto Data/)")
    ap.add_argument("--salto", type=int, default=1,
                    help="Procesar 1 de cada N fotogramas (para ir mas rapido)")
    ap.add_argument("--no-mostrar", action="store_true",
                    help="No abrir la ventana de video")
    args = ap.parse_args()

    generar(args.video, n_objetivo=args.n, prefijo=args.prefijo,
            salida=args.salida, salto=args.salto, mostrar=not args.no_mostrar)


if __name__ == "__main__":
    main()
