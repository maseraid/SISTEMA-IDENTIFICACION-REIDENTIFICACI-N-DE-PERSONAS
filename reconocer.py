# -*- coding: utf-8 -*-
"""
reconocer.py  (IDENTIFICACION + RE-IDENTIFICACION en un solo video)
==================================================================
Combina los dos modos en un unico script:

    Por cada persona detectada en el fotograma:
      - Si se detecta su ROSTRO  -> IDENTIFICA con el modelo de rostro
                                     (YOLO-face -> HOG(128x128) -> SVM).
      - Si NO se detecta rostro   -> RE-IDENTIFICA con el modelo de cuerpo
                                     (YOLO-person -> HOG(64x128) -> SVM).

Es decir: de frente (cara visible) identifica; de espaldas (sin cara) reidentifica.

Detectores y modelos (reutiliza los del proyecto):
    - Rostro: DetectorRostrosYOLO (yolov8n-face) + modelo reid_rostro_hog_svm.
    - Cuerpo: crear_detector_cuerpo() (YOLO yolov8n) + modelo reid_cuerpo_hog_svm.
    - Umbrales independientes: config.UMBRAL_ROSTRO / config.UMBRAL_CUERPO.

Uso:
    python reconocer.py --video "Videos/mi_video.mp4"
    python reconocer.py --camara 0
    python reconocer.py --video v.mp4 --pantalla-completa
    python reconocer.py --video v.mp4 --umbral-rostro 0.7 --umbral-cuerpo 0.5
"""

import argparse
from collections import defaultdict

import cv2

import config
from src.inferencia import construir, _redimensionar
from src import visual


def _cara_dentro_de_cuerpo(cara, cuerpo):
    """True si el centro de la cara cae dentro de la caja del cuerpo."""
    cx = cara[0] + cara[2] / 2.0
    cy = cara[1] + cara[3] / 2.0
    x, y, w, h = cuerpo[:4]
    return x <= cx <= x + w and y <= cy <= y + h


def _dibujar(frame, caja, texto, conocido, color_conocido=(0, 200, 0)):
    x, y, w, h = caja[:4]
    color = color_conocido if conocido else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX,
                                  config.FUENTE_ESCALA, config.FUENTE_GROSOR)
    y_top = max(y + 4, 34) if (y - th - 8 < 32) else (y - th - 8)
    cv2.rectangle(frame, (x, y_top), (x + tw + 6, y_top + th + 10), color, -1)
    cv2.putText(frame, texto, (x + 3, y_top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, config.FUENTE_ESCALA,
                (255, 255, 255), config.FUENTE_GROSOR)


def procesar(fuente, usar_camara=False, umbral_rostro=None, umbral_cuerpo=None,
             salto=1, mostrar=True, guardar_salida=None,
             pantalla_completa=config.VENTANA_PANTALLA_COMPLETA):
    if umbral_rostro is None:
        umbral_rostro = config.UMBRAL_ROSTRO
    if umbral_cuerpo is None:
        umbral_cuerpo = config.UMBRAL_CUERPO

    # Modelo de rostro (obligatorio) y de cuerpo (opcional: reidentificacion).
    det_rostro, modelo_rostro, ext_rostro = construir(config.TIPO_ROSTRO)
    try:
        det_cuerpo, modelo_cuerpo, ext_cuerpo = construir(config.TIPO_CUERPO)
    except FileNotFoundError:
        print("[AVISO] No hay modelo de cuerpo entrenado: solo se IDENTIFICARA "
              "por rostro (la reidentificacion queda desactivada).")
        from src.deteccion import crear_detector_cuerpo
        det_cuerpo, modelo_cuerpo, ext_cuerpo = crear_detector_cuerpo(), None, None

    cap = cv2.VideoCapture(int(fuente) if usar_camara else fuente)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video: %s" % fuente)

    etiqueta = "RECONOCIMIENTO  (cara=identifica / cuerpo=reidentifica)"
    escritor = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ventana_lista = False
    conteo = defaultdict(int)

    print("[INFO] %s | tecnica: YOLO + HOG + SVM" % etiqueta)
    print("[INFO] rostro: %s | cuerpo: %s"
          % (modelo_rostro.clases,
             modelo_cuerpo.clases if modelo_cuerpo else "(sin modelo)"))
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
                escritor = cv2.VideoWriter(guardar_salida, fourcc, 20.0,
                                           (ancho, alto))
            ventana_lista = True

        rostros = det_rostro.detectar(frame)
        cuerpos = det_cuerpo.detectar(frame)
        rostros_usados = set()

        # 1) Por cada CUERPO: si tiene cara -> identificar; si no -> reidentificar.
        for cuerpo in cuerpos:
            idx_cara = next((i for i, r in enumerate(rostros)
                             if i not in rostros_usados
                             and _cara_dentro_de_cuerpo(r, cuerpo)), None)

            if idx_cara is not None:
                rostros_usados.add(idx_cara)
                cara = rostros[idx_cara]
                recorte = det_rostro.recortar(frame, cara)
                if recorte is None or recorte.size == 0:
                    continue
                nombre, conf = modelo_rostro.predecir(ext_rostro.extraer(recorte),
                                                      umbral=umbral_rostro)
                _dibujar(frame, cara, "ID %s %.0f%%" % (nombre, conf * 100),
                         nombre != config.ETIQUETA_DESCONOCIDO)
                conteo["ID:%s" % nombre] += 1

            elif modelo_cuerpo is not None:
                recorte = det_cuerpo.recortar(frame, cuerpo)
                if recorte is None or recorte.size == 0:
                    continue
                nombre, conf = modelo_cuerpo.predecir(ext_cuerpo.extraer(recorte),
                                                      umbral=umbral_cuerpo)
                _dibujar(frame, cuerpo, "ReID %s %.0f%%" % (nombre, conf * 100),
                         nombre != config.ETIQUETA_DESCONOCIDO,
                         color_conocido=(255, 0, 0))  # azul (BGR) para reidentificado
                conteo["ReID:%s" % nombre] += 1
            else:
                _dibujar(frame, cuerpo, "cuerpo (sin modelo)", False)

        # 2) Caras detectadas sin cuerpo asociado (p.ej. primer plano): identificar.
        for i, cara in enumerate(rostros):
            if i in rostros_usados:
                continue
            recorte = det_rostro.recortar(frame, cara)
            if recorte is None or recorte.size == 0:
                continue
            nombre, conf = modelo_rostro.predecir(ext_rostro.extraer(recorte),
                                                  umbral=umbral_rostro)
            _dibujar(frame, cara, "ID %s %.0f%%" % (nombre, conf * 100),
                     nombre != config.ETIQUETA_DESCONOCIDO)
            conteo["ID:%s" % nombre] += 1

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

    print("\n[RESUMEN] (ID = identificado por cara, ReID = reidentificado por cuerpo)")
    for clave, n in sorted(conteo.items(), key=lambda kv: kv[1], reverse=True):
        print("   %-22s %d" % (clave, n))
    return conteo


def main():
    ap = argparse.ArgumentParser(
        description="Identifica (cara) o reidentifica (cuerpo) en un video")
    ap.add_argument("--video", help="Ruta del video")
    ap.add_argument("--camara", type=int, help="Indice de la webcam")
    ap.add_argument("--umbral-rostro", type=float, default=config.UMBRAL_ROSTRO,
                    help="Umbral de confianza para identificar por rostro")
    ap.add_argument("--umbral-cuerpo", type=float, default=config.UMBRAL_CUERPO,
                    help="Umbral de confianza para reidentificar por cuerpo")
    ap.add_argument("--salto", type=int, default=1,
                    help="Procesar 1 de cada N fotogramas (para ir mas rapido)")
    ap.add_argument("--guardar", help="Ruta .mp4 para guardar el video anotado")
    ap.add_argument("--no-mostrar", action="store_true", help="No abrir ventana")
    ap.add_argument("--pantalla-completa", action="store_true",
                    help="Abrir la ventana a pantalla completa")
    args = ap.parse_args()

    comun = dict(umbral_rostro=args.umbral_rostro, umbral_cuerpo=args.umbral_cuerpo,
                 salto=args.salto, mostrar=not args.no_mostrar,
                 guardar_salida=args.guardar,
                 pantalla_completa=args.pantalla_completa)

    if args.camara is not None:
        procesar(args.camara, usar_camara=True, **comun)
    elif args.video:
        procesar(args.video, usar_camara=False, **comun)
    else:
        ap.error("Debes indicar --video RUTA o --camara INDICE")


if __name__ == "__main__":
    main()
