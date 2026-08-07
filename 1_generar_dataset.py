# -*- coding: utf-8 -*-
"""
1_generar_dataset.py  (Sprint 1: Creacion del Dataset)
======================================================
Genera el dataset de una persona a partir de un video o de la webcam, para
ROSTRO (identificacion) o para CUERPO (re-identificacion).

    --tipo rostro : detecta la CARA con YOLO y guarda recortes de rostro.
    --tipo cuerpo : detecta el CUERPO con HOG+SVM y guarda recortes de cuerpo.

Los recortes se redimensionan a la ventana HOG correspondiente y se guardan en:
    Data/rostro/<nombre>/   o   Data/cuerpo/<nombre>/

Uso:
    python 1_generar_dataset.py --tipo rostro --nombre danilo --video Videos/danilo_cam1.mp4
    python 1_generar_dataset.py --tipo cuerpo --nombre danilo --video Videos/danilo_cam2.mp4
    python 1_generar_dataset.py --tipo rostro --nombre danilo --camara 0
    python 1_generar_dataset.py --tipo cuerpo --nombre danilo --video v.mp4 --sin-deteccion
"""

import os
import argparse

import cv2

import config
from src import imagen_io


def _crear_detector(tipo):
    if tipo == config.TIPO_ROSTRO:
        from src.deteccion_rostro import DetectorRostrosYOLO
        return DetectorRostrosYOLO()
    from src.deteccion import crear_detector_cuerpo
    return crear_detector_cuerpo()


def generar(nombre, fuente, tipo=config.TIPO_CUERPO, usar_camara=False,
            n_objetivo=config.NUM_IMAGENES_DATASET, sin_deteccion=False,
            mostrar=True):
    config.asegurar_directorios()
    carpeta = os.path.join(config.data_dir_de(tipo), nombre)
    os.makedirs(carpeta, exist_ok=True)
    tam = config.tam_recorte_de(tipo)

    cap = cv2.VideoCapture(int(fuente) if usar_camara else fuente)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video: %s" % fuente)

    detector = None if sin_deteccion else _crear_detector(tipo)

    existentes = [a for a in os.listdir(carpeta) if a.lower().endswith(".jpg")]
    contador = len(existentes)
    inicio = contador

    print("[INFO] Generando dataset de %s para '%s' -> %s"
          % (tipo.upper(), nombre, carpeta))
    print("[INFO] Deteccion: %s"
          % ("(ninguna, fotograma completo)" if sin_deteccion
             else ("YOLO" if tipo == config.TIPO_ROSTRO else "HOG+SVM")))
    print("[INFO] Objetivo: %d imagenes. Pulsa ESC para detener." % n_objetivo)

    while contador < n_objetivo:
        ok, frame = cap.read()
        if not ok:
            print("[INFO] Fin del video / sin mas fotogramas.")
            break
        frame = cv2.resize(frame, (640, 480))

        if sin_deteccion:
            cajas = [(0, 0, frame.shape[1], frame.shape[0])]
        else:
            cajas = detector.detectar(frame)

        for caja in cajas:
            if contador >= n_objetivo:
                break
            if sin_deteccion:
                recorte = frame
            else:
                recorte = detector.recortar(frame, caja)
            if recorte is None or recorte.size == 0:
                continue
            recorte_norm = cv2.resize(recorte, tam, interpolation=cv2.INTER_CUBIC)
            ruta = os.path.join(carpeta, "%s_%d.jpg" % (nombre, contador))
            imagen_io.guardar(ruta, recorte_norm)
            contador += 1
            x, y, w, h = caja[:4]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)

        if mostrar:
            cv2.putText(frame, "Capturadas: %d/%d" % (contador, n_objetivo),
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Dataset %s - ESC para salir" % tipo, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()
    print("[OK] Guardadas %d imagenes nuevas (total %d) en %s"
          % (contador - inicio, contador, carpeta))


def main():
    ap = argparse.ArgumentParser(description="Generacion de dataset HOG+SVM")
    ap.add_argument("--tipo", choices=config.TIPOS, default=config.TIPO_CUERPO,
                    help="rostro (identificacion) o cuerpo (re-identificacion)")
    ap.add_argument("--nombre", required=True, help="Nombre de la persona (clase)")
    ap.add_argument("--video", help="Ruta del video de entrada")
    ap.add_argument("--camara", type=int, help="Indice de la webcam (0, 1, ...)")
    ap.add_argument("--n", type=int, default=config.NUM_IMAGENES_DATASET,
                    help="Numero de imagenes a capturar")
    ap.add_argument("--sin-deteccion", action="store_true",
                    help="Usa el fotograma completo como ROI (sin detector)")
    ap.add_argument("--no-mostrar", action="store_true",
                    help="No mostrar la ventana de video")
    args = ap.parse_args()

    if args.camara is not None:
        generar(args.nombre, args.camara, tipo=args.tipo, usar_camara=True,
                n_objetivo=args.n, sin_deteccion=args.sin_deteccion,
                mostrar=not args.no_mostrar)
    elif args.video:
        generar(args.nombre, args.video, tipo=args.tipo, usar_camara=False,
                n_objetivo=args.n, sin_deteccion=args.sin_deteccion,
                mostrar=not args.no_mostrar)
    else:
        ap.error("Debes indicar --video RUTA o --camara INDICE")


if __name__ == "__main__":
    main()
