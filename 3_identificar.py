# -*- coding: utf-8 -*-
"""
3_identificar.py  (Camara 1: IDENTIFICACION por el ROSTRO)
==========================================================
Identifica personas por la CARA en el video de la PRIMERA camara, usando
YOLO + HOG + SVM:

    YOLO detecta el rostro -> HOG describe el rostro -> SVM predice la identidad.

En el escenario de la tesis, la camara 1 capta a la persona de frente, por lo
que el rostro es visible y sirve para identificarla.

Uso:
    python 3_identificar.py --video Videos/danilo_cam1.mp4
    python 3_identificar.py --camara 0
    python 3_identificar.py --video Videos/demo_rostro.mp4 --sin-deteccion
"""

import argparse

import config
from src.inferencia import procesar_video


def main():
    ap = argparse.ArgumentParser(
        description="Identificacion por rostro con YOLO+HOG+SVM (Camara 1)")
    ap.add_argument("--video", help="Ruta del video de la camara 1")
    ap.add_argument("--camara", type=int, help="Indice de la webcam")
    ap.add_argument("--sin-deteccion", action="store_true",
                    help="Clasifica el fotograma completo (sin YOLO)")
    ap.add_argument("--umbral", type=float, default=config.UMBRAL_ROSTRO,
                    help="Umbral de confianza para aceptar la identidad")
    ap.add_argument("--guardar", help="Ruta .mp4 para guardar el video anotado")
    ap.add_argument("--no-mostrar", action="store_true",
                    help="No abrir ventana (util para solo guardar el video)")
    ap.add_argument("--pantalla-completa", action="store_true",
                    help="Abrir la ventana de video a pantalla completa")
    args = ap.parse_args()

    comun = dict(tipo=config.TIPO_ROSTRO, sin_deteccion=args.sin_deteccion,
                 umbral=args.umbral, mostrar=not args.no_mostrar,
                 guardar_salida=args.guardar,
                 pantalla_completa=args.pantalla_completa)

    if args.camara is not None:
        procesar_video(args.camara, usar_camara=True, **comun)
    elif args.video:
        procesar_video(args.video, usar_camara=False, **comun)
    else:
        ap.error("Debes indicar --video RUTA o --camara INDICE")


if __name__ == "__main__":
    main()
