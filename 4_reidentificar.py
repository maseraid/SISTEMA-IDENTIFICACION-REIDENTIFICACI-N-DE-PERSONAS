# -*- coding: utf-8 -*-
"""
4_reidentificar.py  (Camara 2: RE-IDENTIFICACION por el CUERPO)
===============================================================
Re-identifica personas por el CUERPO en el video de la SEGUNDA camara, usando
SOLO HOG + SVM:

    Detector HOG+SVM localiza el cuerpo -> HOG describe el cuerpo -> SVM predice.

En el escenario de la tesis, la camara 2 observa a la persona de espaldas (no se
ve la cara), por lo que la re-identificacion se hace por la silueta/cuerpo.
Aqui se usa UNICAMENTE HOG y SVM, sin ninguna otra tecnica.

Uso:
    python 4_reidentificar.py --video Videos/danilo_cam2.mp4
    python 4_reidentificar.py --camara 1
    python 4_reidentificar.py --video Videos/demo_cuerpo.mp4 --sin-deteccion
"""

import argparse

import config
from src.inferencia import procesar_video


def main():
    ap = argparse.ArgumentParser(
        description="Re-Identificacion por cuerpo SOLO con HOG+SVM (Camara 2)")
    ap.add_argument("--video", help="Ruta del video de la camara 2")
    ap.add_argument("--camara", type=int, help="Indice de la webcam")
    ap.add_argument("--sin-deteccion", action="store_true",
                    help="Clasifica el fotograma completo (sin detector HOG)")
    ap.add_argument("--umbral", type=float, default=config.UMBRAL_CUERPO,
                    help="Umbral de confianza para aceptar la re-identificacion")
    ap.add_argument("--guardar", help="Ruta .mp4 para guardar el video anotado")
    ap.add_argument("--no-mostrar", action="store_true",
                    help="No abrir ventana (util para solo guardar el video)")
    ap.add_argument("--pantalla-completa", action="store_true",
                    help="Abrir la ventana de video a pantalla completa")
    args = ap.parse_args()

    comun = dict(tipo=config.TIPO_CUERPO, sin_deteccion=args.sin_deteccion,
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
