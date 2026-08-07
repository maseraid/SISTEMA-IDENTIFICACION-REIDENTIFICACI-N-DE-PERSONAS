# -*- coding: utf-8 -*-
"""
recortar_dataset.py
===================
Convierte un dataset de FOTOS COMPLETAS en un dataset de RECORTES, detectando
la cara con YOLO (rostro) o el cuerpo con HOG+SVM (cuerpo).

Por que: la identificacion (3_identificar.py) usa recortes de cara producidos
por YOLO. Si el modelo se entrena con fotos completas (con fondo), no coincide
con lo que ve en el video. Este script deja el dataset de entrenamiento igual a
lo que se vera en produccion: solo la cara (o el cuerpo), 64x64 / 64x128.

Que hace, por cada persona en Data/<tipo>/<persona>/:
    1. Mueve las fotos originales a  fotos_originales/<tipo>/<persona>/  (backup).
    2. Detecta la cara/cuerpo en cada original (toma la deteccion mas confiable).
    3. Guarda el recorte redimensionado en  Data/<tipo>/<persona>/.
    4. Informa cuantas se recortaron y en cuantas no se detecto nada.

Es re-ejecutable: si ya existe el backup, lo usa como fuente (no vuelve a mover).

Uso:
    python recortar_dataset.py                 # tipo rostro (por defecto)
    python recortar_dataset.py --tipo cuerpo
    python recortar_dataset.py --solo "Christopher Guaña"   # una sola persona
"""

import os
import shutil
import argparse

import cv2

import config
from src import imagen_io

EXT_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _crear_detector(tipo):
    if tipo == config.TIPO_ROSTRO:
        from src.deteccion_rostro import DetectorRostrosYOLO
        return DetectorRostrosYOLO()
    from src.deteccion import crear_detector_cuerpo
    return crear_detector_cuerpo()


def _origen_backup(tipo, persona):
    """Carpeta de backup de originales para una persona."""
    return os.path.join(config.BASE_DIR, "fotos_originales", tipo, persona)


def procesar_persona(persona, tipo, detector, tam):
    data_persona = os.path.join(config.data_dir_de(tipo), persona)
    backup = _origen_backup(tipo, persona)

    # 1) Asegurar el backup de originales.
    if not os.path.isdir(backup):
        os.makedirs(backup, exist_ok=True)
        for archivo in os.listdir(data_persona):
            if archivo.lower().endswith(EXT_IMG):
                shutil.move(os.path.join(data_persona, archivo),
                            os.path.join(backup, archivo))

    # 2) Limpiar recortes previos en la carpeta de datos (para re-ejecuciones).
    for archivo in os.listdir(data_persona):
        if archivo.lower().endswith(EXT_IMG):
            os.remove(os.path.join(data_persona, archivo))

    # 3) Recortar desde los originales del backup.
    originales = [a for a in sorted(os.listdir(backup))
                  if a.lower().endswith(EXT_IMG)]
    recortadas, sin_deteccion = 0, 0
    for archivo in originales:
        img = imagen_io.leer(os.path.join(backup, archivo))
        if img is None:
            continue
        detecciones = detector.detectar(img)
        if not detecciones:
            sin_deteccion += 1
            continue
        recorte = detector.recortar(img, detecciones[0])  # la mas confiable
        if recorte is None or recorte.size == 0:
            sin_deteccion += 1
            continue
        recorte = cv2.resize(recorte, tam, interpolation=cv2.INTER_CUBIC)
        imagen_io.guardar(
            os.path.join(data_persona, "%s_%d.jpg" % (tipo, recortadas)), recorte)
        recortadas += 1

    return len(originales), recortadas, sin_deteccion


def main():
    ap = argparse.ArgumentParser(description="Recorta caras/cuerpos del dataset")
    ap.add_argument("--tipo", choices=config.TIPOS, default=config.TIPO_ROSTRO)
    ap.add_argument("--solo", help="Procesar solo esta persona (nombre de carpeta)")
    args = ap.parse_args()

    from src import dataset
    personas = dataset.listar_clases(config.data_dir_de(args.tipo))
    if args.solo:
        personas = [p for p in personas if p == args.solo]
    if not personas:
        raise SystemExit("No hay carpetas de personas en Data/%s/" % args.tipo)

    print("Recortando %s de %d persona(s) con %s ...\n"
          % (args.tipo.upper(), len(personas),
             "YOLO" if args.tipo == config.TIPO_ROSTRO else "HOG+SVM"))
    detector = _crear_detector(args.tipo)
    tam = config.tam_recorte_de(args.tipo)

    total_orig, total_rec, total_sin = 0, 0, 0
    for persona in personas:
        n_orig, n_rec, n_sin = procesar_persona(persona, args.tipo, detector, tam)
        total_orig += n_orig; total_rec += n_rec; total_sin += n_sin
        aviso = "  <-- POCAS, revisa" if n_rec < 10 else ""
        print("  %-22s originales=%3d  recortadas=%3d  sin_cara=%3d%s"
              % (persona, n_orig, n_rec, n_sin, aviso))

    print("\nTOTAL: %d originales -> %d recortes (%d sin deteccion)"
          % (total_orig, total_rec, total_sin))
    print("Originales respaldados en: %s"
          % os.path.join(config.BASE_DIR, "fotos_originales", args.tipo))
    print("\nSiguiente paso:  python 2_entrenar.py --tipo %s" % args.tipo)


if __name__ == "__main__":
    main()
