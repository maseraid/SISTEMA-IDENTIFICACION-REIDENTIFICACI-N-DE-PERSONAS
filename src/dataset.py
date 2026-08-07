# -*- coding: utf-8 -*-


import os

import config
from src import imagen_io


EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def listar_clases(data_dir=config.DATA_DIR):
    """Devuelve la lista ordenada de clases (subcarpetas con imagenes)."""
    if not os.path.isdir(data_dir):
        return []
    clases = []
    for nombre in sorted(os.listdir(data_dir)):
        ruta = os.path.join(data_dir, nombre)
        if os.path.isdir(ruta):
            clases.append(nombre)
    return clases


def cargar_dataset(data_dir=config.DATA_DIR):
    """
    Carga todas las imagenes del dataset.

    Retorna:
        imagenes : lista de arrays BGR (una por muestra)
        etiquetas: lista de indices enteros (0..n_clases-1)
        clases   : lista de nombres de clase (indice -> nombre)
    """
    clases = listar_clases(data_dir)
    imagenes, etiquetas = [], []

    for indice, clase in enumerate(clases):
        carpeta = os.path.join(data_dir, clase)
        for archivo in sorted(os.listdir(carpeta)):
            if not archivo.lower().endswith(EXTENSIONES):
                continue
            ruta = os.path.join(carpeta, archivo)
            img = imagen_io.leer(ruta)
            if img is None:
                continue
            imagenes.append(img)
            etiquetas.append(indice)

    return imagenes, etiquetas, clases


def resumen_dataset(data_dir=config.DATA_DIR):
    """Devuelve un dict {clase: numero_de_imagenes}."""
    resumen = {}
    for clase in listar_clases(data_dir):
        carpeta = os.path.join(data_dir, clase)
        n = sum(1 for a in os.listdir(carpeta)
                if a.lower().endswith(EXTENSIONES))
        resumen[clase] = n
    return resumen
