# -*- coding: utf-8 -*-
"""
aumentar_dataset.py
===================
Data augmentation para los datasets de ROSTRO y CUERPO.

Por cada imagen original de cada persona genera N variantes aleatorias
(espejo, rotacion, zoom, desplazamiento, brillo/contraste, desenfoque y ruido),
manteniendo el tamano del recorte (128x128 rostro / 64x128 cuerpo). Sirve para
tener mas ejemplos y modelos HOG+SVM mas robustos.

Las imagenes generadas se guardan en la MISMA carpeta de cada persona como
'aug_<nombre_origen>_<k>.jpg'. Por defecto es INCREMENTAL: solo aumenta las
fotos NUEVAS (los originales que aun no tienen su 'aug_'), asi que es seguro
re-ejecutarlo. Con --rehacer borra los 'aug_' previos y rehace todo.

La funcion aumentar_imagenes(rutas, tipo, ...) permite aumentar una lista
concreta de imagenes; id_reid.py la usa para aumentar solo los cuerpos que
acaba de capturar.

>>> Ajusta TODO en el bloque de PARAMETROS de abajo. <<<
El selector AUMENTAR decide sobre que se aplica: "rostro", "cuerpo" o "ambos".
(Tambien se puede sobreescribir por linea de comandos: ver main.)

Uso:
    python aumentar_dataset.py                       # solo nuevas (incremental)
    python aumentar_dataset.py --modo cuerpo         # solo cuerpos nuevos
    python aumentar_dataset.py --rehacer             # rehacer todo desde cero
    python aumentar_dataset.py --modo rostro --n-rostro 5
"""

import os
import argparse

import cv2
import numpy as np

import config
from src import imagen_io, dataset

    # ===========================================================================
# ============================  PARAMETROS  =================================
# ===========================================================================

# Selector: "rostro", "cuerpo" o "ambos"
AUMENTAR = "cuerpo"

# Numero de imagenes aumentadas a generar POR CADA imagen original.
N_AUG_ROSTRO = 3
N_AUG_CUERPO = 3

# Intensidad de las transformaciones para el ROSTRO.
PARAMS_ROSTRO = dict(
    flip=True,        # espejo horizontal (True/False)
    rot=12,           # rotacion maxima en grados (+/-)
    zoom=0.10,        # zoom maximo (fraccion, p.ej. 0.10 = +/-10%)
    desplaz=0.06,     # desplazamiento maximo (fraccion del ancho/alto)
    brillo=0.25,      # variacion de brillo (+/-, fraccion)
    contraste=0.25,   # variacion de contraste (+/-, fraccion)
    blur=True,        # desenfoque leve aleatorio (True/False)
    ruido=8.0,        # desviacion del ruido gaussiano (0 = sin ruido)
)

# Intensidad de las transformaciones para el CUERPO.
PARAMS_CUERPO = dict(
    flip=True,
    rot=8,
    zoom=0.08,
    desplaz=0.05,
    brillo=0.25,
    contraste=0.25,
    blur=True,
    ruido=8.0,
)

# Semilla aleatoria (para resultados reproducibles).
SEMILLA = 0

# ===========================================================================
# ==========================  FIN PARAMETROS  ===============================
# ===========================================================================

PREFIJO_AUG = "aug_"
EXT_IMG = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _n_aug_de(tipo):
    return N_AUG_ROSTRO if tipo == config.TIPO_ROSTRO else N_AUG_CUERPO


def _params_de(tipo):
    return PARAMS_ROSTRO if tipo == config.TIPO_ROSTRO else PARAMS_CUERPO


def aumentar_imagen(img, p, rng):
    """Devuelve una variante aleatoria de 'img' (mismo tamano)."""
    out = img
    H, W = out.shape[:2]

    # 1) Espejo horizontal.
    if p["flip"] and rng.random() < 0.5:
        out = cv2.flip(out, 1)

    # 2) Rotacion + zoom + desplazamiento (una sola transformacion afin).
    ang = rng.uniform(-p["rot"], p["rot"]) if p["rot"] else 0.0
    escala = 1.0 + (rng.uniform(-p["zoom"], p["zoom"]) if p["zoom"] else 0.0)
    M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, escala)
    if p["desplaz"]:
        M[0, 2] += rng.uniform(-p["desplaz"], p["desplaz"]) * W
        M[1, 2] += rng.uniform(-p["desplaz"], p["desplaz"]) * H
    out = cv2.warpAffine(out, M, (W, H), borderMode=cv2.BORDER_REFLECT_101)

    # 3) Brillo y contraste.
    alpha = 1.0 + (rng.uniform(-p["contraste"], p["contraste"]) if p["contraste"] else 0.0)
    beta = (rng.uniform(-p["brillo"], p["brillo"]) * 255.0) if p["brillo"] else 0.0
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 4) Desenfoque leve.
    if p["blur"] and rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)

    # 5) Ruido gaussiano.
    if p["ruido"] and rng.random() < 0.5:
        ruido = rng.normal(0, p["ruido"], out.shape)
        out = np.clip(out.astype(np.float32) + ruido, 0, 255).astype(np.uint8)

    return out


def _originales(carpeta):
    """Imagenes fuente = las que NO empiezan por el prefijo 'aug_'."""
    return [a for a in sorted(os.listdir(carpeta))
            if a.lower().endswith(EXT_IMG) and not a.startswith(PREFIJO_AUG)]


def _borrar_aug_previos(carpeta):
    for a in os.listdir(carpeta):
        if a.startswith(PREFIJO_AUG) and a.lower().endswith(EXT_IMG):
            os.remove(os.path.join(carpeta, a))


def aumentar_imagenes(rutas, tipo, n_aug=None, rng=None):
    """
    Genera n_aug variantes por cada imagen de la lista 'rutas'. Cada variante se
    guarda JUNTO a su origen como  aug_<nombre_origen>_<k>.jpg.

    Reutilizable: id_reid.py la usa para aumentar SOLO los cuerpos recien
    capturados (le pasa la lista de archivos nuevos). Devuelve cuantas genero.
    """
    if n_aug is None:
        n_aug = _n_aug_de(tipo)
    rng = rng or np.random.default_rng(SEMILLA)
    params = _params_de(tipo)
    tam = config.tam_recorte_de(tipo)

    generadas = 0
    for ruta in rutas:
        img = imagen_io.leer(ruta)
        if img is None:
            continue
        carpeta = os.path.dirname(ruta)
        stem = os.path.splitext(os.path.basename(ruta))[0]
        for k in range(n_aug):
            aug = aumentar_imagen(img, params, rng)
            if aug.shape[1] != tam[0] or aug.shape[0] != tam[1]:
                aug = cv2.resize(aug, tam, interpolation=cv2.INTER_CUBIC)
            imagen_io.guardar(
                os.path.join(carpeta, "%s%s_%d.jpg" % (PREFIJO_AUG, stem, k)), aug)
            generadas += 1
    return generadas


def _ya_aumentada(carpeta, archivo):
    """True si el original 'archivo' ya tiene generada su primera variante."""
    stem = os.path.splitext(archivo)[0]
    return os.path.exists(os.path.join(carpeta, "%s%s_0.jpg" % (PREFIJO_AUG, stem)))


def aumentar_persona(persona, tipo, n_aug, rng, rehacer=False):
    """
    Aumenta las imagenes de una persona.
    - Por defecto INCREMENTAL: solo aumenta los originales que aun NO tienen su
      augmentation (es decir, las fotos NUEVAS).
    - rehacer=True: borra los 'aug_' previos y aumenta todo desde cero.
    """
    carpeta = os.path.join(config.data_dir_de(tipo), persona)
    if rehacer:
        _borrar_aug_previos(carpeta)

    originales = _originales(carpeta)
    if rehacer:
        pendientes = originales
    else:
        pendientes = [a for a in originales if not _ya_aumentada(carpeta, a)]

    rutas = [os.path.join(carpeta, a) for a in pendientes]
    generadas = aumentar_imagenes(rutas, tipo, n_aug, rng)
    return len(originales), len(pendientes), generadas


def aumentar_tipo(tipo, n_aug=None, solo=None, rng=None, rehacer=False):
    if n_aug is None:
        n_aug = _n_aug_de(tipo)
    rng = rng or np.random.default_rng(SEMILLA)
    personas = dataset.listar_clases(config.data_dir_de(tipo))
    if solo:
        personas = [p for p in personas if p == solo]
    if not personas:
        print("[AVISO] No hay carpetas de personas en Data/%s/. Omitido." % tipo)
        return

    modo = "REHACER TODO" if rehacer else "solo nuevas (incremental)"
    print("\n" + "=" * 62)
    print("DATA AUGMENTATION de %s  (%d por original, %s)"
          % (tipo.upper(), n_aug, modo))
    print("=" * 62)
    total_orig, total_new, total_gen = 0, 0, 0
    for persona in personas:
        n_orig, n_new, n_gen = aumentar_persona(persona, tipo, n_aug, rng, rehacer)
        total_orig += n_orig
        total_new += n_new
        total_gen += n_gen
        print("  %-22s originales=%4d  nuevas=%4d  generadas=%5d"
              % (persona, n_orig, n_new, n_gen))
    print("-" * 62)
    print("  TOTAL %s: %d originales, %d nuevas -> %d generadas"
          % (tipo, total_orig, total_new, total_gen))


def main():
    ap = argparse.ArgumentParser(description="Data augmentation de rostro/cuerpo")
    ap.add_argument("--modo", choices=["rostro", "cuerpo", "ambos"], default=AUMENTAR,
                    help="Sobre que aplicar (por defecto la variable AUMENTAR)")
    ap.add_argument("--n-rostro", type=int, default=N_AUG_ROSTRO,
                    help="Imagenes aumentadas por original (rostro)")
    ap.add_argument("--n-cuerpo", type=int, default=N_AUG_CUERPO,
                    help="Imagenes aumentadas por original (cuerpo)")
    ap.add_argument("--solo", help="Procesar solo esta persona")
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    ap.add_argument("--rehacer", action="store_true",
                    help="Rehacer TODO (borra 'aug_' previos). Por defecto solo "
                         "aumenta las fotos nuevas (incremental).")
    args = ap.parse_args()

    n_por_tipo = {config.TIPO_ROSTRO: args.n_rostro,
                  config.TIPO_CUERPO: args.n_cuerpo}
    rng = np.random.default_rng(args.semilla)
    tipos = config.TIPOS if args.modo == "ambos" else (args.modo,)

    print("Data augmentation -> modo: %s (%s)"
          % (args.modo, "rehacer todo" if args.rehacer else "solo nuevas"))
    for tipo in tipos:
        aumentar_tipo(tipo, n_por_tipo[tipo], solo=args.solo, rng=rng,
                      rehacer=args.rehacer)

    print("\n[LISTO] Siguiente paso:  python 2_entrenar.py")


if __name__ == "__main__":
    main()
