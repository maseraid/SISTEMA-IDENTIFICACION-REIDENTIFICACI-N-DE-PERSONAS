# -*- coding: utf-8 -*-
"""
imagen_io.py
============
Lectura y escritura de imagenes segura para rutas con caracteres NO ASCII
(acentos, ñ, etc.).

En Windows, cv2.imread / cv2.imwrite fallan cuando la ruta contiene caracteres
como 'ñ', 'á', 'é'... (p. ej. "Christopher Guaña"). Estas funciones evitan el
problema leyendo/escribiendo los bytes con numpy (que sí respeta la ruta
Unicode) y (de)codificando con cv2.imdecode / cv2.imencode.
"""

import os
import cv2
import numpy as np


def leer(ruta, flags=cv2.IMREAD_COLOR):
    """Lee una imagen desde disco (soporta rutas con acentos/ñ). None si falla."""
    try:
        buffer = np.fromfile(ruta, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, flags)


def guardar(ruta, imagen):
    """Guarda una imagen en disco (soporta rutas con acentos/ñ). True si ok."""
    ext = os.path.splitext(ruta)[1]
    if not ext:
        ext = ".jpg"
    ok, buffer = cv2.imencode(ext, imagen)
    if not ok:
        return False
    try:
        buffer.tofile(ruta)
    except (OSError, ValueError):
        return False
    return True
