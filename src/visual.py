# -*- coding: utf-8 -*-
"""
visual.py
=========
Ayudas de visualizacion: dibujar el recuadro de la persona con su nombre y el
porcentaje de confianza, tal como en las figuras de la tesis.
"""

import cv2

import config


# Colores BGR
VERDE = (0, 200, 0)
ROJO = (0, 0, 255)


def dibujar_deteccion(frame, caja, nombre, confianza):
    """
    Dibuja el recuadro de una persona y su etiqueta.

    - Verde  -> persona identificada (nombre conocido).
    - Rojo   -> desconocido.
    caja: (x, y, w, h) o (x, y, w, h, peso).
    """
    x, y, w, h = caja[:4]
    conocido = nombre != config.ETIQUETA_DESCONOCIDO
    color = VERDE if conocido else ROJO

    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    texto = "%s: %.1f%%" % (nombre, confianza * 100.0)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX,
                                  config.FUENTE_ESCALA, config.FUENTE_GROSOR)

    # Si no hay espacio sobre la caja (esquina pegada al borde superior),
    # dibuja la etiqueta DENTRO de la caja, por debajo de la barra de titulo
    # (primeros ~32 px) para que no quede tapada.
    if y - th - 8 < 32:
        y_top = max(y + 4, 34)
    else:
        y_top = y - th - 8

    cv2.rectangle(frame, (x, y_top), (x + tw + 6, y_top + th + 10), color, -1)
    cv2.putText(frame, texto, (x + 3, y_top + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, config.FUENTE_ESCALA,
                (255, 255, 255), config.FUENTE_GROSOR)
    return frame


def barra_titulo(frame, texto):
    """Escribe un titulo en la esquina superior izquierda del fotograma."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(frame, texto, (10, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return frame
