# -*- coding: utf-8 -*-
"""
deteccion.py
============
Deteccion de personas (cuerpo) mediante YOLO (yolov8n, clase 'person').

Se usa en la RE-IDENTIFICACION (camara 2) y en la generacion del dataset de
cuerpo. Aqui solo se LOCALIZA a la persona; el descriptor (HOG) y el
clasificador (SVM) estan en otros modulos.
"""

import config


class DetectorPersonasYOLO:
    """Localiza personas (cuerpo) usando YOLO (yolov8n), clase 'person'."""

    def __init__(self, ruta_modelo=config.RUTA_YOLO_PERSONA,
                 conf=config.YOLO_PERSONA_CONF):
        import os
        from ultralytics import YOLO  # import diferido
        if os.path.exists(ruta_modelo):
            self.modelo = YOLO(ruta_modelo)
        else:
            self.modelo = YOLO("yolov8n.pt")  # descarga automatica
        self.conf = conf

    def detectar(self, frame):
        """Devuelve [(x, y, w, h, conf), ...] de personas (clase 0)."""
        res = self.modelo.predict(frame, classes=[0], conf=self.conf,
                                  verbose=False)[0]
        detecciones = []
        if res.boxes is not None:
            for box in res.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                c = float(box.conf[0]) if box.conf is not None else 1.0
                detecciones.append((x1, y1, x2 - x1, y2 - y1, c))
        detecciones.sort(key=lambda d: d[4], reverse=True)
        return detecciones

    @staticmethod
    def recortar(frame, caja):
        """Recorta la region (x, y, w, h) del fotograma, con recorte seguro."""
        x, y, w, h = caja[:4]
        alto, ancho = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(ancho, x + w), min(alto, y + h)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]


def crear_detector_cuerpo():
    """Crea el detector de cuerpos (YOLO yolov8n)."""
    return DetectorPersonasYOLO()
