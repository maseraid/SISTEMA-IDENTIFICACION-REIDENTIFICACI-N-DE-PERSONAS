# -*- coding: utf-8 -*-
"""
deteccion_rostro.py
===================
Deteccion de ROSTROS mediante YOLO (usada en la IDENTIFICACION, camara 1).

Segun lo solicitado, la identificacion usa YOLO + HOG + SVM:
    - YOLO  -> localiza la cara dentro del fotograma (este modulo).
    - HOG   -> describe la cara (caracteristicas.py).
    - SVM   -> decide de quien es la cara (modelo.py).

Se emplea un modelo YOLOv8 especializado en rostros (yolov8n-face.pt). En la
tesis original la deteccion facial tambien se apoyaba en YOLO (Figura 23).
"""

import config

# La importacion de ultralytics puede ser costosa; se hace de forma diferida.
_YOLO = None


def _cargar_yolo(ruta):
    global _YOLO
    if _YOLO is None:
        from ultralytics import YOLO  # import diferido
        _YOLO = YOLO
    return _YOLO(ruta)


class DetectorRostrosYOLO:
    """Localiza rostros con un modelo YOLOv8-face."""

    def __init__(self, ruta_modelo=config.RUTA_YOLO_ROSTRO,
                 conf=config.YOLO_CONF, imgsz=config.YOLO_IMGSZ,
                 margen=config.ROSTRO_MARGEN):
        import os
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(
                "No se encontro el modelo YOLO de rostros en '%s'.\n"
                "Descarga 'yolov8n-face.pt' y coloca el archivo en la carpeta "
                "modelos/ (ver README)." % ruta_modelo)
        self.modelo = _cargar_yolo(ruta_modelo)
        self.conf = conf
        self.imgsz = imgsz
        self.margen = margen

    def detectar(self, frame):
        """
        Devuelve una lista de rostros [(x, y, w, h, conf), ...] ordenada por
        confianza descendente.
        """
        resultados = self.modelo.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                          verbose=False)
        detecciones = []
        alto, ancho = frame.shape[:2]
        for r in resultados:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                c = float(box.conf[0]) if box.conf is not None else 1.0
                # Anade un margen alrededor del rostro.
                bw, bh = x2 - x1, y2 - y1
                mx, my = bw * self.margen, bh * self.margen
                x1 = max(0, int(x1 - mx))
                y1 = max(0, int(y1 - my))
                x2 = min(ancho, int(x2 + mx))
                y2 = min(alto, int(y2 + my))
                detecciones.append((x1, y1, x2 - x1, y2 - y1, c))
        detecciones.sort(key=lambda d: d[4], reverse=True)
        return detecciones

    @staticmethod
    def recortar(frame, caja):
        x, y, w, h = caja[:4]
        alto, ancho = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(ancho, x + w), min(alto, y + h)
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]
