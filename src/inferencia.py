# -*- coding: utf-8 -*-
"""
inferencia.py
=============
Bucle de inferencia para la IDENTIFICACION (rostro) y la RE-IDENTIFICACION (cuerpo).

Segun el tipo:

    tipo = 'rostro' (IDENTIFICACION, camara 1):
        Detectar cara con YOLO -> HOG(cara) -> SVM -> nombre + %

    tipo = 'cuerpo' (RE-IDENTIFICACION, camara 2):
        Detectar cuerpo con HOG+SVM -> HOG(cuerpo) -> SVM -> nombre + %

El procedimiento general es:
    Leer modelo HOG+SVM del tipo indicado
    Leer video
    while hay fotogramas:
        Detectar (YOLO si rostro / HOG si cuerpo)
        Para cada deteccion:
            Definir ROI
            Extraer vector HOG del ROI
            Predecir identidad con SVM
            Dibujar recuadro + nombre (o 'desconocido' si conf < umbral)
    Mostrar resultados
"""

import cv2

import config
from src.caracteristicas import ExtractorHOG
from src.modelo import ModeloReID
from src import visual


ETIQUETAS = {
    config.TIPO_ROSTRO: "IDENTIFICACION (Camara 1) - ROSTRO",
    config.TIPO_CUERPO: "RE-IDENTIFICACION (Camara 2) - CUERPO",
}


def construir(tipo):
    """Devuelve (detector, modelo, extractor) para el tipo indicado."""
    ruta = config.ruta_modelo_de(tipo)
    modelo = ModeloReID.cargar(ruta)
    extractor = ExtractorHOG.desde_params(modelo.params_hog)

    if tipo == config.TIPO_ROSTRO:
        from src.deteccion_rostro import DetectorRostrosYOLO
        detector = DetectorRostrosYOLO()
    else:
        from src.deteccion import crear_detector_cuerpo
        detector = crear_detector_cuerpo()
    return detector, modelo, extractor


def _redimensionar(frame, ancho):
    """Redimensiona el fotograma al ancho objetivo manteniendo la proporcion."""
    h, w = frame.shape[:2]
    if w == ancho:
        return frame
    alto = max(1, int(round(h * ancho / float(w))))
    interp = cv2.INTER_AREA if ancho < w else cv2.INTER_LINEAR
    return cv2.resize(frame, (ancho, alto), interpolation=interp)


def procesar_video(fuente, tipo, ruta_modelo=None, usar_camara=False,
                   sin_deteccion=False, umbral=None,
                   mostrar=True, guardar_salida=None, etiqueta_modo=None,
                   pantalla_completa=config.VENTANA_PANTALLA_COMPLETA):
    """
    Ejecuta el reconocimiento HOG+SVM sobre un video/camara.

    tipo: 'rostro' (identificacion) o 'cuerpo' (re-identificacion).
    sin_deteccion: si True, clasifica el fotograma completo (sin detector).
    umbral: confianza minima para aceptar la identidad. Si es None, usa el
            umbral propio del tipo (config.UMBRAL_ROSTRO / config.UMBRAL_CUERPO).
    pantalla_completa: si True, abre la ventana de video a pantalla completa.
    """
    detector, modelo, extractor = construir(tipo)
    if umbral is None:
        umbral = config.umbral_de(tipo)
    if sin_deteccion:
        detector = None

    etiqueta_modo = etiqueta_modo or ETIQUETAS.get(tipo, tipo.upper())
    tecnica = "YOLO + HOG + SVM"

    cap = cv2.VideoCapture(int(fuente) if usar_camara else fuente)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video: %s" % fuente)

    escritor = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    ventana_lista = False

    conteo = {}
    print("[INFO] %s | tecnica: %s | clases: %s"
          % (etiqueta_modo, tecnica, modelo.clases))
    print("[INFO] Pulsa ESC para salir.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = _redimensionar(frame, config.PROC_ANCHO)

        if not ventana_lista:
            alto, ancho = frame.shape[:2]
            if mostrar:
                cv2.namedWindow(etiqueta_modo, cv2.WINDOW_NORMAL)
                if pantalla_completa:
                    cv2.setWindowProperty(etiqueta_modo, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.resizeWindow(etiqueta_modo, ancho, alto)
            if guardar_salida:
                escritor = cv2.VideoWriter(guardar_salida, fourcc, 20.0,
                                           (ancho, alto))
            ventana_lista = True

        if sin_deteccion:
            cajas = [(0, 0, frame.shape[1], frame.shape[0])]
        else:
            cajas = detector.detectar(frame)

        for caja in cajas:
            if sin_deteccion:
                recorte = frame
            else:
                recorte = detector.recortar(frame, caja)
            if recorte is None or recorte.size == 0:
                continue

            vector = extractor.extraer(recorte)                 # HOG
            nombre, confianza = modelo.predecir(vector, umbral=umbral)  # SVM
            visual.dibujar_deteccion(frame, caja, nombre, confianza)
            conteo[nombre] = conteo.get(nombre, 0) + 1

        visual.barra_titulo(frame, "%s  [%s]" % (etiqueta_modo, tecnica))

        if escritor is not None:
            escritor.write(frame)
        if mostrar:
            cv2.imshow(etiqueta_modo, frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if escritor is not None:
        escritor.release()
    cv2.destroyAllWindows()

    print("\n[RESUMEN] Reconocimientos por clase:")
    for nombre, n in sorted(conteo.items(), key=lambda kv: kv[1], reverse=True):
        print("   %-15s %d" % (nombre, n))
    return conteo
