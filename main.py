# -*- coding: utf-8 -*-
"""
main.py
=======
Menu principal del sistema de Re-Identificacion de personas.

Arquitectura:
    - IDENTIFICACION (Camara 1) por ROSTRO    : YOLO + HOG + SVM
    - RE-IDENTIFICACION (Camara 2) por CUERPO : YOLO + HOG + SVM

Ejecuta:
    python main.py
"""

import os

import config
from src import dataset


def _pausa():
    input("\nPulsa ENTER para continuar...")


def _mostrar_estado():
    print("\n--- Estado ---")
    for tipo in config.TIPOS:
        resumen = dataset.resumen_dataset(config.data_dir_de(tipo))
        modelo = "SI" if os.path.exists(config.ruta_modelo_de(tipo)) else "NO"
        detalle = ", ".join("%s=%d" % (k, v) for k, v in resumen.items()) or "vacio"
        print("  %-7s | dataset: %-30s | modelo: %s" % (tipo, detalle, modelo))
    yolo = "SI" if os.path.exists(config.RUTA_YOLO_ROSTRO) else "NO (falta yolov8n-face.pt)"
    print("  YOLO rostros: %s" % yolo)


def _pedir_tipo():
    t = input("Tipo [rostro/cuerpo]: ").strip().lower()
    return config.TIPO_ROSTRO if t.startswith("r") else config.TIPO_CUERPO


def menu():
    config.asegurar_directorios()
    opciones = """
=====================================================================
  RE-IDENTIFICACION DE PERSONAS  ::  YOLO + HOG + SVM
  Identificar la CARA (camara 1) y re-identificar el CUERPO (camara 2)
=====================================================================
  1. Generar dataset desde VIDEO / camara (persona real)
  2. Entrenar los modelos HOG + SVM (rostro y cuerpo)
  3. IDENTIFICAR por ROSTRO    (Camara 1) -> YOLO + HOG + SVM
  4. RE-IDENTIFICAR por CUERPO (Camara 2) -> YOLO + HOG + SVM
  5. VALIDAR los modelos (metricas + matrices de confusion)
  0. Salir
=====================================================================
"""
    while True:
        _mostrar_estado()
        print(opciones)
        op = input("Opcion: ").strip()

        if op == "1":
            tipo = _pedir_tipo()
            nombre = input("Nombre de la persona: ").strip()
            ruta = input("Ruta del video (vacio = webcam 0): ").strip()
            from importlib import import_module
            gd = import_module("1_generar_dataset")
            if ruta:
                gd.generar(nombre, ruta, tipo=tipo, usar_camara=False)
            else:
                gd.generar(nombre, 0, tipo=tipo, usar_camara=True)
            _pausa()
        elif op == "2":
            from importlib import import_module
            import_module("2_entrenar").main()
            _pausa()
        elif op == "3":
            from src.inferencia import procesar_video
            ruta = input("Ruta del video (vacio = webcam 0): ").strip()
            sd = input("Sin deteccion (fotograma completo)? [s/N]: ").strip().lower() == "s"
            if ruta:
                procesar_video(ruta, config.TIPO_ROSTRO, sin_deteccion=sd)
            else:
                procesar_video(0, config.TIPO_ROSTRO, usar_camara=True, sin_deteccion=sd)
            _pausa()
        elif op == "4":
            from src.inferencia import procesar_video
            ruta = input("Ruta del video (vacio = webcam 0): ").strip()
            sd = input("Sin deteccion (fotograma completo)? [s/N]: ").strip().lower() == "s"
            if ruta:
                procesar_video(ruta, config.TIPO_CUERPO, sin_deteccion=sd)
            else:
                procesar_video(0, config.TIPO_CUERPO, usar_camara=True, sin_deteccion=sd)
            _pausa()
        elif op == "5":
            from importlib import import_module
            import_module("5_evaluar").main()
            _pausa()
        elif op == "0":
            print("Hasta luego.")
            break
        else:
            print("Opcion no valida.")


if __name__ == "__main__":
    menu()
