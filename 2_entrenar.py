# -*- coding: utf-8 -*-
"""
2_entrenar.py  (Desarrollo de los modelos de reconocimiento)
============================================================
Entrena el/los clasificador(es) HOG + SVM.

Se entrena UN modelo por tipo:
    - ROSTRO (identificacion): HOG de la cara (64x64) + SVM.
    - CUERPO (re-identificacion): HOG del cuerpo (64x128) + SVM.

Flujo por tipo:
    1. Carga Data/<tipo>/<persona>/           (dataset.cargar_dataset).
    2. Extrae el vector HOG de cada imagen     (ExtractorHOG segun el tipo).
    3. Divide en entrenamiento/prueba          (train_test_split).
    4. Entrena un SVM                          (ModeloReID.entrenar).
    5. Evalua en prueba (accuracy/precision/recall) y guarda el modelo.

Uso:
    python 2_entrenar.py                 # entrena ambos (si hay datos)
    python 2_entrenar.py --tipo rostro
    python 2_entrenar.py --tipo cuerpo --kernel linear --C 1.0
"""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

import config
from src import dataset
from src.caracteristicas import ExtractorHOG
from src.modelo import ModeloReID


def entrenar_tipo(tipo, kernel=config.SVM_KERNEL, C=config.SVM_C,
                  gamma=config.SVM_GAMMA, test_size=config.TEST_SIZE):
    config.asegurar_directorios()
    data_dir = config.data_dir_de(tipo)

    print("\n" + "=" * 65)
    print("ENTRENANDO MODELO DE %s" % tipo.upper())
    print("=" * 65)
    print("[1/5] Cargando dataset desde %s ..." % data_dir)
    imagenes, etiquetas, clases = dataset.cargar_dataset(data_dir)
    if len(clases) < 2:
        print("[AVISO] Se necesitan >=2 personas con imagenes en %s. Omitido." % data_dir)
        return None
    print("      Clases: %s | Total imagenes: %d" % (clases, len(imagenes)))

    print("[2/5] Extrayendo caracteristicas HOG (%s) ..." % str(config.hog_win_size_de(tipo)))
    extractor = ExtractorHOG.de_tipo(tipo)
    X = extractor.extraer_lote(imagenes)
    y = np.asarray(etiquetas)
    print("      Matriz de caracteristicas: %s (dim HOG = %d)"
          % (str(X.shape), extractor.dimension))

    print("[3/5] Particion entrenamiento/prueba (%.0f/%.0f) ..."
          % ((1 - test_size) * 100, test_size * 100))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=config.RANDOM_STATE, stratify=y)

    print("[4/5] Entrenando SVM (kernel=%s, C=%s, gamma=%s) ..." % (kernel, C, gamma))
    modelo = ModeloReID.entrenar(X_train, y_train, clases, kernel=kernel, C=C,
                                 gamma=gamma, params_hog=extractor.params(), tipo=tipo)

    print("[5/5] Evaluando en prueba ...")
    y_pred = modelo.predecir_indices(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    print("      Accuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f"
          % (acc, prec, rec, f1))
    print("Reporte por clase:")
    print(classification_report(y_test, y_pred, target_names=clases, zero_division=0))
    print("Matriz de confusion (%s):\n%s" % (clases, confusion_matrix(y_test, y_pred)))

    ruta = modelo.guardar(config.ruta_modelo_de(tipo))
    print("[OK] Modelo de %s guardado en: %s" % (tipo.upper(), ruta))
    return modelo


def main():
    ap = argparse.ArgumentParser(description="Entrenamiento HOG+SVM")
    ap.add_argument("--tipo", choices=list(config.TIPOS) + ["ambos"], default="ambos",
                    help="rostro, cuerpo o ambos (por defecto)")
    ap.add_argument("--kernel", default=config.SVM_KERNEL, choices=["linear", "rbf"])
    ap.add_argument("--C", type=float, default=config.SVM_C)
    ap.add_argument("--gamma", default=config.SVM_GAMMA)
    ap.add_argument("--test-size", type=float, default=config.TEST_SIZE)
    args = ap.parse_args()

    tipos = config.TIPOS if args.tipo == "ambos" else (args.tipo,)
    entrenados = 0
    for tipo in tipos:
        if entrenar_tipo(tipo, kernel=args.kernel, C=args.C, gamma=args.gamma,
                         test_size=args.test_size) is not None:
            entrenados += 1

    if entrenados == 0:
        raise SystemExit(
            "\nNo se entreno ningun modelo. Genera datos primero, por ejemplo:\n"
            "  python recortar_dataset.py --tipo rostro   (desde fotos)\n"
            "  python 1_generar_dataset.py --tipo rostro|cuerpo --nombre X --video ...\n"
            "  python generar_dataset_tracking.py --video V.mp4   (rostro+cuerpo)")


if __name__ == "__main__":
    main()
