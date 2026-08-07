# -*- coding: utf-8 -*-
"""
5_evaluar.py  (Validacion del sistema)
======================================
Evalua el/los modelo(s) HOG + SVM (rostro y/o cuerpo) y genera las metricas y
matrices de confusion.

Produce, por cada tipo, en resultados/:
    - Metricas globales (accuracy, precision, recall, F1).
    - Reporte por clase.
    - Matriz de confusion multiclase (PNG).
    - Matriz binaria one-vs-rest por persona (VP/FN/FP/VN + accuracy), como en
      la tesis.

Uso:
    python 5_evaluar.py                # evalua rostro y cuerpo (si existen)
    python 5_evaluar.py --tipo cuerpo
"""

import os
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

import config
from src import dataset
from src.caracteristicas import ExtractorHOG
from src.modelo import ModeloReID


def _guardar_matriz(cm, clases, titulo, ruta):
    fig, ax = plt.subplots(figsize=(1.6 * len(clases) + 2, 1.6 * len(clases) + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(clases)))
    ax.set_yticks(range(len(clases)))
    ax.set_xticklabels(clases, rotation=45, ha="right")
    ax.set_yticklabels(clases)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    umbral = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > umbral else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def evaluar_tipo(tipo):
    config.asegurar_directorios()
    ruta_modelo = config.ruta_modelo_de(tipo)
    if not os.path.exists(ruta_modelo):
        print("[AVISO] No existe el modelo de %s (%s). Omitido."
              % (tipo, ruta_modelo))
        return
    data_dir = config.data_dir_de(tipo)

    print("\n" + "=" * 65)
    print("VALIDACION DEL MODELO DE %s" % tipo.upper())
    print("=" * 65)

    modelo = ModeloReID.cargar(ruta_modelo)
    extractor = ExtractorHOG.desde_params(modelo.params_hog)

    imagenes, etiquetas, clases = dataset.cargar_dataset(data_dir)
    if not imagenes:
        print("[AVISO] No hay imagenes en %s. Omitido." % data_dir)
        return

    X = extractor.extraer_lote(imagenes)
    y = np.asarray(etiquetas)
    # Reproduce la particion de prueba usada al entrenar.
    _, X_eval, _, y_eval = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y)

    y_pred = modelo.predecir_indices(X_eval)
    acc = accuracy_score(y_eval, y_pred)
    prec = precision_score(y_eval, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_eval, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_eval, y_pred, average="macro", zero_division=0)

    print("Accuracy=%.4f  Precision=%.4f  Recall=%.4f  F1=%.4f" % (acc, prec, rec, f1))
    print("\nReporte por clase:")
    print(classification_report(y_eval, y_pred, target_names=clases, zero_division=0))

    cm = confusion_matrix(y_eval, y_pred, labels=range(len(clases)))
    print("Matriz de confusion multiclase (%s):\n%s" % (clases, cm))
    ruta_cm = os.path.join(config.RESULTADOS_DIR,
                           "matriz_confusion_%s_multiclase.png" % tipo)
    _guardar_matriz(cm, clases, "Matriz de confusion %s (HOG+SVM)" % tipo, ruta_cm)
    print("[OK] %s" % ruta_cm)

    print("\n--- Matrices one-vs-rest por persona ---")
    lineas = []
    for idx, clase in enumerate(clases):
        yt = (y_eval == idx).astype(int)
        yp = (y_pred == idx).astype(int)
        cmb = confusion_matrix(yt, yp, labels=[1, 0])
        vp, fn = cmb[0, 0], cmb[0, 1]
        fp, vn = cmb[1, 0], cmb[1, 1]
        total = vp + fn + fp + vn
        acc_c = (vp + vn) / total if total else 0.0
        print("  %-10s VP=%d FN=%d FP=%d VN=%d  accuracy=%.4f"
              % (clase, vp, fn, fp, vn, acc_c))
        _guardar_matriz(np.array([[vp, fn], [fp, vn]]), [clase, "otros"],
                        "Matriz %s - %s" % (tipo, clase),
                        os.path.join(config.RESULTADOS_DIR,
                                     "matriz_confusion_%s_%s.png" % (tipo, clase)))
        lineas.append("%s: accuracy=%.4f VP=%d FN=%d FP=%d VN=%d"
                      % (clase, acc_c, vp, fn, fp, vn))

    ruta_rep = os.path.join(config.RESULTADOS_DIR, "reporte_evaluacion_%s.txt" % tipo)
    with open(ruta_rep, "w", encoding="utf-8") as f:
        f.write("EVALUACION DEL MODELO DE %s (HOG + SVM)\n" % tipo.upper())
        f.write("=" * 55 + "\n\n")
        f.write("Accuracy global : %.4f\n" % acc)
        f.write("Precision global: %.4f\n" % prec)
        f.write("Recall global   : %.4f\n" % rec)
        f.write("F1 global       : %.4f\n\n" % f1)
        f.write("Por clase (one-vs-rest):\n")
        f.write("\n".join(lineas) + "\n")
    print("[OK] %s" % ruta_rep)


def main():
    ap = argparse.ArgumentParser(description="Validacion del/los modelo(s) HOG+SVM")
    ap.add_argument("--tipo", choices=list(config.TIPOS) + ["ambos"], default="ambos")
    args = ap.parse_args()
    tipos = config.TIPOS if args.tipo == "ambos" else (args.tipo,)
    for tipo in tipos:
        evaluar_tipo(tipo)


if __name__ == "__main__":
    main()
