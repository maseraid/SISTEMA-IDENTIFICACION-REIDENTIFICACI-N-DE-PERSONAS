# -*- coding: utf-8 -*-
"""
modelo.py
=========
Clasificador de identidad basado en SVM (Support Vector Machine).

El SVM es el UNICO clasificador del sistema. Recibe los vectores HOG de las
personas conocidas y aprende un hiperplano (kernel rbf/lineal) que separa las
clases en el espacio de caracteristicas. Durante la identificacion y la
re-identificacion, compara el vector HOG de la persona observada con lo
aprendido y devuelve la clase mas probable junto con su confianza.

Referencia: Cortes, C., & Vapnik, V. (1995). Support-Vector Networks.

El modelo se serializa a disco con joblib e incluye:
    - un Pipeline (StandardScaler + SVC probabilistico),
    - la lista de clases (indice -> nombre),
    - los parametros HOG usados (para reproducibilidad).
"""

import os
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config


class ModeloReID:
    """Envuelve el clasificador SVM y la metadata necesaria para usarlo."""

    def __init__(self, pipeline=None, clases=None, params_hog=None, tipo=None):
        self.pipeline = pipeline
        self.clases = clases or []
        self.params_hog = params_hog or {}
        self.tipo = tipo

    # -- Entrenamiento ------------------------------------------------------
    @classmethod
    def entrenar(cls, X, y, clases,
                 kernel=config.SVM_KERNEL,
                 C=config.SVM_C,
                 gamma=config.SVM_GAMMA,
                 params_hog=None,
                 tipo=None):
        """
        Entrena un SVM sobre las caracteristicas HOG.

        X : matriz (n_muestras x n_caracteristicas) de vectores HOG.
        y : vector de etiquetas enteras.
        clases : lista nombre de clase por indice.
        """
        pipeline = Pipeline([
            ("escalado", StandardScaler()),
            ("svm", SVC(kernel=kernel, C=C, gamma=gamma,
                        probability=True, random_state=config.RANDOM_STATE)),
        ])
        pipeline.fit(X, y)
        return cls(pipeline=pipeline, clases=list(clases),
                   params_hog=params_hog or {}, tipo=tipo)

    # -- Prediccion ---------------------------------------------------------
    def predecir(self, vector_hog, umbral=config.UMBRAL_ROSTRO):
        """
        Predice la identidad de un unico vector HOG.

        Retorna (nombre, confianza) donde:
            - nombre es la clase predicha, o 'desconocido' si confianza < umbral.
            - confianza es la probabilidad de la mejor clase (0..1).
        """
        vector_hog = np.asarray(vector_hog, dtype=np.float32).reshape(1, -1)
        probabilidades = self.pipeline.predict_proba(vector_hog)[0]
        idx = int(np.argmax(probabilidades))
        confianza = float(probabilidades[idx])

        if confianza < umbral:
            return config.ETIQUETA_DESCONOCIDO, confianza
        return self.clases[idx], confianza

    def predecir_indices(self, X):
        """Devuelve los indices de clase predichos (sin umbral). Util para metricas."""
        return self.pipeline.predict(X)

    # -- Persistencia -------------------------------------------------------
    def guardar(self, ruta):
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
        joblib.dump({
            "pipeline": self.pipeline,
            "clases": self.clases,
            "params_hog": self.params_hog,
            "tipo": self.tipo,
        }, ruta)
        return ruta

    @classmethod
    def cargar(cls, ruta):
        if not os.path.exists(ruta):
            raise FileNotFoundError(
                "No se encontro el modelo en '%s'. Ejecuta primero 2_entrenar.py" % ruta
            )
        datos = joblib.load(ruta)
        return cls(pipeline=datos["pipeline"],
                   clases=datos["clases"],
                   params_hog=datos.get("params_hog", {}),
                   tipo=datos.get("tipo"))
