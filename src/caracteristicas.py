# -*- coding: utf-8 -*-
"""
caracteristicas.py
==================
Extraccion de caracteristicas mediante HOG (Histogram of Oriented Gradients).

HOG es el UNICO descriptor utilizado en este proyecto. Transforma un recorte de
imagen (el cuerpo/silueta de una persona) en un vector numerico que describe la
distribucion de gradientes orientados, es decir, la forma y estructura del
individuo. Ese vector es la entrada del clasificador SVM.

Referencia: Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients
for Human Detection.
"""

import cv2
import numpy as np

import config


class ExtractorHOG:
    """Calcula el descriptor HOG de una imagen usando cv2.HOGDescriptor."""

    def __init__(self,
                 win_size=config.HOG_CUERPO_WIN_SIZE,
                 block_size=config.HOG_BLOCK_SIZE,
                 block_stride=config.HOG_BLOCK_STRIDE,
                 cell_size=config.HOG_CELL_SIZE,
                 nbins=config.HOG_NBINS):
        self.win_size = tuple(win_size)
        self.block_size = tuple(block_size)
        self.block_stride = tuple(block_stride)
        self.cell_size = tuple(cell_size)
        self.nbins = nbins
        self.hog = cv2.HOGDescriptor(
            _winSize=self.win_size,
            _blockSize=self.block_size,
            _blockStride=self.block_stride,
            _cellSize=self.cell_size,
            _nbins=self.nbins,
        )

    # -- Constructores auxiliares ------------------------------------------
    @classmethod
    def de_tipo(cls, tipo):
        """Crea el extractor con la ventana HOG adecuada al tipo (rostro/cuerpo)."""
        return cls(win_size=config.hog_win_size_de(tipo))

    @classmethod
    def desde_params(cls, params):
        """Reconstruye el extractor a partir de los parametros HOG de un modelo."""
        if not params:
            return cls()
        return cls(
            win_size=params.get("win_size", config.HOG_CUERPO_WIN_SIZE),
            block_size=params.get("block_size", config.HOG_BLOCK_SIZE),
            block_stride=params.get("block_stride", config.HOG_BLOCK_STRIDE),
            cell_size=params.get("cell_size", config.HOG_CELL_SIZE),
            nbins=params.get("nbins", config.HOG_NBINS),
        )

    def params(self):
        """Devuelve un dict con los parametros HOG (para guardar en el modelo)."""
        return {
            "win_size": self.win_size,
            "block_size": self.block_size,
            "block_stride": self.block_stride,
            "cell_size": self.cell_size,
            "nbins": self.nbins,
        }

    # -- Utilidades internas ------------------------------------------------
    def _preparar(self, imagen):
        """Convierte a escala de grises y redimensiona a la ventana HOG."""
        if imagen is None:
            raise ValueError("Se recibio una imagen vacia (None).")
        if imagen.ndim == 3:
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        else:
            gris = imagen
        # cv2.resize espera (ancho, alto)
        gris = cv2.resize(gris, self.win_size, interpolation=cv2.INTER_CUBIC)
        return gris

    # -- API publica --------------------------------------------------------
    def extraer(self, imagen):
        """Devuelve el vector HOG (1D, float32) de una sola imagen."""
        gris = self._preparar(imagen)
        descriptor = self.hog.compute(gris)
        return descriptor.flatten().astype(np.float32)

    def extraer_lote(self, imagenes):
        """Devuelve una matriz (n_muestras x n_caracteristicas) para una lista."""
        vectores = [self.extraer(img) for img in imagenes]
        return np.asarray(vectores, dtype=np.float32)

    @property
    def dimension(self):
        """Numero de caracteristicas que produce el descriptor (p.ej. 3780)."""
        muestra = np.zeros((self.win_size[1], self.win_size[0]), dtype=np.uint8)
        return int(self.hog.compute(muestra).size)
