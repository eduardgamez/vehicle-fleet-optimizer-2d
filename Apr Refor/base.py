#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rutas y piezas compartidas del aprendizaje por refuerzo.

Igual que «Apr Superv nube», esta carpeta no duplica nada: la física, el mapa,
el vector de entrada de la red, los escenarios y la nota son los que ya existen
en «Apr Superv local» y «Apr Superv nube». Importar este módulo los deja
disponibles (`nucleo`, `politica`, `rayos`, `escenarios`, `vectorizado`…).
"""

import os
import sys

RAIZ = os.path.dirname(os.path.abspath(__file__))
PROYECTO = os.path.dirname(RAIZ)
RAIZ_NUBE = os.path.join(PROYECTO, "Apr Superv nube")

if RAIZ_NUBE not in sys.path:
    sys.path.insert(1, RAIZ_NUBE)

import comun  # noqa: E402,F401  (añade «Apr Superv local» al path)
from comun import MAPA_ENTRENAMIENTO, MODELOS_DIR as MODELOS_NUBE  # noqa: E402,F401

DATOS = os.environ.get("TDR_REFOR", os.path.join(RAIZ, "datos"))
MODELOS = os.path.join(DATOS, "modelos")
GRANDES = os.path.join(DATOS, "grandes")

# Aquí y no en los guiones que los usan para que el panel los conozca sin tener
# que cargar PyTorch.
HORAS_VEH = 20000.0                 # práctica de un entrenamiento completo
SEMILLAS = (0, 1, 2)                # del experimento «desde DART o desde cero»
PARTIDAS = ("dart", "cero")


def asegurar(*carpetas):
    for c in carpetas:
        os.makedirs(c, exist_ok=True)
