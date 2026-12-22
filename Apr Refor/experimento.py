#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experimento 1 · ¿Partir de la red supervisada o aprender desde cero?

Las dos partidas usan la misma arquitectura, ven lo mismo, cobran la misma
recompensa y practican las mismas horas de vehículo, con tres semillas cada una.
Solo cambian los pesos iniciales y el ruido con el que exploran (0,1 desde DART,
que ya sabe conducir; 0,5 desde cero, que tiene que descubrirlo todo).

La red supervisada de partida se copia a datos/partida.pt la primera vez, para
que siga siendo la misma aunque después aparezca otra mejor.

Se puede cortar y relanzar: lo terminado no se repite y lo que quedó a medias
continúa desde su último guardado.

Uso:
    python experimento.py                (o desde la interfaz, sin comandos)
    python experimento.py --resumen
"""

import argparse
import csv
import os
import shutil
import statistics as st

import torch

import base
from base import PARTIDAS, SEMILLAS
from entrenar_rl import Config, entrenar, modelo_supervisado


def _progreso(nombre):
    ruta = os.path.join(base.MODELOS, nombre, "progreso.csv")
    if not os.path.exists(ruta):
        return []
    with open(ruta, encoding="utf-8", newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def resumen(horas):
    """Media de las semillas en varios puntos de la práctica: interesa tanto
    dónde acaba cada una como cuánto tarda en llegar."""
    print("%-6s %9s %2s %8s %8s %8s %8s %9s" % (
        "parte", "práctica", "n", "nota", "llegan", "chocan", "limpios",
        "t.llegada"))
    for p in PARTIDAS:
        for f in (0.0, 0.1, 0.25, 0.5, 1.0):
            filas = []
            for s in SEMILLAS:
                pr = [r for r in _progreso("%s_s%d" % (p, s))
                      if r["horas_veh"] >= 0.995 * f * horas]
                if pr:
                    filas.append(pr[0])
            if filas:
                def m(k):
                    return st.mean(r[k] for r in filas)
                print("%-6s %7.0f h %2d %8.4f %7.1f%% %7.1f%% %7.1f%% %7.1f s"
                      % (p, f * horas, len(filas), m("nota"), m("llegan"),
                         m("chocan"), m("limpios"), m("t_llegada")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--horas-veh", dest="horas", type=float,
                    default=Config.horas_veh)
    ap.add_argument("--resumen", action="store_true")
    args = ap.parse_args()
    if args.resumen:
        resumen(args.horas)
        return
    base.asegurar(base.DATOS)
    fija = os.path.join(base.DATOS, "partida.pt")
    if not os.path.isfile(fija):
        origen = modelo_supervisado()
        shutil.copyfile(origen, fija + ".tmp")
        os.replace(fija + ".tmp", fija)
        print("[exp] red de partida: %s" % origen, flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Una semilla de cada partida antes de pasar a la siguiente: si se corta, ya
    # hay algo que comparar.
    for s in SEMILLAS:
        for p in PARTIDAS:
            nombre = "%s_s%d" % (p, s)
            hecho = _progreso(nombre)
            if hecho and hecho[-1]["horas_veh"] >= 0.995 * args.horas:
                continue
            nota = entrenar(Config(partida=p, semilla=s, horas_veh=args.horas),
                            device, os.path.join(base.MODELOS, nombre))
            print("[exp] %s terminado: mejor nota %.4f" % (nombre, nota),
                  flush=True)
            if device == "cuda":
                torch.cuda.empty_cache()
    resumen(args.horas)


if __name__ == "__main__":
    main()
