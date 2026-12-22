#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lo que hace Hybrid A* en los escenarios del examen, para comparar POR GRUPOS.

Los escenarios de examen no traen rutas: solo dicen de dónde sale cada uno y
adónde va. Aquí se resuelven los primeros CASOS que tienen más de un grupo y un
modo que lo tiene en cuenta (no el global). Se planifica en un solo orden, por
grupo y prioridad, con la calidad 4 del dataset y el techo de nodos completo.

La comparación la hace `evaluar_rl.py`. Se guarda cada vehículo según se
resuelve, así que se puede cortar y relanzar.

Uso:
    python referencia.py --procesos 12
"""

import argparse
import json
import os

import base
import escenarios as esc
from grandes import CALIDAD, _guardar, _iniciar, _planificar

CARPETA = os.path.join(base.DATOS, "referencia")
CASOS = 100


def elegidos(n=CASOS):
    return [e for e in esc.cargar("seleccion") if e["opt"] != "global"
            and len({v["grupo"] for v in e["especs"]}) > 1][:n]


def _ruta(e):
    return os.path.join(CARPETA, "e%d.json" % e["semilla"])


def _resolver(e):
    import grandes
    from nucleo import CAP_COMPLETO
    # Los mismos vehículos que verá la red.
    vehs = esc.flotas([e])[0][0]
    orden = sorted(range(len(vehs)),
                   key=lambda i: (vehs[i].grupo, vehs[i].prioridad))
    grandes._PL.deadline, grandes._PL.max_exp = None, CAP_COMPLETO
    parcial = os.path.join(CARPETA, "parcial_%d.json" % e["semilla"])
    trays, _, segs = _planificar(vehs, orden, e["semilla"], parcial)
    dur = [None if trays[i] is None
           else round((len(trays[i]) - 1) * vehs[i].dt_plan, 1)
           for i in range(len(vehs))]
    _guardar(dict(e, duracion=dur, segundos_calculo=round(segs, 1)), _ruta(e))
    if os.path.exists(parcial):
        os.remove(parcial)
    return sum(d is not None for d in dur), len(dur), segs


def cargar():
    """Los que ya están resueltos."""
    fuera = []
    for e in elegidos():
        if os.path.isfile(_ruta(e)):
            with open(_ruta(e), encoding="utf-8") as f:
                fuera.append(json.load(f))
    return fuera


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--procesos", type=int, default=12)
    ap.add_argument("--casos", type=int, default=CASOS)
    args = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    base.asegurar(CARPETA)
    pend = [e for e in elegidos(args.casos) if not os.path.isfile(_ruta(e))]
    print("[referencia] %d escenarios pendientes" % len(pend), flush=True)
    with ProcessPoolExecutor(args.procesos, initializer=_iniciar,
                             initargs=(CALIDAD,)) as ex:
        fut = [ex.submit(_resolver, e) for e in pend]
        for i, f in enumerate(as_completed(fut), 1):
            print("[referencia] %d/%d · %d de %d con ruta · %.0f s"
                  % (i, len(pend), *f.result()), flush=True)


if __name__ == "__main__":
    main()
