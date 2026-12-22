#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Flotas GRANDES resueltas con Hybrid A*, para examinar la generalización.

El supervisado se generó con flotas de 1 a 8 vehículos, porque con más se
dispara el cálculo del planificador clásico. Para saber si la red de refuerzo se
las arregla con muchos más hacen falta unas pocas flotas grandes resueltas por
el método de referencia.

Cada escenario se planifica en modo SECUENCIAL (un solo orden, por grupo y
prioridad), con la misma calidad 4 del dataset y el techo de nodos completo. A
diferencia del generador, no se recolocan los vehículos sin ruta: aquí las
condiciones iniciales tienen que ser exactamente las que verá la red, así que un
vehículo sin ruta se anota como tal.

Se guarda cada vehículo según se resuelve, así que se puede cortar y relanzar.

Uso:
    python grandes.py --procesos 6            (genera o continúa)
    python grandes.py --resumen
"""

import argparse
import glob
import json
import os
import random
import time

import base  # noqa: F401  (prepara el path)
from base import GRANDES, MAPA_ENTRENAMIENTO, asegurar

BASE_SEMILLA = 970_000_000          # disjunta de entrenamiento, selección y test
TAMANOS = (10, 15, 20, 30)
CASOS = 3                           # escenarios por tamaño
CALIDAD = 4

_ENV = _PL = None


def _iniciar(calidad):
    global _ENV, _PL
    from nucleo import Entorno, Planificador, cargar_mapa_en, warmup
    _ENV = Entorno()
    cargar_mapa_en(_ENV, MAPA_ENTRENAMIENTO)
    warmup()
    _PL = Planificador(_ENV)
    _PL.configurar_calidad(calidad)


def _planificar(vehs, orden, semilla, parcial):
    """Lo mismo que `nucleo.planificar_orden`, pero guardando cada vehículo en
    cuanto se resuelve: uno difícil puede llevar una hora, y así un corte solo
    pierde el que estuviera a medias."""
    from nucleo import Reservas, bloqueos_metas
    trays, motivos, antes = {}, {}, 0.0
    try:
        with open(parcial, encoding="utf-8") as f:
            p = json.load(f)
        if p["semilla"] == semilla:
            motivos = {int(i): m for i, m in p["motivos"].items()}
            trays = {int(i): None if r is None else [tuple(c) for c in r]
                     for i, r in p["tray"].items()}
            antes = p["segundos"]
    except (OSError, ValueError, KeyError):
        pass                               # no hay nada empezado
    t0 = time.perf_counter() - antes
    reservas = Reservas()
    for i in orden:
        v = vehs[i]
        if i not in motivos:
            _PL.bloqueos = bloqueos_metas(vehs, orden, excepto=i,
                                          pose0=v.inicio)
            r = _PL.planificar(v, reservas)
            motivos[i] = _PL.motivo
            trays[i] = r if r and len(r) >= 2 else [r[0], r[0]] if r else None
            _guardar({"semilla": semilla, "segundos": time.perf_counter() - t0,
                      "motivos": motivos, "tray": {
                          j: x and [[float(c) for c in q] for q in x]
                          for j, x in trays.items()}}, parcial)
        if trays[i] is not None:
            reservas.add(trays[i], v.length, v.width)
    return trays, motivos, time.perf_counter() - t0


def _guardar(datos, ruta):
    """Escribe aparte y cambia el nombre: un corte no deja un fichero roto."""
    with open(ruta + ".tmp", "w", encoding="utf-8") as f:
        json.dump(datos, f)
    os.replace(ruta + ".tmp", ruta)


def _parcial(n, k):
    return os.path.join(GRANDES, "parcial_n%02d_%03d.json" % (n, k))


def _resolver(t):
    n, k, calidad = t
    from generador import aleatorios_spec
    from generador_nube import sortear_preferencias
    from nucleo import (CAP_COMPLETO, DT, espec_a_vehiculo,
                        parsear_especificaciones)
    semilla = BASE_SEMILLA + 1000 * n + k
    while True:
        random.seed(semilla)
        especs = aleatorios_spec(_ENV, n)
        if especs is not None:
            for e, g, p in zip(especs, *sortear_preferencias(n)):
                e["grupo"], e["prioridad"] = g, p
            try:
                vehs = [espec_a_vehiculo(e, i, _ENV) for i, e in
                        enumerate(parsear_especificaciones(repr(especs)))]
                break
            except ValueError:             # una plaza no cabe por el redondeo
                pass
        semilla += 100_000                 # otra semilla
    orden = sorted(range(n), key=lambda i: (vehs[i].grupo, vehs[i].prioridad))
    _PL.deadline = None
    _PL.max_exp = CAP_COMPLETO
    trays, motivos, segs = _planificar(vehs, orden, semilla, _parcial(n, k))
    out = {"semilla": semilla, "opt": "secuencial", "especs": especs,
           "calidad": calidad, "segundos_calculo": round(segs, 1),
           "motivos": [motivos[i] for i in range(n)],
           "duracion": [None if trays[i] is None
                        else round((len(trays[i]) - 1) * DT, 1)
                        for i in range(n)],
           "tray": [None if trays[i] is None else
                    [[round(float(c), 4) for c in p] for p in trays[i]]
                    for i in range(n)]}
    _guardar(out, _ruta(n, k))
    if os.path.exists(_parcial(n, k)):
        os.remove(_parcial(n, k))
    return n, k, sum(t is not None for t in trays.values()), segs


def _ruta(n, k):
    return os.path.join(GRANDES, "n%02d_%03d.json" % (n, k))


def cargar(n=None):
    """Escenarios grandes ya resueltos (los de n vehículos, o todos)."""
    fuera = []
    for f in sorted(glob.glob(os.path.join(
            GRANDES, "n%s_*.json" % ("*" if n is None else "%02d" % n)))):
        with open(f, encoding="utf-8") as fh:
            fuera.append(json.load(fh))
    return fuera


def resumen():
    grupos = {}
    for e in cargar():
        grupos.setdefault(len(e["especs"]), []).append(e)
    print("%4s %6s %10s %12s %14s" % ("veh.", "casos", "con ruta",
                                      "s de viaje", "s de cálculo"))
    for n, es in sorted(grupos.items()):
        d = [x for e in es for x in e["duracion"]]
        ok = [x for x in d if x is not None]
        print("%4d %6d %9.1f%% %12.1f %14.1f"
              % (n, len(es), 100.0 * len(ok) / len(d),
                 sum(ok) / max(1, len(ok)),
                 sum(e["segundos_calculo"] for e in es) / len(es)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--procesos", type=int, default=6)
    ap.add_argument("--casos", type=int, default=CASOS,
                    help="escenarios por tamaño")
    ap.add_argument("--tamanos", type=int, nargs="+", default=list(TAMANOS))
    ap.add_argument("--resumen", action="store_true")
    args = ap.parse_args()
    if args.resumen:
        resumen()
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    asegurar(GRANDES)
    # Un caso de cada tamaño antes de pasar al siguiente: si se corta, quedan
    # todos los tamaños representados.
    pend = [(n, k, CALIDAD) for k in range(args.casos) for n in args.tamanos
            if not os.path.isfile(_ruta(n, k))]
    print("[grandes] %d escenarios pendientes" % len(pend), flush=True)
    with ProcessPoolExecutor(args.procesos, initializer=_iniciar,
                             initargs=(CALIDAD,)) as ex:
        fut = [ex.submit(_resolver, t) for t in pend]
        for i, f in enumerate(as_completed(fut), 1):
            n, k, ok, s = f.result()
            print("[grandes] %d/%d · %d vehículos, caso %d: %d con ruta · %.0f s"
                  % (i, len(pend), n, k, ok, s), flush=True)


if __name__ == "__main__":
    main()
