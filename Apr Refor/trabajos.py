#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Los trabajos largos (entrenar, buscar, calcular rutas) que la interfaz empieza y
pausa con un botón.

No dependen de la ventana: siguen aunque se cierre, y tras un apagón basta con
volver a pulsar «Empezar». Se reconocen por su línea de comandos, así que lo que
se ve es cierto los haya lanzado quien los haya lanzado.
"""

import csv
import glob
import json
import os
import sqlite3
import subprocess
import time

import psutil

import base
from base import HORAS_VEH, PARTIDAS, SEMILLAS
from grandes import CASOS as GRANDES_CASOS, TAMANOS as GRANDES_TAMANOS

AQUI = os.path.dirname(os.path.abspath(__file__))
NUBE = os.path.join(base.PROYECTO, "Apr Superv nube")
PY = os.path.join(base.PROYECTO, ".venv", "Scripts", "python.exe")
REGISTROS = os.path.join(base.DATOS, "registros")
OCULTO = subprocess.CREATE_NO_WINDOW
PRUEBAS = 60                  # de Optuna
REFERENCIA_CASOS = 100        # los de referencia.py


# --------------------------------------------------------------------------- #
# Avance de cada trabajo, leído de lo que va dejando en disco
# --------------------------------------------------------------------------- #
def _filas(ruta):
    try:
        with open(ruta, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def avance_fase12():
    n = sum(len(_filas(f)) for f in glob.glob(os.path.join(
        NUBE, "datos", "modelos", "fase12", "fase10_t*.csv")))
    return "%d de 21" % n


def avance_experimento():
    hecho = 0.0
    for s in SEMILLAS:
        for p in PARTIDAS:
            f = _filas(os.path.join(base.MODELOS, "%s_s%d" % (p, s),
                                    "progreso.csv"))
            if f:
                hecho += min(1.0, float(f[-1]["horas_veh"]) / HORAS_VEH)
    return "%.0f %%" % (100.0 * hecho / (len(SEMILLAS) * len(PARTIDAS)))


def avance_optuna():
    ruta = os.path.join(base.DATOS, "busqueda.db")
    n = 0
    if os.path.isfile(ruta):
        try:
            c = sqlite3.connect("file:%s?mode=ro" % ruta.replace("\\", "/"),
                                uri=True, timeout=1)
            n = c.execute("SELECT COUNT(*) FROM trials WHERE state IN "
                          "('COMPLETE', 'PRUNED')").fetchone()[0]
            c.close()
        except sqlite3.Error:
            return "…"
    return "%d de %d" % (n, PRUEBAS)


def avance_grandes():
    """En vehículos: una flota grande puede tardar horas."""
    total = GRANDES_CASOS * sum(GRANDES_TAMANOS)
    hechos = sum(int(os.path.basename(f)[1:3])
                 for f in glob.glob(os.path.join(base.GRANDES, "n*.json")))
    for f in glob.glob(os.path.join(base.GRANDES, "parcial_*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                hechos += len(json.load(fh)["motivos"])
        except (OSError, ValueError, KeyError):
            pass
    return "%d de %d" % (hechos, total)


def avance_referencia():
    return "%d de %d" % (len(glob.glob(os.path.join(
        base.DATOS, "referencia", "e*.json"))), REFERENCIA_CASOS)


class Trabajo:
    def __init__(self, nombre, guion, argumentos, avance,
                 carpeta=AQUI, grafica=True, ps1=None):
        self.nombre, self.guion, self.avance = nombre, guion, avance
        self.argumentos = argumentos
        self.carpeta, self.grafica, self.ps1 = carpeta, grafica, ps1


TRABAJOS = [
    Trabajo("Supervisado (fase 12)", "dart_barrido.py", [],
            avance_fase12, NUBE,
            ps1="fase12_lanzar.ps1"),
    Trabajo("Refuerzo", "experimento.py", [], avance_experimento),
    Trabajo("Buscar mejores ajustes", "buscar_rl.py",
            ["--partida", "dart", "--pruebas", str(PRUEBAS)],
            avance_optuna),
    Trabajo("Rutas con muchos coches", "grandes.py",
            ["--procesos", "12"], avance_grandes, grafica=False),
    Trabajo("Hybrid A* en el examen", "referencia.py",
            ["--procesos", "12"], avance_referencia, grafica=False),
]


def procesos():
    """{guion: [procesos]} de los trabajos en marcha."""
    vivos = {t.guion: [] for t in TRABAJOS}
    for p in psutil.process_iter(["name"]):
        if not (p.info["name"] or "").lower().startswith("python"):
            continue
        try:
            cmd = p.cmdline()
        except psutil.Error:
            continue
        # Pedir los resultados también ejecuta el guion, pero no es el trabajo.
        if "--resumen" in cmd:
            continue
        for a in cmd[1:]:
            if os.path.basename(a) in vivos:
                vivos[os.path.basename(a)].append(p)
                break
    return vivos


def lanzar(t):
    if t.ps1:
        subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy",
                          "Bypass", "-File", os.path.join(t.carpeta, t.ps1)],
                         cwd=t.carpeta, creationflags=OCULTO)
        return
    base.asegurar(REGISTROS)
    nombre = os.path.join(REGISTROS, "%s_%s" % (
        os.path.splitext(t.guion)[0], time.strftime("%m%d_%H%M%S")))
    prioridad = 0 if t.grafica else subprocess.BELOW_NORMAL_PRIORITY_CLASS
    with open(nombre + ".txt", "wb") as sal, \
            open(nombre + "_err.txt", "wb") as err:
        subprocess.Popen([PY, "-u", t.guion] + t.argumentos, cwd=t.carpeta,
                         stdin=subprocess.DEVNULL, stdout=sal, stderr=err,
                         env=dict(os.environ, PYTHONUTF8="1"),
                         creationflags=OCULTO | prioridad)


def pausar(t):
    """Para los procesos de un trabajo y los que hayan creado ellos."""
    ps, todos = procesos()[t.guion], {}
    if t.ps1:
        # El lanzador arranca los procesos poco a poco: que no siga haciéndolo.
        for p in psutil.process_iter(["name"]):
            try:
                if ((p.info["name"] or "").lower() == "powershell.exe"
                        and any(a.endswith(t.ps1) for a in p.cmdline())):
                    ps.append(p)
            except psutil.Error:
                pass
    for p in ps:
        try:
            for q in [p] + p.children(recursive=True):
                todos[q.pid] = q
        except psutil.Error:
            pass
    for q in todos.values():
        try:
            q.kill()
        except psutil.Error:
            pass
