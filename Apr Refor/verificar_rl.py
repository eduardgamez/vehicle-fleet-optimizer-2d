#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
¿El simulador en tensores hace EXACTAMENTE lo mismo que el que ya se usaba?

  1. Entradas de la red: las columnas del supervisado, iguales a las de
     `vectorizado.entradas_instante` en varios instantes de la conducción.
  2. Conducción completa con una red real: mismas poses finales, llegadas,
     choques y tiempo en contacto que `vectorizado.rollout`.
  3. Sorteo: los escenarios generados en tensores caben de verdad en el mapa
     según `nucleo.Entorno.libre`, y respetan las separaciones.
  4. Preferencias y recompensa, en casos de resultado conocido.
  5. La red de refuerzo recién creada conduce igual que la supervisada de la que
     sale, también cuando se le dan más cosas que ver.

Uso:   python verificar_rl.py [--modelo <red.pt>] [--n 60]
"""

import argparse
import math
import os
import sys

import numpy as np
import torch

import base
import casos
import escenarios as esc
import politica as pol
import red
import vectorizado as vec
from entrenar_rl import modelo_supervisado
from mapa import Mapa
from simulador import (ABSOLUTO, PREFERENTE, Premios, Simulador, Vista,
                       importancias, preferencias)

FALLOS = []


def comprobar(nombre, dif, tope):
    ok = dif <= tope
    print("  [%s] %s: %.3g (tope %.3g)" % ("ok " if ok else "MAL", nombre, dif,
                                           tope), flush=True)
    if not ok:
        FALLOS.append(nombre)


def cargar_cpu(ruta):
    """Politica en la CPU (la gráfica puede estar entrenando)."""
    antes = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        return pol.Politica.cargar(ruta)
    finally:
        torch.cuda.is_available = antes


def comparar_conduccion(ruta, n):
    politica = cargar_cpu(ruta)
    vista = Vista(pol.N_VECINOS, pol.HORIZONTE_VECINO, pol.H_PASADO,
                  pol.N_RAYOS, preferencias=False)
    flotas, opts = esc.flotas(esc.cargar("seleccion"), limite=n)
    obst, mundo = esc.obstaculos()
    mapa = Mapa("cpu", torch.float64)
    sim = Simulador(mapa, casos.de_flotas(flotas, opts, mapa), len(flotas),
                    vista, entrenando=False, cada_choque=2)
    todas = torch.arange(len(flotas))
    sim.reiniciar(todas, todas)

    # Se conducen a la vez: la red decide con las entradas del simulador nuevo y
    # se guardan para enfrentarlas a las que construye el antiguo.
    vistas = []
    original = vec.entradas_instante

    def espia(*a, **k):
        obs, tc = original(*a, **k)
        vistas.append(obs.copy())
        return obs, tc
    vec.entradas_instante = espia
    try:
        vec.rollout(flotas, politica, opts=opts, obstaculos=obst, mundo=mundo)
    finally:
        vec.entradas_instante = original

    hay = sim.hay
    peor = 0.0
    planes = torch.zeros(*hay.shape, pol.N_PRED, 2, dtype=torch.float64)
    for t in range(int(round(pol.T_MAX / pol.DT))):
        act = sim.conduce
        if not act.any():
            break
        if t % pol.N_PRED == 0:
            obs = sim.ver()
            ref = np.zeros((*hay.shape, obs.shape[-1]), dtype=np.float32)
            ref[hay.numpy()] = vistas[t // pol.N_PRED]
            # Solo cuentan los que siguen circulando.
            m = act.numpy()
            peor = max(peor, float(np.abs(obs.numpy()[m] - ref[m]).max()))
            planes[act] = torch.as_tensor(
                politica.predecir_lote(obs[act].numpy()), dtype=torch.float64)
        sim.paso(planes[:, :, t % pol.N_PRED])
    print("[1] entradas de la red (%d escenarios, %s)"
          % (len(flotas), os.path.basename(ruta)))
    comprobar("diferencia máxima en cualquier columna", peor, 1e-6)

    vehs = [v for f in flotas for v in f]
    est = sim.est[hay].numpy()
    fin = np.array([v.traj[-1] for v in vehs])
    print("[2] conducción completa de %d vehículos" % len(vehs))
    lleg = np.array([v.mision_ok for v in vehs])
    cho = np.array([v.choque for v in vehs])
    seg = np.array([v.seg_choque for v in vehs])
    comprobar("vehículos con distinta llegada",
              int((sim.llegado[hay].numpy() != lleg).sum()), 0)
    comprobar("vehículos con distinto choque",
              int((sim.chocado[hay].numpy() != cho).sum()), 0)
    comprobar("diferencia de tiempo en contacto (s)",
              float(np.abs(sim.pasos_choque[hay].numpy() * 0.2 - seg).max()),
              1e-6)
    dif = np.hypot(est[:, 0] - fin[:, 0], est[:, 1] - fin[:, 1])
    comprobar("distancia entre poses finales, peor (m)", float(dif.max()), 1e-6)


def comparar_sorteo(P=300):
    from nucleo import Entorno, cargar_mapa_en
    print("[3] sorteo de %d escenarios" % P)
    mapa = Mapa("cpu")
    gen = torch.Generator().manual_seed(1)
    c = casos.sortear(mapa, P, gen=gen)
    env = Entorno()
    cargar_mapa_en(env, base.MAPA_ENTRENAMIENTO)
    mal = cerca = 0
    for p in range(P):
        idx = torch.nonzero(c["hay"][p]).flatten().tolist()
        for i in idx:
            L, A = float(c["largo"][p, i]), float(c["ancho"][p, i])
            th = float(c["meta_th"][p, i])
            mal += not env.libre(float(c["x"][p, i]), float(c["y"][p, i]),
                                 float(c["th"][p, i]), L, A, margen=0.299)
            if math.isfinite(th):
                mal += not env.libre(float(c["meta_x"][p, i]),
                                     float(c["meta_y"][p, i]), th, L, A,
                                     margen=0.249)
            for j in idx:
                if j < i:
                    for a, b in (("x", "y"), ("meta_x", "meta_y")):
                        cerca += math.hypot(
                            float(c[a][p, i] - c[a][p, j]),
                            float(c[b][p, i] - c[b][p, j])) < 1.6 * L - 1e-4
    n = c["hay"].sum(1).float()
    comprobar("poses que no caben", mal, 0)
    comprobar("vehículos demasiado juntos", cerca, 0)
    print("      flotas de %d a %d vehículos, media %.1f"
          % (n.min(), n.max(), n.mean()))


def comprobar_preferencias():
    print("[4] preferencias y recompensa")
    # Ambulancia (grupo 1), policía (2), preferente (3) y dos comunes (4).
    grupo = torch.tensor([[1, 2, 3, 4, 4]])
    prio = torch.ones_like(grupo)
    tipo = torch.tensor([[ABSOLUTO, ABSOLUTO, PREFERENTE, 0, 0]])
    hay = torch.ones_like(grupo, dtype=torch.bool)
    nivel, peso = preferencias(torch.tensor([3]), grupo, prio, tipo)
    pr = Premios()
    A = importancias(hay, nivel, peso, pr)[0]
    comprobar("las filas suman 1", float((A.sum(1) - 1).abs().max()), 1e-6)
    comprobar("la ambulancia solo mira por ella", float(A[0, 1:].sum()), 0)
    comprobar("la policía ignora a los de abajo", float(A[1, 2:].sum()), 0)
    comprobar("a la policía sí le importa la ambulancia", float(A[1, 0] <= 0), 0)
    comprobar("al común le importa más el preferente que otro común",
              float(A[3, 2] <= A[3, 4]), 0)
    nivel, peso = preferencias(torch.tensor([1]), grupo, prio, tipo)
    A = importancias(hay, nivel, peso, pr)[0]
    comprobar("modo global: todos iguales", float((A - A.T).abs().max()), 1e-6)
    # Chocar siempre peor que esperar para siempre.
    espera = sum(pr.tiempo * pol.DT * pr.gamma ** (pol.DT * t)
                 for t in range(200000))
    comprobar("chocar sale mejor que esperar", float(pr.castigo <= espera), 0)

    # Un choque frontal y una llegada, provocados a mano.
    mapa = Mapa("cpu")
    c = casos.sortear(mapa, 1, n_max=2, n_min=2,
                      gen=torch.Generator().manual_seed(3))
    sim = Simulador(mapa, c, 1, Vista())
    cero = torch.zeros(1, dtype=torch.long)
    sim.reiniciar(cero, cero)
    sim.est[0, 1] = sim.est[0, 0]                       # uno encima del otro
    r = sim.paso(torch.zeros(1, 2, 2))
    comprobar("ambos reciben el castigo completo",
              float((r + pr.castigo).abs().max()), 1e-5)
    comprobar("quien choca desaparece", int(sim.presente.sum()), 0)
    sim.reiniciar(cero, cero)
    sim.est[0, 0, 0], sim.est[0, 0, 1] = c["meta_x"][0, 0], c["meta_y"][0, 0]
    sim.ruta = sim._dist_ruta()
    r = sim.paso(torch.zeros(1, 2, 2))
    comprobar("llegar premia", float(r[0, 0] <= pr.llegar), 0)
    comprobar("al llegar deja de conducir", int(sim.conduce[0, 0]), 0)


def comprobar_trasplante(ruta):
    print("[5] partir de la red supervisada")
    politica = cargar_cpu(ruta)
    mapa = Mapa("cpu")
    c = casos.sortear(mapa, 64, n_max=12, gen=torch.Generator().manual_seed(0))
    todas = torch.arange(64)
    suya = Vista(pol.N_VECINOS, pol.HORIZONTE_VECINO, pol.H_PASADO, pol.N_RAYOS,
                 preferencias=False)
    ref = None
    for nombre, vista in (("igual", suya), ("con más entradas", Vista(
            pol.N_VECINOS + 3, pol.HORIZONTE_VECINO, pol.H_PASADO + 2,
            pol.N_RAYOS, guia=True))):
        sim = Simulador(mapa, c, 64, vista)
        sim.reiniciar(todas, todas)
        gen = torch.Generator().manual_seed(0)
        for _ in range(5):
            sim.paso(torch.rand(64, 12, 2, generator=gen) * 2 - 1)
        obs = sim.ver()[sim.conduce]
        if ref is None:
            ref = torch.as_tensor(politica.predecir_lote(obs.numpy()))
        actor = red.desde_supervisada(ruta, vista).eval()
        comprobar("diferencia de controles, %s" % nombre,
                  float((actor.planes(obs) - ref).abs().max()), 1e-4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    torch.set_num_threads(6)
    comprobar_preferencias()
    comparar_sorteo()
    modelo = args.modelo or modelo_supervisado()
    comparar_conduccion(modelo, args.n)
    comprobar_trasplante(modelo)
    print("\nRESULTADO:", "todo equivalente" if not FALLOS
          else "FALLAN %s" % FALLOS)
    sys.exit(bool(FALLOS))


if __name__ == "__main__":
    main()
