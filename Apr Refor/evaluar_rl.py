#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Examen de una red: la nota de siempre más lo que ahora importa.

Conduce los escenarios guardados con el criterio del supervisado (chocar no
detiene al vehículo, se cuentan los segundos tocando) y da su misma nota, para
que ambas partes del trabajo sean comparables. Además:

  · limpios    — llegan sin haber tocado nada, que es el objetivo real;
  · t. llegada — segundos hasta la meta de los que llegan limpios.

Con --grandes examina además las flotas de 10 a 30 vehículos resueltas con Hybrid A*
(ver grandes.py) y compara los tiempos vehículo a vehículo.

Uso:
    python evaluar_rl.py modelo.pt [otro.pt …]
    python evaluar_rl.py modelo.pt --grandes
"""

import argparse
import os

import torch

import base  # noqa: F401
import casos
import escenarios as esc
import politica as pol
from entrenar import _puntuar_vehiculo
from mapa import Mapa
from nucleo import DT
from simulador import Simulador


def conducir(actor, flotas, opts, mapa, t_max=pol.T_MAX, guardar=False,
             tipos=None, individual=True, ejecuta=None, cada_choque=2):
    """Conduce todas las flotas a la vez. Deja en cada Vehiculo su resultado
    (como `vectorizado.rollout`) y devuelve el simulador."""
    sim = Simulador(mapa, casos.de_flotas(flotas, opts, mapa, tipos, individual),
                    len(flotas), actor.vista, entrenando=False,
                    cada_choque=cada_choque)
    todas = torch.arange(len(flotas), device=mapa.device)
    sim.reiniciar(todas, todas)
    k = min(ejecuta or actor.ejecuta, actor.ejecuta)
    plan = torch.zeros(sim.E, sim.N, actor.ejecuta, 2, device=mapa.device)
    camino = [sim.est[..., :3].cpu()]
    for t in range(int(round(t_max / DT))):
        if t % k == 0:
            act = sim.conduce
            if not act.any():
                break
            plan[act] = actor.planes(sim.ver()[act])
        sim.paso(plan[:, :, t % k])
        if guardar:
            camino.append(sim.est[..., :3].cpu())
    if not guardar:
        camino.append(sim.est[..., :3].cpu())
    lleg, cho = sim.llegado.cpu(), sim.chocado.cpu()
    seg, tll = sim.pasos_choque.cpu() * cada_choque * DT, sim.t_llegada.cpu()
    camino = torch.stack(camino).tolist() if guardar else [
        camino[0].tolist(), camino[-1].tolist()]
    for e, flota in enumerate(flotas):
        for i, v in enumerate(flota):
            v.traj = [tuple(p[e][i]) for p in camino]
            if guardar and lleg[e, i]:            # al llegar se queda quieto
                v.traj = v.traj[:int(round(float(tll[e, i]) / DT)) + 1]
            v.dt_plan = DT
            v.mision_ok, v.choque = bool(lleg[e, i]), bool(cho[e, i])
            v.seg_choque, v.t_llegada = float(seg[e, i]), float(tll[e, i])
    return sim


def medir(actor, flotas, opts, mapa, t_max=pol.T_MAX):
    conducir(actor, flotas, opts, mapa, t_max)
    vs = [v for f in flotas for v in f]
    n = len(vs)
    limpios = [v for v in vs if v.mision_ok and not v.choque]
    return {"nota": sum(_puntuar_vehiculo(v) for v in vs) / n,
            "llegan": 100.0 * sum(v.mision_ok for v in vs) / n,
            "chocan": 100.0 * sum(v.choque for v in vs) / n,
            "limpios": 100.0 * len(limpios) / n,
            "t_llegada": (sum(v.t_llegada for v in limpios) / len(limpios)
                          if limpios else float("nan"))}


def texto(m):
    return ("nota %.4f · llegan %.1f %% · chocan %.1f %% · limpios %.1f %% · "
            "%.1f s" % (m["nota"], m["llegan"], m["chocan"], m["limpios"],
                        m["t_llegada"]))


def comparar_grandes(actor, mapa):
    """Por tamaño de flota: la red contra Hybrid A* en los mismos escenarios."""
    import grandes
    grupos = {}
    for e in grandes.cargar():
        grupos.setdefault(len(e["especs"]), []).append(e)
    for n, es in sorted(grupos.items()):
        flotas, opts = esc.flotas(es)
        m = medir(actor, flotas, opts, mapa)
        pares = [(v.t_llegada, d) for f, e in zip(flotas, es)
                 for v, d in zip(f, e["duracion"])
                 if d is not None and v.mision_ok and not v.choque]
        ruta = [d is not None for e in es for d in e["duracion"]]
        print("  %2d veh. (%d flotas) · %s\n       Hybrid A*: %.1f %% con ruta, "
              "%.0f s de cálculo por flota%s"
              % (n, len(es), texto(m), 100.0 * sum(ruta) / len(ruta),
                 sum(e["segundos_calculo"] for e in es) / len(es),
                 " · en los %d que ambos resuelven: red %.1f s, Hybrid A* %.1f s"
                 % (len(pares), sum(a for a, _ in pares) / len(pares),
                    sum(b for _, b in pares) / len(pares)) if pares else ""))


def main():
    import red
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("modelos", nargs="+")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--grandes", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    mapa = Mapa(args.device)
    flotas, opts = esc.flotas(esc.cargar("seleccion"), limite=args.n)
    for ruta in args.modelos:
        actor = red.cargar(ruta, args.device)
        print(os.path.basename(ruta))
        print("  escenarios de selección · "
              + texto(medir(actor, flotas, opts, mapa)), flush=True)
        if args.grandes:
            comparar_grandes(actor, mapa)


if __name__ == "__main__":
    main()
