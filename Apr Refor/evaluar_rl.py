#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Examen de una red: la nota de siempre más lo que ahora importa.

Conduce los escenarios guardados con el criterio del supervisado (chocar no
detiene al vehículo, se cuentan los segundos tocando) y da su misma nota, para
que ambas partes del trabajo sean comparables. Además:

  · limpios    — llegan sin haber tocado nada, que es el objetivo real;
  · t. llegada — segundos hasta la meta de los que llegan limpios.

Si están las rutas de referencia (ver referencia.py), compara también con Hybrid A*
grupo a grupo. Con --grandes examina además las flotas de 10 a 30 vehículos resueltas con Hybrid A*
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
             absolutos=(), alfas=None, ejecuta=None, cada_choque=2,
             moverse=None):
    """Conduce todas las flotas a la vez. Deja en cada Vehiculo su resultado
    (como `vectorizado.rollout`) y devuelve el simulador. Con moverse=False nadie
    se aparta después de llegar, que es como planifica Hybrid A*."""
    sim = Simulador(mapa, casos.de_flotas(
        flotas, opts, mapa, absolutos, alfas),
                    len(flotas), actor.vista, entrenando=False,
                    cada_choque=cada_choque, moverse=moverse)
    todas = torch.arange(len(flotas), device=mapa.device)
    sim.reiniciar(todas, todas)
    k = min(ejecuta or actor.ejecuta, actor.ejecuta)
    plan = torch.zeros(sim.E, sim.N, actor.ejecuta, 2, device=mapa.device)
    camino = [sim.est[..., :3].cpu()]
    for t in range(int(round(t_max / DT))):
        if t % k == 0:
            if not sim.circula.any():
                break
            act = sim.conduce
            plan.zero_()
            plan[act] = actor.planes(sim.ver()[act])
        sim.paso(plan[:, :, t % k])
        if guardar:
            camino.append(sim.est[..., :3].cpu())
    if not guardar:
        camino.append(sim.est[..., :3].cpu())
    lleg, cho = sim.llegado.cpu(), sim.chocado.cpu()
    seg, tll = sim.pasos_choque.cpu() * cada_choque * DT, sim.t_llegada.cpu()
    pose = sim.pose_llegada.cpu().tolist()
    camino = torch.stack(camino).tolist() if guardar else [
        camino[0].tolist(), camino[-1].tolist()]
    for e, flota in enumerate(flotas):
        for i, v in enumerate(flota):
            v.traj = [tuple(p[e][i]) for p in camino]
            v.pose_nota = tuple(pose[e][i]) if lleg[e, i] else v.traj[-1]
            if guardar and lleg[e, i] and not sim.moverse:    # se queda quieto
                v.traj = v.traj[:int(round(float(tll[e, i]) / DT)) + 1]
            v.dt_plan = DT
            v.mision_ok, v.choque = bool(lleg[e, i]), bool(cho[e, i])
            v.seg_choque, v.t_llegada = float(seg[e, i]), float(tll[e, i])
    return sim


def puntuar(v):
    """La nota del supervisado, con la pose que tenía al llegar: lo que se mueva
    después no la cambia, salvo que choque."""
    traj, v.traj = v.traj, [v.pose_nota]
    try:
        return _puntuar_vehiculo(v)
    finally:
        v.traj = traj


def medir(actor, flotas, opts, mapa, t_max=pol.T_MAX, moverse=None):
    conducir(actor, flotas, opts, mapa, t_max, moverse=moverse)
    vs = [v for f in flotas for v in f]
    n = len(vs)
    limpios = [v for v in vs if v.mision_ok and not v.choque]
    return {"nota": sum(puntuar(v) for v in vs) / n,
            "llegan": 100.0 * sum(v.mision_ok for v in vs) / n,
            "chocan": 100.0 * sum(v.choque for v in vs) / n,
            "limpios": 100.0 * len(limpios) / n,
            "t_llegada": (sum(v.t_llegada for v in limpios) / len(limpios)
                          if limpios else float("nan"))}


def texto(m):
    return ("nota %.4f · llegan %.1f %% · chocan %.1f %% · limpios %.1f %% · "
            "%.1f s" % (m["nota"], m["llegan"], m["chocan"], m["limpios"],
                        m["t_llegada"]))


def comparar_grupos(actor, mapa):
    """Red contra Hybrid A* en los mismos escenarios, por puesto del grupo (el 1
    es el más preferente). Sin apartarse tras llegar, como Hybrid A*. Los tiempos
    son la media de los vehículos que resuelven ambos."""
    import referencia
    es = referencia.cargar()
    if not es:
        return
    flotas, opts = esc.flotas(es)
    conducir(actor, flotas, opts, mapa, moverse=False)
    filas = {}
    for flota, e in zip(flotas, es):
        puestos = sorted({v.grupo for v in flota})
        for v, d in zip(flota, e["duracion"]):
            t = v.t_llegada if v.mision_ok and not v.choque else None
            for k in ("grupo %d" % (1 + puestos.index(v.grupo)), "flota"):
                filas.setdefault(k, []).append((t, d))
    print("  por grupos (%d escenarios)\n    %-8s %5s  %17s  %17s" % (
        len(es), "", "", "llegan sin chocar", "tiempo medio (s)"))
    print("    %-8s %5s  %8s %8s  %8s %8s" % (
        "", "veh.", "red", "Hybrid", "red", "Hybrid"))
    for k in sorted(filas, key=lambda k: (k == "flota", k)):
        ps = filas[k]
        ambos = [p for p in ps if None not in p]
        m = [sum(p[j] for p in ambos) / len(ambos) if ambos else float("nan")
             for j in (0, 1)]
        print("    %-8s %5d  %6.1f %% %6.1f %%  %8.1f %8.1f" % (
            k, len(ps), *(100.0 * sum(p[j] is not None for p in ps) / len(ps)
                          for j in (0, 1)), *m), flush=True)


def comparar_grandes(actor, mapa):
    """Por tamaño de flota: la red contra Hybrid A* en los mismos escenarios."""
    import grandes
    grupos = {}
    for e in grandes.cargar():
        grupos.setdefault(len(e["especs"]), []).append(e)
    for n, es in sorted(grupos.items()):
        flotas, opts = esc.flotas(es)
        m = medir(actor, flotas, opts, mapa, moverse=False)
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
        if actor.vista.moverse:
            print("  sin apartarse tras llegar · " + texto(
                medir(actor, flotas, opts, mapa, moverse=False)), flush=True)
        comparar_grupos(actor, mapa)
        if args.grandes:
            comparar_grandes(actor, mapa)


if __name__ == "__main__":
    main()
