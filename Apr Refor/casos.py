#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Condiciones iniciales para el simulador: sorteadas a miles o venidas de fuera.

`sortear` reproduce el sorteo de `generador.aleatorios_spec` (mismos rangos,
mismas holguras y separaciones), pero en tensores: practicar gasta decenas de
miles de escenarios y hacerlos de uno en uno llevaría más que conducirlos.
Diferencias a propósito: flotas de 1 a 20, los cuatro modos de preferencia y uno
de cada diez vehículos con el ángulo de llegada libre.

`de_flotas` convierte flotas de `nucleo.Vehiculo` —los escenarios guardados o lo
que se escribe en la interfaz— al mismo formato.
"""

import math

import torch

import base  # noqa: F401
from simulador import (ABSOLUTO, COMUN, MODOS, PREFERENTE, SIN_NIVEL,
                       preferencias)

CLAVES = ("x", "y", "th", "v", "largo", "ancho", "v_max", "a_max", "giro_max",
          "meta_x", "meta_y", "meta_th")


def _primero(vale):
    """Índice del primer candidato válido de cada fila y si hay alguno."""
    return vale.int().argmax(1), vale.any(1)


def sortear(mapa, P, n_max=20, n_min=1, gen=None, candidatos=32, peso_pref=3.0,
            libre=0.1, modos=(0.25, 0.25, 0.25, 0.25)):
    """P escenarios de n_min a n_max vehículos como diccionario de tensores."""
    d, f = mapa.device, mapa.dtype
    W, H = mapa.mundo

    def U(a, b, *forma):
        return a + (b - a) * torch.rand(*forma, generator=gen, device=d, dtype=f)
    n = torch.randint(n_min, n_max + 1, (P,), generator=gen, device=d)
    c = {k: torch.zeros(P, n_max, device=d, dtype=f) for k in CLAVES}
    hay = torch.arange(n_max, device=d)[None] < n[:, None]
    c["largo"] = U(0.7, 1.2, P, n_max)
    c["ancho"] = c["largo"] * U(0.50, 0.62, P, n_max)
    c["v_max"] = U(1.8, 3.0, P, n_max)
    c["a_max"] = U(0.6, 1.0, P, n_max)
    c["giro_max"] = torch.deg2rad(U(28.0, 40.0, P, n_max))

    K = candidatos
    for i in range(n_max):
        L, A = c["largo"][:, i], c["ancho"][:, i]
        Lk, Ak = L[:, None].expand(P, K), A[:, None].expand(P, K)
        for cx, cy, cth in (("x", "y", "th"), ("meta_x", "meta_y", None)):
            x = Lk + (W - 2 * Lk) * U(0, 1, P, K)
            y = Lk + (H - 2 * Lk) * U(0, 1, P, K)
            th = U(0, 2 * math.pi, P, K)
            vale = mapa.en_zona(x, y) & ~mapa.choca(
                x.reshape(-1), y.reshape(-1), th.reshape(-1),
                Lk.reshape(-1) + 0.6, Ak.reshape(-1) + 0.6).view(P, K)
            if i:
                sep = torch.hypot(x[:, :, None] - c[cx][:, None, :i],
                                  y[:, :, None] - c[cy][:, None, :i])
                vale &= ((sep >= 1.6 * L[:, None, None])
                         | ~hay[:, None, :i]).all(2)
            k, ok = _primero(vale)
            fila = torch.arange(P, device=d)
            c[cx][:, i], c[cy][:, i] = x[fila, k], y[fila, k]
            if cth:
                c[cth][:, i] = th[fila, k]
            # Sin sitio, la plaza queda vacía: una flota algo menor.
            hay[:, i] &= ok
        # Ángulo de llegada: el primero que cabe en la meta; si ninguno, libre.
        th = U(0, 2 * math.pi, P, K)
        mx = c["meta_x"][:, i, None].expand(P, K)
        my = c["meta_y"][:, i, None].expand(P, K)
        cabe = ~mapa.choca(mx.reshape(-1), my.reshape(-1), th.reshape(-1),
                           Lk.reshape(-1) + 0.5, Ak.reshape(-1) + 0.5).view(P, K)
        k, ok = _primero(cabe)
        ok &= U(0, 1, P) >= libre
        c["meta_th"][:, i] = torch.where(
            ok, th[torch.arange(P, device=d), k],
            torch.full((P,), float("nan"), device=d, dtype=f))

    # Preferencias: de un solo grupo a uno por vehículo, con repartos desiguales.
    def niveles(tope):
        t = torch.minimum(n, torch.full_like(n, tope))
        m = 1 + (U(0, 1, P) * t).long().clamp_max(t - 1)
        return 1 + (U(0, 1, P, n_max) ** 1.5 * m[:, None]).long()
    c["grupo"], c["prioridad"] = niveles(n_max), niveles(5)
    c["modo"] = torch.multinomial(torch.tensor(modos, device=d), P,
                                  replacement=True, generator=gen)
    # Tipo de cada grupo del modo «grupos». Los absolutos son los de número más
    # bajo; el último grupo siempre es común, para que haya quien se aparte.
    ng = c["grupo"].amax(1, keepdim=True)
    n_abs = (U(0, 1, P, 1) * U(0, 1, P, 1) * ng).long()
    n_pre = n_abs + (U(0, 1, P, 1) * (ng - n_abs)).long()
    c["tipo"] = torch.where(c["grupo"] <= n_abs, ABSOLUTO,
                            torch.where(c["grupo"] <= n_pre, PREFERENTE, COMUN))
    c["individual"] = U(0, 1, P) < 0.5
    c["hay"] = hay
    c["nivel"], c["peso"] = preferencias(
        c["modo"], c["grupo"], c["prioridad"], c["tipo"], c["individual"],
        peso_pref)
    # Las plazas vacías no deben mandar sobre nadie.
    c["nivel"] = torch.where(hay, c["nivel"], SIN_NIVEL)
    return c


def de_flotas(flotas, opts, mapa, tipos=None, individual=True, peso_pref=3.0):
    """Lo mismo a partir de listas de Vehiculo. 'tipos' = {grupo: tipo} es la
    configuración del modo «grupos»."""
    d, f = mapa.device, mapa.dtype
    P, N = len(flotas), max(len(x) for x in flotas)
    c = {k: torch.zeros(P, N, dtype=f) for k in CLAVES}
    for k, relleno in (("largo", 1.0), ("ancho", 0.5), ("v_max", 1.0),
                       ("a_max", 1.0), ("giro_max", 0.5)):
        c[k] += relleno                       # valores inocuos en las vacías
    for k in ("grupo", "prioridad"):
        c[k] = torch.ones(P, N, dtype=torch.long)
    c["tipo"] = torch.zeros(P, N, dtype=torch.long)
    c["hay"] = torch.zeros(P, N, dtype=torch.bool)
    for p, flota in enumerate(flotas):
        for i, v in enumerate(flota):
            c["hay"][p, i] = True
            for k, val in zip(CLAVES, (
                    *v.inicio, v.v_inicial, v.length, v.width, v.v_max, v.a_max,
                    v.delta_max, *v.meta,
                    float("nan") if v.meta_th is None else v.meta_th)):
                c[k][p, i] = val
            c["grupo"][p, i], c["prioridad"][p, i] = v.grupo, v.prioridad
            c["tipo"][p, i] = (tipos or {}).get(v.grupo, COMUN)
    c["modo"] = torch.tensor([MODOS.index(o) for o in opts])
    c["individual"] = torch.full((P,), bool(individual))
    c = {k: v.to(d) for k, v in c.items()}
    c["nivel"], c["peso"] = preferencias(
        c["modo"], c["grupo"], c["prioridad"], c["tipo"], c["individual"],
        peso_pref)
    c["nivel"] = torch.where(c["hay"], c["nivel"], SIN_NIVEL)
    return c
