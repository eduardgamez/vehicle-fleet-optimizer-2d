#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Condiciones iniciales para el simulador: sorteadas a miles o venidas de fuera.

`sortear` reproduce el sorteo de `generador.aleatorios_spec` (mismos rangos,
mismas holguras y separaciones), pero en tensores: practicar gasta decenas de
miles de escenarios y hacerlos de uno en uno llevaría más que conducirlos.
Diferencias a propósito: flotas de 1 a 20, grupos con distinto reparto individual/social y uno
de cada diez vehículos con el ángulo de llegada libre.

`de_flotas` convierte flotas de `nucleo.Vehiculo` —los escenarios guardados o lo
que se escribe en la interfaz— al mismo formato.
"""

import math

import torch

import base  # noqa: F401
from simulador import MODO_FIJO, MODOS, preferencias

CLAVES = ("x", "y", "th", "v", "largo", "ancho", "v_max", "a_max", "giro_max",
          "meta_x", "meta_y", "meta_th")


def paradas(*forma, media=10.0, desv=6.0, gen=None, device="cpu",
            dtype=torch.float32):
    """Segundos que se queda parado cada vehículo al llegar, mientras se bajan
    los pasajeros. Log-normal: muchas paradas cortas y algunas muy largas."""
    s2 = math.log(1.0 + (desv / media) ** 2)
    z = torch.randn(*forma, generator=gen, device=device, dtype=dtype)
    return torch.exp(math.log(media) - s2 / 2 + math.sqrt(s2) * z).clamp(2, 40)


def _primero(vale):
    """Índice del primer candidato válido de cada fila y si hay alguno."""
    return vale.int().argmax(1), vale.any(1)


def sortear(mapa, P, n_max=20, n_min=1, gen=None, candidatos=32, libre=0.1,
            a_mano=0.7):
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
    c["modo"] = torch.full((P,), MODO_FIJO, device=d)
    # Los absolutos son los de número más bajo y el último grupo nunca lo es. En
    # la mayoría de las flotas el reparto individual/social es sorteado, para que
    # la red sepa conducir con cualquiera; en el resto, el predeterminado.
    ng = c["grupo"].amax(1, keepdim=True)
    n_abs = (U(0, 1, P, 1) * U(0, 1, P, 1) * ng).long()
    c["absoluto"] = c["grupo"] <= n_abs
    alfa = torch.gather(U(0, 1, P, n_max), 1, c["grupo"] - 1)
    alfa = torch.where(U(0, 1, P, 1) < a_mano, alfa,
                       torch.full_like(alfa, float("nan")))
    c["clave"] = c["grupo"]
    c["parada"] = paradas(P, n_max, gen=gen, device=d, dtype=f)
    c["hay"] = hay
    c["alfa"] = preferencias(c["clave"], c["absoluto"], hay, alfa)
    return c


def de_flotas(flotas, opts, mapa, absolutos=(), alfas=None):
    """Lo mismo a partir de listas de Vehiculo.

    'opts' trae un modo de Hybrid A* por flota y aquí se traduce a grupos:
    global es un solo grupo; secuencial y prioridades, los del escenario, sin
    mirar la prioridad dentro de cada uno. None son también los del escenario, y
    entonces 'absolutos' son los números de esos grupos y 'alfas' = {grupo: parte
    individual} cambia a mano el reparto."""
    d, f = mapa.device, mapa.dtype
    P, N = len(flotas), max(len(x) for x in flotas)
    c = {k: torch.zeros(P, N, dtype=f) for k in CLAVES}
    for k, relleno in (("largo", 1.0), ("ancho", 0.5), ("v_max", 1.0),
                       ("a_max", 1.0), ("giro_max", 0.5)):
        c[k] += relleno                       # valores inocuos en las vacías
    for k in ("grupo", "prioridad"):
        c[k] = torch.ones(P, N, dtype=torch.long)
    c["absoluto"] = torch.zeros(P, N, dtype=torch.bool)
    c["alfa"] = torch.full((P, N), float("nan"))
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
            if opts[p] is None:
                c["absoluto"][p, i] = v.grupo in absolutos
                c["alfa"][p, i] = (alfas or {}).get(v.grupo, float("nan"))
    c["modo"] = torch.tensor([MODO_FIJO if o is None else MODOS.index(o)
                              for o in opts])
    un_grupo = torch.tensor([o == "global" for o in opts])[:, None]
    c["clave"] = torch.where(un_grupo, 0, c["grupo"])
    # Siempre las mismas: el examen no puede depender de la suerte.
    c["parada"] = paradas(P, N, gen=torch.Generator().manual_seed(0), dtype=f)
    c = {k: v.to(d) for k, v in c.items()}
    c["alfa"] = preferencias(c["clave"], c["absoluto"], c["hay"], c["alfa"])
    return c
