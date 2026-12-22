#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
El mapa, en tensores: choques contra los obstáculos, rayos y distancia por ruta.

  · CHOQUES: el mismo criterio exacto (SAT sobre rectángulos orientados) que
    `vectorizado.choques_con_mapa`, que a su vez es el del planificador.
  · RAYOS: la misma tabla de `rayos.py`, leída igual.
  · DISTANCIA POR RUTA: cuánto camino queda hasta la meta rodeando los
    obstáculos, y no en línea recta. Es la señal de «acercarse a la meta» de la
    recompensa: en línea recta, un vehículo detrás de un muro cobraría por
    empujar contra él. Se precalcula una vez entre todas las celdas del mapa
    (Dijkstra) y se guarda en disco.
"""

import hashlib
import heapq
import math
import os

import numpy as np
import torch
from numba import njit, prange

from base import DATOS, asegurar
import escenarios as esc
import rayos

CELDA_RUTA = 0.4        # m por celda de la tabla de distancias por ruta
HOLGURA_RUTA = 0.30     # m libres alrededor del centro para dar una celda por buena
COSTE_BLOQUEADA = 12.0  # atravesar una celda no buena: posible, pero carísimo


def esquinas(x, y, th, largo, ancho):
    """(..., 4, 2): mismo orden de esquinas que `vectorizado.esquinas`."""
    c, s = torch.cos(th), torch.sin(th)
    hl, hw = 0.5 * largo, 0.5 * ancho
    dx = torch.stack([hl * c - hw * s, hl * c + hw * s,
                      -hl * c + hw * s, -hl * c - hw * s], -1)
    dy = torch.stack([hl * s + hw * c, hl * s - hw * c,
                      -hl * s - hw * c, -hl * s + hw * c], -1)
    return torch.stack([x[..., None] + dx, y[..., None] + dy], -1)


def _ejes(c):
    d = torch.roll(c, -1, dims=-2) - c
    n = torch.stack([-d[..., 1], d[..., 0]], -1)
    ln = torch.linalg.vector_norm(n, dim=-1, keepdim=True)
    return torch.where(ln > 1e-12, n / ln.clamp_min(1e-12),
                       torch.zeros_like(n))


@njit(cache=True, parallel=True)
def _todas_las_distancias(coste, nx, ny, celda):
    """(C, C) con el camino más corto entre cada par de celdas (8 vecinos)."""
    C = nx * ny
    out = np.full((C, C), np.inf, dtype=np.float32)
    for k in prange(C):
        o = np.int64(k)              # prange da enteros sin signo
        dist = np.full(C, np.inf)
        dist[o] = 0.0
        cola = [(0.0, o)]
        while cola:
            d, u = heapq.heappop(cola)
            if d > dist[u]:
                continue
            ux, uy = u % nx, u // nx
            for ddx in range(-1, 2):
                for ddy in range(-1, 2):
                    if ddx == 0 and ddy == 0:
                        continue
                    vx, vy = ux + ddx, uy + ddy
                    if vx < 0 or vy < 0 or vx >= nx or vy >= ny:
                        continue
                    v = vy * nx + vx
                    largo = celda * (1.4142135623730951 if ddx and ddy else 1.0)
                    nd = d + largo * 0.5 * (coste[u] + coste[v])
                    if nd < dist[v]:
                        dist[v] = nd
                        heapq.heappush(cola, (nd, v))
        out[o] = dist.astype(np.float32)
    return out


def _tabla_ruta(oc, obb, mundo):
    """(distancias (C, C) en m, celda buena (C,), nx, ny), de disco o recién
    calculada."""
    nx = int(math.ceil(mundo[0] / CELDA_RUTA))
    ny = int(math.ceil(mundo[1] / CELDA_RUTA))
    h = hashlib.sha1(np.ascontiguousarray(oc).tobytes())
    h.update(repr((mundo, CELDA_RUTA, HOLGURA_RUTA, COSTE_BLOQUEADA)).encode())
    firma = h.hexdigest()
    ruta = os.path.join(DATOS, "tabla_ruta.npz")
    if os.path.exists(ruta):
        d = np.load(ruta)
        if str(d["firma"]) == firma:
            return d["dist"], d["buena"], nx, ny
    from nucleo import Entorno, cargar_mapa_en
    from base import MAPA_ENTRENAMIENTO
    env = Entorno()
    cargar_mapa_en(env, MAPA_ENTRENAMIENTO)
    lado = 2.0 * HOLGURA_RUTA
    buena = np.array([env.libre((i + 0.5) * CELDA_RUTA, (j + 0.5) * CELDA_RUTA,
                                0.0, lado, lado)
                      for j in range(ny) for i in range(nx)])
    # Solo cuenta la zona conectada mayor: un hueco cerrado no tiene salida.
    zona = np.full(nx * ny, -1)
    for o in np.flatnonzero(buena):
        if zona[o] >= 0:
            continue
        zona[o] = o
        pila = [o]
        while pila:
            u = pila.pop()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                vx, vy = u % nx + dx, u // nx + dy
                v = vy * nx + vx
                if (0 <= vx < nx and 0 <= vy < ny and buena[v]
                        and zona[v] < 0):
                    zona[v] = o
                    pila.append(v)
    val, n = np.unique(zona[zona >= 0], return_counts=True)
    buena = zona == val[n.argmax()]
    print("[mapa] calculando las distancias por ruta (una sola vez)…",
          flush=True)
    dist = _todas_las_distancias(np.where(buena, 1.0, COSTE_BLOQUEADA), nx, ny,
                                 CELDA_RUTA)
    asegurar(DATOS)
    np.savez(ruta, dist=dist, buena=buena, firma=firma)
    return dist, buena, nx, ny


class Mapa:
    def __init__(self, device="cpu", dtype=torch.float32):
        (oc, obb), mundo = esc.obstaculos()
        self.device, self.dtype, self.mundo = torch.device(device), dtype, mundo
        def T(a):
            return torch.as_tensor(np.asarray(a), device=device, dtype=dtype)
        self.oc, self.obb = T(oc), T(obb)
        self.oax = _ejes(self.oc)                           # (K, 4, 2)
        p = torch.einsum("kij,klj->kil", self.oax, self.oc)
        self.omin, self.omax = p.amin(-1), p.amax(-1)
        self.rayos = torch.as_tensor(rayos.tabla(oc, mundo, verbose=False),
                                     device=device)
        dist, buena, self.nx, self.ny = _tabla_ruta(oc, obb, mundo)
        self.ruta = torch.as_tensor(dist, device=device)
        self.buena = torch.as_tensor(buena, device=device)

    # ---------------------------------------------------------------- choques
    def choca(self, x, y, th, largo, ancho):
        """(M,) booleano: qué rectángulos tocan un obstáculo o se salen."""
        c = esquinas(x, y, th, largo, ancho)
        W, H = self.mundo
        toca = ((c[..., 0] < 0) | (c[..., 0] > W) | (c[..., 1] < 0)
                | (c[..., 1] > H)).any(-1)
        radio = 0.5 * torch.hypot(largo, ancho)
        dx = self.obb[None, :, 0] - x[:, None]
        dy = self.obb[None, :, 1] - y[:, None]
        cerca = (dx * dx + dy * dy) <= (radio[:, None]
                                        + self.obb[None, :, 2]) ** 2
        fi, fk = torch.nonzero(cerca, as_tuple=True)
        if len(fi):
            cA = c[fi]
            # Ejes del vehículo: dos bastan, los lados opuestos son paralelos.
            u = torch.stack([torch.cos(th[fi]), torch.sin(th[fi])], -1)
            v = torch.stack([-u[:, 1], u[:, 0]], -1)
            ej = torch.stack([u, v], 1)                     # (n, 2, 2)
            pa = torch.einsum("nij,nkj->nik", ej, cA)
            pb = torch.einsum("nij,nkj->nik", ej, self.oc[fk])
            separa = ((pa.amax(-1) < pb.amin(-1))
                      | (pb.amax(-1) < pa.amin(-1))).any(-1)
            qa = torch.einsum("nij,nkj->nik", self.oax[fk], cA)
            separa |= ((qa.amax(-1) < self.omin[fk])
                       | (self.omax[fk] < qa.amin(-1))).any(-1)
            toca = toca.index_put((fi,), ~separa, accumulate=True)
        return toca

    # ------------------------------------------------------------------ rayos
    def leer_rayos(self, x, y, th, n):
        ny, nx, na = self.rayos.shape
        ix = (x / rayos.CELDA).long().clamp(0, nx - 1)
        iy = (y / rayos.CELDA).long().clamp(0, ny - 1)
        k = torch.arange(n, device=x.device, dtype=x.dtype)
        ang = th[..., None] + (2.0 * math.pi) * k / n
        ia = torch.remainder(torch.round(ang * na / (2.0 * math.pi)).long(), na)
        return self.rayos[iy[..., None], ix[..., None], ia] / rayos.D_MAX

    # ----------------------------------------------------- distancia por ruta
    def celda(self, x, y):
        ix = (x / CELDA_RUTA).long().clamp(0, self.nx - 1)
        iy = (y / CELDA_RUTA).long().clamp(0, self.ny - 1)
        return iy * self.nx + ix

    def en_zona(self, x, y):
        return self.buena[self.celda(x, y)]

    def dist_ruta(self, x, y, gx, gy):
        """Metros de camino hasta la meta. Se mira desde las cuatro celdas de
        alrededor y se toma la mejor, para que varíe de forma continua y no a
        saltos de celda; cerca de la meta manda la línea recta."""
        recta = torch.hypot(gx - x, gy - y)
        cg = self.celda(gx, gy)
        cgx = (cg % self.nx + 0.5) * CELDA_RUTA
        cgy = (cg // self.nx + 0.5) * CELDA_RUTA
        cola = torch.hypot(gx - cgx, gy - cgy)
        fx = torch.floor(x / CELDA_RUTA - 0.5)
        fy = torch.floor(y / CELDA_RUTA - 0.5)
        mejor = torch.full_like(x, float("inf"))
        for ddx in (0, 1):
            for ddy in (0, 1):
                ix = (fx + ddx).clamp(0, self.nx - 1)
                iy = (fy + ddy).clamp(0, self.ny - 1)
                tramo = torch.hypot((ix + 0.5) * CELDA_RUTA - x,
                                    (iy + 0.5) * CELDA_RUTA - y)
                c = iy.long() * self.nx + ix.long()
                mejor = torch.minimum(mejor, tramo + self.ruta[c, cg])
        return torch.where(recta < 1.0, recta,
                           torch.maximum(recta, mejor + cola))
