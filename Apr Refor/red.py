#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Las dos redes del aprendizaje por refuerzo.

  · ACTOR: conduce. Es la misma arquitectura que la supervisada (`crear_red`),
    para poder partir de ella. Devuelve un plan de N_PRED pares (aceleración,
    giro) del que se ejecutan los primeros 'ejecuta' antes de volver a mirar. Al
    practicar se le suma ruido, que es lo que le permite descubrir maniobras.
  · CRÍTICO: solo existe durante el entrenamiento. Estima lo que se puede esperar
    de cada situación, para saber si una maniobra salió mejor o peor de lo normal.

Todos los vehículos usan el mismo actor, cada uno con lo que ve.
"""

import os
from dataclasses import asdict

import torch
import torch.nn as nn

import base  # noqa: F401
import politica as pol
from simulador import Vista


class Actor(nn.Module):
    def __init__(self, vista, arq, ejecuta=pol.N_PRED, ruido=0.2):
        super().__init__()
        self.vista, self.arq, self.ejecuta = vista, dict(arq), int(ejecuta)
        dim = len(vista.columnas())
        self.red = pol.crear_red(dim, arq["oculto"], pol.N_PRED, arq["n_capas"],
                                 arq.get("dropout", 0.0), arq["activacion"],
                                 arq["normalizacion"], arq.get("residual", False))
        self.register_buffer("media", torch.zeros(dim))
        self.register_buffer("escala", torch.ones(dim))
        self.log_ruido = nn.Parameter(torch.full(
            (2 * self.ejecuta,), float(torch.log(torch.tensor(ruido)))))

    def forward(self, obs):
        """(M, 2·ejecuta) con el control propuesto, sin ruido."""
        return self.red((obs - self.media) / self.escala)[:, :2 * self.ejecuta]

    @torch.no_grad()
    def planes(self, obs):
        """(M, ejecuta, 2): lo que conduce una vez entrenada."""
        return self(obs).view(len(obs), self.ejecuta, 2)


class Critico(nn.Module):
    def __init__(self, actor, extra, oculto=512, capas=3):
        super().__init__()
        dim = len(actor.media) + extra
        self.register_buffer("media", torch.cat([actor.media.cpu(),
                                                 torch.zeros(extra)]))
        self.register_buffer("escala", torch.cat([actor.escala.cpu(),
                                                  torch.ones(extra)]))
        partes, prev = [], dim
        for _ in range(capas):
            partes += [nn.Linear(prev, oculto), nn.LayerNorm(oculto), nn.SiLU()]
            prev = oculto
        partes.append(nn.Linear(prev, 1))
        self.red = nn.Sequential(*partes)

    def forward(self, obs):
        return self.red((obs - self.media) / self.escala)[:, 0]


# --------------------------------------------------------------------------- #
# Partir de la red supervisada
# --------------------------------------------------------------------------- #
ARQ = ("oculto", "n_capas", "activacion", "normalizacion", "residual")


def _vista_supervisada(cfg):
    return Vista(cfg["n_vecinos"], cfg["horizonte"], cfg["h_pasado"],
                 cfg.get("n_rayos", 0), preferencias=False)


def _leer(ruta):
    return torch.load(ruta, map_location="cpu", weights_only=False)


def normalizacion_de(punto, vista):
    """(media, escala) de cada columna de 'vista' tomadas de la red supervisada.
    Las de un vecino que ella no veía se copian del último que sí; las columnas
    nuevas no se tocan (ya vienen en torno a 1)."""
    cfg = punto["config"]
    col = {c: i for i, c in enumerate(_vista_supervisada(cfg).columnas())}
    m, e = torch.zeros(len(vista.columnas())), torch.ones(len(vista.columnas()))
    for i, c in enumerate(vista.columnas()):
        if c.startswith("vec") and c not in col:
            c = "vec%d_%s" % (cfg["n_vecinos"] - 1, c.split("_")[1])
        if c.startswith("pas") and c not in col:
            c = "pas1_%s" % c.split("_")[1]
        if c in col:
            m[i] = float(punto["media"][col[c]])
            e[i] = float(punto["escala"][col[c]])
    return m, e


def desde_supervisada(ruta, vista=None, ejecuta=pol.N_PRED, ruido=0.1,
                      dropout=0.0):
    """Actor que conduce IGUAL que la red supervisada de 'ruta'.

    Si 'vista' le da más columnas (preferencias, más vecinos…), entran con peso
    cero: al principio no cambian nada y el entrenamiento decide cuánto usarlas."""
    punto = _leer(ruta)
    cfg = punto["config"]
    suya = _vista_supervisada(cfg)
    vista = vista or suya
    arq = {k: cfg.get(k, False) for k in ARQ}
    arq["dropout"] = dropout
    actor = Actor(vista, arq, ejecuta, ruido)
    # Los pesos se trasplantan por posición de capa: el dropout no tiene pesos,
    # pero sí ocupa sitio en la numeración, y aquí puede no estar.
    viejo = [t for t in punto["state_dict"].values()]
    nuevo = actor.red.state_dict()
    assert len(viejo) == len(nuevo), "arquitectura distinta"
    for k, t in zip(nuevo, viejo):
        if nuevo[k].shape == t.shape:
            nuevo[k] = t.clone()
    col = {c: i for i, c in enumerate(vista.columnas())}
    faltan = [c for c in suya.columnas() if c not in col]
    if faltan:
        raise ValueError("la vista nueva no incluye columnas que la red "
                         "supervisada usa: %s…" % faltan[:3])
    primera = next(iter(nuevo))
    W = torch.zeros_like(nuevo[primera])
    W[:, [col[c] for c in suya.columnas()]] = viejo[0]
    nuevo[primera] = W
    actor.red.load_state_dict(nuevo)
    actor.media, actor.escala = normalizacion_de(punto, vista)
    return actor


def desde_cero(arq, vista, ejecuta, ruido, normaliza_con=None):
    """Red sin entrenar, que empieza sin apenas mover los controles."""
    actor = Actor(vista, arq, ejecuta, ruido)
    ultima = [m for m in actor.red if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        ultima.weight *= 0.01
        ultima.bias.zero_()
    if normaliza_con:
        actor.media, actor.escala = normalizacion_de(_leer(normaliza_con), vista)
    return actor


# --------------------------------------------------------------------------- #
# Guardar y cargar
# --------------------------------------------------------------------------- #
def guardar(actor, ruta, compacto=False, **info):
    """Con 'compacto' los pesos van en media precisión: ocupan la mitad y para
    ver conducir a la red no se nota."""
    tmp = ruta + ".tmp"
    torch.save({"rl": True, "vista": asdict(actor.vista), "arq": actor.arq,
                "ejecuta": actor.ejecuta, "info": info,
                "actor": {k: (v.half() if compacto and v.is_floating_point()
                                 and v.dim() > 1 else v).detach().cpu()
                          for k, v in actor.state_dict().items()}}, tmp)
    os.replace(tmp, ruta)


def cargar(ruta, device="cpu"):
    """Actor listo para conducir, sea de refuerzo o supervisado. Lo que se sepa
    de él queda en `actor.info`."""
    punto = _leer(ruta)
    if punto.get("rl"):
        actor = Actor(Vista(**punto["vista"]), punto["arq"], punto["ejecuta"])
        actor.load_state_dict(punto["actor"])
        actor.info = punto["info"]
    else:
        actor = desde_supervisada(ruta)
        actor.info = {"nota": punto["config"].get("nota_rollout")}
    return actor.to(device).eval()
