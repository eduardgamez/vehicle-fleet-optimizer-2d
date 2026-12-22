#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulador de MUCHAS flotas a la vez, en tensores (GPU o CPU).

La física, el criterio de llegada y las columnas de entrada de la red son los de
`vectorizado.py`; `verificar_rl.py` comprueba que ambos dan lo mismo. Lo nuevo
es lo que hace falta para aprender practicando:

  · cada flota se reinicia por su cuenta en cuanto termina,
  · se detecta el choque en CADA paso y, al entrenar, quien choca ha terminado,
  · se calcula la recompensa (ver `Premios`).

Los tensores son (E, N): E flotas de hasta N vehículos, con la máscara `hay`
marcando las plazas ocupadas. Todos los vehículos deciden a la vez, cada uno con
lo que ve; no hay ningún orden de planificación.
"""

import math
from dataclasses import dataclass

import torch

import base  # noqa: F401
import politica as pol
from nucleo import DT
from mapa import esquinas  # noqa: F401  (lo usa la interfaz)

MODOS = pol.MODOS_OPT + ("grupos",)       # secuencial, global, prioridades, grupos
COMUN, PREFERENTE, ABSOLUTO = 0, 1, 2     # tipos de grupo en el modo «grupos»
SIN_NIVEL = 1_000_000                     # nivel de quien no manda sobre nadie


def ang_norm(a):
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
# Preferencias
# --------------------------------------------------------------------------- #
def preferencias(modo, grupo, prioridad, tipo, individual=None,
                 peso_pref=3.0, base_ind=1.5):
    """(nivel, peso) de cada vehículo, tensores (E, N).

    'nivel': quien lo tiene MENOR manda del todo sobre quien lo tiene mayor. El
        de arriba solo mira su tiempo y el de los que están aún más arriba; el
        de abajo tiene que apartarse.
    'peso': cuánto importa su tiempo entre los de su mismo nivel.

      · global                    → todos iguales: mínima suma de tiempos.
      · secuencial, prioridades   → manda el orden (grupo, prioridad), que es lo
                                    que hacen esos modos en Hybrid A*.
      · grupos                    → según el 'tipo' de cada grupo: los ABSOLUTOS
                                    mandan por orden de grupo, los PREFERENTES
                                    pesan 'peso_pref' y los COMUNES pesan 1.
                                    Con 'individual', dentro de un grupo también
                                    cuenta la prioridad de cada uno."""
    if individual is None:
        individual = torch.ones_like(modo, dtype=torch.bool)
    ind = individual[:, None]
    orden = grupo * 1000 + prioridad
    es_ord = ((modo == 0) | (modo == 2))[:, None]
    es_gru = (modo == 3)[:, None]
    absol = es_gru & (tipo == ABSOLUTO)
    nivel = torch.full_like(grupo, SIN_NIVEL)
    nivel = torch.where(es_ord, orden, nivel)
    nivel = torch.where(absol, torch.where(ind, orden, grupo * 1000), nivel)
    peso = torch.ones(grupo.shape, device=grupo.device)
    peso = torch.where(es_gru & (tipo == PREFERENTE), peso * peso_pref, peso)
    peso = torch.where(es_gru & ~absol & ind,
                       peso * base_ind ** (1.0 - prioridad.float()), peso)
    return nivel, peso


# --------------------------------------------------------------------------- #
# Recompensa
# --------------------------------------------------------------------------- #
@dataclass
class Premios:
    """Todo se mide en la misma moneda: el castigo de un segundo de espera.

    Cada segundo cuesta 'tiempo', repartido entre lo que tarda uno mismo y lo
    que tardan los demás según las preferencias. No existe un castigo por «no
    llegar»: quien no llega sigue pagando segundos.

    CHOCAR tiene que salir siempre peor que esperar para siempre; si no, a la
    red le compensaría estrellarse para dejar de pagar. Con el descuento
    'gamma' (por segundo), esperar eternamente cuesta como mucho
    tiempo / −ln(gamma): el castigo del choque es ese límite multiplicado por
    'choque', que debe ser mayor que 1. Es el mismo para todos."""
    tiempo: float = 0.1
    gamma: float = 0.97          # descuento por SEGUNDO
    choque: float = 1.5          # veces «esperar para siempre»
    llegar: float = 1.0
    cerca: float = 0.2           # por quedar centrado en la meta
    orientado: float = 0.2       # por quedar con el ángulo pedido
    acercarse: float = 0.02      # por metro que se acerca, rodeando los muros
    otros: float = 0.3           # cuánto cuenta el tiempo de los de su nivel
    superiores: float = 1.0      # cuánto cuenta el de los que mandan sobre él

    @property
    def castigo(self):
        return self.choque * self.tiempo / -math.log(self.gamma)


def importancias(hay, nivel, peso, premios):
    """(E, N, N): cuánto le importa al vehículo i el tiempo del vehículo j. Cada
    fila suma 1, así que un segundo cuesta lo mismo a todos y lo que cambia es
    de quién es ese tiempo. A quien está por debajo no se le hace caso."""
    ni, nj = nivel[:, :, None], nivel[:, None, :]
    yo = torch.eye(hay.shape[1], dtype=torch.bool, device=hay.device)[None]
    par = hay[:, :, None] & hay[:, None, :] & ~yo
    igual, sup = par & (nj == ni), par & (nj < ni)
    pj = peso[:, None, :]

    def media(m, k):
        return k * pj * m / m.sum(-1, keepdim=True).clamp_min(1)
    A = (peso[:, :, None] * yo + media(igual, premios.otros)
         + media(sup, premios.superiores))
    return A / A.sum(-1, keepdim=True)


# --------------------------------------------------------------------------- #
# Qué ve la red
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Vista:
    """Hiperparámetros de la entrada. Los cuatro primeros son los del
    supervisado y sus columnas, las mismas; lo demás va detrás."""
    n_vecinos: int = 3
    horizonte: int = 20          # pasos de DT del filtro de vecinos
    h_pasado: int = 1
    n_rayos: int = 18
    preferencias: bool = True    # quién manda sobre quién y cuánto pesa
    guia: bool = False           # distancia y dirección del camino a la meta

    def columnas(self):
        """Nombre de cada columna. Sirve para trasplantar los pesos de una red
        que veía otra cosa: cada columna va a la que se llama igual."""
        c = ["ego%d" % i for i in range(pol.DIM_EGO)]
        c += ["meta%d" % i for i in range(pol.DIM_META)]
        # El control más reciente es el último: se numeran desde el final.
        c += ["pas%d_%d" % (self.h_pasado - j, k)
              for j in range(self.h_pasado) for k in range(2)]
        c += ["vec%d_%d" % (j, k) for j in range(self.n_vecinos)
              for k in range(pol.DIM_VECINO)]
        c += ["ctx%d" % i for i in range(pol.DIM_CTX)]
        c += ["rayo%d_%d" % (self.n_rayos, i) for i in range(self.n_rayos)]
        if self.preferencias:
            c += ["yo%d" % i for i in range(2)]
            c += ["pref%d_%d" % (j, k) for j in range(self.n_vecinos)
                  for k in range(3)]
        if self.guia:
            c += ["guia%d" % i for i in range(3)]
        return c


PARAMS = ("largo", "ancho", "v_max", "a_max", "giro_max", "meta_x", "meta_y",
          "meta_th")
ENTEROS = ("grupo", "prioridad", "nivel")


class Simulador:
    """'casos' es un diccionario de tensores (P, N) con las condiciones iniciales
    (ver `casos.py`); cada flota toma uno al reiniciarse."""

    def __init__(self, mapa, casos, n_flotas, vista, premios=None,
                 entrenando=True, cada_choque=1, t_max=90.0):
        self.mapa, self.casos, self.vista = mapa, casos, vista
        self.premios = premios or Premios()
        self.entrenando = entrenando
        self.cada_choque = cada_choque
        self.t_max = t_max
        self.E, self.N = n_flotas, casos["hay"].shape[1]
        E, N, d, f = self.E, self.N, mapa.device, mapa.dtype
        Z = lambda *s, t=f: torch.zeros(*s, dtype=t, device=d)  # noqa: E731
        self.est = Z(E, N, 4)
        self.par = {k: Z(E, N) for k in PARAMS}
        self.par.update({k: Z(E, N, t=torch.long) for k in ENTEROS})
        self.par["peso"] = Z(E, N)
        self.modo = Z(E, t=torch.long)
        self.hay = Z(E, N, t=torch.bool)
        self.llegado = Z(E, N, t=torch.bool)
        self.chocado = Z(E, N, t=torch.bool)
        self.choques_mapa = Z(E, N, t=torch.bool)
        self.pasos_choque = Z(E, N, t=torch.long)
        self.t_llegada = Z(E, N)
        self.pasado = Z(E, N, max(1, vista.h_pasado), 2)
        self.paso_n = Z(E, t=torch.long)
        self.caso = Z(E, t=torch.long)
        self.A = Z(E, N, N)
        self.ruta = Z(E, N)

    # ------------------------------------------------------------- reinicio
    def reiniciar(self, flotas, casos):
        """Pone las flotas indicadas (índices) en los casos indicados."""
        c = self.casos
        f = self.mapa.dtype
        for i, k in enumerate(("x", "y", "th", "v")):
            self.est[flotas, :, i] = c[k][casos].to(f)
        for k in PARAMS + ("peso",):
            self.par[k][flotas] = c[k][casos].to(f)
        for k in ENTEROS:
            self.par[k][flotas] = c[k][casos]
        self.modo[flotas] = c["modo"][casos]
        self.hay[flotas] = c["hay"][casos]
        self.caso[flotas] = casos
        for t in (self.llegado, self.chocado, self.choques_mapa,
                  self.pasos_choque, self.t_llegada, self.pasado, self.paso_n):
            t[flotas] = 0
        self.A[flotas] = importancias(
            self.hay[flotas], self.par["nivel"][flotas],
            self.par["peso"][flotas], self.premios).to(f)
        self.ruta[flotas] = self._dist_ruta()[flotas]

    def _dist_ruta(self):
        return self.mapa.dist_ruta(self.est[..., 0], self.est[..., 1],
                                   self.par["meta_x"], self.par["meta_y"])

    @property
    def presente(self):
        """Los que ocupan sitio. Al entrenar, quien choca desaparece."""
        return self.hay & ~self.chocado if self.entrenando else self.hay

    @property
    def conduce(self):
        return self.presente & ~self.llegado

    # ----------------------------------------------------------- lo que ven
    def ver(self):
        """(E, N, D) con la entrada de la red de cada vehículo."""
        v, p, est = self.vista, self.par, self.est
        x, y, th, vel = est.unbind(-1)
        c, s = torch.cos(th), torch.sin(th)
        dx, dy = p["meta_x"] - x, p["meta_y"] - y
        libre = torch.isnan(p["meta_th"])
        dth = torch.where(libre, torch.zeros_like(th),
                          ang_norm(torch.nan_to_num(p["meta_th"]) - th))
        partes = [torch.stack([
            x, y, s, c, vel, p["largo"], p["ancho"], p["v_max"], p["a_max"],
            p["giro_max"], dx * c + dy * s, -dx * s + dy * c,
            torch.hypot(dx, dy), torch.sin(dth), torch.cos(dth),
            libre.to(x.dtype)], -1)]
        if v.h_pasado:
            partes.append(self.pasado.flatten(2))

        # Vecinos: los más urgentes por tiempo de cierre, como en el supervisado.
        pres = self.presente
        ox = x[:, None, :] - x[:, :, None]
        oy = y[:, None, :] - y[:, :, None]
        dist = torch.hypot(ox, oy)
        radio = 0.5 * torch.hypot(p["largo"], p["ancho"])
        holgura = (dist - radio[:, :, None] - radio[:, None, :]).clamp_min(0)
        cierre = p["v_max"][:, :, None] + p["v_max"][:, None, :]
        tc = holgura / cierre.clamp_min(1e-6)
        yo = torch.eye(self.N, dtype=torch.bool, device=x.device)
        vale = pres[:, None, :] & ~yo & (tc <= v.horizonte * DT)
        clave = torch.where(vale, tc, torch.full_like(tc, float("inf")))
        k = min(v.n_vecinos, self.N)
        orden = torch.sort(clave, dim=-1, stable=True).indices[..., :k]
        esta = torch.gather(vale, 2, orden)

        def de(a):                       # atributo (E, N) del vecino elegido
            return torch.gather(a[:, None, :].expand(-1, self.N, -1), 2, orden)
        sdx, sdy = torch.gather(ox, 2, orden), torch.gather(oy, 2, orden)
        sth = de(th)
        co, so = torch.cos(sth), torch.sin(sth)
        sl, sa = de(p["largo"]), de(p["ancho"])
        hx = 0.5 * sl * co - 0.5 * sa * so
        hy = 0.5 * sl * so + 0.5 * sa * co
        cc, ss = c[..., None], s[..., None]
        dt = ang_norm(sth - th[..., None])
        dg = de(p["grupo"]) - p["grupo"][..., None]
        dp = de(p["prioridad"]) - p["prioridad"][..., None]
        pref = -torch.where(dg != 0, torch.sign(dg), torch.sign(dp)).to(x.dtype)
        a, b = sdx + hx, sdy + hy
        e, g = sdx - hx, sdy - hy
        vec = torch.stack([a * cc + b * ss, -a * ss + b * cc,
                           e * cc + g * ss, -e * ss + g * cc,
                           torch.gather(dist, 2, orden), torch.sin(dt),
                           torch.cos(dt), de(vel), pref,
                           torch.ones_like(sdx)], -1) * esta[..., None]
        falta = v.n_vecinos - k
        if falta:
            vec = torch.nn.functional.pad(vec, (0, 0, 0, falta))
        partes.append(vec.flatten(2))

        n = self.hay.sum(1).clamp_min(1).to(x.dtype)
        ctx = torch.zeros(self.E, pol.DIM_CTX, dtype=x.dtype, device=x.device)
        # El modo «grupos» no existía: se presenta como «prioridades», que es lo
        # más parecido que conoce la red supervisada.
        ctx[torch.arange(self.E), self.modo.clamp_max(2)] = 1.0
        ctx[:, -1] = 1.0 - 1.0 / n
        partes.append(ctx[:, None].expand(-1, self.N, -1))
        if v.n_rayos:
            partes.append(self.mapa.leer_rayos(x, y, th, v.n_rayos).to(x.dtype))

        if v.preferencias:
            ni, nj = p["nivel"], de(p["nivel"])
            hay_sup = ((p["nivel"][:, None, :] < ni[..., None])
                       & pres[:, None, :]).any(-1)
            partes.append(torch.stack([hay_sup.to(x.dtype),
                                       torch.log(p["peso"])], -1))
            pr = torch.stack([
                torch.sign(ni[..., None] - nj).to(x.dtype),
                torch.tanh(torch.log(de(p["peso"]) / p["peso"][..., None])),
                de(self.llegado).to(x.dtype)], -1) * esta[..., None]
            if falta:
                pr = torch.nn.functional.pad(pr, (0, 0, 0, falta))
            partes.append(pr.flatten(2))
        if v.guia:
            partes.append(self._guia(x, y, c, s))
        return torch.cat(partes, -1).float()

    def _guia(self, x, y, c, s, paso=0.6):
        """Camino restante y hacia dónde se acorta (pendiente de la distancia
        por ruta), en los ejes del vehículo."""
        gx, gy = self.par["meta_x"], self.par["meta_y"]
        d = self.mapa.dist_ruta
        ddx = d(x - paso, y, gx, gy) - d(x + paso, y, gx, gy)
        ddy = d(x, y - paso, gx, gy) - d(x, y + paso, gx, gy)
        n = torch.hypot(ddx, ddy).clamp_min(1e-3)
        ddx, ddy = ddx / n, ddy / n
        return torch.stack([self.ruta / 20.0, ddx * c + ddy * s,
                            -ddx * s + ddy * c], -1)

    # --------------------------------------------------------------- choques
    def _entre_vehiculos(self, pres):
        """(E, N, N) booleano: qué parejas se están tocando. SAT de rectángulos
        escrito con centros y semiejes, que equivale al de esquinas."""
        x, y, th = self.est[..., 0], self.est[..., 1], self.est[..., 2]
        hl, ha = 0.5 * self.par["largo"], 0.5 * self.par["ancho"]
        dx = x[:, None, :] - x[:, :, None]
        dy = y[:, None, :] - y[:, :, None]
        c, s = torch.cos(th), torch.sin(th)
        ci, si = c[:, :, None], s[:, :, None]
        cj, sj = c[:, None, :], s[:, None, :]
        cd = (ci * cj + si * sj).abs()          # |cos| y |sin| del ángulo entre
        sd = (ci * sj - si * cj).abs()          # ambos rectángulos
        li, ai = hl[:, :, None], ha[:, :, None]
        lj, aj = hl[:, None, :], ha[:, None, :]
        separa = ((dx * ci + dy * si).abs() > li + lj * cd + aj * sd)
        separa |= ((-dx * si + dy * ci).abs() > ai + lj * sd + aj * cd)
        separa |= ((dx * cj + dy * sj).abs() > lj + li * cd + ai * sd)
        separa |= ((-dx * sj + dy * cj).abs() > aj + li * sd + ai * cd)
        yo = torch.eye(self.N, dtype=torch.bool, device=x.device)
        return ~separa & pres[:, :, None] & pres[:, None, :] & ~yo

    # ------------------------------------------------------------------ paso
    def paso(self, u):
        """Avanza DT con los controles normalizados u (E, N, 2). Devuelve la
        recompensa (E, N) de ese paso."""
        p, est = self.par, self.est
        activo = self.conduce
        # float64 en los bordes no hace falta: es la misma cuenta que
        # `vectorizado.rollout`, en la precisión del mapa.
        u = u.to(est.dtype).clamp(-1.0, 1.0)
        a, giro = u[..., 0] * p["a_max"], u[..., 1] * p["giro_max"]
        x, y, th, v = est.unbind(-1)
        nuevo = torch.stack([
            x + v * DT * torch.cos(th), y + v * DT * torch.sin(th),
            ang_norm(th + v * DT * torch.tan(giro)
                     / (0.55 * p["largo"]).clamp_min(1e-6)),
            torch.maximum(torch.minimum(v + a * DT, p["v_max"]), -p["v_max"])],
            -1)
        self.est = est = torch.where(activo[..., None], nuevo, est)
        hist = torch.cat([self.pasado[:, :, 1:], u[:, :, None]], 2)
        self.pasado = torch.where(activo[..., None, None], hist, self.pasado)

        d = torch.hypot(est[..., 0] - p["meta_x"], est[..., 1] - p["meta_y"])
        recien = (activo & (d < pol.DIST_LLEGADA)
                  & (est[..., 3].abs() < pol.V_LLEGADA))
        est[..., 3] = torch.where(recien, torch.zeros_like(d), est[..., 3])

        golpe = torch.zeros_like(activo)
        pasos = self.paso_n
        if self.cada_choque == 1 or int(pasos[0]) % self.cada_choque == 0:
            pares = self._entre_vehiculos(self.presente)
            pares &= activo[:, :, None]          # lo mira quien circula…
            golpe = pares.any(2)
            if not self.entrenando:
                golpe |= pares.any(1)            # …y se lo apunta también al otro
            contra = torch.zeros_like(golpe)
            i, j = torch.nonzero(activo, as_tuple=True)
            if len(i):
                contra[i, j] = self.mapa.choca(
                    est[i, j, 0], est[i, j, 1], est[i, j, 2], p["largo"][i, j],
                    p["ancho"][i, j])
            self.choques_mapa |= contra
            golpe |= contra
            self.pasos_choque += golpe

        if self.entrenando:
            recien = recien & ~golpe
        self.paso_n = pasos + 1
        self.t_llegada = torch.where(recien, self.paso_n[:, None] * DT,
                                     self.t_llegada).to(est.dtype)
        r = (self._recompensa(activo, golpe, recien, d)
             if self.entrenando else None)
        self.llegado |= recien
        self.chocado |= golpe
        return r

    def _recompensa(self, activo, golpe, recien, d):
        pr = self.premios
        vivo = self.presente                    # aún sin contar este golpe
        # Quien ha chocado sigue contando como «no ha llegado» para los demás:
        # a nadie le conviene que otro se estrelle.
        espera = (self.hay & ~self.llegado & ~recien).to(d.dtype)
        r = -pr.tiempo * DT * torch.einsum("eij,ej->ei", self.A, espera)
        # Alejarse resta lo mismo, así que dar vueltas no da puntos.
        ruta = self._dist_ruta()
        r = r + pr.acercarse * (self.ruta - ruta) * activo
        self.ruta = torch.where(activo, ruta, self.ruta)
        mth = self.par["meta_th"]
        libre = torch.isnan(mth)
        dth = ang_norm(torch.nan_to_num(mth) - self.est[..., 2]).abs()
        bien = torch.where(libre, torch.ones_like(d),
                           torch.exp(-dth / math.radians(30.0)))
        premio = (pr.llegar + pr.cerca * (1.0 - d / pol.DIST_LLEGADA)
                  + pr.orientado * bien)
        r = torch.where(recien, r + premio, r)
        r = torch.where(golpe, torch.full_like(r, -pr.castigo), r)
        return torch.where(vivo, r, torch.zeros_like(r)).float()

    # ------------------------------------------------------------- terminadas
    def acabadas(self):
        """(E,) sin nadie circulando, y (E,) cortadas por tiempo."""
        fin = ~self.conduce.any(1)
        return fin, ~fin & (self.paso_n * DT >= self.t_max)
