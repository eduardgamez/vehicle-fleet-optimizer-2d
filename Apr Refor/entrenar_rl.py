#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Entrenamiento por refuerzo (PPO) de la red que conduce.

El ciclo, repetido miles de veces:
  1. PRACTICAR: miles de flotas conducen a la vez unos segundos, con algo de
     ruido en los controles.
  2. VALORAR: el crítico estima qué cabía esperar de cada situación; la
     diferencia con lo ocurrido dice qué decisiones salieron mejor de lo normal.
  3. AJUSTAR: las buenas se hacen más probables y las malas menos, limitando
     cuánto puede cambiar la red de una vez.

La cantidad de práctica se mide en SEGUNDOS DE VEHÍCULO conducidos, que es lo que
hay que igualar para comparar dos entrenamientos (una red que decide cada 0,1 s
toma diez veces más decisiones que una que decide cada segundo).

Partida:
    --partida dart    la mejor red supervisada (o la que se indique con --red)
    --partida cero    la misma arquitectura sin entrenar

Guarda en datos/modelos/<nombre>: historial/ (un modelo por examen, que es lo que
enseña la interfaz), mejor.pt (mejor nota en los escenarios de selección),
progreso.csv y un checkpoint con el que continúa solo si se corta.

Uso:
    python entrenar_rl.py --nombre dart_s0 --partida dart --semilla 0
    python entrenar_rl.py --medir               (velocidad, sin guardar nada)
"""

import argparse
import csv
import glob
import math
import os
import time
from dataclasses import asdict, dataclass, fields

import torch

import base
import casos
import escenarios as esc
import evaluar_rl
import red
from mapa import Mapa
from nucleo import DT
from simulador import Premios, Simulador, Vista


@dataclass
class Config:
    partida: str = "dart"
    red: str = ""                 # .pt supervisado; vacío: el que toque
    semilla: int = 0
    horas_veh: float = base.HORAS_VEH  # práctica total, en horas de vehículo

    # Qué ve y cada cuánto decide
    n_vecinos: int = 3
    horizonte: int = 20
    h_pasado: int = 1
    n_rayos: int = 18
    guia: bool = True
    ejecuta: int = 10             # pasos de 0,1 s entre decisiones

    # Red (con partida=dart manda la de la red supervisada)
    n_capas: int = 5
    oculto: int = 2048
    activacion: str = "gelu"
    normalizacion: str = "layernorm"
    residual: bool = False
    dropout: float = 0.0
    oculto_critico: int = 512

    # Práctica
    flotas: int = 1024
    n_max: int = 20               # vehículos por flota, de 1 a n_max
    segundos: float = 10.0        # que conduce cada flota entre ajustes
    t_max: float = 90.0

    # PPO
    lr: float = 1e-4              # inicial; luego se regula solo con kl_obj
    lr_critico: float = 5e-4
    weight_decay: float = 0.0
    kl_obj: float = 0.01          # cuánto puede cambiar la conducción por ajuste
    recorte: float = 0.2
    repasos: int = 4
    lote: int = 16384
    lam: float = 0.95
    entropia: float = 0.0
    ruido: float = 0.0            # 0: 0,1 desde DART y 0,5 desde cero
    calienta: int = 10            # ajustes iniciales en que solo aprende el crítico

    # Recompensa (ver simulador.Premios). El castigo del choque crece durante la
    # primera mitad: a tope desde el principio, lo más fácil es no moverse.
    tiempo: float = 0.1
    gamma: float = 0.97
    choque_ini: float = 1.1
    choque: float = 3.0
    llegar: float = 1.0
    cerca: float = 0.2
    orientado: float = 0.2
    acercarse: float = 0.02
    otros: float = 0.3
    superiores: float = 1.0
    peso_pref: float = 3.0

    def premios(self, avance=0.0):
        f = min(1.0, 2.0 * avance)
        return Premios(self.tiempo, self.gamma,
                       self.choque_ini + f * (self.choque - self.choque_ini),
                       self.llegar, self.cerca, self.orientado,
                       self.acercarse, self.otros, self.superiores)

    def vista(self):
        return Vista(self.n_vecinos, self.horizonte, self.h_pasado,
                     self.n_rayos, True, self.guia)


EXTRA_CRITICO = 6


def ver_critico(sim, obs):
    """Lo que ve el actor más el estado de la flota que le importa."""
    esp = (sim.hay & ~sim.llegado).float()
    A = sim.A.float()
    cho = (sim.hay & sim.chocado).float()

    def suma(x):
        return torch.einsum("eij,ej->ei", A, x)
    n = sim.hay.sum(1, keepdim=True).clamp_min(1)
    extra = torch.stack([
        sim.ruta.float() / 20.0, sim.llegado.float(), suma(esp), suma(cho),
        suma(esp * sim.ruta.float() / 20.0),
        (sim.conduce.sum(1, keepdim=True) / n).expand_as(esp)], -1)
    return torch.cat([obs, extra], -1)


class Entrenador:
    def __init__(self, cfg, device, carpeta=None):
        self.cfg, self.device, self.carpeta = cfg, torch.device(device), carpeta
        torch.manual_seed(cfg.semilla)
        self.gen = torch.Generator(self.device).manual_seed(cfg.semilla)
        self.mapa = Mapa(device)
        vista = cfg.vista()
        origen = cfg.red or modelo_supervisado()
        if cfg.partida == "dart":
            self.actor = red.desde_supervisada(origen, vista, cfg.ejecuta,
                                               cfg.ruido or 0.1, cfg.dropout)
        else:
            arq = {k: getattr(cfg, k) for k in red.ARQ + ("dropout",)}
            # Misma normalización de entradas: que la única ventaja de DART sea
            # lo que sabe, no cómo se le presentan los números.
            self.actor = red.desde_cero(arq, vista, cfg.ejecuta,
                                        cfg.ruido or 0.5, origen)
        self.critico = red.Critico(self.actor, EXTRA_CRITICO,
                                   cfg.oculto_critico)
        self.actor.to(device)
        self.critico.to(device)
        self.opt_a = torch.optim.AdamW(self.actor.parameters(), lr=cfg.lr,
                                       weight_decay=cfg.weight_decay)
        self.opt_c = torch.optim.AdamW(self.critico.parameters(),
                                       lr=cfg.lr_critico, weight_decay=0.0)
        self.lr = cfg.lr
        self.ajuste = 0
        self.seg_veh = 0.0
        self.mejor = -1.0
        self.T = max(1, int(round(cfg.segundos / (cfg.ejecuta * DT))))
        self.gam = cfg.gamma ** (cfg.ejecuta * DT)
        self._nuevos_casos()
        self.sim = Simulador(self.mapa, self.casos, cfg.flotas, vista,
                             cfg.premios(), t_max=cfg.t_max)
        todas = torch.arange(cfg.flotas, device=self.device)
        self.sim.reiniciar(todas, self._sortea(cfg.flotas))
        # Relojes desfasados: que no se corten todas las flotas a la vez.
        self.sim.paso_n = torch.randint(0, int(cfg.t_max / DT / 2),
                                        (cfg.flotas,), generator=self.gen,
                                        device=self.device)

    # ----------------------------------------------------------- escenarios
    def _nuevos_casos(self):
        self.casos = casos.sortear(self.mapa, 4 * self.cfg.flotas,
                                   self.cfg.n_max, gen=self.gen,
                                   peso_pref=self.cfg.peso_pref)
        if hasattr(self, "sim"):
            self.sim.casos = self.casos

    def _sortea(self, n):
        return torch.randint(0, len(self.casos["hay"]), (n,),
                             generator=self.gen, device=self.device)

    # -------------------------------------------------------------- práctica
    @torch.no_grad()
    def practicar(self):
        """T decisiones de todas las flotas. Devuelve las muestras ya valoradas
        de los vehículos que conducían."""
        cfg, sim, T = self.cfg, self.sim, self.T
        self.actor.eval()
        E, N = sim.E, sim.N
        k = cfg.ejecuta
        d = self.device
        obs_l, act_l, logp_l, conduce_l = [], [], [], []
        val = torch.zeros(T + 1, E, N, device=d)
        rec, sigue, vivo = (torch.zeros(T, E, N, device=d) for _ in range(3))
        # Valor de lo que viene detrás de una flota que se acaba o se corta.
        tras = torch.zeros(T, E, N, device=d)
        std = self.actor.log_ruido.exp()
        cuenta = dict(llegan=0, chocan=0, chocan_mapa=0, fin=0, cortados=0)
        obs = sim.ver()
        val[0] = self._valor(obs)
        for t in range(T):
            m = sim.conduce
            o = obs[m]
            mu = self.actor(o)
            a = mu + std * torch.randn(mu.shape, generator=self.gen, device=d)
            obs_l.append(ver_critico(sim, obs)[sim.presente])
            act_l.append(a)
            logp_l.append(_logp(a, mu, std))
            conduce_l.append(m)
            vivo[t] = sim.presente
            antes_l, antes_c = sim.llegado.clone(), sim.chocado.clone()
            plan = torch.zeros(E, N, k, 2, device=d)
            plan[m] = a.view(-1, k, 2)
            for j in range(k):
                self.seg_veh += float(sim.conduce.sum()) * DT
                rec[t] += sim.paso(plan[:, :, j])
            nl, nc = sim.llegado & ~antes_l, sim.chocado & ~antes_c
            cuenta["llegan"] += int(nl.sum())
            cuenta["chocan"] += int(nc.sum())
            cuenta["chocan_mapa"] += int((nc & sim.choques_mapa).sum())
            fin, corte = sim.acabadas()
            acaba = fin | corte
            sigue[t] = (sim.presente & ~acaba[:, None]).float()
            if acaba.any():
                # Flota cortada por tiempo: no es un final, así que lo que
                # quedaba se estima. Flota acabada: a quien le importe alguien
                # que no llegó, le sigue pesando para siempre.
                pr = sim.premios
                falta = (sim.hay & ~sim.llegado).float()
                siempre = (-pr.tiempo / -math.log(pr.gamma)
                           * torch.einsum("eij,ej->ei", sim.A.float(), falta))
                v = torch.where(corte[:, None], self._valor(sim.ver()), siempre)
                tras[t] = v * acaba[:, None] * sim.presente
                idx = torch.nonzero(acaba).flatten()
                cuenta["fin"] += int(sim.hay[idx].sum())
                cuenta["cortados"] += int((sim.conduce[idx]).sum())
                sim.reiniciar(idx, self._sortea(len(idx)))
            obs = sim.ver()
            val[t + 1] = self._valor(obs)

        # Ventajas (GAE). 'sigue' vale 0 al chocar o acabarse la flota.
        ven = torch.zeros(T, E, N, device=d)
        acum = torch.zeros(E, N, device=d)
        for t in reversed(range(T)):
            delta = (rec[t] + self.gam * (sigue[t] * val[t + 1] + tras[t])
                     - val[t])
            acum = delta + self.gam * cfg.lam * sigue[t] * acum
            ven[t] = acum
        conduce, vivo = torch.stack(conduce_l), vivo.bool()
        m = {"obs_c": torch.cat(obs_l), "act": torch.cat(act_l),
             "logp": torch.cat(logp_l), "objetivo": (ven + val[:T])[vivo],
             "val": val[:T][vivo], "ven": ven[conduce],
             # Posición de cada muestra del actor dentro de las del crítico.
             "fila": torch.nonzero(conduce[vivo]).flatten()}
        return m, cuenta

    def _valor(self, obs):
        # Por trozos: el crítico ve también a los que ya han llegado.
        o = ver_critico(self.sim, obs)
        v = torch.zeros(o.shape[:2], device=o.device)
        m = self.sim.presente
        v[m] = self.critico(o[m])
        return v

    # --------------------------------------------------------------- ajuste
    def ajustar(self, m):
        cfg = self.cfg
        D = len(self.actor.media)
        adv = (m["ven"] - m["ven"].mean()) / (m["ven"].std() + 1e-6)
        solo_critico = cfg.partida == "dart" and self.ajuste < cfg.calienta
        self.actor.train(cfg.dropout > 0)
        kl_med, perd_c, nk = 0.0, 0.0, 0
        parar = solo_critico
        with torch.no_grad():
            std0 = self.actor.log_ruido.exp().clone()
        for _ in range(cfg.repasos):
            if not parar:
                orden = torch.randperm(len(adv), generator=self.gen,
                                       device=self.device)
                kls = []
                for idx in orden.split(cfg.lote):
                    if len(idx) < min(cfg.lote, len(adv)) // 4:
                        continue                 # resto pequeño: puro ruido
                    mu = self.actor(m["obs_c"][m["fila"][idx], :D])
                    std = self.actor.log_ruido.clamp(-4.0, 0.0).exp()
                    lp = _logp(m["act"][idx], mu, std)
                    dif = lp - m["logp"][idx]
                    r = dif.exp()
                    L = -torch.minimum(
                        r * adv[idx], r.clamp(1 - cfg.recorte, 1 + cfg.recorte)
                        * adv[idx]).mean()
                    if cfg.entropia:
                        L = L - cfg.entropia * std.log().sum()
                    self.opt_a.zero_grad(set_to_none=True)
                    L.backward()
                    torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                    self.opt_a.step()
                    kls.append(((r - 1) - dif).mean().detach())
                kl = float(torch.stack(kls).mean())
                kl_med, nk = kl, nk + 1
                # Cambió demasiado para lo que se ha practicado: basta.
                parar = kl > 2.0 * cfg.kl_obj
            orden = torch.randperm(len(m["objetivo"]), generator=self.gen,
                                   device=self.device)
            for idx in orden.split(cfg.lote):
                v = self.critico(m["obs_c"][idx])
                Lc = torch.nn.functional.smooth_l1_loss(v, m["objetivo"][idx])
                self.opt_c.zero_grad(set_to_none=True)
                Lc.backward()
                torch.nn.utils.clip_grad_norm_(self.critico.parameters(), 1.0)
                self.opt_c.step()
                perd_c = float(Lc.detach())
        if not solo_critico:
            # La velocidad de aprendizaje persigue el cambio objetivo.
            if kl_med > 2.0 * cfg.kl_obj:
                self.lr = max(1e-6, self.lr / 1.5)
            elif kl_med < 0.5 * cfg.kl_obj:
                self.lr = min(1e-3, self.lr * 1.5)
            for g in self.opt_a.param_groups:
                g["lr"] = self.lr
        with torch.no_grad():
            self.actor.log_ruido.clamp_(-4.0, 0.0)
        self.ajuste += 1
        exp = 1.0 - float((m["objetivo"] - m["val"]).var()
                          / m["objetivo"].var().clamp_min(1e-8))
        return {"kl": kl_med, "lr": self.lr, "perdida_critico": perd_c,
                "explicado": exp, "ruido": float(std0.mean())}

    @property
    def avance(self):
        return min(1.0, self.seg_veh / 3600.0 / self.cfg.horas_veh)

    def iteracion(self):
        self.sim.premios = self.cfg.premios(self.avance)
        # Escenarios nuevos cada poco: el sorteo cuesta y con cuatro por flota
        # tardan varios ajustes en repetirse.
        if self.ajuste and self.ajuste % 8 == 0:
            self._nuevos_casos()
        m, c = self.practicar()
        info = self.ajustar(m)
        info.update(c, recompensa=float(self.sim.premios.castigo),
                    muestras=len(m["act"]))
        return info

    # ------------------------------------------------------------ checkpoint
    def estado(self):
        return {"config": asdict(self.cfg), "actor": self.actor.state_dict(),
                "critico": self.critico.state_dict(),
                "opt_a": self.opt_a.state_dict(),
                "opt_c": self.opt_c.state_dict(), "lr": self.lr,
                "ajuste": self.ajuste, "seg_veh": self.seg_veh,
                "mejor": self.mejor, "gen": self.gen.get_state()}

    def recuperar(self, e):
        self.actor.load_state_dict(e["actor"])
        self.critico.load_state_dict(e["critico"])
        self.opt_a.load_state_dict(e["opt_a"])
        self.opt_c.load_state_dict(e["opt_c"])
        self.lr, self.ajuste = e["lr"], e["ajuste"]
        self.seg_veh, self.mejor = e["seg_veh"], e["mejor"]
        self.gen.set_state(e["gen"].cpu())


def _logp(a, mu, std):
    return (-0.5 * ((a - mu) / std) ** 2 - std.log()
            - 0.5 * math.log(2 * math.pi)).sum(-1)


def modelo_supervisado():
    """La red de la que se parte: la copia fijada en datos/partida.pt (ver
    experimento.py). Mientras no la haya, la de mejor nota de las fases DART."""
    fija = os.path.join(base.DATOS, "partida.pt")
    if os.path.isfile(fija):
        return fija
    mejor = (0.0, os.path.join(base.MODELOS_NUBE, "politica.pt"))
    for f in glob.glob(os.path.join(base.MODELOS_NUBE, "fase1[0-9]",
                                    "fase10_t*.csv")):
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                p = os.path.join(os.path.dirname(f), "mejor_%s_%s_s%s.pt" % (
                    r["id_config"], r["condicion"], r["semilla"]))
                if os.path.isfile(p):
                    mejor = max(mejor, (float(r["nota"]), p))
    return mejor[1]


# --------------------------------------------------------------------------- #
# Bucle completo
# --------------------------------------------------------------------------- #
CAMPOS = ["ajuste", "horas_veh", "minutos", "nota", "llegan", "chocan",
          "limpios", "t_llegada", "p_chocan", "p_llegan", "kl", "lr", "ruido",
          "explicado", "castigo"]


def _guardar_seguro(obj, ruta):
    """Escribe aparte y cambia el nombre al final; conserva el anterior."""
    torch.save(obj, ruta + ".tmp")
    if os.path.exists(ruta):
        os.replace(ruta, ruta + ".prev")
    os.replace(ruta + ".tmp", ruta)


def _leer_checkpoint(ruta, device):
    for r in (ruta, ruta + ".prev"):
        if os.path.exists(r):
            try:
                return torch.load(r, map_location=device, weights_only=False)
            except Exception as e:                       # noqa: BLE001
                print("[rl] %s ilegible (%s)" % (r, e), flush=True)
    return None


def entrenar(cfg, device, carpeta, cada_nota=25, n_eval=400, aviso=None,
             verbose=True, historial=True):
    """Entrena (o continúa) y devuelve la mejor nota. 'aviso(ajuste, medidas)'
    puede devolver True para abandonar (lo usa la búsqueda de Optuna)."""
    base.asegurar(carpeta)
    ent = Entrenador(cfg, device, carpeta)
    cp = os.path.join(carpeta, "checkpoint.pt")
    previo = _leer_checkpoint(cp, device)
    minutos = 0.0
    if previo:
        distinto = {k: (v, getattr(cfg, k)) for k, v in previo["config"].items()
                    if v != getattr(cfg, k) and k != "horas_veh"}
        if distinto:
            raise SystemExit("[rl] %s ya tiene un entrenamiento con otra "
                             "configuración: %s" % (carpeta, distinto))
        ent.recuperar(previo)
        minutos = previo.get("minutos", 0.0)
        print("[rl] continuando en el ajuste %d (%.0f %% de la práctica)"
              % (ent.ajuste, 100 * ent.avance), flush=True)
    flotas, opts = esc.flotas(esc.cargar("seleccion"), limite=n_eval)
    ruta_csv = os.path.join(carpeta, "progreso.csv")
    base_historial = os.path.join(carpeta, "historial")
    if historial:
        base.asegurar(base_historial)
    ini = time.perf_counter()
    suma = dict(llegan=0, chocan=0, n=0)

    def examen(info):
        ent.actor.eval()
        m = evaluar_rl.medir(ent.actor, flotas, opts, ent.mapa, t_max=120.0)
        mins = minutos + (time.perf_counter() - ini) / 60.0
        horas = ent.seg_veh / 3600.0
        fila = dict(m, ajuste=ent.ajuste, horas_veh=horas, minutos=mins,
                    p_chocan=100.0 * suma["chocan"] / max(1, suma["n"]),
                    p_llegan=100.0 * suma["llegan"] / max(1, suma["n"]),
                    castigo=info.get("recompensa", 0.0),
                    **{k: info.get(k, 0.0) for k in
                       ("kl", "lr", "ruido", "explicado")})
        nuevo = not os.path.exists(ruta_csv)
        with open(ruta_csv, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, CAMPOS)
            if nuevo:
                w.writeheader()
            w.writerow({k: "%.5g" % fila[k] for k in CAMPOS})
        datos = dict(m, ajuste=ent.ajuste, horas_veh=horas, config=asdict(cfg))
        if historial:
            red.guardar(ent.actor, os.path.join(
                base_historial, "a%06d.pt" % ent.ajuste), compacto=True, **datos)
        if m["nota"] > ent.mejor:
            ent.mejor = m["nota"]
            red.guardar(ent.actor, os.path.join(carpeta, "mejor.pt"), **datos)
        _guardar_seguro(dict(ent.estado(), minutos=mins), cp)
        if verbose:
            print("[rl] %s · ajuste %d · %.0f h de práctica (%.0f %%) · %.0f min"
                  " · %s" % (os.path.basename(carpeta), ent.ajuste, horas,
                             100 * ent.avance, mins, evaluar_rl.texto(m)),
                  flush=True)
        suma.update(llegan=0, chocan=0, n=0)
        return bool(aviso and aviso(ent.ajuste, dict(m, avance=ent.avance)))

    if not ent.ajuste:
        examen({})
    # Con cada_nota = 0 el examen va por práctica: cada 5 %.
    tocaba = int(20 * ent.avance)
    while ent.avance < 1.0:
        info = ent.iteracion()
        suma["llegan"] += info["llegan"]
        suma["chocan"] += info["chocan"]
        suma["n"] += info["llegan"] + info["chocan"] + info["cortados"]
        toca = (ent.ajuste % cada_nota == 0 if cada_nota
                else int(20 * ent.avance) > tocaba)
        if toca or ent.avance >= 1.0:
            tocaba = int(20 * ent.avance)
            if examen(info):
                break
    return ent.mejor


def medir_velocidad(cfg, device, ajustes=3):
    ent = Entrenador(cfg, device)
    ent.iteracion()
    if ent.device.type == "cuda":
        torch.cuda.synchronize()
    for nombre, f in (("practicar", ent.practicar),):
        t0, s0 = time.perf_counter(), ent.seg_veh
        for _ in range(ajustes):
            m, _ = f()
        t = (time.perf_counter() - t0) / ajustes
        horas = (ent.seg_veh - s0) / 3600.0 / ajustes
    t0 = time.perf_counter()
    ent.ajuste = cfg.calienta
    ent.ajustar(m)
    ta = time.perf_counter() - t0
    print("[rl] por ajuste: practicar %.2f s + ajustar %.2f s · %.1f h de "
          "vehículo · %d decisiones · %.0f h de vehículo por minuto"
          % (t, ta, horas, len(m["act"]), 60.0 * horas / (t + ta)))
    if ent.device.type == "cuda":
        print("[rl] memoria de GPU: %.1f GB"
              % (torch.cuda.max_memory_reserved() / 1e9))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    for f in fields(Config):
        if f.type in (bool, "bool"):
            ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name,
                            action=argparse.BooleanOptionalAction,
                            default=f.default)
        else:
            ap.add_argument("--" + f.name.replace("_", "-"), dest=f.name,
                            type=type(f.default), default=f.default)
    ap.add_argument("--nombre", default="prueba")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--cada-nota", dest="cada_nota", type=int, default=25)
    ap.add_argument("--n-eval", dest="n_eval", type=int, default=400)
    ap.add_argument("--medir", action="store_true")
    args = ap.parse_args()
    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.medir:
        medir_velocidad(cfg, args.device)
        return
    nota = entrenar(cfg, args.device, os.path.join(base.MODELOS, args.nombre),
                    args.cada_nota, args.n_eval)
    print("[rl] terminado: mejor nota %.4f" % nota)


if __name__ == "__main__":
    main()
