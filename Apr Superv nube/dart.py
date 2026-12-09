#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DART · Muestras de RECUPERACIÓN a partir de las rutas del experto.

El diagnóstico (diagnostico.py) dice que la red, incluso en los escenarios con
los que se entrenó, choca en dos de cada tres vehículos: un error pequeño la
saca de la ruta del experto, entra en estados que el dataset no contiene
(el planificador conduce siempre limpio, con 10-15 cm de margen) y desde ahí ya
no sabe volver. Es el problema clásico de la clonación de conducta.

DART (Laskey et al., 2017) lo ataca enseñando a la red esos estados: se
conduce como el experto pero con RUIDO en los controles, y en el punto al que
lleva el ruido se etiqueta lo que haría el experto para volver. Aquí todo es
offline, sin volver a planificar:

  1. Para cada instante t0 de cada ruta del experto se aplican sus controles
     durante L pasos (0,3-2 s) con un sesgo y un ruido aleatorios. El estado al
     que se llega, s', es un estado "desviado" realista: la desviación nace de
     la propia física, y la historia de controles que ve la red es la ruidosa.
  2. Desde s' se calcula la RECUPERACIÓN: los controles que vuelven a la ruta
     del experto EN EL TIEMPO (misma posición en el mismo instante, que es lo
     que mantiene la coordinación con el resto de la flota). Se resuelve como
     un pequeño problema de optimización —seguir la referencia con controles
     dentro de sus límites— para todas las muestras a la vez en la GPU.
  3. Se descartan las muestras en las que s' o la recuperación tocan el mapa o
     a otro vehículo: no se le enseña a la red una maniobra que choca.
  4. La entrada se construye con las mismas funciones que el superset normal
     (vectorizado.py), así que las filas son intercambiables con las del
     experto.

El ruido se calibra para que la desviación se parezca a la que comete la red
(ver --calibrar y el README).

Uso:
    python dart.py --calibrar                 (desvíos para el ruido elegido)
    python dart.py --verificar                (sin ruido = superset del experto)
    python dart.py --salida datos/muestras_dart
"""

import argparse
import glob
import json
import os
import time

import numpy as np

import comun
from comun import DATOS_DIR, RUTAS_DIR, asegurar
import politica as pol
import preparar_datos as prep
import vectorizado as vec
from nucleo import DT

BASE_DEF = os.path.join(DATOS_DIR, "muestras_giro")
SALIDA_DEF = os.path.join(DATOS_DIR, "muestras_dart")

# Ruido (en controles NORMALIZADOS, o sea en fracciones de a_max y giro_max).
# Un sesgo constante por tramo y un ruido blanco encima: los errores de la red
# son sistemáticos durante un rato (un plan de 10 pasos se ejecuta entero), no
# un temblor independiente paso a paso.
SESGO_A, SESGO_G, BLANCO = 0.30, 0.15, 0.20
L_MIN, L_MAX = 3, 20                 # pasos de conducción con ruido

# Recuperación
HORIZONTE = 30                       # pasos (3 s) que mira el optimizador
RAMPA = 10                           # pasos hasta exigir la ruta del todo
ESC_POS, ESC_TH, ESC_V = 0.10, 0.10, 0.20
PESO_U, PESO_DU = 0.5, 0.5           # cerca del experto y suave
ITERS, LR = 200, 0.08


# --------------------------------------------------------------------------- #
# Un run en arrays
# --------------------------------------------------------------------------- #
class Run:
    """Poses y controles de un run, alargados con la pose de aparcado (igual
    que vectorizado.superset_run) y con margen para mirar hacia delante."""

    def __init__(self, run_id, conds, opt, datos, margen):
        self.run_id, self.opt = run_id, opt
        self.vids = [vid for vid in datos if vid in conds]
        V = len(self.vids)
        self.n = np.array([len(datos[v]) for v in self.vids])
        T = int(self.n.max()) + margen
        self.T = T
        self.pose = np.zeros((V, T, 4))
        self.u = np.zeros((V, T, 2))       # controles NORMALIZADOS
        c = conds
        self.par = {k: np.array([c[v][k] for v in self.vids], dtype=np.float64)
                    for k in ("largo", "ancho", "v_max", "a_max", "giro_max",
                              "grupo", "prioridad")}
        self.par["batalla"] = 0.55 * self.par["largo"]
        self.meta = np.array([c[v]["meta"] for v in self.vids], np.float64)
        self.meta_th = np.array([np.nan if c[v]["meta_th"] is None
                                 else c[v]["meta_th"] for v in self.vids])
        for k, vid in enumerate(self.vids):
            arr, n = datos[vid], self.n[k]
            self.pose[k, :n] = arr[:, :4]
            self.pose[k, n:] = arr[-1, :4]
            self.pose[k, n:, 3] = 0.0
            self.u[k, :n, 0] = arr[:, 4] / max(self.par["a_max"][k], 1e-6)
            self.u[k, :n, 1] = arr[:, 5] / max(self.par["giro_max"][k], 1e-6)


def paso_bici(est, u, par_a, par_g, par_vmax, batalla):
    """Un paso del modelo de bicicleta del rollout (vectorizado.rollout)."""
    a = np.clip(u[:, 0], -1, 1) * par_a
    g = np.clip(u[:, 1], -1, 1) * par_g
    x, y, th, v = est.T
    out = np.empty_like(est)
    out[:, 0] = x + v * DT * np.cos(th)
    out[:, 1] = y + v * DT * np.sin(th)
    out[:, 2] = vec.ang_norm(th + v * DT * np.tan(g) / batalla)
    out[:, 3] = np.clip(v + a * DT, -par_vmax, par_vmax)
    return out


# --------------------------------------------------------------------------- #
# 1. Conducir con ruido
# --------------------------------------------------------------------------- #
def anclas(run, rng, cada, l_min, l_max):
    """(k, t0, L) de las muestras de un run: un instante de cada 'cada', con
    desfase aleatorio, en cada vehículo que aún no ha aparcado."""
    ks, t0s = [], []
    for k in range(len(run.vids)):
        n = run.n[k]
        ini = int(rng.integers(cada))
        t = np.arange(ini, max(n - 1, 0), cada)
        ks.append(np.full(len(t), k))
        t0s.append(t)
    k = np.concatenate(ks).astype(np.int64)
    t0 = np.concatenate(t0s).astype(np.int64)
    L = rng.integers(l_min, l_max + 1, size=len(k))
    # El tramo con ruido no pasa del final de la ruta (después ya está
    # aparcado, y desde ahí no hay nada que recuperar).
    L = np.minimum(L, run.n[k] - 1 - t0)
    return k, t0, L


def con_ruido(run, k, t0, L, rng, sesgo_a, sesgo_g, blanco, h_max):
    """Estado s' tras L pasos con ruido y la historia de controles que lleva
    a él. Devuelve (s' (B,4), historia (B, h_max, 2), t1 (B,))."""
    B = len(k)
    est = run.pose[k, t0].copy()
    sesgo = np.stack([rng.normal(0, sesgo_a, B), rng.normal(0, sesgo_g, B)], 1)
    Lmax = int(L.max()) if B else 0
    aplicado = np.zeros((B, max(Lmax, 1), 2))
    pa, pg = run.par["a_max"][k], run.par["giro_max"][k]
    pv, pb = run.par["v_max"][k], run.par["batalla"][k]
    for i in range(Lmax):
        vivo = i < L
        u = run.u[k, t0 + i] + sesgo + rng.normal(0, blanco, (B, 2))
        u = np.clip(u, -1.0, 1.0)
        nuevo = paso_bici(est, u, pa, pg, pv, pb)
        est = np.where(vivo[:, None], nuevo, est)
        aplicado[:, i] = np.where(vivo[:, None], u, 0.0)
    t1 = t0 + L
    # Historia: la ranura m guarda el control del instante t1 − h_max + m. Los
    # anteriores a t0 son los del experto; los de [t0, t1), los ruidosos.
    tt = t1[:, None] - h_max + np.arange(h_max)[None, :]
    hist = np.where((tt >= 0)[:, :, None],
                    run.u[k[:, None], np.clip(tt, 0, None)], 0.0)
    rel = tt - t0[:, None]
    ruid = (rel >= 0)
    idx = np.clip(rel, 0, max(Lmax - 1, 0))
    hist = np.where(ruid[:, :, None],
                    np.take_along_axis(aplicado, idx[:, :, None], 1), hist)
    return est, hist, t1


# --------------------------------------------------------------------------- #
# 2. Recuperación (optimización por lotes en la GPU)
# --------------------------------------------------------------------------- #
def recuperar(run_arrays, s0, dev, H=HORIZONTE, iters=ITERS, lr=LR):
    """Controles normalizados (B, H, 2) que llevan de s0 de vuelta a la ruta
    del experto en el tiempo, y las poses (B, H+1, 4) que producen.

    'run_arrays' = (ref_pose (B, H, 4) en t1+1..t1+H, ref_u (B, H, 2) en
    t1..t1+H-1, par (B, 4): a_max, giro_max, v_max, batalla)."""
    import torch
    ref_pose, ref_u, par = (torch.as_tensor(a, dtype=torch.float32, device=dev)
                            for a in run_arrays)
    s0 = torch.as_tensor(s0, dtype=torch.float32, device=dev)
    pa, pg, pv, pb = par.unbind(1)
    z = torch.atanh(ref_u.clamp(-0.98, 0.98)).clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    w = torch.clamp(torch.arange(1, H + 1, device=dev, dtype=torch.float32)
                    / RAMPA, max=1.0)

    def simular(u):
        x, y, th, v = s0.unbind(1)
        poses = [s0]
        for j in range(H):
            a = u[:, j, 0] * pa
            g = u[:, j, 1] * pg
            x = x + v * DT * torch.cos(th)
            y = y + v * DT * torch.sin(th)
            th = th + v * DT * torch.tan(g) / pb
            v = torch.maximum(torch.minimum(v + a * DT, pv), -pv)
            poses.append(torch.stack([x, y, th, v], 1))
        return torch.stack(poses, 1)

    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        u = torch.tanh(z)
        P = simular(u)[:, 1:]
        e = (((P[..., 0] - ref_pose[..., 0]) ** 2
              + (P[..., 1] - ref_pose[..., 1]) ** 2) / ESC_POS ** 2
             + 2 * (1 - torch.cos(P[..., 2] - ref_pose[..., 2])) / ESC_TH ** 2
             + (P[..., 3] - ref_pose[..., 3]) ** 2 / ESC_V ** 2)
        coste = ((e * w).sum(1)
                 + PESO_U * ((u - ref_u) ** 2).sum((1, 2))
                 + PESO_DU * ((u[:, 1:] - u[:, :-1]) ** 2).sum((1, 2)))
        coste.sum().backward()
        opt.step()
    with torch.no_grad():
        u = torch.tanh(z)
        P = simular(u)
    return u.cpu().numpy().astype(np.float64), P.cpu().numpy().astype(np.float64)


def referencias(run, k, t1, H):
    ts = t1[:, None] + np.arange(H)[None, :]
    ref_u = run.u[k[:, None], ts]
    ref_pose = run.pose[k[:, None], ts + 1]
    par = np.stack([run.par["a_max"][k], run.par["giro_max"][k],
                    run.par["v_max"][k], run.par["batalla"][k]], 1)
    return ref_pose, ref_u, par


# --------------------------------------------------------------------------- #
# 3. Choques de s' y de la recuperación
# --------------------------------------------------------------------------- #
def choca(run, k, t1, P, obst, mundo, cada=2):
    """(B,) True si alguna pose de P (B, J, 4) —la pose j en el instante t1+j—
    toca el mapa o a un compañero en su pose del experto."""
    B, J = P.shape[:2]
    malo = np.zeros(B, dtype=bool)
    par = {"largo": run.par["largo"][k], "ancho": run.par["ancho"][k]}
    V = len(run.vids)
    for j in range(0, J, cada):
        est = P[:, j]
        malo |= vec.choques_con_mapa(est, par, obst, mundo, ~malo)
        if V < 2:
            continue
        t = np.minimum(t1 + j, run.T - 1)
        for o in range(V):
            sel = np.flatnonzero((k != o) & ~malo)
            if not len(sel):
                continue
            op = run.pose[o, t[sel]]
            ra = 0.5 * np.hypot(par["largo"][sel], par["ancho"][sel])
            rb = 0.5 * np.hypot(run.par["largo"][o], run.par["ancho"][o])
            d2 = (op[:, 0] - est[sel, 0]) ** 2 + (op[:, 1] - est[sel, 1]) ** 2
            cerca = d2 <= (ra + rb) ** 2
            if not cerca.any():
                continue
            s = sel[cerca]
            cA = vec.esquinas(est[s, 0], est[s, 1], est[s, 2],
                              par["largo"][s], par["ancho"][s])
            n = len(s)
            cB = vec.esquinas(op[cerca, 0], op[cerca, 1], op[cerca, 2],
                              np.full(n, run.par["largo"][o]),
                              np.full(n, run.par["ancho"][o]))
            malo[s[vec.solapan(cA, cB)]] = True
    return malo


# --------------------------------------------------------------------------- #
# 4. Filas del superset para estados arbitrarios
# --------------------------------------------------------------------------- #
def filas_superset(run, k, t1, est, hist, meta, mapa_rayos):
    """(X, TC) en la representación del superset de 'meta' para el vehículo k
    en el estado 'est' en el instante t1 (los demás, en su pose del
    experto). Mismas funciones y mismo orden de columnas que
    vectorizado.superset_run."""
    import rayos
    n_vec_max, hor_max = meta["n_vec_max"], meta["hor_max"]
    n_f_max = meta.get("n_f_max", 0)
    B = len(k)
    V = len(run.vids)
    p = {c: run.par[c][k] for c in run.par}
    x, y, th, v = est.T
    em = vec.bloque_ego_meta(x, y, th, v, p["largo"], p["ancho"], p["v_max"],
                             p["a_max"], p["giro_max"], run.meta[k, 0],
                             run.meta[k, 1], run.meta_th[k])
    pas = hist.reshape(B, -1)
    if V > 1:
        otros = np.array([[j for j in range(V) if j != kk] for kk in range(V)])
        oi = otros[k]                                       # (B, V-1)
        tt = np.broadcast_to(t1[:, None], oi.shape)
        op = run.pose[oi, tt]                               # (B, V-1, 4)
        vv, tc = vec.bloque_vecinos(
            x, y, th, p["largo"], p["ancho"], p["v_max"], p["grupo"],
            p["prioridad"], op[..., 0], op[..., 1], op[..., 2], op[..., 3],
            run.par["v_max"][oi], run.par["largo"][oi], run.par["ancho"][oi],
            run.par["grupo"][oi], run.par["prioridad"][oi],
            np.ones(oi.shape, dtype=bool), n_vec_max, hor_max)
    else:
        vv = np.zeros((B, vec.DIM_VECINO * n_vec_max))
        tc = np.full((B, n_vec_max), np.inf)
    ctx = vec.bloque_ctx(run.opt, V, B)
    bloques = [em, pas, vv, ctx]
    if n_f_max > 0:
        bloques.append(pol.rasgos_fourier(x, y, n_f_max))
    if meta.get("con_rayos"):
        (oc, _obb), mundo_r = mapa_rayos
        bloques.append(rayos.bloque_superset(x, y, th, oc, mundo_r))
    X = np.concatenate(bloques, axis=1).astype(np.float32)
    return X, np.minimum(tc, 1e6).astype(np.float32)


# --------------------------------------------------------------------------- #
# Un fichero de rutas → un lote DART
# --------------------------------------------------------------------------- #
def procesar(arch, cfg, meta, mapa_rayos, dev, rng, stats):
    from entrenar import MODO_ENTRADA
    obst, mundo = mapa_rayos[0], mapa_rayos[1]
    salida = {k: [] for k in ("X", "TC", "Y", "val", "modo", "nveh")}
    # Primero se conduce con ruido en todos los runs del fichero, y la
    # recuperación se optimiza de una vez para todos: en la GPU un lote grande
    # cuesta lo mismo que uno pequeño.
    pend = []
    for run_id, conds, opt, datos in prep.leer_archivo(arch):
        run = Run(run_id, conds, MODO_ENTRADA.get(opt, opt), datos,
                  margen=cfg.l_max + HORIZONTE + 2)
        if not len(run.vids):
            continue
        k, t0, L = anclas(run, rng, cfg.cada, cfg.l_min, cfg.l_max)
        if not len(k):
            continue
        est, hist, t1 = con_ruido(run, k, t0, L, rng, cfg.sesgo_a,
                                  cfg.sesgo_g, cfg.blanco, meta["h_max"])
        dev_pos = np.hypot(est[:, 0] - run.pose[k, t1, 0],
                           est[:, 1] - run.pose[k, t1, 1])
        stats["desvio"].append(dev_pos)
        stats["dth"].append(np.abs(vec.ang_norm(est[:, 2] - run.pose[k, t1, 2])))
        pend.append((run_id, conds, opt, datos, run, k, t1, est, hist))
    if cfg.calibrar or not pend:
        return {c: None for c in salida}
    refs = [referencias(p[4], p[5], p[6], HORIZONTE) for p in pend]
    U, PP = recuperar(tuple(np.concatenate([r[i] for r in refs])
                            for i in range(3)),
                      np.concatenate([p[7] for p in pend]), dev)
    cortes = np.cumsum([0] + [len(p[5]) for p in pend])
    for i, (run_id, conds, opt, datos, run, k, t1, est, hist) in enumerate(pend):
        u, P = U[cortes[i]:cortes[i + 1]], PP[cortes[i]:cortes[i + 1]]
        malo_ini = choca(run, k, t1, P[:, :1], obst, mundo)
        malo = malo_ini | choca(run, k, t1, P, obst, mundo)
        stats["n"] += len(k)
        stats["choca_ini"] += int(malo_ini.sum())
        stats["choca_rec"] += int((malo & ~malo_ini).sum())
        # Error de seguimiento al final de la recuperación (3 s).
        fin = np.hypot(P[:, -1, 0] - run.pose[k, t1 + HORIZONTE, 0],
                       P[:, -1, 1] - run.pose[k, t1 + HORIZONTE, 1])
        stats["resto"].append(fin)
        bien = ~malo
        if cfg.verificar:
            bien[:] = True
        k, t1, est, hist, u = k[bien], t1[bien], est[bien], hist[bien], u[bien]
        if not len(k):
            continue
        X, TC = filas_superset(run, k, t1, est, hist, meta, mapa_rayos)
        Y = u[:, :pol.N_PRED].reshape(len(k), -1).astype(np.float32)
        salida["X"].append(X)
        salida["TC"].append(TC)
        salida["Y"].append(Y)
        salida["val"].append(np.full(len(k), prep.es_validacion(run_id)))
        salida["modo"].append(np.full(len(k), prep.codigo_etiqueta(opt),
                                      dtype=np.int8))
        salida["nveh"].append(np.full(len(k), len(run.vids), dtype=np.int8))
        if cfg.verificar:
            _verificar(run, conds, datos, k, t1, X, TC, u, meta, mapa_rayos,
                       stats)
    return {c: np.concatenate(v) if v else None for c, v in salida.items()}


def _verificar(run, conds, datos, k, t1, X, TC, u, meta, mapa_rayos, stats):
    """Sin ruido (L = 0) las filas tienen que ser las del superset del
    experto, y la recuperación, los controles del experto."""
    Xs, TCs, Ys = vec.superset_run(conds, run.opt, datos, meta["n_vec_max"],
                                   meta["h_max"], meta["hor_max"],
                                   meta.get("n_f_max", 0),
                                   mapa_rayos if meta.get("con_rayos") else None)
    off = np.concatenate([[0], np.cumsum(run.n)[:-1]])
    fila = off[k] + t1
    stats["max_dx"] = max(stats.get("max_dx", 0.0),
                          float(np.abs(Xs[fila] - X).max()))
    stats["max_dtc"] = max(stats.get("max_dtc", 0.0),
                           float(np.abs(TCs[fila] - TC).max()))
    Yr = u[:, :pol.N_PRED].reshape(len(k), -1)
    dentro = (t1 + pol.N_PRED) < run.n[k]
    stats["mse_y"].append(((Yr[dentro] - Ys[fila][dentro]) ** 2).mean(1))


# --------------------------------------------------------------------------- #
def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rutas", default=RUTAS_DIR)
    ap.add_argument("--base", default=BASE_DEF,
                    help="superset del experto al que se suman las muestras")
    ap.add_argument("--salida", default=SALIDA_DEF)
    ap.add_argument("--cada", type=int, default=1,
                    help="una muestra DART por cada N instantes (def. 1)")
    ap.add_argument("--sesgo-a", dest="sesgo_a", type=float, default=SESGO_A)
    ap.add_argument("--sesgo-g", dest="sesgo_g", type=float, default=SESGO_G)
    ap.add_argument("--blanco", type=float, default=BLANCO)
    ap.add_argument("--l-min", dest="l_min", type=int, default=L_MIN)
    ap.add_argument("--l-max", dest="l_max", type=int, default=L_MAX)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--ficheros", type=int, default=0,
                    help="solo los N primeros CSV (pruebas)")
    ap.add_argument("--calibrar", action="store_true",
                    help="solo mide el desvío que produce el ruido")
    ap.add_argument("--verificar", action="store_true",
                    help="sin ruido: compara con el superset del experto")
    cfg = ap.parse_args()
    if cfg.verificar:
        cfg.l_min = cfg.l_max = 0
        cfg.sesgo_a = cfg.sesgo_g = cfg.blanco = 0.0
        cfg.cada = 7

    import escenarios as esc
    with open(os.path.join(cfg.base, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    mapa_rayos = esc.obstaculos()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archivos = sorted(glob.glob(os.path.join(cfg.rutas, "**", "*.csv"),
                                recursive=True))
    if cfg.ficheros:
        archivos = archivos[:cfg.ficheros]
    rng = np.random.default_rng(cfg.semilla)
    stats = {"desvio": [], "dth": [], "resto": [], "mse_y": [], "n": 0,
             "choca_ini": 0, "choca_rec": 0}
    guardar = not (cfg.calibrar or cfg.verificar)
    if guardar:
        asegurar(cfg.salida)
    lotes, filas, t0 = [], 0, time.perf_counter()
    for i, arch in enumerate(archivos):
        r = procesar(arch, cfg, meta, mapa_rayos, dev, rng, stats)
        if guardar and r["X"] is not None:
            nombre = "dart%04d" % i
            for c, a in r.items():
                np.save(os.path.join(cfg.salida, "%s_%s.npy" % (nombre, c)), a)
            lotes.append(nombre)
            filas += len(r["X"])
        print("[dart] %d/%d %s · %.0f s" % (i + 1, len(archivos),
                                            os.path.basename(arch),
                                            time.perf_counter() - t0),
              flush=True)

    d = np.concatenate(stats["desvio"])
    dth = np.degrees(np.concatenate(stats["dth"]))
    print("[dart] desvío al empezar a recuperar: posición p25/p50/p75/p90 = "
          "%.2f/%.2f/%.2f/%.2f m · rumbo p50/p90 = %.1f/%.1f°"
          % (*np.percentile(d, [25, 50, 75, 90]), *np.percentile(dth, [50, 90])))
    if stats["n"]:
        resto = np.concatenate(stats["resto"])
        print("[dart] %d muestras · descartadas por choque: %.1f %% ya en s', "
              "%.1f %% al recuperar · error a los 3 s p50/p90 = %.3f/%.3f m"
              % (stats["n"], 100 * stats["choca_ini"] / stats["n"],
                 100 * stats["choca_rec"] / stats["n"],
                 *np.percentile(resto, [50, 90])))
    if cfg.verificar:
        mse = np.concatenate(stats["mse_y"])
        print("[dart] verificación: máx |ΔX| = %.2e · máx |ΔTC| = %.2e · MSE "
              "recuperación vs experto = %.4f (p90 %.4f)"
              % (stats["max_dx"], stats["max_dtc"], mse.mean(),
                 np.percentile(mse, 90)))
    if guardar:
        # El dataset de entrenamiento = superset del experto + lotes DART. Los
        # lotes del experto se referencian, no se copian.
        rel = os.path.relpath(cfg.base, cfg.salida)
        nuevo = dict(meta)
        nuevo["lotes"] = ([os.path.join(rel, l).replace("\\", "/")
                           for l in meta["lotes"]] + lotes)
        nuevo["filas_dart"] = filas
        nuevo["dart"] = {"sesgo_a": cfg.sesgo_a, "sesgo_g": cfg.sesgo_g,
                         "blanco": cfg.blanco, "l_min": cfg.l_min,
                         "l_max": cfg.l_max, "cada": cfg.cada,
                         "semilla": cfg.semilla, "horizonte": HORIZONTE}
        with open(os.path.join(cfg.salida, "meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump(nuevo, f, indent=2)
        print("[dart] %d filas DART → %s" % (filas, cfg.salida), flush=True)


if __name__ == "__main__":
    main()
