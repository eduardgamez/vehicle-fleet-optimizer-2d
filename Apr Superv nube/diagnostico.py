#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DIAGNÓSTICO de un modelo: de dónde vienen los choques.

Reproduce las cifras de la sección «Diagnóstico del modelo en bucle cerrado»
del README y sirve para medir cualquier modelo nuevo con el mismo criterio.
Responde a tres preguntas, cada una con su bloque:

  1. ¿OVERFITTING o no? (bloque 'imitacion' + bloque 'conduccion')
     · Error de imitación (MSE, bucle abierto) en las muestras de entrenamiento
       frente a las de validación. Si en entrenamiento es mucho menor, la red
       memoriza.
     · Conducción en bucle cerrado sobre tres grupos de escenarios: runs de
       ENTRENAMIENTO, runs de VALIDACIÓN (mismo generador, nunca vistos) y el
       conjunto de SELECCIÓN. Si conduce mucho mejor en los de entrenamiento,
       también es memoria. Si choca igual en los tres, el límite no está en la
       variedad de escenarios.

  2. ¿DERIVA? (bloque 'conduccion', solo en runs con ruta del experto)
     Desvío de la posición respecto a la ruta del planificador a 1, 2, 5 y
     10 s, partiendo de las mismas condiciones iniciales. Se compara con el
     margen con el que conduce el planificador (0,10 m al mapa, 0,15 m a
     vehículos): pasado ese margen la red está en estados que el dataset no
     contiene.

  3. ¿CONTRA QUÉ Y CUÁNDO choca? (bloque 'conduccion')
     Instante del primer contacto y si es contra el mapa o contra otro
     vehículo.

Opcionales:
  · 'refresco': la misma conducción consultando a la red cada 10, 5, 2 y 1
    pasos (--refrescos).
  · 'giro': estadísticas de la etiqueta de giro de una carpeta de muestras,
    para comprobar el arreglo de la marcha atrás (--giro CARPETA [CARPETA]).

Todo es determinista: los escenarios de entrenamiento y validación se sortean
con --semilla y los de selección son los N primeros del conjunto, así que la
misma llamada da siempre las mismas cifras.

Uso:
    python diagnostico.py --modelo datos/modelos/fase9/mejor_XXX.pt
    python diagnostico.py --modelo datos/modelos/politica.pt \\
        --muestras datos/muestras            (modelo anterior al arreglo)
    python diagnostico.py --giro datos/muestras datos/muestras_giro
"""

import argparse
import copy
import glob
import json
import os
import time

import numpy as np

import comun
from comun import DATOS_DIR
import escenarios as esc
import politica as pol
import preparar_datos as prep
import vectorizado as vec
import entrenar as ent
from entrenar import _puntuar_vehiculo
from nucleo import DT, cargar_run

MUESTRAS_DEF = os.path.join(DATOS_DIR, "muestras_giro")
SEGUNDOS_DERIVA = (1, 2, 5, 10)


def cargar_modelo(ruta):
    """(politica, config, punto) de un .pt con el formato de guardar_mejor."""
    import torch
    from politica import Politica, crear_red
    punto = torch.load(ruta, map_location="cpu", weights_only=False)
    cfg = punto["config"]
    pol.configurar_representacion(cfg["n_vecinos"], cfg["horizonte"],
                                  cfg["h_pasado"], cfg.get("n_fourier", 0),
                                  cfg.get("lambda_fina"), cfg.get("n_rayos", 0))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    red = crear_red(cfg["dim_entrada"], cfg["oculto"], cfg["n_pred"],
                    cfg["n_capas"], cfg["dropout"], cfg["activacion"],
                    cfg.get("normalizacion", "no"), cfg.get("residual", False))
    red.load_state_dict(punto["state_dict"])
    red.to(dev).eval()
    politica = Politica(
        red, torch.tensor(punto["media"], dtype=torch.float32, device=dev),
        torch.tensor(punto["escala"], dtype=torch.float32, device=dev), dev)
    return politica, cfg, punto


# --------------------------------------------------------------------------- #
# 1. Imitación en bucle abierto: entrenamiento frente a validación
# --------------------------------------------------------------------------- #
def imitacion(politica, cfg, punto, muestras, max_filas=200_000, semilla=0):
    """MSE por muestra (sin ponderar) en filas de entrenamiento y de
    validación. Se normaliza con la media y escala GUARDADAS en el modelo, que
    es lo que la red ve al conducir."""
    import torch
    with open(os.path.join(muestras, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    cols = vec.columnas_vista(cfg["n_vecinos"], cfg["h_pasado"],
                              meta["n_vec_max"], meta["h_max"],
                              cfg.get("n_fourier", 0), meta.get("n_f_max", 0),
                              cfg.get("n_rayos", 0),
                              bool(meta.get("con_rayos", False)))
    Xs, Ys, Vs = [], [], []
    for lote in meta["lotes"]:
        X = np.load(os.path.join(muestras, f"{lote}_X.npy"), mmap_mode="r")
        TC = np.load(os.path.join(muestras, f"{lote}_TC.npy"))
        X = np.array(X[:, cols])
        # Máscara del horizonte, igual que Datos.vista: los vecinos más allá
        # del horizonte de la configuración se ponen a cero.
        base = vec.DIM_EGO + vec.DIM_META + 2 * cfg["h_pasado"]
        fuera = ~vec.mascara_horizonte(TC[:, :cfg["n_vecinos"]],
                                       cfg["horizonte"])
        for k in range(cfg["n_vecinos"]):
            ini = base + vec.DIM_VECINO * k
            X[fuera[:, k], ini:ini + vec.DIM_VECINO] = 0.0
        Xs.append(X)
        Ys.append(np.load(os.path.join(muestras, f"{lote}_Y.npy")))
        Vs.append(np.load(os.path.join(muestras, f"{lote}_val.npy")))
    X, Y, val = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Vs)
    rng = np.random.default_rng(semilla)
    out = {}
    for nombre, idx in (("entrenamiento", np.flatnonzero(~val)),
                        ("validacion", np.flatnonzero(val))):
        if len(idx) > max_filas:
            idx = np.sort(rng.choice(idx, max_filas, replace=False))
        err = []
        for i in range(0, len(idx), 65536):
            b = idx[i:i + 65536]
            pred = politica.predecir_lote(X[b]).reshape(len(b), -1)
            err.append(((pred - Y[b]) ** 2).mean(axis=1))
        err = np.concatenate(err)
        out[nombre] = {"mse": float(err.mean()), "filas": int(len(idx))}
    out["cociente_val_entre_ent"] = (out["validacion"]["mse"]
                                     / max(out["entrenamiento"]["mse"], 1e-12))
    return out


# --------------------------------------------------------------------------- #
# 2-3. Conducción en bucle cerrado
# --------------------------------------------------------------------------- #
def _resumen(flotas):
    vs = [v for f in flotas for v in f]
    n = len(vs)
    activo = sum(v.seg_activo for v in vs)
    return {"vehiculos": n,
            "nota": sum(_puntuar_vehiculo(v) for v in vs) / n,
            "llegan": sum(v.mision_ok for v in vs) / n,
            "chocan": sum(v.choque for v in vs) / n,
            "seg_tocando": sum(v.seg_choque for v in vs) / n,
            "frac_trayecto_tocando": (sum(v.seg_choque for v in vs)
                                      / activo if activo else 0.0)}


def _primer_choque(flotas, opts, h_pasado, obst, mundo):
    """Paso del primer contacto con el MAPA y con un VEHÍCULO, por vehículo
    (−1 = nunca), recorriendo la trayectoria guardada cada 2 pasos (el mismo
    criterio que el rollout)."""
    vehs, _, par, idx_otros, valido, _, _ = vec._preparar(flotas, opts, h_pasado)
    T = max(len(v.traj) for v in vehs)
    M = len(vehs)
    P = np.zeros((T, M, 3))
    fin = np.zeros(M, dtype=int)
    for m, v in enumerate(vehs):
        tr = np.asarray(v.traj)
        P[:len(tr), m] = tr
        P[len(tr):, m] = tr[-1]
        mov = np.flatnonzero(np.abs(np.diff(tr[:, :2], axis=0)).sum(1) > 1e-9)
        fin[m] = (mov[-1] + 1) if len(mov) else 0
    pm, pv = np.full(M, -1), np.full(M, -1)
    est = np.zeros((M, 4))
    for t in range(0, T, 2):
        est[:, :3] = P[t]
        act = t <= fin
        cm = vec.choques_con_mapa(est, par, obst, mundo, act)
        cv = vec.choques_entre_vehiculos(est, par, idx_otros, valido, act)
        pm[(pm < 0) & cm] = t
        pv[(pv < 0) & cv & act] = t
    return pm, pv, fin


def _choques(flotas, opts, cfg, obst, mundo):
    pm, pv, fin = _primer_choque(flotas, opts, cfg["h_pasado"], obst, mundo)
    alguno = (pm >= 0) | (pv >= 0)
    if not alguno.any():
        return {"vehiculos_que_chocan": 0}
    inf = 10 ** 9
    a, b = np.where(pm >= 0, pm, inf), np.where(pv >= 0, pv, inf)
    prim = np.minimum(a, b)[alguno]
    t = prim * DT
    return {"con_mapa": float((pm >= 0).mean()),
            "con_vehiculo": float((pv >= 0).mean()),
            "primero_contra_mapa": float((a[alguno] <= b[alguno]).mean()),
            "t_primer_choque_s": dict(zip(
                ("p10", "p25", "p50", "p75", "p90"),
                map(float, np.percentile(t, [10, 25, 50, 75, 90])))),
            "frac_trayecto_al_primer_choque_p50": float(np.median(
                prim / np.maximum(1, fin[alguno])))}


def _deriva(flotas, expertos):
    out = {}
    for s in SEGUNDOS_DERIVA:
        k = int(round(s / DT))
        d = [np.hypot(*(np.asarray(v.traj)[k, :2] - e[k, :2]))
             for f, ex in zip(flotas, expertos) for v, e in zip(f, ex)
             if len(e) > k and len(v.traj) > k]
        if d:
            d = np.asarray(d)
            out["%ds" % s] = {"p50_m": float(np.median(d)),
                              "p75_m": float(np.percentile(d, 75)),
                              "p90_m": float(np.percentile(d, 90)),
                              "n": int(len(d))}
    return out


def escenarios_de_rutas(n, semilla, validacion):
    """Flotas reconstruidas de los CSV de rutas, con su ruta del experto. Solo
    runs de validación o solo de entrenamiento (mismo criterio que
    preparar_datos.es_validacion)."""
    todos = [e for e in ent.escenarios_eval(comun.RUTAS_DIR)
             if prep.es_validacion(e[1]) == validacion]
    rng = np.random.default_rng(semilla)
    sel = [todos[i] for i in rng.choice(len(todos), size=min(n, len(todos)),
                                        replace=False)]
    flotas, opts, expertos = [], [], []
    for arch, rid, o in sel:
        vs = [v for v in cargar_run(arch, rid) if len(v.traj) >= 2]
        if not vs:
            continue
        expertos.append([np.asarray(v.traj) for v in vs])
        for v in vs:
            v.traj = []
        flotas.append(vs)
        opts.append(ent.MODO_ENTRADA.get(o, o))
    return flotas, opts, expertos


def conducir(politica, cfg, flotas, opts, obst, mundo, refresco=None):
    flotas = copy.deepcopy(flotas)
    t0 = time.perf_counter()
    vec.rollout(flotas, politica, opts=opts, n_vec=cfg["n_vecinos"],
                horizonte=cfg["horizonte"], h_pasado=cfg["h_pasado"],
                obstaculos=obst, mundo=mundo,
                n_fourier=cfg.get("n_fourier", 0),
                n_rayos=cfg.get("n_rayos", 0), refresco=refresco,
                guardar_traj=True)
    r = _resumen(flotas)
    r["segundos_reloj"] = round(time.perf_counter() - t0, 1)
    return r, flotas


def conduccion(politica, cfg, n, semilla, obst, mundo, refrescos=()):
    grupos = {}
    for nombre, val in (("entrenamiento", False), ("validacion", True)):
        grupos[nombre] = escenarios_de_rutas(n, semilla, val)
    fl, op = esc.flotas(esc.cargar("seleccion"), limite=n)
    grupos["seleccion"] = (fl, op, None)

    out = {}
    for nombre, (flotas, opts, expertos) in grupos.items():
        r, hechas = conducir(politica, cfg, flotas, opts, obst, mundo)
        r["choques"] = _choques(hechas, opts, cfg, obst, mundo)
        if expertos is not None:
            r["deriva"] = _deriva(hechas, expertos)
        out[nombre] = r
        _imprimir_grupo(nombre, r)
        if nombre == "seleccion" and refrescos:
            out["refresco"] = {}
            for k in refrescos:
                rk, _ = conducir(politica, cfg, flotas, opts, obst, mundo, k)
                out["refresco"][str(k)] = rk
                print("    refresco %2d: nota %.4f · llegan %.1f %% · chocan "
                      "%.1f %%" % (k, rk["nota"], 100 * rk["llegan"],
                                   100 * rk["chocan"]), flush=True)
    return out


def _imprimir_grupo(nombre, r):
    print("  %-13s nota %.4f · llegan %5.1f %% · chocan %5.1f %% · %.1f s "
          "tocando (%d veh.)" % (nombre, r["nota"], 100 * r["llegan"],
                                 100 * r["chocan"], r["seg_tocando"],
                                 r["vehiculos"]), flush=True)
    c = r["choques"]
    if "t_primer_choque_s" in c:
        print("    primer choque: mediana %.1f s · contra el mapa %.0f %%"
              % (c["t_primer_choque_s"]["p50"],
                 100 * c["primero_contra_mapa"]), flush=True)
    if "deriva" in r:
        print("    desvío mediano: " + " · ".join(
            "%s %.2f m" % (k, v["p50_m"]) for k, v in r["deriva"].items()),
            flush=True)


# --------------------------------------------------------------------------- #
# Etiquetas de giro
# --------------------------------------------------------------------------- #
def estad_giro(muestras):
    """Cómo es la etiqueta de giro de una carpeta de muestras, separando la
    marcha atrás. Columna 4 de X = velocidad; columnas impares de Y = giro."""
    fs = sorted(glob.glob(os.path.join(muestras, "lote*_Y.npy")))
    Y = np.concatenate([np.load(f) for f in fs])
    v = np.concatenate([np.load(f.replace("_Y", "_X"), mmap_mode="r")[:, 4]
                        for f in fs])
    g = Y[:, 1]
    atras = v < -1e-6
    return {"filas": int(len(Y)),
            "frac_marcha_atras": float(atras.mean()),
            "marcha_atras_fuera_de_rango": float(
                (np.abs(g[atras]) > 1.05).mean()) if atras.any() else 0.0,
            "var_giro": float(Y[:, 1::2].var()),
            "var_aceleracion": float(Y[:, 0::2].var()),
            "parte_energia_giro_marcha_atras": float(
                (g[atras] ** 2).sum() / max((g ** 2).sum(), 1e-12))}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--modelo", help=".pt a diagnosticar")
    ap.add_argument("--muestras", default=MUESTRAS_DEF,
                    help="carpeta de muestras con la que se entrenó el modelo "
                         "(para el error de imitación)")
    ap.add_argument("--n", type=int, default=150,
                    help="escenarios por grupo (def. 150)")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--refrescos", type=int, nargs="*", default=(),
                    help="p. ej. 10 5 2 1")
    ap.add_argument("--sin-imitacion", dest="sin_imitacion",
                    action="store_true")
    ap.add_argument("--giro", nargs="+", metavar="CARPETA",
                    help="solo las estadísticas de giro de estas carpetas")
    args = ap.parse_args()

    if args.giro:
        for c in args.giro:
            r = estad_giro(c)
            print("%s: marcha atrás %.1f %% de las filas, %.1f %% de ellas "
                  "fuera de rango · var. giro %.2f" % (
                      c, 100 * r["frac_marcha_atras"],
                      100 * r["marcha_atras_fuera_de_rango"], r["var_giro"]))
        return
    if not args.modelo:
        ap.error("hace falta --modelo (o --giro)")
    politica, cfg, punto = cargar_modelo(args.modelo)
    print("[diag] %s" % args.modelo, flush=True)
    if not args.sin_imitacion:
        im = imitacion(politica, cfg, punto, args.muestras,
                       semilla=args.semilla)
        print("  MSE entrenamiento %.4f · validación %.4f (cociente %.2f)"
              % (im["entrenamiento"]["mse"], im["validacion"]["mse"],
                 im["cociente_val_entre_ent"]), flush=True)
    obst, mundo = esc.obstaculos()
    conduccion(politica, cfg, args.n, args.semilla, obst, mundo,
               args.refrescos)


if __name__ == "__main__":
    main()
