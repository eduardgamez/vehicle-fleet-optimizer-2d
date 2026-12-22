#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Búsqueda de hiperparámetros del refuerzo con Optuna.

Entran los propios del refuerzo y los del supervisado que aquí pueden dar otro
resultado. Quedan fuera las ondas de Fourier (en 241 pruebas no movieron nada) y
lo que en refuerzo no existe (épocas, mezcla de tipos de ruta).

Partiendo de DART la arquitectura viene dada y se busca lo demás; desde cero se
busca también el tamaño de la red. Decide la misma nota que en el supervisado,
sobre los escenarios de selección. Las pruebas que van peor que la mediana a
igualdad de práctica se abandonan.

El estudio vive en datos/busqueda.db: se puede cortar, relanzar y repartir entre
varios procesos.

Uso:
    python buscar_rl.py --partida dart --pruebas 60 --horas-veh 4000
    python buscar_rl.py --partida dart --resumen
"""

import argparse
import os
import shutil

import torch

import base
import red
from entrenar_rl import Config, entrenar


def proponer(t, partida, horas):
    c = dict(
        partida=partida, horas_veh=horas,
        # Qué ve y cada cuánto decide
        ejecuta=t.suggest_categorical("ejecuta", [1, 2, 3, 5, 10]),
        n_vecinos=t.suggest_int("n_vecinos", 3, 10),
        horizonte=t.suggest_categorical("horizonte", [20, 40, 60]),
        h_pasado=t.suggest_categorical("h_pasado", [1, 3, 5]),
        guia=t.suggest_categorical("guia", [False, True]),
        # Aprendizaje
        lr=t.suggest_float("lr", 1e-5, 1e-3, log=True),
        kl_obj=t.suggest_float("kl_obj", 0.003, 0.03, log=True),
        repasos=t.suggest_int("repasos", 2, 8),
        lote=t.suggest_categorical("lote", [4096, 16384, 65536]),
        lam=t.suggest_float("lam", 0.9, 0.99),
        entropia=t.suggest_float("entropia", 1e-5, 1e-2, log=True),
        ruido=t.suggest_float("ruido", 0.05, 0.6, log=True),
        segundos=t.suggest_categorical("segundos", [5.0, 10.0, 20.0]),
        dropout=t.suggest_categorical("dropout", [0.0, 0.05, 0.1]),
        weight_decay=t.suggest_categorical("weight_decay", [0.0, 1e-4, 1e-2]),
        # Recompensa. No se busca cuánto cuesta el tiempo, que es la unidad, ni
        # el reparto individual/social, que define qué es un buen resultado.
        gamma=t.suggest_float("gamma", 0.93, 0.99),
        choque=t.suggest_float("choque", 1.2, 8.0, log=True),
        acercarse=t.suggest_float("acercarse", 0.005, 0.1, log=True),
    )
    if partida == "cero":
        c.update(
            n_capas=t.suggest_int("n_capas", 2, 6),
            oculto=t.suggest_categorical("oculto", [256, 512, 1024, 2048]),
            activacion=t.suggest_categorical("activacion",
                                             ["relu", "gelu", "silu"]),
            normalizacion=t.suggest_categorical("normalizacion",
                                                ["no", "layernorm"]),
            residual=t.suggest_categorical("residual", [False, True]),
            n_rayos=t.suggest_categorical("n_rayos", [12, 18, 27, 36]))
    return Config(**c)


def main():
    import optuna
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--partida", choices=("dart", "cero"), default="dart")
    ap.add_argument("--pruebas", type=int, default=60,
                    help="pruebas del estudio en total, contando las hechas")
    ap.add_argument("--horas-veh", dest="horas", type=float, default=4000.0)
    ap.add_argument("--n-eval", dest="n_eval", type=int, default=400)
    ap.add_argument("--resumen", action="store_true")
    args = ap.parse_args()
    base.asegurar(base.MODELOS)
    estudio = optuna.create_study(
        study_name="rl_" + args.partida, direction="maximize",
        load_if_exists=True,
        storage="sqlite:///" + os.path.join(base.DATOS, "busqueda.db"),
        sampler=optuna.samplers.TPESampler(multivariate=True, group=True,
                                           constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8,
                                           n_warmup_steps=20))
    E = optuna.trial.TrialState
    if args.resumen:
        ts = [t for t in estudio.trials if t.state == E.COMPLETE]
        print("%d completas, %d abandonadas" % (len(ts), sum(
            t.state == E.PRUNED for t in estudio.trials)))
        for t in sorted(ts, key=lambda t: -t.value)[:10]:
            print("%.4f  n.º %d  %s" % (t.value, t.number, t.params))
        return
    if not estudio.trials:
        # La configuración por defecto, como referencia.
        d = Config()
        estudio.enqueue_trial(dict(
            {k: getattr(d, k) for k in (
                "ejecuta", "n_vecinos", "horizonte", "h_pasado", "guia", "lr",
                "kl_obj", "repasos", "lote", "lam", "segundos", "dropout",
                "weight_decay", "gamma", "choque", "acercarse") + (
                    red.ARQ + ("n_rayos",) if args.partida == "cero" else ())},
            entropia=1e-5, ruido=0.1 if args.partida == "dart" else 0.5))
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def probar(t):
        cfg = proponer(t, args.partida, args.horas)
        carpeta = os.path.join(base.MODELOS, "busqueda_%s" % args.partida,
                               "p%04d" % t.number)

        def aviso(_ajuste, m):
            # A igualdad de práctica, no de ajustes: cada prueba da los suyos.
            t.report(m["nota"], int(100 * m["avance"]))
            return t.should_prune()
        try:
            # Exámenes cada 5 % de la práctica, aproximadamente.
            nota = entrenar(cfg, device, carpeta, cada_nota=0,
                            n_eval=args.n_eval, aviso=aviso, verbose=False,
                            historial=False)
        except torch.cuda.OutOfMemoryError:
            raise optuna.TrialPruned("no cabe en la gráfica")
        finally:
            # Lo que pesa y ya no sirve: el checkpoint de una prueba acabada.
            for f in ("checkpoint.pt", "checkpoint.pt.prev"):
                try:
                    os.remove(os.path.join(carpeta, f))
                except OSError:
                    pass
            if device == "cuda":
                torch.cuda.empty_cache()
        if t.should_prune():
            shutil.rmtree(carpeta, ignore_errors=True)
            raise optuna.TrialPruned()
        return nota

    def quedan():
        return args.pruebas - sum(t.state in (E.COMPLETE, E.PRUNED)
                                  for t in estudio.get_trials(deepcopy=False))
    while quedan() > 0:
        estudio.optimize(probar, n_trials=1)


if __name__ == "__main__":
    main()
