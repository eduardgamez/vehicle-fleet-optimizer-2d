#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FASE 10 · Afinado con DART de las mejores configuraciones de la fase 9.

Se parte de las redes YA entrenadas de la fase 9 (las tres configuraciones
que quedaron empatadas dentro del ruido de semilla, con sus tres semillas) y se
siguen entrenando unas épocas más con dos datasets:

  · 'dart'    — el superset del experto + las muestras de recuperación de
                dart.py (datos/muestras_dart);
  · 'control' — solo el superset del experto, con el MISMO afinado.

El control es lo que permite atribuir la mejora a DART y no a haber entrenado
más épocas con una tasa de aprendizaje más baja.

La época con la que se queda cada afinado se elige por la NOTA en bucle cerrado
(conjunto de selección, cada --cada-nota épocas), no por el error de
validación: el error de validación mezcla filas del experto y de recuperación,
y no mide lo que DART viene a arreglar. La entrada se normaliza con la media y
la escala guardadas en la red de partida, que son con las que aprendió.

Mismo reparto de trabajo, reservas y checkpoints que la fase 9.

Uso:
    python dart_afinar.py --idt 0 --frac-vram 0.27 --reanudar
    python dart_afinar.py --idt 1 --frac-vram 0.27
    python dart_afinar.py --idt 2 --frac-vram 0.27
    python dart_afinar.py --resumen
"""

import csv
import glob
import os
import statistics as st

from comun import DATOS_DIR, MODELOS_DIR
import fase3
import fase9

CARPETA = os.path.join(MODELOS_DIR, "fase10")
ORIGEN = fase9.CARPETA
MUESTRAS = {"dart": os.path.join(DATOS_DIR, "muestras_dart"),
            "control": fase9.MUESTRAS}

# Las tres primeras de la fase 9 (media de tres semillas: 0,303 / 0,294 /
# 0,291, a menos de una desviación de semilla entre sí).
CONFIGS = ("2247d404", "2caf5220", "2fcab7e2")
EPOCAS = 60
LR = 3e-4
CAMPOS = ["id_config", "condicion", "semilla", "nota_base", "nota",
          "mejor_epoca", "epocas", "segundos"]


def _leer(carpeta=CARPETA):
    filas = []
    for f in sorted(glob.glob(os.path.join(carpeta, "fase10_t*.csv"))):
        with open(f, encoding="utf-8", newline="") as fh:
            filas.extend(csv.DictReader(fh))
    return filas


def _hechas(carpeta=CARPETA):
    return {("%s_%s" % (r["id_config"], r["condicion"]), int(r["semilla"]))
            for r in _leer(carpeta)}


def _anotar(ruta, fila):
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS)
        if nuevo:
            w.writeheader()
        w.writerow(fila)


def resumen(carpeta=CARPETA):
    grupos = {}
    for r in _leer(carpeta):
        grupos.setdefault((r["id_config"], r["condicion"]), []).append(r)
    if not grupos:
        print("[fase10] todavía no hay ninguna medida")
        return
    print("%-10s %-8s %7s %7s %7s %2s %7s %6s"
          % ("config", "datos", "media", "peor", "mejor", "n", "base",
             "época"))
    for (cid, cond), rs in sorted(grupos.items(), key=lambda kv: (
            -st.mean(float(r["nota"]) for r in kv[1]))):
        n = [float(r["nota"]) for r in rs]
        print("%-10s %-8s %7.4f %7.4f %7.4f %2d %7.4f %6s"
              % (cid, cond, st.mean(n), min(n), max(n), len(n),
                 st.mean(float(r["nota_base"]) for r in rs),
                 "/".join(r["mejor_epoca"] for r in rs)))


def afinar(datos, cid, clave, semilla, args, device, flotas, opts, nota_base,
           marca="fase10", liberar=False):
    """Afina con 'datos' la red de la fase 9 (cid, semilla) y guarda en
    args.salida la época con mejor nota en bucle cerrado. Devuelve (nota, época
    elegida, épocas hechas, segundos).

    Con 'liberar' se suelta el superset de la GPU en cuanto se ha sacado la
    vista de esta configuración (el que llama ya no puede reutilizar 'datos')."""
    import copy
    import time
    import numpy as np
    import torch
    import entrenar_nube as EN

    base = torch.load(os.path.join(
        ORIGEN, "mejor_%s_s%d.pt" % (cid, semilla)),
        map_location="cpu", weights_only=False)
    c = dict(base["config"]["hiperparametros"])
    c["epocas"] = args.epocas
    c["lr"] = args.lr_afinado
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    np.random.seed(semilla)
    V, media, escala = datos.vista(
        c["n_vecinos"], c["horizonte"], c["h_pasado"],
        c["n_fourier"], c["n_rayos"],
        norma=(base["media"], base["escala"]))
    if liberar:
        datos.X = datos.TC = None
        torch.cuda.empty_cache()
    etiqueta = "%s_s%d" % (clave, semilla)
    checkpoint = os.path.join(args.salida, "checkpoints",
                              etiqueta + ".checkpoint.pt")
    ruta_mejor = os.path.join(args.salida,
                              "mejor_%s.pt" % etiqueta)

    def aviso(ep, _val, red, _mejor):
        # La nota se guarda en el .pt (guardar_mejor no pisa uno
        # mejor), así que sobrevive a un apagón igual que el
        # checkpoint.
        if ep % args.cada_nota and ep != args.epocas:
            return False
        estado = copy.deepcopy(red.state_dict())
        nota = EN.nota_de(red, estado, media, escala, device,
                          flotas, opts, c)
        red.train()
        cfg = dict(c, epoca_elegida=ep)
        EN.guardar_mejor(args.salida, etiqueta,
                         (nota, _val, cfg, media.cpu().numpy(),
                          escala.cpu().numpy(),
                          {n: t.detach().cpu()
                           for n, t in estado.items()},
                          V.shape[1]))
        print("[%s] %s época %d: nota %.4f (base %.4f)"
              % (marca, etiqueta, ep, nota, nota_base), flush=True)
        return False

    ini = time.perf_counter()
    red, _estado, _val, eps = EN.entrenar_config(
        V, datos, c, device, enfasis=args.enfasis, aviso=aviso,
        checkpoint=checkpoint,
        cada_checkpoint=args.cada_checkpoint,
        estado_inicial=base["state_dict"])
    segs = round(getattr(red, "_segundos_entrenamiento",
                         time.perf_counter() - ini), 1)
    mejor = torch.load(ruta_mejor, map_location="cpu",
                       weights_only=False)["config"]
    nota = float(mejor["nota_rollout"])
    ep_mejor = mejor["hiperparametros"].get("epoca_elegida", -1)
    return nota, ep_mejor, int(eps), segs


def borrar_checkpoint(salida, etiqueta):
    """Se llama DESPUÉS de anotar la fila: así un corte entre medias no pierde
    nada."""
    ruta = os.path.join(salida, "checkpoints", etiqueta + ".checkpoint.pt")
    for parcial in (ruta, ruta + ".json", ruta + ".prev"):
        try:
            os.remove(parcial)
        except FileNotFoundError:
            pass


def main():
    import gc
    import torch
    import entrenar_nube as EN
    import escenarios as esc

    ap = fase3.construir_parser()
    ap.add_argument("--cada-checkpoint", dest="cada_checkpoint", type=int,
                    default=5)
    ap.add_argument("--cada-nota", dest="cada_nota", type=int, default=10)
    ap.add_argument("--lr-afinado", dest="lr_afinado", type=float, default=LR)
    ap.add_argument("--condiciones", nargs="+", default=["dart", "control"])
    ap.set_defaults(salida=CARPETA, epocas=EPOCAS)
    args = ap.parse_args()
    fase3.asegurar(args.salida)
    if args.resumen:
        resumen(args.salida)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and 0 < args.frac_vram < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.frac_vram)
    flotas, opts = esc.flotas(esc.cargar("seleccion", args.escenarios),
                              limite=args.n_escenarios)
    ruta_csv = os.path.join(args.salida, "fase10_t%d.csv" % args.idt)
    hechas = _hechas(args.salida)
    if args.reanudar:
        fase3.limpiar_reservas(args.salida, hechas)
    notas_base = fase3.filas_hechas(ORIGEN)

    for cond in args.condiciones:
        datos = None
        for semilla in fase3.SEMILLAS:
            for cid in CONFIGS:
                clave = "%s_%s" % (cid, cond)
                if ((clave, semilla) in hechas
                        or not fase3._reservar(args.salida, clave, semilla)):
                    continue
                if datos is None:
                    datos = EN.Datos(MUESTRAS[cond], device, 1.0, None,
                                     en_cpu=args.en_cpu)
                nota_base = notas_base.get((cid, semilla), 0.0)
                nota, ep_mejor, eps, segs = afinar(
                    datos, cid, clave, semilla, args, device, flotas, opts,
                    nota_base)
                _anotar(ruta_csv, dict(
                    id_config=cid, condicion=cond, semilla=semilla,
                    nota_base=round(nota_base, 5), nota=round(nota, 5),
                    mejor_epoca=ep_mejor, epocas=eps, segundos=segs))
                etiqueta = "%s_s%d" % (clave, semilla)
                borrar_checkpoint(args.salida, etiqueta)
                print("[fase10] %s: nota %.4f (base %.4f, época %s) · %.1f min"
                      % (etiqueta, nota, nota_base, ep_mejor, segs / 60.0),
                      flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        del datos
        torch.cuda.empty_cache()
    print("[fase10] no queda nada por hacer en este proceso", flush=True)


if __name__ == "__main__":
    main()
