#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FASE 11 · Dosis de DART: cuánto ruido y cuántas muestras de recuperación.

La fase 10 demostró que DART mejora la conducción con UNA dosis elegida a
priori. Aquí se repite el mismo afinado sobre la mejor configuración (2247d404,
tres semillas) cambiando solo el dataset:

  · RUIDO: el sesgo y el ruido blanco de dart.py multiplicados por 0,5, 1 y 2
    (empujones más suaves o más fuertes; la duración del tramo no cambia);
  · CANTIDAD: 0,5, 1 o 2 muestras de recuperación por instante del experto.

La dosis (1, 1) es la de la fase 10 y no se repite: se lee de allí. Todas
entrenan las mismas ÉPOCAS, así que con más muestras también se dan más pasos.

Los datos se generan aquí mismo, una vez por nivel de ruido y copia (cada copia
es dart.py con otra semilla): la cantidad 2 son las dos copias, la 1 es la
primera y la 0,5, una de cada dos filas de la primera.

Mismo reparto, reservas y checkpoints que las fases 9 y 10.

Uso:
    python dart_barrido.py --idt 0 --frac-vram 0.27 --reanudar
    python dart_barrido.py --idt 1 --frac-vram 0.27
    python dart_barrido.py --idt 2 --frac-vram 0.27
    python dart_barrido.py --resumen
"""

import json
import os
import statistics as st
import subprocess
import sys
import time

import numpy as np

from comun import DATOS_DIR, MODELOS_DIR
import dart
import dart_afinar as da
import fase3

CARPETA = os.path.join(MODELOS_DIR, "fase11")
DATOS = os.path.join(DATOS_DIR, "barrido_dart")
CID = "2247d404"
RUIDOS = (0.5, 1.0, 2.0)
CANTIDADES = (0.5, 1.0, 2.0)
YA_HECHA = (1.0, 1.0)                # fase 10
PARTES = ("X", "TC", "Y", "val", "modo", "nveh")


def nombre(ruido, cantidad):
    return "r%g_c%g" % (ruido, cantidad)


def carpeta_copia(ruido, copia):
    """La primera copia con ruido 1 es el dataset de la fase 10."""
    if (ruido, copia) == (1.0, 0):
        return dart.SALIDA_DEF
    return os.path.join(DATOS, "r%g_copia%d" % (ruido, copia))


def lista(carpeta):
    return os.path.isfile(os.path.join(carpeta, "meta.json"))


def leer_meta(carpeta):
    with open(os.path.join(carpeta, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def generar(ruido, copia, salida):
    """dart.py en un proceso aparte (así devuelve su memoria de GPU). Deja el
    meta.json para el final, que es lo que da la copia por hecha."""
    print("[fase11] generando ruido x%g, copia %d" % (ruido, copia), flush=True)
    r = subprocess.run(
        [sys.executable, "dart.py", "--salida", salida,
         "--semilla", str(copia),
         "--sesgo-a", str(dart.SESGO_A * ruido),
         "--sesgo-g", str(dart.SESGO_G * ruido),
         "--blanco", str(dart.BLANCO * ruido)],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("dart.py ha fallado:\n" + r.stderr[-2000:])
    print("\n".join(r.stdout.strip().splitlines()[-3:]), flush=True)


def preparar(ruido, cantidad, salida_reservas):
    """Carpeta de muestras de una dosis, o None si otro proceso está generando
    lo que falta."""
    copias = (0, 1) if cantidad > 1 else (0,)
    for copia in copias:
        origen = carpeta_copia(ruido, copia)
        clave = "datos_r%g" % ruido
        if not lista(origen) and fase3._reservar(salida_reservas, clave, copia):
            try:
                generar(ruido, copia, origen)
            except BaseException:
                fase3._soltar(salida_reservas, clave, copia)
                raise
    if not all(lista(carpeta_copia(ruido, c)) for c in copias):
        return None
    destino = os.path.join(DATOS, nombre(ruido, cantidad))
    if lista(destino):
        return destino
    # Montarla es cosa de un solo proceso: nadie la lee a medio escribir.
    if not fase3._reservar(salida_reservas, "monta_" + nombre(ruido, cantidad),
                           0):
        return None
    fase3.asegurar(destino)
    meta, lotes = None, []
    for copia in copias:
        origen = carpeta_copia(ruido, copia)
        m = leer_meta(origen)
        rel = os.path.relpath(origen, destino).replace("\\", "/")
        propios = [l for l in m["lotes"] if l.startswith("dart")]
        if meta is None:
            meta = dict(m)
            base = os.path.relpath(dart.BASE_DEF, destino).replace("\\", "/")
            lotes += ["%s/%s" % (base, l.rsplit("/", 1)[-1])
                      for l in m["lotes"] if not l.startswith("dart")]
        if cantidad < 1:
            # Una de cada dos filas, sorteadas con semilla fija.
            for l in propios:
                a = {p: np.load(os.path.join(origen, "%s_%s.npy" % (l, p)))
                     for p in PARTES}
                n = len(a["X"])
                idx = np.sort(np.random.default_rng(n).permutation(n)[
                    :max(1, int(round(n * cantidad)))])
                for p in PARTES:
                    np.save(os.path.join(destino, "%s_%s.npy" % (l, p)),
                            a[p][idx])
            lotes += propios
        else:
            lotes += ["%s/%s" % (rel, l) for l in propios]
    meta["lotes"] = lotes
    meta["filas_dart"] = None
    # El meta.json, entero y al final: es lo que da la dosis por montada.
    tmp = os.path.join(destino, "meta.tmp-%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, os.path.join(destino, "meta.json"))
    return destino


def resumen(carpeta=CARPETA):
    grupos = {}
    for r in da._leer(carpeta):
        grupos.setdefault(r["condicion"], []).append(r)
    for r in da._leer(da.CARPETA):
        if r["id_config"] == CID and r["condicion"] == "dart":
            grupos.setdefault(nombre(*YA_HECHA), []).append(r)
    print("%-10s %7s %7s %7s %2s %s" % ("dosis", "media", "peor", "mejor",
                                        "n", "época"))
    for cond, rs in sorted(grupos.items(), key=lambda kv: -st.mean(
            float(r["nota"]) for r in kv[1])):
        n = [float(r["nota"]) for r in rs]
        print("%-10s %7.4f %7.4f %7.4f %2d %s"
              % (cond, st.mean(n), min(n), max(n), len(n),
                 "/".join(r["mejor_epoca"] for r in rs)))


def main():
    import gc
    import torch
    import entrenar_nube as EN
    import escenarios as esc

    ap = fase3.construir_parser()
    ap.add_argument("--cada-checkpoint", dest="cada_checkpoint", type=int,
                    default=5)
    ap.add_argument("--cada-nota", dest="cada_nota", type=int, default=10)
    ap.add_argument("--lr-afinado", dest="lr_afinado", type=float,
                    default=da.LR)
    ap.set_defaults(salida=CARPETA, epocas=da.EPOCAS)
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
    if args.reanudar:
        fase3.limpiar_reservas(args.salida, da._hechas(args.salida))
    flotas, opts = esc.flotas(esc.cargar("seleccion", args.escenarios),
                              limite=args.n_escenarios)
    notas_base = fase3.filas_hechas(da.ORIGEN)
    ruta_csv = os.path.join(args.salida, "fase10_t%d.csv" % args.idt)

    # Todas las dosis con una semilla antes de pasar a la siguiente.
    pend = [(s, r, c) for s in fase3.SEMILLAS for c in CANTIDADES
            for r in RUIDOS if (r, c) != YA_HECHA]
    while pend:
        avance, sin_datos = False, []
        for semilla, ruido, cantidad in pend:
            cond = nombre(ruido, cantidad)
            clave = "%s_%s" % (CID, cond)
            if (clave, semilla) in da._hechas(args.salida):
                continue
            carpeta = preparar(ruido, cantidad, args.salida)
            if carpeta is None:              # la está generando otro proceso
                sin_datos.append((semilla, ruido, cantidad))
                continue
            if not fase3._reservar(args.salida, clave, semilla):
                continue
            avance = True
            nota_base = notas_base.get((CID, semilla), 0.0)
            datos = EN.Datos(carpeta, device, 1.0, None, en_cpu=args.en_cpu)
            nota, ep_mejor, eps, segs = da.afinar(
                datos, CID, clave, semilla, args, device, flotas, opts,
                nota_base, marca="fase11", liberar=True)
            da._anotar(ruta_csv, dict(
                id_config=CID, condicion=cond, semilla=semilla,
                nota_base=round(nota_base, 5), nota=round(nota, 5),
                mejor_epoca=ep_mejor, epocas=eps, segundos=segs))
            etiqueta = "%s_s%d" % (clave, semilla)
            da.borrar_checkpoint(args.salida, etiqueta)
            print("[fase11] %s: nota %.4f (base %.4f, época %s) · %.1f min"
                  % (etiqueta, nota, nota_base, ep_mejor, segs / 60.0),
                  flush=True)
            del datos
            gc.collect()
            torch.cuda.empty_cache()
        pend = sin_datos
        if pend and not avance:
            time.sleep(20)
    print("[fase11] no queda nada por hacer en este proceso", flush=True)


if __name__ == "__main__":
    main()
