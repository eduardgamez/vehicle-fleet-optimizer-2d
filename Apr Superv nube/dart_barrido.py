#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FASES 11 y 12 · Dosis de DART: cuánto ruido y cuántas muestras de recuperación.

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

FASE 12 (--tanda 12): en la 11 la nota subía con la cantidad sin llegar a un
techo y muchos afinados eligieron su última época. Se sigue por ahí, con el
ruido normal, 100 épocas y tres semillas:
  · cantidades 3 y 4, y otra vez la 2: es el control que separa el efecto de
    tener más muestras del de entrenar más;
  · con la cantidad 4, la tasa de aprendizaje del afinado: 1e-4 y 1e-3 (la de
    siempre es 3e-4);
  · con la cantidad 4, las otras dos redes afinadas en la fase 10.

Mismo reparto, reservas y checkpoints que las fases 9 y 10.

Uso:
    python dart_barrido.py --idt 0 --frac-vram 0.27 --reanudar
    python dart_barrido.py --idt 1 --frac-vram 0.27
    python dart_barrido.py --idt 2 --frac-vram 0.27
    python dart_barrido.py --resumen
    (y lo mismo con --tanda 12)
"""

import json
import math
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

DATOS = os.path.join(DATOS_DIR, "barrido_dart")
CID = "2247d404"
YA_HECHA = (1.0, 1.0)                # fase 10
# Tareas (config, ruido, cantidad, lr) de cada tanda, en grupos: de cada grupo
# se hacen todas con una semilla antes de pasar a la siguiente.
TANDAS = {
    11: dict(carpeta=os.path.join(MODELOS_DIR, "fase11"), epocas=da.EPOCAS,
             grupos=[[(CID, r, c, da.LR) for c in (0.5, 1.0, 2.0)
                      for r in (0.5, 1.0, 2.0) if (r, c) != YA_HECHA]]),
    12: dict(carpeta=os.path.join(MODELOS_DIR, "fase12"), epocas=100,
             grupos=[[(CID, 1.0, c, da.LR) for c in (3.0, 4.0, 2.0)],
                     [(CID, 1.0, 4.0, lr) for lr in (1e-4, 1e-3)]
                     + [(cid, 1.0, 4.0, da.LR) for cid in da.CONFIGS
                        if cid != CID]]),
}
NADA_PENDIENTE = 3                   # código de salida del proceso hijo
PARTES = ("X", "TC", "Y", "val", "modo", "nveh")


def nombre(ruido, cantidad, lr=da.LR):
    n = "r%g_c%g" % (ruido, cantidad)
    return n if lr == da.LR else n + "_lr%g" % lr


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
    print("[dart] generando ruido x%g, copia %d" % (ruido, copia), flush=True)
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
    copias = range(math.ceil(cantidad))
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


def resumen(carpeta, tanda):
    """Las dosis de la tanda y, como referencia, las ya medidas antes con las
    que se compara (la fase 10 para la 11; la mejor de la 11 para la 12)."""
    grupos = {}
    for r in da._leer(carpeta):
        cond = r["condicion"]
        if r["id_config"] != CID:
            cond += "_" + r["id_config"]
        grupos.setdefault(cond, []).append(r)
    if tanda == 11:
        for r in da._leer(da.CARPETA):
            if r["id_config"] == CID and r["condicion"] == "dart":
                grupos.setdefault(nombre(*YA_HECHA), []).append(r)
    else:
        for r in da._leer(TANDAS[11]["carpeta"]):
            if r["condicion"] == nombre(1.0, 2.0):
                grupos.setdefault("r1_c2_e60", []).append(r)
    print("%-16s %7s %7s %7s %2s %s" % ("dosis", "media", "peor", "mejor",
                                        "n", "época"))
    for cond, rs in sorted(grupos.items(), key=lambda kv: -st.mean(
            float(r["nota"]) for r in kv[1])):
        n = [float(r["nota"]) for r in rs]
        print("%-16s %7.4f %7.4f %7.4f %2d %s"
              % (cond, st.mean(n), min(n), max(n), len(n),
                 "/".join(r["mejor_epoca"] for r in rs)))


def repartir():
    """Hace cada entrenamiento en un proceso hijo nuevo, hasta que no quede
    ninguno. Dentro de un mismo proceso, PyTorch no siempre devuelve la memoria
    de GPU del entrenamiento anterior y el siguiente dataset grande no cabe."""
    argv = [a for a in sys.argv[1:] if a != "--reanudar"]
    primera = [a for a in sys.argv[1:] if a == "--reanudar"]
    fallos = 0
    while True:
        r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__),
                            "--una"] + argv + primera).returncode
        primera = []
        if r == NADA_PENDIENTE:
            return
        fallos = fallos + 1 if r else 0
        if fallos >= 3:
            sys.exit("[dart_barrido] tres fallos seguidos: se para aquí")


def main():
    import torch
    import entrenar_nube as EN
    import escenarios as esc

    ap = fase3.construir_parser()
    ap.add_argument("--cada-checkpoint", dest="cada_checkpoint", type=int,
                    default=5)
    ap.add_argument("--cada-nota", dest="cada_nota", type=int, default=10)
    ap.add_argument("--tanda", type=int, default=11, choices=sorted(TANDAS),
                    help="11: ruido x cantidad; 12: más cantidad y más épocas")
    ap.add_argument("--una", action="store_true",
                    help="(interno) hacer un solo entrenamiento y salir")
    ap.set_defaults(salida=None, epocas=None)
    args = ap.parse_args()
    tanda = TANDAS[args.tanda]
    marca = "fase%d" % args.tanda
    args.salida = args.salida or tanda["carpeta"]
    args.epocas = args.epocas or tanda["epocas"]
    fase3.asegurar(args.salida)
    if args.resumen:
        resumen(args.salida, args.tanda)
        return
    if not args.una:
        repartir()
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

    pend = [(s,) + tarea for grupo in tanda["grupos"]
            for s in fase3.SEMILLAS for tarea in grupo]
    while pend:
        sin_datos = []
        for semilla, cid, ruido, cantidad, lr in pend:
            cond = nombre(ruido, cantidad, lr)
            clave = "%s_%s" % (cid, cond)
            if (clave, semilla) in da._hechas(args.salida):
                continue
            carpeta = preparar(ruido, cantidad, args.salida)
            if carpeta is None:              # la está generando otro proceso
                sin_datos.append((semilla, cid, ruido, cantidad, lr))
                continue
            if not fase3._reservar(args.salida, clave, semilla):
                continue
            nota_base = notas_base.get((cid, semilla), 0.0)
            try:
                datos = EN.Datos(carpeta, device, 1.0, None, en_cpu=args.en_cpu)
                args.lr_afinado = lr
                nota, ep_mejor, eps, segs = da.afinar(
                    datos, cid, clave, semilla, args, device, flotas, opts,
                    nota_base, marca=marca, liberar=True)
            except BaseException:
                # Sin la reserva, otro intento sigue desde su checkpoint.
                fase3._soltar(args.salida, clave, semilla)
                raise
            da._anotar(ruta_csv, dict(
                id_config=cid, condicion=cond, semilla=semilla,
                nota_base=round(nota_base, 5), nota=round(nota, 5),
                mejor_epoca=ep_mejor, epocas=eps, segundos=segs))
            etiqueta = "%s_s%d" % (clave, semilla)
            da.borrar_checkpoint(args.salida, etiqueta)
            print("[%s] %s: nota %.4f (base %.4f, época %s) · %.1f min"
                  % (marca, etiqueta, nota, nota_base, ep_mejor, segs / 60.0),
                  flush=True)
            return
        pend = sin_datos
        if pend:
            time.sleep(20)
    print("[%s] no queda nada por hacer en este proceso" % marca, flush=True)
    sys.exit(NADA_PENDIENTE)


if __name__ == "__main__":
    main()
