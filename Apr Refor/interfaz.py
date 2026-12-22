#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
La interfaz del proyecto, en una sola pantalla.

A la izquierda, los modelos (el más nuevo, el que se está viendo y los tres
mejores de cada tipo; los demás siguen en disco), con Hybrid A* como uno más, y los trabajos, que se empiezan y pausan con un
botón. A la derecha, el mapa y las condiciones del escenario.

Al elegir otro modelo se deja el escenario que se estaba viendo y se carga uno
nuevo con ese modelo al volante. Los modelos que vayan saliendo solo se añaden a
la lista, salvo que se marque «Pasar siempre al más reciente».

La red conduce en la CPU para no quitarle sitio al entrenamiento.

Uso: doble clic en interfaz.bat.
"""

import csv
import glob
import importlib.util
import os
import re
import time

import torch

import base
import nucleo

nucleo.SCALE = 28                 # píxeles por metro; antes de cargar el dibujo

# La interfaz del supervisado se llama gui.py en las dos carpetas: se carga por
# su ruta. De ella salen el dibujo, los escenarios guardados y los choques.
_spec = importlib.util.spec_from_file_location(
    "gui_nube", os.path.join(base.RAIZ_NUBE, "gui.py"))
NUBE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NUBE)

import evaluar_rl  # noqa: E402
import red  # noqa: E402
import trabajos  # noqa: E402
from mapa import Mapa  # noqa: E402

# Colores de sobra para flotas grandes (la interfaz limita la flota al número de
# colores). Se amplía la lista compartida, no una copia.
for _i in range(40 - len(nucleo.PALETA)):
    import colorsys
    _r = colorsys.hls_to_rgb((_i * 0.381966) % 1.0, 0.36 + 0.12 * (_i % 3), 0.62)
    nucleo.PALETA.append("#%02x%02x%02x" % tuple(int(255 * c) for c in _r))

# El planificador clásico guarda cada ruta en el dataset local; aquí solo se
# usa para comparar.
NUBE.GUI_LOCAL.guardar_dataset_supervisado = lambda *a, **k: 0


MODOS = (("Mínima suma de tiempos", "global"),
         ("Por prioridades", "prioridades"),
         ("Orden estricto", "secuencial"))
HYBRID = "hybrid"                 # identificador de Hybrid A* en la lista
MEJORES = 3                       # modelos de cada tipo que se quedan en la lista
RED_FASE12 = "2247d404"           # la arquitectura que llevan casi todos


class Cancelado(Exception):
    """Se ha pedido otra cosa mientras Hybrid A* calculaba."""


def numeros(texto):
    """«1, 2» → {1, 2}"""
    return {int(n) for n in re.findall(r"\d+", texto)}


# --------------------------------------------------------------------------- #
# Los modelos que hay
# --------------------------------------------------------------------------- #
def _csv(ruta):
    try:
        with open(ruta, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _fecha(ruta):
    try:
        return os.path.getmtime(ruta)
    except OSError:                       # lo acaban de sustituir o borrar
        return 0.0


def _nombre_rl(carpeta):
    m = re.fullmatch(r"(dart|cero)_s(\d+)", carpeta)
    if m:
        return "%s %d" % ({"dart": "Desde DART", "cero": "Desde cero"}[m[1]],
                          int(m[2]) + 1)
    return carpeta


def _nombre_sup(red_, dosis, semilla):
    """r1_c4_lr0.001 → «DART ×4, lr 0.001»: cuántas copias de ejemplos de
    recuperación vio y, si no es la de siempre, con qué ritmo aprendió."""
    m = re.fullmatch(r"r[\d.]+_c([\d.]+)(?:_lr(.+))?", dosis)
    t = "DART ×%s" % m[1] + (", lr %s" % m[2] if m[2] else "") if m else dosis
    if red_ != RED_FASE12:
        t += ", red " + red_[:4]
    return "Supervisado %s · %d" % (t, int(semilla) + 1)


def modelos():
    """[(fecha, ruta, nombre, nota, limpios, chocan)], el más nuevo primero.

    Las medidas salen de los CSV, sin abrir los modelos: son muchos y pesan."""
    def pct(x):
        return "%.0f %%" % float(x)
    fuera = []
    for d in glob.glob(os.path.join(base.MODELOS, "*", "historial")):
        carpeta = os.path.dirname(d)
        filas = {int(float(r["ajuste"])): r for r in
                 _csv(os.path.join(carpeta, "progreso.csv"))}
        nombre = _nombre_rl(os.path.basename(carpeta))
        for f in glob.glob(os.path.join(d, "a*.pt")):
            r = filas.get(int(os.path.basename(f)[1:-3]))
            if r:
                fuera.append((_fecha(f), f, "%s · %.0f h" % (
                    nombre, float(r["horas_veh"])), "%.3f" % float(r["nota"]),
                    pct(r["limpios"]), pct(r["chocan"])))
    for f in glob.glob(os.path.join(base.MODELOS, "busqueda_*", "p*",
                                    "mejor.pt")):
        filas = _csv(os.path.join(os.path.dirname(f), "progreso.csv"))
        if filas:
            r = max(filas, key=lambda r: float(r["nota"]))
            fuera.append((_fecha(f), f, "Búsqueda %d" % int(
                os.path.basename(os.path.dirname(f))[1:]),
                "%.3f" % float(r["nota"]), pct(r["limpios"]), pct(r["chocan"])))
    # Los supervisados de la última fase, que son el punto de partida.
    sup = os.path.join(base.MODELOS_NUBE, "fase12")
    notas = {(r["id_config"], r["condicion"], r["semilla"]): r["nota"]
             for f in glob.glob(os.path.join(sup, "fase10_t*.csv"))
             for r in _csv(f)}
    for f in glob.glob(os.path.join(sup, "mejor_*.pt")):
        m = re.fullmatch(r"mejor_([0-9a-f]+)_(.+)_s(\d+)\.pt",
                         os.path.basename(f))
        if m:
            nota = notas.get(m.groups())
            fuera.append((_fecha(f), f, _nombre_sup(*m.groups()),
                "%.3f" % float(nota) if nota else "…", "", ""))
    return sorted(fuera, reverse=True)


def escogidos(todos, viendo=None):
    """El más nuevo, el que se está viendo y los mejores de cada tipo (el tipo
    es el nombre sin sus números: «Supervisado», «Desde DART»…)."""
    por_tipo = {}
    for m in todos:
        if m[3] != "…":                   # aún sin nota: se está entrenando
            tipo = re.match(r"Supervisado|[^\d·]+", m[2])
            por_tipo.setdefault(tipo[0].strip() if tipo else m[2], []).append(m)
    quedan = {m[1] for ms in por_tipo.values() for m in
              sorted(ms, key=lambda m: float(m[3]), reverse=True)[:MEJORES]}
    quedan |= {m[1] for m in todos[:1]} | {viendo}
    return [m for m in todos if m[1] in quedan]


# --------------------------------------------------------------------------- #
# Ventana
# --------------------------------------------------------------------------- #
class App(NUBE.App):
    CADA_MIRADA = 3000            # ms entre comprobaciones de lo que hay nuevo

    def __init__(self, root):
        self._mapa_rl = Mapa("cpu")
        self._actor = self._actor_clave = None
        self._modelos, self._visto = [], None
        self._cancelar, self._pendiente = False, None
        self._ult_tick = 0.0
        super().__init__(root, os.path.join(base.MODELOS_NUBE, "politica.pt"))
        root.title("TDR")
        # Una sola pantalla: los avisos heredados van a la línea de estado.
        from tkinter import messagebox
        for f in ("showinfo", "showwarning", "showerror"):
            setattr(messagebox, f, self._aviso)
        self._refrescar_lista()
        self.opt.set("global")
        self.lista.selection_set(self._modelos[0][1] if self._modelos
                                 else HYBRID)
        root.after(self.CADA_MIRADA, self._mirar)

    # --------------------------------------------------------------- pantalla
    def _construir_ui(self):
        tk = self.tk
        from tkinter import font as tkfont, ttk
        S = nucleo.SCALE
        cont = ttk.Frame(self.root, padding=12)
        cont.grid()
        izq = ttk.Frame(cont)
        izq.grid(row=0, column=0, sticky="ns", padx=(0, 14))
        izq.rowconfigure(1, weight=1)
        der = ttk.Frame(cont)
        der.grid(row=0, column=1, sticky="n")

        # ---- modelos
        ttk.Label(izq, text="Modelos", font=("", 13, "bold")).grid(
            sticky="w", pady=(0, 4))
        marco = ttk.Frame(izq)
        marco.grid(row=1, sticky="nsew")
        marco.rowconfigure(0, weight=1)
        alto = max(18, tkfont.Font(font="TkDefaultFont").metrics("linespace")
                   + 8)
        ttk.Style().configure("Treeview", rowheight=alto)
        em = alto / 24.0
        cols = (("nota", "Nota", 56), ("limpios", "Limpios", 64),
                ("chocan", "Chocan", 64))
        self.lista = ttk.Treeview(marco, columns=[c[0] for c in cols],
                                  selectmode="browse", height=12)
        self.lista.heading("#0", text="Modelo", anchor="w")
        self.lista.column("#0", width=int(200 * em))
        for c, txt, w in cols:
            self.lista.heading(c, text=txt)
            self.lista.column(c, width=int(w * em), anchor="e")
        self.lista.grid(row=0, column=0, sticky="nsew")
        barra = ttk.Scrollbar(marco, command=self.lista.yview)
        barra.grid(row=0, column=1, sticky="ns")
        self.lista.configure(yscrollcommand=barra.set)
        self.lista.bind("<<TreeviewSelect>>", self._elegido)
        self.siempre = tk.BooleanVar(value=False)
        ttk.Checkbutton(izq, text="Pasar siempre al más reciente",
                        variable=self.siempre).grid(sticky="w", pady=(6, 0))

        # ---- trabajos
        ttk.Label(izq, text="Trabajos", font=("", 13, "bold")).grid(
            sticky="w", pady=(16, 2))
        m = ttk.Frame(izq)
        m.grid(sticky="ew")
        m.columnconfigure(0, weight=1)
        self.trabajos = {}
        for i, t in enumerate(trabajos.TRABAJOS):
            ttk.Label(m, text=t.nombre).grid(row=i, column=0, sticky="w")
            e = ttk.Label(m)
            e.grid(row=i, column=1, padx=10, sticky="e")
            b = ttk.Button(m, width=9, command=lambda t=t: self._alternar(t))
            b.grid(row=i, column=2, pady=1)
            self.trabajos[t.guion] = e, b

        # ---- mapa
        self.viendo = tk.StringVar()
        ttk.Label(der, textvariable=self.viendo, font=("", 13, "bold")).grid(
            sticky="w", pady=(0, 4))
        self.canvas = tk.Canvas(
            der, width=int(nucleo.W * S), height=int(nucleo.H * S),
            bg=nucleo.COL_FONDO, highlightthickness=0)
        self.canvas.grid()
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)
        self._cursor_info = None
        self.estado = tk.StringVar()
        ttk.Label(der, textvariable=self.estado, anchor="w", width=1).grid(
            sticky="ew", pady=(6, 8))

        # ---- condiciones
        f = ttk.Frame(der)
        f.grid(sticky="ew")
        ttk.Label(f, text="Vehículos").pack(side="left")
        self.e_num = ttk.Spinbox(f, from_=1, to=len(nucleo.PALETA), width=4)
        self.e_num.set(6)
        self.e_num.pack(side="left", padx=(6, 16))
        self.e_num.bind("<Return>",
                        lambda _e: self._pedir(self.otro_escenario))
        # Hybrid A* y las supervisadas tienen modos; las de refuerzo, grupos.
        self.f_modo = ttk.Frame(f)
        self.f_modo.pack(side="left")
        ttk.Label(self.f_modo, text="Preferencia").pack(side="left")
        self.opt = tk.StringVar(value="global")
        self.c_opt = ttk.Combobox(self.f_modo, state="readonly", width=24,
                                  values=[n for n, _ in MODOS])
        self.c_opt.pack(side="left", padx=6)
        self.c_opt.bind("<<ComboboxSelected>>", lambda _e: self.opt.set(
            MODOS[self.c_opt.current()][1]))
        for txt, orden in (
                ("Pausar / seguir", self._seguro(self.pausar)),
                ("Simular de nuevo", lambda: self._pedir(self.simular)),
                ("Otro escenario", lambda: self._pedir(self.otro_escenario))):
            ttk.Button(f, text=txt, command=orden).pack(side="right",
                                                        padx=(6, 0))

        self.f_grupos = g = ttk.Frame(der)
        g.grid(sticky="ew", pady=(6, 0))

        def campo(txt, val, ancho=6):
            ttk.Label(g, text=txt).pack(side="left")
            e = ttk.Entry(g, width=ancho)
            e.insert(0, val)
            e.pack(side="left", padx=(6, 16))
            return e
        self.e_abs = campo("Grupos absolutos (ambulancias…)", "1")
        self.e_alfa = campo("Parte individual, opcional (2=0.7 3=0.2)", "", 14)

        self.texto = tk.Text(der, height=6, width=1, wrap="none", undo=True,
                             font=("Consolas", 9), relief="flat", padx=6,
                             pady=4)
        self.texto.grid(sticky="ew", pady=(8, 0))

        # Lo que la interfaz heredada espera encontrar y aquí no se enseña.
        oculto = ttk.Frame(self.root)
        self.modo = tk.StringVar(value="aleatorio")
        self.motor = tk.StringVar(value="ia")
        self.e_dens, self.e_cand = ttk.Entry(oculto), ttk.Entry(oculto)
        self.e_dens.insert(0, "0.0")
        self.e_cand.insert(0, "12")
        self.calidad, self.calidad_txt = tk.IntVar(value=3), tk.StringVar()
        self._calidad_cambia()
        self.opt.trace_add("write", self._modo_cambiado)
        self._modo_cambiado()
        self._mostrar_preferencias()

    def _adaptar_interfaz_ia(self):
        pass

    def _crear_menu_nube(self):
        pass

    def _actualizar_titulo(self):
        pass

    def _modo_cambiado(self, *_):
        self.c_opt.current([v for _, v in MODOS].index(self.opt.get()))

    def _es_refuerzo(self):
        return bool(self._visto) and self._visto.startswith(base.MODELOS)

    def _mostrar_preferencias(self):
        if self._es_refuerzo():
            self.f_modo.pack_forget()
            self.f_grupos.grid()
        else:
            self.f_grupos.grid_remove()
            self.f_modo.pack(side="left", after=self.e_num)

    def _aviso(self, titulo="", mensaje="", **_):
        t = "%s: %s" % (titulo, " ".join(str(mensaje).split()))
        self.estado.set(t if len(t) <= 120 else t[:119] + "…")

    # ---------------------------------------------------------------- modelos
    def _refrescar_lista(self):
        """Pone al día la lista sin tocar lo que se está viendo."""
        nuevos = escogidos(modelos(), self._visto)
        if nuevos == self._modelos and self.lista.exists(HYBRID):
            return
        self._modelos = nuevos
        hay = {m[1] for m in nuevos} | {HYBRID}
        for iid in self.lista.get_children():
            if iid not in hay:
                self.lista.delete(iid)
        for i, (_, ruta, nombre, *datos) in enumerate(nuevos):
            if self.lista.exists(ruta):
                self.lista.item(ruta, text=nombre, values=datos)
                self.lista.move(ruta, "", i)
            else:
                self.lista.insert("", i, ruta, text=nombre, values=datos)
        if self.lista.exists(HYBRID):
            self.lista.move(HYBRID, "", "end")
        else:
            self.lista.insert("", "end", HYBRID, text="Hybrid A*")

    def _elegido(self, _=None):
        """Otro modelo: fuera el escenario actual, y uno nuevo con él."""
        sel = self.lista.selection()
        if not sel or sel[0] == self._visto:
            return
        if self._ocupado:
            self._pedir(self._elegido)
            return
        self._visto = sel[0]
        self.viendo.set(self.lista.item(sel[0], "text"))
        self.motor.set("clasico" if sel[0] == HYBRID else "ia")
        if sel[0] != HYBRID:
            self.modelo_pt = sel[0]
        self._mostrar_preferencias()
        self._seguro(self.otro_escenario)()

    def _mirar(self):
        """Cada pocos segundos: modelos nuevos y estado de los trabajos."""
        try:
            self._refrescar_lista()
            self._pintar_trabajos()
            acabado = (not self.reproduciendo
                       and self.frame >= len(self.frames) - 1)
            if (self.siempre.get() and self._modelos and acabado
                    and not self._ocupado
                    and self._modelos[0][1] != self._visto):
                self.lista.selection_set(self._modelos[0][1])
                self.lista.see(self._modelos[0][1])
            self.root.after(self.CADA_MIRADA, self._mirar)
        except self.tk.TclError:
            pass                                  # ventana cerrada

    def _cargar_actor(self):
        clave = self.modelo_pt, _fecha(self.modelo_pt)
        if self._actor is None or clave != self._actor_clave:
            self._actor = red.cargar(self.modelo_pt, "cpu")
            self._actor_clave = clave
        return self._actor

    # --------------------------------------------------------------- trabajos
    def _alternar(self, t):
        """El mismo botón empieza, pausa y continúa."""
        vivos = trabajos.procesos()
        if vivos[t.guion]:
            trabajos.pausar(t)
            self.estado.set("%s: en pausa. Seguirá desde el último guardado."
                            % t.nombre)
        else:
            otro = [o.nombre for o in trabajos.TRABAJOS
                    if o.grafica and vivos[o.guion]]
            if t.grafica and otro:
                self.estado.set("La gráfica la está usando «%s»: páusalo o "
                                "espera a que acabe." % otro[0])
                return
            trabajos.lanzar(t)
            self.estado.set("%s: en marcha. Sigue aunque cierres la ventana."
                            % t.nombre)
        self._pintar_trabajos()

    def _pintar_trabajos(self):
        vivos = trabajos.procesos()
        for t in trabajos.TRABAJOS:
            e, b = self.trabajos[t.guion]
            si = bool(vivos[t.guion])
            e.configure(text=t.avance(), foreground="#1a7f37" if si else "#777")
            b.configure(text="Pausar" if si else "Empezar")

    # ------------------------------------------------------------- escenarios
    def cargar_escenario(self, _indice):
        pass                      # se empieza con el modelo más reciente

    def _pedir(self, orden):
        """Hace lo pedido. Si Hybrid A* está calculando, que puede tardar
        minutos, primero lo cancela: manda lo último que se ha pulsado."""
        if self._ocupado:
            self._cancelar, self._pendiente = True, orden
        else:
            self._seguro(orden)()

    def _tick_plan(self, expand):
        # Diez veces por segundo basta: repintar más a menudo frena la búsqueda.
        if time.perf_counter() - self._ult_tick > 0.1:
            super()._tick_plan(expand)
            self._ult_tick = time.perf_counter()
        if self._cancelar:
            raise Cancelado

    def _evaluar_ordenes_paralelo(self, ordenes, reservas_base, max_exp):
        def progreso(texto):
            self.estado.set(texto)
            self.root.update()
        mejor = nucleo.evaluar_ordenes_hornadas(
            self.env, self.vehiculos, ordenes, reservas_base,
            int(self.calidad.get()), max_exp=max_exp, progreso=progreso,
            sigue_vivo=lambda: (not self._cancelar
                                and self.root.winfo_exists()))
        # Si se canceló justo al final, tampoco interesa ya el resultado.
        return None if self._cancelar else mejor

    def otro_escenario(self, *_):
        self._cargar("aleatorio")

    def simular(self):
        """El escenario de la caja de texto, tal y como esté escrito."""
        self._cargar("manual")

    def _cargar(self, modo):
        self.vehiculos = []
        self.modo.set(modo)
        self.generar_posiciones()
        # Con «aleatorio», Hybrid A* recolocaría a los que no encuentran ruta.
        self.modo.set("manual")
        if not self.vehiculos:
            return
        self._cancelar, self._pendiente = False, None
        try:
            self.calcular_y_simular()
        except Cancelado:
            pass
        finally:
            orden, self._pendiente = self._pendiente, None
            self._cancelar = False
            if orden:
                self.root.after(1, lambda: self._pedir(orden))

    # ------------------------------------------------------------- conducir
    def _alfas(self):
        """{grupo: parte individual} de lo escrito como «2=0.7 3=0,2»."""
        return {int(g): min(1.0, float(a.replace(",", "."))) for g, a in
                re.findall(r"(\d+)\s*=\s*(\d+(?:[.,]\d+)?)", self.e_alfa.get())}

    def _aplicar_resultado(self, *a, **k):
        if self._cancelar:
            return
        self._tocando = None
        super()._aplicar_resultado(*a, **k)

    def _calcular_ia(self):
        from tkinter import messagebox
        self._detener()
        self._ocupado = True
        try:
            self.estado.set("La red está conduciendo…")
            self.root.update()
            actor = self._cargar_actor()
            ini = time.perf_counter()
            evaluar_rl.conducir(actor, [self.vehiculos],
                                [None if self._es_refuerzo() else self.opt.get()],
                                self._mapa_rl, t_max=120.0, guardar=True,
                                absolutos=numeros(self.e_abs.get()),
                                alfas=self._alfas(), cada_choque=1)
            seg = time.perf_counter() - ini
        except Exception as e:                           # noqa: BLE001
            messagebox.showerror("Error al conducir",
                                 "%s: %s" % (type(e).__name__, e))
            return
        finally:
            self._ocupado = False
        vs = self.vehiculos
        self.frames = NUBE.construir_frames(vs)
        self._tocando = self._auditar_frames(
            (self.env.np_c, self.env.np_bb), (nucleo.W, nucleo.H))
        self.ruta_progresiva = True
        lleg = [v for v in vs if v.mision_ok]
        self.estado.set(
            "Llegan %d de %d · chocan %d · nota %.2f · última llegada %.1f s · "
            "calculado en %.1f s" % (
                len(lleg), len(vs), sum(v.choque for v in vs),
                sum(evaluar_rl.puntuar(v) for v in vs) / len(vs),
                max((v.t_llegada for v in lleg), default=0.0), seg))
        self._dibujar_estatico()
        self.frame = 0
        self.reproduciendo = True
        self._anim()


def main():
    torch.set_num_threads(4)
    try:                                   # texto nítido en pantallas densas
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    import tkinter as tk
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
