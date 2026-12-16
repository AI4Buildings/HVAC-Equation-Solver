#!/usr/bin/env python3
"""
Skizzen der Funktionsauswahl: Nußelt-Korrelationen, Sichtfaktoren, Wärmeübertrager.

Jede Skizze ist eine kleine Funktion, die mit gemeinsamen Bausteinen (Maßlinie, Strömungspfeile,
Flächenmarke, Hinweislinie, Winkelbogen ...) in ein Feld von 8 x 6 Einheiten zeichnet. Aus derselben
Beschreibung entstehen die Bilder für das helle und das dunkle Erscheinungsbild des Programms (PNG in
data/sketches/) und bei Bedarf Vektorgrafik (PDF, SVG) für Unterlagen.

Die Skizzen zeigen nur die Geometrie und die Formelzeichen der Argumente. Charakteristische Länge,
Gültigkeitsbereich und Quelle stehen im Katalog der Funktionen, nicht im Bild - dieselbe Skizze dient
mehreren Korrelationen.

Aufruf:  python3 sketches.py            erzeugt alle Bilder in data/sketches/
         python3 sketches.py Ordner     erzeugt sie dort, dazu Übersichtsblätter je Gruppe
"""
import math
import os
import sys
import textwrap

import matplotlib
import numpy as np

WIDTH, HEIGHT = 8.0, 6.0                # Zeichenfeld jeder Skizze (Seitenverhältnis 4 : 3)
IMAGE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sketches")

# Farben: Hintergrund wie das Eingabefeld des Programms (main.COLORS["bg_input"]); Sichtfaktoren: Fläche 1
# hellrot (die warme, strahlende Fläche), Fläche 2 blau - phi_12 ist der Anteil von 1 nach 2, und Strahlung
# vom Warmen zum Kalten liest sich am leichtesten; Strömung blau, Wärme und Erdbeschleunigung rot
THEMES = {
    "light": dict(bg="#ffffff", frame="#eef0f4", ink="#111111", dim="#333333", faint="#8a8f99",
                  body="#d4d7dc", s1="#f6bcb6", s2="#bcd6f0", s3="#d4d7dc", flow="#1d4ed8", hot="#c62828",
                  cold="#1d4ed8", grav="#c62828"),
    "dark": dict(bg="#0f0f1a", frame="#16213e", ink="#eaeaea", dim="#c9ced6", faint="#7d8794",
                 body="#4b5265", s1="#9c4040", s2="#2c5f96", s3="#4b5265", flow="#60a5fa", hot="#f87171",
                 cold="#60a5fa", grav="#f87171"),
}

DASHED = (0, (4, 3))
DOTTED = (0, (3, 3))
T_S, T_INF, W_INF = r"$T_S$", r"$T_\infty$", r"$w_\infty$"
C_MIN, C_MAX = r"$\dot{C}_{min}$", r"$\dot{C}_{max}$"      # kleinerer / größerer Wärmekapazitätsstrom

SKETCHES = {}                           # Name -> Zeichenfunktion (mit Attribut .title)


def sketch(title):
    """Trägt eine Zeichenfunktion unter ihrem Namen ein."""
    def register(function):
        function.title = title
        SKETCHES[function.__name__] = function
        return function
    return register


def _pyplot():
    """matplotlib ohne Fenster; Formelzeichen kursiv mit Serifen (wie in Lehrbüchern)."""
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    return plt


_RC = {"mathtext.fontset": "stix", "font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42}


class Sketch:
    """Zeichenfläche einer Skizze mit den gemeinsamen Bausteinen."""

    def __init__(self, ax, theme):
        self.ax, self.c = ax, THEMES[theme]
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(0, HEIGHT)
        ax.set_aspect("equal")
        ax.axis("off")
        self.rect(0, 0, WIDTH, HEIGHT, fc=self.c["bg"], lw=0, z=0)

    # --- Grundformen ---
    def line(self, points, color=None, lw=1.2, ls: object = "-", z=4.0):
        xs, ys = zip(*points)
        self.ax.plot(xs, ys, color=color or self.c["ink"], lw=lw, ls=ls, zorder=z,
                     solid_capstyle="round", dash_capstyle="round")

    def rect(self, x, y, w, h, fc=None, ec=None, lw=1.2, hatch=None, z=3.0):
        self.poly([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=fc, ec=ec, lw=lw, hatch=hatch, z=z)

    def poly(self, points, fc=None, ec=None, lw=1.2, alpha=1.0, hatch=None, z=3.0):
        from matplotlib.patches import Polygon
        points = [tuple(p) for p in points]
        if hatch:                           # Schraffur in blasser Farbe, Umriss darüber
            self.ax.add_patch(Polygon(points, closed=True, fc=fc or self.c["body"], ec=self.c["faint"],
                                      lw=0, hatch=hatch, zorder=z))
            fc = "none"
        self.ax.add_patch(Polygon(points, closed=True, fc=fc or self.c["body"],
                                  ec=(ec or self.c["ink"]) if lw else "none", lw=lw, alpha=alpha,
                                  zorder=z + 0.1, joinstyle="round"))

    def circle(self, x, y, r, fc=None, ec=None, lw=1.2, z=3.0):
        self.ellipse(x, y, 2 * r, 2 * r, fc=fc, ec=ec, lw=lw, z=z)

    def ellipse(self, x, y, w, h, fc=None, ec=None, lw=1.2, ls: object = "-", z=3.0):
        from matplotlib.patches import Ellipse
        self.ax.add_patch(Ellipse((x, y), w, h, fc=fc or self.c["body"], ec=(ec or self.c["ink"]) if lw else "none",
                                  lw=lw, ls=ls, zorder=z))

    def dot(self, x, y, r=0.05):
        self.circle(x, y, r, fc=self.c["ink"], lw=0, z=7)

    def text(self, x, y, s, size=13, color=None, ha="center", va="center", bg=False, z=9.0):
        box = dict(fc=self.c["bg"], ec="none", pad=1.2) if bg else None
        self.ax.text(x, y, s, fontsize=size, color=color or self.c["ink"], ha=ha, va=va, zorder=z, bbox=box)

    def arrow(self, p0, p1, color=None, lw=1.1, both=False, scale=9.0, z=6.0):
        from matplotlib.patches import FancyArrowPatch
        self.ax.add_patch(FancyArrowPatch(tuple(p0), tuple(p1), arrowstyle="<|-|>" if both else "-|>",
                                          mutation_scale=scale, lw=lw, color=color or self.c["ink"],
                                          shrinkA=0, shrinkB=0, zorder=z))

    def block_arrow(self, p0, p1, color, scale=16.0, z=6.0):
        """Dicker Pfeil (Strömung, Wärmestrom)."""
        from matplotlib.patches import FancyArrowPatch
        self.ax.add_patch(FancyArrowPatch(
            tuple(p0), tuple(p1), arrowstyle="simple,head_length=0.55,head_width=0.6,tail_width=0.24",
            mutation_scale=scale, fc=color, ec="none", shrinkA=0, shrinkB=0, zorder=z))

    # --- Bausteine ---
    def dim(self, p0, p1, label, side=1, off=0.5, size=13, ext=True, outside=False, label_off=0.0):
        """Maßlinie zwischen zwei Punkten, um `off` zur Seite gerückt, mit Maßhilfslinien und Maßbuchstabe.

        side: +1 links der Richtung p0 -> p1, -1 rechts davon.
        outside: Pfeile von außen (kleine Maße), der Buchstabe steht dann vor dem ersten Punkt.
        label_off: Buchstabe um diesen Betrag neben statt auf der Maßlinie.
        """
        p0, p1 = np.array(p0, float), np.array(p1, float)
        t = (p1 - p0) / np.hypot(*(p1 - p0))
        n = np.array([-t[1], t[0]]) * side
        a, b = p0 + n * off, p1 + n * off
        if ext and off:
            for p, q in ((p0, a), (p1, b)):
                self.line([p + n * 0.08, q + n * 0.12], color=self.c["dim"], lw=0.7)
        if outside:
            self.arrow(a - t * 0.45, a, color=self.c["dim"], lw=0.8, scale=8)
            self.arrow(b + t * 0.45, b, color=self.c["dim"], lw=0.8, scale=8)
            self.line([a, b], color=self.c["dim"], lw=0.8)
            m = a - t * 0.7
        else:
            self.arrow(a, b, color=self.c["dim"], lw=0.8, both=True, scale=8)
            m = (a + b) / 2 + n * label_off
        self.text(m[0], m[1], label, size=size, bg=not (outside or label_off))

    def radius(self, centre, tip, label, side=1, at=0.55, size=13):
        """Radius als Pfeil vom Mittelpunkt zur Fläche, Buchstabe daneben."""
        centre, tip = np.array(centre, float), np.array(tip, float)
        t = (tip - centre) / np.hypot(*(tip - centre))
        n = np.array([-t[1], t[0]]) * side
        self.dot(*centre, r=0.04)
        self.arrow(centre, tip, color=self.c["dim"], lw=0.8, scale=8)
        m = centre + (tip - centre) * at + n * 0.3
        self.text(m[0], m[1], label, size=size)

    def tag(self, x, y, number, fc, size=10):
        """Nummer einer Fläche im Kreis."""
        self.ax.text(x, y, str(number), fontsize=size, color=self.c["ink"], ha="center", va="center", zorder=10,
                     bbox=dict(boxstyle="circle,pad=0.25", fc=fc, ec=self.c["ink"], lw=0.9))

    def leader(self, s, text_xy, tip_xy, size=13):
        """Beschriftung mit Hinweislinie und Punkt auf der bezeichneten Fläche."""
        self.line([text_xy, tip_xy], lw=0.8, z=7)
        self.dot(*tip_xy, r=0.045)
        right = text_xy[0] >= tip_xy[0]
        self.text(text_xy[0] + (0.08 if right else -0.08), text_xy[1] + 0.2, s, size=size,
                  ha="left" if right else "right")

    def arc(self, centre, r, a0, a1, label=None, size=13, label_r=None):
        """Winkelbogen von a0 nach a1 (Grad, gegen den Uhrzeigersinn) mit Buchstabe in der Mitte."""
        ts = np.radians(np.linspace(a0, a1, 48))
        points = [(centre[0] + r * math.cos(t), centre[1] + r * math.sin(t)) for t in ts]
        self.line(points[2:-2], color=self.c["dim"], lw=0.8, z=6)
        self.arrow(points[-4], points[-1], color=self.c["dim"], lw=0.8, scale=7)
        self.arrow(points[3], points[0], color=self.c["dim"], lw=0.8, scale=7)
        if label:
            tm, rl = math.radians((a0 + a1) / 2), label_r if label_r is not None else r + 0.3
            self.text(centre[0] + rl * math.cos(tm), centre[1] + rl * math.sin(tm), label, size=size)

    def right_angle(self, corner, d1, d2, size=0.26):
        """Zeichen für den rechten Winkel an einer Ecke (zwei Richtungen)."""
        c, d1, d2 = (np.array(v, float) for v in (corner, d1, d2))
        d1, d2 = d1 / np.hypot(*d1) * size, d2 / np.hypot(*d2) * size
        self.line([c + d1, c + d1 + d2, c + d2], color=self.c["dim"], lw=0.7, z=6)

    def flow(self, x0, x1, ys, labels=(W_INF, T_INF), label_x=None):
        """Anströmung: parallele Pfeile, Beschriftung links davon."""
        for y in ys:
            self.block_arrow((x0, y), (x1, y), self.c["flow"])
        y_mid, step = (min(ys) + max(ys)) / 2, 0.62
        for i, s in enumerate(labels):
            y = y_mid + step * ((len(labels) - 1) / 2 - i)
            self.text(label_x if label_x is not None else x0 - 0.5, y, s)

    def heat(self, p0, p1, lw=1.4, scale=10.0):
        """Dünner roter Pfeil: Wärmeabgabe einer Fläche, Auftrieb."""
        self.arrow(p0, p1, color=self.c["hot"], lw=lw, scale=scale)

    def gravity(self, x, y, length=1.1):
        self.arrow((x, y), (x, y - length), color=self.c["grav"], lw=1.6, scale=12)
        self.text(x + 0.28, y - length / 2, r"$g$", color=self.c["grav"], size=14)

    def centerline(self, p0, p1):
        self.line([p0, p1], color=self.c["dim"], lw=0.7, ls=(0, (9, 3, 1.5, 3)))

    def upright_cylinder(self, x, y0, y1, d, fc=None):
        """Stehender Zylinder in der Ansicht (Mantel mit angedeuteten Deckflächen)."""
        cap = 0.3 * d
        self.ellipse(x, y0, d, cap, fc=fc, z=2.8)
        self.rect(x - d / 2, y0, d, y1 - y0, fc=fc, lw=0, z=2.9)
        for xe in (x - d / 2, x + d / 2):
            self.line([(xe, y0), (xe, y1)], z=3.3)
        self.ellipse(x, y1, d, cap, fc=fc, z=3.2)


def _quad(o, u, n, a0, a1, b0, b1):
    """Viereck o + a*u + b*n für a0 <= a <= a1, b0 <= b <= b1 (gedrehte Rechtecke)."""
    o, u, n = (np.asarray(v, float) for v in (o, u, n))
    return [tuple(o + a * u + b * n) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]


def _oblique(origin, angle=32.0, depth=0.62):
    """Schiefe Parallelprojektion (x nach rechts, y nach hinten, z nach oben)."""
    cx, cy = depth * math.cos(math.radians(angle)), depth * math.sin(math.radians(angle))
    return lambda x, y, z: (origin[0] + x + cx * y, origin[1] + z + cy * y)


# =====================================================================================================
# Nußelt-Korrelationen: erzwungene Konvektion
# =====================================================================================================

@sketch("Flat plate in parallel flow")
def nu_plate(k):
    k.flow(1.25, 2.3, [2.6, 3.0, 3.4, 3.8, 4.2])
    k.rect(2.9, 2.7, 4.3, 0.3)
    xs = np.linspace(2.9, 7.2, 60)                                  # Grenzschicht, angedeutet
    k.line(zip(xs, 3.0 + 0.75 * np.sqrt((xs - 2.9) / 4.3)), color=k.c["faint"], lw=0.9, ls=DASHED)
    k.leader(T_S, (5.5, 4.6), (5.0, 3.0))
    k.dim((2.9, 2.7), (7.2, 2.7), r"$L$", side=-1, off=0.75)


@sketch("Flat plate with unheated starting length")
def nu_plate_unheated_start(k):
    k.flow(1.15, 2.15, [2.9, 3.3, 3.7, 4.1, 4.5])
    x0, x1, x2, y = 2.6, 4.3, 7.3, 3.1
    k.rect(x0, y, x1 - x0, 0.3, fc=k.c["bg"])                       # unbeheizter Anlauf
    k.rect(x1, y, x2 - x1, 0.3)
    xs = np.linspace(x0, x2, 60)
    k.line(zip(xs, y + 0.3 + 0.8 * np.sqrt((xs - x0) / (x2 - x0))), color=k.c["faint"], lw=0.9, ls=DASHED)
    k.leader(T_S, (6.2, 5.0), (5.8, y + 0.3))
    k.dim((x1, y), (x2, y), r"$L_0$", side=-1, off=0.65)
    k.dim((x0, y), (x2, y), r"$L$", side=-1, off=1.45)


@sketch("Cylinder in cross flow")
def nu_cylinder_cross(k):
    k.flow(1.25, 2.3, [2.2, 2.65, 3.1, 3.55, 4.0])
    k.circle(4.9, 3.1, 1.05)
    k.centerline((3.55, 3.1), (6.25, 3.1))
    k.centerline((4.9, 1.8), (4.9, 4.4))
    k.leader(T_S, (6.35, 4.45), (4.9 + 1.05 * math.cos(0.9), 3.1 + 1.05 * math.sin(0.9)))
    k.dim((3.85, 3.1), (5.95, 3.1), r"$D$", side=-1, off=1.75)


@sketch("Cylinder in inclined flow")
def nu_cylinder_inclined(k):
    phi = math.radians(55)
    d = np.array([math.sin(phi), -math.cos(phi)])                   # Strömungsrichtung
    n = np.array([-d[1], d[0]])
    for i in range(5):
        tail = np.array([1.25, 2.85]) + i * 0.42 * n
        k.block_arrow(tail, tail + 1.15 * d, k.c["flow"])
    k.text(0.75, 3.95, W_INF)
    k.text(0.75, 3.4, T_INF)
    k.upright_cylinder(5.0, 1.25, 4.0, 1.0)
    k.centerline((5.0, 0.8), (5.0, 5.55))
    apex = np.array([5.0, 4.4])
    k.line([apex, apex - 1.65 * d], color=k.c["dim"], lw=0.7)       # Richtung der Anströmung
    k.arc(apex, 0.85, 90, 90 + math.degrees(phi), r"$\varphi$")
    k.leader(T_S, (6.5, 3.3), (5.5, 2.8))
    k.dim((4.5, 1.25), (5.5, 1.25), r"$D$", side=-1, off=0.6)


@sketch("Sphere in a flow")
def nu_sphere(k):
    k.flow(1.25, 2.3, [2.2, 2.65, 3.1, 3.55, 4.0])
    k.circle(4.9, 3.1, 1.05)
    k.ellipse(4.9, 3.1, 2.1, 0.6, fc="none", ec=k.c["faint"], lw=0.9, ls=DASHED, z=3.5)
    k.leader(T_S, (6.35, 4.45), (4.9 + 1.05 * math.cos(0.9), 3.1 + 1.05 * math.sin(0.9)))
    k.dim((3.85, 3.1), (5.95, 3.1), r"$D$", side=-1, off=1.75)


def _pipe(k, heat_flux):
    k.rect(2.2, 3.85, 4.9, 0.32, hatch="////")
    k.rect(2.2, 2.03, 4.9, 0.32, hatch="////")
    k.centerline((1.7, 3.1), (7.5, 3.1))
    k.block_arrow((0.75, 3.1), (2.0, 3.1), k.c["flow"])
    k.text(1.3, 3.55, r"$w$")
    k.dim((6.1, 2.35), (6.1, 3.85), r"$d$", off=0.0, ext=False)
    k.dim((2.2, 2.03), (7.1, 2.03), r"$L$", side=-1, off=0.75)
    if heat_flux:
        for x in (3.0, 4.0, 5.0):
            k.heat((x, 5.1), (x, 4.24))
        k.text(5.75, 4.75, r"$\dot{q}_S$")
    else:
        k.leader(T_S, (4.6, 4.95), (4.05, 3.85))


@sketch("Pipe flow, constant wall temperature")
def nu_pipe(k):
    _pipe(k, heat_flux=False)


@sketch("Pipe flow, constant heat flux")
def nu_pipe_q(k):
    _pipe(k, heat_flux=True)


# =====================================================================================================
# Nußelt-Korrelationen: freie Konvektion an Körpern
# =====================================================================================================

@sketch("Vertical wall")
def nu_free_vertical_plate(k):
    k.rect(3.0, 0.9, 0.55, 4.3)
    ys = np.linspace(0.9, 5.2, 60)                                  # Grenzschicht
    k.line(zip(3.55 + 0.95 * ((ys - 0.9) / 4.3) ** 0.4, ys), color=k.c["faint"], lw=0.9, ls=DASHED)
    for y in (2.2, 3.4, 4.6):                                       # Auftriebsströmung an der Wand
        k.arrow((3.75, y - 0.35), (3.75, y + 0.2), color=k.c["flow"], lw=1.3, scale=9)
    k.leader(T_S, (2.35, 4.25), (3.0, 3.75))
    k.text(5.6, 2.0, T_INF)
    k.gravity(6.5, 4.8)
    k.dim((3.0, 0.9), (3.0, 5.2), r"$H$", side=1, off=1.65)


@sketch("Vertical cylinder")
def nu_free_vertical_cylinder(k):
    k.upright_cylinder(4.0, 1.2, 5.0, 0.9)
    k.centerline((4.0, 0.75), (4.0, 5.55))
    for y in (2.4, 3.5, 4.6):
        k.arrow((4.68, y - 0.35), (4.68, y + 0.2), color=k.c["flow"], lw=1.3, scale=9)
    k.leader(T_S, (2.75, 4.3), (3.55, 3.8))
    k.text(6.0, 2.2, T_INF)
    k.gravity(6.9, 4.9)
    k.dim((3.55, 1.2), (3.55, 5.0), r"$H$", side=1, off=1.75)
    k.dim((3.55, 1.2), (4.45, 1.2), r"$D$", side=-1, off=0.6, outside=True)


def _inclined_plate(k, upward):
    """Geneigte Platte; gamma gegen die Lotrechte. upward: Wärmeabgabe an der Oberseite."""
    gamma = 38.0
    g = math.radians(gamma)
    u, n = np.array([-math.sin(g), math.cos(g)]), np.array([math.cos(g), math.sin(g)])
    foot, length, th = np.array([5.55, 1.6]), 4.0, 0.42             # Oberseite: foot + s*u
    k.poly(_quad(foot, u, n, 0, length, -th, 0))
    if upward:
        k.centerline(foot, foot + (0, 2.5))                         # Lotrechte am unteren Ende
        k.arc(foot, 1.5, 90, 90 + gamma, r"$\gamma$")
        for s in (2.3, 3.1):
            a = foot + s * u
            k.heat(a + 0.1 * n, a + 0.95 * n)
        tip = foot + 3.75 * u
        k.leader(T_S, tip + (0.35, 0.75), tip)
        k.dim(foot - th * n, foot - th * n + length * u, r"$L$", side=1, off=0.55)
    else:
        top = foot + length * u - th * n
        k.centerline(top, top - (0, 2.5))                           # Lotrechte am oberen Ende
        k.arc(top, 1.5, 270, 270 + gamma, r"$\gamma$")
        for s in (0.7, 1.5):
            a = foot + s * u - th * n
            k.heat(a - 0.1 * n, a - 0.95 * n)
        tip = foot + 0.25 * u - th * n
        k.leader(T_S, tip + (-0.55, -0.75), tip)
        k.dim(foot, foot + length * u, r"$L$", side=-1, off=0.55)
    k.gravity(7.3, 4.9)


@sketch("Inclined wall, heated side facing up")
def nu_free_inclined_up(k):
    _inclined_plate(k, upward=True)


@sketch("Inclined wall, heated side facing down")
def nu_free_inclined_down(k):
    _inclined_plate(k, upward=False)


def _horizontal_plate(k, upward):
    k.rect(2.2, 2.85, 4.0, 0.35)
    if upward:
        for x in (2.9, 3.8, 4.7):
            k.heat((x, 3.3), (x, 4.15))
        k.leader(T_S, (6.6, 4.1), (5.7, 3.2))
        k.gravity(7.2, 2.7)
        k.text(1.4, 2.2, T_INF)
    else:
        for x in (2.9, 3.8, 4.7):
            k.heat((x, 2.75), (x, 1.9))
        k.leader(T_S, (6.6, 1.9), (5.7, 2.85))
        k.gravity(7.2, 5.0)
        k.text(1.4, 4.1, T_INF)


@sketch("Horizontal plate, heated side facing up")
def nu_free_horizontal_up(k):
    _horizontal_plate(k, upward=True)


@sketch("Horizontal plate, heated side facing down")
def nu_free_horizontal_down(k):
    _horizontal_plate(k, upward=False)


def _free_round(k, sphere):
    k.circle(4.0, 3.1, 1.1)
    if sphere:
        k.ellipse(4.0, 3.1, 2.2, 0.62, fc="none", ec=k.c["faint"], lw=0.9, ls=DASHED, z=3.5)
    else:
        k.centerline((2.6, 3.1), (5.4, 3.1))
        k.centerline((4.0, 1.7), (4.0, 4.5))
    k.leader(T_S, (5.55, 4.55), (4.0 + 1.1 * math.cos(0.8), 3.1 + 1.1 * math.sin(0.8)))
    k.text(6.1, 2.1, T_INF)
    k.gravity(7.0, 4.9)
    k.dim((4.0, 2.0), (4.0, 4.2), r"$D$", side=1, off=1.75)


@sketch("Horizontal cylinder")
def nu_free_horizontal_cylinder(k):
    _free_round(k, sphere=False)


@sketch("Sphere")
def nu_free_sphere(k):
    _free_round(k, sphere=True)


@sketch("Cube")
def nu_free_cube(k):
    p, a = _oblique((2.75, 1.45), angle=30, depth=0.5), 2.3
    k.poly([p(0, 0, 0), p(a, 0, 0), p(a, 0, a), p(0, 0, a)])
    k.poly([p(0, 0, a), p(a, 0, a), p(a, a, a), p(0, a, a)], alpha=0.55)
    k.poly([p(a, 0, 0), p(a, a, 0), p(a, a, a), p(a, 0, a)], alpha=0.8)
    k.leader(T_S, (1.9, 4.45), p(0.55, 0, a - 0.5))
    k.text(1.5, 2.0, T_INF)
    k.gravity(7.1, 4.6)


# =====================================================================================================
# Nußelt-Korrelationen: freie Konvektion in Schichten, Mischkonvektion
# =====================================================================================================

@sketch("Horizontal layer, heated from below")
def nu_layer_horizontal(k):
    x0, x1, y0, y1, t = 2.2, 5.8, 2.45, 3.55, 0.22
    k.rect(x0 - 0.4, y0 - t, 0.4, y1 - y0 + 2 * t, hatch="////")   # adiabate Seitenwände
    k.rect(x1, y0 - t, 0.4, y1 - y0 + 2 * t, hatch="////")
    k.rect(x0, y0 - t, x1 - x0, t)
    k.rect(x0, y1, x1 - x0, t)
    k.dim((5.0, y0), (5.0, y1), r"$s$", off=0.0, ext=False)
    k.block_arrow((3.2, y0 + 0.12), (3.2, y1 - 0.12), k.c["hot"], scale=13)
    k.text(3.75, 3.0, r"$\dot{Q}$", color=k.c["hot"])
    k.leader(r"$T_{S,1}$", (3.0, 1.2), (3.7, y0 - t / 2))
    k.leader(r"$T_{S,2}$", (4.6, 4.55), (4.1, y1 + t / 2))
    k.gravity(7.2, 3.6)


def _inclined_layer(k, from_horizontal=False):
    """Geneigte Schicht; gamma gegen die Lotrechte bzw. beta gegen die Waagrechte."""
    gamma = 42.0
    g = math.radians(gamma)
    u, n = np.array([-math.sin(g), math.cos(g)]), np.array([math.cos(g), math.sin(g)])
    o, length, s, t = np.array([4.75, 1.2]), 3.8, 0.95, 0.2        # o: unteres Ende, Innenseite der warmen Platte
    k.poly(_quad(o, u, n, -0.3, 0, -t, s + t), hatch="////")       # adiabate Stirnseiten
    k.poly(_quad(o, u, n, length, length + 0.3, -t, s + t), hatch="////")
    k.poly(_quad(o, u, n, 0, length, -t, 0))
    k.poly(_quad(o, u, n, 0, length, s, s + t))
    a = o + 2.95 * u
    k.dim(a, a + s * n, r"$s$", off=0.0, ext=False)
    a = o + 1.55 * u
    k.block_arrow(a + 0.12 * n, a + (s - 0.12) * n, k.c["hot"], scale=13)
    q = o + 2.2 * u + 0.5 * s * n
    k.text(q[0], q[1], r"$\dot{Q}$", color=k.c["hot"])
    tip = o + (3.3 if from_horizontal else 2.3) * u - 0.5 * t * n
    k.leader(r"$T_{S,1}$", tip + (-0.9, -0.3 if from_horizontal else -0.55), tip)
    tip = o + 3.3 * u + (s + 0.5 * t) * n
    k.leader(r"$T_{S,2}$", tip + (0.45, 0.7), tip)
    if from_horizontal:
        corner = o - 0.3 * u - t * n                                # untere Ecke an der warmen Platte
        k.centerline(corner, corner + (-2.7, 0))
        k.arc(corner, 1.5, 90 + gamma, 180, r"$\beta$")
    else:
        corner = o - 0.3 * u + (s + t) * n                          # untere Ecke an der kalten Platte
        k.centerline(corner, corner + (0, 2.6))
        k.arc(corner, 1.45, 90, 90 + gamma, r"$\gamma$")
    k.gravity(7.4, 4.4)


@sketch("Inclined layer, heated from below")
def nu_layer_inclined(k):
    _inclined_layer(k)


@sketch("Inclined air layer (angle from horizontal)")
def nu_layer_inclined_beta(k):
    _inclined_layer(k, from_horizontal=True)


@sketch("Vertical layer")
def nu_layer_vertical(k):
    x0, x1, y0, y1, t = 3.3, 4.5, 1.3, 4.9, 0.22
    k.rect(x0 - t, y0 - 0.35, x1 - x0 + 2 * t, 0.35, hatch="////")  # adiabate Boden- und Deckplatte
    k.rect(x0 - t, y1, x1 - x0 + 2 * t, 0.35, hatch="////")
    k.rect(x0 - t, y0, t, y1 - y0)
    k.rect(x1, y0, t, y1 - y0)
    k.dim((x0, 1.85), (x1, 1.85), r"$s$", off=0.0, ext=False)
    k.block_arrow((x1 - 0.12, 3.5), (x0 + 0.12, 3.5), k.c["hot"], scale=13)
    k.text(3.9, 3.95, r"$\dot{Q}$", color=k.c["hot"])
    k.leader(r"$T_{S,1}$", (5.35, 4.35), (x1 + t / 2, 4.0))
    k.leader(r"$T_{S,2}$", (2.35, 4.3), (x0 - t / 2, 3.9))
    k.dim((x0 - t, y0), (x0 - t, y1), r"$h$", side=1, off=1.9)
    k.gravity(7.2, 4.9)


def _mixed(k, aiding):
    k.rect(3.2, 0.9, 0.5, 4.3)
    for y in (1.9, 3.1, 4.3):                                       # Auftrieb an der warmen Wand
        k.heat((3.92, y - 0.35), (3.92, y + 0.3))
    for x in (4.9, 5.5, 6.1):                                       # erzwungene Strömung
        k.block_arrow((x, 2.2), (x, 3.9), k.c["flow"]) if aiding else k.block_arrow((x, 3.9), (x, 2.2), k.c["flow"])
    k.text(5.5, 1.7, W_INF)
    k.text(5.5, 4.45, T_INF)
    k.leader(T_S, (2.3, 4.3), (3.2, 3.8))
    k.gravity(7.3, 4.9)


@sketch("Mixed convection, aiding flow")
def nu_mixed_aiding(k):
    _mixed(k, aiding=True)


@sketch("Mixed convection, opposing flow")
def nu_mixed_opposing(k):
    _mixed(k, aiding=False)


# =====================================================================================================
# Sichtfaktoren (Fläche 1 blau, Fläche 2 hellrot; der Wert gilt von 1 nach 2)
# =====================================================================================================

@sketch("Coaxial parallel disks")
def vf_disks_coaxial(k):
    k.line([(0.9, 3.0), (7.1, 3.0)], color=k.c["faint"], lw=0.8, ls=DOTTED, z=2)
    k.ellipse(2.4, 3.0, 1.5, 3.6, fc=k.c["s1"])
    k.ellipse(5.8, 3.0, 1.0, 2.4, fc=k.c["s2"])
    k.radius((2.4, 3.0), (2.4 + 0.75 * math.cos(1.2), 3.0 + 1.8 * math.sin(1.2)), r"$R_1$", side=1, at=0.6)
    k.radius((5.8, 3.0), (5.8 + 0.5 * math.cos(1.2), 3.0 + 1.2 * math.sin(1.2)), r"$R_2$", side=-1, at=1.2)
    for x, y in ((2.4, 4.8), (5.8, 4.2)):
        k.line([(x, y + 0.08), (x, 5.52)], color=k.c["dim"], lw=0.7)
    k.dim((2.4, 5.4), (5.8, 5.4), r"$L$", off=0.0, ext=False)
    k.tag(2.4, 1.75, 1, k.c["s1"])
    k.tag(5.8, 2.25, 2, k.c["s2"])


@sketch("Parallel rectangles of equal size")
def vf_rectangles_parallel(k):
    p, (a, b, h) = _oblique((1.3, 1.25)), (3.9, 2.9, 2.2)
    bottom = [p(0, 0, 0), p(a, 0, 0), p(a, b, 0), p(0, b, 0)]
    top = [p(0, 0, h), p(a, 0, h), p(a, b, h), p(0, b, h)]
    k.poly(bottom, fc=k.c["s1"], z=2)
    k.line([bottom[3], top[3]], color=k.c["faint"], lw=0.8, ls=DOTTED, z=2.5)      # verdeckte Kante
    k.poly(top, fc=k.c["s2"], alpha=0.93, z=3)
    for i in (0, 1, 2):
        k.line([bottom[i], top[i]], color=k.c["dim"], lw=0.8, z=3.5)
    k.tag(*p(a - 0.45, 0.45, 0), 1, k.c["s1"])
    k.tag(*p(a - 0.45, 0.45, h), 2, k.c["s2"])
    k.dim(bottom[0], bottom[1], r"$x$", side=-1, off=0.5)
    k.dim(bottom[1], bottom[2], r"$y$", side=-1, off=0.5)
    k.dim(bottom[2], top[2], r"$L$", side=-1, off=0.55)


@sketch("Perpendicular rectangles with a common edge")
def vf_rectangles_perpendicular(k):
    p, (a, b, c) = _oblique((1.2, 1.05)), (3.9, 3.0, 2.4)
    floor = [p(0, 0, 0), p(a, 0, 0), p(a, b, 0), p(0, b, 0)]
    wall = [p(0, b, 0), p(a, b, 0), p(a, b, c), p(0, b, c)]
    k.poly(floor, fc=k.c["s1"], z=2)
    k.poly(wall, fc=k.c["s2"], z=3)
    k.right_angle(wall[0], (0, 1), np.array(floor[0]) - np.array(floor[3]), size=0.32)
    k.tag(*p(a - 0.5, 0.5, 0), 1, k.c["s1"])
    k.tag(*p(a - 0.5, b, c - 0.45), 2, k.c["s2"])
    k.dim(floor[0], floor[1], r"$x$", side=-1, off=0.5)
    k.dim(floor[1], floor[2], r"$y$", side=-1, off=0.5)
    k.dim(wall[1], wall[2], r"$z$", side=-1, off=0.55)


def _concentric(k, spheres):
    k.circle(4.0, 3.0, 2.45, fc=k.c["s1"])
    k.circle(4.0, 3.0, 1.85, fc=k.c["bg"])
    k.circle(4.0, 3.0, 0.8, fc=k.c["s2"])
    if spheres:
        k.ellipse(4.0, 3.0, 3.7, 1.0, fc="none", ec=k.c["faint"], lw=0.9, ls=DASHED, z=3.4)
        k.ellipse(4.0, 3.0, 1.6, 0.45, fc="none", ec=k.c["faint"], lw=0.9, ls=DASHED, z=3.4)
    k.radius((4.0, 3.0), (4.0 + 1.85 * math.cos(math.radians(205)), 3.0 + 1.85 * math.sin(math.radians(205))),
             r"$R_1$", side=1, at=0.72)
    k.radius((4.0, 3.0), (4.0 + 0.8 * math.cos(math.radians(50)), 3.0 + 0.8 * math.sin(math.radians(50))),
             r"$R_2$", side=1, at=1.45)
    k.tag(4.0, 2.55, 2, k.c["s2"])
    k.tag(4.0, 0.85, 1, k.c["s1"])


@sketch("Long concentric cylinders")
def vf_cylinders_concentric(k):
    _concentric(k, spheres=False)


@sketch("Concentric spheres")
def vf_spheres_concentric(k):
    _concentric(k, spheres=True)


@sketch("Long parallel cylinders")
def vf_cylinders_parallel(k):
    k.circle(2.6, 3.3, 1.6, fc=k.c["s1"])
    k.circle(6.35, 3.3, 0.8, fc=k.c["s2"])
    k.radius((2.6, 3.3), (2.6 + 1.6 * math.cos(math.radians(160)), 3.3 + 1.6 * math.sin(math.radians(160))),
             r"$R_1$", side=-1)
    k.radius((6.35, 3.3), (6.35 + 0.8 * math.cos(math.radians(55)), 3.3 + 0.8 * math.sin(math.radians(55))),
             r"$R_2$", side=1, at=1.5)
    k.dim((4.2, 3.3), (5.55, 3.3), r"$L$", side=-1, off=1.3)
    k.tag(2.6, 2.3, 1, k.c["s1"])
    k.tag(6.35, 2.95, 2, k.c["s2"])


@sketch("Long parallel plates of equal width")
def vf_plates_parallel(k):
    k.rect(1.9, 3.75, 4.6, 0.25, fc=k.c["s1"])
    k.rect(1.9, 2.2, 4.6, 0.25, fc=k.c["s2"])
    k.dim((5.4, 2.45), (5.4, 3.75), r"$H$", off=0.0, ext=False)
    k.dim((1.9, 2.2), (6.5, 2.2), r"$B$", side=-1, off=0.65)
    k.tag(1.25, 3.87, 1, k.c["s1"])
    k.tag(1.25, 2.33, 2, k.c["s2"])


@sketch("Long perpendicular plates with a common edge")
def vf_plates_perpendicular(k):
    k.rect(2.4, 1.9, 4.4, 0.25, fc=k.c["s1"])
    k.rect(2.15, 1.9, 0.25, 3.0, fc=k.c["s2"])
    k.right_angle((2.4, 2.15), (1, 0), (0, 1), size=0.3)
    k.dim((2.4, 1.9), (6.8, 1.9), r"$B$", side=-1, off=0.65)
    k.dim((2.15, 1.9), (2.15, 4.9), r"$H$", side=1, off=0.65)
    k.tag(5.9, 2.75, 1, k.c["s1"])
    k.tag(3.0, 4.3, 2, k.c["s2"])


@sketch("Long parallel plates of different width")
def vf_plates_parallel_symmetric(k):
    k.rect(2.6, 3.75, 2.8, 0.25, fc=k.c["s1"])
    k.rect(1.5, 2.2, 5.0, 0.25, fc=k.c["s2"])
    k.centerline((4.0, 1.8), (4.0, 4.45))
    k.dim((5.0, 2.45), (5.0, 3.75), r"$H$", off=0.0, ext=False)
    k.dim((2.6, 4.0), (5.4, 4.0), r"$B_1$", side=1, off=0.65)
    k.dim((1.5, 2.2), (6.5, 2.2), r"$B_2$", side=-1, off=0.65)
    k.tag(1.95, 3.87, 1, k.c["s1"])
    k.tag(0.85, 2.33, 2, k.c["s2"])


@sketch("Long plates with a common edge at an angle")
def vf_plates_inclined(k):
    alpha, o, width, t = 50.0, np.array([1.9, 1.75]), 4.2, 0.2
    a = math.radians(alpha)
    u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    k.rect(o[0], o[1] - t, width, t, fc=k.c["s1"])
    k.poly(_quad(o, u, n, 0, width, 0, t), fc=k.c["s2"])
    k.arc(o, 1.5, 0, alpha, r"$\alpha$")
    k.dim((o[0], o[1] - t), (o[0] + width, o[1] - t), r"$B$", side=-1, off=0.65)
    k.dim(o + t * n, o + width * u + t * n, r"$B$", side=1, off=0.6)
    k.tag(5.2, 2.25, 1, k.c["s1"])
    q = o + 3.3 * u - 0.5 * n
    k.tag(q[0], q[1], 2, k.c["s2"])


@sketch("Long enclosure of three plates")
def vf_triangle(k):
    a, b, c, t = np.array([1.5, 1.6]), np.array([6.6, 1.6]), np.array([4.7, 4.9]), 0.18
    centre = (a + b + c) / 3
    for (p, q), colour, label, number in (((a, b), "s1", r"$w_1$", 1), ((b, c), "s2", r"$w_2$", 2),
                                          ((c, a), "s3", r"$w_3$", 3)):
        u = (q - p) / np.hypot(*(q - p))
        n = np.array([u[1], -u[0]])                                # nach außen (Umlauf gegen den Uhrzeigersinn)
        k.poly([p, q, q + t * n, p + t * n], fc=k.c[colour])
        k.dim(p + t * n, q + t * n, label, side=-1, off=0.5)
        m = (p + q) / 2
        inside = m + 0.5 * (centre - m) / np.hypot(*(centre - m))
        k.tag(inside[0], inside[1], number, k.c[colour])


@sketch("Small sphere and rectangle")
def vf_sphere_rectangle(k):
    p, (w, h, d) = _oblique((1.35, 1.05), angle=28, depth=0.7), (3.0, 2.4, 3.6)
    wall = [p(0, d, 0), p(w, d, 0), p(w, d, h), p(0, d, h)]
    k.poly(wall, fc=k.c["s2"])
    k.line([p(0, 0, 0), wall[0]], color=k.c["dim"], lw=0.8, ls=DASHED)           # Lot auf die Ecke
    k.right_angle(wall[0], (1, 0), np.array(p(0, 0, 0)) - np.array(wall[0]), size=0.34)
    k.circle(*p(0, 0, 0), 0.2, fc=k.c["s1"], z=5)
    k.text(p(0, 0, 0)[0] - 0.62, p(0, 0, 0)[1] + 0.05, r"$dA_1$")
    k.tag(*p(w - 0.45, d, h - 0.45), 2, k.c["s2"])
    k.dim(p(0, 0, 0), wall[0], r"$z$", side=-1, off=0.5)
    k.dim(wall[3], wall[2], r"$y$", side=1, off=0.5)
    k.dim(wall[1], wall[2], r"$x$", side=-1, off=0.5)


def _element(k, p, x, y, z, size=0.28, label_side=-1):
    """Kleines Flächenelement (waagrecht) mit Flächennormale."""
    k.poly([p(x - size, y - size, z), p(x + size, y - size, z), p(x + size, y + size, z), p(x - size, y + size, z)],
           fc=k.c["s1"], z=5)
    k.arrow(p(x, y, z), p(x, y, z + 0.75), lw=1.0, scale=8, z=6)
    k.text(p(x, y, z)[0] + 0.78 * label_side, p(x, y, z)[1] - 0.05, r"$dA_1$")


@sketch("Plane element and parallel rectangle")
def vf_element_rectangle_parallel(k):
    p, (a, b, c) = _oblique((1.9, 0.85), angle=30, depth=0.62), (3.6, 2.8, 2.7)
    top = [p(0, 0, c), p(a, 0, c), p(a, b, c), p(0, b, c)]
    k.line([p(0, 0, 0), top[0]], color=k.c["dim"], lw=0.8, ls=DASHED)            # Lot auf die Ecke
    k.poly(top, fc=k.c["s2"])
    _element(k, p, 0, 0, 0, label_side=1)
    k.tag(*p(a - 0.5, b - 0.5, c), 2, k.c["s2"])
    k.dim(p(0, 0, 0), top[0], r"$c$", side=1, off=0.75)
    k.dim(top[0], top[1], r"$a$", side=-1, off=0.45)
    k.dim(top[1], top[2], r"$b$", side=-1, off=0.5)


@sketch("Plane element and perpendicular rectangle")
def vf_element_rectangle_perpendicular(k):
    p, (b, a, c) = _oblique((1.6, 1.0), angle=28, depth=0.7), (3.0, 2.4, 3.4)
    wall = [p(0, c, 0), p(b, c, 0), p(b, c, a), p(0, c, a)]
    k.poly(wall, fc=k.c["s2"])
    k.line([p(0, 0, 0), wall[0]], color=k.c["dim"], lw=0.8, ls=DASHED)
    k.right_angle(wall[0], (1, 0), np.array(p(0, 0, 0)) - np.array(wall[0]), size=0.34)
    _element(k, p, 0, 0, 0)
    k.tag(*p(b - 0.45, c, a - 0.45), 2, k.c["s2"])
    k.dim(p(0, 0, 0), wall[0], r"$c$", side=-1, off=0.5)
    k.dim(wall[3], wall[2], r"$b$", side=1, off=0.5)
    k.dim(wall[1], wall[2], r"$a$", side=-1, off=0.5)


@sketch("Sphere and coaxial disk")
def vf_sphere_disk(k):
    k.line([(0.9, 3.2), (7.1, 3.2)], color=k.c["faint"], lw=0.8, ls=DOTTED, z=2)
    k.circle(2.2, 3.2, 0.75, fc=k.c["s1"])
    k.ellipse(2.2, 3.2, 1.5, 0.42, fc="none", ec=k.c["faint"], lw=0.9, ls=DASHED, z=3.5)
    k.ellipse(5.9, 3.2, 1.0, 3.4, fc=k.c["s2"])
    k.radius((5.9, 3.2), (5.9 + 0.5 * math.cos(1.15), 3.2 + 1.7 * math.sin(1.15)), r"$R$", side=1)
    k.dot(2.2, 3.2, r=0.04)
    for x, y in ((2.2, 2.45), (5.9, 1.5)):
        k.line([(x, y - 0.08), (x, 0.78)], color=k.c["dim"], lw=0.7)
    k.dim((2.2, 0.9), (5.9, 0.9), r"$L$", off=0.0, ext=False)
    k.tag(2.2, 4.35, 1, k.c["s1"])
    k.tag(5.9, 2.2, 2, k.c["s2"])


@sketch("Long cylinder and parallel plate")
def vf_plate_cylinder(k):
    axis, y_plate, y_cyl, r = 6.3, 2.5, 4.1, 0.5
    k.rect(1.2, y_plate - 0.2, 3.4, 0.2, fc=k.c["s1"])
    k.circle(axis, y_cyl, r, fc=k.c["s2"])
    k.centerline((axis, 0.75), (axis, 5.0))
    k.centerline((4.75, y_cyl), (7.2, y_cyl))
    k.line([(4.6, y_plate), (5.45, y_plate)], color=k.c["dim"], lw=0.7)          # Ebene der Platte
    k.dim((5.2, y_plate), (5.2, y_cyl), r"$H$", off=0.0, ext=False)
    k.radius((axis, y_cyl), (axis + r * math.cos(0.75), y_cyl + r * math.sin(0.75)), r"$R$", side=1, at=1.75)
    k.dim((4.6, y_plate - 0.2), (axis, y_plate - 0.2), r"$A$", side=-1, off=0.6)
    k.dim((1.2, y_plate - 0.2), (axis, y_plate - 0.2), r"$B$", side=-1, off=1.3)
    k.tag(2.3, 3.2, 1, k.c["s1"])
    k.tag(7.35, 4.75, 2, k.c["s2"])


@sketch("Row of long cylinders and large plate")
def vf_plate_cylinder_row(k):
    k.rect(1.5, 2.0, 5.9, 0.16, fc=k.c["s1"])
    pitch, r, y = 0.86, 0.27, 3.35
    centres = [2.3 + i * pitch for i in range(6)]
    for x in centres:
        k.circle(x, y, r, fc=k.c["s2"])
        k.line([(x - r - 0.09, y), (x + r + 0.09, y)], color=k.c["dim"], lw=0.6)
        k.line([(x, y - r - 0.09), (x, y + r + 0.09)], color=k.c["dim"], lw=0.6)
    k.tag(0.8, 2.08, 1, k.c["s1"])
    k.tag(0.8, y, 2, k.c["s2"])
    for x in centres[-2:]:                                          # Teilung L zwischen zwei Achsen
        k.line([(x, y + r + 0.12), (x, y + r + 0.78)], color=k.c["dim"], lw=0.7)
    k.dim((centres[-2], y + r), (centres[-1], y + r), r"$L$", side=1, off=0.62, ext=False, label_off=0.3)
    for x in (centres[0] - r, centres[0] + r):                      # Durchmesser D
        k.line([(x, y + 0.05), (x, y + r + 0.78)], color=k.c["dim"], lw=0.7)
    k.dim((centres[0] - r, y + r), (centres[0] + r, y + r), r"$D$", side=1, off=0.62, ext=False, outside=True)
    k.dim((1.5, 2.0), (7.4, 2.0), r"$B \rightarrow \infty$", side=-1, off=0.65)


@sketch("Long cylinder (sensor) and parallel plate")
def vf_cylinder_plate(k):
    axis, y_plate, y_cyl, r = 6.3, 2.5, 4.1, 0.2
    k.rect(1.2, y_plate - 0.2, 3.4, 0.2, fc=k.c["s2"])
    k.circle(axis, y_cyl, r, fc=k.c["s1"])
    k.centerline((axis, 0.75), (axis, 5.0))
    k.centerline((4.75, y_cyl), (7.2, y_cyl))
    k.line([(4.6, y_plate), (5.45, y_plate)], color=k.c["dim"], lw=0.7)          # Ebene der Platte
    k.dim((5.2, y_plate), (5.2, y_cyl), r"$H$", off=0.0, ext=False)
    k.dim((4.6, y_plate - 0.2), (axis, y_plate - 0.2), r"$A$", side=-1, off=0.6)
    k.dim((1.2, y_plate - 0.2), (axis, y_plate - 0.2), r"$B$", side=-1, off=1.3)
    k.tag(7.0, 4.7, 1, k.c["s1"])
    k.tag(2.3, 3.2, 2, k.c["s2"])


def _strip_element(k, x, y, half=0.42):
    """Langes, schmales Flächenelement im Schnitt (waagrecht) mit Flächennormale nach oben."""
    k.rect(x - half, y - 0.1, 2 * half, 0.1, fc=k.c["s1"], z=5)
    k.arrow((x, y), (x, y + 0.8), lw=1.0, scale=8, z=6)
    k.text(x - half - 0.42, y + 0.36, r"$dA_1$")


@sketch("Long plane element and parallel plate")
def vf_element_plate_parallel(k):
    x_el, y_el, y_plate = 2.6, 1.6, 4.2
    k.rect(3.8, y_plate, 3.3, 0.2, fc=k.c["s2"])
    k.centerline((x_el, 1.0), (x_el, 5.75))                                      # Normale des Elements
    k.line([(1.05, y_plate), (3.65, y_plate)], color=k.c["dim"], lw=0.7)         # Ebene der Platte
    k.line([(1.05, y_el), (2.05, y_el)], color=k.c["dim"], lw=0.7)               # Ebene des Elements
    _strip_element(k, x_el, y_el)
    k.dim((1.3, y_el), (1.3, y_plate), r"$H$", off=0.0, ext=False)
    k.dim((x_el, y_plate + 0.2), (3.8, y_plate + 0.2), r"$A$", side=1, off=0.55)
    k.dim((x_el, y_plate + 0.2), (7.1, y_plate + 0.2), r"$B$", side=1, off=1.2)
    k.tag(6.3, 3.6, 2, k.c["s2"])


@sketch("Long plane element and perpendicular plate")
def vf_element_plate_perpendicular(k):
    x_el, y_el, x_plate, height = 2.4, 1.7, 5.8, 3.2
    k.line([(1.1, y_el), (6.6, y_el)], color=k.c["dim"], lw=0.7)                 # Ebene des Elements
    k.rect(x_plate, y_el, 0.2, height, fc=k.c["s2"])
    k.right_angle((x_plate, y_el), (-1, 0), (0, 1), size=0.3)
    _strip_element(k, x_el, y_el)
    k.dim((x_el, y_el - 0.1), (x_plate, y_el - 0.1), r"$C$", side=-1, off=0.6)
    k.dim((x_plate + 0.2, y_el), (x_plate + 0.2, y_el + height), r"$H$", side=-1, off=0.65)
    k.tag(x_plate - 0.55, y_el + height - 0.5, 2, k.c["s2"])


# =====================================================================================================
# Wärmeübertrager (warmer Strom rot, kalter Strom blau)
# =====================================================================================================

def _two_streams(k, cold_reversed):
    """Zwei Kanäle mit Trennwand, darunter Achsen für den Temperaturverlauf."""
    k.rect(1.4, 3.95, 5.2, 1.5, fc=k.c["bg"])
    k.line([(1.4, 4.7), (6.6, 4.7)], lw=2.2)
    k.block_arrow((0.45, 5.08), (2.6, 5.08), k.c["hot"])
    k.block_arrow((5.4, 5.08), (7.55, 5.08), k.c["hot"])
    if cold_reversed:
        k.block_arrow((7.55, 4.32), (5.4, 4.32), k.c["cold"])
        k.block_arrow((2.6, 4.32), (0.45, 4.32), k.c["cold"])
    else:
        k.block_arrow((0.45, 4.32), (2.6, 4.32), k.c["cold"])
        k.block_arrow((5.4, 4.32), (7.55, 4.32), k.c["cold"])
    k.arrow((1.4, 0.75), (1.4, 3.45), lw=0.9)
    k.arrow((1.4, 0.75), (7.0, 0.75), lw=0.9)
    k.text(1.05, 3.3, r"$T$")
    k.text(6.9, 0.45, r"$x$")
    k.line([(6.6, 0.75), (6.6, 3.45)], color=k.c["faint"], lw=0.7, ls=DOTTED)


def _profiles(k, hot, cold, cold_reversed):
    """Temperaturverlauf: hot/cold als Funktionen des Laufwegs 0 ... 1, Werte 0 ... 1."""
    s = np.linspace(0, 1, 50)
    xs = 1.4 + 5.2 * s
    for values, colour, reverse in ((hot(s), k.c["hot"], False), (cold(s), k.c["cold"], cold_reversed)):
        ys = 0.95 + 2.25 * values
        k.line(zip(xs, ys), color=colour, lw=1.8)
        i, j = (27, 24) if reverse else (24, 27)
        k.arrow((xs[i], ys[i]), (xs[j], ys[j]), color=colour, lw=1.8, scale=12)


def _decay(start, end, rate):
    """Verlauf von start nach end, exponentiell abklingend."""
    return lambda s: start + (end - start) * (1 - np.exp(-rate * s)) / (1 - math.exp(-rate))


@sketch("Counterflow")
def hx_counterflow(k):
    _two_streams(k, cold_reversed=True)
    _profiles(k, _decay(1.0, 0.45, 1.6), _decay(0.67, 0.05, 1.2), cold_reversed=True)


@sketch("Parallel flow")
def hx_parallelflow(k):
    _two_streams(k, cold_reversed=False)
    _profiles(k, _decay(1.0, 0.6, 2.6), _decay(0.05, 0.5, 2.6), cold_reversed=False)


@sketch("One stream at constant temperature")
def hx_single_stream(k):
    _two_streams(k, cold_reversed=False)
    _profiles(k, lambda s: 0.9 + 0 * s, _decay(0.05, 0.72, 2.6), cold_reversed=False)


def _crossflow(k, partitions_a, partitions_b, label_a=None, label_b=None):
    """Kreuzstrom: Strom a (blau) von links, Strom b (rot) von unten; Trennstege = unvermischt."""
    x0, y0, s = 2.6, 1.55, 3.0
    k.rect(x0, y0, s, s, fc=k.c["bg"], lw=1.4)
    for i in range(1, 8):
        if partitions_a:
            k.line([(x0, y0 + s * i / 8), (x0 + s, y0 + s * i / 8)], color=k.c["faint"], lw=0.8, z=3.5)
        if partitions_b:
            k.line([(x0 + s * i / 8, y0), (x0 + s * i / 8, y0 + s)], color=k.c["faint"], lw=0.8, z=3.5)
    for q in (0.6, 1.5, 2.4):
        k.block_arrow((1.2, y0 + q), (2.5, y0 + q), k.c["cold"])
        k.block_arrow((x0 + s + 0.1, y0 + q), (x0 + s + 1.4, y0 + q), k.c["cold"])
        k.block_arrow((x0 + q, 0.3), (x0 + q, y0 - 0.1), k.c["hot"])
        k.block_arrow((x0 + q, y0 + s + 0.1), (x0 + q, y0 + s + 1.25), k.c["hot"])
    if label_a:
        k.text(1.2, y0 + s + 0.05, label_a, color=k.c["cold"])
    if label_b:
        k.text(x0 + s + 0.55, 0.85, label_b, color=k.c["hot"])


@sketch("Cross flow, both streams unmixed")
def hx_crossflow_unmixed(k):
    _crossflow(k, True, True)


@sketch("Cross flow, both streams mixed")
def hx_crossflow_mixed(k):
    _crossflow(k, False, False)


@sketch("Cross flow, C_dot_max mixed, C_dot_min unmixed")
def hx_crossflow_cmax_mixed(k):
    _crossflow(k, True, False, C_MIN, C_MAX)


@sketch("Cross flow, C_dot_min mixed, C_dot_max unmixed")
def hx_crossflow_cmin_mixed(k):
    _crossflow(k, True, False, C_MAX, C_MIN)


def _cross_counterflow(k, passes):
    """Kreuzgegenstrom: Rohrschlange mit mehreren Durchgängen quer zum zweiten Strom."""
    x0, x1, y0, y1 = 2.3, 6.1, 1.95, 4.05
    k.rect(x0, y0, x1 - x0, y1 - y0, fc=k.c["bg"], lw=1.4)
    for y in (2.4, 3.0, 3.6):
        k.block_arrow((0.85, y), (2.2, y), k.c["hot"])
        k.block_arrow((6.2, y), (7.55, y), k.c["hot"])
    pitch, ya, yb = 1.1, 1.5, 4.5
    xs = [(x0 + x1) / 2 + pitch * ((passes - 1) / 2 - i) for i in range(passes)]   # erster Durchgang stromab
    path = [(xs[0], 0.75)]
    for i, x in enumerate(xs):
        up = i % 2 == 0
        path += [(x, ya if up else yb), (x, yb if up else ya)]
        if i + 1 < passes:                                          # Umlenkbogen zum nächsten Durchgang
            yc, sign = (yb, 1) if up else (ya, -1)
            xc = x - pitch / 2
            path += [(xc + pitch / 2 * math.cos(t), yc + sign * pitch / 2 * math.sin(t))
                     for t in np.linspace(0, math.pi, 20)[1:-1]]
    last_up = (passes - 1) % 2 == 0
    path.append((xs[-1], 5.25 if last_up else 0.75))
    k.line(path, color=k.c["cold"], lw=2.4, z=5)
    k.arrow((xs[0], 0.75), (xs[0], 1.35), color=k.c["cold"], lw=2.4, scale=13)
    end = path[-1]
    k.arrow((end[0], end[1] - (0.1 if last_up else -0.1)), (end[0], end[1] + (0.35 if last_up else -0.35)),
            color=k.c["cold"], lw=2.4, scale=13)
    for i, x in enumerate(xs):
        up = i % 2 == 0
        k.arrow((x, 2.9 if up else 3.1), (x, 3.25 if up else 2.75), color=k.c["cold"], lw=2.4, scale=13)


@sketch("Cross-counterflow, two passes")
def hx_crossflow_2pass(k):
    _cross_counterflow(k, 2)


@sketch("Cross-counterflow, three passes")
def hx_crossflow_3pass(k):
    _cross_counterflow(k, 3)


def _shell(k, x0, y0, w, h, baffles):
    """Mantel mit Rohrboden, Trennwand im Verteiler, Umlenkblechen und U-Rohr; liefert die Rohr-Höhen."""
    from matplotlib.patches import FancyBboxPatch
    k.ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={0.18 * h}",
                                  fc=k.c["bg"], ec=k.c["ink"], lw=1.3, zorder=3))
    xt, ym = x0 + 0.65, y0 + h / 2
    k.line([(xt, y0), (xt, y0 + h)], lw=1.6)                        # Rohrboden
    k.line([(x0, ym), (xt, ym)], lw=1.3)                            # Trennwand im Verteiler
    for i in range(baffles):                                        # Umlenkbleche, wechselseitig
        x = xt + (w - 0.65) * (i + 1) / (baffles + 1.2)
        k.line([(x, y0 + h), (x, y0 + 0.24 * h)] if i % 2 == 0 else [(x, y0), (x, y0 + 0.76 * h)],
               color=k.c["faint"], lw=1.3)
    y_in, y_out, r = ym + 0.2 * h, ym - 0.2 * h, 0.2 * h
    xb = x0 + w - 0.35 - r
    bend = [(xb + r * math.cos(t), ym + r * math.sin(t)) for t in np.linspace(math.pi / 2, -math.pi / 2, 24)]
    k.line([(x0 + 0.3, y_in), (xb, y_in)] + bend + [(xb, y_out), (x0 + 0.3, y_out)], color=k.c["cold"], lw=2.4, z=5)
    return y_in, y_out


@sketch("Shell and tube, one shell pass")
def hx_shell_tube(k):
    y_in, y_out = _shell(k, 1.7, 1.85, 5.1, 2.5, baffles=4)
    k.block_arrow((0.4, y_in), (1.95, y_in), k.c["cold"])
    k.block_arrow((1.95, y_out), (0.4, y_out), k.c["cold"])
    k.rect(5.05, 4.35, 0.5, 0.28, fc=k.c["bg"], z=2)                # Stutzen
    k.rect(2.75, 1.57, 0.5, 0.28, fc=k.c["bg"], z=2)
    k.block_arrow((5.3, 5.5), (5.3, 4.4), k.c["hot"])
    k.block_arrow((3.0, 1.8), (3.0, 0.7), k.c["hot"])


@sketch("Shell and tube, several shell passes")
def hx_shell_tube_n(k):
    top_in, top_out = _shell(k, 2.1, 3.45, 4.6, 1.7, baffles=3)
    bottom_in, bottom_out = _shell(k, 2.1, 0.95, 4.6, 1.7, baffles=3)
    k.block_arrow((0.6, top_in), (2.35, top_in), k.c["cold"])
    k.line([(2.4, top_out), (1.35, top_out), (1.35, bottom_in), (2.4, bottom_in)], color=k.c["cold"], lw=2.4, z=5)
    k.arrow((1.35, 3.1), (1.35, 2.75), color=k.c["cold"], lw=2.4, scale=13)
    k.block_arrow((2.35, bottom_out), (0.6, bottom_out), k.c["cold"])
    k.block_arrow((5.9, 0.15), (5.9, 0.95), k.c["hot"])            # Mantelstrom von unten nach oben
    k.line([(3.4, 2.65), (3.4, 3.45)], color=k.c["hot"], lw=2.4, z=5)
    k.arrow((3.4, 2.9), (3.4, 3.3), color=k.c["hot"], lw=2.4, scale=13)
    k.block_arrow((5.9, 5.15), (5.9, 5.95), k.c["hot"])


# --- Stromführungen des Korrekturfaktors F ---
# Bei den unsymmetrischen Stromführungen (Rohrreihen, Platten) hängt F davon ab, welcher Strom den kleineren
# Wärmekapazitätsstrom führt: je Stromführung zwei Skizzen, die Ströme tragen die Marken C_dot_min und C_dot_max.

def _register(name, title, draw):
    """Trägt eine Zeichenfunktion unter einem gegebenen Namen ein (mehrere Skizzen aus einem Baustein)."""
    draw.title = title
    SKETCHES[name] = draw


def _stream_tag(k, x, y, label, colour):
    """Marke eines Stroms (C_dot_min bzw. C_dot_max), Rand in der Farbe des Stroms."""
    k.ax.text(x, y, label, fontsize=10, color=k.c["ink"], ha="center", va="center", zorder=10,
              bbox=dict(boxstyle="round,pad=0.22", fc=k.c["bg"], ec=colour, lw=1.3))


def _duct(k, tag=None, x0=2.3, x1=6.1, y0=1.95, y1=4.05):
    """Kanal des äußeren Stroms (rot, von links nach rechts)."""
    k.rect(x0, y0, x1 - x0, y1 - y0, fc=k.c["bg"], lw=1.4)
    for y in (2.4, 3.0, 3.6):
        k.block_arrow((0.85, y), (2.2, y), k.c["hot"])
        k.block_arrow((6.2, y), (7.55, y), k.c["hot"])
    if tag:
        _stream_tag(k, 1.45, 4.42, tag, k.c["hot"])
    return x0, x1, y0, y1


def _tags(tube_min):
    """Marken (Rohrseite, außen); None: ohne Marken (symmetrische Stromführung)."""
    return (None, None) if tube_min is None else (C_MIN, C_MAX) if tube_min else (C_MAX, C_MIN)


def _parallel_rows(k, rows, tube_min=None):
    """Kreuzstrom mit Rohrreihen in EINEM Durchgang: alle Reihen parallel und gleichsinnig durchströmt."""
    tube_tag, outer_tag = _tags(tube_min)
    x0, x1, y0, y1 = _duct(k, outer_tag)
    pitch, ya, yb = 1.0, 1.25, 4.75
    xs = [(x0 + x1) / 2 + pitch * (i - (rows - 1) / 2) for i in range(rows)]
    for x in xs:
        k.line([(x, ya), (x, yb)], color=k.c["cold"], lw=2.4, z=5)
        k.arrow((x, 2.9), (x, 3.25), color=k.c["cold"], lw=2.4, scale=13)
    xm = (xs[0] + xs[-1]) / 2
    k.line([(xs[0], ya), (xs[-1], ya)], color=k.c["cold"], lw=2.4, z=5)        # Verteiler und Sammler
    k.line([(xs[0], yb), (xs[-1], yb)], color=k.c["cold"], lw=2.4, z=5)
    k.line([(xm, 0.55), (xm, ya)], color=k.c["cold"], lw=2.4, z=5)
    k.arrow((xm, 0.6), (xm, 1.05), color=k.c["cold"], lw=2.4, scale=13)
    k.line([(xm, yb), (xm, 5.2)], color=k.c["cold"], lw=2.4, z=5)
    k.arrow((xm, 5.1), (xm, 5.55), color=k.c["cold"], lw=2.4, scale=13)
    if tube_tag:
        _stream_tag(k, xm + 0.85, 0.72, tube_tag, k.c["cold"])


def _serpentine_rows(k, passes, tube_min=None, pitch=1.1):
    """Kreuzgegenstrom: je Durchgang eine Rohrreihe, gegensinnig durchströmt (wie _cross_counterflow)."""
    tube_tag, outer_tag = _tags(tube_min)
    x0, x1, y0, y1 = _duct(k, outer_tag)
    ya, yb = 1.5, 4.5
    xs = [(x0 + x1) / 2 + pitch * ((passes - 1) / 2 - i) for i in range(passes)]   # erster Durchgang stromab
    path = [(xs[0], 0.75)]
    for i, x in enumerate(xs):
        up = i % 2 == 0
        path += [(x, ya if up else yb), (x, yb if up else ya)]
        if i + 1 < passes:
            yc, sign = (yb, 1) if up else (ya, -1)
            xc = x - pitch / 2
            path += [(xc + pitch / 2 * math.cos(t), yc + sign * pitch / 2 * math.sin(t))
                     for t in np.linspace(0, math.pi, 20)[1:-1]]
    last_up = (passes - 1) % 2 == 0
    path.append((xs[-1], 5.25 if last_up else 0.75))
    k.line(path, color=k.c["cold"], lw=2.4, z=5)
    k.arrow((xs[0], 0.75), (xs[0], 1.35), color=k.c["cold"], lw=2.4, scale=13)
    end = path[-1]
    k.arrow((end[0], end[1] - (0.1 if last_up else -0.1)), (end[0], end[1] + (0.35 if last_up else -0.35)),
            color=k.c["cold"], lw=2.4, scale=13)
    for i, x in enumerate(xs):
        up = i % 2 == 0
        k.arrow((x, 2.9 if up else 3.1), (x, 3.25 if up else 2.75), color=k.c["cold"], lw=2.4, scale=13)
    if tube_tag:
        _stream_tag(k, xs[0] + 0.85, 0.92, tube_tag, k.c["cold"])
    return xs


for _name, _title, _draw in (
        ("hx_rows_2", "Cross flow, two tube rows, one pass", lambda k, m: _parallel_rows(k, 2, m)),
        ("hx_rows_3", "Cross flow, three tube rows, one pass", lambda k, m: _parallel_rows(k, 3, m)),
        ("hx_rows_2pass", "Cross-counterflow, two tube rows, two passes", lambda k, m: _serpentine_rows(k, 2, m)),
        ("hx_rows_3pass", "Cross-counterflow, three tube rows, three passes",
         lambda k, m: _serpentine_rows(k, 3, m))):
    _register(_name + "_cmin_tubes", _title + ", C_dot_min in the tubes",
              lambda k, draw=_draw: draw(k, True))
    _register(_name + "_cmin_outside", _title + ", C_dot_min outside the tubes",
              lambda k, draw=_draw: draw(k, False))


@sketch("Cross-counterflow, n tube rows, n passes")
def hx_rows_npass(k):
    xs = _serpentine_rows(k, 4, pitch=0.8)
    k.dim((xs[-1], 5.35), (xs[0], 5.35), r"$n$", side=1, off=0.0, ext=False, label_off=0.3)


@sketch("Shell and tube, one shell pass, four tube passes")
def hx_shell_tube_4(k):
    from matplotlib.patches import FancyBboxPatch
    x0, y0, w, h = 1.7, 1.6, 5.1, 3.0
    k.ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={0.15 * h}",
                                  fc=k.c["bg"], ec=k.c["ink"], lw=1.3, zorder=3))
    xt = x0 + 0.75
    k.line([(xt, y0), (xt, y0 + h)], lw=1.6)                        # Rohrboden
    for i in range(4):                                              # Umlenkbleche, wechselseitig
        x = xt + (w - 0.75) * (i + 1) / 5.2
        k.line([(x, y0 + h), (x, y0 + 0.24 * h)] if i % 2 == 0 else [(x, y0), (x, y0 + 0.76 * h)],
               color=k.c["faint"], lw=1.3)
    ys = [y0 + h * f for f in (0.8, 0.6, 0.4, 0.2)]                 # vier Rohrgänge von oben nach unten
    r = (ys[0] - ys[1]) / 2
    xb, xh = x0 + w - 0.35 - r, x0 + 0.42
    for ym in ((ys[0] + ys[1]) / 2, (ys[2] + ys[3]) / 2):           # Trennwände im Verteiler
        k.line([(x0, ym), (xh - 0.12, ym)], lw=1.3)
    turn = np.linspace(math.pi / 2, -math.pi / 2, 20)

    def bend(x, ym, reach):                                         # Umlenkung: Halbkreis nach rechts/links
        return [(x + reach * math.cos(t), ym + r * math.sin(t)) for t in turn]

    path = ([(x0 + 0.3, ys[0]), (xb, ys[0])] + bend(xb, (ys[0] + ys[1]) / 2, r) + [(xb, ys[1]), (xh, ys[1])]
            + bend(xh, (ys[1] + ys[2]) / 2, -0.55 * r) + [(xh, ys[2]), (xb, ys[2])]
            + bend(xb, (ys[2] + ys[3]) / 2, r) + [(xb, ys[3]), (x0 + 0.3, ys[3])])
    k.line(path, color=k.c["cold"], lw=2.4, z=5)
    k.block_arrow((0.4, ys[0]), (1.95, ys[0]), k.c["cold"])
    k.block_arrow((1.95, ys[3]), (0.4, ys[3]), k.c["cold"])
    k.rect(5.05, y0 + h, 0.5, 0.28, fc=k.c["bg"], z=2)              # Stutzen
    k.rect(2.95, y0 - 0.28, 0.5, 0.28, fc=k.c["bg"], z=2)
    k.block_arrow((5.3, 5.75), (5.3, y0 + h + 0.05), k.c["hot"])
    k.block_arrow((3.2, y0 - 0.05), (3.2, 0.45), k.c["hot"])


def _plate(k, directions, per_section, single_min):
    """Plattenwärmeübertrager: ein Strom (rot) in einem Durchgang abwärts, der andere (blau) in Durchgängen
    nacheinander; directions: +1 aufwärts (Gegenstrom), -1 abwärts (Gleichstrom) je Durchgang.
    single_min: der Strom mit einem Durchgang führt C_dot_min."""
    x0, x1, y0, y1 = 1.5, 6.5, 1.55, 4.45
    sections = len(directions)
    channels = sections * per_section * 2
    width = (x1 - x0) / channels
    k.rect(x0, y0, x1 - x0, y1 - y0, fc=k.c["bg"], lw=1.4)
    for i in range(1, channels):                                    # Platten
        x = x0 + i * width
        divider = i % (per_section * 2) == 0
        k.line([(x, y0), (x, y1)], color=k.c["ink"] if divider else k.c["faint"], lw=1.6 if divider else 0.9, z=3.5)
    centres = []
    for section, direction in enumerate(directions):
        blue = []
        for j in range(per_section * 2):
            x = x0 + (section * per_section * 2 + j + 0.5) * width
            if j % 2 == 0:                                          # ein Durchgang: immer abwärts
                k.arrow((x, y1 - 0.45), (x, y0 + 0.45), color=k.c["hot"], lw=1.8, scale=11)
            else:
                a, b = (y0 + 0.45, y1 - 0.45) if direction > 0 else (y1 - 0.45, y0 + 0.45)
                k.arrow((x, a), (x, b), color=k.c["cold"], lw=1.8, scale=11)
                blue.append(x)
        centres.append(sum(blue) / len(blue))
    # Strom mit mehreren Durchgängen: Eintritt, Umlenkungen, Austritt
    first_up = directions[0] > 0
    k.block_arrow((centres[0], 0.35 if first_up else 5.65), (centres[0], y0 - 0.1 if first_up else y1 + 0.1), k.c["cold"])
    for i in range(sections - 1):
        top = directions[i] > 0
        y, sign = (y1 + 0.12, 1) if top else (y0 - 0.12, -1)
        xa, xb = centres[i], centres[i + 1]
        arc = [((xa + xb) / 2 - (xb - xa) / 2 * math.cos(t), y + sign * 0.55 * math.sin(t))
               for t in np.linspace(0, math.pi, 24)]
        k.line(arc, color=k.c["cold"], lw=2.0, z=5)
        k.arrow(arc[-3], (arc[-1][0], arc[-1][1] - sign * 0.12), color=k.c["cold"], lw=2.0, scale=11)
    last_up = directions[-1] > 0
    k.block_arrow((centres[-1], y1 + 0.1 if last_up else y0 - 0.1), (centres[-1], 5.65 if last_up else 0.35), k.c["cold"])
    # Strom mit einem Durchgang: Verteiler oben, Sammler unten (angedeutet)
    k.block_arrow((0.3, y1 - 0.5), (x0 - 0.05, y1 - 0.5), k.c["hot"])
    k.block_arrow((x1 + 0.05, y0 + 0.5), (7.7, y0 + 0.5), k.c["hot"])
    _stream_tag(k, 0.78, y1 + 0.05, C_MIN if single_min else C_MAX, k.c["hot"])
    _stream_tag(k, centres[0] + 0.85, 0.6 if first_up else 5.4, C_MAX if single_min else C_MIN, k.c["cold"])


# im Namen stehen die Durchgänge des Stroms mit C_dot_min zuerst: hx_plate_1_2 / hx_plate_2_1
for _directions, _per_section in (((1, -1), 2), ((1, -1, 1), 1), ((1, -1, 1, -1), 1)):
    _n = len(_directions)
    _register(f"hx_plate_1_{_n}", f"Plate heat exchanger, C_dot_min in 1 pass, C_dot_max in {_n} passes",
              lambda k, d=_directions, p=_per_section: _plate(k, d, p, True))
    _register(f"hx_plate_{_n}_1", f"Plate heat exchanger, C_dot_min in {_n} passes, C_dot_max in 1 pass",
              lambda k, d=_directions, p=_per_section: _plate(k, d, p, False))


@sketch("Logarithmic mean temperature difference")
def hx_lmtd(k):
    """Gegenstrom mit den Temperaturen der Gleichung für ΔT_log (h heiß, c kalt, in Eintritt, out Austritt)."""
    _two_streams(k, cold_reversed=True)
    hot, cold = _decay(1.0, 0.45, 1.6), _decay(0.67, 0.05, 1.2)
    _profiles(k, hot, cold, cold_reversed=True)
    for at in (0.045, 0.955):                                       # Temperaturdifferenzen an den beiden Enden
        x = 1.4 + 5.2 * at
        k.arrow((x, 0.95 + 2.25 * float(cold(at))), (x, 0.95 + 2.25 * float(hot(at))), color=k.c["dim"], lw=0.8,
                both=True, scale=8)
    k.text(2.35, 3.42, r"$T_{h,in}$", size=11, color=k.c["hot"])
    k.text(2.3, 1.68, r"$T_{c,out}$", size=11, color=k.c["cold"])
    k.text(7.3, 0.95 + 2.25 * 0.45, r"$T_{h,out}$", size=11, color=k.c["hot"])
    k.text(7.25, 0.95 + 2.25 * 0.05, r"$T_{c,in}$", size=11, color=k.c["cold"])


# =====================================================================================================
# Ausgabe
# =====================================================================================================

def figure(name, theme="light", size=(4.0, 3.0)):
    """Eine Skizze als matplotlib-Figure (ohne Rand)."""
    plt = _pyplot()
    with matplotlib.rc_context(_RC):
        fig = plt.figure(figsize=size)
        ax = fig.add_axes((0, 0, 1, 1))
        SKETCHES[name](Sketch(ax, theme))
    return fig


def render(name, theme, path, dpi=200):
    """Eine Skizze als Datei (PNG, PDF oder SVG nach der Endung)."""
    plt = _pyplot()
    with matplotlib.rc_context(_RC):
        fig = figure(name, theme)
        fig.savefig(path, dpi=dpi, facecolor=THEMES[theme]["bg"])
    plt.close(fig)


def image(name, theme, dpi=200):
    """Eine Skizze als PIL-Bild (für das Auswahlfenster, wenn die Bilddatei fehlt)."""
    from PIL import Image
    plt = _pyplot()
    with matplotlib.rc_context(_RC):
        fig = figure(name, theme)
        fig.set_dpi(dpi)
        fig.patch.set_facecolor(THEMES[theme]["bg"])
        fig.canvas.draw()
        picture = Image.frombuffer("RGBA", fig.canvas.get_width_height(), bytes(fig.canvas.buffer_rgba())).copy()
    plt.close(fig)
    return picture


def image_path(name, theme, directory=IMAGE_DIRECTORY):
    return os.path.join(directory, f"{name}_{theme}.png")


def source_checksum():
    """Prüfsumme dieser Datei: steht in data/sketches/source.sha256, wenn die Bilder dazu erzeugt sind."""
    import hashlib
    with open(os.path.abspath(__file__), "rb") as source:
        return hashlib.sha256(source.read().replace(b"\r\n", b"\n")).hexdigest()


CHECKSUM_FILE = "source.sha256"


def images_current(directory=IMAGE_DIRECTORY):
    """Sind die Bilddateien aus dem jetzigen Stand dieser Datei erzeugt (und vollständig)?"""
    try:
        with open(os.path.join(directory, CHECKSUM_FILE), encoding="ascii") as stored:
            if stored.read().strip() != source_checksum():
                return False
    except OSError:
        return False
    return all(os.path.exists(image_path(name, theme, directory)) for name in SKETCHES for theme in THEMES)


def render_all(directory=IMAGE_DIRECTORY):
    """Alle Skizzen für beide Erscheinungsbilder; überzählige Bilder früherer Skizzen werden entfernt."""
    os.makedirs(directory, exist_ok=True)
    wanted = {os.path.basename(image_path(name, theme)) for name in SKETCHES for theme in THEMES}
    for file in os.listdir(directory):
        if file.endswith((".png", ".sha256")) and file not in wanted:
            os.remove(os.path.join(directory, file))
    for name in SKETCHES:
        for theme in THEMES:
            render(name, theme, image_path(name, theme, directory))
    with open(os.path.join(directory, CHECKSUM_FILE), "w", encoding="ascii") as stored:
        stored.write(source_checksum() + "\n")
    return len(SKETCHES)


def overview(names, theme, path, columns=5, dpi=110, numbered=True):
    """Skizzen als Kacheln mit Titel auf einem Blatt (zur Durchsicht)."""
    plt = _pyplot()
    c = THEMES[theme]
    rows = math.ceil(len(names) / columns)
    tile_w, tile_h = 3.3, 2.95
    with matplotlib.rc_context(_RC):
        fig = plt.figure(figsize=(columns * tile_w, rows * tile_h), facecolor=c["frame"])
        for i, name in enumerate(names):
            col, row = i % columns, i // columns
            left, bottom = (col + 0.04) / columns, 1 - (row + 1) / rows + 0.115 / rows * 2
            ax = fig.add_axes((left, bottom, 0.92 / columns, 0.92 * tile_w * 0.75 / (rows * tile_h)))
            SKETCHES[name](Sketch(ax, theme))
            title = SKETCHES[name].title
            label = "\n".join(textwrap.wrap(f"{i + 1}  {title}" if numbered else title, 46))
            fig.text(left + 0.46 / columns, bottom - 0.05 / rows * 2, label,
                     ha="center", va="center", fontsize=9.5 if "\n" not in label else 8.5, color=c["ink"])
        fig.savefig(path, dpi=dpi, facecolor=c["frame"])
    plt.close(fig)


def main():
    directory = sys.argv[1] if len(sys.argv) > 1 else IMAGE_DIRECTORY
    count = render_all(directory)
    if len(sys.argv) > 1:                       # Übersichtsblätter zur Durchsicht, nur im eigenen Ordner
        for prefix in ("nu_", "vf_", "hx_"):
            names = [name for name in SKETCHES if name.startswith(prefix)]
            for theme in THEMES:
                overview(names, theme, os.path.join(directory, f"overview_{prefix}{theme}.png"))
    print(f"{count} Skizzen (hell und dunkel) in {directory}")


if __name__ == "__main__":
    main()
