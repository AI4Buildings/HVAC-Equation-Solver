"""
Tests der Wärmeübertragungs-Funktionen: Nusselt, ViewFactor, Effectiveness, CorrectionFactor
(heat_transfer.py).

Referenzen unabhängig von den hinterlegten Formeln:
- Sichtfaktoren: numerische Integration des Strahlungsaustauschs (Flächenintegral, in 2-D der Kern
  cos1*cos2/(2r), Strahlverfolgung bei gegenseitiger Verdeckung), Summen- und Gegenseitigkeitsregel
- ε-NTU: numerische Lösung der Bilanzgleichungen (Randwertproblem, Kastenverfahren für den Kreuzstrom,
  Reihenschaltung als lineares Gleichungssystem)
- Korrekturfaktor F: exakte Lösung jeder Stromführung (lineares Randwertproblem mit konstanten
  Koeffizienten über das Matrixexponential, Reihe für den reinen Kreuzstrom), F = NTU_Gegenstrom/NTU
- Nußelt-Korrelationen (empirisch): getrennt hingeschriebene Rechnung der Quelle, Grenzwerte,
  Stetigkeit an den Bereichsgrenzen, Vorschaltstrecke über das Integral der örtlichen Nußelt-Zahl
- im Programm: Blätter mit und ohne Einheiten, Umkehraufgaben, Parameterstudien, Meldungen

Ausführen mit:  python3 test_waermeuebertragung.py
"""
import math
import sys
import warnings

import numpy as np
from scipy.integrate import quad, solve_bvp, solve_ivp

warnings.filterwarnings("ignore")

import heat_transfer
from heat_transfer import CATALOG, CorrectionFactor, Effectiveness, Nusselt, ViewFactor, range_notes
from parser import display_name, parse_equations, validate_system
from solver import solve_parametric, solve_system
from unit_constraints import check_all_unit_consistency, propagate_all_units_complete
from units import get_initial_from_unit

PASSED = []
FAILED = []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(("OK  " if cond else "FAIL"), name, extra if not cond else "")


def close(a, b, rtol=1e-9, atol=0.0):
    return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= atol + rtol * np.abs(np.asarray(b, float))))


def pipeline(text):
    """Wie main.solve(): einlesen -> Einheiten-Startwerte -> lösen (ohne Fenster)."""
    eqs, variables, consts, sweeps, orig, uvals = parse_equations(text, parse_units=True)
    valid, message = validate_system(eqs, variables, consts)
    if not valid:
        return False, {}, message
    known_units = {v: uv.calc_unit for v, uv in uvals.items() if uv.calc_unit}
    units = propagate_all_units_complete(orig, known_units)
    init = {v: get_initial_from_unit(units[v]) for v in variables if units.get(v) is not None}
    if sweeps:
        result = solve_parametric(eqs, variables, sweeps, init, constants=dict(consts), original_equations=orig)
    else:
        result = solve_system(eqs, variables, init, constants=dict(consts), original_equations=orig)
    ok, solution, message = result[:3]
    return ok, {display_name(k): v for k, v in solution.items()}, message


def error_of(text):
    try:
        ok, _, message = pipeline(text)
        return "" if ok else message
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def units_of(text):
    orig, uvals = parse_equations(text, parse_units=True)[4:6]
    return propagate_all_units_complete(orig, {v: uv.calc_unit for v, uv in uvals.items() if uv.calc_unit})


# ---------------------------------------------------------------------------
print("\n=== Katalog ===")
# ---------------------------------------------------------------------------
import sketches

check("Katalog: 28 Nußelt-Korrelationen, 20 Sichtfaktoren, 12 Wärmeübertrager, 21 Korrekturfaktoren",
      [len(heat_transfer.entries(f)) for f in heat_transfer.FAMILIES] == [28, 20, 12, 21],
      str([len(heat_transfer.entries(f)) for f in heat_transfer.FAMILIES]))
check("Jede Anordnung hat eine Skizze, Formel, Quelle und Argumente",
      all(e.sketch in sketches.SKETCHES and e.formula and e.source and e.arguments and e.title and e.group
          for e in CATALOG.values()))
check("Jede Skizze wird verwendet", {e.sketch for e in CATALOG.values()} == set(sketches.SKETCHES),
      str(set(sketches.SKETCHES) - {e.sketch for e in CATALOG.values()}))
check("Schlüsselwörter einer Anordnung unterscheiden sich nicht nur in der Schreibweise",
      all(len({a.name.lower() for a in e.arguments}) == len(e.arguments) for e in CATALOG.values()))

# Der eingefügte Text jeder Anordnung wird vom Programm gelesen und gelöst
_SAMPLE = {'Re': 2.0e4, 'Pr': 0.71, 'Ra': 5.0e8, 'NTU': 1.5, 'C': 0.6, 'n': 2, 'Nu_forced': 40.0, 'Nu_free': 20.0,
           'eps': 0.55,
           'gamma': 30.0, 'beta': 30.0, 'phi': 60.0, 'alpha': 60.0, 'd': 0.02, 'L': 1.5, 'L_0': 1.0, 'H': 2.0, 'D': 0.1,
           'h': 1.0, 's': 0.05, 'R_1': 1.0, 'R_2': 0.4, 'R': 0.3, 'A': 0.4, 'B': 2.0, 'B_1': 1.0, 'B_2': 2.0,
           'x': 1.2, 'y': 0.8, 'z': 0.6, 'a': 1.1, 'b': 0.7, 'c': 0.5, 'w_1': 3.0, 'w_2': 2.5, 'w_3': 2.0}
_bad = []
for entry in CATALOG.values():
    sample = dict(_SAMPLE)
    if entry.key == 'pipe_dittus_boelter':
        sample['n'] = 0.4
    if entry.key.startswith('layer'):
        sample['Ra'] = 5.0e5
    if entry.key == 'plate_cylinder_row':
        sample['L'] = 0.25
    if entry.key == 'sphere_disk':
        sample['L'] = 0.8
    lines = [f"{a.variable} = {sample[a.name]!r}" for a in entry.arguments
             if not a.variable.replace('.', '').isdigit()]
    text = "\n".join(lines) + "\n" + heat_transfer.insert_text(entry)
    try:
        ok, solution, message = pipeline(text)
        direct = entry.function(**{a.name: (float(a.variable) if a.variable.replace('.', '').isdigit()
                                            else sample[a.name]) for a in entry.arguments})
        if not ok or not close(solution[entry.result], direct, 1e-12):
            _bad.append(f"{entry.key}: {message} {solution.get(entry.result)} / {direct}")
    except Exception as error:
        _bad.append(f"{entry.key}: {type(error).__name__}: {error}")
check("Eingefügter Text aller 81 Anordnungen wird gelesen und ergibt den Funktionswert",
      len(CATALOG) == 81 and not _bad, "; ".join(_bad[:4]))
check("Eingefügter Text: Titel und Definitionen in eigenen Kommentarzeilen, wenn eine Zeile nicht reicht",
      heat_transfer.insert_text(heat_transfer.find('CorrectionFactor', 'crossflow_2rows_cmin_outside')) ==
      "{Cross flow, two tube rows, one pass, C_dot_min outside the tubes}\n"
      "{NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max}\n"
      "F = CorrectionFactor(crossflow_2rows_cmin_outside, NTU=NTU, C=C_star)",
      heat_transfer.insert_text(heat_transfer.find('CorrectionFactor', 'crossflow_2rows_cmin_outside')))
check("Wärmeübertrager: Effectiveness und CorrectionFactor mit denselben Größen wie im Skriptum - "
      "NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max (Argument C, eingefügt als C_star), U statt k",
      all(e.length == "NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max"
          and [(a.name, a.variable, a.description) for a in e.arguments if a.name in ('NTU', 'C')]
          == [('NTU', 'NTU', 'number of transfer units, NTU = U·A/C_dot_min'),
              ('C', 'C_star', 'capacity rate ratio C* = C_dot_min/C_dot_max (0 ... 1)')][:len([a for a in e.arguments if a.name in ('NTU', 'C')])]
          and not any(old in e.title + e.formula + e.remark + e.length for old in ('k·A', 'kA', 'C_min', 'C_max', 'stream 1'))
          for family in ('Effectiveness', 'CorrectionFactor') for e in heat_transfer.entries(family))
      and "Q_dot = U·A·ΔT_log·F" in heat_transfer.find('CorrectionFactor', 'counterflow').remark
      and "Q_dot = ε·C_dot_min·(T_h,in - T_c,in)" in heat_transfer.find('Effectiveness', 'counterflow').remark)
check("Darstellung der Formelzeichen (typeset): Punkt über C, m, Q; Index tiefgestellt; Namen von Anordnungen und "
      "Aufrufe bleiben wörtlich",
      heat_transfer.typeset("NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max")
      == [("NTU = U·A/Ċ", False), ("min", True), (", C* = Ċ", False), ("min", True), ("/Ċ", False), ("max", True)]
      and "".join(a for a, _ in heat_transfer.typeset("C_dot = m_dot·c_p, Q_dot_max, T_h,in, ΔT_log, Nu_lam, φ_12, f_1(Pr)"))
      == "Ċ = ṁ·cp, Q\u0307max, Th,in, ΔTlog, Nulam, φ12, f1(Pr)"
      and [a for a, low in heat_transfer.typeset("Q_dot_max, T_h,in, ΔT_log, f_1(Pr), T_∞") if low] == ["max", "h,in", "log", "1", "∞"]
      and heat_transfer.typeset("see crossflow_unmixed_exact; eps = Effectiveness(counterflow, NTU=NTU, C=C_star), plate_turbulent")
      == [("see crossflow_unmixed_exact; eps = Effectiveness(counterflow, NTU=NTU, C=C_star), plate_turbulent", False)]
      and heat_transfer.typeset_plain("Cross flow, C_dot_max mixed, C_dot_min unmixed") == "Cross flow, Ċₘₐₓ mixed, Ċₘᵢₙ unmixed"
      and heat_transfer.typeset_plain("T_h,in - T_c,in") == "T_h,in - T_c,in"
      and heat_transfer.typeset_markdown("C* = C_dot_min/C_dot_max") == "C* = Ċ<sub>min</sub>/Ċ<sub>max</sub>")
check("Darstellung: jeder Katalogtext lässt sich setzen; der Text für das Blatt bleibt in der Schreibweise zum Tippen",
      all("".join(a for a, _ in heat_transfer.typeset(text)).replace("\u0307", "") != "" or not text
          for e in CATALOG.values() for text in (e.title, e.formula, e.length, e.validity, e.remark))
      and all("Ċ" not in heat_transfer.insert_text(e) and "₁" not in heat_transfer.insert_text(e) for e in CATALOG.values())
      and len(heat_transfer.help_segments()) == len(heat_transfer.help_lines())
      and all("".join(a for a, _ in row).startswith("  " + heat_transfer.signature(e) + ": ")
              for e in CATALOG.values() for row in heat_transfer.help_segments()
              if "".join(a for a, _ in row).startswith("  " + e.key + "(")))
check("README-Tabellen: die für alle Anordnungen gleichen Definitionen stehen einmal über der Tabelle, "
      "Formelzeichen mit <sub>, Sterne sind maskiert",
      "Definitions for all arrangements: NTU = U·A/Ċ<sub>min</sub>, C\\* = Ċ<sub>min</sub>/Ċ<sub>max</sub>" in heat_transfer.table_lines()
      and sum("Definitions for all arrangements" in line for line in heat_transfer.table_lines()) == 2
      and "| Arrangement | Arguments | Description | Validity |" in heat_transfer.table_lines()
      and "| Arrangement | Arguments | Description | Characteristic length, validity |" in heat_transfer.table_lines())
check("Eingefügter Text: Kommentarzeile mit Titel, Bezugslänge und Gültigkeit, dann der Aufruf",
      heat_transfer.insert_text(heat_transfer.find('Nusselt', 'cylinder_cross')) ==
      "{Cylinder in cross flow; L = π/2·D; 10 < Re < 1e7, 0.6 < Pr < 1000}\n"
      "Nu_L = Nusselt(cylinder_cross, Re=Re_L, Pr=Pr)", heat_transfer.insert_text(heat_transfer.find('Nusselt', 'cylinder_cross')))
check("Eingefügter Text: höchstens 80 Zeichen je Kommentarzeile, ein langer Gültigkeitsbereich in eigener Zeile",
      all(len(line) <= 80 for e in CATALOG.values() for line in heat_transfer.insert_text(e).splitlines()[:-1])
      and heat_transfer.insert_text(heat_transfer.find('Nusselt', 'free_horizontal_down')).splitlines()[1]
      == "{valid for 1e3 < Ra·f_1(Pr) < 1e10, Pr > 0.001}",
      str([line for e in CATALOG.values() for line in heat_transfer.insert_text(e).splitlines()[:-1] if len(line) > 80]))
check("Formeln im Auswahlfenster: Zeilen höchstens 62 Zeichen",
      all(len(line) <= 62 for e in CATALOG.values() for line in e.formula.splitlines()),
      str([(e.key, len(line)) for e in CATALOG.values() for line in e.formula.splitlines() if len(line) > 62]))


import os
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md"), encoding="utf-8") as _readme:
    _readme_text = _readme.read()
check("README: die Tabellen der Anordnungen entsprechen dem Katalog (heat_transfer.table_lines)",
      all(line in _readme_text for line in heat_transfer.table_lines() if line),
      str([line for line in heat_transfer.table_lines() if line and line not in _readme_text][:2]))
check("Hilfe: Zeilen der Liste höchstens 70 Zeichen", max(len(line) for line in heat_transfer.help_lines(70)) <= 70)


# ---------------------------------------------------------------------------
print("\n=== Sichtfaktoren gegen numerische Integration ===")
# ---------------------------------------------------------------------------
_GL = {}


def gauss(n, a=0.0, b=1.0):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    x, w = _GL[n]
    return a + (b - a) * (x + 1) / 2, w * (b - a) / 2


def area_integral(points_1, normals_1, weights_1, points_2, normals_2, weights_2, area_1):
    """F12 = 1/A1 * Doppelintegral cos1*cos2/(pi r^2) dA1 dA2 mit Stützstellen und Gewichten."""
    d = points_2[None, :, :] - points_1[:, None, :]
    r2 = (d * d).sum(-1)
    c1 = (d * normals_1[:, None, :]).sum(-1)
    c2 = -(d * normals_2[None, :, :]).sum(-1)
    kernel = np.where((c1 > 0) & (c2 > 0), c1 * c2 / (np.pi * r2 * r2), 0.0)
    return float(weights_1 @ kernel @ weights_2) / area_1


def rectangle(origin, u, v, n):
    """Stützstellen eines Rechtecks origin + s*u + t*v; die Normale ist u x v."""
    origin, u, v = (np.array(q, float) for q in (origin, u, v))
    s, ws = gauss(n)
    grid_s, grid_t = np.meshgrid(s, s, indexing='ij')
    points = origin + grid_s.reshape(-1, 1) * u + grid_t.reshape(-1, 1) * v
    normal = np.cross(u, v)
    area = np.linalg.norm(normal)
    weights = np.outer(ws, ws).ravel() * area
    return points, np.tile(normal / area, (len(points), 1)), weights


def disk(radius, z, normal_z, n=24, m=48):
    r, wr = gauss(n, 0.0, radius)
    t = (np.arange(m) + 0.5) * 2 * np.pi / m
    rr, tt = np.meshgrid(r, t, indexing='ij')
    points = np.c_[(rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel(), np.full(rr.size, z)]
    weights = (np.outer(wr * r, np.full(m, 2 * np.pi / m))).ravel()
    return points, np.tile([0.0, 0.0, normal_z], (len(points), 1)), weights


X, Y, Z = np.eye(3)
x, y, L = 1.3, 0.7, 0.9
reference = area_integral(*rectangle([0, 0, 0], [x, 0, 0], [0, y, 0], 16), *rectangle([0, 0, L], [0, y, 0], [x, 0, 0], 16), x * y)
check("rectangles_parallel (Gauß-Integration)", close(ViewFactor('rectangles_parallel', x=x, y=y, L=L), reference, 1e-6),
      f"{ViewFactor('rectangles_parallel', x=x, y=y, L=L)} / {reference}")
reference = area_integral(*disk(0.8, 0.0, 1.0), *disk(0.5, 0.6, -1.0), np.pi * 0.64)
check("disks_coaxial (Gauß-Integration)", close(ViewFactor('disks_coaxial', R_1=0.8, R_2=0.5, L=0.6), reference, 1e-6),
      f"{ViewFactor('disks_coaxial', R_1=0.8, R_2=0.5, L=0.6)} / {reference}")
# gemeinsame Kante: Summenregel im Würfel und im Quader (exakt)
check("rectangles_perpendicular: Würfel, gegenüber + 4 angrenzend = 1 (Summenregel)",
      close(ViewFactor('rectangles_parallel', x=1, y=1, L=1) + 4 * ViewFactor('rectangles_perpendicular', x=1, y=1, z=1),
            1.0, 1e-13))
check("rectangles_perpendicular: Quader 2 x 3 x 4, Summe über alle sechs Wände = 1",
      close(ViewFactor('rectangles_parallel', x=2, y=3, L=4)
            + 2 * ViewFactor('rectangles_perpendicular', x=2, y=3, z=4)
            + 2 * ViewFactor('rectangles_perpendicular', x=3, y=2, z=4), 1.0, 1e-13))
check("rectangles_perpendicular: Gegenseitigkeit A1*F12 = A2*F21",
      close(0.8 * ViewFactor('rectangles_perpendicular', x=1, y=0.8, z=0.5),
            0.5 * ViewFactor('rectangles_perpendicular', x=1, y=0.5, z=0.8), 1e-13))


def element_integral(points, normals, weights, element_normal):
    """Flächenelement im Ursprung: Integral cos1*cos2/(pi r^2) dA2."""
    r2 = (points * points).sum(1)
    c1 = points @ element_normal
    c2 = -(points * normals).sum(1)
    return float((np.where((c1 > 0) & (c2 > 0), c1 * c2 / (np.pi * r2 * r2), 0.0) * weights).sum())


a, b, c = 1.4, 0.9, 0.7
reference = element_integral(*rectangle([0, 0, c], [0, b, 0], [a, 0, 0], 60), Z)
check("element_rectangle_parallel", close(ViewFactor('element_rectangle_parallel', a=a, b=b, c=c), reference, 1e-9),
      f"{ViewFactor('element_rectangle_parallel', a=a, b=b, c=c)} / {reference}")
a, b, c = 1.1, 0.8, 0.6                       # Rechteck in der Ebene y = c: x in [0, b], z in [0, a]
reference = element_integral(*rectangle([0, c, 0], [b, 0, 0], [0, 0, a], 60), Z)
check("element_rectangle_perpendicular", close(ViewFactor('element_rectangle_perpendicular', a=a, b=b, c=c), reference, 1e-9),
      f"{ViewFactor('element_rectangle_perpendicular', a=a, b=b, c=c)} / {reference}")
# Rechtecke mit gemeinsamer Kante: der Kern des Flächenintegrals ist an der Kante singulär. Statt
# dessen das (oben mit glattem Kern geprüfte) Flächenelement über Fläche 1 integrieren - die Wand
# liegt links und rechts der Normalenebene des Elements: zwei Rechtecke der Breiten x0 und x - x0
x, y, z = 1.0, 0.8, 0.5
gx, wx = gauss(40, 0.0, x)
gy, wy = gauss(40, 0.0, y)
x0, y0 = np.meshgrid(gx, gy, indexing='ij')
element = (ViewFactor('element_rectangle_perpendicular', a=z, b=x0, c=y0)
           + ViewFactor('element_rectangle_perpendicular', a=z, b=x - x0, c=y0))
reference = float(wx @ element @ wy) / (x * y)
check("rectangles_perpendicular (Flächenelement über Fläche 1 integriert)",
      close(ViewFactor('rectangles_perpendicular', x=x, y=y, z=z), reference, 1e-6),
      f"{ViewFactor('rectangles_perpendicular', x=x, y=y, z=z)} / {reference}")
x, y, L = 1.3, 0.7, 0.9
gx, wx = gauss(24, 0.0, x)
gy, wy = gauss(24, 0.0, y)
x0, y0 = np.meshgrid(gx, gy, indexing='ij')
element = sum(ViewFactor('element_rectangle_parallel', a=a, b=b, c=L)
              for a in (x0, x - x0) for b in (y0, y - y0))
check("rectangles_parallel (Flächenelement über Fläche 1 integriert)",
      close(ViewFactor('rectangles_parallel', x=x, y=y, L=L), float(wx @ element @ wy) / (x * y), 1e-9))
x, y, z = 1.2, 0.7, 0.9                       # kleine Kugel: Raumwinkel / (4 pi)
points, _, weights = rectangle([0, 0, z], [x, 0, 0], [0, y, 0], 60)
reference = float((z / (points * points).sum(1) ** 1.5 * weights).sum()) / (4 * np.pi)
check("sphere_rectangle (Raumwinkel)", close(ViewFactor('sphere_rectangle', x=x, y=y, z=z), reference, 1e-9))
# Kugel endlicher Größe: jeder Punkt der Scheibe sieht die Kugel unter dem Raumwinkel einer Kappe;
# F21 = Mittel über die Scheibe von (Kugelschatten), F12 über Gegenseitigkeit
rs, R, L = 0.45, 0.8, 0.7
points, normals, weights = disk(R, L, -1.0, 40, 8)
dist = np.linalg.norm(points, axis=1)
# diffuse Strahlung eines Flächenelements auf eine Kugel: F = (rs/dist)^2 * cos(Winkel zur Normalen)
f21 = float(((rs / dist) ** 2 * (L / dist) * weights).sum()) / (np.pi * R * R)
check("sphere_disk (Kugelradius 0.45, über Gegenseitigkeit)",
      close(ViewFactor('sphere_disk', R=R, L=L), f21 * np.pi * R * R / (4 * np.pi * rs * rs), 1e-9),
      f"{ViewFactor('sphere_disk', R=R, L=L)} / {f21 * R * R / (4 * rs * rs)}")
check("spheres_concentric / cylinders_concentric: Gegenseitigkeit mit F21 = 1",
      close(ViewFactor('spheres_concentric', R_1=1.0, R_2=0.4), 0.16) and close(ViewFactor('cylinders_concentric', R_1=1.0, R_2=0.4), 0.4))


def strip(p0, p1, n=1500):
    """Lange Platte im Schnitt von p0 nach p1; die Normale zeigt nach links der Laufrichtung."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    s, w = gauss(n)
    d = p1 - p0
    length = np.hypot(*d)
    return p0 + s[:, None] * d, np.tile(np.array([-d[1], d[0]]) / length, (n, 1)), w * length, length


def circle(centre, radius, n=1500, outward=True):
    t = (np.arange(n) + 0.5) * 2 * np.pi / n
    normal = np.c_[np.cos(t), np.sin(t)]
    return np.array(centre) + radius * normal, normal if outward else -normal, np.full(n, 2 * np.pi * radius / n), 2 * np.pi * radius


def long_surfaces(surface_1, surface_2):
    """Sichtfaktor sehr langer Flächen: 1/L1 * Doppelintegral cos1*cos2/(2r) ds1 ds2."""
    (p1, n1, w1, length_1), (p2, n2, w2, _) = surface_1, surface_2
    d = p2[None] - p1[:, None]
    r = np.hypot(d[..., 0], d[..., 1])
    c1 = (d * n1[:, None]).sum(-1)
    c2 = -(d * n2[None]).sum(-1)
    kernel = np.where((c1 > 0) & (c2 > 0), c1 * c2 / (2 * r ** 3), 0.0)
    return float(w1 @ kernel @ w2) / length_1


B, H = 1.4, 0.6
check("plates_parallel", close(ViewFactor('plates_parallel', B=B, H=H),
                               long_surfaces(strip((0, 0), (B, 0)), strip((B, H), (0, H))), 1e-9))
check("plates_parallel_symmetric", close(ViewFactor('plates_parallel_symmetric', B_1=0.9, B_2=1.6, H=H),
                                         long_surfaces(strip((0, 0), (0.9, 0)), strip((1.25, H), (-0.35, H))), 1e-9))
check("plates_perpendicular (singulär an der Kante: 1e-3)",
      close(ViewFactor('plates_perpendicular', B=B, H=H),
            long_surfaces(strip((0, 0), (B, 0), 2500), strip((0, H), (0, 0), 2500)), 1e-3))
for angle in (50.0, 90.0, 130.0):
    tip = (math.cos(math.radians(angle)), math.sin(math.radians(angle)))
    check(f"plates_inclined, alpha = {angle:g}° (singulär an der Kante: 1e-3)",
          close(ViewFactor('plates_inclined', alpha=angle),
                long_surfaces(strip((0, 0), (1, 0), 2500), strip(tip, (0, 0), 2500)), 1e-3))
corner_a, corner_b, corner_c = np.array([0.0, 0.0]), np.array([5.1, 0.0]), np.array([3.2, 3.3])
check("triangle (singulär an der Ecke: 1e-3)",
      close(ViewFactor('triangle', w_1=5.1, w_2=np.hypot(*(corner_c - corner_b)), w_3=np.hypot(*(corner_a - corner_c))),
            long_surfaces(strip(corner_a, corner_b, 2500), strip(corner_b, corner_c, 2500)), 1e-3))
check("triangle: Summe der Sichtfaktoren einer Seite = 1",
      close(ViewFactor('triangle', w_1=3, w_2=2.5, w_3=2) + ViewFactor('triangle', w_1=3, w_2=2, w_3=2.5), 1.0, 1e-13))
check("cylinders_parallel", close(ViewFactor('cylinders_parallel', R_1=1.0, R_2=0.6, L=0.7),
                                  long_surfaces(circle((0, 0), 1.0), circle((2.3, 0), 0.6)), 1e-6))
check("cylinders_parallel: Gegenseitigkeit",
      close(1.0 * ViewFactor('cylinders_parallel', R_1=1.0, R_2=0.6, L=0.7),
            0.6 * ViewFactor('cylinders_parallel', R_1=0.6, R_2=1.0, L=0.7), 1e-13))
check("cylinders_concentric (Integration, von außen nach innen)",
      close(ViewFactor('cylinders_concentric', R_1=1.0, R_2=0.4),
            long_surfaces(circle((0, 0), 1.0, outward=False), circle((0, 0), 0.4)), 1e-6))
for near, text in ((0.4, "Platte neben dem Zylinder"), (0.0, "Kante unter der Achse"), (-0.5, "Platte reicht unter den Zylinder")):
    check(f"plate_cylinder, A = {near:g} ({text})",
          close(ViewFactor('plate_cylinder', R=0.25, A=near, B=1.5, H=0.6),
                long_surfaces(strip((-1.5, 0), (-near, 0)), circle((0, 0.6), 0.25)), 1e-6))


def cylinder_row(D, pitch, n=200001):
    """Unendliche Platte - Zylinderreihe: Anteil der diffusen Strahlen, die einen Zylinder treffen."""
    sin_t = np.linspace(-1, 1, n)[1:-1]                    # diffuse Abstrahlung in 2-D: sin(theta) gleichverteilt
    cos_t = np.sqrt(1 - sin_t ** 2)
    # ein Strahl der Richtung theta trifft, wenn sein Abstand zur nächsten Achse < D/2 ist; über den
    # Startpunkt gemittelt ist das der Anteil D / (Teilung * cos(theta)), höchstens 1
    return float(np.minimum(1.0, D / (pitch * cos_t)).mean())


for ratio in (0.25, 0.5, 0.8, 1.0):
    check(f"plate_cylinder_row, D/L = {ratio:g} (Strahlverfolgung mit gegenseitiger Verdeckung)",
          close(ViewFactor('plate_cylinder_row', D=ratio, L=1.0), cylinder_row(ratio, 1.0), 1e-4),
          f"{ViewFactor('plate_cylinder_row', D=ratio, L=1.0)} / {cylinder_row(ratio, 1.0)}")
# --- langes Flächenelement und dünner Zylinder (Fühler) im Schnitt: Fläche 1 ist das Element bzw. der Zylinder ---
def strip_element(normal, p0, p1, n=4000):
    """Langes, schmales Flächenelement im Ursprung: Integral cos1*cos2/(2r) ds2 über die Platte p0-p1
    (der Kern des Doppelintegrals langer Flächen für einen Punkt von Fläche 1; die Platte ist dünn)."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    s, w = gauss(n)
    d = p1 - p0
    length = np.hypot(*d)
    points = p0 + s[:, None] * d
    r = np.hypot(points[:, 0], points[:, 1])
    c1 = points @ np.array(normal, float)
    c2 = np.abs(points @ (np.array([-d[1], d[0]]) / length))
    return float((np.where(c1 > 0, c1 * c2 / (2 * r ** 3), 0.0) * w * length).sum())


for A, B, H, text in ((0.4, 2.0, 0.7, "Platte neben der Normale"), (0.0, 1.0, 1.0, "Kante auf der Normale"),
                      (-0.5, 5.5, 1.5, "Platte reicht über das Element hinaus"), (-3.0, -1.0, 2.0, "Platte auf der anderen Seite")):
    check(f"element_plate_parallel, A = {A:g} ({text})",
          close(ViewFactor('element_plate_parallel', A=A, B=B, H=H), strip_element((0, 1), (A, H), (B, H)), 1e-9),
          f"{ViewFactor('element_plate_parallel', A=A, B=B, H=H)} / {strip_element((0, 1), (A, H), (B, H))}")
for H, C in ((1.5, 0.5), (1.5, 5.5), (0.3, 2.0), (2.0, 0.05)):
    check(f"element_plate_perpendicular, H = {H:g}, C = {C:g}",
          close(ViewFactor('element_plate_perpendicular', H=H, C=C), strip_element((0, 1), (C, 0), (C, H)), 1e-9),
          f"{ViewFactor('element_plate_perpendicular', H=H, C=C)} / {strip_element((0, 1), (C, 0), (C, H))}")
check("element_plate_perpendicular: Platte am Element (C = 0) füllt den halben Halbraum",
      close(ViewFactor('element_plate_perpendicular', H=1.0, C=0.0), 0.5, 1e-15))
# Grenzfall der Funktionen für endliche Rechtecke: sehr große Tiefe, beide Hälften (x 2)
_deep = 1e7
check("element_plate_parallel = Grenzfall von element_rectangle_parallel für große Tiefe",
      close(ViewFactor('element_plate_parallel', A=0.4, B=2.0, H=0.7),
            2 * (ViewFactor('element_rectangle_parallel', a=2.0, b=_deep, c=0.7)
                 - ViewFactor('element_rectangle_parallel', a=0.4, b=_deep, c=0.7)), 1e-9))
check("element_plate_perpendicular = Grenzfall von element_rectangle_perpendicular für große Tiefe",
      close(ViewFactor('element_plate_perpendicular', H=1.5, C=0.5),
            2 * ViewFactor('element_rectangle_perpendicular', a=1.5, b=_deep, c=0.5), 1e-9))
# Summenregel in einem Raum mit Rechteckquerschnitt (6 x 3, Punkt bei x = 0.5, y = 1.5): je Seite des Elements 1
_L, _Hr, _xs, _ys = 6.0, 3.0, 0.5, 1.5
_up = (ViewFactor('element_plate_perpendicular', H=_Hr - _ys, C=_xs),
       ViewFactor('element_plate_parallel', A=-_xs, B=_L - _xs, H=_Hr - _ys),
       ViewFactor('element_plate_perpendicular', H=_Hr - _ys, C=_L - _xs))
_window = (ViewFactor('element_plate_parallel', A=-_ys, B=_Hr - _ys, H=_xs),
           ViewFactor('element_plate_perpendicular', H=_xs, C=_Hr - _ys),
           ViewFactor('element_plate_perpendicular', H=_xs, C=_ys))
_back = (ViewFactor('element_plate_parallel', A=-_ys, B=_Hr - _ys, H=_L - _xs),
         ViewFactor('element_plate_perpendicular', H=_L - _xs, C=_Hr - _ys),
         ViewFactor('element_plate_perpendicular', H=_L - _xs, C=_ys))
check("Flächenelement im Raum: Summe der Sichtfaktoren je Seite = 1 (oben, Fensterseite, Rückwand)",
      close(sum(_up), 1.0, 1e-14) and close(sum(_window), 1.0, 1e-14) and close(sum(_back), 1.0, 1e-14),
      f"{sum(_up)} {sum(_window)} {sum(_back)}")
check("Flächenelement im Raum: Werte der Beispielaufgabe (4 Stellen)",
      [round(v, 4) for v in _up] == [0.3419, 0.6405, 0.0176] and [round(v, 4) for v in _window] == [0.9487, 0.0257, 0.0257]
      and [round(v, 4) for v in _back] == [0.2631, 0.3684, 0.3684], f"{_up} {_window} {_back}")
# Strahlungstemperaturen der Beispielaufgabe: sigma*T_pr^4 = Summe F*J (Radiositäten auf 0.01 W/m² gegeben)
_J = {1: 474.40, 2: 421.67, 3: 441.67, 4: 441.44}             # Fassade, Decke, Rückwand, Boden
_sigma = 5.670374419e-8


def _t_pr(parts):
    return (sum(f * _J[j] for f, j in parts) / _sigma) ** 0.25 - 273.15


_t_up = _t_pr(zip(_up, (1, 2, 3)))
_t_down = _t_pr(zip(_up, (1, 4, 3)))                           # unten wie oben, Boden statt Decke (Punkt auf halber Höhe)
_t_window = _t_pr(zip(_window, (1, 2, 4)))
_t_back = _t_pr(zip(_back, (3, 2, 4)))
check("Beispielaufgabe: Strahlungstemperaturen der Halbräume und Asymmetrie",
      [round(t, 2) for t in (_t_up, _t_down, _t_window, _t_back)] == [23.66, 25.77, 28.93, 22.67]
      and round(_t_up - _t_down, 2) == -2.11 and round(_t_window - _t_back, 2) == 6.27,
      f"{_t_up} {_t_down} {_t_window} {_t_back}")
# dünner Zylinder: unabhängig vom Radius; gegen das Doppelintegral und über Gegenseitigkeit mit plate_cylinder
for near, text in ((0.4, "Platte neben dem Zylinder"), (0.0, "Kante unter der Achse"), (-0.5, "Platte reicht unter den Zylinder")):
    for radius in (0.25, 0.02):
        check(f"cylinder_plate, A = {near:g}, R = {radius:g} ({text})",
              close(ViewFactor('cylinder_plate', A=near, B=1.5, H=0.6),
                    long_surfaces(circle((0, 0.6), radius), strip((-1.5, 0), (-near, 0))), 1e-6),
              f"{ViewFactor('cylinder_plate', A=near, B=1.5, H=0.6)} / "
              f"{long_surfaces(circle((0, 0.6), radius), strip((-1.5, 0), (-near, 0)))}")
    check(f"cylinder_plate, A = {near:g}: Gegenseitigkeit mit plate_cylinder",
          close(2 * np.pi * 0.25 * ViewFactor('cylinder_plate', A=near, B=1.5, H=0.6),
                (1.5 - near) * ViewFactor('plate_cylinder', R=0.25, A=near, B=1.5, H=0.6), 1e-14))
_sensor = (ViewFactor('cylinder_plate', A=-_ys, B=_Hr - _ys, H=_xs), ViewFactor('cylinder_plate', A=-_xs, B=_L - _xs, H=_Hr - _ys),
           ViewFactor('cylinder_plate', A=-_ys, B=_Hr - _ys, H=_L - _xs), ViewFactor('cylinder_plate', A=-_xs, B=_L - _xs, H=_ys))
check("Zylinderfühler im Raum: Summe = 1, Werte und Temperatur der Beispielaufgabe",
      close(sum(_sensor), 1.0, 1e-14) and [round(v, 4) for v in _sensor] == [0.3976, 0.2588, 0.0848, 0.2588]
      and round(_t_pr(zip(_sensor, (1, 2, 3, 4))), 2) == 25.23, f"{_sensor} {_t_pr(zip(_sensor, (1, 2, 3, 4)))}")
check("Sichtfaktoren hängen nur von Verhältnissen ab (mm statt m)",
      close(ViewFactor('rectangles_parallel', x=1300, y=700, L=900), ViewFactor('rectangles_parallel', x=1.3, y=0.7, L=0.9), 1e-13))
check("Sichtfaktoren: Vektoren", np.asarray(ViewFactor('plates_parallel', B=np.array([1.0, 2.0, 4.0]), H=1.0)).shape == (3,))


# ---------------------------------------------------------------------------
print("\n=== ε-NTU gegen numerische Lösungen der Bilanzgleichungen ===")
# ---------------------------------------------------------------------------
_POINTS = [(n, c) for n in (0.3, 1.0, 2.5, 6.0) for c in (0.2, 0.6, 1.0)]


def two_streams(N, C, counter):
    """Strom 1 = C_min (tritt mit 1 ein), Strom 2 tritt mit 0 ein; Randwertproblem."""
    def rhs(_, T):
        d = T[0] - T[1]
        return np.vstack([-N * d, (-1 if counter else 1) * N * C * d])

    def bc(a, b):
        return np.array([a[0] - 1, b[1] if counter else a[1]])
    grid = np.linspace(0, 1, 50)
    solution = solve_bvp(rhs, bc, grid, np.vstack([1 - 0.5 * grid, 0.2 + 0 * grid]), tol=1e-10, max_nodes=200000)
    return 1 - solution.sol(1)[0]


check("counterflow (Randwertproblem)", all(close(Effectiveness('counterflow', NTU=n, C=c), two_streams(n, c, True), 1e-9)
                                           for n, c in _POINTS))
check("parallelflow (Randwertproblem)", all(close(Effectiveness('parallelflow', NTU=n, C=c), two_streams(n, c, False), 1e-9)
                                            for n, c in _POINTS))


def one_mixed(N, C, mixed_is_cmin):
    """Ein Strom quervermischt: Bilanz des vermischten Stroms längs seines Wegs (C_min = 1)."""
    c_unmixed, c_mixed = (1 / C, 1.0) if mixed_is_cmin else (1.0, 1 / C)
    ntu_unmixed = N / c_unmixed
    result = solve_ivp(lambda _, T: [(c_unmixed / c_mixed) * (1.0 - T[0]) * (1 - math.exp(-ntu_unmixed))],
                       (0, 1), [0.0], rtol=1e-11, atol=1e-13)
    return c_mixed * result.y[0, -1]


check("crossflow_cmax_mixed (Integration der Bilanz)",
      all(close(Effectiveness('crossflow_cmax_mixed', NTU=n, C=c), one_mixed(n, c, False), 1e-9) for n, c in _POINTS))
check("crossflow_cmin_mixed (Integration der Bilanz)",
      all(close(Effectiveness('crossflow_cmin_mixed', NTU=n, C=c), one_mixed(n, c, True), 1e-9) for n, c in _POINTS))


def both_mixed(N, C):
    """Beide Ströme quervermischt: lineares System der Mitteltemperaturen."""
    n1, n2 = N, N * C
    f1, f2 = (1 - math.exp(-n1)) / n1, (1 - math.exp(-n2)) / n2
    m1, m2 = np.linalg.solve(np.array([[1, -(1 - f1)], [-(1 - f2), 1]]), [f1, 0])
    return 1 - (m2 + (1 - m2) * math.exp(-n1))


check("crossflow_mixed (lineares System)", all(close(Effectiveness('crossflow_mixed', NTU=n, C=c), both_mixed(n, c), 1e-12)
                                                for n, c in _POINTS))


def unmixed_box(N, C, n):
    """Beide unvermischt: Kastenverfahren 2. Ordnung auf n x n Zellen (Strom 1 = C_min in x)."""
    a, b = N / n / 2, N * C / n / 2
    det = (1 + a) * (1 + b) - a * b
    t1 = np.ones(n)
    for _ in range(n):
        t2 = 0.0
        for j in range(n):
            r1, r2 = (1 - a) * t1[j] + a * t2, b * t1[j] + (1 - b) * t2
            t1[j], t2 = (r1 * (1 + b) + a * r2) / det, ((1 + a) * r2 + b * r1) / det
    return 1 - t1.mean()


def unmixed_reference(N, C, n=60):
    coarse, fine = unmixed_box(N, C, n), unmixed_box(N, C, 2 * n)
    return fine + (fine - coarse) / 3                      # Richardson


_unmixed = {(n, c): unmixed_reference(n, c) for n, c in ((0.5, 0.5), (1.0, 1.0), (3.0, 0.25), (5.0, 1.0))}
check("crossflow_unmixed_exact (Kastenverfahren mit Richardson-Extrapolation)",
      all(close(Effectiveness('crossflow_unmixed_exact', NTU=n, C=c), value, 1e-6) for (n, c), value in _unmixed.items()),
      str({k: (v, Effectiveness('crossflow_unmixed_exact', NTU=k[0], C=k[1])) for k, v in _unmixed.items()}))
check("crossflow_unmixed: Näherung der Tabelle, höchstens 4 % neben der exakten Lösung",
      all(close(Effectiveness('crossflow_unmixed', NTU=n, C=c), Effectiveness('crossflow_unmixed_exact', NTU=n, C=c), 0.04)
          for n in (0.25, 0.5, 1, 2, 3, 5, 7) for c in (0.25, 0.5, 0.75, 1.0)))
check("crossflow_unmixed: Formel der Tabelle wörtlich",
      close(Effectiveness('crossflow_unmixed', NTU=2.0, C=0.5),
            1 - math.exp(2.0 ** 0.22 / 0.5 * (math.exp(-0.5 * 2.0 ** 0.78) - 1)), 1e-13))


def shell_one_two(N, C, tube_is_cmin):
    """Ein Mantelgang (quervermischt), zwei Rohrgänge je mit der halben Fläche; Randwertproblem."""
    c_tube, c_shell = (1.0, 1 / C) if tube_is_cmin else (1 / C, 1.0)

    def rhs(_, T):
        shell, first, second = T
        return np.vstack([-(N / 2) / c_shell * ((shell - first) + (shell - second)),
                          (N / 2) / c_tube * (shell - first), -(N / 2) / c_tube * (shell - second)])

    def bc(a, b):
        return np.array([a[0] - 1, a[1], b[1] - b[2]])
    grid = np.linspace(0, 1, 60)
    solution = solve_bvp(rhs, bc, grid, np.vstack([1 - 0.3 * grid, 0.3 * grid, 0.5 + 0 * grid]), tol=1e-10,
                         max_nodes=200000)
    return c_tube * solution.sol(0)[2]


check("shell_tube (Randwertproblem, Rohr- bzw. Mantelstrom als C_min)",
      all(close(Effectiveness('shell_tube', NTU=n, C=c), shell_one_two(n, c, m), 1e-9) for n, c in _POINTS for m in (True, False)))


def shells_in_series(N, C, count):
    """count gleiche Apparate im Gegenstrom hintereinander: lineares System der Zwischentemperaturen."""
    single = float(Effectiveness('shell_tube', NTU=N / count, C=C))
    matrix, right = np.zeros((2 * count, 2 * count)), np.zeros(2 * count)
    for k in range(1, count + 1):                          # a_k: Strom A nach Apparat k, b_k: Strom B nach Apparat k
        ia, ib = k - 1, count + k - 1
        matrix[ia, ia] = matrix[ib, ib] = 1
        if k > 1:
            matrix[ia, ia - 1], matrix[ib, ia - 1] = -(1 - single), -C * single
        else:
            right[ia], right[ib] = 1 - single, C * single
        if k < count:
            matrix[ia, count + k], matrix[ib, count + k] = -single, -(1 - C * single)
    return 1 - np.linalg.solve(matrix, right)[count - 1]


check("shell_tube_n (Reihenschaltung im Gegenstrom, n = 1 ... 4)",
      all(close(Effectiveness('shell_tube_n', NTU=n, C=c, n=k), shells_in_series(n, c, k), 1e-12)
          for n in (0.5, 2.0, 5.0) for c in (0.3, 0.8, 1.0) for k in (1, 2, 3, 4)))
check("single_stream = 1 - exp(-NTU); jede Anordnung geht für C = 0 in diesen Wert über",
      all(close(Effectiveness(e.key, NTU=1.7, C=0.0), 1 - math.exp(-1.7), 1e-12)
          for e in heat_transfer.entries('Effectiveness') if len(e.arguments) == 2)
      and close(Effectiveness('single_stream', NTU=1.7), 1 - math.exp(-1.7), 1e-15))
check("Stetig bei C -> 0 und C -> 1 (kein 0/0)",
      all(close(Effectiveness(e.key, NTU=2.0, C=1e-11), Effectiveness(e.key, NTU=2.0, C=0.0), 1e-9)
          and close(Effectiveness(e.key, NTU=2.0, C=1 - 1e-8), Effectiveness(e.key, NTU=2.0, C=1.0), 1e-7)
          for e in heat_transfer.entries('Effectiveness') if len(e.arguments) == 2))
check("Kreuzgegenstrom mit zwei/drei Durchgängen (Mitchell/Braun): Formel der Tabelle wörtlich",
      close(Effectiveness('crossflow_2pass', NTU=2.0, C=0.8),
            (1 - 0.0643 * 0.8 * (1 - math.exp(-0.548 * 2.0))) * (1 - math.exp(-0.4)) / (1 - 0.8 * math.exp(-0.4)), 1e-13)
      and close(Effectiveness('crossflow_3pass', NTU=2.0, C=0.8),
                (1 - 0.0411 * 0.8 * (1 - math.exp(-0.414 * 2.0))) * (1 - math.exp(-0.4)) / (1 - 0.8 * math.exp(-0.4)), 1e-13))


def passes_in_series(N, C, count):
    """count gleiche Kreuzstrom-Durchgänge (beide Ströme im Durchgang unvermischt, dazwischen vermischt) im
    Gegenstrom hintereinander: lineares System der Zwischentemperaturen, Durchgang aus dem Kastenverfahren."""
    single = unmixed_reference(N / count, C, n=30)
    matrix, right = np.zeros((2 * count, 2 * count)), np.zeros(2 * count)
    for k in range(1, count + 1):
        ia, ib = k - 1, count + k - 1
        matrix[ia, ia] = matrix[ib, ib] = 1
        if k > 1:
            matrix[ia, ia - 1], matrix[ib, ia - 1] = -(1 - single), -C * single
        else:
            right[ia], right[ib] = 1 - single, C * single
        if k < count:
            matrix[ia, count + k], matrix[ib, count + k] = -single, -(1 - C * single)
    return 1 - np.linalg.solve(matrix, right)[count - 1]


_multi = {(key, n, c): abs(float(Effectiveness(key, NTU=n, C=c)) - passes_in_series(n, c, count))
          for key, count in (('crossflow_2pass', 2), ('crossflow_3pass', 3))
          for n in (0.5, 1.0, 2.0, 3.0, 5.0) for c in (0.25, 0.5, 0.75, 1.0)}
check("Kreuzgegenstrom mit zwei/drei Durchgängen: Näherung höchstens 0.008 bzw. 0.005 neben der exakten Lösung "
      "(im Durchgang beide Ströme unvermischt, dazwischen vermischt; NTU bis 5) - kein Hinweis auf einen Druckfehler",
      max(v for (key, _, _), v in _multi.items() if key == 'crossflow_2pass') <= 0.008
      and max(v for (key, _, _), v in _multi.items() if key == 'crossflow_3pass') <= 0.005,
      str({key: max(v for (k, _, _), v in _multi.items() if k == key) for key in ('crossflow_2pass', 'crossflow_3pass')}))
check("Kreuzgegenstrom: ein Durchgang < zwei < drei < Gegenstrom",
      Effectiveness('crossflow_cmax_mixed', NTU=3.0, C=0.8) < Effectiveness('crossflow_2pass', NTU=3.0, C=0.8)
      < Effectiveness('crossflow_3pass', NTU=3.0, C=0.8) < Effectiveness('counterflow', NTU=3.0, C=0.8))
check("ε-NTU: Vektoren (Parameterstudie) wie Einzelwerte",
      close(Effectiveness('crossflow_unmixed_exact', NTU=np.array([0.5, 1.0, 3.0]), C=np.array([0.5, 1.0, 0.25])),
            [Effectiveness('crossflow_unmixed_exact', NTU=n, C=c) for n, c in ((0.5, 0.5), (1.0, 1.0), (3.0, 0.25))], 1e-13))


# ---------------------------------------------------------------------------
print("\n=== Korrekturfaktor F gegen exakte Lösungen der Stromführungen ===")
# ---------------------------------------------------------------------------
from scipy.linalg import expm
from scipy.special import gammainc


def ntu_counterflow(P, R):
    """NTU des Gegenstroms, der bei demselben Verhältnis R denselben Wirkungsgrad P erreicht."""
    return P / (1 - P) if abs(R - 1) < 1e-12 else math.log((1 - R * P) / (1 - P)) / (1 - R)


def linear_exchanger(A, direction, inlet_values, links):
    """
    Stromfäden mit dT/ds = A·T auf 0 ... 1 (konstante Koeffizienten): Eintritt bei s = 0 (direction +1) oder
    s = 1 (-1). inlet_values: {k: Eintrittstemperatur}; links: {k: j} = Strom k tritt mit dem Austritt von j
    ein. Liefert die Austrittstemperatur je Stromfaden.
    """
    n = A.shape[0]
    transfer, identity = expm(A), np.eye(n)
    inlet = lambda k: identity[k] if direction[k] > 0 else transfer[k]
    outlet = lambda k: transfer[k] if direction[k] > 0 else identity[k]
    rows = [inlet(k) if k in inlet_values else inlet(k) - outlet(links[k]) for k in range(n)]
    start = np.linalg.solve(np.array(rows), [inlet_values.get(k, 0.0) for k in range(n)])
    return [float(outlet(k) @ start) for k in range(n)]


def exact_shell(N, R, tube_passes):
    """Ein Mantelgang (quer vermischt, Strom 1), 2 oder 4 Rohrgänge mit gleicher Fläche. -> P des Mantelstroms"""
    g, c_tube = N / tube_passes, 1.0 / R
    A = np.zeros((tube_passes + 1, tube_passes + 1))
    direction = [1.0] + [1.0 if k % 2 == 0 else -1.0 for k in range(tube_passes)]
    for k in range(1, tube_passes + 1):
        A[0, 0] -= g
        A[0, k] += g
        A[k, k], A[k, 0] = -direction[k] * g / c_tube, direction[k] * g / c_tube
    out = linear_exchanger(A, direction, {0: 1.0, 1: 0.0}, {k: k - 1 for k in range(2, tube_passes + 1)})
    return 1.0 - out[0]


def exact_rows(N, R, rows, serpentine):
    """
    Rohrreihen im Kreuzstrom; Strom 1 = Rohrseite (N = U·A/C_Rohr, R = C_Rohr/C_außen), der äußere Strom ist
    unvermischt und quert die Reihen nacheinander. serpentine False: alle Reihen parallel (ein Durchgang);
    True: je Durchgang eine Reihe, gegensinnig, der äußere Strom quert den letzten Durchgang zuerst.
    Je Reihe: äußerer Stromfaden U_aus = T + (U_ein - T)·E, E = exp(-(U·A/Reihen)/C_außen). -> P der Rohrseite
    """
    c_outer = 1.0 / R
    E = math.exp(-(N / rows) / c_outer)
    kappa = c_outer / (1.0 if serpentine else 1.0 / rows) * (1 - E)
    A = np.zeros((rows, rows))
    if not serpentine:
        for k in range(rows):
            A[k, k] = -kappa
            for j in range(k):
                A[k, j] = kappa * (1 - E) * E ** (k - j - 1)
        out = linear_exchanger(A, [1.0] * rows, {k: 1.0 for k in range(rows)}, {})
        return 1.0 - sum(out) / rows
    direction = [-1.0 if k % 2 else 1.0 for k in range(rows)]
    for k in range(rows):
        A[k, k] = -kappa * direction[k]
        for j in range(k + 1, rows):
            A[k, j] = kappa * direction[k] * (1 - E) * E ** (j - k - 1)
    out = linear_exchanger(A, direction, {0: 1.0}, {k: k - 1 for k in range(1, rows)})
    return 1.0 - out[rows - 1]


def exact_cross(N, R):
    """Reiner Kreuzstrom (Reihe über unvollständige Gammafunktionen)."""
    k = np.arange(1, int(max(N, R * N) + 12 * math.sqrt(max(N, R * N)) + 40))
    return float((gammainc(k, N) * gammainc(k, R * N)).sum() / (R * N))


def exact_plate(N, R, counter, parallel):
    """
    Plattenwärmeübertrager mit vielen Platten; Strom 1 (N, R) in einem Durchgang, Strom 2 in counter + parallel
    Durchgängen: Strom 1 teilt sich auf die Abschnitte, Strom 2 durchläuft sie nacheinander. -> P von Strom 1
    """
    m = counter + parallel
    n2, r2 = N * R / m, m / R                               # je Abschnitt, bezogen auf Strom 2
    cf = n2 / (1 + n2) if abs(r2 - 1) < 1e-12 else ((1 - math.exp(-n2 * (1 - r2))) / (1 - r2 * math.exp(-n2 * (1 - r2))))
    par = (1 - math.exp(-n2 * (1 + r2))) / (1 + r2)
    return (1 - (1 - cf) ** counter * (1 - par) ** parallel) / R


_EXACT = {
    'parallelflow': lambda N, R: (1 - math.exp(-N * (1 + R))) / (1 + R),
    'shell_tube': lambda N, R: exact_shell(N, R, 2),
    'shell_tube_4': lambda N, R: exact_shell(N, R, 4),
    'crossflow_unmixed': exact_cross,
    'crossflow_2rows': lambda N, R: exact_rows(N, R, 2, False),
    'crossflow_3rows': lambda N, R: exact_rows(N, R, 3, False),
    'crossflow_2rows_2pass': lambda N, R: exact_rows(N, R, 2, True),
    'crossflow_3rows_3pass': lambda N, R: exact_rows(N, R, 3, True),
    'plate_1_2': lambda N, R: exact_plate(N, R, 1, 1),
    'plate_1_3': lambda N, R: exact_plate(N, R, 2, 1),
    'plate_1_4': lambda N, R: exact_plate(N, R, 2, 2),
}
# Konstanten a, b, c, d wie in der Tabelle des Skriptums (VDI-Wärmeatlas 2013), hier ein zweites Mal abgeschrieben
_TABLE = {
    'parallelflow': (0.671, 2.110, 0.534, 0.500), 'shell_tube': (0.317, 2.090, 0.543, 0.500),
    'shell_tube_4': (0.274, 2.080, 0.624, 0.508), 'crossflow_unmixed': (0.433, 1.600, 0.267, 0.500),
    'crossflow_2rows': (0.158, 1.530, 0.705, 0.617), 'crossflow_3rows': (0.150, 1.380, 0.722, 0.596),
    'crossflow_2rows_2pass': (0.0737, 1.970, 0.553, 0.640), 'crossflow_3rows_3pass': (0.0332, 2.010, 0.540, 0.640),
    'plate_1_2': (0.272, 1.860, 0.529, 0.322), 'plate_1_3': (0.211, 1.850, 0.582, 0.292),
    'plate_1_4': (0.244, 1.900, 0.577, 0.323),
}


def exact_factor(key, N, R):
    P = _EXACT[key](N, R)
    return ntu_counterflow(P, R) / N if 0 < P < 1 and R * P < 1 else float('nan')


# Die exakten Lösungen rechnen mit den Größen von Strom 1 der Stromführung (N = U·A/C_dot_1, R = C_dot_1/C_dot_2:
# Mantelseite, Rohrseite der Rohrreihen, Strom mit einem Durchgang der Platten). Das Programm erhält wie im
# Skriptum NTU = U·A/C_dot_min und C* = C_dot_min/C_dot_max; bei den unsymmetrischen Stromführungen nennt der
# Name der Anordnung die Lage von C_dot_min: (Strom 1 führt C_dot_min, Strom 2 führt C_dot_min).
_KEYS = {key: (key, key) for key in ('parallelflow', 'shell_tube', 'shell_tube_4', 'crossflow_unmixed')}
_KEYS.update({key: (key + '_cmin_tubes', key + '_cmin_outside')
              for key in ('crossflow_2rows', 'crossflow_3rows', 'crossflow_2rows_2pass', 'crossflow_3rows_3pass')})
_KEYS.update({'plate_1_2': ('plate_1_2', 'plate_2_1'), 'plate_1_3': ('plate_1_3', 'plate_3_1'),
              'plate_1_4': ('plate_1_4', 'plate_4_1')})


def as_defined(N, R):
    """(NTU, C*, Strom 1 führt C_dot_min) aus den Größen N, R von Strom 1."""
    return (N, R, True) if R <= 1 else (N * R, 1 / R, False)


def program_factor(key, N, R, other=False):
    """F des Programms für die Stromführung key; other: die Anordnung mit C_dot_min im falschen Strom."""
    ntu, ratio, first = as_defined(N, R)
    return float(CorrectionFactor(_KEYS[key][0 if first != other else 1], NTU=ntu, C=ratio))


check("Gegenprobe der exakten Lösungen: Rohrbündel 1-2 = geschlossene Formel, eine Rohrreihe = ein Strom "
      "vermischt, viele Rohrreihen -> reiner Kreuzstrom, Platten mit C -> 0",
      close(exact_shell(1.3, 0.7, 2), Effectiveness('shell_tube', NTU=1.3, C=0.7), 1e-12)
      and close(exact_rows(1.3, 0.7, 1, False), (1 - math.exp(-(1 - math.exp(-1.3 * 0.7)) / 0.7)), 1e-12)
      and close(exact_rows(1.3, 0.7, 80, False), exact_cross(1.3, 0.7), 1e-5)
      and close(exact_plate(1.3, 1e-6, 1, 1), 1 - math.exp(-1.3), 1e-5)
      and close(exact_cross(2.0, 0.5), Effectiveness('crossflow_unmixed_exact', NTU=2.0, C=0.5), 1e-12))
check("Näherung F = 1/(1 + a·C*^(d·b)·NTU^b)^c mit den Konstanten der Tabelle, wörtlich (11 Stromführungen); "
      "führt der andere Strom C_dot_min (zweite Anordnung der Rohrreihen und Platten), mit (1 - d)·b",
      {k for pair in _KEYS.values() for k in pair} == {e.key for e in heat_transfer.entries('CorrectionFactor')}
      - {'counterflow', 'crossflow_npass', 'effectiveness'} and set(_KEYS) == set(_TABLE)
      and all(close(CorrectionFactor(_KEYS[key][0], NTU=1.7, C=0.6), (1 + a * 0.6 ** (d * b) * 1.7 ** b) ** -c, 1e-13)
              and close(CorrectionFactor(_KEYS[key][1], NTU=1.7, C=0.6), (1 + a * 0.6 ** ((d if _KEYS[key][0] == _KEYS[key][1] else 1 - d) * b) * 1.7 ** b) ** -c, 1e-13)
              for key, (a, b, c, d) in _TABLE.items()))
check("Zweite Anordnung = erste mit den Größen des anderen Stroms (NTU·C*, 1/C*) in der Gleichung der Tabelle",
      all(close(CorrectionFactor(_KEYS[key][1], NTU=1.7, C=0.6), (1 + a * (1 / 0.6) ** (d * b) * (1.7 * 0.6) ** b) ** -c, 1e-13)
          for key, (a, b, c, d) in _TABLE.items() if _KEYS[key][0] != _KEYS[key][1]))

_N_GRID = np.geomspace(0.05, 15.0, 45)
_deviation = {}                                             # (Stromführung, Bereich) -> größte Abweichung in %
_rms = {}                                                   # Stromführung -> (rms mit Strom 1, rms mit dem anderen Strom)
for _key in _TABLE:
    for _label, _ratios in (('gleich', (1.0,)), ('eng', np.geomspace(0.5, 2.0, 7)), ('weit', np.geomspace(0.2, 5.0, 9))):
        _worst, _sum, _sum_other, _count = 0.0, 0.0, 0.0, 0
        for _r in _ratios:
            for _n in _N_GRID:
                _f = exact_factor(_key, _n, _r)
                if not _f >= 0.75:
                    continue
                _fit = program_factor(_key, _n, _r)
                _other = program_factor(_key, _n, _r, other=True)       # Anordnung mit C_dot_min im falschen Strom
                _worst = max(_worst, abs(_fit - _f) / _f * 100)
                _sum, _sum_other, _count = _sum + (_fit - _f) ** 2, _sum_other + (_other - _f) ** 2, _count + 1
        _deviation[_key, _label] = _worst
        if _label == 'weit':
            _rms[_key] = (math.sqrt(_sum / _count), math.sqrt(_sum_other / _count))
check("Jede Zeile der Tabelle trifft bei gleichen Wärmekapazitätsströmen (C = 1) die exakte Lösung auf 1 % (F >= 0.75)",
      all(_deviation[key, 'gleich'] <= 1.0 for key in _TABLE), str({k: round(v, 2) for k, v in _deviation.items() if k[1] == 'gleich'}))
check("Genauigkeit wie im Auswahlfenster angegeben: 2.5 % für C* >= 0.5, 6.5 % für C* >= 0.2 (F >= 0.75) - "
      "C_dot_min in jedem der beiden Ströme",
      all(_deviation[key, 'eng'] <= 2.5 and _deviation[key, 'weit'] <= 6.5 for key in _TABLE),
      str({k: round(v, 2) for k, v in _deviation.items() if k[1] != 'gleich'}))
_asymmetric = ('crossflow_2rows', 'crossflow_3rows', 'crossflow_2rows_2pass', 'crossflow_3rows_3pass',
               'plate_1_2', 'plate_1_3', 'plate_1_4')
check("Lage von C_dot_min bei den unsymmetrischen Stromführungen (Rohrseite/außen bzw. ein/mehrere Durchgänge): "
      "mit der falschen der beiden Anordnungen ist die mittlere Abweichung von der exakten Lösung mindestens "
      "1.6-mal so groß, bei Kreuzgegenstrom und Platten mindestens 2.5-mal",
      all(_rms[key][1] >= 1.6 * _rms[key][0] for key in _asymmetric)
      and all(_rms[key][1] >= 2.5 * _rms[key][0] for key in _asymmetric[2:]), str({k: _rms[k] for k in _asymmetric}))
_a4, _b4, _c4, _d4 = _TABLE['shell_tube_4']
check("Symmetrische Stromführungen (d = 0.5): die Gleichung hängt nicht davon ab, welcher Strom C_dot_min führt "
      "(mit den Größen des anderen Stroms derselbe Wert); Rohrbündel 1-4 (d = 0.508): Unterschied höchstens 0.6 % "
      "(C* >= 0.5, F >= 0.75) - eine Anordnung genügt",
      all(close((1 + a * 0.4 ** (d * b) * 1.8 ** b) ** -c, (1 + a * 2.5 ** (d * b) * 0.72 ** b) ** -c, 1e-12)
          for a, b, c, d in (_TABLE[key] for key in ('parallelflow', 'shell_tube', 'crossflow_unmixed')))
      and close(3 * math.tanh(1.8 * math.sqrt(0.4) / 5), 3 * math.tanh(0.72 * math.sqrt(2.5) / 5), 1e-12)
      and all(close(CorrectionFactor('shell_tube_4', NTU=n, C=r), (1 + _a4 * r ** ((1 - _d4) * _b4) * n ** _b4) ** -_c4, 6e-3)
              for n in _N_GRID for r in np.geomspace(0.5, 1.0, 5) if exact_factor('shell_tube_4', n, r) >= 0.75))
check("Die beiden Anordnungen einer unsymmetrischen Stromführung: gleich bei C* = 1, verschieden bei C* < 1; "
      "in den Rohren ist F kleiner, wenn C_dot_min außen fließt (Kreuzgegenstrom, NTU = 2, C* = 0.5)",
      all(close(CorrectionFactor(a, NTU=1.5, C=1.0), CorrectionFactor(b, NTU=1.5, C=1.0), 1e-14)
          and abs(CorrectionFactor(a, NTU=1.5, C=0.5) - CorrectionFactor(b, NTU=1.5, C=0.5)) > 2e-3
          for a, b in _KEYS.values() if a != b)
      and CorrectionFactor('crossflow_2rows_2pass_cmin_outside', NTU=2.0, C=0.5)
      < CorrectionFactor('crossflow_2rows_2pass_cmin_tubes', NTU=2.0, C=0.5)
      and exact_factor('crossflow_2rows_2pass', 1.0, 2.0) < exact_factor('crossflow_2rows_2pass', 2.0, 0.5))

_npass = {}
for _passes in (4, 6, 10):
    for _label, _ratios in (('gleich', (1.0,)), ('eng', np.geomspace(0.5, 2.0, 7))):
        _worst = 0.0
        for _r in _ratios:
            for _n in np.geomspace(0.05, 30.0, 45):
                _p = exact_rows(_n, _r, _passes, True)
                _f = ntu_counterflow(_p, _r) / _n if 0 < _p < 1 and _r * _p < 1 else float('nan')
                if _f >= 0.75:
                    _ntu_d, _c_d, _ = as_defined(_n, _r)
                    _worst = max(_worst, abs(float(CorrectionFactor('crossflow_npass', NTU=_ntu_d, C=_c_d, n=_passes)) - _f) / _f * 100)
        _npass[_passes, _label] = _worst
check("crossflow_npass (n Durchgänge mit je einer Rohrreihe, gegensinnig): 1.5 % bei C* = 1, 4.5 % für C* >= 0.5 "
      "(C_dot_min in den Rohren oder außen)",
      all(_npass[p, 'gleich'] <= 1.5 and _npass[p, 'eng'] <= 4.5 for p in (4, 6, 10)), str(_npass))
check("crossflow_npass: Formel wörtlich, viele Durchgänge -> Gegenstrom (F -> 1), kleine x ohne 0/0",
      close(CorrectionFactor('crossflow_npass', NTU=3.0, C=0.8, n=5),
            5 / (3.0 * math.sqrt(0.8)) * 3 * math.sinh(3.0 / 5 * math.sqrt(0.8)) / (1 + 2 * math.cosh(3.0 / 5 * math.sqrt(0.8))), 1e-13)
      and close(CorrectionFactor('crossflow_npass', NTU=3.0, C=0.8, n=100000), 1.0, 1e-9)
      and close(CorrectionFactor('crossflow_npass', NTU=1e-3, C=1.0, n=10), 1 - 1e-8 / 6, 1e-12)
      and close(CorrectionFactor('crossflow_npass', NTU=2000.0, C=1.0, n=1), 1.5 / 2000.0, 1e-12))


def lmtd_factor(eps, N, C):
    """F aus den Temperaturen: C_dot_min-Strom von 1 auf 1 - eps, der andere von 0 auf eps·C*; U·A = N
    (C_dot_min = 1): F = Q_dot/(U·A·ΔT_log)."""
    a, b = 1 - eps * C, (1 - eps) - 0
    mean = a if abs(a - b) < 1e-13 else (a - b) / math.log(a / b)
    return eps / (N * mean)


check("effectiveness (exakt): F aus ε stimmt mit Q_dot = U·A·ΔT_log·F aus den Temperaturen - alle Stromführungen der ε-NTU-Familie",
      all(close(CorrectionFactor('effectiveness', eps=Effectiveness(e.key, NTU=n, C=c), NTU=n, C=c),
                lmtd_factor(float(Effectiveness(e.key, NTU=n, C=c)), n, c), 1e-10)
          for e in heat_transfer.entries('Effectiveness') if len(e.arguments) == 2
          for n in (0.3, 1.0, 2.5) for c in (0.2, 0.6, 1.0)))
check("effectiveness: Gegenstrom ergibt F = 1, stetig bei C* -> 1",
      all(close(CorrectionFactor('effectiveness', eps=Effectiveness('counterflow', NTU=n, C=c), NTU=n, C=c), 1.0, 1e-12)
          for n in (0.3, 2.0, 6.0) for c in (0.0, 0.3, 1.0))
      and close(CorrectionFactor('effectiveness', eps=0.6, NTU=2.0, C=1 - 1e-9), CorrectionFactor('effectiveness', eps=0.6, NTU=2.0, C=1.0), 1e-8))
check("effectiveness: exakt gleich der Definition F = NTU_Gegenstrom/NTU für die Stromführungen der Tabelle "
      "(Strom 1 führt C_dot_min; führt ihn Strom 2: ε = P_1·C_1, NTU = N_1·C_1, C* = 1/C_1 - dasselbe F)",
      all(close(CorrectionFactor('effectiveness', eps=_EXACT[key](1.4, 0.7), NTU=1.4, C=0.7), exact_factor(key, 1.4, 0.7), 1e-12)
          and close(CorrectionFactor('effectiveness', eps=_EXACT[key](1.4, 1.6) * 1.6, NTU=1.4 * 1.6, C=1 / 1.6),
                    exact_factor(key, 1.4, 1.6), 1e-12)
          for key in _TABLE))
check("Wie bei Effectiveness ist C* = C_dot_min/C_dot_max: Werte über 1 sind eine Meldung (jede Anordnung)",
      all('zwischen 0 und 1' in error_of("F = CorrectionFactor(" + e.key + ", "
                                         + ", ".join(f"{a.name}={ {'C': 1.6, 'NTU': 1.5, 'eps': 0.5, 'n': 4}[a.name]}"
                                                     for a in e.arguments) + ")")
          for e in heat_transfer.entries('CorrectionFactor')))
check("Grenzfälle: counterflow = 1; jede Näherung ergibt F = 1 für NTU = 0 und für C* = 0 (Phasenwechsel)",
      close(CorrectionFactor('counterflow', NTU=3.0, C=0.7), 1.0, 0)
      and all(close(CorrectionFactor(key, NTU=0.0, C=0.7), 1.0, 0) and close(CorrectionFactor(key, NTU=2.0, C=0.0), 1.0, 0)
              for pair in _KEYS.values() for key in pair)
      and close(CorrectionFactor('crossflow_npass', NTU=2.0, C=0.0, n=4), 1.0, 0)
      and close(CorrectionFactor('effectiveness', eps=1 - math.exp(-2.0), NTU=2.0, C=0.0), 1.0, 1e-12))
_vector = np.asarray(CorrectionFactor('plate_1_2', NTU=np.array([0.5, 1.0, np.nan]), C=0.8))
check("Korrekturfaktor: Vektoren (Parameterstudie), NaN bleibt NaN (auch bei counterflow)",
      _vector.shape == (3,) and np.isnan(_vector[2]) and _vector[0] > _vector[1]
      and np.isnan(np.asarray(CorrectionFactor('counterflow', NTU=np.array([1.0, np.nan]), C=0.5))[1]))


# ---------------------------------------------------------------------------
print("\n=== Nußelt-Korrelationen ===")
# ---------------------------------------------------------------------------
def lam(re, pr):
    return 0.664 * re ** 0.5 * pr ** (1.0 / 3.0)


def turb(re, pr):
    return 0.037 * re ** 0.8 * pr / (1.0 + 2.443 * re ** (-0.1) * (pr ** (2.0 / 3.0) - 1.0))


def gnielinski(re, pr, d_l):
    xi = (1.8 * math.log10(re) - 1.5) ** (-2)
    return xi / 8 * re * pr / (1 + 12.7 * math.sqrt(xi / 8) * (pr ** (2.0 / 3.0) - 1)) * (1 + d_l ** (2.0 / 3.0))


def laminar_t(re, pr, d_l, developing=True):
    nu_2 = 1.615 * (re * pr * d_l) ** (1.0 / 3.0)
    nu_3 = (2 / (1 + 22 * pr)) ** (1.0 / 6.0) * (re * pr * d_l) ** 0.5 if developing else 0.0
    return (3.66 ** 3 + 0.7 ** 3 + (nu_2 - 0.7) ** 3 + nu_3 ** 3) ** (1.0 / 3.0)


def laminar_q(re, pr, d_l, developing=True):
    nu_2 = 1.953 * (re * pr * d_l) ** (1.0 / 3.0)
    nu_3 = 0.924 * pr ** (1.0 / 3.0) * (re * d_l) ** 0.5 if developing else 0.0
    return (4.364 ** 3 + 0.6 ** 3 + (nu_2 - 0.6) ** 3 + nu_3 ** 3) ** (1.0 / 3.0)


def f_1(pr):
    return (1 + (0.492 / pr) ** (9.0 / 16.0)) ** (-16.0 / 9.0)


RE, PR, RA = 8.0e4, 0.71, 3.0e8
_expected = {
    ('plate', (('Re', RE), ('Pr', PR))): math.hypot(lam(RE, PR), turb(RE, PR)),
    ('plate_laminar', (('Re', RE), ('Pr', PR))): lam(RE, PR),
    ('plate_turbulent', (('Re', 2e6), ('Pr', PR))): turb(2e6, PR),
    ('cylinder_cross', (('Re', RE), ('Pr', PR))): 0.3 + math.hypot(lam(RE, PR), turb(RE, PR)),
    ('cylinder_inclined', (('Re', RE), ('Pr', PR), ('phi', 50.0))): 0.86 * (0.3 + math.hypot(lam(RE, PR), turb(RE, PR))),
    ('cylinder_inclined', (('Re', RE), ('Pr', PR), ('phi', 45.0))): 0.805 * (0.3 + math.hypot(lam(RE, PR), turb(RE, PR))),
    ('cylinder_churchill_bernstein', (('Re', RE), ('Pr', PR))):
        0.3 + 0.62 * RE ** 0.5 * PR ** (1 / 3) / (1 + (0.4 / PR) ** (2 / 3)) ** 0.25 * (1 + (RE / 282000) ** 0.625) ** 0.8,
    ('sphere', (('Re', RE), ('Pr', PR))): 2 + math.hypot(lam(RE, PR), turb(RE, PR)),
    ('pipe', (('Re', 1500.0), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))): laminar_t(1500.0, 6.0, 0.01),
    ('pipe_q', (('Re', 1500.0), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))): laminar_q(1500.0, 6.0, 0.01),
    ('pipe_developed', (('Re', 1500.0), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))): laminar_t(1500.0, 6.0, 0.01, False),
    ('pipe_developed_q', (('Re', 1500.0), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))): laminar_q(1500.0, 6.0, 0.01, False),
    ('pipe', (('Re', 5.0e4), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))): gnielinski(5.0e4, 6.0, 0.01),
    ('pipe_q', (('Re', 5.0e4), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))): gnielinski(5.0e4, 6.0, 0.01),
    ('pipe', (('Re', 6000.0), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))):
        (1 - (6000 - 2300) / 7700) * laminar_t(2300.0, 6.0, 0.01) + (6000 - 2300) / 7700 * gnielinski(1.0e4, 6.0, 0.01),
    ('pipe_q', (('Re', 6000.0), ('Pr', 6.0), ('d', 0.02), ('L', 2.0))):
        (1 - (6000 - 2300) / 7700) * laminar_q(2300.0, 6.0, 0.01) + (6000 - 2300) / 7700 * gnielinski(1.0e4, 6.0, 0.01),
    ('pipe_dittus_boelter', (('Re', 5.0e4), ('Pr', 6.0), ('n', 0.4))): 0.023 * 5.0e4 ** 0.8 * 6.0 ** 0.4,
    ('free_vertical_plate', (('Ra', RA), ('Pr', PR))): (0.825 + 0.387 * (RA * f_1(PR)) ** (1 / 6)) ** 2,
    ('free_vertical_cylinder', (('Ra', RA), ('Pr', PR), ('H', 2.0), ('D', 0.1))):
        (0.825 + 0.387 * (RA * f_1(PR)) ** (1 / 6)) ** 2 + 0.435 * 20,
    ('free_inclined_down', (('Ra', RA), ('Pr', PR), ('gamma', 40.0))):
        (0.825 + 0.387 * (RA * math.cos(math.radians(40)) * f_1(PR)) ** (1 / 6)) ** 2,
    ('free_inclined_up', (('Ra', 5.0e9), ('gamma', 40.0))):
        0.56 * (10 ** (8.9 - 0.00178 * 40 ** 1.82) * math.cos(math.radians(40))) ** 0.25
        + 0.13 * ((5.0e9) ** (1 / 3) - (10 ** (8.9 - 0.00178 * 40 ** 1.82)) ** (1 / 3)),
    ('free_horizontal_up', (('Ra', 1.0e4), ('Pr', PR))):
        0.766 * (1.0e4 * (1 + (0.322 / PR) ** 0.55) ** (-20 / 11)) ** 0.2,
    ('free_horizontal_up', (('Ra', RA), ('Pr', PR))): 0.15 * (RA * (1 + (0.322 / PR) ** 0.55) ** (-20 / 11)) ** (1 / 3),
    ('free_horizontal_down', (('Ra', RA), ('Pr', PR))): 0.6 * (RA * f_1(PR)) ** 0.2,
    ('free_horizontal_cylinder', (('Ra', RA), ('Pr', PR))):
        (0.752 + 0.387 * (RA * (1 + (0.559 / PR) ** (9 / 16)) ** (-16 / 9)) ** (1 / 6)) ** 2,
    ('free_sphere', (('Ra', RA), ('Pr', PR))): 2 + 0.56 * (PR / (0.846 + PR) * RA) ** 0.25,
    ('free_cube', (('Ra', RA), ('Pr', PR))): 5.748 + 0.752 * (RA / (1 + (0.492 / PR) ** (9 / 16)) ** (16 / 9)) ** 0.252,
    ('layer_horizontal', (('Ra', 1000.0),)): 1.0,
    ('layer_horizontal', (('Ra', 1.0e4),)): 0.208 * 1.0e4 ** 0.25,
    ('layer_horizontal', (('Ra', 1.0e6),)): 0.092 * 1.0e6 ** 0.33,
    ('layer_inclined', (('Ra', 1.0e6), ('Pr', PR), ('gamma', 45.0))): 0.059 * 1.0e6 ** 0.33 * PR ** 0.074,
    ('layer_inclined', (('Ra', 1.0e6), ('Pr', PR), ('gamma', 15.0))): 0.053 * 1.0e6 ** 0.33 * PR ** 0.074,
    ('layer_vertical', (('Ra', 1.0e5), ('Pr', PR), ('h', 1.0), ('s', 0.05))): 0.42 * PR ** 0.012 * 1.0e5 ** 0.25 * 20 ** -0.25,
    ('layer_vertical', (('Ra', 1.0e8), ('Pr', PR), ('h', 1.0), ('s', 0.05))): 0.049 * 1.0e8 ** 0.33,
    ('mixed_aiding', (('Nu_forced', 40.0), ('Nu_free', 20.0))): (40.0 ** 3 + 20.0 ** 3) ** (1 / 3),
    ('mixed_opposing', (('Nu_forced', 40.0), ('Nu_free', 20.0))): (40.0 ** 3 - 20.0 ** 3) ** (1 / 3),
}
_bad = [f"{key}{dict(arguments)}: {Nusselt(key, **dict(arguments))} / {value}"
        for (key, arguments), value in _expected.items() if not close(Nusselt(key, **dict(arguments)), value, 1e-12)]
check(f"{len(_expected)} Werte gegen die getrennt hingeschriebene Rechnung der Quelle", not _bad, "; ".join(_bad[:3]))
check("Jede Nußelt-Korrelation hat einen Vergleichswert",
      {e.key for e in heat_transfer.entries('Nusselt')} - {key for key, _ in _expected}
      == {'plate_unheated_start', 'layer_inclined_hollands'},
      str({e.key for e in heat_transfer.entries('Nusselt')} - {key for key, _ in _expected}))


def hollands(ra, beta):
    x = ra * math.cos(math.radians(beta))
    return (1 + 1.44 * max(0.0, 1 - 1708 / x) * (1 - 1708 * math.sin(math.radians(1.8 * beta)) ** 1.6 / x)
            + max(0.0, (x / 5830) ** (1 / 3) - 1))


check("layer_inclined_hollands: Formel, auch mit abgeschnittenen Klammern",
      all(close(Nusselt('layer_inclined_hollands', Ra=ra, beta=beta), hollands(ra, beta), 1e-12)
          for ra in (1000.0, 3000.0, 2.0e4, 1.0e6) for beta in (0.0, 30.0, 45.0, 60.0, 75.0)))
check("layer_inclined_hollands: waagrecht 1 + 1.44*(1 - 1708/Ra) + ((Ra/5830)^(1/3) - 1), reine Leitung unter Ra = 1708",
      close(Nusselt('layer_inclined_hollands', Ra=1.0e5, beta=0.0), 1 + 1.44 * (1 - 0.01708) + (1.0e5 / 5830) ** (1 / 3) - 1, 1e-12)
      and Nusselt('layer_inclined_hollands', Ra=1700.0, beta=0.0) == 1.0)

# Vorschaltstrecke: Mittel der örtlichen Nußelt-Zahl über die beheizte Länge
# Nu_x = 0.332*Re_x^(1/2)*Pr^(1/3) / [1 - (x_0/x)^(3/4)]^(1/3); alpha_m = 1/L_0 * Integral alpha dx; Nu = alpha_m*L/lambda
for share in (1.0, 0.7, 0.3, 0.1):
    re_l, start = 6.0e4, 1.0 - share
    integral = quad(lambda x: 0.332 * math.sqrt(re_l * x) * PR ** (1 / 3) / (1 - (start / x) ** 0.75) ** (1 / 3) / x,
                    start, 1.0, limit=200)[0] if start > 0 else 0.664 * math.sqrt(re_l) * PR ** (1 / 3)
    check(f"plate_unheated_start, L_0/L = {share:g}: Integral der örtlichen Nußelt-Zahl",
          close(Nusselt('plate_unheated_start', Re=re_l, Pr=PR, L_0=share, L=1.0), integral / share, 1e-6),
          f"{Nusselt('plate_unheated_start', Re=re_l, Pr=PR, L_0=share, L=1.0)} / {integral / share}")

check("Rohr: lang und laminar -> 3.66 bzw. 4.364",
      close(Nusselt('pipe', Re=100.0, Pr=0.7, d=0.01, L=1e10), 3.66, 2e-3)
      and close(Nusselt('pipe_q', Re=100.0, Pr=0.7, d=0.01, L=1e10), 4.364, 2e-3))
for key in ('pipe', 'pipe_q'):
    check(f"{key}: stetig bei Re = 2300 und Re = 1e4",
          all(close(Nusselt(key, Re=limit * (1 - 1e-10), Pr=5.0, d=0.02, L=2.0),
                    Nusselt(key, Re=limit * (1 + 1e-10), Pr=5.0, d=0.02, L=2.0), 1e-8) for limit in (2300.0, 1.0e4)))
    values = np.asarray(Nusselt(key, Re=np.logspace(1, 6, 400), Pr=5.0, d=0.02, L=2.0))
    check(f"{key}: wächst mit Re über alle Bereiche", bool(np.all(np.diff(values) > 0)))
check("Tabellenwerte linear dazwischen, außerhalb eine Meldung",
      close(Nusselt('cylinder_inclined', Re=RE, Pr=PR, phi=90.0), Nusselt('cylinder_cross', Re=RE, Pr=PR), 1e-13)
      and 'Tabelle' in error_of("Nu = Nusselt(cylinder_inclined, Re=1e4, Pr=0.7, phi=10)"))
check("Geneigte Wand mit gamma = 0 ist die senkrechte Wand",
      close(Nusselt('free_inclined_down', Ra=RA, Pr=PR, gamma=0.0), Nusselt('free_vertical_plate', Ra=RA, Pr=PR), 1e-13))
check("Sprünge der Quelle bleiben: waagrechte Schicht bei Ra = 1708 von 1 auf 1.34",
      Nusselt('layer_horizontal', Ra=1707.9) == 1.0 and close(Nusselt('layer_horizontal', Ra=1708.0), 0.208 * 1708 ** 0.25, 1e-13))
# zwei Korrelationen derselben Anordnung liegen in der Streuung der Messungen beieinander (grobe Fehler
# wie ein falscher Exponent fielen auf): VDI liegt für Luft bei Re_D = 1e4 rund 25 % über
# Churchill-Bernstein, Dittus-Boelter für Wasser rund 16 % unter Gnielinski
check("Churchill-Bernstein und VDI-Wärmeatlas am querangeströmten Zylinder: gleiche Größenordnung (30 %)",
      close(Nusselt('cylinder_churchill_bernstein', Re=1.0e4, Pr=0.71),
            Nusselt('cylinder_cross', Re=1.0e4 * math.pi / 2, Pr=0.71) / (math.pi / 2), 0.30))
check("Dittus-Boelter und Gnielinski im turbulenten Rohr: gleiche Größenordnung (25 %)",
      close(Nusselt('pipe_dittus_boelter', Re=1.0e5, Pr=6.0, n=0.4), Nusselt('pipe', Re=1.0e5, Pr=6.0, d=0.02, L=1e6), 0.25))
check("Vektoren: NaN bleibt NaN (gescheiterter Punkt einer Studie)",
      bool(np.isnan(np.asarray(Nusselt('plate', Re=np.array([1e4, np.nan]), Pr=0.7))[1])))

# Gültigkeitsbereiche: Hinweis, keine Rechnung wird abgebrochen
check("range_notes: im Bereich leer", range_notes('Nusselt', 'plate', Re=1e5, Pr=0.7) == []
      and range_notes('Effectiveness', 'counterflow', NTU=2, C=0.5) == [])
check("range_notes: Re über dem Bereich", range_notes('Nusselt', 'plate', Re=5e7, Pr=0.7) == ['Re = 5e+07 (gültig: 10 ... 1e+07)'],
      str(range_notes('Nusselt', 'plate', Re=5e7, Pr=0.7)))
check("range_notes: Rohr je Strömungsbereich (Pr nur turbulent ab 0.1, im Übergang ab 0.6)",
      range_notes('Nusselt', 'pipe', Re=5e4, Pr=0.3, d=0.02, L=2.0) == []
      and range_notes('Nusselt', 'pipe', Re=5e3, Pr=0.3, d=0.02, L=2.0) == ['Pr = 0.3 (gültig: 0.6 ... 1000)']
      and range_notes('Nusselt', 'pipe', Re=5e6, Pr=5.0, d=0.02, L=2.0) == ['Re = 5e+06 (gültig: bis 1e+06)'])
check("range_notes: geneigte Wand unter der kritischen Rayleigh-Zahl",
      range_notes('Nusselt', 'free_inclined_up', Ra=1e5, gamma=30.0)[0].startswith('Ra/Ra_c = '))
check("range_notes: Verhältnis h/s", range_notes('Nusselt', 'layer_vertical', Ra=1e5, Pr=0.7, h=10.0, s=0.05)
      == ['h/s = 200 (gültig: 1 ... 80)'])


# ---------------------------------------------------------------------------
print("\n=== Im Programm: einlesen, Einheiten, lösen ===")
# ---------------------------------------------------------------------------
ok, sol, msg = pipeline("d = 20 mm\nL = 3 m\nRe_d = 5e4\nPr = 6.1\nNu_d = Nusselt(pipe, Re=Re_d, Pr=Pr, d=d, L=L)")
check("Rohr mit Einheiten (mm, m)", ok and close(sol['Nu_d'], gnielinski(5e4, 6.1, 0.02 / 3), 1e-12), f"{msg} {sol}")
ok, sol, msg = pipeline("Nu_d = Nusselt(pipe, Re=5e4, Pr=6.1, d=20 mm, L=3 m)")
check("Einheiten im Aufruf", ok and close(sol['Nu_d'], gnielinski(5e4, 6.1, 0.02 / 3), 1e-12), f"{msg} {sol}")
ok, sol, msg = pipeline("Nu_d = Nusselt(pipe, Re=5e4, Pr=6.1, d=0.02, L=3)")
check("Ohne Einheiten (alles SI)", ok and close(sol['Nu_d'], gnielinski(5e4, 6.1, 0.02 / 3), 1e-12), f"{msg} {sol}")
ok, sol, msg = pipeline("Nu_d = 250\nNu_d = Nusselt(pipe, Re=Re_d, Pr=6.1, d=0.02, L=3)")
check("Umkehraufgabe: Re aus Nu", ok and close(Nusselt('pipe', Re=sol['Re_d'], Pr=6.1, d=0.02, L=3.0), 250.0, 1e-8), f"{msg} {sol}")
ok, sol, msg = pipeline("Nu_d = 30\nNu_d = Nusselt(pipe, Re=Re_d, Pr=6.1, d=0.02, L=3)")
check("Umkehraufgabe im Übergangsbereich (2300 < Re < 1e4)",
      ok and 2300 < sol['Re_d'] < 1e4 and close(Nusselt('pipe', Re=sol['Re_d'], Pr=6.1, d=0.02, L=3.0), 30.0, 1e-8), f"{msg} {sol}")
ok, sol, msg = pipeline("a = 2 m\nb = 150 cm\nh = 1 m\nphi_12 = ViewFactor(rectangles_parallel, x=a, y=b, L=h)")
check("Sichtfaktor mit gemischten Längeneinheiten (m, cm)",
      ok and close(sol['phi_12'], ViewFactor('rectangles_parallel', x=2.0, y=1.5, L=1.0), 1e-12), f"{msg} {sol}")
ok, sol, msg = pipeline("phi_12 = 0.3\nphi_12 = ViewFactor(plates_parallel, B=2 m, H=H)")
check("Umkehraufgabe: Abstand aus dem Sichtfaktor (analytisch H = B*(1 - phi^2)/(2*phi))",
      ok and close(sol['H'], 2.0 * (1 - 0.09) / 0.6, 1e-8), f"{msg} {sol}")
ok, sol, msg = pipeline("eps = 0.7\nC_star = 0.5\neps = Effectiveness(counterflow, NTU=NTU, C=C_star)")
check("Umkehraufgabe: NTU aus ε (Gegenstrom, analytisch ln((1 - ε C)/(1 - ε))/(1 - C))",
      ok and close(sol['NTU'], math.log((1 - 0.35) / 0.3) / 0.5, 1e-8), f"{msg} {sol}")
ok, sol, msg = pipeline("eps = 0.7\nNTU = 2\neps = Effectiveness(crossflow_unmixed_exact, NTU=NTU, C=C_star)")
check("Umkehraufgabe: C* aus ε (Kreuzstrom exakt)",
      ok and close(Effectiveness('crossflow_unmixed_exact', NTU=2.0, C=sol['C_star']), 0.7, 1e-8), f"{msg} {sol}")
check("Umkehraufgabe ohne Lösung (ε = 0.6 ist mit NTU = 2 für kein C* erreichbar): keine Lösung, Meldung",
      'zwischen 0 und 1' in error_of("eps = 0.6\nNTU = 2\neps = Effectiveness(crossflow_unmixed_exact, NTU=NTU, C=C_star)"),
      error_of("eps = 0.6\nNTU = 2\neps = Effectiveness(crossflow_unmixed_exact, NTU=NTU, C=C_star)"))

# Winkel: Zahl ohne Einheit ist Grad (wie sin/cos); Größen mit Winkeleinheit sind intern rad
_right_angle = 1 - math.sin(math.radians(45))
for text, name in (("phi_12 = ViewFactor(plates_inclined, alpha=90)", "Zahl ohne Einheit = Grad"),
                   ("phi_12 = ViewFactor(plates_inclined, alpha=90 deg)", "Grad im Aufruf"),
                   ("phi_12 = ViewFactor(plates_inclined, alpha=1.5707963267948966 rad)", "rad im Aufruf"),
                   ("al = 90 deg\nphi_12 = ViewFactor(plates_inclined, alpha=al)", "Größe in deg"),
                   ("al = 1.5707963267948966 rad\nphi_12 = ViewFactor(plates_inclined, alpha=al)", "Größe in rad"),
                   ("be = 30 deg\nal = 3*be\nphi_12 = ViewFactor(plates_inclined, alpha=al)", "berechneter Winkel"),
                   ("al = 90\nphi_12 = ViewFactor(plates_inclined, alpha=al)", "Größe ohne Einheit = Grad")):
    ok, sol, msg = pipeline(text)
    check(f"Winkel: {name}", ok and close(sol['phi_12'], _right_angle, 1e-12), f"{msg} {sol}")
ok, sol, msg = pipeline("ga = 40 deg\nNu = Nusselt(free_inclined_down, Ra=3e8, Pr=0.71, gamma=ga)")
check("Winkel der geneigten Wand als Größe in deg",
      ok and close(sol['Nu'], Nusselt('free_inclined_down', Ra=3e8, Pr=0.71, gamma=40.0), 1e-12), f"{msg} {sol}")

ok, sol, msg = pipeline("eps = Effectiveness(counterflow, NTU=2, C=50 %)")
check("Verhältnis in Prozent", ok and close(sol['eps'], Effectiveness('counterflow', NTU=2.0, C=0.5), 1e-12), f"{msg} {sol}")
ok, sol, msg = pipeline("eps = EFFECTIVENESS(CounterFlow, ntu=2, c=0.5)\nNu = nusselt(PLATE, re=2e5, pr=0.71)\nF = viewfactor(Plates_Parallel, b=2, h=1)")
check("Groß-/Kleinschreibung von Funktion, Anordnung und Schlüsselwörtern egal",
      ok and close(sol['eps'], Effectiveness('counterflow', NTU=2.0, C=0.5), 1e-12)
      and close(sol['Nu'], Nusselt('plate', Re=2e5, Pr=0.71), 1e-12) and close(sol['F'], ViewFactor('plates_parallel', B=2, H=1), 1e-12),
      f"{msg} {sol}")
ok, sol, msg = pipeline("Nusselt = Nusselt(plate, Re=2e5, Pr=0.71)\neffectiveness = 2*Nusselt\nNu_2 = Nusselt(plate, Re=1e5, Pr=0.71)")
check("Größe mit dem Namen der Funktion (Nusselt = Nusselt(...)), danach ein weiterer Aufruf",
      ok and close(sol['effectiveness'], 2 * Nusselt('plate', Re=2e5, Pr=0.71), 1e-12)
      and close(sol['Nu_2'], Nusselt('plate', Re=1e5, Pr=0.71), 1e-12), f"{msg} {sorted(sol)}")
ok, sol, msg = pipeline("Re_L = 10000:20000:100000\nNu_L = Nusselt(plate, Re=Re_L, Pr=0.71)")
check("Parameterstudie", ok and close(sol['Nu_L'], [Nusselt('plate', Re=r, Pr=0.71) for r in (1e4, 3e4, 5e4, 7e4, 9e4)], 1e-12),
      f"{msg} {sol}")
ok, sol, msg = pipeline("NTU = [0.5 1 2 4]\nC_star = [1 0.75 0.5 0.25]\neps = Effectiveness(shell_tube, NTU=NTU, C=C_star)\n"
                        "eps = Effectiveness(counterflow, NTU=NTU_cf, C=C_star)")
check("Parameterstudie mit Umkehraufgabe je Punkt (NTU des Gegenströmers gleicher Wirkung)",
      ok and close(Effectiveness('counterflow', NTU=np.asarray(sol['NTU_cf']), C=np.array([1, 0.75, 0.5, 0.25])),
                   Effectiveness('shell_tube', NTU=np.array([0.5, 1, 2, 4]), C=np.array([1, 0.75, 0.5, 0.25])), 1e-7),
      f"{msg} {sol}")

# gekoppelte Aufgabe: Wärmeübergang im Rohr mit Stoffwerten (CoolProp direkt als Referenz)
import CoolProp.CoolProp as CP
_text = """T_m = 40 °C
p = 2 bar
w = 1.2 m/s
d = 20 mm
L = 4 m
nu = viscosity(water, T=T_m, p=p)/density(water, T=T_m, p=p)
Pr = prandtl(water, T=T_m, p=p)
lam = conductivity(water, T=T_m, p=p)
Re_d = w*d/nu
Nu_d = Nusselt(pipe, Re=Re_d, Pr=Pr, d=d, L=L)
alpha = Nu_d*lam/d"""
_nu = CP.PropsSI('V', 'T', 313.15, 'P', 2e5, 'Water') / CP.PropsSI('D', 'T', 313.15, 'P', 2e5, 'Water')
_pr, _lam = CP.PropsSI('Prandtl', 'T', 313.15, 'P', 2e5, 'Water'), CP.PropsSI('L', 'T', 313.15, 'P', 2e5, 'Water')
ok, sol, msg = pipeline(_text)
check("Wärmeübergangskoeffizient im Rohr mit Stoffwerten",
      ok and close(sol['alpha'], gnielinski(1.2 * 0.02 / _nu, _pr, 0.005) * _lam / 0.02, 1e-9), f"{msg} {sol}")
_units = units_of(_text)
check("Einheiten: Nu, Re, Pr dimensionslos, alpha in W/(m^2 K)",
      _units.get('Nu_d') == '' and _units.get('Re_d') == '' and _units.get('alpha') == 'W/(m^2*K)', str(_units))
_units = units_of("B = 2 m\nphi_12 = 0.3\nphi_12 = ViewFactor(plates_parallel, B=B, H=H)\nA = B*H")
check("Einheiten: unbekannter Abstand ist eine Länge (aus dem Argument)", _units.get('H') == 'm' and _units.get('A') == 'm^2',
      str(_units))

# Flächenelement und Zylinderfühler im Blatt: Einheiten im Aufruf (auch negativ), Größen in mm, Strahlungsbilanz
ok, sol, msg = pipeline("""F_o2 = ViewFactor(element_plate_parallel, A=-0.5 m, B=5.5 m, H=1.5 m)
F_o1 = ViewFactor(element_plate_perpendicular, H=1.5 m, C=0.5 m)
F_o3 = ViewFactor(element_plate_perpendicular, H=1.5 m, C=5.5 m)
x_S = 500 mm
h_S = 1500 mm
L = 6 m
F_S2 = ViewFactor(cylinder_plate, A=-x_S, B=L - x_S, H=h_S)
J_1 = 474.40 W/m^2
J_2 = 421.67 W/m^2
J_3 = 441.67 W/m^2
sigma#*T_pr_o^4 = F_o1*J_1 + F_o2*J_2 + F_o3*J_3""")
check("Im Blatt: Flächenelement und Zylinderfühler mit Einheiten, Strahlungstemperatur einer Seite",
      ok and close([sol['F_o1'], sol['F_o2'], sol['F_o3']], _up, 1e-12) and close(sol['F_S2'], _sensor[1], 1e-12)
      and abs(sol['T_pr_o'] - 273.15 - 23.66) < 0.005, f"{msg} {sol}")
_units = units_of("x_S = 500 mm\nh_S = 1500 mm\nL = 6 m\nF = ViewFactor(cylinder_plate, A=-x_S, B=L - x_S, H=h_S)\n"
                  "G = ViewFactor(element_plate_perpendicular, H=h_S, C=c)\nG = 0.3")
check("Einheiten: Sichtfaktor dimensionslos, unbekannter Abstand C ist eine Länge", _units.get('F') == '' and _units.get('c') == 'm',
      str(_units))

# Wärmeübertrager in der Schreibweise des Skriptums (Gl. 3.1 - 3.12): NTU-Methode, Gegenstrom
ok, sol, msg = pipeline("""C_dot_h = 2 kW/K
C_dot_c = 4 kW/K
UA = 5 kW/K
T_h_in = 90 °C
T_c_in = 20 °C
C_dot_min = min(C_dot_h, C_dot_c)
C_dot_max = max(C_dot_h, C_dot_c)
C_star = C_dot_min/C_dot_max
NTU = UA/C_dot_min
eps = Effectiveness(counterflow, NTU=NTU, C=C_star)
Q_dot = eps*C_dot_min*(T_h_in - T_c_in)
Q_dot = C_dot_h*(T_h_in - T_h_out)
Q_dot = C_dot_c*(T_c_out - T_c_in)""")
_eps = (1 - math.exp(-2.5 * 0.5)) / (1 - 0.5 * math.exp(-2.5 * 0.5))
check("NTU-Methode mit Einheiten (Gegenstrom): Leistung und Austrittstemperaturen",
      ok and close(sol['Q_dot'], _eps * 2000 * 70, 1e-9) and close(sol['T_h_out'], 363.15 - _eps * 70, 1e-9)
      and close(sol['T_c_out'], 293.15 + _eps * 35, 1e-9), f"{msg} {sol}")

# LMTD-Methode: U·A aus den Temperaturen, F exakt aus ε bzw. aus der Näherung - mit denselben NTU und C*
from scipy.optimize import brentq
_lmtd = """T_h_in = 90 °C
T_h_out = 60 °C
T_c_in = 20 °C
C_dot_h = 2 kW/K
C_dot_c = 3 kW/K
Q_dot = C_dot_h*(T_h_in - T_h_out)
Q_dot = C_dot_c*(T_c_out - T_c_in)
dT_log = ((T_h_in - T_c_out) - (T_h_out - T_c_in))/ln((T_h_in - T_c_out)/(T_h_out - T_c_in))
C_dot_min = min(C_dot_h, C_dot_c)
C_dot_max = max(C_dot_h, C_dot_c)
C_star = C_dot_min/C_dot_max
NTU = UA/C_dot_min
Q_dot = UA*dT_log*F
"""
_ntu = brentq(lambda n: float(Effectiveness('shell_tube', NTU=n, C=2 / 3)) - 60.0 / 140.0, 0.1, 5.0, xtol=1e-14)
_mean = 10.0 / math.log(50.0 / 40.0)
ok, sol, msg = pipeline(_lmtd + "eps = Effectiveness(shell_tube, NTU=NTU, C=C_star)\n"
                                "F = CorrectionFactor(effectiveness, eps=eps, NTU=NTU, C=C_star)")
check("LMTD-Methode mit exaktem F (Rohrbündel): U·A wie aus der ε-NTU-Beziehung, F = Q_dot/(U·A·ΔT_log)",
      ok and close(sol['UA'], _ntu * 2000.0, 1e-7) and close(sol['dT_log'], _mean, 1e-9)
      and close(sol['F'], 60000.0 / (_ntu * 2000.0 * _mean), 1e-7), f"{msg} {sol}")
ok, sol, msg = pipeline(_lmtd + "F = CorrectionFactor(shell_tube, NTU=NTU, C=C_star)")
check("LMTD-Methode mit der Näherung für F (Rohrbündel): U·A höchstens 1 % neben dem exakten Wert",
      ok and close(sol['UA'], _ntu * 2000.0, 1e-2) and not close(sol['UA'], _ntu * 2000.0, 1e-6), f"{msg} {sol}")
_units = units_of(_lmtd + "F = CorrectionFactor(shell_tube, NTU=NTU, C=C_star)")
check("Einheiten: F, NTU und C* dimensionslos, U·A in W/K, ΔT_log eine Temperaturdifferenz",
      _units.get('F') == '' and _units.get('NTU') == '' and _units.get('C_star') == '' and _units.get('UA') == 'W/K'
      and _units.get('dT_log') in ('K', 'delta_K'), str({k: _units.get(k) for k in ('F', 'NTU', 'C_star', 'UA', 'dT_log')}))

# Heizregister mit zwei Rohrreihen im Kreuzgegenstrom: die Luft außen führt C_dot_min (wie in den Beispielen des
# Skriptums); exakte Lösung über das Randwertproblem der Rohrreihen (Größen der Rohrseite: N = U·A/C_dot_w)
_coil = """C_dot_a = 1 kW/K
C_dot_w = 2 kW/K
UA = 3 kW/K
T_w_in = 60 °C
T_a_in = 0 °C
C_dot_min = min(C_dot_a, C_dot_w)
C_dot_max = max(C_dot_a, C_dot_w)
C_star = C_dot_min/C_dot_max
NTU = UA/C_dot_min
Q_dot = C_dot_w*(T_w_in - T_w_out)
Q_dot = C_dot_a*(T_a_out - T_a_in)
dT_log = ((T_w_in - T_a_out) - (T_w_out - T_a_in))/ln((T_w_in - T_a_out)/(T_w_out - T_a_in))
Q_dot = UA*dT_log*F
"""
_p_tube = exact_rows(1.5, 2.0, 2, True)                     # Rohrseite: N = 3/2, R = C_dot_w/C_dot_a = 2
_q_exact = _p_tube * 2000.0 * 60.0
_q = {}
for _name in ('crossflow_2rows_2pass_cmin_outside', 'crossflow_2rows_2pass_cmin_tubes'):
    ok, sol, msg = pipeline(_coil + f"F = CorrectionFactor({_name}, NTU=NTU, C=C_star)")
    _q[_name] = sol.get('Q_dot') if ok else float('nan')
check("Heizregister (2 Rohrreihen, 2 Durchgänge, Luft außen mit C_dot_min): Leistung mit der richtigen Anordnung "
      "höchstens 0.5 % neben der exakten Lösung, mit der falschen mehr als doppelt so weit daneben",
      abs(_q['crossflow_2rows_2pass_cmin_outside'] / _q_exact - 1) < 5e-3
      and abs(_q['crossflow_2rows_2pass_cmin_tubes'] / _q_exact - 1)
      > 2 * abs(_q['crossflow_2rows_2pass_cmin_outside'] / _q_exact - 1), f"{_q} exakt {_q_exact}")
ok, sol, msg = pipeline("NTU = [0.5 1 2]\nF = correctionfactor(Plate_1_2, ntu=NTU, c=0.8)\n"
                        "CorrectionFactor = CorrectionFactor(crossflow_npass, NTU=2, C=1, n=6)")
check("Korrekturfaktor: Parameterstudie, Schreibweise egal, Größe mit dem Namen der Funktion",
      ok and close(sol['F'], [CorrectionFactor('plate_1_2', NTU=n, C=0.8) for n in (0.5, 1.0, 2.0)], 1e-12)
      and close(sol['CorrectionFactor'], CorrectionFactor('crossflow_npass', NTU=2.0, C=1.0, n=6), 1e-12), f"{msg} {sol}")
check("Hinweis außerhalb des Gültigkeitsbereichs: crossflow_npass mit weniger als vier Durchgängen",
      range_notes('CorrectionFactor', 'crossflow_npass', NTU=1.0, C=1.0, n=3) == ['n = 3 (gültig: ab 4)']
      and not range_notes('CorrectionFactor', 'crossflow_npass', NTU=1.0, C=1.0, n=4),
      str(range_notes('CorrectionFactor', 'crossflow_npass', NTU=1.0, C=1.0, n=3)))

print("\n=== Meldungen ===")
for text, expected in (
        ("x = 1\nNu = Nusselt(platte, Re=2e5, Pr=0.71)", ("Zeile 2", "unbekannte Anordnung 'platte'", "meinten Sie plate")),
        ("Nu = Nusselt(plate, Re=2e5)", ("Zeile 1", "Argument Pr fehlt", "Nusselt(plate, Re=..., Pr=...)")),
        ("Nu = Nusselt(plate, Re=2e5, Pr=0.7, L=2)", ("unbekanntes Argument 'L'",)),
        ("Nu = Nusselt(plate, 2e5, 0.7)", ("Schlüsselwörter", "Functions")),
        ("Nu = Nusselt(plate, Re=2e5, Pr=0.7, Re=3)", ("Zeile 1",)),
        ("phi = ViewFactor(plates_parallel, B=2 kg, H=1 m)", ("Einheit 'kg' passt nicht", "erwartet: m")),
        ("phi = ViewFactor(plates_inclined, alpha=2 m)", ("erwartet: Winkel",)),
        ("Nu = Nusselt(plate, Re=30 deg, Pr=0.7)", ("erwartet: Zahl ohne Einheit",)),
        ("phi = ViewFactor(triangle, w_1=5, w_2=1, w_3=1)", ("kein Dreieck",)),
        ("phi = ViewFactor(plates_parallel, B=-2, H=1)", ("Länge muss positiv",)),
        ("phi = ViewFactor(cylinders_concentric, R_1=1, R_2=2)", ("R_2 ist größer als R_1",)),
        ("phi = ViewFactor(element_plate_parallel, A=2, B=1, H=1)", ("A < B", "Normale des Elements")),
        ("phi = ViewFactor(element_plate_parallel, A=0, B=1, H=0)", ("Länge muss positiv",)),
        ("phi = ViewFactor(element_plate_perpendicular, H=1, C=-0.5)", ("C >= 0",)),
        ("phi = ViewFactor(cylinder_plate, A=1, B=1, H=1)", ("A < B", "Zylinderachse")),
        ("phi = ViewFactor(cylinder_plate, R=0.1, A=0, B=1, H=1)", ("unbekanntes Argument 'R'",)),
        ("phi = ViewFactor(element_plate_parallel, A=1 kg, B=2 m, H=1 m)", ("Einheit 'kg' passt nicht", "erwartet: m")),
        ("eps = Effectiveness(counterflow, NTU=2, C=1.5)", ("zwischen 0 und 1",)),
        ("eps = Effectiveness(shell_tube_n, NTU=2, C=0.5, n=1.5)", ("ganze Zahl",)),
        ("F = CorrectionFactor(gegenstrom, NTU=1, C=1)", ("Zeile 1", "CorrectionFactor: unbekannte Anordnung 'gegenstrom'")),
        ("F = CorrectionFactor(parallelflow, NTU=-1, C=0.5)", ("NTU = -1 darf nicht negativ sein",)),
        ("F = CorrectionFactor(effectiveness, eps=1.2, NTU=1, C=0.5)", ("0 <= eps < 1",)),
        ("F = CorrectionFactor(effectiveness, eps=0.8, NTU=1, C=1.5)", ("zwischen 0 und 1",)),
        ("F = CorrectionFactor(plate_1_2, NTU=1.5, C=1.6)", ("das Verhältnis C_dot_min/C_dot_max liegt zwischen 0 und 1",)),
        ("F = CorrectionFactor(crossflow_npass, NTU=1, C=0.5, n=2.5)", ("ganze Zahl",)),
        ("F = CorrectionFactor(plate_1_2, NTU=1 m, C=0.5)", ("Einheit 'm' passt nicht",)),
        ("Nu = Nusselt(plate, Re=-5, Pr=0.7)", ("muss positiv sein",))):
    message = error_of(text)
    check(f"Meldung: {text.splitlines()[-1]}", all(part in message for part in expected), message[:200])

_warnings = []
try:
    _orig, _uv = parse_equations("m = 2 kg\nB = 2 m\nphi = ViewFactor(plates_parallel, B=B, H=m)")[4:6]
    _warnings = [w.explanation for w in check_all_unit_consistency(
        {}, _orig, {v: u.calc_unit for v, u in _uv.items() if u.calc_unit})]
except Exception as error:
    _warnings = [f"{type(error).__name__}: {error}"]
check("Einheitenwarnung: Masse als Länge übergeben",
      any('ViewFactor' in w and 'H=' in w and 'kg' in w for w in _warnings), str(_warnings))


def unit_warnings(text):
    eqs, variables, consts, _, orig, uv = parse_equations(text)
    ok, sol, _ = solve_system(eqs, variables, constants=dict(consts), original_equations=orig)
    return [w.explanation for w in check_all_unit_consistency(
        {**consts, **sol}, orig, {v: u.calc_unit for v, u in uv.items() if u.calc_unit})]


# eine negative Zahl als Argument ist eine Zahl (SI-Wert) wie eine positive - früher Warnung "hat die Einheit 1"
for text in ("J = 5 W/m^2\nF = ViewFactor(plate_cylinder, R=0.1 m, A=-0.5 m, B=1 m, H=1 m)\nq = F*J",
             "R = 0.1 m\nF = ViewFactor(plate_cylinder, R=R, A=-0.5, B=1, H=1)",
             "J = 5 W/m^2\nF = ViewFactor(element_plate_parallel, A=-(0.5), B=5.5 m, H=1.5 m)\nq = F*J",
             "J = 5 W/m^2\nF = ViewFactor(cylinder_plate, A=-1500 mm, B=1.5 m, H=0.5 m)\nq = F*J"):
    check(f"Negative Zahl als Argument ohne Einheitenwarnung: {text.splitlines()[1][4:]}", unit_warnings(text) == [],
          str(unit_warnings(text)))
check("Gegenprobe: eine Masse mit Vorzeichen als Länge bleibt eine Warnung",
      any('kg' in w for w in unit_warnings("m = 2 kg\nF = ViewFactor(plate_cylinder, R=0.1 m, A=-m, B=1 m, H=1 m)")))

print()
print(f"{len(PASSED)}/{len(PASSED) + len(FAILED)} Tests bestanden")
if FAILED:
    print("FEHLGESCHLAGEN:", *FAILED, sep="\n  - ")
    sys.exit(1)
print("ALLE TESTS OK")
