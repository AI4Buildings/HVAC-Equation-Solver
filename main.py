#!/usr/bin/env python3
"""
HVAC Equation Solver - Gleichungslöser für Thermodynamik und Gebäudetechnik

Hauptanwendung mit CustomTkinter GUI.
"""

import math
import os
import re
import sys
from datetime import datetime

# Unterdrücke macOS-spezifische Warnungen
if sys.platform == 'darwin':
    os.environ['TK_SILENCE_DEPRECATION'] = '1'

import tkinter as tk
from tkinter import messagebox, filedialog
from tkinter import font as tkfont
from typing import Dict, List, Optional

import customtkinter as ctk

from parser import (parse_equations, validate_system, display_name, unmangle, readable,
                    parse_start_values, parse_start_value, start_value_entries, start_values_edit,
                    parse_optimization, start_value_units, parse_reference_states, remove_comments,
                    wavelength_literals, declared_angle_exponents, is_constant_name, mangle_keywords,
                    comment_mask, indexed_name)
import physical_constants
import heat_transfer
from function_browser import FunctionBrowser, insert_segments
import array_table
from version import __version__
from solver import solve_system, solve_parametric, SolveAnalysis
import solver as solver_module
import numpy as np

# Versuche Units-Modul zu laden
try:
    from units import (get_compatible_units, UnitValue, get_initial_from_unit,
                       initial_values_from_units)
    UNITS_AVAILABLE = True
except ImportError:
    UNITS_AVAILABLE = False
    def get_initial_from_unit(unit_str):
        return 1.0

    def initial_values_from_units(variables, all_units, known_values):
        return {var: 1.0 for var in variables if all_units.get(var) is not None}

# Versuche Constraint-Propagation zu laden
try:
    from unit_constraints import (check_all_unit_consistency, propagate_all_units_complete,
                                  temperature_sum_conflicts, scale_origin, numeric_value_form,
                                  missing_unit_annotations, scale_offset_literals, si_number_literals,
                                  angle_exponents, angle_sum_numbers)
    CONSTRAINT_PROPAGATION_AVAILABLE = True
except ImportError:
    CONSTRAINT_PROPAGATION_AVAILABLE = False

# Optimierung (MINIMIZE/MAXIMIZE ... VARY ...)
try:
    import optimizer as optimizer_module
    from optimizer import optimize_system, optimize_parametric
    OPTIMIZER_AVAILABLE = True
except ImportError:
    OPTIMIZER_AVAILABLE = False

# Generische Fehleranalyse (Struktur, Numerik, Namens-Hinweise)
try:
    from diagnostics import analyze_structure, describe_structure, name_hints, diagnose
    DIAGNOSTICS_AVAILABLE = True
except ImportError:
    DIAGNOSTICS_AVAILABLE = False

# CustomTkinter Einstellungen
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Versuche Thermodynamik-Modul zu laden
try:
    from thermodynamics import THERMO_FUNCTIONS, set_reference_states
    THERMO_AVAILABLE = True
except ImportError:
    THERMO_AVAILABLE = False
    THERMO_FUNCTIONS = {}

# Versuche matplotlib zu laden
try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# PDF-Export (zeichnet mit dem PDF-Backend von matplotlib)
try:
    import pdf_export
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# Versuche CoolProp Version zu ermitteln
try:
    import CoolProp
    COOLPROP_VERSION = CoolProp.__version__
except:
    COOLPROP_VERSION = None


# Farbschema: je Farbe (hell, dunkel). customtkinter wählt nach dem Erscheinungsbild
# (ctk.set_appearance_mode) und färbt beim Umschalten alle seine Widgets neu - hell mit weißem
# Grund und schwarzer Schrift für den Projektor im Hörsaal, dunkel für die Arbeit am Bildschirm.
COLORS = {
    "bg_dark": ("#dde1e8", "#1a1a2e"),
    "bg_frame": ("#eef0f4", "#16213e"),
    "bg_input": ("#ffffff", "#0f0f1a"),
    "accent": ("#d6334f", "#e94560"),
    "accent_hover": ("#e94560", "#ff6b6b"),
    "text": ("#000000", "#eaeaea"),
    "text_dim": ("#4b5563", "#8892a0"),
    "success": ("#15803d", "#4ade80"),
    "error": ("#b91c1c", "#f87171"),
    "warning": ("#b45309", "#fbbf24"),
    "info": ("#1d4ed8", "#60a5fa"),
    "comment": ("#1d4ed8", "#6cb6ff"),      # Kommentare im Editor (blau)
    "value": ("#1e3a8a", "#fbbf24"),
    "border": ("#b9c0cc", "#2d3748"),
}


def theme_color(name: str) -> str:
    """Farbe des aktuellen Erscheinungsbilds als Text - für Tk-Widgets, die customtkinter nicht
    selbst umfärbt (Canvas der Zeilennummern, ttk-Stil)."""
    return COLORS[name][0 if ctk.get_appearance_mode() == "Light" else 1]


# Bedienhinweis in der Info-Zeile einer Parameterstudie (gehört nicht ins PDF)
PLOT_HINT = "Use Plot menu for visualization"

# Schriftgröße des Gleichungs-Editors (pt)
FONT_SIZE_MIN = 6
FONT_SIZE_MAX = 36

# Rückfrage, bevor nicht gespeicherte Gleichungen verloren gehen (Examples, New, Open, Schließen)
UNSAVED_TITLE = "Unsaved Changes"
UNSAVED_QUESTIONS = {
    "example": "Inserting the example replaces the equations in the editor.",
    "new": "A new file replaces the equations in the editor.",
    "open": "Opening a file replaces the equations in the editor.",
    "close": "The equations in the editor have not been saved.",
}
FONT_SIZE_DEFAULT = 16
COMMENT_TAG = "comment"                 # Marke der Kommentare im Editor


# --- Einstellungen des Lösers (Settings > Solver): Genauigkeit und Zeitlimits, gelten für die Sitzung ---

SOLVER_SETTINGS_NOTE = (
    "Relative residual: an equation counts as solved when its residual is below this fraction of the size "
    "of its terms. Smaller values can keep sheets with fluid properties from converging.\n\n"
    "Time limits: per solving run (per point of a parameter study) and per optimization. With a longer "
    "limit a single block or equation gets more time as well.\n\n"
    "The values apply from the next Solve and are not saved when the program is closed.")


def solver_setting_rows() -> list:
    """Je Einstellung: (Schlüssel, Beschriftung, Modul, Name im Modul, zulässiger Bereich, Vorgabe, Einheit)."""
    rows = [("tolerance", "Relative residual", solver_module, "RESIDUAL_TOLERANCE",
             solver_module.RESIDUAL_TOLERANCE_RANGE, solver_module.DEFAULT_RESIDUAL_TOLERANCE, ""),
            ("time_limit", "Time limit per solve", solver_module, "SOLVE_TIME_LIMIT",
             solver_module.TIME_LIMIT_RANGE, solver_module.DEFAULT_SOLVE_TIME_LIMIT, "s")]
    if OPTIMIZER_AVAILABLE:
        rows.append(("optimize_time_limit", "Time limit per optimization", optimizer_module, "OPTIMIZE_TIME_LIMIT",
                     solver_module.TIME_LIMIT_RANGE, optimizer_module.DEFAULT_OPTIMIZE_TIME_LIMIT, "s"))
    return rows


def solver_setting(key: str) -> float:
    """Aktueller Wert einer Einstellung des Lösers."""
    _, _, module, name, _, _, _ = next(row for row in solver_setting_rows() if row[0] == key)
    return getattr(module, name)


def set_solver_setting(key: str, text) -> str:
    """
    Setzt eine Einstellung des Lösers aus einer Eingabe (Text oder Zahl). Liefert '' oder die Meldung,
    warum die Eingabe nicht gilt - dann bleibt der bisherige Wert.
    """
    _, label, module, name, (low, high), default, unit = next(row for row in solver_setting_rows() if row[0] == key)
    try:
        value = float(str(text).strip())
    except ValueError:
        return f"{label}: '{str(text).strip()}' is not a number (e.g. {default:g})"
    if not low <= value <= high:                 # auch nan
        return f"{label}: allowed range {low:g} ... {high:g}{' ' + unit if unit else ''}"
    setattr(module, name, value)
    return ""


def reset_solver_settings() -> None:
    """Alle Einstellungen des Lösers auf die Vorgabe."""
    for _, _, module, name, _, default, _ in solver_setting_rows():
        setattr(module, name, default)


def solver_settings_text() -> str:
    """Einstellungen des Lösers, die von der Vorgabe abweichen, als eine Zeile für den Bericht ('' = Vorgabe)."""
    changed = [f"{label.lower()} {getattr(module, name):g}{' ' + unit if unit else ''} "
               f"(default {default:g}{' ' + unit if unit else ''})"
               for _, label, module, name, _, default, unit in solver_setting_rows()
               if getattr(module, name) != default]
    return "Solver settings: " + ", ".join(changed) if changed else ""

# Text der Funktionsreferenz (Help -> Function Reference).
# Alle Werte intern in SI - Zahlen OHNE Einheit werden als SI interpretiert.
FUNCTION_HELP_TEXT = """=== HVAC EQUATION SOLVER - FUNCTION REFERENCE ===

SYNTAX:
-------
One equation per line, in any form and any order:
  x + y = 10            T_2 = T_1 + dT        Q = m*cp*(T_2 - T_1)
  ^ = power (x^2), * must always be written (2*x, r_1*(a+b));
  · can be used instead of * (0.475·10^-6)
Decimal POINT, not comma: 0.71 (a comma is reported as error)
Comments: "text" or {text} (also over several lines), shown in
  blue in the editor; # is not a comment character (reported with
  the line) - name# is a constant
A long line continues on the next line if it ends with ...
(a comment may follow the three dots):
  Q_dot = m_dot*c_p*(T_2 - T_1) ...    "water side"
          + U*A*(T_amb - T_m)
or inside an open bracket, if the line ends with '(', ',' or an
operator:
  Nu = IF(Re, 2300, 3.66, 3.66,
          0.023*Re^0.8*Pr^0.4)
Values with units only in assignments 'name = number unit':
  T_1 = 20 °C    p = 1 bar    A = 20 cm2    V_dot = 500 m3/h
  U = 0.3 W/(m²·K)   (m2 = m^2 = m², · or * between units)
  s = 5.67e-8 W/m2K4 (also W/(m²·K⁴), W/m^2K^4; any exponent)
  n = 0.3 1/h        (reciprocal units after a space; also h^-1, h⁻¹)
  eta = 89.2 %       (% and ‰ are units: eta = 0.892; rh=50 %)
  b = 0.25 kg/kWh    (prefixes stay prefixes: 1/kPa, kg/MJ)
  r = 2 °C/h         (°C in a compound unit is a difference: K/h)
  n = 1450 rpm       (rpm = U/min = 1/min: revolutions per time)
  T = +5 °C          (a sign before the number, also T=+5 °C in calls)
Only the unit symbols of the program count (kW, min, m3/h, l/d,
kWh/a, SI prefixes before SI units): 5 Min, 75 PS, 20 qm, 5 KW or
20 Grad are reported instead of being read as some other unit.
Each quantity is given once; a second value (x = 5, x = 3) is
checked like an equation and reported as a contradiction.
A check equation holds if both sides agree within 0.1 %: a rounded
control value (4.18 for 4.1823) is fine, 4.3 is a contradiction.
A constant WITHOUT unit is dimensionless (eta = 0.8) - except 0:
zero is zero in every unit, its unit follows from the equations
(Q_12 = 0 next to Q_12 + W_12 = m*c_v*(T_2 - T_1) is in kJ).
Not allowed: units inside equations (T_2 - 20 °C) - define a
variable instead (T_0 = 20 °C, then T_2 - T_0).

INTERNAL UNITS (SI):
--------------------
All calculations use SI base units internally:
  Temperature  K           Pressure       Pa
  Enthalpy     J/kg        Entropy, cp    J/(kg K)
  Energy       J           Power          W
  Length       m           (also µm, cm, mm -> m)
  Angle        rad         (30 deg -> 0.5236; see ANGLES)
Inputs with units are converted automatically:
  T = 25 °C    p = 1 bar    h = 100 kJ/kg    Q = 5 kW
Plain numbers WITHOUT unit are SI values (p=1 means 1 Pa!).
Also in equations: in 24/(24 - t_S) with t_S = 2 h the 24 is
24 s (hint ⓘ) - define t_d = 24 h and write t_d - t_S.
Results are displayed in °C, bar, kJ/kg, kW (see Settings).

MATHEMATICAL FUNCTIONS:
-----------------------
sin(x), cos(x), tan(x)     Trigonometric (number x in degrees,
                           angle with unit in its unit)
asin(x), acos(x), atan(x)  Inverse trig functions (result in degrees)
sinh(x), cosh(x), tanh(x)  Hyperbolic functions (radians)
exp(x)                      e^x
ln(x)                       Natural logarithm
log10(x), lg(x)             Base 10 logarithm
sqrt(x)                     Square root
abs(x)                      Absolute value
sign(x)                     Sign: -1 for x < 0, 0 for x = 0, 1 for
                            x > 0 (a number, whatever unit x has):
                            dp = C*V_dot^2*sign(V_dot)
ceil(x), floor(x), round(x) Round up / down / to nearest integer
                            (round: 2.5 -> 3, -2.5 -> -3)
max(a, b), min(a, b)        Maximum / minimum
IF(a, b, x, y, z)           Case distinction: x if a < b,
                            y if a = b, z if a > b (see below)
value(x, unit)              Number of x in a unit (see below)
quantity(z, unit)           Quantity from a number in a unit
pi                          Pi constant
ANGLES: a number without unit in sin/cos/tan is in degrees
(sin(30) = 0.5), asin/acos/atan give degrees. Angles with a unit are
SI internally (rad, like all quantities): with a = 30 deg and
omega = 10 rad/s, sin(a), sin(omega*t), s = a*r and u = omega*r
are correct; asin/acos/atan give the angle if the result is used as
an angle with a unit (a + asin(x)). A number in a sum with an angle
is a value in rad (hint ⓘ) - write c = 90 deg. Formulas from the
literature that use radians (e.g. view factors): atan(x)*pi/180.
Functions of the sheet (FUNCTION name(a, b) = ...): see below.

CONSTANTS - name#:
------------------
Constants of the program are written with a trailing #. They
have their own names: a variable sigma, g or R of the sheet stays
free and cannot overwrite a constant. Insert them with the button
Constants above the equations or Edit > Insert Constant.
@CONSTANTS@
  Q = eps*sigma#*A*(T_1^4 - T_2^4)       F_G = m*g#
  rho_n = p_n#*M/(R#*T_n#)               U_0 = -dg/(2*F#)
Each constant has its unit and appears in the results. It cannot
be assigned (sigma# = ... is reported); for a value of your own
use your own name (sigma = 5.67e-8 W/m2K4).

CASE DISTINCTION - IF:
----------------------
IF(a, b, x, y, z) compares a with b:
  a < b  ->  x          a = b  ->  y          a > b  ->  z
Usable in every equation, nested and in parametric studies.
Also written if(...) or If(...).
Examples:
  Re = 5000
  Re_krit = 2300
  Nu = IF(Re, Re_krit, 3.66, 3.66, 0.023*Re^0.8*0.7^0.4)
                         {laminar below Re_krit, else turbulent}
  T_1 = 20 °C
  T_2 = 30 °C
  T_max = IF(T_1, T_2, T_2, T_2, T_1)       {same as max(T_1, T_2)}
  eps = 1.1
  s_1 = IF(eps, 1.065, 0, 1, 1)             {0 below 1.065, else 1}
  k = 3
  F = IF(k, 2, 0.13, 0.33, IF(k, 4, 0.56, 0.87, 1.13))
                         {value from a table: k = 1, 2, 3, 4, >4}
a and b must have the same unit; x, y and z as well.
All five arguments are evaluated, also the branch not chosen:
it must be computable (no division by zero, no CoolProp call
outside the valid range); sqrt or ^ of a negative number does
no harm there.
If a or b is itself unknown (iterated), the equation jumps at
a = b; if the solver fails, set an initial value (see below).
Comparisons (<, >, ==) and if/else are not available otherwise.

INDEXED QUANTITIES, LOOPS, FUNCTIONS OF THE SHEET:
--------------------------------------------------
x[3] is a quantity of its own, like x_3 (index: integer from 0).
Several values at once, one per element, with one unit:
  C[1..3] = [25 312.5 39.06] Pa/(m^3/h)^2
  V_dot[1..3] = 0.5 m^3/h           (one value for all elements)
A list WITHOUT index (C = [25 30 35]) stays a parametric study.
The index may be calculated from integers given in the sheet:
  N = 3         then x[N], x[N-1], x[2*N]
FOR repeats equations for every value of a counter:
  FOR i = 1:3                       (also start:step:end, 1:N)
      dp[i] = C[i]*V_dot[i]^2*sign(V_dot[i])
  END
  dp_tot = dp[1] + dp[2] + dp[3]
Inside the loop i is a number (x[i+1] = x[i] + i). Loops may be
nested. Not inside a loop: MINIMIZE, EQUILIBRIUM, REFERENCE.
Messages name the line of the sheet and the counter (i = 2).
Results: indexed quantities appear as a table in the tab Arrays
(rows = index, columns = quantities, unit in the column head -
click the head to choose another unit for the whole column).
A function of the sheet is an expression with a name:
  FUNCTION dp_R(C, V) = C*V^2*sign(V)
  C_1 = 25
  V_1 = -2
  dp_1 = dp_R(C_1, V_1)             {-100; also dp_R(C[1], V_dot[1])}
Every call is replaced by the expression before solving, so
units are derived and checked as usual. Case distinctions with
IF(a, b, x, y, z); a long expression continues with ... at the
end of the line. Blocks with several statements are not available.

OPTIMISATION - MINIMIZE / MAXIMIZE:
-----------------------------------
One line in the sheet:
  MINIMIZE goal VARY x = a .. b unit
  MAXIMIZE goal VARY x = a .. b unit, y = c .. d unit
x (and y) are chosen within the bounds so that the goal - a
variable that follows from the equations - becomes minimal or
maximal. Varied quantities are not unknowns: the sheet has one
equation less per varied quantity, and they must not have a
fixed value. The unit at the end applies to both bounds (as in
parametric studies); a bound may have its own unit. After a
comma the line may continue on the next line.
Examples:
  y = (x - 2)^2 + 1
  MINIMIZE y VARY x = 0 .. 5                   {x = 2, y = 1}
  MAXIMIZE eps_tot VARY m_dot_gly = 0.1 .. 4 kg/s
  MINIMIZE q VARY s = 11 .. 30 mm
  MAXIMIZE e_tot VARY m_dot_2 = 0.5 .. 2 kg/s,
                      m_dot_4 = 0.5 .. 2 kg/s
Result: the varied quantities appear in the results in the unit
of the bounds; the message says Minimum/Maximum and whether a
quantity is at a bound (optimum at the edge of the range).
Method: grid over the whole range (finds the best of several
local optima), then exact local search. Ranges over more than
two decades (lower bound > 0) are scanned logarithmically.
Candidates without a solution count as bad, not as an error.
Accuracy: the goal to about 1e-8 (relative); at a very flat
optimum the varied quantity to about 4 significant digits.
With a parametric study or value lists, the optimum is found
for every point.
Several statements are allowed, each with its own quantities.
If they influence each other, the result is an equilibrium
(no goal gets better alone) - for a joint optimum form ONE goal.
Diagram goal over x: replace the MINIMIZE line by a parametric
study x = a:step:b unit.
Time limit: 120 s per optimisation (per point of a study;
see SOLVER SETTINGS).

INITIAL VALUES (Solve > Initial Values):
----------------------------------------
Iterated unknowns start from automatic values: by unit (unknown
temperatures at the mean of the given ones), without units from
known neighbours in sums (T_R - T_G1: T_G1 starts near T_R).
Sheets therefore also work without any units (all values SI).
For equations with
several solutions (x^2 = 9: +3 or -3) the solver takes the one
closest to the initial value. Set your own initial values in
the dialog: in SI (288.15) or with unit (15 °C, 2 bar).
OK writes them into the sheet as a comment block:
  {$Startwerte
  x = -3
  T_2 = 15 °C
  $}
The block is saved with the file and used on every Solve, also
after opening the file on another computer. It can be edited by
hand (one value per line or separated by ';'); delete the block
to go back to the automatic values. Names that are not unknowns
of the sheet are ignored.
A start value WITH unit also sets the unit of a computed quantity
whose unit does not follow from the equations (reported under
ⓘ HINWEISE: "Einheit nicht bestimmbar ... Einheit von q angeben"),
and its display unit, e.g. an energy
per volume that would otherwise be shown as pressure (same
dimension): q_V = 600 kJ/m^3 in the block -> q_V in kJ/m³.

THERMODYNAMIC FUNCTIONS (CoolProp):
-----------------------------------
Syntax: function(fluid, param1=value1, param2=value2)
Fluid names: see Help > Fluid List (not case-sensitive).

Properties (results in SI):
  enthalpy(...)      Specific enthalpy [J/kg]
  entropy(...)       Specific entropy [J/(kg K)]
  intenergy(...)     Specific internal energy [J/kg]
  density(...)       Density [kg/m3]
  volume(...)        Specific volume [m3/kg]
  temperature(...)   Temperature [K]
  pressure(...)      Pressure [Pa]
  quality(...)       Vapor quality [-] (-1 outside the two-phase
                     region: subcooled, superheated, supercritical)
  cp(...), cv(...)   Specific heat capacity [J/(kg K)]
  viscosity(...)     Dynamic viscosity [Pa s]
  conductivity(...)  Thermal conductivity [W/(m K)]
  prandtl(...)       Prandtl number [-]
  soundspeed(...)    Speed of sound [m/s]
  gibbs(...)         Gibbs free energy g = h - T*s [J/kg]
  molarmass(fluid)   Molar mass [kg/mol], shown in kg/kmol
cp, cv, viscosity, conductivity, prandtl and soundspeed exist only
in one phase: inside the two-phase region (0 < x < 1) they are
reported - use x=0 (boiling liquid) or x=1 (saturated vapour).
Below the triple point (water: 0.01 °C) the substance is vapour or
solid. Vapour and saturation over ice are computed correctly:
pressure(water, T=-10 °C, x=1) = 259.9 Pa (sublimation pressure),
temperature(water, p=..., x=1) is the frost point, x=1 is vapour
over ice. For the solid itself there are no data: where the liquid
would be needed (T, p in the liquid region, x < 1) the subcooled
liquid is returned with a hint ⓘ (metastable, not the stable
state); the region of the solid and states far below (water:
about -41 °C) are reported. Ice data exist only for water.

State properties (2 required; SI or with unit):
  T = Temperature [K]        e.g. T=373.15 K or T=100 °C
  p = Pressure [Pa]          e.g. p=1 bar or p=100000
  h = Enthalpy [J/kg]        e.g. h=2500 kJ/kg
  s = Entropy [J/(kg K)]     e.g. s=7 kJ/(kg*K)
  x = Vapor quality [-]      0 ... 1 (x = 2 is reported)
  rho (or d) [kg/m3], u [J/kg], v [m3/kg]
A unit that does not fit the property (e.g. p=1 kg) is reported.

Examples:
  h = enthalpy(water, T=373.15 K, p=1 bar)   {100°C, 1 bar}
  h = enthalpy(water, T=100 °C, p=1 bar)     {also valid}
  rho = density(R134a, T=298.15 K, x=1)      {25°C, sat. vapor}

Reference state (zero point of h, u, s) - own line:
  REFERENCE R717 IIR    h = 200 kJ/kg, s = 1 kJ/(kg K) for
                        saturated liquid at 0 °C (refrigeration)
  REFERENCE R134a ASHRAE   h = 0, s = 0 sat. liquid at -40 °C
  REFERENCE water NBP   h = 0, s = 0 at the normal boiling point
  REFERENCE R717 DEFAULT   CoolProp standard (also without line)
Applies to the whole sheet and all names of the fluid (R717 =
ammonia). Differences (q_0, w_t, EER), T, p, x, rho stay the same.
Standard is already IIR for R134a, R32, R410A, CO2, propane, ...;
not for ammonia (h' at 0 °C = 345.7 kJ/kg) and water (IAPWS).

IDEAL GASES AND CONDENSED SPECIES (NASA data, prefix IG:):
----------------------------------------------------------
Same functions with the species name after IG: (or IG::), e.g.
IG:N2, IG:O2, IG:CO2, IG:H2O, IG:CH4, IG:H2, IG:Air, IG:H2O(L)
(liquid), IG:H2O(cr) (ice), IG:C(gr) (graphite), IG:C8H18,isooctane
- about 2000 species, see Help > Fluid List. Data: NASA CEA
thermo.inp (McBride, Zehe, Gordon, NASA TP-2002-211556).
Per kg in SI as with CoolProp; h includes the enthalpy of
formation (h = h_f at 25 °C), s is the absolute entropy - so
combustion and fuel cell balances need no reference point.
Gases (ideal): T alone gives h, u, cp, cv, soundspeed (p allowed,
no effect); entropy, gibbs, volume, density need T and p (no
silent 1 bar): s = s°(T) - R*ln(p/1 bar). temperature from h, u
or (s, p); pressure from (T, s) or (T, rho).
Condensed (L), (cr): enthalpy, entropy, gibbs, cp from T, without
pressure effect; no density (use CoolProp without IG:).
Examples:
  h = enthalpy(IG:N2, T=20 °C)
  s = entropy(IG:N2, T=20 °C, p=10 bar)
  g = gibbs(IG:H2O(L), T=25 °C, p=1 bar)
  M = molarmass(IG:CH4)
  M_w = molarmass(water)                     {CoolProp fluid}
Molar values: times molarmass, e.g. h_m = h*M in kJ/mol;
cell voltage E_0 = -Delta_G/(2*F) with F = 96485.33212 C/mol.
Electrical units: V, A, A/cm^2, C/mol, ohm (also Ω, Ohm, kΩ),
e.g. ASR = 0.5 ohm*cm^2 (area specific resistance).
T outside the data range is an error (most gases from 200 K or
300 K, IG:Air 300 ... 6000 K). Names: exact, otherwise not
case-sensitive if unique (IG:co is ambiguous: CO or Co).
REFERENCE does not apply to IG: species.

CHEMICAL EQUILIBRIUM - EQUILIBRIUM (Gibbs minimisation):
--------------------------------------------------------
Own statement; IN and OUT may stand in their own lines, after ','
a list goes on in the next line:
  EQUILIBRIUM T=T_3, p=p_3
    IN  IG:CH4 = n_CH4_2, IG:O2 = n_O2_2, IG:N2 = n_N2_2
    OUT IG:CH4 = n_CH4_3, IG:H2O = n_H2O_3, IG:CO = n_CO_3,
        IG:CO2 = n_CO2_3, IG:H2 = n_H2_3, IG:N2 = n_N2_3
OUT gets the composition with minimum Gibbs energy at T and p
under the element balances of IN - no reactions to choose, all
amounts >= 0 (unique minimum), traces down to 1e-30 resolved.
Amounts in mol or mol/s (OUT in the unit of IN), also as number
with unit (IG:N2 = 3.76 mol). T and p as variable or with unit.
T may be unknown, e.g. an adiabatic reformer: write the energy
balance with enthalpy(IG:..., T=T_3) - no start values needed.
Condensed species (IG:C(gr) soot, IG:H2O(L) water) appear only
if stable and only inside their data range (H2O(cr) up to 0 °C,
H2O(L) 0...327 °C), as in NASA CEA. Gases outside their range
(IG:NO2 from 300 K) are left out with a warning - fine for a
trace, wrong for a main product. Ideal gases from the NASA
data (p° = 1 bar). Method: element potentials as NASA CEA
(Gordon/McBride, RP-1311). Comments and blank lines may stand
inside the statement; separate entries with ','. Messages name
the statement: EQUILIBRIUM (Zeile 5): IG:H2O = n_D. The same
species twice under IN (two streams) is summed. The gas phase
may vanish (H2 + O2 below the boiling temperature at p: only
H2O(L)). Ions and electrons (IG:Ar+, IG:e-) are not supported
(no charge balance) and are reported.
Dew point: amount of condensate n_L = 0 holds for every T above
it (not unique) - give a small amount (n_L = 1e-6*n_W) instead.

HUMID AIR FUNCTIONS:
--------------------
Syntax: HumidAir(property, T=..., rh=..., p_tot=...)  (3 inputs)
Outputs: T, T_dp, T_wb [K], h [J/kg dry air], w (or x) [kg/kg],
         rh (or phi) [-], p_w [Pa], rho_tot, rho_a, rho_w [kg/m3],
         v [m3/kg dry air], cp [J/(kg K), per kg dry air],
         cp_ha [per kg humid air]
Inputs:  T [K], p_tot (or p) [Pa], rh (or rF, phi) [-],
         w (or x) [kg/kg], p_w [Pa], h [J/kg],
         T_dp [K] (dew point), T_wb [K] (wet bulb)

  h = HumidAir(h, T=298.15 K, rh=0.5, p_tot=1 bar)   {25°C}
  h = HumidAir(h, T=25 °C, rh=0.5, p_tot=1 bar)      {also valid}
  w = HumidAir(w, T=30 °C, rh=0.6, p_tot=1 bar)
  T_dp = HumidAir(T_dp, T=25 °C, w=0.01, p_tot=1 bar)
  w = HumidAir(w, T=12 °C, T_dp=8 °C, p_tot=1 bar)
A state with more water than saturated air can hold (w > w_s at
T, p - fog) is reported as "Zustand übersättigt": the condensate
has to be part of the balance. Saturated air gives rh = 1.

RADIATION FUNCTIONS (Blackbody):
--------------------------------
Temperature T in K, wavelengths in m (SI). Units can be used for
variables and inside the call (500 °C, 5 µm). Plain numbers are
SI like everywhere: Eb(1000, 5) means 5 m - write 5 µm.

  Eb(T, lambda)              Spectral emissive power
                             [W/m3 internally, shown as W/(m2 µm)]
  Blackbody(T, l1, l2)       Fraction of energy in range l1..l2 [-]
  Blackbody_cumulative(T, l) Cumulative fraction from 0 to l [-]
  Wien(T)                    Wavelength of maximum emission
                             [m internally, shown in µm]
  Stefan_Boltzmann(T)        Total emissive power [W/m2]

Examples:
  T_s = 500 °C
  L = 5 µm
  E = Eb(T_s, L)                       {spectral power at 5 µm}
  lambda_max = Wien(T_s)               {peak wavelength}
  E_1 = Eb(300 °C, 5 µm)               {units inside the call}
  E_2 = Eb(573.15, 5e-6)               {numbers are SI: K and m}
  f = Blackbody(1273.15, 0.4 µm, 0.7 µm)   {visible, 1000°C}
  E_total = Stefan_Boltzmann(373.15)   {total emission at 100°C}

HEAT TRANSFER FUNCTIONS:
------------------------
Nusselt correlations, view factors, heat exchangers (ε-NTU) and
the correction factor F of the log mean temperature difference.
Choose with sketches: button Functions above the equations. The
window shows formula, characteristic length, range of validity
and source and inserts the call.

  Nu_L = Nusselt(plate, Re=2e5, Pr=0.71)
  Nu_d = Nusselt(pipe, Re=5e4, Pr=6.1, d=20 mm, L=3 m)
  phi_12 = ViewFactor(rectangles_parallel, x=5 m, y=4 m, L=2.6 m)
  eps = Effectiveness(counterflow, NTU=2.5, C=0.5)
  F = CorrectionFactor(crossflow_unmixed, NTU=2.5, C=0.5)

First argument: the arrangement, then name=value. The result is
dimensionless: mean Nusselt number, view factor from surface 1
to surface 2, effectiveness eps, correction factor F.
@HEAT_EXCHANGERS@
In the sheet these are ordinary names, for instance C_dot_min,
C_dot_max, C_star, UA, Q_dot, T_h_in (Examples, example 9).
F is 1 for counterflow. For the other arrangements it is the
approximation of the VDI Heat Atlas (within 2.5 % for C* >= 0.5
and F >= 0.75). Tube rows and plate exchangers are listed twice:
there F depends on which stream has the smaller capacity rate (in
the tubes or outside - see the sketches). Exact for every
arrangement:
  F = CorrectionFactor(effectiveness, eps=0.6, NTU=1.5, C=0.8)
Lengths in any unit - only their ratios count. Angles like in
sin/cos: a number is in degrees, quantities with a unit (30 deg,
0.5 rad) are converted.
The Nusselt number belongs to the characteristic length named in
the window (cylinder_cross: L = pi/2*D) - Re or Ra and the heat
transfer coefficient alpha = Nu*lambda/L use the same length.
Unknown arguments are solved for: Re from Nu, NTU from eps, a
distance from the view factor.
Outside the range of validity the value is still calculated; a
hint names the quantity and the range. Not computable (Re <= 0,
angle outside a table, impossible geometry) is an error.
Sources: VDI Heat Atlas (2013), Marek/Nitsche (2007), Mitchell/
Braun (2012). View factors, ε-NTU relations and correction
factors are checked against numerical solutions.

@HEAT_TRANSFER@

VARIABLE NAMES:
---------------
Letters, digits and _ (not starting with a digit), case-sensitive.
No Greek letters or umlauts (reported): Phi, eta, lambda, Q_waerme.
Python keywords can be used: lambda = 0.04 W/mK works.
Not usable: and, or, not, True, False, None.
e is a normal variable; Euler's number: exp(1).
A variable may be named like a function (cp = cp(air, T=T_1,
p=p_1)): before '(' the name is the function, otherwise the
variable. pi is the constant. Function names: lower case; the
property, HumidAir and radiation functions in any case.

TEMPERATURE DIFFERENCES - ALWAYS IN K:
--------------------------------------
°C and °F are ALWAYS absolute temperatures (10 °C = 283.15 K).
Enter temperature DIFFERENCES in K:
  dT_1 = 10 K           {difference of 10 K}
  dT_1 = 10 °C          {WRONG: 283.15 K, an absolute temperature}
The name does not matter (dT, delta, theta, x, ...). Whether a
quantity is a temperature or a difference follows from the
equations (absolute temperatures are points, differences are
steps between them):
  theta = T_1 - T_2     {difference}
  T_1 = T_2 + x         {x difference, T_1 and T_2 absolute}
  T_m = (T_1 + T_2)/2   {absolute}
  enthalpy(water, T=T_s, ...), Eb(T, ...)  {T_s, T absolute}
  Q = m*c*(T_1 - T_2)   {a temperature in a product that is not
                         a temperature is a difference: T_1 - T_2;
                         with T_1 absolute, T_2 is absolute}
  Q = m*c*theta         {theta difference}
  theta = Q/(m*c)       {the same equation: theta difference}
  m_3*T_3 = m_1*T_1 + m_2*T_2   {mixing, m_3 = m_1 + m_2:
                         T_3 absolute like T_1, T_2}
  sigma*T^4             {T absolute (radiation needs Kelvin)}
For the display, each equation is also checked with the solution:
it must stay valid when the zero point of the temperature scale
is shifted (absolute temperatures shift, differences do not).
Absolute temperatures are shown in °C (Settings), differences
in K (the unit selector offers only K: °C is always absolute).
Values entered in K whose meaning cannot be decided are shown
as entered (K). T only in p*v = R*T (product): shown in K -
the value in K is right either way.
A SUM of absolute temperatures (T_3 = T_1 + T_2) is neither a
temperature nor a difference - the result would depend on the
zero point of the scale (20 °C + 40 °C: 60 °C as Celsius numbers,
333.15 °C as Kelvin values). This is an error; write the intended
calculation (the message offers it):
  x = 10 K                    {a difference: in K}
  value(T_3, °C) = value(T_1, °C) + value(T_2, °C)  {60 °C}
  value(T_3, K) = value(T_1, K) + value(T_2, K)     {Kelvin}
A temperature with a factor is a law in Kelvin (ratio scale):
  T_2 = T_1*(p_2/p_1)^0.286, T_2 = 2*T_1, EER*(T_c - T_0) = T_0

TEMPERATURE SCALE - IMPORTANT:
------------------------------
Temperatures are ALWAYS calculated in KELVIN, without exception.
Physical laws work directly (p*v = R*T, sigma*T^4,
T_2 = T_1*(p_2/p_1)^...).
Formulas DEFINED IN °C (heating curve, Magnus formula,
cp(theta) polynomials) are numeric-value equations - write them
with value() and quantity() (see next section), otherwise the
result is wrong without any error message.

NUMERIC-VALUE EQUATIONS - value() / quantity():
-----------------------------------------------
Empirical formulas often hold only for NUMBERS in certain units
(heating curve in °C, h = 5.7 + 3.8*v with v in m/s):
  value(x, unit)     number of the quantity x in that unit
                     (dimensionless), e.g. value(T_a, °C)
  quantity(z, unit)  quantity from a number z in that unit
Any unit works (°C, °F, bar, kW, m3/h, %, ...).
Examples:
  T_a = -5 °C
  T_VL = quantity(20 + 1.5*(20 - value(T_a, °C)), °C)
                         {heating curve in °C: 57.5 °C}
  v = 2 m/s
  h = quantity(5.7 + 3.8*value(v, m/s), W/(m^2*K))
  p = 3 bar
  n = value(p, bar)      {3}
The unit check knows these functions: value(T_a, °C) requires a
temperature, the result of quantity(..., W/(m^2*K)) has W/(m²K).

PARAMETRIC STUDIES (Sweeps):
----------------------------
Syntax: variable = start:step:end [unit]

Examples:
  x = 0:0.25:1          {0, 0.25, 0.5, 0.75, 1}
  T = 20:5:40 °C        {20, 25, 30, 35, 40 °C}
  p = 1:0.5:3 bar       {1, 1.5, 2, 2.5, 3 bar}
Without unit, values are SI (T = 20:5:40 would be 20..40 K).

Value lists (e.g. measured data):
  T_a = [-5.2 -4.8 -3.9 -2.7] °C
  m_dot = [0.95; 1.02; 1.00; 0.98] kg/s
Separators: space, tab, line break, ';' or ','. Decimal POINT.
A list may span several lines - paste a column from Excel/CSV/
TXT between [ and ] (via clipboard). Unit after the ].

Several sweep variables / lists are combined point by point
(same number of values). Points without solution are reported.

After solving: Plot > New Plot Window (several curves) or
Plot > Quick Plot X-Y.

FILES AND PDF:
--------------
File > Save stores the sheet as text (.hes, .txt). Before New,
Open, Examples or closing the program replace equations that have
not been saved, the program asks whether to save them.
File > Export PDF (Ctrl+P) writes the equations and the solution
into a PDF file, to hand in or to check a calculation later:
comments in blue, results in alphabetical order with the units
shown, all points of a parametric study, messages, unit warnings,
hints and residuals. Equations or solution can also be exported
alone. Line numbers beside the equations in the PDF: tick
File > Export PDF > Line Numbers (the messages name the line).
If the sheet was changed after the last Solve, the export offers
to solve first - otherwise the PDF says so.

VIEW:
-----
Line numbers beside the equations (messages name the line):
View > Line Numbers or F7. Light mode with white background and
black text, e.g. for a projector: View > Light Mode, F6 or the
button ☀ / ☾. Font size: Ctrl + / Ctrl -.

SOLVER SETTINGS:
----------------
Settings > Solver (for the running session, not saved):
Relative residual - an equation counts as solved when its
  residual is below this fraction of the size of its terms
  (default 1e-8, allowed 1e-12 ... 1e-5). Smaller values can keep
  sheets with fluid properties from converging.
Time limit per solve (default 60 s, per point of a study) and per
  optimization (default 120 s). With a longer limit a single block
  or equation gets more time as well.
A PDF export names settings that differ from the defaults.

MESSAGES:
---------
Errors name the line and mark the position with ▶, e.g.
  Zeile 14: 'r_1' ist keine Funktion ... bei: r_1 ▶( ...
Unterbestimmt  = equations missing (lists the unknowns)
Überbestimmt / Widersprüchlich = too many or conflicting values
Abbruch nach Zeitlimit = no solution within the time limit (60 s):
  set initial values (Solve > Initial Values), simplify the
  system or raise the limit (Settings > Solver)
Startwert ... / Startwerte-Block = error in {$Startwerte ... $}
  (line number as for equations)
Einheit nicht bestimmbar = the unit of these quantities does not
  follow from the equations; give the named one a unit (start
  value with unit), the others follow
Optimierung: Minimum/Maximum von ... = optimisation result;
  "an der Untergrenze/Obergrenze" = optimum at the edge of the range
⚠ UNIT WARNINGS (n) and ⓘ HINWEISE (n) above the results are
clickable and open the details in the Residuals tab.
"""
FUNCTION_HELP_TEXT = FUNCTION_HELP_TEXT.replace("@CONSTANTS@", "\n".join(physical_constants.table_lines(70)))
# Wärmeübertrager: Formelzeichen wie im Skriptum. Im Hilfe-Fenster stehen sie mit Punkt und Index
# (heat_transfer.typeset in show_function_help); FUNCTION_HELP_TEXT enthält sie in der Schreibweise des Blatts.
HEAT_EXCHANGER_HELP = """Heat exchangers - both functions use the same NTU and C:
  C_dot = m_dot·c_p   (capacity rate of a stream)
  C_dot_min, C_dot_max   (the smaller and the larger one)
  C* = C_dot_min/C_dot_max   (argument C, between 0 and 1)
  NTU = U·A/C_dot_min   (U·A: overall conductance)
  NTU method:  Q_dot = ε·C_dot_min·(T_h,in - T_c,in)
  LMTD method:  Q_dot = U·A·ΔT_log·F  with
  ΔT_log = [(T_h,in - T_c,out) - (T_h,out - T_c,in)]
           / ln[(T_h,in - T_c,out)/(T_h,out - T_c,in)]"""
_HELP_TEMPLATE = FUNCTION_HELP_TEXT                 # mit den Platzhaltern der beiden Abschnitte unten
FUNCTION_HELP_TEXT = FUNCTION_HELP_TEXT.replace("@HEAT_EXCHANGERS@", HEAT_EXCHANGER_HELP)
FUNCTION_HELP_TEXT = FUNCTION_HELP_TEXT.replace("@HEAT_TRANSFER@", "\n".join(heat_transfer.help_lines(70)))


def function_help_segments():
    """
    Der Hilfetext als Stücke (Text, tiefgestellt): wie FUNCTION_HELP_TEXT, aber die Erklärung der
    Wärmeübertrager und die Titel der Anordnungen mit gesetzten Formelzeichen (Ċ mit Punkt, min als Index).
    Beispiele und Schlüsselwörter bleiben, wie man sie tippt.
    """
    def lines(rows):
        result = []
        for index, row in enumerate(rows):
            result += list(row) + ([("\n", False)] if index + 1 < len(rows) else [])
        return result

    before, rest = _HELP_TEMPLATE.split("@HEAT_EXCHANGERS@")
    between, after = rest.split("@HEAT_TRANSFER@")
    return ([(before, False)] + lines([heat_transfer.typeset(row) for row in HEAT_EXCHANGER_HELP.splitlines()])
            + [(between, False)] + lines(heat_transfer.help_segments(70)) + [(after, False)])


def pretty_unit(unit: str) -> str:
    """
    Anzeigeform einer Einheit: degC -> °C, degF -> °F, um -> µm (pint versteht beide),
    delta_K -> K (Temperaturdifferenzen werden in K angezeigt, DIN 1345 / ISO 80000-5).
    """
    import re
    if unit == 'delta_K':
        return 'K'
    unit = unit.replace('degC', '°C').replace('degF', '°F')
    return re.sub(r'(?<![A-Za-z])um(?![A-Za-z])', 'µm', unit)


def name_sort_key(name: str):
    """
    Schlüssel für die alphabetische Reihenfolge von Größen, so wie man sie in einer Liste sucht:
    ohne Unterschied zwischen Groß- und Kleinschreibung (nach den Zeichencodes stünden alle
    Großbuchstaben vor allen kleinen: Q_zu und T_1 vor eta und h_1) und Ziffernfolgen nach ihrem
    Zahlenwert (T_2 vor T_10). Bei sonst gleichem Namen der klein geschriebene zuerst (m vor M,
    wie DIN 5007). Sortiert wird der angezeigte Name (cp, lambda, sigma#), nicht der interne.
    """
    shown = display_name(name)
    parts = re.split(r'(\d+)', shown.lower())
    return [int(part) if index % 2 else part for index, part in enumerate(parts)], shown.swapcase()


def fitted_name(name: str, available: float, measure) -> str:
    """
    Name einer Ergebniszeile für eine zu schmale Spalte: in der MITTE gekürzt (…), das Ende bleibt -
    dort steht, was gleichartige Größen unterscheidet (dp[1] / dp[2], T_pr_xp / T_pr_xm). Am Ende
    abgeschnitten wären C_pipe[1], C_pipe[2], C_pipe[3] dreimal "C_pipe". measure: Textbreite in Pixel.
    """
    if measure(name) <= available:
        return name
    bracket = name.rfind('[')
    tail = name[bracket:] if bracket > 0 and name.endswith(']') else name[-3:]
    head = name[:len(name) - len(tail)]
    while head and measure(f"{head}…{tail}") > available:
        head = head[:-1]
    shortened = f"{head}…{tail}"
    return shortened if len(shortened) < len(name) else name       # ein kurzer Name wird nicht länger


def fluid_help_text() -> str:
    """
    Text der Fluidliste - aus den Daten erzeugt (Kurznamen in thermodynamics.py,
    vollständige Liste aus CoolProp), damit die Hilfe nie vom Programm abweicht.
    """
    from thermodynamics import FLUID_ALIASES, get_available_fluids
    lines = ["=== AVAILABLE FLUIDS (CoolProp) ===", "",
             "Usage: enthalpy(water, T=20 °C, p=1 bar)",
             "Fluid names are not case-sensitive. Humid air: use HumidAir(...).", "",
             "SHORT NAMES:"]
    by_fluid = {}
    for alias, fluid in FLUID_ALIASES.items():
        by_fluid.setdefault(fluid, []).append(alias)
    for fluid in sorted(by_fluid, key=str.lower):
        lines.append(f"  {fluid:<12} {', '.join(sorted(by_fluid[fluid]))}")
    fluids = get_available_fluids()
    lines += ["", f"ALL COOLPROP FLUIDS ({len(fluids)}) - usable with these names:"]
    width = max((len(f) for f in fluids), default=10) + 2
    columns = 3
    for i in range(0, len(fluids), columns):
        lines.append("  " + "".join(f"{f:<{width}}" for f in fluids[i:i + columns]).rstrip())
    lines += _ideal_gas_help_lines()
    return "\n".join(lines) + "\n"


def _ideal_gas_help_lines() -> list:
    """Spezies der NASA-Datenbank (Präfix IG:) mit Datenbereich, Quelle und Lizenz."""
    try:
        import ideal_gas
        species = list(ideal_gas.database().values())
    except (ImportError, ValueError):
        return []
    lines = ["", "", "=== IDEAL GASES AND CONDENSED SPECIES (prefix IG:) ===", "",
             "Usage: enthalpy(IG:N2, T=20 °C), entropy(IG:N2, T=20 °C, p=10 bar)",
             "Names as listed (not case-sensitive if unique). Data range in K;",
             "(L) liquid, (cr) crystalline, (a), (b), (I) ... solid phases.",
             "Source: NASA CEA, thermo.inp (github.com/nasa/cea, commit 2f79a64),",
             "Apache License 2.0 - see data/nasa/LICENSE.txt and NOTICE.txt.",
             "McBride, Zehe, Gordon: NASA TP-2002-211556 (2002)."]
    for title, group in (("GASES", [sp for sp in species if not sp.condensed]),
                         ("CONDENSED SPECIES", [sp for sp in species if sp.condensed])):
        lines += ["", f"{title} ({len(group)}):"]
        cells = [f"{sp.name:<17}{sp.range_text().replace(' ... ', '-')}" for sp in group]
        for i in range(0, len(cells), 2):
            lines.append("  " + "".join(f"{c:<36}" for c in cells[i:i + 2]).rstrip())
    return lines


def export_to_system_clipboard(text: str) -> bool:
    """
    Übergibt Text fest an die Zwischenablage des Betriebssystems.

    Tk stellt kopierten Text auf macOS (und unter X11) nur "auf Anfrage" bereit:
    Solange das Programm läuft, können andere Programme einfügen - nach dem
    Beenden ist der Inhalt aber verloren. Daher wird beim Kopieren zusätzlich
    direkt in die System-Zwischenablage geschrieben.
    Windows: Tk übergibt die Daten beim Beenden selbst (WM_RENDERALLFORMATS).
    """
    import shutil
    import subprocess
    if sys.platform == 'darwin':
        command = ['pbcopy']
    elif sys.platform.startswith('linux'):
        for candidate in (['wl-copy'], ['xclip', '-selection', 'clipboard'],
                          ['xsel', '--clipboard', '--input']):
            if shutil.which(candidate[0]):
                command = candidate
                break
        else:
            return False
    else:
        return False
    try:
        # UTF-8 erzwingen, sonst werden °, ², µ je nach Locale verfälscht
        env = dict(os.environ, LANG='en_US.UTF-8', LC_ALL='en_US.UTF-8')
        subprocess.run(command, input=text.encode('utf-8'), check=True, timeout=5, env=env)
        return True
    except Exception:
        return False


def _suppress_macos_warning(func):
    """Wrapper um macOS Cocoa-Warnungen bei Dateidialogen zu unterdrücken."""
    if sys.platform != 'darwin':
        return func()
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        return func()
    finally:
        os.dup2(saved, 2)
        os.close(saved)


class EquationSolverApp(ctk.CTk):
    """Hauptanwendung für den Gleichungslöser."""

    def __init__(self):
        super().__init__()

        # Fenster-Konfiguration
        self.title(f"HVAC Equation Solver {__version__}")
        self.geometry("1200x800")
        self.minsize(800, 600)

        # Setze Hintergrundfarbe
        self.configure(fg_color=COLORS["bg_dark"])

        # Aktueller Dateipfad
        self.current_file = None

        # Schriftgröße (Standard: 16, Bereich FONT_SIZE_MIN..FONT_SIZE_MAX)
        self.font_size = FONT_SIZE_DEFAULT

        # Ansicht: Zeilennummern neben den Gleichungen (Meldungen nennen "Zeile n") und helles
        # Erscheinungsbild (Projektor); beides im Menü View und über F7 / F6 umschaltbar
        self.line_numbers_var = tk.BooleanVar(self, value=True)
        self.light_mode_var = tk.BooleanVar(self, value=ctk.get_appearance_mode() == "Light")
        self._line_numbers_shown = True
        self._line_number_state = None
        self._line_number_job = None
        self._comment_state = None          # (Text, Erscheinungsbild), für die die Kommentare gefärbt sind

        # Re-Entrancy-Schutz: solve() ruft self.update() auf (Fortschritt),
        # dabei dürfen F5/Solve/New/Open/Clear keinen zweiten Lauf starten
        self._solving = False

        # Gespeicherte Variablen und manuelle Startwerte
        self.known_variables = set()
        self.manual_initial_values = {}
        self.inferred_units = {}

        # Letzte Lösung (für Plots und Analysis)
        self.last_solution = None
        self.last_sweep_vars = {}
        self.last_solve_stats = {}
        self.last_analysis = None
        self.current_unit_values = {}  # Einheiten-Informationen für Variablen
        self.arrays_tab = None      # Reiter Arrays (nur wenn das Blatt Größen mit Index enthält)
        self.array_table = None     # die Tabelle darin (array_table.ArrayTable)
        self._array_fields = {}     # angezeigter Name -> {Index: interner Name}
        self._array_units = {}      # angezeigter Name -> im Spaltenkopf gewählte Einheit
        self.value_labels = {}  # Referenzen auf Value-Labels (für Unit-Änderung)
        self.unit_dropdowns = {}  # Referenzen auf Unit-Dropdowns
        self.temp_display_unit = ctk.StringVar(value="degC")  # Standard-Anzeigeeinheit für Temperaturen (°C)
        self.pressure_display_unit = ctk.StringVar(value="bar")  # Standard: bar (statt Pa)
        self.energy_display_unit = ctk.StringVar(value="kJ")  # Standard: kJ (statt J)
        self.power_display_unit = ctk.StringVar(value="kW")  # Standard: kW (statt W)
        # Änderung einer Anzeige-Einstellung -> Ergebnisse sofort neu anzeigen
        self._last_results_args = None
        # Für den PDF-Export: Text des Blatts beim letzten Lösen (None: nicht gelöst) und die
        # vollständige Meldung (die Info-Zeile kürzt lange Meldungen)
        self._solved_text = None
        self._full_message = None
        self._solved_settings = ""          # geänderte Einstellungen des Lösers beim letzten Lösen (für das PDF)
        # File > Export PDF > Line Numbers: Zeilennummern neben den Gleichungen im PDF (Vorgabe: ohne)
        self.pdf_line_numbers = tk.BooleanVar(value=False)
        for display_var in (self.temp_display_unit, self.pressure_display_unit,
                            self.energy_display_unit, self.power_display_unit):
            display_var.trace_add("write", lambda *args: self._refresh_results())

        # Grid-Konfiguration
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Erstelle die GUI-Elemente
        self._create_header()
        self._create_main_content()
        self._create_statusbar()
        self._create_menu()
        # Schließen (Fensterknopf, Exit, unter macOS Cmd+Q) fragt bei ungespeicherten Änderungen nach
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if sys.platform == "darwin":
            try:
                self.createcommand("::tk::mac::Quit", self._on_close)
            except Exception:
                pass
        self._setup_bindings()

    def _create_header(self):
        """Erstellt den Header mit Logo, Titel und Buttons."""
        header = ctk.CTkFrame(self, fg_color=COLORS["bg_frame"], corner_radius=0, height=60)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        # Logo/Icon Frame
        logo_frame = ctk.CTkFrame(header, fg_color=COLORS["accent"], width=50, height=50, corner_radius=8)
        logo_frame.grid(row=0, column=0, padx=15, pady=8)
        logo_frame.grid_propagate(False)

        logo_label = ctk.CTkLabel(logo_frame, text="Σ", font=ctk.CTkFont(size=28, weight="bold"),
                                   text_color="white")
        logo_label.place(relx=0.5, rely=0.5, anchor="center")

        # Titel
        title_frame = ctk.CTkFrame(header, fg_color="transparent")
        title_frame.grid(row=0, column=1, sticky="w", padx=10)

        title_label = ctk.CTkLabel(title_frame, text="HVAC Equation Solver",
                                    font=ctk.CTkFont(size=20, weight="bold"),
                                    text_color=COLORS["text"])
        title_label.pack(anchor="w")

        subtitle_label = ctk.CTkLabel(title_frame, text="Thermodynamic System Analysis",
                                       font=ctk.CTkFont(size=12),
                                       text_color=COLORS["text_dim"])
        subtitle_label.pack(anchor="w")

        # Buttons Frame
        buttons_frame = ctk.CTkFrame(header, fg_color="transparent")
        buttons_frame.grid(row=0, column=2, padx=15, pady=8)

        # Solve Button (prominent)
        self.solve_btn = ctk.CTkButton(
            buttons_frame,
            text="▷ Solve",
            command=self.solve,
            width=100,
            height=36,
            fg_color=COLORS["accent"],
            hover_color=COLORS["accent_hover"],
            font=ctk.CTkFont(size=14, weight="bold")
        )
        self.solve_btn.pack(side="left", padx=(0, 5))

        # F5 Badge
        f5_label = ctk.CTkLabel(buttons_frame, text="F5", font=ctk.CTkFont(size=10),
                                 text_color=COLORS["text_dim"],
                                 fg_color=COLORS["bg_dark"], corner_radius=4,
                                 width=24, height=18)
        f5_label.pack(side="left", padx=(0, 10))

        # Clear Button
        self.clear_btn = ctk.CTkButton(
            buttons_frame,
            text="⊘ Clear",
            command=self.clear_all,
            width=80,
            height=36,
            fg_color=COLORS["bg_dark"],
            hover_color=COLORS["border"],
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(size=13)
        )
        self.clear_btn.pack(side="left", padx=(0, 5))

        # Examples Button
        self.example_btn = ctk.CTkButton(
            buttons_frame,
            text="☰ Examples",
            command=self._insert_example,
            width=100,
            height=36,
            fg_color=COLORS["bg_dark"],
            hover_color=COLORS["border"],
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(size=13)
        )
        self.example_btn.pack(side="left", padx=(0, 5))

        # Hell/Dunkel (heller Grund, schwarze Schrift für den Projektor)
        self.theme_btn = ctk.CTkButton(
            buttons_frame,
            text="☀" if ctk.get_appearance_mode() == "Dark" else "☾",
            command=self.toggle_theme,
            width=36,
            height=36,
            fg_color=COLORS["bg_dark"],
            hover_color=COLORS["border"],
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(size=18)
        )
        self.theme_btn.pack(side="left", padx=(0, 5))

        # Settings Button
        self.settings_btn = ctk.CTkButton(
            buttons_frame,
            text="⚙",
            command=self.show_settings,
            width=36,
            height=36,
            fg_color=COLORS["bg_dark"],
            hover_color=COLORS["border"],
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(size=18)
        )
        self.settings_btn.pack(side="left")

    def _create_main_content(self):
        """Erstellt den Hauptinhalt mit Equations und Solution Panels."""
        # Container Frame
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.grid(row=1, column=0, sticky="nsew", padx=10, pady=10)
        content.grid_columnconfigure(0, weight=1)
        content.grid_rowconfigure(0, weight=1)

        # Verschiebbare Trennung zwischen Gleichungen und Lösung. tk.PanedWindow, nicht ttk: der
        # Trennbalken des ttk-Widgets folgt auf macOS dem Erscheinungsbild des SYSTEMS (im dunklen
        # System ein schwarzer Balken auch im hellen Modus des Programms), der des Tk-Widgets
        # nimmt die Fensterfarbe an
        self.paned = tk.PanedWindow(content, orient=tk.HORIZONTAL, sashwidth=6, borderwidth=0,
                                    relief="flat", sashrelief="flat", opaqueresize=True,
                                    background=theme_color("bg_dark"))
        self.paned.grid(row=0, column=0, sticky="nsew")

        # Linkes Panel: Equations (in eigenem Frame für PanedWindow)
        eq_container = ctk.CTkFrame(self.paned, fg_color=COLORS["bg_dark"], corner_radius=0)
        self._create_equations_panel(eq_container)
        self.paned.add(eq_container, stretch="always", minsize=260)

        # Rechtes Panel: Solution (in eigenem Frame für PanedWindow)
        sol_container = ctk.CTkFrame(self.paned, fg_color=COLORS["bg_dark"], corner_radius=0)
        self._create_solution_panel(sol_container)
        self.paned.add(sol_container, stretch="always", minsize=220)

        # Aufteilung 2 : 1 wie bisher; sie bleibt beim Ändern der Fenstergröße erhalten und folgt
        # dem Trennbalken, wenn er verschoben wird
        self._pane_ratio = 2 / 3
        self.paned.bind("<Configure>", self._place_sash)
        self.paned.bind("<ButtonRelease-1>", self._remember_sash)

    def _place_sash(self, event=None):
        """Setzt den Trennbalken auf den gemerkten Anteil der Breite."""
        width = self.paned.winfo_width()
        if width > 100:
            try:
                self.paned.sash_place(0, int(self._pane_ratio * width), 0)
            except tk.TclError:
                pass

    def _remember_sash(self, event=None):
        """Merkt die Aufteilung, nachdem der Trennbalken verschoben wurde."""
        width = self.paned.winfo_width()
        if width > 100:
            try:
                self._pane_ratio = min(0.85, max(0.15, self.paned.sash_coord(0)[0] / width))
            except tk.TclError:
                pass

    def _create_equations_panel(self, parent):
        """Erstellt das Equations Panel."""
        # Parent konfigurieren für Ausdehnung
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        eq_frame = ctk.CTkFrame(parent, fg_color=COLORS["bg_frame"], corner_radius=10)
        eq_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=0)
        eq_frame.grid_columnconfigure(0, weight=1)
        eq_frame.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(eq_frame, fg_color="transparent", height=40)
        header.grid(row=0, column=0, sticky="ew", padx=15, pady=(10, 5))

        # Icon und Titel
        ctk.CTkLabel(header, text="T", font=ctk.CTkFont(size=16, weight="bold"),
                      text_color=COLORS["info"]).pack(side="left")
        ctk.CTkLabel(header, text="  EQUATIONS", font=ctk.CTkFont(size=13, weight="bold"),
                      text_color=COLORS["text"]).pack(side="left")

        # Konstanten des Programms (sigma#, g#, R# ...): Auswahl fügt den Namen an der Schreibmarke ein
        self.constants_btn = ctk.CTkButton(
            header,
            text="Constants ▾",
            command=self._show_constants_menu,
            width=104,
            height=24,
            fg_color=COLORS["bg_dark"],
            hover_color=COLORS["border"],
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(size=11)
        )
        self.constants_btn.pack(side="left", padx=(14, 0))

        # Wärmeübertragung (Nusselt, ViewFactor, Effectiveness, CorrectionFactor): Auswahlfenster mit Skizzen
        self.functions_btn = ctk.CTkButton(
            header,
            text="Functions ▾",
            command=self._show_functions_menu,
            width=104,
            height=24,
            fg_color=COLORS["bg_dark"],
            hover_color=COLORS["border"],
            border_width=1,
            border_color=COLORS["border"],
            text_color=COLORS["text"],
            font=ctk.CTkFont(size=11)
        )
        self.functions_btn.pack(side="left", padx=(8, 0))

        # Syntax-Hinweis
        syntax_hint = ctk.CTkLabel(
            header,
            text='x + y = 10   ·  Kommentare: "..." oder {...}',
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_dim"]
        )
        syntax_hint.pack(side="right")

        # Editor mit Zeilennummern-Leiste links (ein-/ausblendbar)
        editor = ctk.CTkFrame(eq_frame, fg_color="transparent")
        editor.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        editor.grid_columnconfigure(1, weight=1)
        editor.grid_rowconfigure(0, weight=1)

        self.line_numbers = tk.Canvas(editor, width=40, highlightthickness=0, borderwidth=0,
                                      background=theme_color("bg_frame"))
        self.line_numbers.grid(row=0, column=0, sticky="ns", padx=(0, 2))

        # Text Editor
        self.equations_text = ctk.CTkTextbox(
            editor,
            font=ctk.CTkFont(family="Courier", size=self.font_size),
            fg_color=COLORS["bg_input"],
            text_color=COLORS["text"],
            corner_radius=8,
            border_width=1,
            border_color=COLORS["border"],
            wrap="none"
        )
        self.equations_text.grid(row=0, column=1, sticky="nsew")

        # Enable undo/redo on the internal text widget
        self.equations_text._textbox.configure(undo=True, maxundo=-1)

        self._watch_line_numbers()

    # === Zeilennummern ===

    def _line_number_signature(self):
        """Alles, wovon die Leiste abhängt: erste sichtbare Zeile, Zeilenzahl, Schrift, Höhe, Farbe."""
        text = self.equations_text._textbox
        return (self.line_numbers_var.get(), text.index("@0,0"), text.index("end-1c").split(".")[0],
                self.font_size, text.winfo_height(), text.winfo_rooty() - self.line_numbers.winfo_rooty(),
                ctk.get_appearance_mode())

    def _watch_line_numbers(self):
        """
        Hält die Zeilennummern aktuell. Tk meldet Änderungen des Texts nicht als ein Ereignis
        (Tippen, Einfügen, Rückgängig, Laden, Rollen, Schriftgröße, Fenstergröße) - daher wird
        zehnmal je Sekunde eine kleine Signatur verglichen und nur bei Änderung neu gezeichnet.
        """
        try:
            signature = self._line_number_signature()
            if signature != self._line_number_state:
                self._line_number_state = signature
                self._draw_line_numbers()
            text = self.equations_text._textbox.get("1.0", "end-1c")
            if (text, ctk.get_appearance_mode()) != self._comment_state:
                self._highlight_comments(text)
            self._line_number_job = self.after(100, self._watch_line_numbers)
        except tk.TclError:
            self._line_number_job = None          # Fenster wird geschlossen

    def _fit_row_name(self, label):
        """Passt den Namen einer Ergebniszeile der Breite ihrer Spalte an (fitted_name); nur am sichtbaren Fenster."""
        try:
            if not label.winfo_viewable():          # nur am sichtbaren Fenster (auch die Eltern sichtbar)
                return
            # Breite des ganzen Namensfelds (das innere Textfeld ist bei diesem Ereignis noch nicht angeordnet)
            font = tkfont.Font(font=label._label.cget("font"))
            text = fitted_name(label.full_name, label.winfo_width() - 2, font.measure)
            if text != label.cget("text"):
                label.configure(text=text)
        except (tk.TclError, AttributeError):
            pass

    # === Kommentare im Editor ===

    def _highlight_comments(self, text: Optional[str] = None):
        """
        Färbt die Kommentare ("..." und {...}, auch über mehrere Zeilen) im Editor blau. Was ein
        Kommentar ist, sagt dieselbe Erkennung wie beim Einlesen (parser.comment_mask) - ein nicht
        geschlossener Kommentar bleibt in Textfarbe, wie ihn auch der Parser als Fehler liest.
        Aufgerufen von der Überwachung (_watch_line_numbers), sobald sich der Text oder das
        Erscheinungsbild geändert hat.
        """
        box = self.equations_text._textbox
        if text is None:
            text = box.get("1.0", "end-1c")
        box.tag_remove(COMMENT_TAG, "1.0", "end")
        box.tag_configure(COMMENT_TAG, foreground=theme_color("comment"))
        box.tag_lower(COMMENT_TAG)                    # eine Auswahl bleibt als Auswahl sichtbar
        if '"' in text or '{' in text:
            mask = comment_mask(text)
            offset = 0
            for number, line in enumerate(text.split("\n"), start=1):
                column, length = 0, len(line)
                while column < length:
                    if not mask[offset + column]:
                        column += 1
                        continue
                    end = column
                    while end < length and mask[offset + end]:
                        end += 1
                    box.tag_add(COMMENT_TAG, f"{number}.{column}", f"{number}.{end}")
                    column = end
                offset += length + 1
        self._comment_state = (text, ctk.get_appearance_mode())

    def refresh_comment_colors(self):
        """Färbt die Kommentare sofort (sonst beim nächsten Vergleich nach höchstens 0.1 s)."""
        self._highlight_comments()

    def comment_ranges(self) -> list:
        """Die gefärbten Bereiche des Editors als [(Anfang, Ende)] in Tk-Schreibweise 'Zeile.Spalte' (für Tests)."""
        ranges = [str(index) for index in self.equations_text._textbox.tag_ranges(COMMENT_TAG)]
        return list(zip(ranges[0::2], ranges[1::2]))

    def _line_number_positions(self):
        """[(Zeilennummer, y in der Leiste)] der sichtbaren Zeilen des Editors."""
        text = self.equations_text._textbox
        offset = text.winfo_rooty() - self.line_numbers.winfo_rooty()
        positions = []
        line = int(text.index("@0,0").split(".")[0])
        last = int(text.index("end-1c").split(".")[0])
        while line <= last:
            info = text.dlineinfo(f"{line}.0")
            if info is None:
                break                             # unterhalb des sichtbaren Bereichs
            positions.append((line, offset + info[1]))
            line += 1
        return positions

    def _draw_line_numbers(self):
        """Zeichnet die Nummern der sichtbaren Zeilen neben den Editor (gleiche Schrift, rechtsbündig)."""
        canvas = self.line_numbers
        canvas.delete("all")
        if not self.line_numbers_var.get():
            return
        font = self._line_number_font()
        last = int(self.equations_text._textbox.index("end-1c").split(".")[0])
        width = font.measure("0" * max(2, len(str(last)))) + 12
        canvas.configure(width=width, background=theme_color("bg_frame"))
        color = theme_color("text_dim")
        for line, y in self._line_number_positions():
            canvas.create_text(width - 6, y, anchor="ne", text=str(line), font=font, fill=color)

    def _line_number_font(self):
        """Schrift der Leiste: die des Editors, wie er am Bildschirm steht (Skalierung von customtkinter)."""
        try:
            return tkfont.Font(font=self.equations_text._textbox.cget("font"))
        except tk.TclError:
            return tkfont.Font(family="Courier", size=self.font_size)

    def refresh_line_numbers(self):
        """Zeichnet die Leiste sofort neu (sonst beim nächsten Vergleich nach höchstens 0.1 s)."""
        self.update_idletasks()
        self._line_number_state = self._line_number_signature()
        self._draw_line_numbers()

    def destroy(self):
        """Beendet die Überwachung der Zeilennummern, bevor das Fenster geschlossen wird."""
        if self._line_number_job is not None:
            try:
                self.after_cancel(self._line_number_job)
            except Exception:
                pass
            self._line_number_job = None
        super().destroy()

    def line_number_texts(self) -> list:
        """Die gerade gezeichneten Zeilennummern (für Tests)."""
        return [self.line_numbers.itemcget(item, "text") for item in self.line_numbers.find_all()]

    def toggle_line_numbers(self, show: Optional[bool] = None):
        """Blendet die Zeilennummern ein bzw. aus (View > Line Numbers, F7)."""
        if show is None:
            show = not self._line_numbers_shown
        self._line_numbers_shown = bool(show)
        self.line_numbers_var.set(bool(show))
        if show:
            self.line_numbers.grid()
        else:
            self.line_numbers.grid_remove()
        self._line_number_state = None
        self.status_label.configure(text=f"Line numbers {'on' if show else 'off'}")

    # === Hell / Dunkel ===

    def toggle_theme(self, light: Optional[bool] = None):
        """
        Schaltet zwischen dunklem und hellem Erscheinungsbild um (View > Light Mode, F6, ☀/☾):
        hell = weißer Grund, schwarze Schrift - für den Projektor im Hörsaal.
        """
        if light is None:
            light = ctk.get_appearance_mode() != "Light"
        ctk.set_appearance_mode("light" if light else "dark")
        self.light_mode_var.set(bool(light))
        self.theme_btn.configure(text="☾" if light else "☀")
        self.paned.configure(background=theme_color("bg_dark"))     # Trennbalken in der Fensterfarbe
        self._refresh_backgrounds()
        self.refresh_line_numbers()               # Leiste sofort in den neuen Farben
        self.refresh_comment_colors()             # Kommentare im Blau des neuen Erscheinungsbilds
        if self.array_table is not None:
            self.array_table.redraw()             # Tabelle der Größen mit Index (Tk-Zeichenflächen)
        self.status_label.configure(text=f"{'Light' if light else 'Dark'} mode")

    def _refresh_backgrounds(self):
        """
        Nach dem Umschalten: Widgets, die ihre Hintergrundfarbe als festen Wert übernommen haben,
        leiten sie neu vom Elternteil ab. customtkinter färbt nur Farbpaare (hell, dunkel) selbst um;
        ein Karteireiter (CTkTabview) reicht seine Farbe aber als festen Wert des gerade gültigen
        Erscheinungsbilds weiter, und an einem rollbaren Bereich endet die Weitergabe an die Kinder.
        Ohne dies blieben Flächen im alten Erscheinungsbild stehen (schwarze Ergebniszeilen im
        hellen Modus). Von oben nach unten, damit die Kinder die neue Farbe der Eltern vorfinden.
        """
        mode = ctk.get_appearance_mode()

        def visit(widget):
            for child in widget.winfo_children():
                try:
                    if isinstance(child, ctk.CTkBaseClass):
                        background = child.cget("bg_color")
                        if isinstance(background, str) and background != "transparent":
                            child.configure(bg_color="transparent")     # "transparent" = vom Elternteil
                    elif isinstance(child, ctk.CTkScrollableFrame):
                        child._set_appearance_mode(mode)
                except Exception:
                    pass                          # ein Widget ohne diese Optionen: nichts zu tun
                visit(child)

        visit(self)

    # === Konstanten ===

    def _constants_menu(self, parent) -> tk.Menu:
        """Menü der Konstanten des Programms: Name, Wert, Einheit, Bedeutung - Auswahl fügt name# ein."""
        menu = tk.Menu(parent, tearoff=0)
        for constant in physical_constants.CONSTANTS.values():
            label = (f"{physical_constants.sheet_name(constant.name):<8} {constant.value:.10g} "
                     f"{pretty_unit(constant.unit)}   -   {constant.description}")
            menu.add_command(label=label, command=lambda name=constant.name: self.insert_constant(name))
        return menu

    def _show_constants_menu(self):
        """Klappt die Auswahl unter der Schaltfläche Constants auf."""
        menu = self._constants_menu(self)
        button = self.constants_btn
        try:
            menu.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())
        finally:
            menu.grab_release()

    def insert_constant(self, name: str):
        """Fügt eine Konstante (sigma#) an der Schreibmarke in das Gleichungsblatt ein."""
        self.equations_text.insert("insert", physical_constants.sheet_name(name))
        self.equations_text.focus_set()
        constant = physical_constants.CONSTANTS[name]
        self.status_label.configure(
            text=f"{physical_constants.sheet_name(name)} = {constant.value:.10g} {pretty_unit(constant.unit)}")

    # === Funktionen der Wärmeübertragung ===

    def _functions_menu(self, parent) -> tk.Menu:
        """Menü der Funktionsfamilien - jede öffnet das Auswahlfenster mit den Skizzen."""
        menu = tk.Menu(parent, tearoff=0)
        for family in heat_transfer.FAMILIES:
            menu.add_command(label=f"{heat_transfer.FAMILY_TITLES[family]}...",
                             command=lambda family=family: self.show_function_browser(family))
        return menu

    def _show_functions_menu(self):
        """Klappt die Auswahl unter der Schaltfläche Functions auf."""
        menu = self._functions_menu(self)
        button = self.functions_btn
        try:
            menu.tk_popup(button.winfo_rootx(), button.winfo_rooty() + button.winfo_height())
        finally:
            menu.grab_release()

    def show_function_browser(self, family: str = heat_transfer.NUSSELT):
        """Öffnet das Auswahlfenster (bzw. holt das offene nach vorn) mit der gewählten Familie."""
        browser = getattr(self, "function_browser", None)
        if browser is not None and browser.winfo_exists():
            browser.show(family)
        else:
            browser = self.function_browser = FunctionBrowser(self, COLORS, self.insert_function_text, family)
        return browser

    def insert_function_text(self, text: str):
        """
        Fügt Kommentarzeile und Aufruf als eigene Zeilen an der Schreibmarke ein (ein Undo-Schritt):
        in einer leeren Zeile an ihrer Stelle, sonst unter der Zeile der Schreibmarke.
        """
        textbox = self.equations_text._textbox
        textbox.configure(autoseparators=False)
        try:
            textbox.edit_separator()
            if textbox.get("insert linestart", "insert lineend").strip():
                textbox.mark_set("insert", "insert lineend")
                textbox.insert("insert", "\n" + text)
            else:
                textbox.delete("insert linestart", "insert lineend")
                textbox.insert("insert", text)
            textbox.edit_separator()
        finally:
            textbox.configure(autoseparators=True)
        self.equations_text.see("insert")
        self.equations_text.focus_set()
        self.status_label.configure(text=text.splitlines()[-1])

    def _create_solution_panel(self, parent):
        """Erstellt das Solution Panel mit TabView."""
        # Parent konfigurieren für Ausdehnung
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_rowconfigure(0, weight=1)

        sol_frame = ctk.CTkFrame(parent, fg_color=COLORS["bg_frame"], corner_radius=10)
        sol_frame.grid(row=0, column=0, sticky="nsew", padx=(5, 0), pady=0)
        sol_frame.grid_columnconfigure(0, weight=1)
        sol_frame.grid_rowconfigure(1, weight=1)

        # Header
        header = ctk.CTkFrame(sol_frame, fg_color="transparent", height=40)
        header.grid(row=0, column=0, sticky="ew", padx=15, pady=(10, 5))

        # Icon und Titel
        ctk.CTkLabel(header, text="☑", font=ctk.CTkFont(size=16),
                      text_color=COLORS["success"]).pack(side="left")
        ctk.CTkLabel(header, text="  SOLUTION", font=ctk.CTkFont(size=13, weight="bold"),
                      text_color=COLORS["text"]).pack(side="left")

        # TabView für Results und Residuals
        self.tab_view = ctk.CTkTabview(
            sol_frame,
            fg_color=COLORS["bg_input"],
            segmented_button_fg_color=COLORS["bg_dark"],
            segmented_button_selected_color=COLORS["accent"],
            segmented_button_unselected_color=COLORS["bg_frame"],
            text_color=COLORS["text"],
            corner_radius=8
        )
        self.tab_view.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))

        # Results Tab
        self.results_tab = self.tab_view.add("Results")
        self._create_results_tab()

        # Residuals Tab
        self.residuals_tab = self.tab_view.add("Residuals")
        self._create_residuals_tab()

    def _create_results_tab(self):
        """Erstellt den Inhalt des Results Tabs."""
        self.results_tab.grid_columnconfigure(0, weight=1)
        self.results_tab.grid_rowconfigure(2, weight=1)

        # Status Frame
        self.status_frame = ctk.CTkFrame(self.results_tab, fg_color="transparent", height=50)
        self.status_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=5)

        # Status Label (SOLUTION FOUND / ERROR)
        self.result_status_label = ctk.CTkLabel(
            self.status_frame,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["text_dim"]
        )
        self.result_status_label.pack(side="left")

        # Unit Warning Label (⚠ UNIT WARNINGS)
        # Klickbar: springt zu den Warnungen im Residuals Tab
        self._unit_warning_font = ctk.CTkFont(size=12, weight="bold")
        self.unit_warning_label = ctk.CTkLabel(
            self.status_frame,
            text="",
            font=self._unit_warning_font,
            text_color=COLORS["warning"],
            cursor="hand2"
        )
        self.unit_warning_label.pack(side="left", padx=(20, 0))
        self.unit_warning_label.bind("<Button-1>", lambda e: self.show_unit_warnings())
        self.unit_warning_label.bind("<Enter>", lambda e: self._unit_warning_font.configure(underline=True))
        self.unit_warning_label.bind("<Leave>", lambda e: self._unit_warning_font.configure(underline=False))
        self.unit_warnings_content = None  # Inhalt der Warnungs-Sektion im Residuals Tab

        # Hinweise (z.B. mögliche Tippfehler) - ebenfalls klickbar
        self._hints_font = ctk.CTkFont(size=12, weight="bold")
        self.hints_label = ctk.CTkLabel(
            self.status_frame,
            text="",
            font=self._hints_font,
            text_color=COLORS["info"],
            cursor="hand2"
        )
        self.hints_label.pack(side="left", padx=(20, 0))
        self.hints_label.bind("<Button-1>", lambda e: self.show_hints())
        self.hints_label.bind("<Enter>", lambda e: self._hints_font.configure(underline=True))
        self.hints_label.bind("<Leave>", lambda e: self._hints_font.configure(underline=False))
        self.hints_content = None

        # Stats Label (15 direct, 1 iterative)
        self.result_stats_label = ctk.CTkLabel(
            self.status_frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_dim"]
        )
        self.result_stats_label.pack(side="right")

        # Info Frame (Equations: X, Unknowns: Y, Status: OK)
        self.info_frame = ctk.CTkFrame(self.results_tab, fg_color=COLORS["bg_dark"],
                                        corner_radius=6, height=35)
        self.info_frame.grid(row=1, column=0, sticky="ew", padx=5, pady=(0, 10))

        self.info_label = ctk.CTkLabel(
            self.info_frame,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_dim"]
        )
        self.info_label.pack(padx=10, pady=8)

        # Scrollable Frame für Variablen-Tabelle
        # Farbe als Paar (hell, dunkel), nicht "transparent": ein Karteireiter gibt seine Farbe nur als
        # festen Wert des gerade gültigen Erscheinungsbilds weiter - alles in einem rollbaren Bereich
        # behielt sonst beim Umschalten den alten Grund (Ergebniszeilen schwarz im hellen Modus)
        self.results_scroll = ctk.CTkScrollableFrame(
            self.results_tab,
            fg_color=COLORS["bg_input"],
            corner_radius=0
        )
        self.results_scroll.grid(row=2, column=0, sticky="nsew", padx=5)
        self.results_scroll.grid_columnconfigure(0, weight=1)
        self.results_scroll.grid_columnconfigure(1, weight=0)

        # Header der Tabelle
        self.table_header = ctk.CTkFrame(self.results_scroll, fg_color="transparent")
        self.table_header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))

        ctk.CTkLabel(self.table_header, text="VARIABLE", font=ctk.CTkFont(size=11, weight="bold"),
                      text_color=COLORS["text_dim"], width=150, anchor="w").pack(side="left", padx=5)
        ctk.CTkLabel(self.table_header, text="VALUE", font=ctk.CTkFont(size=11, weight="bold"),
                      text_color=COLORS["text_dim"], anchor="e").pack(side="right", padx=5)

        # Verweis auf den Reiter Arrays (nur sichtbar, wenn das Blatt Größen mit Index enthält)
        self._arrays_hint_font = ctk.CTkFont(size=11)
        self.arrays_hint = ctk.CTkLabel(self.results_scroll, text="", font=self._arrays_hint_font,
                                        text_color=COLORS["info"], anchor="w", cursor="hand2")
        self.arrays_hint.grid(row=1, column=0, columnspan=2, sticky="ew", padx=5, pady=(0, 4))
        self.arrays_hint.bind("<Button-1>", lambda e: self.show_arrays())
        self.arrays_hint.bind("<Enter>", lambda e: self._arrays_hint_font.configure(underline=True))
        self.arrays_hint.bind("<Leave>", lambda e: self._arrays_hint_font.configure(underline=False))
        self.arrays_hint.grid_remove()

        # Container für Variablen-Zeilen
        self.var_rows_container = ctk.CTkFrame(self.results_scroll, fg_color="transparent")
        self.var_rows_container.grid(row=2, column=0, columnspan=2, sticky="nsew")

    def _create_residuals_tab(self):
        """Erstellt den Inhalt des Residuals Tabs."""
        self.residuals_tab.grid_columnconfigure(0, weight=1)
        self.residuals_tab.grid_rowconfigure(0, weight=1)

        # Scrollable Frame für Residuals
        self.residuals_scroll = ctk.CTkScrollableFrame(
            self.residuals_tab,
            fg_color=COLORS["bg_input"],     # wie results_scroll: Farbpaar statt "transparent"
            corner_radius=0
        )
        self.residuals_scroll.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.residuals_scroll.grid_columnconfigure(0, weight=1)

        # Container für Residuals-Sektionen
        self.residuals_content = ctk.CTkFrame(self.residuals_scroll, fg_color="transparent")
        self.residuals_content.grid(row=0, column=0, sticky="nsew")
        self.residuals_content.grid_columnconfigure(0, weight=1)

        # Placeholder Text (wird versteckt wenn Daten vorhanden)
        self.residuals_placeholder = ctk.CTkLabel(
            self.residuals_content,
            text="Run Solve to see residuals.\n\n"
                 "This tab will show:\n"
                 "• Constants\n"
                 "• Direct Evaluations\n"
                 "• Block decomposition with residuals",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["text_dim"],
            justify="center"
        )
        self.residuals_placeholder.grid(row=0, column=0, pady=50)

        # Sections storage
        self.residuals_sections = []

    def _create_collapsible_section(self, parent, title: str, count: int, row: int,
                                      header_color: Optional[str] = None) -> ctk.CTkFrame:
        """Erstellt eine aufklappbare Sektion für die Residuals."""
        # Main container
        section_frame = ctk.CTkFrame(parent, fg_color=COLORS["bg_frame"], corner_radius=6)
        section_frame.grid(row=row, column=0, sticky="ew", pady=3)
        section_frame.grid_columnconfigure(0, weight=1)

        # Header Frame (klickbar)
        header = ctk.CTkFrame(section_frame, fg_color="transparent", height=30)
        header.grid(row=0, column=0, sticky="ew", padx=5, pady=3)
        header.grid_columnconfigure(1, weight=1)

        # Expand/Collapse Button
        expand_var = tk.BooleanVar(value=True)
        expand_btn = ctk.CTkLabel(
            header, text="▼", width=20,
            font=ctk.CTkFont(size=10),
            text_color=header_color or COLORS["text_dim"]
        )
        expand_btn.grid(row=0, column=0, padx=(5, 0))

        # Title
        title_label = ctk.CTkLabel(
            header, text=f"{title} ({count})",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=header_color or COLORS["text"],
            anchor="w"
        )
        title_label.grid(row=0, column=1, sticky="w", padx=5)

        # Content Frame
        content_frame = ctk.CTkFrame(section_frame, fg_color="transparent")
        content_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 5))
        content_frame.grid_columnconfigure(0, weight=1)

        # Toggle function
        def toggle():
            if expand_var.get():
                content_frame.grid_remove()
                expand_btn.configure(text="▶")
                expand_var.set(False)
            else:
                content_frame.grid()
                expand_btn.configure(text="▼")
                expand_var.set(True)

        def expand():
            content_frame.grid()
            expand_btn.configure(text="▼")
            expand_var.set(True)

        # Bind click to toggle
        expand_btn.bind("<Button-1>", lambda e: toggle())
        title_label.bind("<Button-1>", lambda e: toggle())
        header.bind("<Button-1>", lambda e: toggle())

        content_frame.expand = expand  # z.B. für show_unit_warnings()
        content_frame.section_frame = section_frame
        return content_frame

    def _show_residuals_section(self, content):
        """Wechselt zum Residuals Tab und zeigt eine Sektion aufgeklappt."""
        if content is None:
            return
        self.tab_view.set("Residuals")
        content.expand()
        try:
            # Warnungen/Hinweise stehen oben im Residuals Tab
            self.update_idletasks()
            total = max(1, self.residuals_content.winfo_height())
            self.residuals_scroll._parent_canvas.yview_moveto(content.section_frame.winfo_y() / total)
        except Exception:
            pass

    def show_unit_warnings(self):
        """Wechselt zum Residuals Tab und zeigt die Einheiten-Warnungen (aufgeklappt)."""
        if self.unit_warning_label.cget("text"):
            self._show_residuals_section(self.unit_warnings_content)

    def show_hints(self):
        """Wechselt zum Residuals Tab und zeigt die Hinweise (aufgeklappt)."""
        if self.hints_label.cget("text"):
            self._show_residuals_section(self.hints_content)

    def _update_hints_label(self, analysis):
        """Hinweise-Label im Results Tab ("ⓘ HINWEISE (n)")."""
        hints = getattr(analysis, "hints", []) if analysis else []
        self.hints_label.configure(text=f"ⓘ HINWEISE ({len(hints)})" if hints else "")

    @staticmethod
    def _check_optimization(goals, variables, constants, sweep_vars) -> dict:
        """
        Prüft die variierten Größen der Optimierungsanweisungen und liefert
        {Name: Bereichsmitte} (Platzhalter für Struktur- und Einheitenprüfung).
        """
        optimized = {}
        for goal in goals:
            for name, lower, upper in zip(goal.names, goal.lower, goal.upper):
                shown = display_name(name)
                if name in constants:
                    raise ValueError(f"Zeile {goal.line}: {shown} hat im Blatt einen festen Wert - "
                                     f"für die Optimierung die Zuweisung entfernen")
                if name in sweep_vars:
                    raise ValueError(f"Zeile {goal.line}: {shown} ist eine Parameterstudie/Werteliste "
                                     f"und kann nicht zugleich optimiert werden")
                if name not in variables:
                    raise ValueError(f"Zeile {goal.line}: {shown} kommt in keiner Gleichung vor")
                optimized[name] = (lower + upper) / 2
        return optimized

    def _structure_message(self, equations, variables, constants, original_equations, source_text) -> str:
        """Strukturdiagnose (unter-/überbestimmte Teile + Namens-Hinweise) als Meldungstext."""
        if not DIAGNOSTICS_AVAILABLE or not equations:
            return ""
        try:
            report = analyze_structure(equations, variables)
            messages = describe_structure(report, original_equations, source_text, include_over=True)
            hints = name_hints(equations, variables, set(constants), original_equations, source_text)
        except Exception:
            return ""
        text = " ".join(messages)
        if hints:
            text += " Hinweis: " + " ".join(hints)
        return text.strip()

    def _relative_residual(self, parsed: str, residual: float) -> float:
        """
        Residuum relativ zur Größenordnung der Terme der Gleichung (wie im Solver). Absolut in
        SI hinge die Bewertung von der Einheit ab (1e-5 in Pa winzig, in m^3/s nicht).
        """
        values = getattr(self, '_residual_values', None)
        if parsed and values:
            try:
                from solver import _relative_residual, _get_eval_context
                return _relative_residual(parsed, values, _get_eval_context())
            except Exception:
                pass
        return abs(residual)

    @staticmethod
    def _residual_color(relative: float) -> str:
        if relative < 1e-8:
            return COLORS["success"]
        return COLORS["warning"] if relative < 1e-4 else COLORS["error"]

    def _add_equation_row(self, parent, equation: str, var: str, value: float, residual: float, row: int,
                          parsed: str = ''):
        """Fügt eine Zeile für eine Gleichung zu den Residuals hinzu."""
        row_frame = ctk.CTkFrame(parent, fg_color="transparent", height=22)
        row_frame.grid(row=row, column=0, sticky="ew", pady=1)
        row_frame.grid_columnconfigure(0, weight=1)

        # Farbe nach dem relativen Residuum
        res_color = self._residual_color(self._relative_residual(parsed, residual))

        # Equation (truncated if too long; _kw_lambda -> lambda)
        equation = readable(equation)
        eq_display = equation if len(equation) < 50 else equation[:47] + "..."
        eq_label = ctk.CTkLabel(
            row_frame, text=eq_display,
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text"],
            anchor="w"
        )
        eq_label.grid(row=0, column=0, sticky="w")

        # Residual
        res_text = f"Res: {residual:.2E}"
        res_label = ctk.CTkLabel(
            row_frame, text=res_text,
            font=ctk.CTkFont(size=10),
            text_color=res_color,
            anchor="e"
        )
        res_label.grid(row=0, column=1, sticky="e", padx=5)

    @staticmethod
    def _unit_warning_texts(warning):
        """
        Texte einer Einheiten-Warnung für Anzeige und PDF: (Kopfzeile, Art, Faktor,
        [(Gleichung, Einheiten)], Hinweis). Art und Faktor sind leer, wenn sie nichts aussagen.
        """
        name = warning.variable.lstrip("⚠ ").strip()
        is_variable = bool(re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', name))
        kind = "Dimensionsfehler" if is_variable and "Dimensionsfehler" in warning.explanation else ""
        # Umrechnungsfaktor nur, wenn er etwas aussagt (z.B. 100 für bar·m³ vs kJ)
        factor = f"Faktor {warning.conversion_factor:g}×" if warning.conversion_factor not in (0, 1) else ""
        equations = [(readable(eq), unmangle(unit) if unit else "(dimensionslos)")
                     for eq, unit in warning.units.items()]
        if kind:
            hint = f"⚠ Einheit von {display_name(name)} oder die Gleichung prüfen!"
        else:
            hint = "⚠ Prüfen Sie die Einheiten in Ihren Gleichungen!"
        return (f"Variable: {display_name(name)}" if is_variable else name), kind, factor, equations, hint

    def _add_unit_warning_row(self, parent, warning, row: int):
        """Fügt eine Zeile für eine Einheiten-Warnung hinzu."""
        head, kind, factor, equations, hint = self._unit_warning_texts(warning)

        # Main container für diese Warnung
        warning_frame = ctk.CTkFrame(parent, fg_color=COLORS["bg_dark"], corner_radius=4)
        warning_frame.grid(row=row, column=0, sticky="ew", pady=3)
        warning_frame.grid_columnconfigure(0, weight=1)

        # Kopfzeile: betroffene Variable (bzw. Art der Warnung) + Art
        var_frame = ctk.CTkFrame(warning_frame, fg_color="transparent")
        var_frame.pack(fill="x", padx=8, pady=(5, 2))

        ctk.CTkLabel(
            var_frame, text=head,
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=COLORS["warning"],
            anchor="w"
        ).pack(side="left")
        if kind:
            ctk.CTkLabel(
                var_frame, text=kind,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COLORS["error"],
                anchor="e"
            ).pack(side="right")

        if factor:
            ctk.CTkLabel(
                var_frame, text=factor,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color=COLORS["error"],
                anchor="e"
            ).pack(side="right", padx=(0, 10))

        # Gleichungen mit Einheiten-Info (je Gleichung zwei Zeilen, umbrechend)
        for equation, units in equations:
            ctk.CTkLabel(
                warning_frame, text=f"• {equation}",
                font=ctk.CTkFont(size=11),
                text_color=COLORS["text"],
                anchor="w", justify="left", wraplength=520
            ).pack(fill="x", padx=15, pady=(1, 0))
            ctk.CTkLabel(
                warning_frame, text=f"   {units}",
                font=ctk.CTkFont(size=11),
                text_color=COLORS["accent"],
                anchor="w", justify="left", wraplength=520
            ).pack(fill="x", padx=15, pady=(0, 1))

        # Hinweis
        ctk.CTkLabel(
            warning_frame, text=hint,
            font=ctk.CTkFont(size=10),
            text_color=COLORS["warning"],
            anchor="w"
        ).pack(fill="x", padx=8, pady=(3, 5))

    def _update_residuals_tab(self, analysis: SolveAnalysis):
        """Aktualisiert den Residuals Tab mit den Lösungsdaten."""
        # Placeholder verstecken
        self.residuals_placeholder.grid_remove()

        # Alte Sektionen löschen
        for section in self.residuals_sections:
            section.destroy()
        self.residuals_sections = []

        # Residuals direkt anzeigen
        current_row = 0

        # === Unit Warnings Section ===
        self.unit_warnings_content = None
        if analysis.unit_warnings:
            content = self._create_collapsible_section(
                self.residuals_content, "⚠ UNIT WARNINGS", len(analysis.unit_warnings), current_row,
                header_color=COLORS["warning"]
            )
            self.unit_warnings_content = content
            self.residuals_sections.append(content.master)

            for i, warning in enumerate(analysis.unit_warnings):
                self._add_unit_warning_row(content, warning, i)

            current_row += 1

        # === Hinweise Section (generische Diagnose, z.B. mögliche Tippfehler) ===
        self.hints_content = None
        if getattr(analysis, "hints", None):
            content = self._create_collapsible_section(
                self.residuals_content, "ⓘ HINWEISE", len(analysis.hints), current_row,
                header_color=COLORS["info"]
            )
            self.hints_content = content
            self.residuals_sections.append(content.master)
            for i, hint in enumerate(analysis.hints):
                ctk.CTkLabel(
                    content, text=f"• {readable(hint)}",
                    font=ctk.CTkFont(size=11),
                    text_color=COLORS["text"],
                    anchor="w", justify="left", wraplength=560
                ).grid(row=i, column=0, sticky="ew", pady=2)
            current_row += 1

        # === Constants Section ===
        if analysis.constants:
            content = self._create_collapsible_section(
                self.residuals_content, "Constants", len(analysis.constants), current_row
            )
            self.residuals_sections.append(content.master)

            for i, eq_info in enumerate(analysis.constants):
                self._add_equation_row(
                    content, eq_info.original, eq_info.variable,
                    eq_info.value, eq_info.residual, i, eq_info.parsed
                )
            current_row += 1

        # === Direct Evaluations Section ===
        if analysis.direct_evals:
            content = self._create_collapsible_section(
                self.residuals_content, "Direct Evaluations", len(analysis.direct_evals), current_row
            )
            self.residuals_sections.append(content.master)

            for i, eq_info in enumerate(analysis.direct_evals):
                self._add_equation_row(
                    content, eq_info.original, eq_info.variable,
                    eq_info.value, eq_info.residual, i, eq_info.parsed
                )
            current_row += 1

        # === Single Unknowns Section ===
        if analysis.single_unknowns:
            content = self._create_collapsible_section(
                self.residuals_content, "Single Unknown (Iterative)", len(analysis.single_unknowns), current_row
            )
            self.residuals_sections.append(content.master)

            for i, eq_info in enumerate(analysis.single_unknowns):
                self._add_equation_row(
                    content, eq_info.original, eq_info.variable,
                    eq_info.value, eq_info.residual, i, eq_info.parsed
                )
            current_row += 1

        # === Blocks Section ===
        for block in analysis.blocks:
            title = f"Block {block.block_number}"
            content = self._create_collapsible_section(
                self.residuals_content, title, len(block.equations), current_row
            )
            self.residuals_sections.append(content.master)

            # Block header mit Max-Residuum
            max_res_frame = ctk.CTkFrame(content, fg_color="transparent")
            max_res_frame.grid(row=0, column=0, sticky="ew", pady=(0, 3))

            vars_text = ", ".join(display_name(v) for v in block.variables)
            if len(vars_text) > 40:
                vars_text = vars_text[:37] + "..."

            ctk.CTkLabel(
                max_res_frame, text=f"Variables: {vars_text}",
                font=ctk.CTkFont(size=10),
                text_color=COLORS["text_dim"]
            ).pack(side="left")

            max_res_color = self._residual_color(max(
                (self._relative_residual(parsed, res)
                 for parsed, res in zip(block.parsed_equations, block.residuals)), default=0.0))
            ctk.CTkLabel(
                max_res_frame, text=f"Max Res: {block.max_residual:.2E}",
                font=ctk.CTkFont(size=10, weight="bold"),
                text_color=max_res_color
            ).pack(side="right")

            # Gleichungen im Block
            for i, (eq, parsed, res) in enumerate(zip(block.equations, block.parsed_equations, block.residuals)):
                self._add_equation_row(content, eq, "", 0, res, i + 1, parsed)

            current_row += 1

        # Falls keine Daten vorhanden
        if current_row == 0:
            self.residuals_placeholder.grid()

    def _create_statusbar(self):
        """Erstellt die Statusbar am unteren Rand."""
        statusbar = ctk.CTkFrame(self, fg_color=COLORS["bg_frame"], corner_radius=0, height=30)
        statusbar.grid(row=2, column=0, sticky="ew")

        # Linke Seite: Dateiname
        self.file_label = ctk.CTkLabel(
            statusbar,
            text="Unsaved",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_dim"]
        )
        self.file_label.pack(side="left", padx=15, pady=5)

        # Rechte Seite: Versionsinfo
        version_text = f"Python {sys.version_info.major}.{sys.version_info.minor}"
        if COOLPROP_VERSION:
            version_text = f"CoolProp v{COOLPROP_VERSION}  •  {version_text}"
        version_text = f"Version {__version__}  •  {version_text}"

        version_label = ctk.CTkLabel(
            statusbar,
            text=version_text,
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text_dim"]
        )
        version_label.pack(side="right", padx=15, pady=5)

        # Mitte: Status
        self.status_label = ctk.CTkLabel(
            statusbar,
            text="Ready",
            font=ctk.CTkFont(size=11),
            text_color=COLORS["text"]
        )
        self.status_label.pack(pady=5)

    def _create_menu(self):
        """Erstellt die Menüleiste."""
        menubar = tk.Menu(self)
        self.configure(menu=menubar)

        # File Menü
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New", command=self.new_file, accelerator="Ctrl+N")
        file_menu.add_command(label="Open...", command=self.open_file, accelerator="Ctrl+O")
        file_menu.add_command(label="Save", command=self.save_file, accelerator="Ctrl+S")
        file_menu.add_command(label="Save As...", command=self.save_file_as)
        file_menu.add_separator()
        export_menu = tk.Menu(file_menu, tearoff=0)
        export_menu.add_command(label="Equations and Solution...", command=self.export_pdf, accelerator="Ctrl+P")
        export_menu.add_command(label="Equations...", command=lambda: self.export_pdf(solution=False))
        export_menu.add_command(label="Solution...", command=lambda: self.export_pdf(equations=False))
        export_menu.add_separator()
        export_menu.add_checkbutton(label="Line Numbers", variable=self.pdf_line_numbers)
        file_menu.add_cascade(label="Export PDF", menu=export_menu)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)

        # Edit Menü
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Edit", menu=edit_menu)
        edit_menu.add_command(label="Clear All", command=self.clear_all)
        edit_menu.add_command(label="Insert Example", command=self._insert_example)
        edit_menu.add_cascade(label="Insert Constant", menu=self._constants_menu(edit_menu))
        edit_menu.add_cascade(label="Insert Function", menu=self._functions_menu(edit_menu))

        # View Menü
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="View", menu=view_menu)
        view_menu.add_command(label="Increase Font Size", command=self.increase_font_size, accelerator="Ctrl++")
        view_menu.add_command(label="Decrease Font Size", command=self.decrease_font_size, accelerator="Ctrl+-")
        view_menu.add_separator()
        view_menu.add_checkbutton(label="Line Numbers", variable=self.line_numbers_var, accelerator="F7",
                                  command=lambda: self.toggle_line_numbers(self.line_numbers_var.get()))
        view_menu.add_checkbutton(label="Light Mode (Projector)", variable=self.light_mode_var, accelerator="F6",
                                  command=lambda: self.toggle_theme(self.light_mode_var.get()))

        # Solve Menü
        solve_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Solve", menu=solve_menu)
        solve_menu.add_command(label="Solve", command=self.solve, accelerator="F5")
        solve_menu.add_separator()
        solve_menu.add_command(label="Initial Values...", command=self.show_initial_values_dialog)

        # Plot Menü
        if MATPLOTLIB_AVAILABLE:
            plot_menu = tk.Menu(menubar, tearoff=0)
            menubar.add_cascade(label="Plot", menu=plot_menu)
            plot_menu.add_command(label="New Plot Window...", command=self.show_plot_dialog)
            plot_menu.add_command(label="Quick Plot X-Y...", command=self.show_quick_plot_dialog)

        # Help Menü
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="Function Reference", command=self.show_function_help)
        if THERMO_AVAILABLE:
            help_menu.add_command(label="Fluid List (CoolProp, IG:)", command=self.show_fluid_help)

    def _setup_bindings(self):
        """Richtet Keyboard-Shortcuts ein."""
        shortcuts = {
            "<Control-n>": self.new_file,
            "<Control-o>": self.open_file,
            "<Control-s>": self.save_file,
            "<Control-p>": self.export_pdf,
            "<F5>": self.solve,
            "<F6>": self.toggle_theme,
            "<F7>": self.toggle_line_numbers,
            "<Control-plus>": self.increase_font_size,
            "<Control-minus>": self.decrease_font_size,
            "<Control-equal>": self.increase_font_size,
        }

        def make_handler(func):
            def handler(event=None):
                func()
                # "break" verhindert, dass weitere Bindings (Text-Klasse,
                # Toplevel) dasselbe Event noch einmal verarbeiten
                return "break"
            return handler

        for sequence, func in shortcuts.items():
            handler = make_handler(func)
            # Fenster-weit (Fokus außerhalb des Editors)
            self.bind(sequence, handler)
            # Direkt am Editor: Instanz-Bindings laufen VOR den Tk-Text-
            # Klassenbindings. Ohne "break" hier würde z.B. <Control-o> der
            # Text-Klasse (Emacs "open line") einen Zeilenumbruch an der
            # Cursorposition einfügen und so eine Gleichung zerteilen.
            self.equations_text.bind(sequence, handler)

        # Kopieren/Ausschneiden: zusätzlich fest an die System-Zwischenablage
        # übergeben (siehe export_to_system_clipboard). Instanz-Binding läuft VOR
        # der Text-Klassenbindung, daher erst nach deren Kopieren exportieren.
        for sequence in ("<<Copy>>", "<<Cut>>"):
            self.equations_text._textbox.bind(
                sequence, lambda event: self.after_idle(self._export_clipboard), add="+")

        self._setup_undo_bindings()

    # Undo/Redo: die klassischen Tasten legt Tk selbst je Fenstersystem in den virtuellen
    # Ereignissen <<Undo>>/<<Redo>> fest (Windows: Strg+Z / Strg+Y, macOS: Cmd+Z / Cmd+Umschalt+Z,
    # X11: Strg+Z / Strg+Umschalt+Z, jeweils auch mit Feststelltaste). Hier nur die Tasten, die
    # zusätzlich gelten sollen. "Command" (= Mod1) ist NUR unter macOS eine Taste: unter Windows
    # ist Mod1 der Zustand von NumLock, unter X11 meist Alt. Eine Bindung <Command-z> machte unter
    # Windows bei eingeschaltetem NumLock aus jedem kleinen z ein Rückgängig und aus jedem y ein
    # Wiederherstellen - die Buchstaben ließen sich nicht tippen.
    _EXTRA_UNDO_KEYS = {
        "aqua": {"<<Undo>>": ("<Control-Key-z>", "<Control-Lock-Key-Z>"),
                 "<<Redo>>": ("<Command-Key-y>", "<Command-Lock-Key-Y>",
                              "<Control-Key-y>", "<Control-Lock-Key-Y>")},
        "win32": {"<<Redo>>": ("<Control-Shift-Key-Z>", "<Control-Shift-Lock-Key-z>")},
        "x11": {"<<Redo>>": ("<Control-Key-y>", "<Control-Lock-Key-Y>")},
    }

    def _setup_undo_bindings(self, windowing_system: Optional[str] = None):
        """Undo/Redo am Editor über die virtuellen Ereignisse von Tk (siehe _EXTRA_UNDO_KEYS)."""
        textbox = self.equations_text._textbox
        system = windowing_system or self.tk.call("tk", "windowingsystem")
        for virtual, sequences in self._EXTRA_UNDO_KEYS.get(system, {}).items():
            textbox.event_add(virtual, *sequences)
        textbox.bind("<<Undo>>", self._undo)
        textbox.bind("<<Redo>>", self._redo)

    def _export_clipboard(self):
        """Aktuellen Tk-Zwischenablageinhalt an das Betriebssystem übergeben."""
        try:
            text = self.clipboard_get()
        except tk.TclError:
            return
        export_to_system_clipboard(text)

    # === Schriftgröße ===

    def set_font_size(self, size: int):
        """Setzt die Schriftgröße."""
        self.font_size = max(FONT_SIZE_MIN, min(FONT_SIZE_MAX, int(size)))
        self.equations_text.configure(font=ctk.CTkFont(family="Courier", size=self.font_size))
        self.status_label.configure(text=f"Font size: {self.font_size}pt")

    def increase_font_size(self):
        self.set_font_size(self.font_size + 2)

    def decrease_font_size(self):
        self.set_font_size(self.font_size - 2)

    # === Undo/Redo ===

    def _undo(self, event=None):
        """Undo the last edit."""
        try:
            self.equations_text._textbox.edit_undo()
        except Exception:
            pass  # Nothing to undo
        return "break"

    def _redo(self, event=None):
        """Redo the last undone edit."""
        try:
            self.equations_text._textbox.edit_redo()
        except Exception:
            pass  # Nothing to redo
        return "break"

    # === Datei-Operationen ===

    def _reset_document_state(self):
        """Setzt alle dokumentbezogenen Zustände zurück (New/Open).

        Ohne Reset würden Undo-Stack, manuelle Startwerte und die letzte
        Lösung des VORHERIGEN Dokuments ins neue Dokument übernommen
        (z.B. Ctrl+Z nach Open -> alter Inhalt -> Ctrl+S überschreibt Datei).
        """
        self.equations_text._textbox.edit_reset()
        self.equations_text._textbox.edit_modified(False)
        self.manual_initial_values = {}
        self.known_variables = set()
        self.inferred_units = {}
        self.last_solution = None
        self.last_sweep_vars = {}
        self.last_analysis = None

    def _has_unsaved_changes(self) -> bool:
        """Steht im Editor Text, der seit dem Speichern, Öffnen bzw. Einfügen des Beispiels geändert wurde?"""
        return (bool(self.equations_text._textbox.edit_modified())
                and bool(self.equations_text.get("1.0", "end-1c").strip()))

    def _confirm_discard(self, action: str) -> bool:
        """
        Rückfrage, bevor das Blatt ersetzt wird (Examples, New, Open) bzw. das Programm schließt:
        nur wenn der Editor nicht gespeicherte Gleichungen enthält. Ja speichert (Save bzw. Save As),
        Nein verwirft, Abbrechen lässt alles, wie es ist. Liefert True, wenn es weitergehen darf -
        nach "Ja" nur, wenn wirklich gespeichert wurde (Dateidialog abgebrochen, Schreibfehler: nein).
        """
        if not self._has_unsaved_changes():
            return True
        question = ("Save the current sheet before closing?" if action == "close"
                    else "Save the current sheet first?")
        answer = messagebox.askyesnocancel(UNSAVED_TITLE, f"{UNSAVED_QUESTIONS[action]}\n\n{question}")
        if answer is None:
            return False
        if answer:
            self.save_file()
            return not self._has_unsaved_changes()
        return True

    def _on_close(self):
        """Fenster schließen bzw. File > Exit - bei ungespeicherten Änderungen mit Rückfrage."""
        if self._confirm_discard("close"):
            self.destroy()

    def new_file(self):
        """Erstellt eine neue leere Datei."""
        if self._solving or not self._confirm_discard("new"):
            return
        self.equations_text.delete("1.0", "end")
        self.clear_results()
        self._reset_document_state()
        self.current_file = None
        self._update_file_label()
        self.status_label.configure(text="New file")

    @staticmethod
    def _read_text_file(filepath: str) -> str:
        """Liest eine Textdatei: UTF-8 (mit/ohne BOM), Fallback Latin-1."""
        try:
            with open(filepath, 'r', encoding='utf-8-sig') as f:
                return f.read()
        except UnicodeDecodeError:
            # Ältere Dateien (z.B. Windows-Editor) mit '°' als Byte 0xB0
            with open(filepath, 'r', encoding='latin-1') as f:
                return f.read()

    def open_file(self):
        """Öffnet eine Datei."""
        if self._solving or not self._confirm_discard("open"):
            return
        filetypes = [("HES Files", "*.hes"), ("Text Files", "*.txt"), ("All Files", "*.*")]
        filepath = _suppress_macos_warning(lambda: filedialog.askopenfilename(
            title="Open File", filetypes=filetypes, defaultextension=".hes"
        ))
        if filepath:
            try:
                content = self._read_text_file(filepath)
            except Exception as e:
                messagebox.showerror("Error", f"Could not open file:\n{e}")
                return
            self.equations_text.delete("1.0", "end")
            self.equations_text.insert("1.0", content)
            self.clear_results()
            self._reset_document_state()
            self.current_file = filepath
            self._update_file_label()
            self.status_label.configure(text=f"Opened: {os.path.basename(filepath)}")

    def save_file(self):
        """Speichert die aktuelle Datei."""
        if self.current_file:
            self._save_to_file(self.current_file)
        else:
            self.save_file_as()

    def save_file_as(self):
        """Speichert die Datei unter neuem Namen."""
        filetypes = [("HES Files", "*.hes"), ("Text Files", "*.txt"), ("All Files", "*.*")]
        filepath = _suppress_macos_warning(lambda: filedialog.asksaveasfilename(
            title="Save File", filetypes=filetypes, defaultextension=".hes"
        ))
        # Nur bei erfolgreichem Speichern den neuen Pfad übernehmen -
        # sonst zeigt die Statusleiste "✓ Saved" für eine nie geschriebene Datei
        if filepath and self._save_to_file(filepath):
            self.current_file = filepath
            self._update_file_label()

    def _save_to_file(self, filepath: str) -> bool:
        """Speichert den Inhalt in eine Datei. Liefert True bei Erfolg."""
        try:
            content = self.equations_text.get("1.0", "end-1c")
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            self.equations_text._textbox.edit_modified(False)    # gespeichert: nichts geht verloren
            self.status_label.configure(text=f"Saved: {os.path.basename(filepath)}")
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Could not save file:\n{e}")
            self.status_label.configure(text="Save failed")
            return False

    def _update_file_label(self):
        """Aktualisiert das Datei-Label in der Statusbar."""
        if self.current_file:
            self.file_label.configure(text=f"✓ Saved: {os.path.basename(self.current_file)}")
        else:
            self.file_label.configure(text="Unsaved")

    # === PDF-Export ===

    def _solution_outdated(self, text: str) -> bool:
        """Gehört die angezeigte Lösung nicht zu diesem Text (geändert oder noch nicht gelöst)?"""
        return self._solved_text is None or self._solved_text.rstrip() != text.rstrip()

    def export_pdf(self, equations: bool = True, solution: bool = True) -> bool:
        """
        File > Export PDF: schreibt die Gleichungen (Kommentare blau; mit Zeilennummern, wenn
        File > Export PDF > Line Numbers angehakt ist) und/oder die Lösung als PDF.

        Gehört die angezeigte Lösung nicht zum Text im Editor, wird gefragt, ob vorher gelöst
        werden soll: ein Bericht aus neuen Gleichungen und alten Ergebnissen ließe sich nicht
        nachvollziehen. Ohne neue Lösung steht der Unterschied im PDF.
        Liefert True, wenn die Datei geschrieben wurde.
        """
        if self._solving:
            return False
        if not PDF_AVAILABLE:
            messagebox.showerror("Export PDF", "Der PDF-Export benötigt das Paket matplotlib "
                                               "(Installation erneut ausführen, siehe INSTALLATION.md).")
            return False
        text = self.equations_text.get("1.0", "end-1c")
        if not text.strip():
            messagebox.showinfo("Export PDF", "Das Blatt ist leer - es gibt nichts zu exportieren.")
            return False
        if solution and self._solution_outdated(text):
            reason = ("Das Blatt ist noch nicht gelöst." if self._solved_text is None
                      else "Die Gleichungen wurden seit der letzten Lösung geändert.")
            answer = messagebox.askyesnocancel(
                "Export PDF",
                f"{reason}\n\nVor dem Export lösen?\n\n"
                "Ja: lösen und mit den neuen Ergebnissen exportieren\n"
                "Nein: ohne neue Lösung exportieren (im PDF vermerkt)")
            if answer is None:
                return False
            if answer:
                self.solve()

        if self.current_file:
            folder, name = os.path.split(self.current_file)
            initial = {"initialdir": folder, "initialfile": os.path.splitext(name)[0] + ".pdf"}
        else:
            initial = {"initialfile": "equations.pdf"}
        filepath = _suppress_macos_warning(lambda: filedialog.asksaveasfilename(
            title="Export PDF", filetypes=[("PDF Files", "*.pdf")], defaultextension=".pdf", **initial))
        if not filepath:
            return False

        created = datetime.now()
        title = os.path.basename(self.current_file) if self.current_file else "Untitled"
        try:
            blocks = self._report_blocks(text, equations, solution, created)
            pages = pdf_export.write_pdf(filepath, blocks, title=title,
                                         program=f"HVAC Equation Solver {__version__}", created=created)
        except Exception as e:
            messagebox.showerror("Export PDF", f"Das PDF konnte nicht geschrieben werden:\n{e}\n\n"
                                               "Ist die Datei in einem anderen Programm geöffnet?")
            self.status_label.configure(text="PDF export failed")
            return False
        self.status_label.configure(
            text=f"Exported: {os.path.basename(filepath)} ({pages} page{'' if pages == 1 else 's'})")
        return True

    def _report_blocks(self, text: str, equations: bool, solution: bool, created: datetime) -> list:
        """Bausteine des PDF-Berichts (siehe pdf_export): Kopf, Gleichungen, Lösung."""
        title = os.path.basename(self.current_file) if self.current_file else "Untitled"
        program = f"HVAC Equation Solver {__version__}"
        if COOLPROP_VERSION:
            program += f", CoolProp {COOLPROP_VERSION}"      # die Stoffwerte hängen von der Version ab
        lines = ([self.current_file] if self.current_file else []) + [f"Exported {created:%Y-%m-%d %H:%M} · {program}"]
        blocks = [pdf_export.Title(title, lines)]
        if equations:
            # Kommentare in blauer Schrift wie im Editor; Zeilennummern nach File > Export PDF > Line Numbers
            blocks += [pdf_export.Heading("Equations"),
                       pdf_export.Code(text, line_numbers=bool(self.pdf_line_numbers.get()),
                                       comments=comment_mask(text))]
        if solution:
            blocks += self._solution_blocks(text)
        return blocks

    def _solution_blocks(self, text: str) -> list:
        """
        Die Lösung, wie das Fenster sie zeigt, als Bausteine: Status und Meldung, Ergebnisse
        (alphabetisch, in den angezeigten Einheiten - auch nach einer Auswahl in der Liste),
        alle Punkte einer Parameterstudie, Einheiten-Warnungen, Hinweise und Residuen.
        """
        Paragraph, Table, Heading = pdf_export.Paragraph, pdf_export.Table, pdf_export.Heading
        blocks = [Heading("Solution")]
        if self._solved_text is None:
            return blocks + [Paragraph("Nicht gelöst - das Blatt wurde vor dem Export nicht gelöst (Solve, F5).",
                                       color="dim")]
        if self._solution_outdated(text):
            blocks.append(Paragraph("Achtung: Die Gleichungen wurden nach dieser Lösung geändert - die Ergebnisse "
                                    "gehören zu einem früheren Stand des Blatts.", color="warning", bold=True))

        # Status, Zählung und Meldung wie im Karteireiter Results
        status = self.result_status_label.cget("text")
        if status:
            color = "success" if "FOUND" in status else ("warning" if "PARTIAL" in status else "error")
            blocks.append(Paragraph(status, color=color, bold=True))
        solution, solve_msg = (self._last_results_args or ({}, ""))[:2]
        info = self.info_label.cget("text").replace(PLOT_HINT, "")
        if self._full_message and info.endswith("...") and self._full_message.startswith(info[:-3]):
            info = self._full_message                       # die Info-Zeile kürzt lange Meldungen
        info = re.sub(r" {3,}", "   ", info).strip()
        stats = readable(solve_msg or "").strip()
        if stats and stats != info and stats != "Partial solution":
            blocks.append(Paragraph(stats, color="dim"))
        if self._solved_settings:
            # mit anderer Genauigkeit bzw. anderem Zeitlimit gelöst: gehört zur Nachvollziehbarkeit
            blocks.append(Paragraph(self._solved_settings, color="dim"))
        if info:
            is_error = tuple(self.info_label.cget("text_color")) == tuple(COLORS["error"])
            blocks.append(Paragraph(info, color="error" if is_error else "text"))

        # Ergebnisse: Einzelwerte als Liste, Größen einer Parameterstudie als Tabelle über alle Punkte
        names = sorted(solution, key=name_sort_key)
        scalars = []
        for var in (name for name in names if not isinstance(solution[name], np.ndarray)
                    and indexed_name(name) is None):
            value, unit = self._display_values(var, solution[var])
            label, dropdown = self.value_labels.get(var), self.unit_dropdowns.get(var)
            scalars.append([display_name(var),
                            label.cget("text") if label is not None else self._value_text(value),
                            dropdown.get() if dropdown is not None else unit])
        if scalars:
            blocks += [Heading(f"Results ({len(scalars)})", 2),
                       Table(["Variable", "Value", "Unit"], scalars, align="lrl")]
        if self._array_fields and self.array_table is not None:
            # Größen mit Index wie im Reiter Arrays: Zeilen = Index, Spalten = Größen, Einheit im Kopf
            shown = self.array_table.columns
            blocks += [Heading(f"Arrays ({len(shown)})", 2),
                       Table(["#"] + [column.name for column in shown],
                             [[str(index)] + [column.cells.get(index, "") for column in shown]
                              for index in self.array_table.indices],
                             units=[""] + [column.unit for column in shown], align="r" * (len(shown) + 1),
                             key_columns=1)]
        arrays = [name for name in names if isinstance(solution[name], np.ndarray)]
        if arrays:
            sweeps = [name for name in (self.last_sweep_vars or {}) if name in arrays]    # Reihenfolge im Blatt
            points = max(len(solution[name]) for name in arrays)
            columns, units, data = ["#"], [""], []
            for var in sweeps + [name for name in arrays if name not in sweeps]:
                values, unit = self._display_values(var, solution[var])
                columns.append(display_name(var))
                units.append(unit or ("-" if var in getattr(self, '_dimensionless_results', ()) else ""))
                data.append([self._value_text(float(v)) if np.isfinite(v) else "–" for v in np.ravel(values)])
            rows = [[str(index + 1)] + [column[index] if index < len(column) else "" for column in data]
                    for index in range(points)]
            blocks += [Heading(f"Parametric Study ({points} points)", 2),
                       Table(columns, rows, units=units, align="r" * len(columns),
                             key_columns=1 + min(len(sweeps), 2))]

        analysis = self.last_analysis
        warnings = list(getattr(analysis, "unit_warnings", None) or [])
        if warnings:
            blocks.append(Heading(f"⚠ Unit Warnings ({len(warnings)})", 2))
            for warning in warnings:
                head, kind, factor, equations, hint = self._unit_warning_texts(warning)
                blocks.append(Paragraph(" - ".join(part for part in (head, kind, factor) if part),
                                        color="warning", bold=True))
                for equation, equation_units in equations:
                    blocks.append(Paragraph(equation, bullet="•", indent=10))
                    blocks.append(Paragraph(equation_units, color="dim", indent=20))
                blocks += [Paragraph(hint, color="warning", indent=10), pdf_export.Space(4)]
        hints = [readable(hint) for hint in (getattr(analysis, "hints", None) or [])]
        if hints:
            blocks.append(Heading(f"Hinweise ({len(hints)})", 2))
            blocks += [Paragraph(hint, bullet="•") for hint in hints]

        # Residuen wie im Karteireiter Residuals (ohne die Vorgaben: ihr Residuum ist null)
        if analysis is not None:
            rows = [[readable(item.original), "direct", f"{item.residual:.2E}"] for item in analysis.direct_evals]
            rows += [[readable(item.original), "iterative", f"{item.residual:.2E}"]
                     for item in analysis.single_unknowns]
            for block in analysis.blocks:
                rows += [[readable(equation), f"block {block.block_number}", f"{residual:.2E}"]
                         for equation, residual in zip(block.equations, block.residuals)]
            if rows:
                blocks += [Heading(f"Residuals ({len(rows)})", 2),
                           Paragraph("Linke minus rechte Seite jeder Gleichung mit den Werten der Lösung, in "
                                     "SI-Einheiten. Solved: direkt ausgewertet (direct), eine Unbekannte iterativ "
                                     "bestimmt (iterative) oder gemeinsam in einem Block gelöst (block n).",
                                     color="dim"),
                           Table(["Equation", "Solved", "Residual"], rows, align="llr", wrap_column=0)]
                blocks += [Paragraph(f"Block {block.block_number}: " + ", ".join(
                               display_name(name) for name in sorted(block.variables, key=name_sort_key)), color="dim")
                           for block in analysis.blocks]
        return blocks

    # === Lösen ===

    def solve(self):
        """Löst das Gleichungssystem (mit Schutz gegen Re-Entrancy).

        _solve_impl() ruft self.update() auf (Statusanzeige, Fortschritt bei
        Parameterstudien). Dabei verarbeitete Events (F5, Solve-Button) würden
        sonst einen zweiten, verschachtelten Lauf starten -> doppelte Zeilen
        bzw. vermischte Ergebnisse. Solche Aufrufe werden ignoriert.
        """
        if self._solving:
            return
        self._solving = True
        try:
            self.solve_btn.configure(state="disabled")
        except tk.TclError:
            pass
        try:
            self._solve_impl()
        finally:
            self._solving = False
            try:
                self.solve_btn.configure(state="normal")
            except tk.TclError:
                pass  # Fenster wurde während des Lösens geschlossen

    def _solve_impl(self):
        """Löst das Gleichungssystem."""
        self.clear_results()
        self.status_label.configure(text="Solving...")
        self.update()

        equations_text = self.equations_text.get("1.0", "end-1c")
        self._solved_text = equations_text      # der PDF-Export prüft, ob die Lösung zum Text gehört
        self._solved_settings = solver_settings_text()

        # Alte Lösung verwerfen, BEVOR geparst wird - sonst bliebe sie bei einem
        # Parse-Fehler (z.B. unbekannte Einheit) stehen und Plot zeigte alte Daten
        # (ebenso Warnungen, Hinweise und Residuen des vorigen Laufs im PDF)
        self.last_solution = None
        self.last_analysis = None
        self._kelvin_display = set()     # Anzeige-Festlegungen des vorigen Laufs gelten nicht
        self._dimensionless_results = set()

        try:
            # Bezugszustände der Fluide (REFERENCE R717 IIR) gelten für diesen Lauf
            if THERMO_AVAILABLE:
                set_reference_states({})
                set_reference_states(parse_reference_states(equations_text))
            # Parse Gleichungen mit Einheiten
            equations, variables, initial_values, sweep_vars, original_equations, unit_values = parse_equations(equations_text, parse_units=True)
            # Verwendet das Blatt Einheiten? (vor der Anzeige - die trägt berechnete Größen mit
            # Einheit in unit_values ein)
            sheet_has_units = self._sheet_has_units(unit_values)

            # Startwerte stehen im Blatt (Block {$Startwerte ... $}, von
            # Solve > Initial Values geschrieben) - der Text ist die einzige Quelle
            self.manual_initial_values = parse_start_values(equations_text)

            # Optimierung: die variierten Größen sind keine Unbekannten
            goals = parse_optimization(equations_text)
            if goals and not OPTIMIZER_AVAILABLE:
                raise RuntimeError("Optimierung nicht verfügbar (optimizer.py fehlt)")
            optimized = self._check_optimization(goals, variables, initial_values, sweep_vars)
            for goal in goals:
                unit_values.update(goal.unit_values)   # Anzeige in der Einheit der Grenzen

            # Winkelgrößen (Einheit mit Winkel, auch berechnet): Anzeige in rad/deg statt "-"
            declared_angles = declared_angle_exponents(equations_text, initial_values, sweep_vars, unit_values)
            self._angle_quantities = set()
            if CONSTRAINT_PROPAGATION_AVAILABLE and any(declared_angles.values()):
                self._angle_quantities = {name for name, exponent in
                                          angle_exponents(equations, declared_angles).items() if exponent == 1}

            self.known_variables = variables.copy()
            self.current_unit_values = unit_values
            self.known_variables.update(sweep_vars.keys())
            variables = variables - set(optimized)

            self.last_solution = None
            self.last_sweep_vars = sweep_vars
            self.last_analysis = None  # Residuals-Daten

            # Validiere System (mit Konstanten für Constraint-Zählung; variierte
            # Größen zählen wie gegebene Werte)
            valid, msg = validate_system(equations, variables, {**initial_values, **optimized})

            n_equations = len(equations)
            n_variables = len(variables)

            # Spezialfall: Keine Gleichungen, nur Konstanten und/oder Sweep-Variablen
            # (beide zusammen anzeigen - der Sweep darf nicht verloren gehen)
            if not valid and n_equations == 0 and (initial_values or sweep_vars):
                length_error = solver_module.sweep_length_error(sweep_vars)
                if length_error:
                    raise ValueError(length_error)
                result = dict(initial_values)
                result.update(sweep_vars)
                # ohne Gleichungen ist der Charakter einer in K eingegebenen Temperatur offen:
                # wie eingegeben in K (wie in Blättern mit Gleichungen)
                self._kelvin_display = set(self._temperature_inputs(unit_values)[0])
                if sweep_vars:
                    n_points = len(next(iter(sweep_vars.values())))
                    self._show_results(result, f"Parametric: {n_points} points", 0, 0, "OK")
                    self.status_label.configure(text=f"Parametric study: {n_points} points")
                else:
                    self._show_results(result, "Constants only", 0, 0, "OK")
                    self.status_label.configure(text="Constants calculated")
                self.last_solution = result
                return

            if not valid:
                self._show_error(self._structure_message(
                    equations, variables, {**initial_values, **optimized}, original_equations,
                    equations_text) or msg)
                self.status_label.configure(text="Error: System not solvable")
                return

            constants = initial_values.copy()

            # Manuelle Startwerte
            solver_initial = {}
            for var, val in self.manual_initial_values.items():
                if var in variables or var in optimized:
                    solver_initial[var] = val

            # NEU: Einheiten-Propagation VOR dem Lösen für bessere Startwerte
            # Dies ist der generische Ansatz, der NICHT von Variablennamen abhängt
            self.inferred_units = {}  # Speichere abgeleitete Einheiten für Dialog
            temperature_hints = []
            if CONSTRAINT_PROPAGATION_AVAILABLE and UNITS_AVAILABLE:
                # Sammle bekannte Einheiten aus unit_values
                known_units = {}
                for var, uv in unit_values.items():
                    if uv.calc_unit:
                        known_units[var] = uv.calc_unit
                # In K eingegebene Größen: absolut oder Differenz folgt aus den Gleichungen
                open_k, _ = self._temperature_inputs(unit_values)
                # Startwerte mit Einheit legen die Einheit berechneter Größen fest
                self._start_units = {}
                for name, uv in start_value_units(equations_text).items():
                    if name not in known_units and uv.calc_unit:
                        known_units[name] = uv.calc_unit
                        self._start_units[name] = uv
                        if uv.calc_unit == 'K' and uv.original_unit.strip() in ('K', 'kelvin'):
                            open_k.add(name)

                # Führe vollständige Einheiten-Propagation durch (nicht bestimmbarer
                # Temperatur-Charakter zählt für die Startwerte als absolut)
                all_units = propagate_all_units_complete(original_equations, known_units,
                                                         open_temperatures=open_k)
                self.inferred_units = all_units
                # Mittel der gegebenen Temperaturen nur über sicher absolute Werte
                definite = propagate_all_units_complete(original_equations, known_units,
                                                        open_temperatures=open_k,
                                                        undetermined_temperature='delta_K')
                start_units = {**all_units, **{v: definite.get(v) for v in open_k}}
                if self._sheet_has_units(unit_values):
                    temperature_hints += self._missing_unit_hints(
                        original_equations, {**known_units, **{c: '' for c in self._dimensionless_constants(
                            constants, sweep_vars) if c not in known_units}}, open_k)
                for source, number, scale in scale_offset_literals(original_equations, all_units):
                    temperature_hints.append(
                        f"'{unmangle(source)}': {number:g} ist der Nullpunkt der {scale}-Skala. "
                        f"Temperaturen werden hier in Kelvin gerechnet - die Umrechnung "
                        f"verschiebt den Nullpunkt ein zweites Mal. Formeln, die für Zahlenwerte "
                        f"in {scale} gelten, mit value()/quantity() schreiben (siehe Hilfe)")
                for source, number, name, unit, si in si_number_literals(
                        original_equations, {v: uv.original_unit for v, uv in unit_values.items()
                                             if uv.original_unit}):
                    temperature_hints.append(
                        f"'{unmangle(remove_comments(source)).strip()}': Die Zahl {number:g} steht in einer Summe mit "
                        f"{display_name(name)} (in {unit} eingegeben) und gilt als {number:g} {si} - "
                        f"Zahlen ohne Einheit sind SI-Werte. Ist {number:g} {unit} gemeint, als Größe "
                        f"mit Einheit angeben (z.B. c = {number:g} {unit})")
                if any(declared_angles.values()):
                    plain = {name for name in list(constants) + list(sweep_vars) if name not in unit_values}
                    for source, number, angle in angle_sum_numbers(original_equations, declared_angles, plain,
                                                                   {**all_units, **known_units}):
                        value = constants.get(number, number)
                        example = (f"{unmangle(number)} = {value:g} deg" if number in constants
                                   else f"c = {number} deg")
                        temperature_hints.append(
                            f"'{unmangle(remove_comments(source)).strip()}': {unmangle(number)} ohne Einheit "
                            f"steht in einer Summe mit dem Winkel {unmangle(angle)} und gilt als Wert in rad - "
                            f"Winkel mit Einheit sind intern rad, Zahlen ohne Einheit SI-Werte. Sind Grad "
                            f"gemeint, mit Einheit angeben (z.B. {example})")
                for source, number in wavelength_literals(original_equations):
                    temperature_hints.append(
                        f"'{unmangle(remove_comments(source)).strip()}': Die Wellenlänge {number:g} ohne "
                        f"Einheit gilt als {number:g} m = {number * 1e6:g} µm - Zahlen ohne Einheit sind "
                        f"SI-Werte. Wellenlängen mit Einheit angeben ({number * 1e6:g} µm für diesen Wert)")
                # Summe von Temperaturpunkten ohne festgelegten Ursprung (T_3 = T_1 + T_2): Fehler
                point_sums = self._point_sum_errors(original_equations, known_units, open_k,
                                                    unit_values, all_units, equations_text)
                if point_sums:
                    raise ValueError("\n\n".join(point_sums))

                # Leite Startwerte aus Einheiten ab (nur für Variablen ohne manuellen Startwert)
                # Vorgaben inkl. Sweep-/Listenwerte (erster Punkt) für das Temperatur-Mittel
                sweep_first = {name: float(np.asarray(values).ravel()[0]) for name, values in sweep_vars.items()
                               if np.asarray(values).size}
                unit_initial = initial_values_from_units(variables, start_units,
                                                         {**sweep_first, **constants, **optimized})
                self.auto_initial_values = unit_initial  # Anzeige im Initial-Values-Dialog
                for var, value in unit_initial.items():
                    if var not in solver_initial:
                        solver_initial[var] = value

            # Löse System
            def progress_callback(current, total):
                self.status_label.configure(text=f"Solving... {current}/{total}")
                self.update()

            if goals and sweep_vars:
                # Optimum je Punkt
                success, solution, solve_msg = optimize_parametric(
                    equations, variables, sweep_vars, goals, solver_initial,
                    progress_callback=progress_callback, constants=constants,
                    original_equations=original_equations
                )
                # keine Residuen je Punkt - Einheiten-Warnungen und Hinweise gelten trotzdem
                analysis = SolveAnalysis()
                self.last_analysis = analysis
            elif goals:
                self.status_label.configure(text="Optimizing...")
                self.update()
                success, solution, solve_msg, analysis = optimize_system(
                    equations, variables, goals, solver_initial, constants,
                    original_equations, return_analysis=True
                )
                self.last_analysis = analysis
            elif sweep_vars:
                success, solution, solve_msg = solve_parametric(
                    equations, variables, sweep_vars, solver_initial,
                    progress_callback=progress_callback, constants=constants,
                    original_equations=original_equations
                )
                # keine Residuen je Punkt - Einheiten-Warnungen und Hinweise gelten trotzdem
                analysis = SolveAnalysis()
                self.last_analysis = analysis
            else:
                result = solve_system(
                    equations, variables, solver_initial, constants=constants,
                    original_equations=original_equations, return_analysis=True
                )
                success, solution, solve_msg, analysis = result
                self.last_analysis = analysis

            # Einheiten der berechneten Variablen (auch bei Teillösung, damit
            # keine rohen SI-Zahlen ohne Einheit erscheinen)
            # Werte der Lösung (Skalare) für die relative Bewertung der Residuen
            self._residual_values = {name: value for name, value in {**constants, **(solution or {})}.items()
                                     if np.ndim(value) == 0}
            if UNITS_AVAILABLE and solution:
                self._assign_result_units(solution, original_equations, unit_values, constants, sweep_vars)

                # Einheiten-Konsistenzprüfung
                if CONSTRAINT_PROPAGATION_AVAILABLE and analysis:
                    # WICHTIG: Auch leere Einheiten ('') bedeuten "dimensionslos" und müssen enthalten sein!
                    known_units = {var: uv.calc_unit for var, uv in self.current_unit_values.items()
                                   if uv.calc_unit is not None}
                    # Konstanten ohne Einheit gelten als dimensionslos - nur in Blättern mit
                    # Einheiten (in einem reinen Zahlen-Blatt kann m = 2 auch kg bedeuten)
                    if sheet_has_units:
                        for var in self._dimensionless_constants(constants, sweep_vars):
                            if var not in known_units:
                                known_units[var] = ''
                    unit_warnings = check_all_unit_consistency(solution, original_equations, known_units)
                    if not sheet_has_units:
                        # ohne Einheiten im Blatt ist "Einheit unbekannt" kein Befund
                        unit_warnings = [w for w in unit_warnings if w.variable != 'Unbekannte Einheiten']
                    if unit_warnings:
                        analysis.unit_warnings = unit_warnings

            # Generische Diagnose: Struktur/Numerik (bei Fehler) + Namens-Hinweise
            diagnosis_errors = []
            if sweep_vars and analysis is not None:
                # Hinweise wie ohne Studie, auch die Namens-Hinweise (Tippfehler T1 statt T_1)
                sweep_name_hints = []
                if DIAGNOSTICS_AVAILABLE:
                    try:
                        sweep_name_hints = name_hints(equations, variables,
                                                      set(constants) | set(sweep_vars) | set(optimized),
                                                      original_equations, equations_text)
                    except Exception:
                        sweep_name_hints = []
                analysis.hints = (temperature_hints + sweep_name_hints
                                  + self._single_phase_quality_hints(original_equations, solution)
                                  + self._supercooled_hints(original_equations, solution)
                                  + self._equilibrium_range_hints(original_equations, solution)
                                  + self._heat_transfer_range_hints(original_equations, solution))
            if DIAGNOSTICS_AVAILABLE and not sweep_vars:
                try:
                    diagnosis_errors, hints = diagnose(
                        equations, variables, {**constants, **optimized}, original_equations,
                        equations_text, solution if not success else None)
                    if analysis is not None:
                        analysis.hints = (temperature_hints + hints
                                          + self._single_phase_quality_hints(original_equations, solution)
                                          + self._supercooled_hints(original_equations, solution)
                                          + self._equilibrium_range_hints(original_equations, solution)
                                          + self._heat_transfer_range_hints(original_equations, solution))
                except Exception:
                    diagnosis_errors = []

            if success:
                self._show_results(solution, solve_msg, n_equations,
                                   f"{n_variables} + {len(optimized)} optimized"
                                   if optimized else n_variables, "OK")
                self.last_solution = solution
                if sweep_vars and solve_msg.startswith("Parameterstudie teilweise"):
                    # Einzelne Punkte ohne Lösung: nicht als voller Erfolg anzeigen
                    self._show_error(solve_msg, status_text="● PARTIAL SOLUTION",
                                     status_color=COLORS["warning"])
                    self.status_label.configure(text="Parametric study: some points failed")
                elif sweep_vars:
                    self.status_label.configure(text=f"Parametric study: {len(list(sweep_vars.values())[0])} points")
                if sweep_vars and analysis is not None:
                    self._update_residuals_tab(analysis)
                    self.unit_warning_label.configure(
                        text=f"⚠ UNIT WARNINGS ({len(analysis.unit_warnings)})" if analysis.unit_warnings else "")
                    self._update_hints_label(analysis)
                if not sweep_vars:
                    self.status_label.configure(text="Optimum found" if goals else "Solution found")
                    if goals:
                        # Ergebnis der Optimierung (Minimum/Maximum, Grenzen) statt der Zählung
                        self.info_label.configure(text=readable(solve_msg), text_color=COLORS["text"])
                    # Residuals Tab aktualisieren
                    if analysis:
                        self._update_residuals_tab(analysis)
                        # Unit Warning Label im Results Tab aktualisieren
                        if analysis.unit_warnings:
                            n_warnings = len(analysis.unit_warnings)
                            self.unit_warning_label.configure(
                                text=f"⚠ UNIT WARNINGS ({n_warnings})"
                            )
                        else:
                            self.unit_warning_label.configure(text="")
                        self._update_hints_label(analysis)
            else:
                # Erst die Teillösung, DANACH die Meldung des Solvers anzeigen -
                # _show_results überschreibt Status- und Info-Zeile, sonst wäre
                # z.B. "Widersprüchliches System: ..." nie sichtbar
                is_contradiction = "widersprüch" in (solve_msg or "").lower()
                # Abhängige Gleichungen (auch bei Teillösung) nennt die Solver-Meldung selbst
                is_non_unique = (solve_msg or "").startswith("Lösung nicht eindeutig")
                # Sonst: generische Diagnose (unterbestimmter Teil bzw.
                # numerisch ungelöste Unbekannte) statt "Unvollständig: n Gleichungen ..."
                if not is_contradiction and not is_non_unique and diagnosis_errors and not goals:
                    timed_out = (solve_msg or "").startswith("Zeitlimit")
                    solve_msg = " ".join(diagnosis_errors)
                    # Die konkrete Ursache zuerst: Fehlermeldung der Auswertung (Stoffwert-
                    # funktion außerhalb des Gültigkeitsbereichs, 0/0) mit Originalzeile
                    evaluation_errors = getattr(analysis, 'evaluation_errors', None) or []
                    if evaluation_errors:
                        solve_msg = ("Auswertungsfehler: " + "; ".join(evaluation_errors[:3])
                                     + ". " + solve_msg)
                    if timed_out:
                        solve_msg = (f"Abbruch nach Zeitlimit ({solver_module.SOLVE_TIME_LIMIT:.0f} s). "
                                     + solve_msg)
                if solution:
                    self._show_results(solution, "Partial solution", n_equations, n_variables, "FAIL")
                    self._show_error(solve_msg, status_text="● PARTIAL SOLUTION",
                                     status_color=COLORS["warning"])
                else:
                    self._show_error(solve_msg)
                self.status_label.configure(
                    text="Contradictory system" if is_contradiction else "Convergence problem")
                # Auch bei Fehler Residuals anzeigen
                if analysis:
                    self._update_residuals_tab(analysis)
                    # Unit Warning Label auch bei Fehler anzeigen
                    if analysis.unit_warnings:
                        n_warnings = len(analysis.unit_warnings)
                        self.unit_warning_label.configure(
                            text=f"⚠ UNIT WARNINGS ({n_warnings})"
                        )
                    else:
                        self.unit_warning_label.configure(text="")
                    self._update_hints_label(analysis)

        except Exception as e:
            self._show_error(str(e))
            self.status_label.configure(text=f"Error: {e}")

    @staticmethod
    def _temperature_inputs(unit_values: dict):
        """
        (in K eingegebene Größen, in °C/°F eingegebene Größen). °C/°F sind immer
        absolute Temperaturen; eine Angabe in K kann eine Temperatur oder eine
        Temperaturdifferenz sein - das folgt aus den Gleichungen, nicht aus dem Namen.
        """
        open_k, celsius = set(), set()
        for var, uv in unit_values.items():
            if uv.calc_unit != 'K' or not uv.original_unit:
                continue
            if uv.original_unit.strip() in ('K', 'kelvin'):
                open_k.add(var)
            else:
                celsius.add(var)
        return open_k, celsius

    @staticmethod
    def _single_phase_quality_hints(original_equations, solution) -> List[str]:
        """
        quality(...) liefert außerhalb des Nassdampfgebiets -1 (CoolProp: unterkühlt, überhitzt,
        überkritisch) - jeder Aufruf wird mit der Lösung ausgewertet; bei -1 ein Hinweis.
        """
        if not solution:
            return []
        try:
            from parser import _iter_call_spans
            from solver import _get_eval_context
            context = _get_eval_context()
        except Exception:
            return []
        # alle Punkte einer Parameterstudie (nicht nur der erste)
        n_points = max((value.size for value in solution.values()
                        if isinstance(value, np.ndarray) and value.ndim == 1), default=1)
        hints = []
        for parsed, original in original_equations.items():
            spans = list(_iter_call_spans(parsed, {'quality'}))
            if not spans:
                continue
            found = False
            for point in range(n_points):
                values = {}
                for name, value in solution.items():
                    try:
                        values[name] = (float(value[point]) if isinstance(value, np.ndarray) and value.ndim == 1
                                        and value.size == n_points else float(value))
                    except (TypeError, ValueError, IndexError):
                        continue
                for start, _, close, _ in spans:
                    try:
                        x = float(eval(parsed[start:close + 1], {"__builtins__": {}}, {**context, **values}))
                    except Exception:
                        continue
                    if x == -1.0:
                        found = True
                        break
                if found:
                    break
            if found:
                where = f" (Punkt {point + 1} der Parameterstudie)" if n_points > 1 else ""
                hints.append(f"'{unmangle(original or parsed)}': quality(...) = -1{where} - der Zustand liegt "
                             f"nicht im Nassdampfgebiet (unterkühlt, überhitzt oder überkritisch)")
        return hints

    @staticmethod
    def _heat_transfer_range_hints(original_equations, solution) -> List[str]:
        """
        Nusselt/ViewFactor/Effectiveness außerhalb des Gültigkeitsbereichs der Korrelation: der Wert
        wird gerechnet (extrapoliert), ein Hinweis nennt Größe, Wert und Bereich. Jeder Aufruf wird
        mit der Lösung ausgewertet, in einer Parameterstudie an allen Punkten.
        """
        if not solution:
            return []
        try:
            from parser import _iter_call_spans, HEAT_TRANSFER_FUNCTIONS
            from solver import _get_eval_context
            context = _get_eval_context()
        except Exception:
            return []
        n_points = max((value.size for value in solution.values()
                        if isinstance(value, np.ndarray) and value.ndim == 1), default=1)
        found = {}      # (Gleichung, Funktion, Anordnung, Größe) -> [Bereich, erster Wert, erster Punkt, Anzahl Punkte]
        current = [None, 0]

        def recorder(family):
            def call(config, **kwargs):
                try:
                    violations = heat_transfer.range_violations(family, config, **kwargs)
                except Exception:
                    violations = []
                for label, value, valid in violations:
                    key = (current[0], family, str(config).lower(), label)
                    entry = found.setdefault(key, [valid, value, current[1], set()])
                    entry[3].add(current[1])
                return heat_transfer.HEAT_TRANSFER_FUNCTIONS[family](config, **kwargs)
            return call

        recording = dict(context)
        for name in heat_transfer.HEAT_TRANSFER_FUNCTIONS:
            recording[name] = recorder(heat_transfer.family_name(name))
        for parsed, original in original_equations.items():
            spans = list(_iter_call_spans(parsed, HEAT_TRANSFER_FUNCTIONS))
            if not spans:
                continue
            current[0] = unmangle(original or parsed)
            # nur die äußeren Aufrufe auswerten - innere (Nu_free=Nusselt(...)) laufen dabei mit
            outer = [span for span in spans
                     if not any(other[0] < span[0] and span[2] < other[2] for other in spans)]
            for point in range(n_points):
                current[1] = point
                values = {}
                for name, value in solution.items():
                    try:
                        values[name] = (float(value[point]) if isinstance(value, np.ndarray) and value.ndim == 1
                                        and value.size == n_points else float(value))
                    except (TypeError, ValueError, IndexError):
                        continue
                for start, _, close, _ in outer:
                    try:
                        eval(parsed[start:close + 1], {"__builtins__": {}}, {**recording, **values})
                    except Exception:
                        continue
        hints = []
        for (equation, family, config, label), (valid, value, point, points) in found.items():
            where = ""
            if n_points > 1:
                where = (f" an {len(points)} von {n_points} Punkten der Parameterstudie (zuerst Punkt {point + 1})"
                         if len(points) > 1 else f" (Punkt {point + 1} der Parameterstudie)")
            hints.append(f"'{equation}': {family}({config}) außerhalb des Gültigkeitsbereichs der Korrelation - "
                         f"{label} = {value:.4g}, gültig: {valid}{where}. Der Wert ist extrapoliert")
        return hints

    @staticmethod
    def _supercooled_hints(original_equations, solution) -> List[str]:
        """
        Stoffwerte unter dem Tripelpunkt, für die es keine richtigen Daten gibt: im Gleichgewicht ist
        der Stoff dort fest (Wasser unter 0.01 °C: Eis), geliefert wird die unterkühlte Flüssigkeit
        (metastabil). Jede Gleichung mit Stoffwert-Aufrufen wird mit der Lösung ausgewertet (alle
        Punkte einer Parameterstudie); thermodynamics sammelt dabei diese Zustände - ein Hinweis je
        Gleichung. Dampf und Sättigung über der festen Phase sind richtig gerechnet (kein Hinweis).
        """
        if not solution or not THERMO_AVAILABLE:
            return []
        try:
            from parser import _iter_call_spans
            from solver import _get_eval_context
            from thermodynamics import collecting_supercooled
            context = _get_eval_context()
        except Exception:
            return []
        names = {name for name in THERMO_FUNCTIONS if name != 'molarmass'}
        n_points = max((value.size for value in solution.values()
                        if isinstance(value, np.ndarray) and value.ndim == 1), default=1)
        hints = []
        for parsed, original in original_equations.items():
            if not any(True for _ in _iter_call_spans(parsed, names)):
                continue
            for point in range(n_points):
                values = {}
                for name, value in solution.items():
                    try:
                        values[name] = (float(value[point]) if isinstance(value, np.ndarray) and value.ndim == 1
                                        and value.size == n_points else float(value))
                    except (TypeError, ValueError, IndexError):
                        continue
                with collecting_supercooled() as found:
                    try:
                        eval(parsed, {"__builtins__": {}}, {**context, **values})
                    except Exception:
                        pass
                if found:
                    fluid, temperature_si, limit, what = min(found, key=lambda note: note[1])
                    where = f" (Punkt {point + 1} der Parameterstudie)" if n_points > 1 else ""
                    hints.append(
                        f"'{unmangle(original or parsed)}': Zustand unter {what} von {fluid} "
                        f"({temperature_si - 273.15:.4g} °C < {limit - 273.15:.4g} °C){where} - im Gleichgewicht "
                        f"ist der Stoff dort fest, dafür gibt es keine Stoffdaten. Der Wert gilt für die "
                        f"unterkühlte Flüssigkeit (metastabil), nicht für den stabilen Zustand")
                    break
        return hints

    @staticmethod
    def _equilibrium_range_hints(original_equations, solution) -> List[str]:
        """
        EQUILIBRIUM: Austrittsstoffe außerhalb ihres Datenbereichs werden ausgelassen (Menge 0) - mit der
        Lösung (alle Punkte einer Parameterstudie) geprüft. Kondensierte Stoffe (wie NASA CEA): Hinweis mit
        Stoffen derselben Zusammensetzung für diese Temperatur (H2O(L) bei -10 °C -> IG:H2O(cr)), sonst
        bliebe z.B. übersättigter Dampf still stehen. Gase (NO2 erst ab 300 K): Warnhinweis - das Gas
        existiert dort, nur die Daten fehlen; als Spur unbedenklich, als Hauptprodukt falsch.
        """
        if not solution:
            return []
        try:
            import ast
            from parser import _iter_call_spans, readable
            from solver import _get_eval_context
            from equilibrium import excluded_species, SEPARATOR
            context = _get_eval_context()
        except Exception:
            return []
        hints, seen = [], set()
        for parsed, original in original_equations.items():
            for start, _, close, _ in _iter_call_spans(parsed, {'equilibrium'}):
                try:
                    # nur gerechnete Anweisungen (Ergebnis vorhanden; bei einem Fehler nennt die Meldung
                    # die Ursache)
                    target = re.match(r'\((\w+)\) - \(', parsed)
                    if target is None or not np.all(np.isfinite(np.asarray(solution.get(target.group(1), np.nan),
                                                                            dtype=float))):
                        continue
                    call = ast.parse(parsed[start:close + 1], mode='eval').body
                    in_list, out_list = call.args[1].value, call.args[2].value
                    T = eval(ast.unparse(call.args[3]), {"__builtins__": {}}, {**context, **solution})
                    excluded = excluded_species(out_list.split(SEPARATOR), T, in_list.split(SEPARATOR))
                except Exception:
                    continue
                outs = set(out_list.split(SEPARATOR))
                for name, condensed, lo, hi, t_lo, t_hi, alternatives in excluded:
                    key = (out_list, name)
                    if key in seen or outs & set(alternatives):
                        continue        # die andere Phase (Eis/Wasser) steht schon unter OUT
                    seen.add(key)
                    at = (f"T = {t_lo:.6g} K ({t_lo - 273.15:.6g} °C)" if t_lo == t_hi else
                          f"T = {t_lo:.6g} ... {t_hi:.6g} K ({t_lo - 273.15:.6g} ... {t_hi - 273.15:.6g} °C)")
                    other = (f" - für diese Temperatur {', '.join(alternatives)} unter OUT angeben"
                             if alternatives else "")
                    statement = readable(f"'{original or parsed}'").split(':')[0].strip("'")
                    if condensed:
                        hints.append(f"{statement}: {name} bei {at} nicht berücksichtigt - außerhalb seines "
                                     f"Datenbereichs {lo:.6g} ... {hi:.6g} K (Menge 0, wie NASA CEA){other}")
                    else:
                        hints.append(f"Achtung - {statement}: Gas {name} bei {at} nicht berücksichtigt "
                                     f"(Menge 0) - Daten nur für {lo:.6g} ... {hi:.6g} K. Nur für eine Spur "
                                     f"unbedenklich; ist {name} ein Hauptprodukt, ist das Ergebnis falsch "
                                     f"(T im Datenbereich wählen)")
        return hints

    @staticmethod
    def _zero_point_evaluator(solution: dict):
        """
        (Werte, residual) für den Nullpunkt-Test des Temperatur-Charakters: Werte der Lösung
        in SI (Parameterstudie: der erste Punkt, an dem alle Größen gelöst sind) und die
        Auswertung einer Gleichung wie im Solver.
        """
        try:
            from solver import _calculate_residual, _get_eval_context
            context = _get_eval_context()
        except Exception:
            return None
        arrays = [np.asarray(value, dtype=float) for value in solution.values()
                  if isinstance(value, np.ndarray) and value.ndim == 1]
        point = 0
        if arrays and len({a.size for a in arrays}) == 1:
            # erster vollständig gelöster Punkt, möglichst ohne Nullwerte (m_2 = 0 macht eine
            # Mischungsgleichung entartet - der Test wäre dort nicht aussagekräftig)
            finite = np.all([np.isfinite(a) for a in arrays], axis=0)
            regular = finite & np.all([a != 0 for a in arrays], axis=0)
            for mask in (regular, finite):
                if mask.any():
                    point = int(np.argmax(mask))
                    break
        values = {}
        for name, value in solution.items():
            try:
                values[name] = float(value[point]) if isinstance(value, np.ndarray) else float(value)
            except (TypeError, ValueError, IndexError):
                continue
        return values, lambda equation, trial: _calculate_residual(equation, trial, context)

    @staticmethod
    def _sheet_has_units(unit_values: dict) -> bool:
        """
        Verwendet das Blatt Einheiten? Die Konstanten des Programms (sigma#, g#) tragen ihre Einheit
        immer - sie machen ein reines Zahlenblatt nicht zu einem Blatt mit Einheiten (sonst gälten
        dort alle Vorgaben ohne Einheit als dimensionslos: Einheitenwarnungen für T = 300).
        """
        return any(uv.original_unit for var, uv in unit_values.items() if not is_constant_name(var))

    @staticmethod
    def _dimensionless_constants(constants, sweep_vars=()) -> List[str]:
        """
        Konstanten ohne Einheit, die in einem Blatt mit Einheiten als dimensionslos gelten.
        Ausgenommen ist der Wert 0: null ist in jeder Einheit null (wie die Zahl 0 in einer
        Summe), seine Einheit folgt aus den Gleichungen (Q_12 = 0 neben Q_12 + W_12 = dU).
        """
        names = [name for name, value in constants.items()
                 if not (np.ndim(value) == 0 and float(value) == 0.0)]
        return names + list(sweep_vars)

    @staticmethod
    def _missing_unit_hints(original_equations, known_units, open_k) -> List[str]:
        """
        Hinweise für Größen, deren Einheit aus den Gleichungen nicht folgt, mit den
        Größen, deren Einheit man angeben muss (unit_constraints.missing_unit_annotations).
        """
        try:
            groups = missing_unit_annotations(original_equations, known_units, open_k)
        except Exception:
            return []
        hints = []
        for members, suggest in groups:
            names = [display_name(n) for n in members]
            given = [display_name(n) for n in suggest]
            others = [n for n in names if n not in given]
            alternative = f" (oder von {', '.join(others)})" if len(given) == 1 and others else ""
            hints.append(
                f"Einheit nicht bestimmbar: {', '.join(names)} - aus den Gleichungen folgt nur ihr "
                f"Zusammenhang. Einheit von {', '.join(given)}{alternative} angeben: als Startwert mit "
                f"Einheit (Solve > Initial Values, z.B. {given[0]} = 1 <Einheit>); die übrigen folgen daraus")
        return hints

    @staticmethod
    def _point_sum_errors(original_equations, known_units, open_k, unit_values, all_units, text):
        """
        Summen von Temperaturpunkten (absoluten Temperaturen), die weder Punkt noch Differenz
        ergeben - Koeffizientensumme weder 1 noch 0 (T_3 = T_1 + T_2, eine Differenz in °C
        angegeben). Ohne festgelegten Ursprung keine zulässige Operation: das Ergebnis hängt vom
        Nullpunkt der Skala ab (30 °C + 20 °C: als °C-Zahlenwerte 50 °C, als Kelvin-Werte
        323.15 °C). Daher keine Lösung, sondern eine Meldung mit den eindeutigen Schreibweisen
        (value() legt den Ursprung fest); gerechnet wird weiterhin immer in Kelvin.
        """
        try:
            conflicts = temperature_sum_conflicts(original_equations, known_units, open_k)
        except Exception:
            return []
        if not conflicts:
            return []
        from diagnostics import _source_line_numbers
        lines = _source_line_numbers(original_equations, text)
        line_of = {(original or parsed): lines.get(parsed) for parsed, original in original_equations.items()}
        messages = []
        for source, _ in conflicts:
            code = remove_comments(source)
            names = dict.fromkeys(re.findall(r'(?<![\w.])[A-Za-z_]\w*', code))
            points = [n for n in names if (all_units.get(n) or known_units.get(n)) == 'K']
            scales = {pretty_unit(unit_values[n].original_unit) for n in points
                      if n in unit_values and scale_origin(unit_values[n].original_unit)}
            scale = scales.pop() if len(scales) == 1 else '°C'
            line = line_of.get(source)
            forms = []
            for label, unit in ((f"{scale}-Zahlenwerte", scale), ("Kelvin-Werte", 'K')):
                form = numeric_value_form(source, points, unit, {**known_units, **all_units})
                forms.append(f"  - {label}: {unmangle(form) if form else f'mit value(x, {unit}) schreiben'}")
            messages.append(
                f"{f'Zeile {line}: ' if line else ''}'{unmangle(code).strip()}' - Kombination absoluter "
                f"Temperaturen ({', '.join(display_name(n) for n in points)}), die weder eine Temperatur "
                f"(wie ein Mittelwert) noch eine Temperaturdifferenz ergibt: das Ergebnis hinge vom "
                f"Nullpunkt der Skala ab. Gemeinte Rechnung angeben:\n"
                f"  - Differenz: in K eingeben (10 K statt 10 °C)\n" + "\n".join(forms))
        return messages

    def _assign_result_units(self, solution: dict, original_equations: dict, unit_values: dict,
                             constants: dict, sweep_vars=()):
        """
        Bestimmt die Anzeige-Einheiten der berechneten Variablen.

        Einzige Quelle ist die dimensionale Analyse (propagate_all_units_complete):
        sie kennt die Ausgabe-Einheiten der Stoffwert-/Strahlungsfunktionen und
        unterscheidet Temperaturdifferenzen (delta_K) von absoluten Temperaturen (K).
        Interne Werte sind immer SI; die Einheit ist nur das Anzeige-Label.

        Konstanten OHNE Einheit gelten als dimensionslos (epsilon, eta, kappa),
        aber nur wenn das Blatt überhaupt Einheiten verwendet. In einem reinen
        Zahlen-Blatt kann "m_dot = 2.78" genauso gut kg/s bedeuten - dort würde
        "dimensionslos" falsche Labels erzeugen (W = m_dot*(h_1-h_2) als kJ/kg).
        """
        if not CONSTRAINT_PROPAGATION_AVAILABLE:
            return
        known_units = {var: uv.calc_unit for var, uv in unit_values.items() if uv.calc_unit}
        if self._sheet_has_units(unit_values):
            # Konstanten und Parameterstudien/Wertelisten ohne Einheit: dimensionslos
            for var in self._dimensionless_constants(constants, sweep_vars):
                known_units.setdefault(var, '')
        open_k, _ = self._temperature_inputs(unit_values)
        for name, uv in getattr(self, '_start_units', {}).items():
            if name not in known_units:
                # Startwert mit Einheit legt auch die Anzeige fest:
                # q_V = 600 kJ/m^3 -> kJ/m^3 statt bar (gleiche Dimension, andere Größenart)
                known_units[name] = (uv.original_unit.strip() if uv.calc_unit not in ('K', 'delta_K')
                                     and not scale_origin(uv.original_unit) else uv.calc_unit)
                if uv.calc_unit == 'K' and uv.original_unit.strip() in ('K', 'kelvin'):
                    open_k.add(name)
        self._kelvin_display = set()
        try:
            # Temperatur-Charakter aus der Struktur (Summen, Funktionsargumente; für die
            # Anzeige zusätzlich: Nullpunkt-Test mit der Lösung und Temperatur im Produkt
            # ohne Temperatur-Dimension = Differenz). Zwei Durchläufe unterscheiden
            # "bestimmt" von "nicht bestimmbar".
            zero_point = self._zero_point_evaluator(solution)
            # Anzeige-Labels: eingegebene Einheiten statt SI (V_dot = n*V_dot_P mit m^3/h
            # bleibt m^3/h); Temperaturen behalten K/delta_K für den Temperatur-Charakter, und wo
            # die Settings die Einheit bestimmen (Leistung, Energie, Druck, J/kg, J/(kg K)), gelten sie
            settings_controlled = (self._POWER_UNITS | self._ENERGY_UNITS | self._PRESSURE_UNITS
                                   | self._SPECIFIC_ENERGY_UNITS | self._SPECIFIC_HEAT_UNITS)
            for var, uv in unit_values.items():
                if (uv.original_unit and var in known_units and uv.calc_unit not in ('K', 'delta_K')
                        and uv.calc_unit not in settings_controlled and not scale_origin(uv.original_unit)):
                    known_units[var] = uv.original_unit.strip()
            units = propagate_all_units_complete(original_equations, known_units,
                                                 open_temperatures=open_k,
                                                 undetermined_temperature='K',
                                                 differences_in_products=True,
                                                 zero_point=zero_point)
            safe = propagate_all_units_complete(original_equations, known_units,
                                                open_temperatures=open_k,
                                                undetermined_temperature='delta_K',
                                                differences_in_products=True,
                                                zero_point=zero_point)
        except Exception:
            return
        # dimensionslos (Auswahl -, %, ‰, g/kg) nur, was die Ableitung so ergibt - nicht jede
        # Größe ohne bekannte Einheit (T = 300 in einem Zahlenblatt ist nicht "30000 %")
        # Winkelgrößen (aus den Einheiten, siehe _angle_quantities): rad statt dimensionslos
        for var in getattr(self, '_angle_quantities', ()):
            if units.get(var) in (None, '', 'dimensionless'):
                units[var] = 'rad'
        self._dimensionless_results = {v for v, u in units.items() if u in ('', 'dimensionless')}
        for var, val in solution.items():
            existing = self.current_unit_values.get(var)
            if var in open_k:
                if units.get(var) == 'delta_K':
                    # In K eingegeben, aus den Gleichungen eine Differenz: in K anzeigen
                    try:
                        first = float(val[0]) if isinstance(val, np.ndarray) else float(val)
                        self.current_unit_values[var] = UnitValue.from_si_base(first, 'delta_K')
                    except Exception:
                        pass
                    continue
                if safe.get(var) == 'delta_K':
                    # In K eingegeben, Charakter nicht bestimmbar: wie eingegeben (K)
                    self._kelvin_display.add(var)
                # eine berechnete Größe (nur der Startwert in K) bekommt ihre Einheit unten
            if existing is not None and existing.original_unit:
                continue  # Vom Benutzer angegebene Einheit hat Vorrang
            unit = units.get(var)
            if not unit or unit == 'dimensionless':
                continue
            try:
                first = float(val[0]) if isinstance(val, np.ndarray) else float(val)
                self.current_unit_values[var] = UnitValue.from_si_base(first, unit)
            except Exception:
                pass
        self._kelvin_display |= self._kelvin_like_inputs(original_equations, units, safe, solution)

    def _kelvin_like_inputs(self, original_equations: dict, units: dict, safe: dict, solution: dict) -> set:
        """
        Berechnete Temperaturgrößen, deren Charakter (absolut/Differenz) nicht bestimmbar ist und
        die nur mit ebensolchen, in K eingegebenen Größen zusammenhängen: Anzeige wie eingegeben
        in K (dT = 10 K, dT_h = dT/2 erschien als -268.15 °C; ebenso x = 2*dT, c = a - b).
        Zusammenhang über die Gleichungen (gemeinsames Vorkommen), fortgesetzt über weitere nicht
        bestimmbare Größen; trifft die Kette auf eine Temperatur mit bestimmtem Charakter oder eine
        in °C/°F eingegebene, bleibt es bei der Vorgabe (absolut, nach Settings).
        """
        temperatures = {v for v in solution if units.get(v) in ('K', 'delta_K')}
        undetermined = {v for v in temperatures if units.get(v) == 'K' and safe.get(v) == 'delta_K'}
        entered = set(self._kelvin_display)
        candidates = undetermined - entered
        if not candidates or not entered:
            return set()
        neighbours = {v: set() for v in temperatures}
        for parsed in original_equations:
            names = set(re.findall(r'(?<![\w.])[A-Za-z_]\w*', parsed)) & temperatures
            for name in names:
                neighbours[name] |= names - {name}
        def only_inputs(var):
            seen, stack, found = {var}, [var], False
            while stack:
                for other in neighbours[stack.pop()] - seen:
                    seen.add(other)
                    if other in entered:
                        found = True
                    elif other in candidates:
                        stack.append(other)
                    else:
                        return False        # bestimmter Charakter bzw. in °C/°F eingegeben
            return found

        return {var for var in candidates if only_inputs(var)}

    # Einheiten, für die die Anzeige-Einstellungen (Settings) gelten
    _TEMPERATURE_UNITS = {'K', 'degC', 'degF', 'kelvin', 'celsius', 'fahrenheit', '°C', '°F'}  # noqa
    _PRESSURE_UNITS = {'Pa', 'bar', 'kPa', 'MPa', 'mbar', 'atm', 'psi'}
    _ENERGY_UNITS = {'J', 'kJ'}
    _POWER_UNITS = {'W', 'kW'}
    _SPECIFIC_ENERGY_UNITS = {'J/kg', 'kJ/kg'}
    _SPECIFIC_HEAT_UNITS = {'J/(kg*K)', 'kJ/(kg*K)', 'J/kgK', 'kJ/kgK', 'J/kg/K', 'kJ/kg/K',
                            'J/(kg·K)', 'kJ/(kg·K)', 'kJ/kgC'}

    def _display_unit_for(self, unit_value) -> str:
        """
        Anzeige-Einheit einer Variable. Wert UND Label werden immer aus dieser
        einen Einheit gebildet (früher: Wert in kW umgerechnet, Label "MW").

        Die Settings (°C/K, bar/Pa, kJ/J, kW/W) gelten nur für die jeweilige
        Standard-Familie; andere Einheiten (MW, kWh, W/(m^2*K), ...) bleiben wie
        angegeben bzw. abgeleitet.
        """
        unit = unit_value.original_unit
        if unit in self._TEMPERATURE_UNITS:
            return pretty_unit(self.temp_display_unit.get())
        if unit in self._PRESSURE_UNITS:
            return self.pressure_display_unit.get()
        energy = self.energy_display_unit.get()
        if unit in self._ENERGY_UNITS:
            return energy
        if unit in self._SPECIFIC_ENERGY_UNITS:
            return f"{energy}/kg"
        if unit in self._SPECIFIC_HEAT_UNITS:
            return f"{energy}/(kg*K)"
        if unit in self._POWER_UNITS:
            return self.power_display_unit.get()
        return pretty_unit(unit)

    @staticmethod
    def _si_to_unit(value_si: float, unit: str) -> float:
        """
        Rechnet einen SI-Wert in die Anzeige-Einheit um (inkl. Offset °C/°F). Bei einer
        Einheit mit Nullpunkt bleibt vom Abziehen ein Rundungsrest (273.15 K -> -1.7e-13 °C):
        Werte unter 1e-9 des SI-Werts sind 0.
        """
        try:
            value = UnitValue.from_si_base(float(value_si), unit).original_value
        except Exception:
            return float(value_si)
        try:
            if value and abs(value) < 1e-9 * abs(float(value_si)) and scale_origin(unit):
                return 0.0
        except Exception:
            pass
        return value

    def _display_values(self, var: str, val):
        """
        (Anzeige-Werte, Einheit) einer Variable - Skalar oder Array (Sweep).
        Ohne bekannte Einheit: SI-Wert und Einheit ''.
        """
        unit_value = self.current_unit_values.get(var) if UNITS_AVAILABLE else None
        if not (unit_value and unit_value.original_unit):
            return val, ''
        unit = self._display_unit_for(unit_value)
        if var in getattr(self, '_kelvin_display', ()):
            unit = 'K'   # in K eingegeben, Charakter nicht bestimmbar: wie eingegeben
        if isinstance(val, np.ndarray):
            return np.array([self._si_to_unit(v, unit) if np.isfinite(v) else np.nan
                             for v in val]), unit
        return self._si_to_unit(val, unit), unit

    @staticmethod
    def _value_text(value) -> str:
        """Zahl wie in der Ergebnisliste: sechs Stellen, sehr große und sehr kleine Beträge mit Exponent."""
        if abs(value) >= 1e6 or (abs(value) < 1e-4 and value != 0):
            return f"{value:.6e}"
        return f"{value:.6g}"

    def clear_results(self):
        """Löscht die Ergebnisanzeige."""
        # Status zurücksetzen
        self.result_status_label.configure(text="", text_color=COLORS["text_dim"])
        self.unit_warning_label.configure(text="")  # Unit Warning zurücksetzen
        self.unit_warnings_content = None
        self.hints_label.configure(text="")
        self.hints_content = None
        self._last_results_args = None
        self._solved_text = None
        self._full_message = None
        self.result_stats_label.configure(text="")
        self.info_label.configure(text="", text_color=COLORS["text_dim"])

        # Variablen-Zeilen löschen
        for widget in self.var_rows_container.winfo_children():
            widget.destroy()

        # Unit-Referenzen zurücksetzen
        self.value_labels = {}
        self.unit_dropdowns = {}
        self.current_unit_values = {}
        self._array_units = {}
        self._show_arrays({})

        # Residuals Tab zurücksetzen
        for section in self.residuals_sections:
            section.destroy()
        self.residuals_sections = []
        self.residuals_placeholder.grid()

    def _refresh_results(self):
        """Zeigt die letzten Ergebnisse erneut an (z.B. nach Wechsel der Anzeige-Einheit)."""
        if not self._last_results_args or not (self.value_labels or self._array_fields):
            return
        # Status- und Info-Zeile (evtl. Fehlermeldung) unverändert lassen
        saved = [(label, label.cget("text"), label.cget("text_color"))
                 for label in (self.result_status_label, self.info_label)]
        for widget in self.var_rows_container.winfo_children():
            widget.destroy()
        self._show_results(*self._last_results_args)
        for label, text, color in saved:
            label.configure(text=text, text_color=color)

    def _show_results(self, solution: dict, solve_msg: str, n_eq: int, n_var: int, status: str):
        """Zeigt die Ergebnisse im Results Tab an."""
        self._last_results_args = (solution, solve_msg, n_eq, n_var, status)
        # Status
        if status == "OK":
            self.result_status_label.configure(text="● SOLUTION FOUND", text_color=COLORS["success"])
        else:
            self.result_status_label.configure(text="● PARTIAL SOLUTION", text_color=COLORS["warning"])

        # Stats aus solve_msg extrahieren (falls vorhanden)
        self.result_stats_label.configure(text=solve_msg if len(solve_msg) < 80 else "")

        # Info-Zeile
        status_color = COLORS["success"] if status == "OK" else COLORS["error"]
        # Prüfe ob Parameterstudie (Arrays in Lösung)
        has_arrays = any(isinstance(v, np.ndarray) for v in solution.values())
        if has_arrays:
            n_points = max(len(v) for v in solution.values() if isinstance(v, np.ndarray))
            info_text = f"Parametric Study: {n_points} points          {PLOT_HINT}"
        else:
            info_text = f"Equations: {n_eq}          Unknowns: {n_var}          Status: {status}"
        self.info_label.configure(text=info_text)

        # Referenzen zurücksetzen
        self.value_labels = {}
        self.unit_dropdowns = {}

        # Variablen-Tabelle
        row_idx = 0
        for var in sorted(solution.keys(), key=name_sort_key):    # alphabetisch nach dem angezeigten Namen
            if indexed_name(var) is not None:
                continue                # Größen mit Index stehen als Tabelle im Reiter Arrays
            val = solution[var]

            # Zeile erstellen
            row = ctk.CTkFrame(self.var_rows_container, fg_color="transparent", height=28)
            row.pack(fill="x", pady=1)

            # Variable Name (intern umbenannte Schlüsselwörter: _kw_lambda -> lambda)
            var_label = ctk.CTkLabel(
                row, text=display_name(var),
                font=ctk.CTkFont(size=12),
                text_color=COLORS["text"],
                anchor="w", width=150
            )
            # eingepasst wird der Name zuletzt (unten): reicht die Breite nicht, weicht er - sonst
            # wurde der WERT links beschnitten (5.670374e-08 erschien als "670374e-08")

            # Wert und Einheit für die Anzeige - beide aus DERSELBEN Einheit
            display_val, display_unit = self._display_values(var, val)
            has_unit = bool(display_unit)

            val_text = self._shown_text(display_val)

            # Unit Dropdown oder Platzhalter (rechts außen, vor Value)
            if has_unit and not isinstance(val, np.ndarray):
                stored = self.current_unit_values.get(var)
                is_difference = stored is not None and stored.original_unit == 'delta_K'
                compatible_units = list(dict.fromkeys(
                    pretty_unit(u) for u in get_compatible_units('delta_K' if is_difference else display_unit)))
                if display_unit not in compatible_units:
                    compatible_units = [display_unit] + list(compatible_units)

                unit_dropdown = ctk.CTkOptionMenu(
                    row,
                    values=compatible_units,
                    width=80,
                    height=24,
                    font=ctk.CTkFont(size=11),
                    fg_color=COLORS["bg_input"],
                    button_color=COLORS["bg_frame"],
                    button_hover_color=COLORS["accent"],
                    dropdown_fg_color=COLORS["bg_frame"],
                    dropdown_hover_color=COLORS["accent"],
                    text_color=COLORS["text"],
                    dropdown_text_color=COLORS["text"],
                    command=lambda u, v=var: self._on_unit_changed(v, u)
                )
                unit_dropdown.set(display_unit)
                unit_dropdown.pack(side="right", padx=2)
                self.unit_dropdowns[var] = unit_dropdown
            elif isinstance(val, np.ndarray) and UNITS_AVAILABLE:
                # Für Arrays: Zeige Einheit als Label (wenn bekannt), sonst "array"
                unit_label = ctk.CTkLabel(
                    row, text=display_unit if has_unit else "array",
                    font=ctk.CTkFont(size=11),
                    text_color=COLORS["accent"] if has_unit else COLORS["text_dim"],
                    width=80, anchor="center"
                )
                unit_label.pack(side="right", padx=2)
            elif (UNITS_AVAILABLE and not isinstance(val, np.ndarray)
                  and var in getattr(self, '_dimensionless_results', ())):
                # Dimensionslos: Zahl, %, ‰ oder g/kg (relative Feuchte, Wassergehalt, Wirkungsgrad)
                self.current_unit_values[var] = UnitValue.from_si_base(float(display_val), '')
                unit_dropdown = ctk.CTkOptionMenu(
                    row,
                    values=get_compatible_units(''),
                    width=80,
                    height=24,
                    font=ctk.CTkFont(size=11),
                    fg_color=COLORS["bg_input"],
                    button_color=COLORS["bg_frame"],
                    button_hover_color=COLORS["accent"],
                    dropdown_fg_color=COLORS["bg_frame"],
                    dropdown_hover_color=COLORS["accent"],
                    text_color=COLORS["text"],
                    dropdown_text_color=COLORS["text"],
                    command=lambda u, v=var: self._on_unit_changed(v, u)
                )
                unit_dropdown.set('-')
                unit_dropdown.pack(side="right", padx=2)
                self.unit_dropdowns[var] = unit_dropdown
            elif UNITS_AVAILABLE and not isinstance(val, np.ndarray):
                # Einheit unbekannt (z.B. Blatt ohne Einheiten): SI-Wert, keine Umrechnung
                ctk.CTkLabel(row, text="", width=80).pack(side="right", padx=2)

            # Value Label
            val_label = ctk.CTkLabel(
                row, text=val_text,
                font=ctk.CTkFont(size=12),
                text_color=COLORS["value"],
                anchor="e",
                width=120
            )
            val_label.pack(side="right", padx=5)
            self.value_labels[var] = val_label
            var_label.pack(side="left", padx=5)
            # zu schmale Spalte: Name in der Mitte kürzen, damit der Index bzw. das Ende lesbar bleibt
            var_label.full_name = display_name(var)
            var_label.bind("<Configure>", lambda event, label=var_label: self._fit_row_name(label))

            row_idx += 1
        self._fit_value_column()
        self._show_arrays(solution)

    @staticmethod
    def _series_text(values: np.ndarray) -> str:
        """Werte einer Parameterstudie in einer Zeile: [n× erster→letzter] (Reihenfolge der Studie)."""
        if np.all(np.isnan(values)):
            return f"[{len(values)}× nan]"
        finite = values[np.isfinite(values)]
        first, last = finite[0], finite[-1]
        text = f"[{len(values)}× {first:.4g}]" if np.all(finite == first) else f"[{len(values)}× {first:.4g}→{last:.4g}]"
        return text + (f" ({len(values) - finite.size}× nan)" if finite.size < len(values) else "")

    def _shown_text(self, display_value) -> str:
        """Text eines angezeigten Werts: eine Zahl bzw. die Zusammenfassung einer Parameterstudie."""
        return self._series_text(display_value) if isinstance(display_value, np.ndarray) else self._value_text(display_value)

    # === Reiter Arrays: Größen mit Index als Tabelle ===

    def _unit_choices(self, var: str, unit: str) -> list:
        """Wählbare Einheiten einer Größe zu ihrer Anzeige-Einheit (wie in der Ergebnisliste)."""
        if not UNITS_AVAILABLE or not unit:
            return []
        if unit == '-':
            return list(get_compatible_units(''))
        stored = self.current_unit_values.get(var)
        is_difference = stored is not None and stored.original_unit == 'delta_K'
        choices = list(dict.fromkeys(pretty_unit(u) for u in get_compatible_units('delta_K' if is_difference else unit)))
        return choices if unit in choices else [unit] + choices

    def _element_shown(self, var: str, value, unit: Optional[str] = None):
        """
        (Anzeige-Wert, Einheit) eines Elements: in der Anzeige-Einheit wie in der Ergebnisliste oder,
        wenn im Spaltenkopf eine andere gewählt wurde, aus dem SI-Wert der Lösung in dieser Einheit.
        """
        shown, own = self._display_values(var, value)
        if not own and var in getattr(self, '_dimensionless_results', ()):
            own = '-'
        if unit is None or unit == own:
            return shown, own
        stored = self.current_unit_values.get(var)
        if stored is not None and stored.original_unit == 'delta_K':
            return shown, own                                   # Differenzen nur in K
        convert = (lambda v: float(v)) if unit == '-' else (lambda v: self._si_to_unit(float(v), unit))
        if isinstance(value, np.ndarray):
            return np.array([convert(v) if np.isfinite(v) else np.nan for v in value]), unit
        return convert(value), unit

    def _array_column(self, name: str, solution: dict) -> 'array_table.Column':
        """Spalte der Tabelle für die Größe `name`: gemeinsame Einheit im Kopf, sonst je Zelle."""
        elements = self._array_fields[name]
        shown = {index: self._element_shown(var, solution[var]) for index, var in elements.items()}
        units = {unit for _, unit in shown.values()}
        if len(units) != 1:
            # Elemente mit verschiedenen Einheiten (jedes ist eine eigene Größe): Einheit in der Zelle
            return array_table.Column(name, "", {index: f"{self._shown_text(value)} {unit}".strip()
                                                 for index, (value, unit) in shown.items()})
        unit = units.pop()
        choices = self._unit_choices(next(iter(elements.values())), unit)
        chosen = self._array_units.get(name)
        if chosen in choices and chosen != unit:
            shown = {index: self._element_shown(var, solution[var], chosen) for index, var in elements.items()}
            unit = chosen
        return array_table.Column(name, unit, {index: self._shown_text(value) for index, (value, _) in shown.items()},
                                  choices)

    def _show_arrays(self, solution: dict):
        """
        Größen mit Index (x[1], x[2] ...) als Tabelle im Reiter Arrays: Zeilen = Index, Spalten = Größen,
        alphabetisch. Der Reiter erscheint nur, wenn es solche Größen gibt; in der Ergebnisliste steht
        dann ein Verweis. Wunsch des Nutzers 16.12.2026 ("damit hätte man einen besseren Überblick").
        """
        fields: Dict[str, Dict[int, str]] = {}
        for var in solution:
            parts = indexed_name(var)
            if parts is not None:
                fields.setdefault(display_name(parts[0]), {})[parts[1]] = var
        self._array_fields = fields
        self._array_units = {name: unit for name, unit in self._array_units.items() if name in fields}
        if not fields:
            self.arrays_hint.grid_remove()
            if self.arrays_tab is not None:
                if self.tab_view.get() == "Arrays":
                    self.tab_view.set("Results")
                # der Karteireiter nimmt seine Fläche nur aus der Anzeige - Tabelle und Fläche selbst entfernen
                # (ihre Zeichenflächen blieben sonst mit den Farben des alten Erscheinungsbilds bestehen)
                table, tab = self.array_table, self.arrays_tab
                self.arrays_tab = self.array_table = None
                self.tab_view.delete("Arrays")
                for widget in (table, tab):
                    try:
                        widget.destroy()
                    except tk.TclError:
                        pass
            return
        if self.arrays_tab is None:
            self.arrays_tab = self.tab_view.insert(1, "Arrays")
            self.arrays_tab.grid_columnconfigure(0, weight=1)
            self.arrays_tab.grid_rowconfigure(0, weight=1)
            self.array_table = array_table.ArrayTable(self.arrays_tab, COLORS, theme_color, on_unit=self.set_array_unit)
            self.array_table.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        names = sorted(fields, key=name_sort_key)
        indices = sorted({index for elements in fields.values() for index in elements})
        self.array_table.show([self._array_column(name, solution) for name in names], indices)
        count = sum(len(elements) for elements in fields.values())
        self.arrays_hint.configure(text=f"▸ {len(names)} indexed quantit{'y' if len(names) == 1 else 'ies'} "
                                        f"({count} values): tab Arrays")
        self.arrays_hint.grid()

    def show_arrays(self):
        """Wechselt zum Reiter Arrays (Klick auf den Verweis in der Ergebnisliste)."""
        if self.arrays_tab is not None:
            self.tab_view.set("Arrays")

    def set_array_unit(self, name: str, unit: str):
        """Andere Einheit für eine Spalte der Tabelle (Klick auf den Spaltenkopf): alle Elemente der Größe."""
        solution = (self._last_results_args or ({},))[0] or {}
        if self.array_table is None or name not in self._array_fields:
            return
        self._array_units[name] = unit
        self.array_table.update_column(self._array_column(name, solution))

    def _fit_value_column(self):
        """
        Breite der Wertespalte: so breit, wie der längste angezeigte Wert braucht (mindestens 60, höchstens
        die früher festen 120), für alle Zeilen gleich. Den Rest der Zeile erhält der Name - mit festen 120
        blieben ihm in der schmalen Liste 38 Pixel, auch wenn der Wert nur "5" hieß (C_pipe[1] ... [3]
        dreimal "C_pipe"). Nach einer anderen Einheit wird neu gemessen: der Wert wird nie beschnitten.
        """
        labels = [label for label in self.value_labels.values() if label.winfo_exists()]
        if not labels:
            return
        try:
            font = tkfont.Font(font=labels[0]._label.cget("font"))
            scaling = labels[0]._get_widget_scaling() or 1.0
            needed = max(font.measure(str(label.cget("text"))) for label in labels) / scaling + 12
            width = int(min(120, max(60, needed)))
            for label in labels:
                if int(label.cget("width")) != width:
                    label.configure(width=width)
        except (tk.TclError, AttributeError, ValueError):
            pass

    def _on_unit_changed(self, var: str, new_unit: str):
        """Aktualisiert den angezeigten Wert bei Einheitenänderung."""
        if var not in self.current_unit_values or var not in self.value_labels:
            return

        unit_value = self.current_unit_values[var]
        try:
            # Eine Quelle für alle Größen: der SI-Wert der Lösung. Der gespeicherte UnitValue einer
            # variierten Größe (VARY x = a .. b Einheit) ist ihre untere Grenze - die Auswahl
            # zeigte dann die Grenze statt des Optimums. Temperaturdifferenzen ohne Nullpunkt.
            solution = (self._last_results_args or ({},))[0] or {}
            value_si = solution.get(var)
            is_difference = (getattr(unit_value, '_calc_unit', '') == 'delta_K'
                             or 'delta' in (unit_value.original_unit or '').lower())
            if value_si is not None and np.ndim(value_si) == 0 and not is_difference:
                new_val = float(value_si) if new_unit == '-' else self._si_to_unit(float(value_si), new_unit)
            elif new_unit == '-':
                # Konvertiere zum neuen Unit ('-' = dimensionslose Zahl)
                new_val = unit_value.to('dimensionless')
            else:
                new_val = unit_value.to(new_unit)

            self.value_labels[var].configure(text=self._value_text(new_val))
            self._fit_value_column()
        except Exception as e:
            print(f"Unit conversion error for {var}: {e}")

    def _show_error(self, message: str, status_text: str = "● ERROR",
                    status_color: Optional[str] = None):
        """Zeigt eine Fehlermeldung im Results Tab an (Info-Zeile, umbrechend)."""
        message = readable(message or "")  # _kw_lambda -> lambda, EQUILIBRIUM-Gleichungen als Anweisung
        self._full_message = message       # ungekürzt für den PDF-Export
        self.result_status_label.configure(text=status_text,
                                           text_color=status_color or COLORS["error"])
        if len(message) > 1000:
            message = message[:997] + "..."
        self.info_label.configure(text=message, text_color=COLORS["error"], wraplength=420)

    def _clear_last_solution(self):
        """Verwirft die letzte Lösung (Plot darf keine alten Daten zeigen)."""
        self.last_solution = None
        self.last_sweep_vars = {}
        self.last_analysis = None

    def clear_all(self):
        """Löscht alle Eingaben und Ausgaben (rückgängig machbar per Undo)."""
        if self._solving:
            return
        self.equations_text.delete("1.0", "end")
        self.clear_results()
        self._clear_last_solution()
        self.status_label.configure(text="Ready")

    # === Dialoge ===

    def show_settings(self):
        """
        Settings-Dialog: links Schrift und Anzeige-Einheiten (wirken sofort), rechts die Einstellungen
        des Lösers - Genauigkeit und Zeitlimits (gelten ab dem nächsten Solve, nur für die Sitzung).
        """
        dialog = ctk.CTkToplevel(self)
        dialog.title("Settings")
        dialog.geometry("740x560")
        dialog.transient(self)
        dialog.grab_set()
        columns = ctk.CTkFrame(dialog, fg_color="transparent")
        columns.pack(fill="both", expand=True)
        left = ctk.CTkFrame(columns, fg_color="transparent", width=360)
        left.pack(side="left", fill="both", expand=True)
        right = ctk.CTkFrame(columns, fg_color="transparent", width=360)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # Font Size
        ctk.CTkLabel(left, text="Font Size:", font=ctk.CTkFont(size=13)).pack(pady=(15, 5))

        font_slider = ctk.CTkSlider(left, from_=FONT_SIZE_MIN, to=FONT_SIZE_MAX,
                                     number_of_steps=(FONT_SIZE_MAX - FONT_SIZE_MIN) // 2,
                                     command=lambda v: self.set_font_size(int(v)))
        font_slider.set(self.font_size)
        font_slider.pack(pady=5, padx=20, fill="x")

        # Separator
        separator = ctk.CTkFrame(left, height=2, fg_color=COLORS["bg_frame"])
        separator.pack(fill="x", padx=20, pady=15)

        # Temperature Display Unit
        ctk.CTkLabel(left, text="Temperature Display:", font=ctk.CTkFont(size=13)).pack(pady=(5, 10))

        temp_unit_frame = ctk.CTkFrame(left, fg_color="transparent")
        temp_unit_frame.pack(padx=20, anchor="w")

        temp_radio_k = ctk.CTkRadioButton(
            temp_unit_frame,
            text="Kelvin (K)",
            variable=self.temp_display_unit,
            value="K",
            font=ctk.CTkFont(size=12),
            fg_color=COLORS["accent"]
        )
        temp_radio_k.pack(side="left", padx=(0, 20))

        temp_radio_c = ctk.CTkRadioButton(
            temp_unit_frame,
            text="Celsius (°C)",
            variable=self.temp_display_unit,
            value="degC",
            font=ctk.CTkFont(size=12),
            fg_color=COLORS["accent"]
        )
        temp_radio_c.pack(side="left")

        ctk.CTkLabel(
            left,
            text="Default unit for temperature results\n(can still be changed per variable)",
            font=ctk.CTkFont(size=10),
            text_color=COLORS["text_dim"],
            justify="left"
        ).pack(padx=40, anchor="w", pady=(2, 0))

        # Separator
        separator2 = ctk.CTkFrame(left, height=2, fg_color=COLORS["bg_frame"])
        separator2.pack(fill="x", padx=20, pady=15)

        # Pressure Display Unit
        ctk.CTkLabel(left, text="Pressure Display:", font=ctk.CTkFont(size=13)).pack(pady=(5, 10))

        pressure_unit_frame = ctk.CTkFrame(left, fg_color="transparent")
        pressure_unit_frame.pack(padx=20, anchor="w")

        ctk.CTkRadioButton(
            pressure_unit_frame, text="Pa", variable=self.pressure_display_unit,
            value="Pa", font=ctk.CTkFont(size=12), fg_color=COLORS["accent"]
        ).pack(side="left", padx=(0, 20))

        ctk.CTkRadioButton(
            pressure_unit_frame, text="bar", variable=self.pressure_display_unit,
            value="bar", font=ctk.CTkFont(size=12), fg_color=COLORS["accent"]
        ).pack(side="left")

        # Energy Display Unit
        ctk.CTkLabel(left, text="Energy Display:", font=ctk.CTkFont(size=13)).pack(pady=(15, 10))

        energy_unit_frame = ctk.CTkFrame(left, fg_color="transparent")
        energy_unit_frame.pack(padx=20, anchor="w")

        ctk.CTkRadioButton(
            energy_unit_frame, text="J (J/kg, J/(kg·K))", variable=self.energy_display_unit,
            value="J", font=ctk.CTkFont(size=12), fg_color=COLORS["accent"]
        ).pack(side="left", padx=(0, 20))

        ctk.CTkRadioButton(
            energy_unit_frame, text="kJ (kJ/kg, kJ/(kg·K))", variable=self.energy_display_unit,
            value="kJ", font=ctk.CTkFont(size=12), fg_color=COLORS["accent"]
        ).pack(side="left")

        # Power Display Unit
        ctk.CTkLabel(left, text="Power Display:", font=ctk.CTkFont(size=13)).pack(pady=(15, 10))

        power_unit_frame = ctk.CTkFrame(left, fg_color="transparent")
        power_unit_frame.pack(padx=20, anchor="w")

        ctk.CTkRadioButton(
            power_unit_frame, text="W", variable=self.power_display_unit,
            value="W", font=ctk.CTkFont(size=12), fg_color=COLORS["accent"]
        ).pack(side="left", padx=(0, 20))

        ctk.CTkRadioButton(
            power_unit_frame, text="kW", variable=self.power_display_unit,
            value="kW", font=ctk.CTkFont(size=12), fg_color=COLORS["accent"]
        ).pack(side="left")

        # --- Solver: Genauigkeit und Zeitlimits ---
        ctk.CTkLabel(right, text="Solver:", font=ctk.CTkFont(size=13)).pack(pady=(15, 10))
        table = ctk.CTkFrame(right, fg_color="transparent")
        table.pack(padx=20, anchor="w")
        note = ctk.CTkLabel(right, text=SOLVER_SETTINGS_NOTE, font=ctk.CTkFont(size=10),
                            text_color=COLORS["text_dim"], justify="left", wraplength=310)
        entries = {}

        def shown_value(key):
            return f"{solver_setting(key):g}"

        def apply_entry(key):
            """Übernimmt die Eingabe; eine unzulässige bleibt rot stehen, der bisherige Wert gilt weiter."""
            if not entries[key].winfo_exists():
                return
            error = set_solver_setting(key, entries[key].get())
            entries[key].configure(text_color=COLORS["error"] if error else COLORS["text"])
            note.configure(text=error or SOLVER_SETTINGS_NOTE,
                           text_color=COLORS["error"] if error else COLORS["text_dim"])
            if not error:
                entries[key].delete(0, "end")
                entries[key].insert(0, shown_value(key))

        def defaults():
            reset_solver_settings()
            for key, entry in entries.items():
                entry.delete(0, "end")
                entry.insert(0, shown_value(key))
                entry.configure(text_color=COLORS["text"])
            note.configure(text=SOLVER_SETTINGS_NOTE, text_color=COLORS["text_dim"])

        for index, (key, label, _, _, (low, high), default, unit) in enumerate(solver_setting_rows()):
            ctk.CTkLabel(table, text=f"{label}:", font=ctk.CTkFont(size=12), anchor="w").grid(
                row=2 * index, column=0, sticky="w", padx=(0, 10), pady=(6, 0))
            entry = ctk.CTkEntry(table, width=90)
            entry.insert(0, shown_value(key))
            entry.grid(row=2 * index, column=1, pady=(6, 0))
            entry.bind("<Return>", lambda event, k=key: apply_entry(k))
            entry.bind("<FocusOut>", lambda event, k=key: apply_entry(k))
            entries[key] = entry
            ctk.CTkLabel(table, text=unit, font=ctk.CTkFont(size=12)).grid(row=2 * index, column=2, padx=(6, 0),
                                                                           pady=(6, 0))
            ctk.CTkLabel(table, text=f"default {default:g}, allowed {low:g} ... {high:g}",
                         font=ctk.CTkFont(size=10), text_color=COLORS["text_dim"], anchor="w").grid(
                row=2 * index + 1, column=0, columnspan=3, sticky="w")
        dialog.solver_entries = entries              # für Tests
        ctk.CTkButton(right, text="Defaults", width=90, fg_color=COLORS["bg_frame"], text_color=COLORS["text"],
                      command=defaults).pack(padx=20, pady=(12, 8), anchor="w")
        note.pack(padx=20, anchor="w", pady=(4, 0))

        def close():
            for key in entries:                      # eine noch nicht bestätigte Eingabe übernehmen
                apply_entry(key)
            dialog.destroy()

        dialog.protocol("WM_DELETE_WINDOW", close)
        # Close Button
        ctk.CTkButton(dialog, text="Close", command=close).pack(pady=(8, 16))

    def show_initial_values_dialog(self):
        """Zeigt Dialog für manuelle Startwerte mit Einheiten-Anzeige."""
        if not self.known_variables:
            messagebox.showinfo("Initial Values", "Please run Solve first to detect variables.")
            return
        # Aktuellen Stand des Blocks {$Startwerte ... $} lesen (auch von Hand geändert)
        try:
            block_entries = start_value_entries(self.equations_text.get("1.0", "end-1c"))
        except Exception as exc:
            messagebox.showerror("Initial Values", str(exc))
            return
        self.manual_initial_values = {name: value for name, (value, _) in block_entries.items()}

        dialog = ctk.CTkToplevel(self)
        dialog.title("Initial Values")
        dialog.geometry("600x550")
        dialog.transient(self)
        dialog.grab_set()

        # Info
        ctk.CTkLabel(
            dialog,
            text="Initial values in SI units (K, Pa, J/kg, ...) or with unit (15 °C, 2 bar).\n"
                 "Grey values are automatic and are not stored; type a value to override.\n"
                 "OK writes the values into the sheet as block {$Startwerte ... $} (saved with the file).",
            font=ctk.CTkFont(size=12),
            text_color=COLORS["text_dim"]
        ).pack(pady=10)

        # Header Row
        header_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        header_frame.pack(fill="x", padx=10, pady=(0, 5))
        ctk.CTkLabel(header_frame, text="Variable", width=120, anchor="w",
                    font=ctk.CTkFont(weight="bold")).pack(side="left")
        ctk.CTkLabel(header_frame, text="Initial Value", width=110, anchor="w",
                    font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkLabel(header_frame, text="Unit", width=100, anchor="w",
                    font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)
        ctk.CTkLabel(header_frame, text="Status", width=80, anchor="w",
                    font=ctk.CTkFont(weight="bold")).pack(side="left", padx=5)

        # Scrollable Frame für Variablen
        scroll_frame = ctk.CTkScrollableFrame(dialog, fg_color="transparent")
        scroll_frame.pack(fill="both", expand=True, padx=10, pady=5)

        # Sammle alle Variablen (bekannte + ungelöste)
        all_vars = set(self.known_variables)

        # Hole abgeleitete Einheiten (falls vorhanden)
        inferred_units = getattr(self, 'inferred_units', {})

        # Hole gelöste Variablen
        solved_vars = set(self.last_solution.keys()) if self.last_solution else set()

        entries = {}
        units_of = {}     # Einheit je Variable (None = unbekannt)
        auto_texts = {}   # automatisch (grau) eingetragener Text je Variable
        shown_texts = {}  # angezeigter Text gespeicherter Startwerte (unverändert -> Blockzeile bleibt)

        for var in sorted(all_vars, key=name_sort_key):
            row = ctk.CTkFrame(scroll_frame, fg_color="transparent")
            row.pack(fill="x", pady=2)

            # Variable name
            ctk.CTkLabel(row, text=f"{display_name(var)}:", width=120, anchor="w").pack(side="left")

            # Initial value entry
            entry = ctk.CTkEntry(row, width=100)
            entry.pack(side="left", padx=5)

            # Einheit (SI-Recheneinheit, nur Anzeige)
            unit = inferred_units.get(var)
            if unit is None and var in self.current_unit_values:
                unit = self.current_unit_values[var].calc_unit
            units_of[var] = unit

            # Bestimme Standardwert
            if var in self.manual_initial_values:
                shown_texts[var] = f"{self.manual_initial_values[var]:.10g}"
                entry.insert(0, shown_texts[var])
            elif unit is not None:
                # Zeige automatischen Startwert basierend auf Einheit (grau).
                # Wird beim OK NICHT als manueller Wert übernommen.
                auto_value = getattr(self, 'auto_initial_values', {}).get(var, get_initial_from_unit(unit))
                auto_texts[var] = f"{auto_value:.6g}"
                entry.insert(0, auto_texts[var])
                entry.configure(text_color=COLORS["text_dim"])

            # Sobald der Benutzer tippt, normale Textfarbe
            entry.bind("<Key>", lambda e, ent=entry: ent.configure(text_color=COLORS["text"]))
            entries[var] = entry

            unit_text = self._si_unit_text(unit)
            ctk.CTkLabel(row, text=unit_text, width=100, anchor="w",
                         text_color=COLORS["accent"]).pack(side="left", padx=5)

            # Status indicator
            if var in solved_vars:
                status_text = "solved"
                status_color = COLORS["success"]
            else:
                status_text = "unsolved"
                status_color = COLORS["warning"]

            ctk.CTkLabel(row, text=status_text, width=80, anchor="w",
                        text_color=status_color).pack(side="left", padx=5)

        # Buttons
        btn_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_frame.pack(fill="x", padx=10, pady=10)

        def apply_values():
            # Erst vollständig validieren, dann übernehmen (bei Fehler bleiben
            # die bisherigen Startwerte erhalten)
            new_values = {}
            lines = []
            for var, entry in entries.items():
                val_str = entry.get().strip()
                # Leere Felder und unveränderte automatische (graue) Werte sind
                # KEINE manuellen Startwerte - sonst würden sie eingefroren
                if not val_str or val_str == auto_texts.get(var):
                    continue
                if val_str == shown_texts.get(var) and var in block_entries:
                    # Unverändert: Angabe im Blatt bleibt wie geschrieben (15 °C)
                    new_values[var], line = block_entries[var]
                    lines.append(line)
                    continue
                try:
                    _, new_values[var] = parse_start_value(f"{display_name(var)} = {val_str}")
                except Exception:
                    messagebox.showerror("Error", f"Invalid value for {display_name(var)}: '{val_str}'")
                    return
                lines.append(self._start_value_line(var, val_str, new_values[var], units_of.get(var)))
            # Startwerte im Block für Namen, die gerade nicht im Dialog stehen, bleiben
            for var, (value, line) in block_entries.items():
                if var not in entries:
                    new_values[var] = value
                    lines.append(line)

            self.manual_initial_values = new_values
            self._write_start_values_block(lines)
            dialog.destroy()
            self.status_label.configure(text=f"{len(self.manual_initial_values)} initial values set")

        def clear_all():
            auto_texts.clear()
            for e in entries.values():
                e.delete(0, "end")
                e.configure(text_color=COLORS["text"])

        def auto_fill():
            """Füllt alle leeren Felder mit automatischen Werten basierend auf Einheiten."""
            for var, entry in entries.items():
                if not entry.get().strip() and units_of.get(var) is not None:
                    auto_value = getattr(self, 'auto_initial_values', {}).get(
                        var, get_initial_from_unit(units_of[var]))
                    auto_texts[var] = f"{auto_value:.6g}"
                    entry.insert(0, auto_texts[var])
                    entry.configure(text_color=COLORS["text_dim"])

        ctk.CTkButton(btn_frame, text="Clear All", command=clear_all).pack(side="left")
        ctk.CTkButton(btn_frame, text="Auto-Fill", command=auto_fill,
                     fg_color=COLORS["accent"]).pack(side="left", padx=5)
        ctk.CTkButton(btn_frame, text="Cancel", command=dialog.destroy).pack(side="right", padx=5)
        ctk.CTkButton(btn_frame, text="OK", command=apply_values).pack(side="right")

    @staticmethod
    def _si_unit_text(unit: Optional[str]) -> str:
        """
        Einheit der SI-Zahlen im Dialog Initial Values. Die abgeleitete Einheit einer Größe kann ein
        Anzeige-Label sein (kW, bar, kJ/kg, %): neben dem SI-Startwert 100000 stand "kW". Gezeigt
        wird die Einheit, in der die Zahl gilt (W, Pa, J/kg, -); "???" ohne bekannte Einheit.
        """
        if unit is None:
            return "???"
        if not unit or unit == 'dimensionless':
            return "-"
        try:
            from units import ureg, normalize_unit, angle_exponent
            unit_value = UnitValue.from_input(1.0, unit)
            if scale_origin(unit):
                return 'K'                              # °C/°F: die Zahl ist Kelvin
            if unit_value.calc_value == 1.0:
                return pretty_unit(unit)                # bereits die SI-Einheit
            calc = (unit_value.calc_unit or '').strip()
            if calc in ('%', '‰', '', 'dimensionless'):
                return "-"
            if angle_exponent(unit) and calc == unit.strip():
                return pretty_unit(re.sub(r'\bdeg\b', 'rad', calc))
            if ' ' not in calc:
                return pretty_unit(calc)
            quantity = ureg.Quantity(1.0, normalize_unit(unit))
            for label in ('J/mol', 'J/(mol*K)', 'kg/mol', 'mol/s', 'C/mol', 'A/m^2', 'J/m^2', 'J/m^3', 'J/m'):
                if quantity.dimensionality == ureg.Quantity(1.0, label).dimensionality:
                    return pretty_unit(label)           # kohärente SI-Einheit mit eigenem Zeichen
            # sonst: SI-Basiseinheiten
            base = format(quantity.to_base_units().units, '~')
            return base.replace(' ', '').replace('**', '^')
        except Exception:
            return pretty_unit(unit)

    @staticmethod
    def _start_value_line(var: str, val_str: str, value: float, unit: Optional[str]) -> str:
        """
        Zeile im Startwerte-Block: mit Einheit eingetippte Werte bleiben wie
        eingegeben (15 °C), reine Zahlen sind SI und erhalten die SI-Einheit
        zur Lesbarkeit - nur wenn sie beim Wiedereinlesen denselben Wert ergibt.
        """
        name = display_name(var)
        try:
            float(val_str)
        except ValueError:
            return f"{name} = {val_str}"
        if unit:
            line = f"{name} = {value:.10g} {pretty_unit(unit.replace('delta_K', 'K'))}"
            try:
                if math.isclose(parse_start_value(line)[1], value, rel_tol=1e-9, abs_tol=1e-300):
                    return line
            except Exception:
                pass
        return f"{name} = {value:.10g}"

    def _write_start_values_block(self, lines: List[str]) -> None:
        """
        Schreibt den Block {$Startwerte ... $} ins Blatt (ersetzt, ergänzt am Ende
        oder entfernt ihn) - als EIN Undo-Schritt, der Rest des Texts bleibt unberührt.
        """
        text = self.equations_text.get("1.0", "end-1c")
        start, end, new = start_values_edit(text, lines)
        if text[start:end] == new:
            return

        def index(pos: int) -> str:
            line = text.count('\n', 0, pos) + 1
            return f"{line}.{pos - (text.rfind(chr(10), 0, pos) + 1)}"

        textbox = self.equations_text._textbox
        textbox.configure(autoseparators=False)
        try:
            textbox.edit_separator()
            start_index, end_index = index(start), index(end)
            if end > start:
                textbox.delete(start_index, end_index)
            if new:
                textbox.insert(start_index, new)
            textbox.edit_separator()
        finally:
            textbox.configure(autoseparators=True)

    def show_plot_dialog(self, multi: bool = True):
        """
        Plot-Dialog für Parameterstudien.

        multi=True  (New Plot Window): mehrere Y-Variablen, Titel, Gitter/Marker/Legende
        multi=False (Quick Plot X-Y):  eine X- und eine Y-Variable
        Daten und Achsen in den Anzeige-Einheiten (z.B. °C, bar).
        """
        if not MATPLOTLIB_AVAILABLE:
            messagebox.showerror("Error", "matplotlib not available")
            return

        if self.last_solution is None:
            messagebox.showinfo("Plot", "Please run Solve first.")
            return

        has_arrays = any(isinstance(v, np.ndarray) for v in self.last_solution.values())
        if not has_arrays:
            messagebox.showinfo("Plot", "Plot requires parametric study with vector data.")
            return

        # Größen der Parameterstudie zuerst (Reihenfolge im Blatt, Vorauswahl x-Achse), dann die übrigen
        arrays = [k for k, v in self.last_solution.items() if isinstance(v, np.ndarray)]
        sweeps = [k for k in getattr(self, 'last_sweep_vars', {}) if k in arrays]
        array_vars = sweeps + sorted((k for k in arrays if k not in sweeps), key=name_sort_key)
        shown_names = {display_name(v): v for v in array_vars}  # Anzeige -> intern

        dialog = ctk.CTkToplevel(self)
        dialog.title("New Plot" if multi else "Quick Plot X-Y")
        dialog.geometry("420x620" if multi else "400x400")
        dialog.transient(self)
        dialog.grab_set()

        # X-Achse
        ctk.CTkLabel(dialog, text="X-Axis:", font=ctk.CTkFont(size=13)).pack(pady=(20, 5))
        x_var = ctk.StringVar(value=display_name(array_vars[0]))
        x_combo = ctk.CTkComboBox(dialog, variable=x_var, values=list(shown_names), width=220)
        x_combo.pack()

        y_checks = {}
        y_var = ctk.StringVar(value=display_name(array_vars[1] if len(array_vars) > 1 else array_vars[0]))
        if multi:
            # Mehrere Y-Variablen per Checkbox
            ctk.CTkLabel(dialog, text="Y-Axis (one or more):", font=ctk.CTkFont(size=13)).pack(pady=(15, 5))
            y_frame = ctk.CTkScrollableFrame(dialog, width=260, height=180)
            y_frame.pack()
            for index, name in enumerate(shown_names):
                var = ctk.BooleanVar(value=(index == 1 or len(shown_names) == 1))
                ctk.CTkCheckBox(y_frame, text=name, variable=var).pack(anchor="w", pady=2)
                y_checks[name] = var
            ctk.CTkLabel(dialog, text="Title (optional):", font=ctk.CTkFont(size=13)).pack(pady=(15, 5))
            title_entry = ctk.CTkEntry(dialog, width=260)
            title_entry.pack()
        else:
            ctk.CTkLabel(dialog, text="Y-Axis:", font=ctk.CTkFont(size=13)).pack(pady=(20, 5))
            ctk.CTkComboBox(dialog, variable=y_var, values=list(shown_names), width=220).pack()
            title_entry = None

        # Optionen
        options = ctk.CTkFrame(dialog, fg_color="transparent")
        options.pack(pady=15)
        grid_var = ctk.BooleanVar(value=True)
        marker_var = ctk.BooleanVar(value=False)
        legend_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(options, text="Grid", variable=grid_var).pack(side="left", padx=5)
        if multi:
            ctk.CTkCheckBox(options, text="Markers", variable=marker_var).pack(side="left", padx=5)
            ctk.CTkCheckBox(options, text="Legend", variable=legend_var).pack(side="left", padx=5)

        def create_plot():
            x_name = shown_names.get(x_var.get())
            if multi:
                y_names = [shown_names[n] for n, v in y_checks.items() if v.get()]
            else:
                y_names = [shown_names[y_var.get()]] if y_var.get() in shown_names else []
            if not x_name or not y_names:
                return

            # Daten in Anzeige-Einheiten (z.B. °C statt K), Achsen mit Einheit
            x_data, x_unit = self._display_values(x_name, self.last_solution[x_name])
            series = []
            units = set()
            for name in y_names:
                y_data, y_unit = self._display_values(name, self.last_solution[name])
                units.add(y_unit)
                label = display_name(name) + (f" [{y_unit}]" if y_unit else "")
                series.append((label, y_data))
            x_label = display_name(x_name) + (f" [{x_unit}]" if x_unit else "")
            if len(series) == 1:
                y_label = series[0][0]
            elif len(units) == 1 and next(iter(units)):
                y_label = f"[{next(iter(units))}]"
            else:
                y_label = ""
            title = title_entry.get().strip() if title_entry is not None else ""
            if not title:
                title = f"{', '.join(display_name(n) for n in y_names)} vs {display_name(x_name)}"

            self._create_plot_window(x_data, series, x_label, y_label, title, grid_var.get(),
                                     legend_var.get() and len(series) > 1, marker_var.get())
            dialog.destroy()

        ctk.CTkButton(dialog, text="Plot", command=create_plot).pack(pady=10)

    def show_quick_plot_dialog(self):
        """Vereinfachter Plot-Dialog (eine X- und eine Y-Variable)."""
        self.show_plot_dialog(multi=False)

    def _create_plot_window(self, x_data, y_data_list, x_label="", y_label="", title="",
                            show_grid=True, show_legend=True, show_markers=False):
        """Erstellt ein Plot-Fenster."""
        if not MATPLOTLIB_AVAILABLE:
            return

        plot_window = ctk.CTkToplevel(self)
        plot_window.title(f"Plot: {title}" if title else "Plot")
        plot_window.geometry("800x600")

        fig = Figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111)

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        marker = 'o' if show_markers else None

        for i, (name, y_data) in enumerate(y_data_list):
            ax.plot(x_data, y_data, label=name, color=colors[i % len(colors)], marker=marker, markersize=4)

        if x_label:
            ax.set_xlabel(x_label)
        if y_label:
            ax.set_ylabel(y_label)
        if title:
            ax.set_title(title)
        if show_grid:
            ax.grid(True, linestyle='--', alpha=0.7)
        if show_legend and len(y_data_list) > 1:
            ax.legend()

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=plot_window)
        canvas.draw()

        # Toolbar
        toolbar_frame = ctk.CTkFrame(plot_window, fg_color="transparent")
        toolbar_frame.pack(side="top", fill="x")
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()

        canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def show_function_help(self):
        """Zeigt Funktions-Hilfe."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Function Reference")
        dialog.geometry("700x750")

        text = ctk.CTkTextbox(dialog, font=ctk.CTkFont(family="Courier", size=11))
        text.pack(fill="both", expand=True, padx=10, pady=10)

        insert_segments(text, function_help_segments(), size=11)
        text.configure(state="disabled")
        return dialog

    def show_fluid_help(self):
        """Zeigt Fluid-Liste."""
        dialog = ctk.CTkToplevel(self)
        dialog.title("Available Fluids")
        dialog.geometry("620x600")

        text = ctk.CTkTextbox(dialog, font=ctk.CTkFont(family="Courier", size=11))
        text.pack(fill="both", expand=True, padx=10, pady=10)

        help_text = fluid_help_text()
        text.insert("1.0", help_text)
        text.configure(state="disabled")

    def _insert_example(self):
        """
        Ersetzt das Blatt durch das Beispielblatt - bei ungespeicherten Gleichungen nach Rückfrage.
        Das Beispiel ist ein neues Blatt ohne Dateinamen: Save überschriebe sonst die zuvor
        geöffnete Datei mit dem Beispiel.
        """
        if self._solving or not self._confirm_discard("example"):
            return
        if THERMO_AVAILABLE:
            example = '''"HVAC Equation Solver - Example"
"Internal units (SI): T[K], p[Pa], h[J/kg], s[J/(kg*K)]"

{--- Example 1: Water/Steam ---}
T_1 = 150 °C
p_1 = 5 bar
h_1 = enthalpy(water, T=T_1, p=p_1)
s_1 = entropy(water, T=T_1, p=p_1)

{Saturated steam at same pressure}
x_sat = 1
T_sat = temperature(water, p=p_1, x=x_sat)
h_sat = enthalpy(water, p=p_1, x=x_sat)

{--- Example 2: Humid Air ---}
T_air = 25 °C
rh = 0.6
p_tot = 1 bar

h_air = HumidAir(h, T=T_air, rh=rh, p_tot=p_tot)
w = HumidAir(w, T=T_air, rh=rh, p_tot=p_tot)
T_dp = HumidAir(T_dp, T=T_air, rh=rh, p_tot=p_tot)
T_wb = HumidAir(T_wb, T=T_air, rh=rh, p_tot=p_tot)

{--- Example 3: Thermal Radiation ---}
T_surface = 500 °C
epsilon = 0.85
A = 2 m^2

{Stefan-Boltzmann radiation; sigma# is a constant of the program (button Constants)}
Q_rad = epsilon * sigma# * A * T_surface^4

{Peak wavelength (Wien's law)}
lambda_max = Wien(T_surface)

{--- Example 4: Heating curve and heat output ---}
T_a = -10 °C
{The heating curve holds for numbers in °C: value() and quantity()}
T_VL = quantity(20 + 1.5*(20 - value(T_a, °C)), °C)
sigma_w = 20 K              {temperature spread: differences always in K}
T_RL = T_VL - sigma_w
m_dot_w = 0.5 kg/s
c_w = 4.19 kJ/(kg*K)
Q_dot_H = m_dot_w*c_w*(T_VL - T_RL)

{--- Example 5: Pipe flow, laminar or turbulent (IF) ---}
v_m = 1.5 m/s
d_i = 20 mm
nu_w = 1.0E-6 m^2/s
lambda_w = 0.6 W/(m*K)
Pr_w = 7
Re = v_m*d_i/nu_w
Nu = IF(Re, 2300, 3.66, 3.66, 0.023*Re^0.8*Pr_w^0.4)   {laminar below 2300}
alpha_i = Nu*lambda_w/d_i

{--- Example 6: Economic insulation thickness (optimisation) ---}
MINIMIZE K_tot VARY s_ins = 0.01 .. 0.4 m
lambda_ins = 0.035 W/(m*K)
R_wall = 0.5 m^2*K/W        {wall without insulation}
dT_m = 15 K                 {mean temperature difference, heating season}
t_H = 5000 h                {heating hours per year}
k_E = 0.10                  {energy price per kWh}
k_ins = 120                 {insulation price per m3}
a_n = 0.08                  {annuity factor per year}
U = 1/(R_wall + s_ins/lambda_ins)
Q_a = U*dT_m*t_H            {heat loss per m2 and year}
K_E = k_E*value(Q_a, kWh/m^2)
K_ins = a_n*k_ins*value(s_ins, m)
K_tot = K_E + K_ins         {annual cost per m2}

{--- Example 7: Refrigeration cycle NH3, reference state IIR ---}
REFERENCE R717 IIR          {h = 200 kJ/kg, s = 1 kJ/(kg*K): sat. liquid 0 °C}
T_0 = -10 °C                {evaporation}
T_c = 35 °C                 {condensation}
h_r1 = enthalpy(R717, T=T_0, x=1)
s_r1 = entropy(R717, T=T_0, x=1)
p_c = pressure(R717, T=T_c, x=0)
h_r2s = enthalpy(R717, p=p_c, s=s_r1)
h_r3 = enthalpy(R717, T=T_c, x=0)
EER = (h_r1 - h_r3)/(h_r2s - h_r1)
EER_C*(T_c - T_0) = T_0     {Carnot in kelvin, also implicit}

{--- Example 8: Ideal gases (NASA data, prefix IG:) ---}
{Heating value of methane: CH4 + 2 O2 -> CO2 + 2 H2O (vapour)}
T_ref = 25 °C
p_ref = 1 bar
M_CH4 = molarmass(IG:CH4)
h_CH4 = enthalpy(IG:CH4, T=T_ref)*M_CH4      {molar: J/mol}
h_O2 = enthalpy(IG:O2, T=T_ref)*molarmass(IG:O2)
h_CO2 = enthalpy(IG:CO2, T=T_ref)*molarmass(IG:CO2)
h_H2O = enthalpy(IG:H2O, T=T_ref)*molarmass(IG:H2O)
H_u = -(h_CO2 + 2*h_H2O - h_CH4 - 2*h_O2)/M_CH4
{Fuel cell H2 + 1/2 O2 -> H2O (liquid): reversible cell voltage}
F = 96485.33212 C/mol       {Faraday constant}
g_H2O = gibbs(IG:H2O(L), T=T_ref, p=p_ref)*molarmass(IG:H2O(L))
g_H2 = gibbs(IG:H2, T=T_ref, p=p_ref)*molarmass(IG:H2)
g_O2 = gibbs(IG:O2, T=T_ref, p=p_ref)*molarmass(IG:O2)
E_0 = -(g_H2O - g_H2 - 0.5*g_O2)/(2*F)
{Steam reformer: chemical equilibrium at 750 °C (Gibbs minimisation)}
n_CH4_R = 1 mol
n_H2O_R = 3 mol              {steam to carbon ratio 3}
EQUILIBRIUM T=750 °C, p=p_ref
  IN  IG:CH4 = n_CH4_R, IG:H2O = n_H2O_R
  OUT IG:CH4 = n_CH4_eq, IG:H2O = n_H2O_eq, IG:CO = n_CO_eq, IG:CO2 = n_CO2_eq, IG:H2 = n_H2_eq
X_CH4 = 1 - n_CH4_eq/n_CH4_R   {methane conversion}

{--- Example 9: Heat transfer functions (button Functions above) ---}
{Pipe of example 5 with the correlation of the VDI Heat Atlas: all flow regimes, entrance effect}
L_pipe = 4 m
Nu_pipe = Nusselt(pipe, Re=Re, Pr=Pr_w, d=d_i, L=L_pipe)
alpha_pipe = Nu_pipe*lambda_w/d_i
{Counterflow heat exchanger, NTU method: effectiveness and heat flow}
C_dot_h = 2 kW/K             {capacity rates C_dot = m_dot*c_p of the hot and the cold stream}
C_dot_c = 4 kW/K
UA = 5 kW/K                  {overall conductance U*A}
T_h_in = 90 °C
T_c_in = 20 °C
C_dot_min = min(C_dot_h, C_dot_c)
C_dot_max = max(C_dot_h, C_dot_c)
C_star = C_dot_min/C_dot_max
NTU = UA/C_dot_min
eps_hx = Effectiveness(counterflow, NTU=NTU, C=C_star)
Q_dot_hx = eps_hx*C_dot_min*(T_h_in - T_c_in)
{The same streams in cross flow, LMTD method: correction factor in Q_dot = U*A*dT_log*F}
F_cross = CorrectionFactor(crossflow_unmixed, NTU=NTU, C=C_star)
{View factor from the floor to the ceiling of a room 5 m x 4 m, height 2.6 m}
phi_fc = ViewFactor(rectangles_parallel, x=5 m, y=4 m, L=2.6 m)

{--- Example 10: Pipe network - indexed quantities, FOR and a function of the sheet ---}
{Pressure drop dp = C*V_dot^2 with the direction of the flow; branch 3 flows backwards}
FUNCTION dp_branch(C, V) = C*V^2*sign(V)
C_pipe[1..3] = [25 312.5 39.06] Pa/(m^3/h)^2
C_fit[1..3] = 5 Pa/(m^3/h)^2             {fittings: one value for all three branches}
V_net[1..3] = [1 0.5 -0.5] m^3/h
FOR i = 1:3
    C_net[i] = C_pipe[i] + C_fit[i]
    dp_net[i] = dp_branch(C_net[i], V_net[i])
END
dp_sum = dp_net[1] + dp_net[2] ...       "a line continues after three dots"
         + dp_net[3]

"Press F5 to solve. Help > Function Reference describes all functions."
'''
        else:
            example = '''"Example: Nonlinear equation system"
"Right triangle calculation"

{Given values}
a = 3
b = 4

{Pythagorean theorem}
c^2 = a^2 + b^2

{Calculate angles}
tan(alpha) = a / b
alpha + beta = 90

"Press F5 to solve"
'''
        self.equations_text.delete("1.0", "end")
        self.equations_text.insert("1.0", example)
        self.equations_text._textbox.edit_modified(False)    # das Beispiel selbst ist nichts Ungespeichertes
        self.clear_results()
        self._clear_last_solution()
        self.current_file = None
        self._update_file_label()


def main():
    """Hauptfunktion."""
    app = EquationSolverApp()
    app.mainloop()


if __name__ == "__main__":
    main()
