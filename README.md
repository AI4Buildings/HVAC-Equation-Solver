# HVAC Equation Solver

Equation solver for teaching and rapid calculation of thermodynamic state changes in HVAC systems. Also used for developing benchmark tests for AI agents in building services engineering.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Version](https://img.shields.io/badge/Version-4.4.0-orange.svg)

## Features

- **Intuitive Syntax**: Equations in natural form (`h = enthalpy(water, T=100°C, p=1bar)`)
- **Thermodynamic Properties**: 124 fluids via CoolProp, selectable reference states
  (`REFERENCE R717 IIR`)
- **Chemical Equilibrium**: statement `EQUILIBRIUM` - Gibbs minimisation as in NASA CEA, no
  reactions to choose, amounts always >= 0, soot (C(gr)) and condensate (H2O(L)) appear when stable;
  works with unknown temperature (adiabatic reformer) without start values
- **Ideal Gases and Condensed Species**: about 2000 species from the NASA database (thermo.inp)
  with prefix `IG:` for combustion and fuel cell calculations (`enthalpy(IG:N2, T=20 °C)`,
  `gibbs(IG:H2O(L), T=25 °C, p=1 bar)`, `molarmass(IG:CH4)`)
- **Humid Air**: Psychrometric calculations (`h = HumidAir(h, T=25°C, rh=0.5, p_tot=1bar)`)
- **Blackbody Radiation**: Planck's radiation functions (`Eb`, `Blackbody`, `Wien`, `Stefan_Boltzmann`)
- **Indexed quantities, loops, functions of the sheet**: `x[3]`, `x[1..3] = [4 5 6] unit`,
  `FOR i = 1:n ... END`, `FUNCTION name(a, b) = expression` - e.g. for pipe networks
- **Heat Transfer Functions**: 28 Nusselt correlations, 20 view factors, 12 heat exchanger
  arrangements (ε-NTU) and 21 correction factors of the log mean temperature difference, chosen
  from a window with sketches (`Nu_L = Nusselt(plate, Re=Re_L, Pr=Pr)`,
  `phi_12 = ViewFactor(rectangles_parallel, x=5 m, y=4 m, L=2.6 m)`,
  `eps = Effectiveness(counterflow, NTU=NTU, C=C_star)`,
  `F = CorrectionFactor(crossflow_unmixed, NTU=NTU, C=C_star)`)
- **Robust Solver**: Block decomposition, tearing, bracket search with Brent's method and
  Levenberg-Marquardt for coupled blocks; contradictory and non-unique systems are reported
- **Parameter Studies**: Simple sweep syntax (`p = 25:5:50 bar`) and value lists for measured data (`T = [20 25 31] °C`)
- **Case Distinction**: `IF(a, b, x, y, z)` (`Nu = IF(Re, 2300, Nu_lam, Nu_turb, Nu_turb)`)
- **Constants**: built-in physical constants with a trailing `#` (`sigma#`, `g#`, `R#`, `F#`, ...) in
  their own name space - a variable `sigma` or `g` of the sheet cannot overwrite them
- **Initial Values in the Sheet**: saved with the file as block `{$Startwerte ... $}`
- **Optimization**: `MAXIMIZE eps_tot VARY m_dot_gly = 0.1 .. 4 kg/s` - also several quantities and per point of a parameter study (measured data)
- **Unit System**: Automatic unit parsing, propagation and consistency checking; calculations
  always in SI and Kelvin
- **GUI**: Modern CustomTkinter interface with plotting capabilities; display units selectable
  per quantity and in the Settings (°C/K, bar/Pa, kJ/J, kW/W); line numbers beside the equations;
  dark and light mode (white background and black text for a projector)
- **PDF export**: the equations (comments in blue, line numbers on request) and the solution (results,
  parameter study, messages, unit warnings, hints, residuals) as a PDF file, to hand in or to check a
  calculation later
- **Language**: menus in English, messages and hints in German (teaching use at a German-speaking
  university)

## Installation

The solver runs **locally and offline**; internet is only needed once for installation
and for updates. **Step-by-step instructions for students (German):
[INSTALLATION.md](https://github.com/AI4Buildings/HVAC-Equation-Solver/blob/main/INSTALLATION.md)**

Short version:
1. Install Python 3.12 from <https://www.python.org/downloads/> (Windows: tick "Add python.exe to PATH").
2. Download the [latest release](https://github.com/AI4Buildings/HVAC-Equation-Solver/releases/latest) (*Source code (zip)*
   under "Assets") and unzip it.
3. Install once: double-click `installieren_windows.bat` (Windows) / `installieren_mac.command`
   (macOS), or run `./install.sh` (Linux). This creates a local environment `.venv`
   in the program folder with the packages from `requirements.txt`.
4. Start: `starten_windows.bat` / `starten_mac.command` / `./start.sh`.

Update: replace the program folder with the new release (or `git pull`) and run the
install script again. The current version is shown in the title bar and status bar.

### Required Libraries (for developers)

```bash
pip install -r requirements.txt
```

| Library | Version | Purpose |
|---------|---------|---------|
| numpy | >= 1.24, < 3 | Array operations, mathematical functions |
| scipy | >= 1.10, < 2 | Numerical solvers (least_squares, fsolve, brentq) |
| CoolProp | >= 6.6, < 8 | Thermodynamic property data |
| matplotlib | >= 3.7, < 4 | Diagrams and plots |
| pint | >= 0.23, < 1 | Unit handling and dimensional analysis |
| customtkinter | >= 5.2, < 6 | Modern GUI |
| Pillow | installed with matplotlib | Sketches in the function window |
| tkinter | - | GUI (included in Python from python.org) |

### Start the Program (developers)

```bash
python3 main.py
```

## User Interface

- **Left panel**: equation sheet (syntax as below, comments in `{...}` or `"..."`, shown in blue; `#` is
  not a comment character and is reported - `name#` is a built-in constant). Line numbers beside the
  equations (messages name the line; *View > Line Numbers* or F7 hides them). The button
  *Constants* inserts a constant at the cursor
- **Functions** (button above the equations or *Edit > Insert Function*): a window with a sketch
  of every arrangement - Nusselt correlations, view factors, heat exchangers (ε-NTU and the
  correction factor F of the log mean temperature difference). Selecting a sketch
  shows the formula, the characteristic length, the range of validity, the arguments and the
  source; *Insert* (or a double click) writes a comment line and the call into the sheet
- **Right panel**, tab *Arrays* (only if the sheet has indexed quantities such as `x[1]`, `x[2]`): a table
  with one row per index and one column per quantity
- **Right panel**, tab *Results*: values in alphabetical order (upper and lower case together,
  numbers by value: `T_2` before `T_10`) with a selectable display unit per quantity, status line
  and messages; tab *Residuals*: equations, blocks and residuals, unit warnings (⚠) and hints (ⓘ)
- **PDF export** (*File > Export PDF* or Ctrl+P): writes the equations - comments in blue as in the editor - and
  the solution as shown in the right panel - results in the displayed units, every point of a
  parameter study as a table, messages, unit warnings, hints and residuals - into one PDF (A4), with
  file name, date, program and CoolProp version. Equations or solution can also be exported alone.
  *File > Export PDF > Line Numbers* adds the line numbers of the editor to the equations (the
  messages name the line). If the sheet was changed after the last *Solve*, the export offers to
  solve first; otherwise the PDF states that the results belong to an earlier version of the sheet
- **Unsaved equations are not lost silently**: before *New*, *Open*, *Examples* or closing the program
  replace equations that have not been saved, the program asks whether to save them (Yes / No / Cancel)
- **Undo / redo** in the equation sheet with the keys of the system: Ctrl+Z and Ctrl+Y (or
  Ctrl+Shift+Z) on Windows and Linux, Cmd+Z and Cmd+Shift+Z (or Cmd+Y) on macOS
- **Menus**: File (`.hes`, `.txt`, Export PDF), Edit (Insert Example, Insert Constant, Insert Function), View (font size
  6-36 pt, Line Numbers, Light Mode), Solve (F5, Initial Values), Plot (plot windows for parameter
  studies, with zoom/pan/save), Settings (display units; solver accuracy and time limits), Help (function reference, fluid list with
  all CoolProp and `IG:` species)
- **Light / dark mode**: the button ☀ / ☾ in the header, *View > Light Mode (Projector)* or F6
  switches the whole window between the dark scheme and a light one with white background and
  black text - e.g. when the sheet is shown with a projector in a lecture hall

## Architecture

```
HVAC-Equation-Solver/
├── main.py              # CustomTkinter GUI (main application)
├── parser.py            # Equation syntax → Python conversion
├── solver.py            # Block decomposition + bracket search solver
├── optimizer.py         # MINIMIZE/MAXIMIZE (grid, then Brent or Powell/Nelder-Mead, per point)
├── thermodynamics.py    # CoolProp wrapper with unit conversion
├── ideal_gas.py         # Ideal gases / condensed species from NASA thermo.inp (prefix IG:)
├── equilibrium.py       # Chemical equilibrium by Gibbs minimisation (statement EQUILIBRIUM)
├── data/nasa/           # thermo.inp, LICENSE.txt, NOTICE.txt (NASA CEA, Apache 2.0)
├── humid_air.py         # CoolProp HumidAirProp wrapper
├── radiation.py         # Blackbody radiation functions
├── heat_transfer.py     # Nusselt correlations, view factors, ε-NTU, LMTD correction factors (one catalogue)
├── function_browser.py  # Window to choose an arrangement from sketches (button Functions)
├── array_table.py       # Table of indexed quantities (tab Arrays)
├── sketches.py          # Draws the sketches (matplotlib) into data/sketches/, light and dark
├── data/sketches/       # Sketches as PNG (generated: python3 sketches.py)
├── physical_constants.py  # Built-in constants (sigma#, g#, R#, ...) with value and unit
├── units.py             # Unit handling and conversion
├── unit_constraints.py  # Unit propagation and consistency checking
├── diagnostics.py       # Generic error analysis (structure, numerics, name hints)
├── pdf_export.py        # PDF export of equations and solution (drawn with matplotlib)
├── version.py           # Program version (shown in title and status bar)
├── requirements.txt     # Required packages
├── install.sh / start.sh                          # Install/start (macOS, Linux)
├── installieren_mac.command / starten_mac.command  # Double-click (macOS)
├── installieren_windows.bat / starten_windows.bat  # Double-click (Windows)
├── INSTALLATION.md      # Installation and update guide for students (German)
├── test_regressions.py  # Regression tests: parser, solver, units
├── test_unit_constraints.py  # Unit propagation / dimension checks
├── test_berechnungen.py # Thermodynamics & heat transfer problems vs. reference values
├── test_optimierung.py  # Optimization vs. analytic/scipy references
├── test_waermeuebertragung.py  # Heat transfer functions vs. numerical solutions
├── test_gui.py          # GUI tests (the window briefly takes the focus)
├── CLAUDE.md            # Technical documentation
├── README.md            # This file
└── LICENSE              # MIT (data/nasa/* excluded: Apache 2.0)
```

## Quick Start

**☰ Examples** (or Edit → Insert Example) replaces the sheet (after asking, if it holds unsaved
equations) with one that shows the main features: water/steam,
humid air, radiation, a heating curve in °C (`value`/`quantity`, temperature spread in K), pipe flow
with `IF`, an economic insulation thickness with `MINIMIZE`, ammonia with `REFERENCE R717 IIR`,
ideal gases (heating value of methane, fuel cell voltage, steam reformer with `EQUILIBRIUM`), heat
transfer functions and a pipe network with indexed quantities, `FOR` and a function of the sheet.
Press F5 to solve.

### Simple Example

```
{Steam at 100°C and 1 bar}
T = 100 °C
p = 1 bar
h = enthalpy(water, T=T, p=p)
s = entropy(water, T=T, p=p)
```

### Mechanics Example

```
{Force calculation: F = m * g}
m = 100 kg
g = 9.81 m/s^2
F = m * g
```

### Humid Air Example

```
{Humid air at 25°C and 50% relative humidity}
T = 25 °C
rh = 0.5
p_tot = 1 bar
h = HumidAir(h, T=T, rh=rh, p_tot=p_tot)
w = HumidAir(w, T=T, rh=rh, p_tot=p_tot)
T_dp = HumidAir(T_dp, T=T, rh=rh, p_tot=p_tot)
```

### Thermal Radiation Example

```
{Stefan-Boltzmann radiation}
T_surface = 500 °C
epsilon = 0.85
A = 2 m^2
sigma = 5.67E-8 W/(m^2*K^4)
Q_rad = epsilon * sigma * A * T_surface^4

{Wien's displacement law}
lambda_max = Wien(T_surface)
```

### System of Equations

```
x + y = 10
x - y = 2
```

A long line continues on the next line when it ends with three dots `...` (a comment may follow
the dots; this also works for value lists and the statements `MINIMIZE`, `EQUILIBRIUM`):

```
m_dot = 0.5 kg/s
c_p = 4180 J/(kg*K)
T_1 = 20 °C
T_2 = 60 °C
U = 4 W/(m^2*K)
A = 2.5 m^2
T_amb = 15 °C
Q_dot = m_dot*c_p*(T_2 - T_1) ...     "heating the water"
        + U*A*(T_2 - T_amb)           "loss to the surroundings"
```

Inside an open bracket an equation also continues without the dots, when the line ends with `(`,
`,` or an operator:

```
Re = 5000
Pr = 0.7
Nu = IF(Re, 2300, 3.66, 3.66,
        0.023*Re^0.8*Pr^0.4)
```

### Parameter Study

```
T = 0:10:100 °C
p = 1 bar
h = enthalpy(water, T=T, p=p)
```

### Measured Data (Value Lists)

```
T_a = [-5.2 -4.8 -3.9 -2.7] °C
m_dot = [0.95
         1.02
         1.00
         0.98] kg/s
T_i = 20 °C
c_p = 1006 J/(kg*K)
Q_dot = m_dot*c_p*(T_i - T_a)
```

Values are separated by spaces, tabs, line breaks, `;` or `,` (decimal point).
A column copied from Excel/CSV/TXT can be pasted between `[` and `]`.
Several lists are combined point by point.

### Case Distinction (IF)

```
Re = 5000
Pr = 0.7
Re_krit = 2300
Nu_lam = 3.66
Nu_turb = 0.023*Re^0.8*Pr^0.4
Nu = IF(Re, Re_krit, Nu_lam, Nu_turb, Nu_turb)   {laminar below Re_krit}
```

`IF(a, b, x, y, z)` returns `x` for `a < b`, `y` for `a = b` and `z` for `a > b`
(also written `if(...)`). It can be nested and used in parameter studies. `a`, `b`
and `x`, `y`, `z` must have the same unit. All arguments are evaluated - the branch
not chosen must be computable too (no division by zero).

### Indexed Quantities, Loops and Functions of the Sheet

`x[3]` is a quantity of its own, like `x_3` - there are no array objects, so the solver, the units
and the result list treat every element as an ordinary quantity. Several values are given at once
with a range on the left; `FOR` repeats equations for every value of a counter; a function of the
sheet is an expression with a name:

```
{Three branches of a pipe network: pressure drop with the direction of the flow}
FUNCTION dp_branch(C, V) = C*V^2*sign(V)

C_pipe[1..3] = [25 312.5 39.06] Pa/(m^3/h)^2     {one value per element}
C_fit[1..3] = 5 Pa/(m^3/h)^2                      {one value for all elements}
V_dot[1..3] = [1 0.5 -0.5] m^3/h                  {negative: reverse flow}

FOR i = 1:3
    C[i] = C_pipe[i] + C_fit[i]
    dp[i] = dp_branch(C[i], V_dot[i])
END
dp_tot = dp[1] + dp[2] + dp[3]
```

The result is dp[1] = 30 Pa, dp[2] = 79.375 Pa, dp[3] = -11.015 Pa and dp_tot = 98.36 Pa. Elements can
be unknowns like any other quantity (a junction and two parallel branches with equal pressure drop):

```
V_dot[1] = 3 m^3/h
C[2] = 4 Pa/(m^3/h)^2
C[3] = 1 Pa/(m^3/h)^2
0 = V_dot[1] - V_dot[2] - V_dot[3]
C[2]*V_dot[2]^2 = C[3]*V_dot[3]^2
```

- **Results**: indexed quantities are shown as a table in the tab *Arrays* - rows = index, columns =
  quantities, the unit in the column head (a click on the head offers the other units for the whole
  column), with scroll bars for rows and columns; head row and index column stay in place. The list in
  *Results* keeps the single quantities. The PDF export contains the same table.
- **Index**: an integer from 0. It may be calculated from integers given in the sheet (`N = 5`, then
  `x[N]`, `x[N-1]`) and, inside a loop, from the counter (`T[i+1] = T[i] + dT`). One index per quantity.
- **Values for several elements**: `x[1..3] = [4 5 6] unit` or `x[1..3] = value`. A list *without* an
  index (`x = [4 5 6]`) stays a parameter study - the sheet is then solved once per value.
- **FOR**: `FOR i = 1:10`, `FOR i = 1:2:9`, `FOR i = N:-1:1`, closed by `END`. Inside the loop the counter
  is a number. Loops may be nested; `MINIMIZE`, `EQUILIBRIUM` and `REFERENCE` do not stand inside a loop.
  Messages name the line of the sheet and the value of the counter (`Zeile 8 (i = 2)`).
- **FUNCTION**: `FUNCTION name(a, b) = expression` on one line (longer with `...` at the end of the
  line). Every call is replaced by the expression before the sheet is read, so units are derived and
  checked as usual and the solver sees an ordinary equation; residuals and messages show the
  expression. Case distinctions with `IF(a, b, x, y, z)`. Functions may call each other, but not
  themselves; blocks with several statements are not available.

### Optimization (MINIMIZE / MAXIMIZE)

```
{Economic insulation thickness}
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
```

Result: `s_ins` = 0.148 m, `K_tot` = 3.01 per m² and year (the analytical optimum). General form:
`MINIMIZE goal VARY x = a .. b unit` or `MAXIMIZE ...`; several varied quantities are separated
by commas (`MAXIMIZE e_tot VARY m_1 = 0.5 .. 2 kg/s, m_2 = 0.5 .. 2 kg/s`).

The varied quantities are chosen within their bounds so that the goal (a variable that
follows from the equations) becomes minimal or maximal; they are not unknowns, so the
sheet has one equation less per varied quantity. The unit at the end applies to both
bounds. Method: a grid over the whole range (finds the best of several local optima),
then an exact local search (Brent for one quantity; for several quantities Powell alternating with
Nelder-Mead until one method converges without improving on the other, all bounded);
ranges over more than two decades are scanned logarithmically. For every candidate the
normal solver solves the remaining system (warm start). Optima at a bound are reported.
Together with a parameter study or value lists the optimum is found for every point,
e.g. the optimal glycol mass flow for each operating hour of a year of measured data.

### Initial Values in the Sheet

For equations with several solutions the solver takes the one closest to the
initial value. *Solve → Initial Values* writes your own values (SI or with unit)
into the sheet as a comment block, which is saved with the file:

```
x^2 = 9
{$Startwerte
x = -3
$}
```

The block can also be edited by hand; deleting it restores the automatic values.
A start value with unit also sets the display unit of a computed quantity, e.g.
`q_V = 600 kJ/m^3` for an energy per volume that would otherwise be shown as a
pressure (same dimension).

## Steam Power Cycle Example

```
{Live steam}
m_dot = 10000/3600 kg/s
T_1 = 450 °C
p_1 = 30 bar
h_1 = enthalpy(water, p=p_1, T=T_1)
s_1 = entropy(water, p=p_1, T=T_1)

{Turbine with isentropic efficiency}
p_2 = 2.5 bar
eta_s = 0.8
h_2s = enthalpy(water, p=p_2, s=s_1)
eta_s = (h_2-h_1)/(h_2s-h_1)

{Turbine power}
W_dot = m_dot*(h_1-h_2)
```

## Air Conditioning Example

```
{Outdoor air}
T_1 = 35 °C
rh_1 = 0.6
p = 1 bar

h_1 = HumidAir(h, T=T_1, rh=rh_1, p_tot=p)
w_1 = HumidAir(w, T=T_1, rh=rh_1, p_tot=p)

{Conditioned air}
T_2 = 22 °C
rh_2 = 0.5
h_2 = HumidAir(h, T=T_2, rh=rh_2, p_tot=p)
w_2 = HumidAir(w, T=T_2, rh=rh_2, p_tot=p)

{Cooling load}
m_dot_a = 1000/3600 kg/s
Q_dot_cool = m_dot_a*(h_1-h_2)
```

## Combustion and Fuel Cell Example (ideal gases, `IG:`)

```
{Heating value of methane: CH4 + 2 O2 -> CO2 + 2 H2O}
T_0 = 25 °C
M_CH4 = molarmass(IG:CH4)                          {16.04 kg/kmol}
h_CH4 = enthalpy(IG:CH4, T=T_0)*M_CH4              {molar: -74.6 kJ/mol}
h_O2 = enthalpy(IG:O2, T=T_0)*molarmass(IG:O2)
h_CO2 = enthalpy(IG:CO2, T=T_0)*molarmass(IG:CO2)
h_H2O = enthalpy(IG:H2O, T=T_0)*molarmass(IG:H2O)
H_u = -(h_CO2 + 2*h_H2O - h_CH4 - 2*h_O2)/M_CH4    {50.03 MJ/kg}

{Adiabatic flame temperature with excess air ratio lambda (implicit)}
lambda = 1.2
n_O2 = 2*lambda
n_N2 = 3.76*n_O2
H_R = h_CH4 + n_O2*h_O2 + n_N2*enthalpy(IG:N2, T=T_0)*molarmass(IG:N2)
H_R = (enthalpy(IG:CO2, T=T_ad)*molarmass(IG:CO2) + 2*enthalpy(IG:H2O, T=T_ad)*molarmass(IG:H2O)
      + (n_O2 - 2)*enthalpy(IG:O2, T=T_ad)*molarmass(IG:O2) + n_N2*enthalpy(IG:N2, T=T_ad)*molarmass(IG:N2))

{Fuel cell H2 + 1/2 O2 -> H2O(L): reversible cell voltage}
p_0 = 1 bar
F = 96485.33212 C/mol
g_H2O = gibbs(IG:H2O(L), T=T_0, p=p_0)*molarmass(IG:H2O(L))
g_H2 = gibbs(IG:H2, T=T_0, p=p_0)*molarmass(IG:H2)
g_O2 = gibbs(IG:O2, T=T_0, p=p_0)*molarmass(IG:O2)
E_0 = -(g_H2O - g_H2 - 0.5*g_O2)/(2*F)             {1.229 V}
```

Results: `H_u` = 50.03 MJ/kg, `T_ad` = 1796 °C, `E_0` = 1.229 V (gaseous product water at
25 °C: 1.185 V, at 800 °C: 0.977 V). With the statement `EQUILIBRIUM` (see below) the equilibrium
composition with dissociation (OH, H, O, NO, ...) follows without choosing reactions.

## Simple Examples: Combustion, Chemical Equilibrium, Fuel Cells

All examples use the NASA data (prefix `IG:`, molar values via `molarmass`) and solve without start
values. `EQUILIBRIUM` minimises the Gibbs energy of the species listed under `OUT` - see
[Chemical Equilibrium](#chemical-equilibrium-equilibrium).

### Combustion: Adiabatic Flame Temperature with and without Dissociation

```
{Methane with air (lambda = 1.2), adiabatic: complete combustion vs. chemical equilibrium}
T_1 = 25 °C
p = 1 bar
lambda = 1.2
n_CH4 = 1 mol
n_O2 = 2*lambda*n_CH4
n_N2 = 3.76*n_O2
H_1 = (n_CH4*enthalpy(IG:CH4, T=T_1)*molarmass(IG:CH4) + n_O2*enthalpy(IG:O2, T=T_1)*molarmass(IG:O2)
       + n_N2*enthalpy(IG:N2, T=T_1)*molarmass(IG:N2))

{a) complete combustion CH4 + 2 O2 -> CO2 + 2 H2O: adiabatic flame temperature T_a}
H_1 = (n_CH4*enthalpy(IG:CO2, T=T_a)*molarmass(IG:CO2) + 2*n_CH4*enthalpy(IG:H2O, T=T_a)*molarmass(IG:H2O)
       + (n_O2 - 2*n_CH4)*enthalpy(IG:O2, T=T_a)*molarmass(IG:O2) + n_N2*enthalpy(IG:N2, T=T_a)*molarmass(IG:N2))

{b) chemical equilibrium with dissociation (CO, H2, OH, H, O, NO) - no reactions to choose}
EQUILIBRIUM T=T_b, p=p
  IN  IG:CH4 = n_CH4, IG:O2 = n_O2, IG:N2 = n_N2
  OUT IG:CO2 = b_CO2, IG:H2O = b_H2O, IG:O2 = b_O2, IG:N2 = b_N2, IG:CO = b_CO,
      IG:H2 = b_H2, IG:OH = b_OH, IG:H = b_H, IG:O = b_O, IG:NO = b_NO
H_1 = (b_CO2*enthalpy(IG:CO2, T=T_b)*molarmass(IG:CO2) + b_H2O*enthalpy(IG:H2O, T=T_b)*molarmass(IG:H2O)
       + b_O2*enthalpy(IG:O2, T=T_b)*molarmass(IG:O2) + b_N2*enthalpy(IG:N2, T=T_b)*molarmass(IG:N2)
       + b_CO*enthalpy(IG:CO, T=T_b)*molarmass(IG:CO) + b_H2*enthalpy(IG:H2, T=T_b)*molarmass(IG:H2)
       + b_OH*enthalpy(IG:OH, T=T_b)*molarmass(IG:OH) + b_H*enthalpy(IG:H, T=T_b)*molarmass(IG:H)
       + b_O*enthalpy(IG:O, T=T_b)*molarmass(IG:O) + b_NO*enthalpy(IG:NO, T=T_b)*molarmass(IG:NO))
x_NO = b_NO/(b_CO2 + b_H2O + b_O2 + b_N2 + b_CO + b_H2 + b_OH + b_H + b_O + b_NO)
```

Results: `T_a` = 1795.8 °C (complete combustion), `T_b` = 1770.4 °C (equilibrium: dissociation takes
up energy), `b_CO` = 0.0107 mol, `b_OH` = 0.0276 mol, NO in equilibrium `x_NO` = 0.31 % (3150 ppm - the
thermal NO limit; real flue gas stays far below because the reaction is slow).

### Gibbs Minimisation with Solid Carbon (Soot)

```
{Steam reforming of methane at 800 °C: when does solid carbon form? Study over steam/carbon S/C}
T = 800 °C
p = 1 bar
n_CH4 = 1 mol
SC = [0.25 0.5 0.75 1 1.25 1.5]
n_H2O = SC*n_CH4
EQUILIBRIUM T=T, p=p
  IN  IG:CH4 = n_CH4, IG:H2O = n_H2O
  OUT IG:CH4 = a_CH4, IG:H2O = a_H2O, IG:CO = a_CO, IG:CO2 = a_CO2, IG:H2 = a_H2, IG:C(gr) = a_C
```

| S/C | 0.25 | 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
|---|---|---|---|---|---|---|
| `a_C` (graphite) in mol | 0.695 | 0.470 | 0.244 | 0.018 | 0 | 0 |
| `a_H2` in mol | 2.061 | 2.286 | 2.512 | 2.737 | 2.960 | 3.065 |

Graphite appears only where it is stable (active set): above S/C ≈ 1 the soot vanishes. A solid or
liquid species is simply listed under `OUT` - no reaction such as 2 CO -> C + CO2 has to be written.

### Condensate: Flue Gas of a Condensing Boiler

```
{Flue gas of methane (lambda = 1.2) cooled to 40 °C - how much water condenses?}
p = 1 bar
T_FG = 40 °C
lambda = 1.2
n_CH4 = 1 mol
EQUILIBRIUM T=T_FG, p=p
  IN  IG:CH4 = n_CH4, IG:O2 = 2*lambda*n_CH4, IG:N2 = 3.76*2*lambda*n_CH4
  OUT IG:CO2 = n_CO2, IG:H2O = n_vap, IG:H2O(L) = n_cond, IG:O2 = n_O2, IG:N2 = n_N2
share_cond = n_cond/(n_vap + n_cond)              {condensed share of the water}
x_H2O = n_vap/(n_CO2 + n_vap + n_O2 + n_N2)       {vapour fraction = p_s(40 °C)/p}
```

Results: `n_cond` = 1.171 mol of 2 mol water condense (`share_cond` = 58.5 %), the remaining vapour
fraction `x_H2O` = 0.0737 corresponds to the saturation pressure 7.37 kPa at 40 °C (IAPWS: 7.38 kPa).
The liquid phase appears only below the dew point; it is pressure dependent because it follows from
the Gibbs minimisation (vapour and liquid have the same chemical potential at saturation).

### PEM Fuel Cell: Nernst Voltage

```
{PEM fuel cell at 80 °C: hydrogen and air at 1.5 bar, liquid product water}
T = 80 °C
F = 96485.33212 C/mol
p_H2 = 1.5 bar                 {anode, partial pressure of H2}
p_O2 = 0.21*1.5 bar            {cathode air at 1.5 bar}
g_H2 = gibbs(IG:H2, T=T, p=p_H2)*molarmass(IG:H2)
g_O2 = gibbs(IG:O2, T=T, p=p_O2)*molarmass(IG:O2)
g_H2O = gibbs(IG:H2O(L), T=T)*molarmass(IG:H2O(L))
U_N = -(g_H2O - g_H2 - 0.5*g_O2)/(2*F)
```

Result: `U_N` = 1.1805 V (molar Gibbs energies `g_H2` = -45.10, `g_O2` = -75.98, `g_H2O` =
-310.89 kJ/mol; gases with their partial pressure, the liquid without pressure effect).

### SOFC: Nernst Voltage - Two Ways

```
{SOFC at 800 °C: Nernst voltage (a) from the reaction H2 + 1/2 O2 -> H2O, (b) from the oxygen
 partial pressures of cathode and anode - the anode p_O2 follows from the Gibbs minimisation}
T = 800 °C
p = 1 bar
F = 96485.33212 C/mol
R = 8.314462618 J/(mol*K)
n_H2 = 0.9 mol                 {anode gas: 90 % H2, 10 % H2O}
n_H2O = 0.1 mol
x_O2_c = 0.21                  {cathode air}
x_H2 = n_H2/(n_H2 + n_H2O)
g_H2 = gibbs(IG:H2, T=T, p=x_H2*p)*molarmass(IG:H2)
g_H2O = gibbs(IG:H2O, T=T, p=(1 - x_H2)*p)*molarmass(IG:H2O)
g_O2 = gibbs(IG:O2, T=T, p=x_O2_c*p)*molarmass(IG:O2)
U_a = -(g_H2O - g_H2 - 0.5*g_O2)/(2*F)
EQUILIBRIUM T=T, p=p
  IN  IG:H2 = n_H2, IG:H2O = n_H2O
  OUT IG:H2 = a_H2, IG:H2O = a_H2O, IG:O2 = a_O2
p_O2_a = a_O2/(a_H2 + a_H2O + a_O2)*p
U_b = R*T/(4*F)*ln(x_O2_c*p/p_O2_a)
```

Results: `U_a` = `U_b` = 1.0425 V. The oxygen partial pressure in the anode gas is only
`p_O2_a` = 5.5e-21 bar - the Gibbs minimisation resolves such traces, and the oxygen concentration
cell (b) gives exactly the voltage of the reaction (a).

## Solver Strategy

The solver uses robust block decomposition:

1. **Assign Constants**: Explicit definitions like `T_1 = 450`
2. **Direct Evaluation**: Equations of the form `var = expression` are calculated sequentially
3. **Single Unknowns**: Bracket search + Brent's method
4. **Block-wise Solution**: coupled equations are split into their smallest independent cores
   (block triangular form) and solved core by core:
   - **tearing**: one estimated variable, all others follow one after another (e.g. a film
     temperature iteration) - solved by the 1-D bracket search; also several tearing variables
     (radiation networks) with `least_squares`
   - otherwise simultaneously with `least_squares` (Levenberg-Marquardt), `fsolve` as fallback
   - **over-determined blocks** (a redundant balance): a square subsystem is solved and the
     remaining equations are checked - consistent, or "Widersprüchliches System" with the violated
     equation
5. **Iteration**: Steps 2-4 are repeated until all equations are solved

### Robust Root Finding

- Test points (including negative values) across magnitudes from 1e-30 to ±1e30
- Adaptive refinement at singularities; poles and underflow plateaus are rejected
- Scale-independent: residuals are evaluated relative to the magnitude of the equation terms
  (divergence to an asymptote is never accepted as a solution), steps and tolerances relative
  to the value - small SI values such as a fibre cross-section of 3.14e-12 m² or a trace
  fraction of 1e-16 are solved as accurately as large ones
- An equation that is only approximately satisfied counts only if a small relative change of
  the variables could satisfy it - a flat region of min/max is never reported as a solution
- Coupled blocks are split exactly into their smallest independent cores (block triangular
  form); solved cores stay in the partial solution if the time limit is reached
- With multiple roots, the one closest to the initial value is chosen
  (`sin(alpha) = 0.5` yields 30, not 150); for a coupled block solved by tearing, the distance of
  all block variables to their initial values counts, so the solution does not depend on how the
  equations are written (`u = v^2` with `v = u - 6` or `u = v + 6` both give (4; -2))
- Contradictory systems (e.g. `x+1=3` and `x+1=4`) are reported as errors; redundant but
  consistent equations (an extra balance) are allowed and checked, whichever way they are written
  and wherever they stand in the sheet
- Linearly dependent equations (`x + y = 1`, `2*x + 2*y = 2`, a balance written twice),
  equations that hold on a whole range (a flat `max`/`min`, a condensate amount 0 above the dew
  point) and unknowns multiplied by exactly zero (`Q = m*c*(T_2 - T_1)` with `m = 0`, `Q = 0`)
  are reported as "Lösung nicht eindeutig" instead of returning an arbitrary point; in an
  over-determined block such a dependent loop becomes the check equation
- A sign change of a continuous function, pinned down to machine precision, is a root even if
  rounding in the function (e.g. a small condensate amount as the difference of large amounts)
  keeps the residual above the tolerance; poles and jumps (`IF`, `floor`) are not
- Errors of property functions (outside the valid range, supersaturated humid air) and 0/0
  are reported with the original line
- The result does not depend on how an equation is written: `enthalpy(water, T=T_1, p=p_1) = h_1`
  is solved like `h_1 = enthalpy(...)` (a single name on the right-hand side), and a check equation
  that contradicts a root chosen earlier (`x^2 = 4`, then `x^3 = -8`) is solved first instead of
  reporting a contradiction that depends on the order of the lines
- An unknown that cancels out of an equation that is not satisfied (`x = x + 1`) is reported as a
  contradiction, not as "not unique"
- Parameter studies use warm starts (previous point's solution as initial value)
- Initial values from the unit (unknown temperatures at the mean of the given ones) or,
  without units, from the structure: an unknown that stands as a summand next to known
  values (`T_R - T_G1`) starts near them - sheets work with and without units
- Time budget of ~10 s per single equation and 60 s per solving run (per point of a parameter
  study); after the limit the partial solution is shown with the open unknowns
- **Solver settings** (*Settings*, right column; for the running session): the *relative residual*
  below which an equation counts as solved (default 1e-8, allowed 1e-12 … 1e-5 - the thresholds of
  the individual methods keep their ratio to it) and the *time limits* per solving run (60 s) and
  per optimization (120 s); with a longer limit a single block or equation gets more time as well.
  A PDF export names settings that differ from the defaults

**Note:** A line is only treated as a constant assignment if the left-hand side
is a bare variable name. `x + 5 = 2`, `sin(alpha) = 0.5` or `x^2 = 9` are
equations and are solved iteratively. Expression constants with units like
`m_dot = 10000/3600 kg/s` are supported.

## Units

**Important:** All calculations are performed internally in **SI base units**
(K, Pa, J, W). Inputs with other units (`°C`, `bar`, `kJ`) are automatically converted.

| Property | Internal Unit (SI) | Input Examples |
|----------|--------------------|----------------|
| Temperature T | K | `25 °C`, `298.15 K` |
| Temperature difference | delta_K | `dT = 7 K` (always in K; °C is an absolute temperature) |
| Pressure p | Pa | `1 bar`, `101325 Pa` |
| Enthalpy h | J/kg | `100 kJ/kg` |
| Angle | rad (as SI) | `30 deg` (→ 0.5236), `10 rad/s`, `15 deg/h` |
| Entropy s | J/(kg·K) | |
| Density rho | kg/m³ | |
| Vapor quality x | - (0-1) | |
| Amount of substance | mol, mol/s | `n = 0.5 mol`, `n_dot = 3.6 kmol/h` |
| Molar mass M | kg/mol (display kg/kmol) | `28.97 kg/kmol`, `molarmass(IG:CH4)` |
| Molar enthalpy, Gibbs energy | J/mol (display kJ/mol) | `-241.8 kJ/mol` |
| Molar entropy | J/(mol·K) | |
| Cell voltage, current, resistance | V, A, Ω | `F = 96485.33212 C/mol`, `ASR = 0.5 Ω*cm^2` |
| Ratios | - | `eta = 89.2 %` (→ 0.892), `5 ‰`, `10 ppm` |

**Angles:** a number without unit in `sin`/`cos`/`tan` is in degrees (`sin(30) = 0.5`), and
`asin`/`acos`/`atan` return degrees. Angles with a unit are SI internally (rad), like
every quantity: with `alpha = 30 deg` and `omega = 10 rad/s`, `sin(alpha)`, `sin(omega*t)`,
`s = alpha*r` and `u = omega*r` are correct; `asin`/`acos`/`atan` return the angle when the
result is used as an angle with a unit (`k = asin(x) + alpha`). Which expressions are angles follows
from the units, never from names. A number in a sum with an angle (`90 - alpha`) is a value in rad
(hint ⓘ) - write `c = 90 deg`. Computed angles are shown in rad (switchable to deg).

`°C`/`°F` are always absolute temperatures; temperature differences are entered in `K`.
Whether a quantity is a temperature or a difference follows from the equations, never from
its name: `theta = T_1 - T_2` is a difference, `T_2 = T_1 + dT` makes `dT` a difference and
`T_2` absolute, `(T_1 + T_2)/2` is absolute, and a temperature inside a product whose
dimension is not a temperature is a difference (as in COMSOL): in `Q = m*c*(T_1 - T_2)` with
`T_1` absolute, `T_2` is absolute. For the display, the solution is also checked against a
shift of the temperature zero point (absolute temperatures shift, differences do not):
`dT = Q/(m*c)` or `dT = q*R` is a difference, a mixing temperature
`m_3*T_3 = m_1*T_1 + m_2*T_2` with `m_3 = m_1 + m_2` is absolute. Absolute temperatures are
shown in °C (Settings), differences in K. Temperatures are always calculated in Kelvin, without
exception. A sum of absolute temperatures (`T_1 = 20 °C`, `T_2 = 40 °C`, `T_3 = T_1 + T_2`) is
neither a temperature nor a difference - its value would depend on the zero point of the scale
(60 °C as Celsius numbers, 333.15 °C as Kelvin values) - and is reported as an error together
with the unambiguous forms `value(T_3, °C) = value(T_1, °C) + value(T_2, °C)` and
`value(T_3, K) = value(T_1, K) + value(T_2, K)`. A temperature with a factor
(`T_2 = T_1*(p_2/p_1)^0.286`, `2*T_1`) is a law in Kelvin.

Numeric-value equations (formulas that only hold for numbers in certain units, such as a
heating curve in °C) use `value(x, unit)` and `quantity(z, unit)`:
`T_VL = quantity(20 + 1.5*(20 - value(T_a, °C)), °C)`.

Units of computed variables are inferred in two stages (as described by Olsson 2025 for
Modelica): local propagation (keeps readable units like kW, kJ/kg), then complete
Hindley-Milner inference after Kennedy - all unit equations form one linear system in the
exponents of the SI base units, solved exactly; this also finds coupled units
(`a*b = X`, `a/b = Y`). If units cannot be determined, a hint names the quantities whose
unit has to be given (as a start value with unit) so that all others follow.

### Humid Air Units

| Property | Internal Unit (SI) |
|----------|--------------------|
| Enthalpy h | J/kg_dry_air |
| Humidity ratio w (or x) | kg_water/kg_dry_air (display kg/kg or g/kg) |
| Relative humidity rh (or phi) | - (0-1), or with unit `50 %` |
| Partial pressure p_w, total pressure p_tot | Pa |
| Densities rho_tot, rho_a, rho_w | kg/m³ |
| Specific volume v | m³/kg_dry_air |
| Dew point T_dp, wet bulb T_wb | K (display: °C selectable) |

## Available Functions

### Thermodynamics
`enthalpy`, `entropy`, `density`, `volume`, `intenergy`, `quality`, `temperature`, `pressure`, `viscosity`, `conductivity`, `prandtl`, `cp`, `cv`, `soundspeed`, `gibbs` (g = h − T·s), `molarmass` (kg/mol, shown in kg/kmol; `molarmass(water)` also for CoolProp fluids)

Reference state of h, u, s per fluid, as an own line in the sheet:
`REFERENCE R717 IIR` (h = 200 kJ/kg, s = 1 kJ/(kg·K) for saturated liquid at 0 °C),
`ASHRAE` (0 at −40 °C), `NBP` (0 at the normal boiling point) or `DEFAULT` (CoolProp). It applies
to all names of the fluid (R717 = ammonia); differences, T, p, x, ρ are unchanged. CoolProp's
standard is already IIR for R134a, R32, R410A, CO2, propane and most refrigerants, but not for
ammonia (h' at 0 °C = 345.7 kJ/kg) and water (IAPWS).

`cp`, `cv`, `viscosity`, `conductivity`, `prandtl` and `soundspeed` exist only in one phase: inside
the two-phase region (0 < x < 1) they are reported instead of returning numbers without meaning -
use `x=0` (boiling liquid) or `x=1` (saturated vapour). Below the triple point (water: 0.01 °C) a
substance is vapour or solid in equilibrium. What the data can give correctly is computed: vapour
below the triple temperature (`enthalpy(water, T=-10 °C, p=100 Pa)`), and saturation over ice -
`pressure(water, T=-10 °C, x=1)` is the sublimation pressure 259.9 Pa (not the 286 Pa of the
extended boiling curve over subcooled water; consistent with `HumidAir`),
`temperature(water, p=400 Pa, x=1)` the frost point, and `x=1` the vapour over ice. For the solid
itself there are no property data: where the liquid would be needed (`T`, `p` in the liquid region,
`x` < 1) the subcooled liquid is returned together with a hint (ⓘ) that this is not the stable
state; the region of the solid phase and states where the equation of state breaks down (water
below about −41 °C) are reported as errors. Ice data exist only for water; for other fluids the
extended boiling curve is returned with the hint. A variable may have the name of
a function (`cp = cp(air, T=T_1, p=p_1)`, later `cp_2 = cp(...)`): before `(` the name is the
function, otherwise the variable.

### Ideal Gases and Condensed Species (`IG:`)
With the prefix `IG:` (also `IG::`, not case-sensitive) the property functions use the NASA
database thermo.inp instead of CoolProp; without the prefix nothing changes. About 2000 species
(1276 gases, 769 condensed): `IG:N2`, `IG:O2`, `IG:CO2`, `IG:H2O`, `IG:CH4`, `IG:H2`, `IG:CO`,
`IG:NO`, `IG:Air`, `IG:H2O(L)` (liquid water), `IG:H2O(cr)` (ice), `IG:C(gr)` (graphite),
`IG:C8H18,isooctane`, ... (Help > Fluid List, with the data range of every species).

- Values per kg in SI like CoolProp (J/kg, J/(kg·K), m³/kg). `h` includes the enthalpy of
  formation (h = Δh_f at 25 °C, elements in their reference state 0), `s` is the absolute
  entropy - reaction, combustion and fuel cell balances need no reference point.
  `REFERENCE` does not apply to `IG:` species.
- Gases (ideal): `enthalpy`, `intenergy`, `cp`, `cv`, `soundspeed` need only `T` (`p` allowed,
  without effect); `entropy`, `gibbs`, `volume`, `density` need `T` and `p` - there is no silent
  1 bar: s = s°(T) − R·ln(p/p°), p° = 1 bar, v = R·T/p. `temperature` from `h`, `u` or `s` and
  `p`; `pressure` from `T` and `s` or `rho`.
- Condensed species (`(L)`, `(cr)`, ...): `enthalpy`, `entropy`, `gibbs`, `cp` from `T`, without
  pressure effect; `volume`, `density`, `cv` are reported (thermo.inp has no density).
- Molar values: multiply by `molarmass` (`h*M` in J/mol, shown in kJ/mol).
- A temperature outside the data range of a species is an error with the range (most gases
  200 or 300 ... 6000 K or 20000 K, `IG:Air` from 300 K). Names: exact, otherwise not
  case-sensitive if unique; `IG:co` is ambiguous (CO or Co) and reported with suggestions.

```
h = enthalpy(IG:N2, T=20 °C)               {-5.20 kJ/kg (with enthalpy of formation 0)}
s = entropy(IG:N2, T=300 °C, p=10 bar)     {6.842 kJ/(kg K), absolute}
T_2 = temperature(IG:N2, s=s, p=1 bar)     {isentropic expansion: 25.5 °C}
g = gibbs(IG:H2O(L), T=25 °C, p=1 bar)     {-17.02 MJ/kg}
```

### Chemical Equilibrium (`EQUILIBRIUM`)
An own statement in the sheet (like `MINIMIZE`); `IN` and `OUT` may stand in their own lines, a
list continues after `,` in the next line (comments and blank lines in between are allowed):

```
EQUILIBRIUM T=T_2, p=p
  IN  IG:CH4 = n_CH4_1, IG:O2 = n_O2_1, IG:N2 = n_N2_1
  OUT IG:CH4 = n_CH4, IG:H2O = n_H2O, IG:CO = n_CO, IG:CO2 = n_CO2, IG:H2 = n_H2, IG:N2 = n_N2
```

- `OUT` receives the composition with minimum Gibbs energy at `T` and `p` under the element
  balances of `IN` (NASA data, ideal gas mixture, p° = 1 bar): no reactions to choose, the minimum
  is unique (convex problem), all amounts are >= 0 and traces far below 1e-20 are resolved (for an
  exactly stoichiometric mixture they are limited by the resolution of the element balance,
  ~1e-16 of the main amounts).
- Method as NASA CEA (Gordon/McBride, RP-1311): element potentials (Lagrange multipliers) with
  logarithmic amounts, globally convergent; condensed species (`IG:C(gr)` soot, `IG:H2O(L)`
  condensate) by an active set - they appear only when stable and only inside their data range
  (`IG:H2O(cr)` up to 0 °C, `IG:H2O(L)` 0 ... 327 °C), as in NASA CEA. Checked against Cantera with
  the same data (800 random cases) and by the optimality conditions (|mu_i/RT - a_i*lambda| < 1e-11).
- Amounts in mol or mol/s (`OUT` in the unit of `IN`), also as numbers with unit
  (`IG:N2 = 3.76 mol`); `T` and `p` as variables, expressions or numbers with unit. The same species
  twice under `IN` (two inlet streams) is summed.
- The gas phase may vanish (stoichiometric H2/O2 below the boiling temperature at the given pressure
  gives only `IG:H2O(L)` - the result of the Gibbs minimisation);
- Species outside their data range are left out (amount 0): condensed ones as in NASA CEA with a hint
  ⓘ suggesting the phase of the same composition (`IG:H2O(L)` at -10 °C -> `IG:H2O(cr)`), gases (e.g.
  `IG:NO2`, data from 300 K) with a warning - harmless for a trace, wrong for a main product;
  an element balance that the `OUT` species cannot close is reported at once ("Überschuss an O ...
  e.g. IG:O2").
- Each `OUT` amount is an ordinary quantity of the sheet: `T` may be unknown, e.g. an adiabatic
  reformer with an energy balance `H_in = sum n_i*h_i(T_2)` - solved without start values; parameter
  studies over `T`, `p` or inlet amounts work as usual.
- Elements of `IN` that occur in no `OUT` species, amounts in kg, a missing `p`, a decimal comma,
  `;` instead of `,` etc. are reported with the line; a variable in kg/s as amount gives a unit
  warning ("Stoffmenge erwartet"). Messages name the statement: `EQUILIBRIUM (Zeile 5): IG:H2O = n_D`.
- Dew point: a condensate amount `n_L = 0` holds for every temperature above the dew point - the
  solver reports "Lösung nicht eindeutig" instead of an arbitrary T; prescribe a small amount
  (`n_L = 1e-6*n_W`) to find the dew point.
- Ions and electrons (`IG:Ar+`, `IG:e-`) are not supported in `EQUILIBRIUM` (no charge balance) and
  are reported; their properties (`enthalpy(IG:Ar+, T=...)`) remain available.

### Humid Air (HumidAir)
Output: `T`, `h`, `rh`, `w`, `p_w`, `rho_tot`, `rho_a`, `rho_w`, `T_dp`, `T_wb`
Input: `T`, `p_tot`, `rh`, `w`, `p_w`, `h`, `T_dp` (dew point), `T_wb` (wet bulb)

German notation works as well: `x` for the humidity ratio, `phi` for the relative humidity, `p` for
the total pressure, and `v` (specific volume per kg dry air) as output.
A state with more water vapour than saturated air can hold (w > w_s at T, p) is reported
("Zustand übersättigt") instead of returning values - the condensate belongs into the balance.
Two inputs that both describe the water content (`w`, `p_w`, `T_dp`) do not fix the temperature
and are reported. The function name may be written in any case (`HumidAir`, `humidair`, `HUMIDAIR`).

### Mathematics
`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `ln`, `log10`, `lg`, `sqrt`, `abs`, `sign`, `ceil`, `floor`, `round`, `max`, `min`, `IF`, `value`, `quantity`, `pi`

`round` rounds half away from zero (2.5 → 3, −2.5 → −3). `sign(x)` is −1 for x < 0, 0 for x = 0 and
1 for x > 0 - a plain number, whatever unit x has (pressure drop with the direction of the flow:
`dp = C*V_dot^2*sign(V_dot)`). Function names are lower case (`SIN(30)` is reported with the correct
spelling).

### Constants (`name#`)

Built-in constants are written with a trailing `#`. They live in their own name space: a variable
`sigma`, `g` or `R` of the sheet stays free and cannot overwrite a constant, and a constant cannot be
assigned (`sigma# = ...` is reported). Each constant carries its unit and is listed in the results.
Insert them with the button *Constants* above the equations or *Edit > Insert Constant*.

| Name | Value (SI) | Unit | Meaning |
|---|---|---|---|
| `sigma#` | 5.670374419e-08 | W/(m^2*K^4) | Stefan-Boltzmann constant |
| `g#` | 9.80665 | m/s^2 | standard gravity |
| `R#` | 8.314462618 | J/(mol*K) | molar gas constant |
| `k#` | 1.380649e-23 | J/K | Boltzmann constant |
| `N_A#` | 6.02214076e+23 | 1/mol | Avogadro constant |
| `F#` | 96485.33212 | C/mol | Faraday constant |
| `h#` | 6.62607015e-34 | J*s | Planck constant |
| `c#` | 299792458 | m/s | speed of light in vacuum |
| `e#` | 1.602176634e-19 | C | elementary charge |
| `C_1#` | 3.741771852e-16 | W*m^2 | first radiation constant |
| `C_2#` | 0.01438776878 | m*K | second radiation constant |
| `b#` | 0.002897771955 | m*K | Wien displacement constant |
| `p_n#` | 101325 | Pa | standard pressure (1 atm) |
| `T_n#` | 273.15 | K | standard temperature (0 °C) |

```
Q = eps*sigma#*A*(T_1^4 - T_2^4)       {Stefan-Boltzmann; identical to Stefan_Boltzmann(T)}
F_G = m*g#
rho_n = p_n#*M/(R#*T_n#)               {density at standard conditions}
U_0 = -dg/(2*F#)                       {cell voltage}
```

### Radiation
`Eb`, `Blackbody`, `Blackbody_cumulative`, `Wien`, `Stefan_Boltzmann`

Like everything else, radiation quantities are SI internally: wavelengths in m
(`L = 5 µm` → 5e-6 m), `Eb` in W/m³ (displayed as W/(m²·µm)), `Wien` in m
(displayed in µm). Plain numbers are SI like everywhere: `Eb(1000, 5)` and `L = 5` mean
5 m - write `5 µm` (a number as wavelength in a call gives a hint ⓘ).
Units may also be written directly in the arguments: `Eb(500 °C, 5 µm)`.

### Heat Transfer (`Nusselt`, `ViewFactor`, `Effectiveness`, `CorrectionFactor`)

Four functions in the style of `HumidAir`: the first argument names the arrangement, the others
are written as `name=value`. The button *Functions* above the equations opens a window with a
sketch of every arrangement and inserts the call - there is no need to remember the names.

```
{Water in a pipe: heat transfer coefficient}
d = 20 mm
L = 4 m
Re_d = 3.6e4
Pr = 4.3
lambda_w = 0.63 W/(m*K)
Nu_d = Nusselt(pipe, Re=Re_d, Pr=Pr, d=d, L=L)     {laminar, transition and turbulent}
alpha = Nu_d*lambda_w/d

{Counterflow heat exchanger, NTU method}
C_dot_h = 2 kW/K                      {capacity rates C_dot = m_dot·c_p of the hot and the cold stream}
C_dot_c = 4 kW/K
UA = 5 kW/K                           {overall conductance U·A}
T_h_in = 90 °C
T_c_in = 20 °C
C_dot_min = min(C_dot_h, C_dot_c)
C_dot_max = max(C_dot_h, C_dot_c)
C_star = C_dot_min/C_dot_max
NTU = UA/C_dot_min
eps = Effectiveness(counterflow, NTU=NTU, C=C_star)
Q_dot = eps*C_dot_min*(T_h_in - T_c_in)

{The same streams in cross flow, LMTD method: Q_dot = U·A·ΔT_log·F}
F = CorrectionFactor(crossflow_unmixed, NTU=NTU, C=C_star)

{Floor and ceiling of a room}
phi_12 = ViewFactor(rectangles_parallel, x=5 m, y=4 m, L=2.6 m)
```

- The result is dimensionless: the mean Nusselt number, the view factor from surface 1 to
  surface 2, the effectiveness, the correction factor.
- **Heat exchangers**: `Effectiveness` and `CorrectionFactor` use the same two quantities,
  NTU = U·A/Ċ<sub>min</sub> and the argument `C` = Ċ<sub>min</sub>/Ċ<sub>max</sub> (C\*, between 0 and 1).
  Ċ = ṁ·c<sub>p</sub> is the capacity rate of a stream, Ċ<sub>min</sub> and Ċ<sub>max</sub> the smaller and
  the larger one of the hot and the cold stream, U·A the overall conductance. NTU method:
  Q̇ = ε·Ċ<sub>min</sub>·(T<sub>h,in</sub> - T<sub>c,in</sub>). LMTD method: Q̇ = U·A·ΔT<sub>log</sub>·F with
  ΔT<sub>log</sub> = [(T<sub>h,in</sub> - T<sub>c,out</sub>) - (T<sub>h,out</sub> - T<sub>c,in</sub>)] / ln[(T<sub>h,in</sub> - T<sub>c,out</sub>)/(T<sub>h,out</sub> - T<sub>c,in</sub>)].
  In the sheet these are ordinary names (`C_dot_min`, `C_dot_max`, `C_star`, `UA`, `Q_dot`); the window and
  the help show them with the dot and the index as above.
- **Characteristic length**: every Nusselt correlation belongs to the length shown in the window
  (e.g. `cylinder_cross`: `L = π/2·D`). `Re` or `Ra` and `alpha = Nu·lambda/L` use the same length.
- Lengths may have any unit (only their ratios count). Angles as in `sin`/`cos`: a number is in
  degrees, a quantity with a unit (`30 deg`, `0.5 rad`) is converted.
- Unknown arguments are solved for like any other unknown: `Re` from `Nu`, `NTU` from `eps`, a
  distance from the view factor.
- **Radiant temperature at a point of a long room (2-D)**: `cylinder_plate` is the view factor from a
  thin cylindrical sensor to a surface (mean radiant temperature, σ·T<sub>r</sub>⁴ = Σ φ·J),
  `element_plate_parallel` and `element_plate_perpendicular` are those of one side of a small plane
  element (plane radiant temperature; the difference of the two sides is the radiant temperature
  asymmetry of ISO 7726 / ISO 7730). Surface 1 is the sensor or the element, so the result enters
  the balance directly. Splitting a cylindrical sensor into two halves instead is not equivalent:
  a plane element weights the directions with the cosine of the angle to its normal.

```
{Long room 6 m x 3 m, point 0.5 m from the facade at half height:}
{upper side of a horizontal plane element - facade, ceiling, back wall}
F_1 = ViewFactor(element_plate_perpendicular, H=1.5 m, C=0.5 m)
F_2 = ViewFactor(element_plate_parallel, A=-0.5 m, B=5.5 m, H=1.5 m)
F_3 = ViewFactor(element_plate_perpendicular, H=1.5 m, C=5.5 m)
J_1 = 474.4 W/m^2
J_2 = 421.7 W/m^2
J_3 = 441.7 W/m^2
sigma#*T_pr^4 = F_1*J_1 + F_2*J_2 + F_3*J_3

{thin cylindrical sensor at the same point: view factor to the facade}
F_S1 = ViewFactor(cylinder_plate, A=-1.5 m, B=1.5 m, H=0.5 m)
```

  F_1 + F_2 + F_3 = 0.3419 + 0.6405 + 0.0176 = 1, T_pr = 23.66 °C, F_S1 = 0.3976.
- **Range of validity**: outside the range of a correlation the value is still calculated and a
  hint ⓘ names the quantity and the range. What cannot be calculated (Re ≤ 0, an angle outside
  a table, an impossible geometry) is an error.
- `pipe` and `pipe_q` cover laminar, transitional and turbulent flow in one function (continuous
  in Re, as in the VDI Heat Atlas); the correlations for layers keep the jumps of the source.
- **Correction factor F**: F is 1 for counterflow; for the other arrangements the values are the
  approximation of the VDI Heat Atlas, `F = 1/(1 + a·C*^(d·b)·NTU^b)^c`. This equation is symmetric
  in the two streams only for d = 0.5. For tube rows and plate heat exchangers (d ≠ 0.5) F depends
  on which stream carries Ċ<sub>min</sub>, so these arrangements are listed twice
  (`..._cmin_tubes` / `..._cmin_outside`; `plate_1_2` / `plate_2_1`: the passes of the stream with
  Ċ<sub>min</sub> come first) - the sketches mark the two streams, and the second arrangement uses the
  exponent `(1 - d)·b`. For F ≥ 0.75 the approximation is within 2.5 % of the exact solution if
  `C*` ≥ 0.5 and within 6.5 % if `C*` ≥ 0.2.
  `CorrectionFactor(effectiveness, eps=..., NTU=..., C=...)` is exact for every arrangement
  (F = NTU of the counterflow exchanger with the same effectiveness / NTU).

Sources: VDI Heat Atlas (VDI-Wärmeatlas, 11th ed., 2013) for the Nusselt correlations, with
Churchill/Bernstein (1977), Dittus/Boelter (1930) and Hollands et al. (1976) as alternatives;
Marek/Nitsche (2007) and Hamilton/Morgan (1952) for the view factors (the plane element and the
cylindrical sensor in 2-D follow from the kernel ½·cos β dβ and from reciprocity); Mitchell/Braun (2012) for the
ε-NTU relations. All view factors and ε-NTU relations are checked against independent numerical
solutions (`test_waermeuebertragung.py`): numerical integration of the radiation exchange, numerical
solution of the heat exchanger balances. `crossflow_unmixed` is the common approximation (up to
about 4 % from the exact solution), `crossflow_unmixed_exact` the exact series; `crossflow_2pass`
and `crossflow_3pass` are approximations from Mitchell/Braun (within 0.008 and 0.005 in ε of the
exact solution up to NTU = 5 when both streams are unmixed within a pass and mixed between the
passes). The correction factors F are checked against the exact solution of each arrangement; this
check also shows for which stream the constants of the unsymmetric arrangements were fitted.

**Nusselt** - Nusselt Correlations

| Arrangement | Arguments | Description | Characteristic length, validity |
|---|---|---|---|
| `plate` | Re, Pr | Flat plate in parallel flow | L = plate length; 10 < Re < 1e7, 0.5 < Pr < 2000 |
| `plate_laminar` | Re, Pr | Flat plate, laminar boundary layer | L = plate length; Re < 1e5, Pr > 0.5 |
| `plate_turbulent` | Re, Pr | Flat plate, turbulent boundary layer | L = plate length; 5e5 < Re < 1e7, 0.5 < Pr < 2000 |
| `plate_unheated_start` | Re, Pr, L_0, L | Flat plate with unheated starting length (laminar) | L = total length; Re < 1e5 |
| `cylinder_cross` | Re, Pr | Cylinder in cross flow | L = π/2·D; 10 < Re < 1e7, 0.6 < Pr < 1000 |
| `cylinder_inclined` | Re, Pr, phi | Cylinder in inclined flow | L = π/2·D; 10 < Re < 1e7, 0.6 < Pr < 1000, 20° ≤ φ ≤ 90° |
| `cylinder_churchill_bernstein` | Re, Pr | Cylinder in cross flow (Churchill-Bernstein) | L = D (diameter); Re·Pr ≥ 0.2 |
| `sphere` | Re, Pr | Sphere in a flow | L = D (diameter); 1 < Re < 1e6, 0.7 < Pr < 600 |
| `pipe` | Re, Pr, d, L | Pipe flow, constant wall temperature | L = d; Re ≤ 1e6, d/L ≤ 1, 0.6 ≤ Pr ≤ 1000 |
| `pipe_q` | Re, Pr, d, L | Pipe flow, constant heat flux | L = d; Re ≤ 1e6, d/L ≤ 1, 0.7 ≤ Pr ≤ 1000 |
| `pipe_developed` | Re, Pr, d, L | Laminar pipe flow, developed, constant wall temperature | L = d; Re < 2300 |
| `pipe_developed_q` | Re, Pr, d, L | Laminar pipe flow, developed, constant heat flux | L = d; Re < 2300 |
| `pipe_dittus_boelter` | Re, Pr, n | Turbulent pipe flow (Dittus-Boelter) | L = d; Re ≥ 1e4, 0.6 ≤ Pr ≤ 160, L/d ≥ 10 |
| `free_vertical_plate` | Ra, Pr | Vertical wall | L = H (height); 0.1 < Ra < 1e12, Pr > 0.001 |
| `free_vertical_cylinder` | Ra, Pr, H, D | Vertical cylinder | L = H (height); 0.1 < Ra < 1e12, Pr > 0.001 |
| `free_inclined_down` | Ra, Pr, gamma | Inclined wall, heated side facing down | L = length along the slope; 0.1 < Ra < 1e12, Pr > 0.001 |
| `free_inclined_up` | Ra, gamma | Inclined wall, heated side facing up | L = length along the slope; Ra > Ra<sub>c</sub> |
| `free_horizontal_up` | Ra, Pr | Horizontal plate, heated side facing up | L = A/U; Pr > 0 |
| `free_horizontal_down` | Ra, Pr | Horizontal plate, heated side facing down | L = A/U; 1e3 < Ra·f<sub>1</sub>(Pr) < 1e10, Pr > 0.001 |
| `free_horizontal_cylinder` | Ra, Pr | Horizontal cylinder | L = π/2·D; Pr > 0 |
| `free_sphere` | Ra, Pr | Sphere | L = D (diameter) |
| `free_cube` | Ra, Pr | Cube | L = A/D, D = √(4·A<sub>proj</sub>/π) |
| `layer_horizontal` | Ra | Horizontal layer, heated from below | L = s |
| `layer_inclined` | Ra, Pr, gamma | Inclined layer, heated from below | L = s; Ra > 1.5e5, 0° ≤ γ ≤ 90° |
| `layer_inclined_hollands` | Ra, beta | Inclined air layer (Hollands) | L = s; air, 0° ≤ β ≤ 75°, H/s > 12 |
| `layer_vertical` | Ra, Pr, h, s | Vertical layer | L = s; 1e4 < Ra < 1e9, 1 < h/s < 80 |
| `mixed_aiding` | Nu_forced, Nu_free | Mixed convection, aiding flow | 0.1 ≤ Pr ≤ 100 |
| `mixed_opposing` | Nu_forced, Nu_free | Mixed convection, opposing flow | 0.1 ≤ Pr ≤ 100, Nu<sub>free</sub>/Nu<sub>forced</sub> < 0.8 |

**ViewFactor** - View Factors

| Arrangement | Arguments | Description | Note, validity |
|---|---|---|---|
| `plates_parallel` | B, H | Long parallel plates of equal width |  |
| `plates_parallel_symmetric` | B_1, B_2, H | Long parallel plates of different width |  |
| `plates_perpendicular` | B, H | Long perpendicular plates with a common edge |  |
| `plates_inclined` | alpha | Long plates of equal width with a common edge | 0° < α ≤ 180° |
| `triangle` | w_1, w_2, w_3 | Long enclosure of three plates |  |
| `cylinders_concentric` | R_1, R_2 | Long concentric cylinders | R<sub>2</sub> ≤ R<sub>1</sub> |
| `cylinders_parallel` | R_1, R_2, L | Long parallel cylinders |  |
| `plate_cylinder` | R, A, B, H | Long cylinder and parallel plate | H > R, B > A |
| `plate_cylinder_row` | D, L | Row of long cylinders and large plate | D ≤ L |
| `cylinder_plate` | A, B, H | Long cylinder (sensor) and parallel plate | B > A, cylinder radius < H |
| `element_plate_parallel` | A, B, H | Long plane element and parallel plate | H > 0, B > A |
| `element_plate_perpendicular` | H, C | Long plane element and perpendicular plate | H > 0, C ≥ 0 |
| `disks_coaxial` | R_1, R_2, L | Coaxial parallel disks |  |
| `rectangles_parallel` | x, y, L | Parallel rectangles of equal size |  |
| `rectangles_perpendicular` | x, y, z | Perpendicular rectangles with a common edge |  |
| `spheres_concentric` | R_1, R_2 | Concentric spheres | R<sub>2</sub> ≤ R<sub>1</sub> |
| `sphere_disk` | R, L | Sphere and coaxial disk | sphere radius < L |
| `sphere_rectangle` | x, y, z | Small sphere and rectangle |  |
| `element_rectangle_parallel` | a, b, c | Plane element and parallel rectangle |  |
| `element_rectangle_perpendicular` | a, b, c | Plane element and perpendicular rectangle |  |

**Effectiveness** - Heat Exchangers (ε-NTU)

Definitions for all arrangements: NTU = U·A/Ċ<sub>min</sub>, C\* = Ċ<sub>min</sub>/Ċ<sub>max</sub>

| Arrangement | Arguments | Description | Validity |
|---|---|---|---|
| `counterflow` | NTU, C | Counterflow |  |
| `parallelflow` | NTU, C | Parallel flow |  |
| `single_stream` | NTU | One stream at constant temperature (C\* = 0) |  |
| `crossflow_unmixed` | NTU, C | Cross flow, both streams unmixed |  |
| `crossflow_unmixed_exact` | NTU, C | Cross flow, both streams unmixed (exact) | NTU ≤ 1000 |
| `crossflow_cmax_mixed` | NTU, C | Cross flow, Ċ<sub>max</sub> mixed, Ċ<sub>min</sub> unmixed |  |
| `crossflow_cmin_mixed` | NTU, C | Cross flow, Ċ<sub>min</sub> mixed, Ċ<sub>max</sub> unmixed |  |
| `crossflow_mixed` | NTU, C | Cross flow, both streams mixed |  |
| `crossflow_2pass` | NTU, C | Cross-counterflow, two passes |  |
| `crossflow_3pass` | NTU, C | Cross-counterflow, three passes |  |
| `shell_tube` | NTU, C | Shell and tube, one shell pass |  |
| `shell_tube_n` | NTU, C, n | Shell and tube, n shell passes |  |

**CorrectionFactor** - LMTD Correction Factor F

Definitions for all arrangements: NTU = U·A/Ċ<sub>min</sub>, C\* = Ċ<sub>min</sub>/Ċ<sub>max</sub>

| Arrangement | Arguments | Description | Validity |
|---|---|---|---|
| `counterflow` | NTU, C | Counterflow |  |
| `parallelflow` | NTU, C | Parallel flow |  |
| `shell_tube` | NTU, C | Shell and tube, one shell pass, two tube passes |  |
| `shell_tube_4` | NTU, C | Shell and tube, one shell pass, four tube passes |  |
| `crossflow_unmixed` | NTU, C | Cross flow, both streams unmixed |  |
| `crossflow_npass` | NTU, C, n | Cross-counterflow, n tube rows, n passes | n ≥ 4 |
| `crossflow_2rows_cmin_tubes` | NTU, C | Cross flow, two tube rows, one pass, Ċ<sub>min</sub> in the tubes |  |
| `crossflow_3rows_cmin_tubes` | NTU, C | Cross flow, three tube rows, one pass, Ċ<sub>min</sub> in the tubes |  |
| `crossflow_2rows_2pass_cmin_tubes` | NTU, C | Cross-counterflow, two tube rows, two passes, Ċ<sub>min</sub> in the tubes |  |
| `crossflow_3rows_3pass_cmin_tubes` | NTU, C | Cross-counterflow, three tube rows, three passes, Ċ<sub>min</sub> in the tubes |  |
| `crossflow_2rows_cmin_outside` | NTU, C | Cross flow, two tube rows, one pass, Ċ<sub>min</sub> outside the tubes |  |
| `crossflow_3rows_cmin_outside` | NTU, C | Cross flow, three tube rows, one pass, Ċ<sub>min</sub> outside the tubes |  |
| `crossflow_2rows_2pass_cmin_outside` | NTU, C | Cross-counterflow, two tube rows, two passes, Ċ<sub>min</sub> outside the tubes |  |
| `crossflow_3rows_3pass_cmin_outside` | NTU, C | Cross-counterflow, three tube rows, three passes, Ċ<sub>min</sub> outside the tubes |  |
| `plate_1_2` | NTU, C | Plate heat exchanger, Ċ<sub>min</sub> in 1 pass, Ċ<sub>max</sub> in 2 passes |  |
| `plate_1_3` | NTU, C | Plate heat exchanger, Ċ<sub>min</sub> in 1 pass, Ċ<sub>max</sub> in 3 passes |  |
| `plate_1_4` | NTU, C | Plate heat exchanger, Ċ<sub>min</sub> in 1 pass, Ċ<sub>max</sub> in 4 passes |  |
| `plate_2_1` | NTU, C | Plate heat exchanger, Ċ<sub>min</sub> in 2 passes, Ċ<sub>max</sub> in 1 pass |  |
| `plate_3_1` | NTU, C | Plate heat exchanger, Ċ<sub>min</sub> in 3 passes, Ċ<sub>max</sub> in 1 pass |  |
| `plate_4_1` | NTU, C | Plate heat exchanger, Ċ<sub>min</sub> in 4 passes, Ċ<sub>max</sub> in 1 pass |  |
| `effectiveness` | eps, NTU, C | Any arrangement: F from the effectiveness (exact) |  |

## Error Analysis

Errors are analysed generically, never by recognising particular equations (messages are in
German):

- syntax errors per line with their position (`▶`), e.g. a decimal comma, a non-ASCII name
  (`η`), a continuation line without `...` and outside an open bracket
- the structure of the system with a Dulmage-Mendelsohn decomposition: which unknowns are
  under-determined, which equations over-determine something - even when the total counts match
- unknowns that could not be solved numerically, with their lines and the evaluation error of a
  property function (outside the data range, supersaturated humid air, 0/0); the same cause is
  named once
- contradictory systems ("Widersprüchliches System" with the given and the computed value) and
  non-unique solutions ("Lösung nicht eindeutig")
- hints (ⓘ, the calculation is unchanged): names that look like a typo of existing names
  (`r_1h_i` = `r_1` + `h_i`), a number without unit next to a non-SI input (`24 - t_S` with
  `t_S` in h), `T + 273.15` (T is already in K), a wavelength without unit, `quality = -1`
  outside the two-phase region, a species left out of `EQUILIBRIUM` (outside its data range)

## Unit System

The solver supports automatic unit handling and propagation:

### Specifying Units

```
T_s = 90 °C
p = 1 bar
sigma = 5.67e-8 W/m^2K^4
L = 4 µm
A = 50 cm^2
V = 200 L
```

Every unit is converted to SI for the calculation (also cm², L, kW/m², kW/(m²K),
mPa·s, mm²/s, µm). Exponents may be written without `^` (`20 cm2`, `500 m3/h`,
`10 W/m2K`, `5.67e-8 W/m2K4`) or as superscripts (`W/(m²·K⁴)`, `0.3 h⁻¹`), and `·` is accepted as
multiplication (`W/(m²·K)`). `%` and `‰` are units
(`eta = 89.2 %` is 0.892, also `rh=50 %` in function arguments). Prefixed units in a
denominator stay prefixes (`kg/kWh`, `1/kPa`, `kg/MJ`), °C in a compound unit is a kelvin-sized
difference (`2 °C/h`, `1/°C`, `W/(m²·°C)`), and `rpm` / `U/min` mean revolutions per minute
(1/min, as in u = π·D·n). Resistances may be written `ohm`, `Ω`, `Ohm`, `kΩ` (e.g. an area
specific resistance `ASR = 0.5 Ω*cm²`). Assigning the same quantity twice (`x = 5`, later `x = 3`) is reported
as a contradiction instead of silently using the last value. A check equation (a quantity that is
given and also follows from the equations) holds if both sides agree within 0.1 %: a rounded
control value (`Q_dot = 4.18 kW` for 4.1823 kW) is accepted, 4.3 kW is a contradiction - in every
notation (`Q = m*c*(T_1 - T_2)`, `Q - m*c*(T_1 - T_2) = 0`). Only the unit symbols of the program
are accepted: the symbols of its own tables (kW, min, m3/h, l/d, kWh/a, °C, ...), an SI prefix
before an SI unit (`hPa`, `µm`, `kmol`, `MWh`, `daN`), and written-together symbols as before
(`kJ/kgK`). Everything else is an unknown unit and reported with the line - `5 Min` (pint would
read mega-inch), `75 PS`, `20 qm`, `5 KW` (hint: `kW`), `T = 20 Grad`, `20 ct/kWh`, and `h3 = 2 h1`
(a forgotten `*`: a digit 1 after a unit symbol is not an exponent). Units in function
arguments are checked against the expected dimension (`T=` temperature, `p=`
pressure, ...). Numbers without unit are SI values, also in equations: in `24/(24 - t_S)`
with `t_S = 2 h` the 24 is 24 s - a hint (ⓘ) points this out (define `t_d = 24 h`). Python keywords may be used as variable names, e.g.
`lambda = 0.04 W/mK` for a thermal conductivity.

### Automatic Unit Propagation

Units are automatically derived for calculated variables:

```
h = 25 W/m^2K           {heat transfer coefficient}
T_s = 90 °C
T_inf = 20 °C
q_dot = h*(T_s - T_inf)  {automatically gets W/m^2}
```

### Supported Unit Types

Any unit known to [pint](https://pint.readthedocs.io) can be used and is converted to SI; the
table lists the usual ones (all checked). Exponents may be written as `^4`, `4` or `⁴` (any
superscript digits, also negative: `s⁻¹`, `kg·m⁻³`), products
as `*` or `·`; a denominator without brackets is read as a whole (`W/m^2K` = W/(m²·K),
`kJ/kgK` = kJ/(kg·K)), with or without brackets (`kJ/(kgK)`, `W/(mK)` = W/(m·K)). Symbols written
together are only split at a capital letter or °C/°F and only into unit symbols the program itself
uses; words such as `Tag`, `Std`, `Pers` are unknown units (`120 l/Tag` is an error, use `l/d`).

| Category | Examples |
|----------|----------|
| Temperature (absolute) | °C, K, °F |
| Temperature difference | K (°C/°F are always absolute; in compound units °C is a difference: `2 °C/h`, `W/(m²·°C)`) |
| Pressure | Pa, hPa, kPa, MPa, bar, mbar, atm, psi |
| Energy | J, kJ, MJ, kWh, MWh |
| Power, heat flow | W, kW, MW |
| Force | N, kN |
| Length, wavelength | m, km, cm, mm, µm, nm |
| Area, volume | m², cm², mm², m³, dm³, L |
| Mass | kg, g, t |
| Mass flow | kg/s, kg/h, t/h |
| Volume flow | m³/s, m³/h, L/s, L/min, L/h |
| Velocity, acceleration | m/s, km/h, m/s² |
| Time | s, min, h, d, a |
| Frequency, rotational speed | Hz, 1/s, 1/h, rpm, U/min, rps (revolutions, u = π·D·n) |
| Angle, angular velocity | deg, rad, rad/s, deg/h (SI rad internally) |
| Heat flux, power density | W/m², W/m³ |
| Heat flow per length (pipe, 2-D section) | W/m, kW/m |
| Heat transfer coefficient, U-value / UA-value | W/(m²·K), W/m²K / W/K |
| Thermal conductivity | W/(m·K), W/mK |
| Thermal resistance | m²K/W |
| Specific enthalpy, heat capacity, entropy | J/kg, kJ/kg, J/(kg·K), kJ/(kg·K), kJ/kgK |
| Density, specific volume | kg/m³, m³/kg |
| Dynamic / kinematic viscosity | Pa·s, mPa·s / m²/s, mm²/s |
| Amount of substance, molar flow | mol, kmol, mol/s, kmol/h |
| Molar mass, molar quantities | kg/kmol, g/mol, kJ/mol, J/(mol·K) |
| Electrochemistry | V, mV, A, A/m², A/cm², C/mol, Ω (ohm), kΩ, Ω·cm² |
| Energy per area / volume, annual energy | kWh/m², kJ/m³, kWh/a |
| Radiation | W/(m²·K⁴), W/m2K4, W/m^2K^4, W/(m²·µm) |
| Expansion coefficient, specific consumption | 1/K, kg/kWh |
| Ratios | %, ‰, ppm (dimensionless) |

### Dimensional Analysis

The solver automatically:
- Propagates units through algebraic expressions
- Handles exponents (e.g., `T^4` with temperature units)
- Recognizes dimensionless quantities (Nusselt, Grashof, Prandtl numbers)
- Validates unit consistency in equations

### Settings

The Settings dialog sets the display units of temperatures (°C/K), pressures (bar/Pa), energies
and specific values (kJ/J) and powers (kW/W); they act immediately on results, parameter studies
and plots. Other quantities keep the unit they were entered in or derived with (MW, kWh,
W/(m²K), ...), and every result can be switched to a compatible unit in the Results tab. The
font size is set in the View menu.

## Tests

```bash
python3 test_regressions.py       # parser, solver, unit system
python3 test_unit_constraints.py  # unit propagation and dimension checks
python3 test_berechnungen.py      # 82 problems, with and without units
python3 test_optimierung.py       # MINIMIZE/MAXIMIZE against analytic/scipy references
python3 test_waermeuebertragung.py  # Nusselt, ViewFactor, Effectiveness, CorrectionFactor vs. numerical solutions
python3 test_gui.py               # headless GUI (briefly takes focus - don't type)
```

`test_regressions.py` covers the parser (assignment detection, vectors, unit sweeps,
keywords, comments), the solver (root selection, contradiction detection, parameter
studies, tearing, determinism) and the unit system (SI conversion, start values,
delta_K, offset conversions, radiation). `test_berechnungen.py` solves thermodynamics
and heat-transfer problems both with and without units and compares them with
independently computed reference values (CoolProp, analytical solutions, literature values
for heating values and fuel cell voltages).
The computing modules also have a self-test: `python3 <module>.py` (parser, solver, optimizer, units,
unit_constraints, thermodynamics, humid_air, radiation, ideal_gas, equilibrium, heat_transfer,
pdf_export). `python3 sketches.py` draws the sketches of the function window again.

## License

MIT License (see [LICENSE](LICENSE)) - except the files in `data/nasa/`, see below.

### Data source: NASA thermodynamic database (`data/nasa/`)

The property data of ideal gases and condensed species (`IG:`) are taken from the file
`thermo.inp` of NASA CEA (<https://github.com/nasa/cea>, commit `2f79a64`, copied on
2026-10-12, **unchanged**). They are licensed under the Apache License 2.0, see
`data/nasa/LICENSE.txt` and `data/nasa/NOTICE.txt` (Copyright 2025, United States Government
as represented by the Administrator of the National Aeronautics and Space Administration).
Source: B. J. McBride, M. J. Zehe, S. Gordon, *NASA Glenn Coefficients for Calculating
Thermodynamic Properties of Individual Species*, NASA TP-2002-211556 (2002).

- `data/nasa/*` is excluded from the MIT license of this project; the rest of the code,
  including the reader `ideal_gas.py`, is MIT.
- Keep `LICENSE.txt` and `NOTICE.txt` together with `thermo.inp` - also in packages and
  installers built from this repository.
- The data are provided by NASA without warranty; this project checks them with tests against
  reference values. Naming the source does not imply endorsement by NASA.
- `ideal_gas.py` reads the file as it is (it skips species without temperature range and empty
  ranges with Tmax ≤ Tmin) - the file itself is not modified.

## Contributions

Contributions are welcome! Please create a pull request or open an issue.
