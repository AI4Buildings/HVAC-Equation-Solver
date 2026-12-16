"""
Regressionstests für unit_constraints.py (Einheiten-Propagation und Dimensionsprüfung).

Ausführen mit:  python3 test_unit_constraints.py
"""
import itertools
import json
import os
import subprocess
import sys
import warnings

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)
warnings.filterwarnings("ignore")

from unit_constraints import (analyze_equation, check_equation_dimensions, check_all_unit_consistency,
                              compute_expression_dimension, propagate_all_units_complete,
                              unit_from_dimensionality)
from units import ureg, normalize_unit

PASSED = []
FAILED = []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(("OK  " if cond else "FAIL"), name, extra)


def same_dim(label, expected):
    """Gleiche physikalische Dimension (Labels sind nur Anzeige-Einheiten)."""
    if label is None:
        return False
    if label == '' or expected == '':
        return label == expected
    try:
        a = ureg.Quantity(1.0, normalize_unit(label)).dimensionality
        b = ureg.Quantity(1.0, normalize_unit(expected)).dimensionality
        return a == b
    except Exception:
        return False


def eqs(*lines):
    """{parsed_key: original} - Schlüssel sind für die Propagation irrelevant."""
    return {f"eq{i}": line for i, line in enumerate(lines)}


def propagate(lines, known):
    return propagate_all_units_complete(eqs(*lines), dict(known))


def warnings_for(lines, known):
    return check_all_unit_consistency({}, eqs(*lines), dict(known))


# ---------------------------------------------------------------------------
print("=== #1 Zahlenliterale in Summen sind dimensionsneutral ===")

system = ["T_out = T_s - 2",
          "h_out = enthalpy(water, T=T_out, p=p)",
          "m*(h_in - h_out) = UA*(T_s - T_amb)"]
known = {'p': 'Pa', 'm': 'kg/s', 'T_amb': 'K', 'UA': 'W/K', 'h_in': 'J/kg'}
for order in (system, list(reversed(system))):
    r = propagate(order, known)
    check(f"T_out = T_s - 2 -> T_s, T_out in K (Reihenfolge {order[0][:8]}...)",
          r.get('T_s') == 'K' and r.get('T_out') == 'K', str(r))
r = analyze_equation('T_2 = 10 + T_1', {'T_1': 'K'})
check("T_2 = 10 + T_1 -> K", r.get('T_2') == 'K', str(r))
r = analyze_equation('T_2 = T_1 + 10', {'T_1': 'K'})
check("T_2 = T_1 + 10 -> K", r.get('T_2') == 'K', str(r))
r = analyze_equation('p_2 = 0.2 + p_1', {'p_1': 'Pa'})
check("p_2 = 0.2 + p_1 -> Druck", same_dim(r.get('p_2'), 'Pa'), str(r))
r = analyze_equation('eta = 1 - T_c/T_h', {'T_c': 'K'})
check("eta = 1 - T_c/T_h -> eta '', T_h K", r.get('eta') == '' and r.get('T_h') == 'K', str(r))

# Ende-zu-Ende: Startwerte aus der Propagation -> Lösung unabhängig von der Reihenfolge
try:
    from parser import parse_equations
    from solver import solve_system
    from units import get_initial_from_unit
    base = "p = 1 bar\nm = 0.5 kg/s\nT_amb = 20 °C\nUA = 100 W/K\nh_in = 400 kJ/kg\n"
    for body in ("T_out = T_s - 2\nh_out = enthalpy(water, T=T_out, p=p)\nm*(h_in - h_out) = UA*(T_s - T_amb)\n",
                 "h_out = enthalpy(water, T=T_out, p=p)\nm*(h_in - h_out) = UA*(T_s - T_amb)\nT_out = T_s - 2\n"):
        e, v, consts, sw, orig, uv = parse_equations(base + body)
        ku = {k: x.calc_unit for k, x in uv.items() if x.calc_unit}
        units = propagate_all_units_complete(orig, ku)
        init = {var: get_initial_from_unit(units[var]) for var in v if var in units}
        ok, sol, msg = solve_system(e, v, init, constants=consts, original_equations=orig)
        check("Solve mit T_out = T_s - 2 (beide Reihenfolgen)",
              ok and abs(sol.get('T_s', 0) - sol.get('T_out', 0) - 2) < 1e-6 and sol.get('T_s', 0) > 300,
              msg)
except Exception as ex:  # pragma: no cover
    check("Solve mit T_out = T_s - 2 (beide Reihenfolgen)", False, repr(ex))

# ---------------------------------------------------------------------------
print("=== #4 'e' ist eine normale Variable ===")

r = analyze_equation('R*k*A = e', {'e': 'm', 'k': 'W/(m*K)', 'A': 'm^2'})
check("R*k*A = e -> R in K/W", same_dim(r.get('R'), 'K/W'), str(r))
r = analyze_equation('R = e/(k*A)', {'e': 'm', 'k': 'W/(m*K)', 'A': 'm^2'})
check("R = e/(k*A) -> K/W", same_dim(r.get('R'), 'K/W'), str(r))
w = warnings_for(["R*k*A = e"], {'e': 'm', 'k': 'W/(m*K)', 'A': 'm^2'})
check("R*k*A = e ohne Dimensionsfehler", w == [], str([x.explanation for x in w]))

# ---------------------------------------------------------------------------
print("=== #5 sqrt, symbolische Exponenten, unbekannte Dimensionen ===")

fin = ["m = sqrt(h*P/(k*A_c))", "eta_f = tanh(m*L)/(m*L)"]
fin_known = {'h': 'W/(m^2*K)', 'P': 'm', 'k': 'W/(m*K)', 'A_c': 'm^2', 'L': 'm'}
r = propagate(fin, fin_known)
check("Rippe: m = sqrt(h*P/(k*A_c)) -> 1/m", same_dim(r.get('m'), '1/m'), str(r.get('m')))
check("Rippe: eta_f dimensionslos", r.get('eta_f') == '', str(r.get('eta_f')))
w = warnings_for(fin, fin_known)
check("Rippe: keine Unit-Warnung", w == [], str([x.explanation for x in w]))
fin2 = ["q = h*dT_s", "m = sqrt(h*P/(k*A_c))", "eta_f = tanh(m*L)/(m*L)"]
r = propagate(fin2, {'q': 'W/m^2', 'dT_s': 'delta_K', 'P': 'm', 'k': 'W/(m*K)', 'A_c': 'm^2', 'L': 'm'})
check("Rippe mit implizitem h: m -> 1/m, eta_f ''",
      same_dim(r.get('m'), '1/m') and r.get('eta_f') == '', str(r))
r = analyze_equation('k_f = (h*P/(k*A_c))^(1/2)', fin_known)
check("(…)^(1/2) -> 1/m", same_dim(r.get('k_f'), '1/m'), str(r))
r = analyze_equation('mu = mu_0*(T/T_0)^n', {'mu_0': 'Pa*s', 'T': 'K', 'T_0': 'K', 'n': ''})
check("mu = mu_0*(T/T_0)^n -> Pa*s", same_dim(r.get('mu'), 'Pa*s'), str(r))
r = analyze_equation('x = y^n', {'y': 'm', 'n': ''})
check("x = y^n (y dimensionsbehaftet) -> keine Willkür-Inferenz", 'x' not in r, str(r))
e = check_equation_dimensions('x = y^n', {'x': 'm', 'y': 'm', 'n': ''})
check("x = y^n -> keine Warnung", e is None, str(e))
r = analyze_equation('x = y^-1', {'y': 'm'})
check("x = y^-1 -> 1/m", same_dim(r.get('x'), '1/m'), str(r))
r = analyze_equation('x^0.5 = y', {'y': 'm'})
check("x^0.5 = y -> m^2", same_dim(r.get('x'), 'm^2'), str(r))
r = analyze_equation('x = exp(-a*t)', {'t': 's'})
check("x = exp(-a*t) -> a in 1/s", same_dim(r.get('a'), '1/s') and r.get('x') == '', str(r))

# ---------------------------------------------------------------------------
print("=== #6 Absolute Temperatur vs. Temperaturdifferenz ===")

absolute_cases = [
    ('T_2 = T_1 - dT', {'T_1': 'K', 'dT': 'delta_K'}, 'T_2'),
    ('T_2 = T_1 + dT', {'T_1': 'K', 'dT': 'delta_K'}, 'T_2'),
    ('T_s = T_inf - q/h', {'T_inf': 'K', 'q': 'W/m^2', 'h': 'W/(m^2*K)'}, 'T_s'),
    ('T_si = T_i - q*R_si', {'T_i': 'K', 'q': 'W/m^2', 'R_si': 'm^2*K/W'}, 'T_si'),
    ('T_2 = T_1 - eta*(T_1 - T_2s)', {'T_1': 'K', 'T_2s': 'K', 'eta': ''}, 'T_2'),
    ('T_2 = T_1 - Q/(m*c_p)', {'T_1': 'K', 'Q': 'W', 'm': 'kg/s', 'c_p': 'J/(kg*K)'}, 'T_2'),
    ('T_m = T_1 - (T_1 - T_2)/2', {'T_1': 'K', 'T_2': 'K'}, 'T_m'),
    ('T_3 = (T_1 + T_2)/2', {'T_1': 'K', 'T_2': 'K'}, 'T_3'),
    ('T_m = 0.5*(T_1 + T_2)', {'T_1': 'K', 'T_2': 'K'}, 'T_m'),
    ('T_sat_C = temperature(water, p=p, x=1) - 273.15', {'p': 'Pa'}, 'T_sat_C'),
]
for eq, k, var in absolute_cases:
    r = analyze_equation(eq, k)
    check(f"{eq} -> {var} absolut (K)", r.get(var) == 'K', str(r))

difference_cases = [
    ('theta = T_1 - T_2', {'T_1': 'K', 'T_2': 'K'}, 'theta'),
    ('theta = abs(T_1 - T_2)', {'T_1': 'K', 'T_2': 'K'}, 'theta'),
    ('theta = dT_a + dT_b', {'dT_a': 'delta_K', 'dT_b': 'delta_K'}, 'theta'),
    ('theta = eta*(T_1 - T_2)', {'T_1': 'K', 'T_2': 'K', 'eta': ''}, 'theta'),
    ('LMTD = (th_1 - th_2)/ln(th_1/th_2)', {'th_1': 'delta_K', 'th_2': 'delta_K'}, 'LMTD'),
    ('theta = max(T_1 - T_2, T_1 - T_3)', {'T_1': 'K', 'T_2': 'K', 'T_3': 'K'}, 'theta'),
    ('dT_1 = T_h_in - T_c_out', {'T_h_in': 'K', 'T_c_out': 'K'}, 'dT_1'),
]
for eq, k, var in difference_cases:
    r = analyze_equation(eq, k)
    check(f"{eq} -> {var} Differenz (delta_K)", r.get(var) == 'delta_K', str(r))

r = propagate(["T_1 = T_x - 2", "x = (T_1 - T_0)/2"], {'T_x': 'K', 'T_0': 'K'})
check("Ketten: T_1 = T_x - 2 absolut, x = (T_1-T_0)/2 Differenz",
      r.get('T_1') == 'K' and r.get('x') == 'delta_K', str(r))
r = propagate(["T_m = (T_1 + T_2)/2"], {'T_m': 'K', 'T_1': 'K'})
check("Mittelwert rückwärts: T_2 absolut", r.get('T_2') == 'K', str(r))
r = analyze_equation('p*v = R*T', {'p': 'Pa', 'v': 'm^3/kg', 'R': 'J/(kg*K)'})
check("p*v = R*T -> T absolut (Produkt allein bleibt K)", r.get('T') == 'K', str(r))
r = propagate(["T_w = T_m - Q/(alpha*A)", "theta_w = T_w - T_c"],
              {'T_m': 'K', 'T_c': 'K', 'Q': 'W', 'alpha': 'W/(m^2*K)', 'A': 'm^2'})
check("T_w = T_m - Q/(alpha*A) -> K, theta_w = T_w - T_c -> delta_K",
      r.get('T_w') == 'K' and r.get('theta_w') == 'delta_K', str(r))
r = propagate(["T_2 = T_1 - x"], {'T_1': 'K', 'T_2': 'K'})
check("T_2 = T_1 - x (T_1, T_2 absolut) -> x Differenz", r.get('x') == 'delta_K', str(r))

# ---------------------------------------------------------------------------
print("=== #7 max/min ===")

r = analyze_equation('Q_h = max(0, Q_d)', {'Q_d': 'W'})
check("Q_h = max(0, Q_d) -> Leistung", same_dim(r.get('Q_h'), 'W'), str(r))
r = analyze_equation('Q_h = min(Q_d, 0)', {'Q_d': 'W'})
check("Q_h = min(Q_d, 0) -> Leistung", same_dim(r.get('Q_h'), 'W'), str(r))
u = {'Q': 'W', 'm': 'kg/s', 'c_p': 'J/(kg*K)', 'T_1': 'K', 'T_2': 'K', 'T_3': 'K', 'Q_d': 'W', 'Q_h': 'W'}
e = check_equation_dimensions('Q = m*c_p*max(T_1 - T_2, T_1 - T_3)', u)
check("Q = m*c_p*max(dT...) -> keine Warnung", e is None, str(e))
e = check_equation_dimensions('Q_h = max(0, Q_d)', u)
check("Q_h = max(0, Q_d) -> keine Warnung", e is None, str(e))
e = check_equation_dimensions('Q = m*c_p*max(T_1, Q)', u)
check("max(T_1, Q) -> Dimensionsfehler erkannt", e is not None and e['type'] == 'dimension_mismatch', str(e))

# ---------------------------------------------------------------------------
print("=== #8 Einheiten werden normalisiert (W/m^2K = W/(m^2*K)) ===")

e = check_equation_dimensions('q = h*(T_s - T_inf)', {'q': 'W/m^2', 'h': 'W/m^2K', 'T_s': 'K', 'T_inf': 'K'})
check("W/m^2K wird als W/(m^2*K) gelesen", e is None, str(e))
e = check_equation_dimensions('Q = m*c_p*dT', {'Q': 'W', 'm': 'kg/s', 'c_p': 'J/kgK', 'dT': 'delta_K'})
check("J/kgK wird gelesen", e is None, str(e))
e = check_equation_dimensions('R = L/(k*A)', {'R': 'm^2K/W', 'L': 'm', 'k': 'W/mK', 'A': 'm^2'})
check("m^2K/W vs. L/(k*A) -> Dimensionsfehler erkannt (R ist K/W)", e is not None, str(e))
w = warnings_for(["q = h*(T_s - T_inf)"], {'q': 'W/m^2', 'T_s': 'K', 'T_inf': 'K'})
check("Propagiertes h prüft die eigene Gleichung ohne Warnung", w == [], str([x.explanation for x in w]))

# ---------------------------------------------------------------------------
print("=== #9 Literale in der Dimensionsprüfung ===")

u = {'T_s': 'K', 'T_out': 'K', 'T_1': 'K', 'T_2': 'K', 'm_1': 'kg/s', 'm_2': 'kg/s', 'm_3': 'kg/s',
     'm': 'kg/s', 'Q': 'W', 'F': 'W', 'g': 'm/s^2', 'mass': 'kg', 'c_p': 'J/(kg*K)'}
for eq in ('T_out = T_s - 2', 'T_2 = 10 + T_1', 'm_1 + m_2 - m_3 = 0', 'm_1 + m_2 - m_3 = 0.0',
           '0 = m_1 + m_2 - m_3', 'Q = m*c_p*(T_1 - T_2) + 5'):
    e = check_equation_dimensions(eq, u)
    check(f"'{eq}' -> keine Warnung", e is None, str(e))
e = check_equation_dimensions('Q = m + T_1', u)
check("'Q = m + T_1' -> Inkompatible Terme", e is not None and e['type'] == 'dimension_mismatch', str(e))
e = check_equation_dimensions('F = mass*g', u)
check("'F = mass*g' mit F: W -> Dimensionsfehler", e is not None, str(e))
d, missing = compute_expression_dimension('T_s - 2', u)
check("compute_expression_dimension('T_s - 2') = [temperature]",
      d == ureg.kelvin.dimensionality and missing == [], str(d))
w = warnings_for(["T_out = T_s - 2", "h_out = enthalpy(water, T=T_out, p=p)"], {'p': 'Pa'})
check("System mit T_out = T_s - 2 -> keine Unit-Warnung", w == [], str([x.explanation for x in w]))

# ---------------------------------------------------------------------------
print("=== #10 Geklammerte linke Seite ist kein Solver-Format ===")

r = analyze_equation('(m*h_1) - (m*h_2) = Q', {'m': 'kg/s', 'h_1': 'J/kg', 'h_2': 'J/kg'})
check("(m*h_1) - (m*h_2) = Q -> Q Leistung", same_dim(r.get('Q'), 'W'), str(r))
r = analyze_equation('(h_1 - h_2) - (h_3 - h_4) = 0', {'h_1': 'J/kg', 'h_2': 'J/kg', 'h_3': 'J/kg'})
check("(h_1 - h_2) - (h_3 - h_4) = 0 -> h_4", same_dim(r.get('h_4'), 'J/kg'), str(r))
r = analyze_equation('(h_2) - (h_1 + dh)', {'h_1': 'kJ/kg', 'dh': 'kJ/kg'})
check("Solver-Format (h_2) - (h_1 + dh) weiterhin unterstützt", same_dim(r.get('h_2'), 'J/kg'), str(r))
w = warnings_for(["(m*h_1) - (m*h_2) = Q"], {'m': 'kg/s', 'h_1': 'J/kg', 'h_2': 'J/kg'})
check("(m*h_1) - (m*h_2) = Q -> keine 'Einheit unbekannt'", w == [], str([x.explanation for x in w]))

# ---------------------------------------------------------------------------
print("=== #11 Funktionsargumente bei beliebiger linker Seite ===")

r = propagate(["Q/m = enthalpy(water, T=T_2, p=p) - h_1"], {})
check("Q/m = enthalpy(..., T=T_2, p=p) -> T_2: K, p: Pa", r.get('T_2') == 'K' and r.get('p') == 'Pa', str(r))
r = propagate(["Q/m = enthalpy(water, T=T_2, p=p) - h_1"], {'Q': 'W', 'm': 'kg/s', 'h_1': 'J/kg'})
check("Propagation: T_2 aus Funktionsargument", r.get('T_2') == 'K', str(r))
r = propagate(["E = Eb(T_s, L)"], {})
check("Eb(T_s, L) -> T_s: K, L: Wellenlänge", r.get('T_s') == 'K' and same_dim(r.get('L'), 'm'), str(r))
r = propagate(["h_m = enthalpy(water, T=(T_1 + T_2)/2, p=p)"], {'T_1': 'K', 'p': 'Pa'})
check("T=(T_1 + T_2)/2 -> T_2 absolut", r.get('T_2') == 'K', str(r))

# ---------------------------------------------------------------------------
print("=== #12 Reihenfolge- und Hash-Unabhängigkeit ===")

r1 = propagate(["theta = T_1 - T_2", "T_1 = temperature(water, p=p, x=1)"], {'T_2': 'K', 'p': 'Pa'})
r2 = propagate(["T_1 = temperature(water, p=p, x=1)", "theta = T_1 - T_2"], {'T_2': 'K', 'p': 'Pa'})
check("theta = T_1 - T_2 vor/nach Definition von T_1 -> delta_K",
      r1.get('theta') == 'delta_K' and r2.get('theta') == 'delta_K', f"{r1.get('theta')} / {r2.get('theta')}")

hx = ["dT_1 = T_h_in - T_c_out", "dT_2 = T_h_out - T_c_in", "dT_lm = (dT_1 - dT_2)/ln(dT_1/dT_2)",
      "Q = U*A*dT_lm", "Q = m_h*c_p*(T_h_in - T_h_out)", "T_m = (T_h_in + T_h_out)/2",
      "T_w = T_m - Q/(alpha*A)", "theta_w = T_w - T_c_in"]
hx_known = {'T_h_in': 'K', 'T_h_out': 'K', 'T_c_in': 'K', 'T_c_out': 'K', 'U': 'W/(m^2*K)',
            'Q': 'W', 'c_p': 'J/(kg*K)', 'alpha': 'W/(m^2*K)'}
results = set()
for perm in itertools.islice(itertools.permutations(hx), 0, 5040, 97):
    results.add(json.dumps(propagate(list(perm), hx_known), sort_keys=True))
check("Wärmeübertrager: alle Permutationen identisch", len(results) == 1, f"{len(results)} Varianten")
ref = json.loads(next(iter(results)))
check("Wärmeübertrager: Einheiten korrekt",
      ref.get('dT_1') == 'delta_K' and ref.get('dT_lm') == 'delta_K' and same_dim(ref.get('A'), 'm^2')
      and same_dim(ref.get('m_h'), 'kg/s') and ref.get('T_m') == 'K' and ref.get('T_w') == 'K'
      and ref.get('theta_w') == 'delta_K', str(ref))

script = ("import json,sys; sys.path.insert(0,'.');"
          "from unit_constraints import propagate_all_units_complete as p;"
          f"print(json.dumps(p({{f'e{{i}}': e for i, e in enumerate({hx!r})}}, {hx_known!r}), sort_keys=True))")
outs = set()
for seed in ('0', '1', '42', '12345'):
    env = dict(os.environ, PYTHONHASHSEED=seed)
    res = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env, cwd=PROJECT_DIR)
    outs.add(res.stdout.strip())
check("Unabhängig von PYTHONHASHSEED", len(outs) == 1 and next(iter(outs)) != '', str(len(outs)))

# ---------------------------------------------------------------------------
print("=== Labels für bisher nicht abgebildete Dimensionen ===")

label_cases = [('R = L/(k*A)', {'L': 'm', 'k': 'W/(m*K)', 'A': 'm^2'}, 'R', 'K/W'),
               ('UA = Q/dT', {'Q': 'W', 'dT': 'delta_K'}, 'UA', 'W/K'),
               ('C = m*c_p', {'m': 'kg', 'c_p': 'J/(kg*K)'}, 'C', 'J/K'),
               ('beta = 1/T', {'T': 'K'}, 'beta', '1/K'),
               ('nu = mu/rho', {'mu': 'Pa*s', 'rho': 'kg/m^3'}, 'nu', 'm^2/s'),
               ('mu = nu*rho', {'nu': 'm^2/s', 'rho': 'kg/m^3'}, 'mu', 'Pa*s'),
               ('q_v = Q/V', {'Q': 'W', 'V': 'm^3'}, 'q_v', 'W/m^3')]
for eq, k, var, expected in label_cases:
    r = analyze_equation(eq, k)
    check(f"{eq} -> Label '{expected}'", r.get(var) == expected, str(r))
lbl = unit_from_dimensionality(ureg.Quantity(1.0, 'kg*m/(s^3*K)').dimensionality)
check("Generisches SI-Label lesbar und pint-parsebar",
      'kelvin' not in lbl and ureg.Quantity(1.0, lbl).dimensionality == ureg.Quantity(1.0, 'kg*m/(s^3*K)').dimensionality,
      lbl)

# ---------------------------------------------------------------------------
print("=== ln(T_2) - ln(T_1) ===")

r = analyze_equation('ds = cp*(ln(T_2) - ln(T_1))', {'cp': 'J/(kg*K)', 'T_1': 'K', 'ds': 'J/(kg*K)'})
check("ds = cp*(ln(T_2) - ln(T_1)) -> T_2 K", r.get('T_2') == 'K', str(r))
r = analyze_equation('ds = cp*ln(T_2) - cp*ln(T_1)', {'cp': 'J/(kg*K)', 'T_1': 'K'})
check("ds = cp*ln(T_2) - cp*ln(T_1) -> T_2 K", r.get('T_2') == 'K', str(r))
r = analyze_equation('x*ln(x) = r', {'r': ''})
check("x*ln(x) = r -> x dimensionslos", r.get('x') == '', str(r))

# ---------------------------------------------------------------------------
print("=== Funktions-Ausgaben (var = func(...)) und Ausdrücke mit Funktionen ===")

func_cases = [
    ('h = enthalpy(water, T=T_1, p=p)', 'h', 'J/kg'),
    ('s = entropy(water, T=T_1, p=p)', 's', 'J/(kg*K)'),
    ('T = temperature(water, p=p, h=h_1)', 'T', 'K'),
    ('p_s = pressure(water, T=T_1, x=0)', 'p_s', 'Pa'),
    ('rho = density(water, T=T_1, p=p)', 'rho', 'kg/m^3'),
    ('v = volume(water, T=T_1, p=p)', 'v', 'm^3/kg'),
    ('x_q = quality(water, h=h_1, p=p)', 'x_q', ''),
    ('mu = viscosity(water, T=T_1, p=p)', 'mu', 'Pa*s'),
    ('k = conductivity(water, T=T_1, p=p)', 'k', 'W/(m*K)'),
    ('Pr = prandtl(water, T=T_1, p=p)', 'Pr', ''),
    ('c = soundspeed(air, T=T_1, p=p)', 'c', 'm/s'),
    ('h_a = HumidAir(h, T=T_1, rh=rh_1, p_tot=p)', 'h_a', 'J/kg'),
    ('w_a = HumidAir(w, T=T_1, rh=rh_1, p_tot=p)', 'w_a', 'kg/kg'),   # dimensionslos, Label kg/kg
    ('T_dp = HumidAir(T_dp, T=T_1, rh=rh_1, p_tot=p)', 'T_dp', 'K'),
    ('T_wb = HumidAir(T_wb, T=T_1, rh=rh_1, p_tot=p)', 'T_wb', 'K'),
    ('rho_a = HumidAir(rho_tot, T=T_1, rh=rh_1, p_tot=p)', 'rho_a', 'kg/m^3'),
    ('p_w = HumidAir(p_w, T=T_1, rh=rh_1, p_tot=p)', 'p_w', 'Pa'),
    ('E = Eb(T_1, L)', 'E', 'W/m^3'),
    ('lam = Wien(T_1)', 'lam', 'm'),
    ('E_tot = Stefan_Boltzmann(T_1)', 'E_tot', 'W/m^2'),
    ('f = Blackbody(T_1, 0.38, 0.75)', 'f', ''),
    ('f_c = Blackbody_cumulative(T_1, L)', 'f_c', ''),
    ('Q_dot = m_dot*(enthalpy(water, T=T_1, p=p) - h_1)', 'Q_dot', 'W'),
    ('T_sat_C = temperature(water, p=p, x=1) - 273.15', 'T_sat_C', 'K'),
    ('v_2 = 1/density(water, T=T_1, p=p)', 'v_2', 'm^3/kg'),
]
fk = {'T_1': 'K', 'p': 'Pa', 'h_1': 'J/kg', 'rh_1': '', 'L': 'm', 'm_dot': 'kg/s'}
for eq, var, expected in func_cases:
    r = analyze_equation(eq, fk)
    check(f"{eq} -> {var}: {expected or 'dimensionslos'}", same_dim(r.get(var), expected), str(r.get(var)))
r = analyze_equation('E = Eb(T_1, L)', fk)
check("Eb-Label 'W/(m^2*um)'", r.get('E') == 'W/(m^2*um)', str(r))
r = analyze_equation('lam = Wien(T_1)', fk)
check("Wien-Label 'um'", r.get('lam') == 'um', str(r))
r = analyze_equation('T_dp = HumidAir(T_dp, T=T_1, rh=rh_1, p_tot=p)', fk)
check("HumidAir(T_dp) -> 'K' (absolut)", r.get('T_dp') == 'K', str(r))

# ---------------------------------------------------------------------------
print("=== Beispiele aus der Dokumentation: keine Fehlalarme ===")

steam = ["h_1 = enthalpy(water, p=p_1, T=T_1)", "s_1 = entropy(water, p=p_1, T=T_1)",
         "h_2s = enthalpy(water, p=p_2, s=s_1)", "eta_s_i_T = (h_2-h_1)/(h_2s-h_1)",
         "p_4 = pressure(water, x=x_4, T=T_4)", "h_4 = enthalpy(water, x=x_4, T=T_4)",
         "W_dot_T = m_dot_1*(h_1-h_2)", "Q_dot = m_dot_1*(h_1-h_4)", "eta_th = W_dot_T/Q_dot"]
steam_known = {'m_dot_1': 'kg/s', 'T_1': 'K', 'p_1': 'Pa', 'p_2': 'Pa', 'eta_s_i_T': '', 'x_4': '', 'T_4': 'K'}
r = propagate(steam, steam_known)
check("Dampfkraftprozess: Einheiten",
      same_dim(r.get('h_2'), 'J/kg') and same_dim(r.get('W_dot_T'), 'W') and r.get('eta_th') == ''
      and same_dim(r.get('p_4'), 'Pa'), str(r))
w = warnings_for(steam, steam_known)
check("Dampfkraftprozess: keine Unit-Warnungen", w == [], str([x.explanation for x in w]))

humid = ["h_1 = HumidAir(h, T=T_1, rh=rh_1, p_tot=p)", "w_1 = HumidAir(w, T=T_1, rh=rh_1, p_tot=p)",
         "T_dp_1 = HumidAir(T_dp, T=T_1, rh=rh_1, p_tot=p)", "h_2 = HumidAir(h, T=T_2, rh=rh_2, p_tot=p)",
         "w_2 = HumidAir(w, T=T_2, rh=rh_2, p_tot=p)", "Q_dot_cool = m_dot_a*(h_1-h_2)",
         "m_dot_condensate = m_dot_a*(w_1-w_2)"]
humid_known = {'T_1': 'K', 'rh_1': '', 'p': 'Pa', 'T_2': 'K', 'rh_2': '', 'm_dot_a': 'kg/s'}
r = propagate(humid, humid_known)
check("Feuchte Luft: Einheiten",
      same_dim(r.get('Q_dot_cool'), 'W') and same_dim(r.get('m_dot_condensate'), 'kg/s')
      and r.get('T_dp_1') == 'K' and r.get('w_1') == 'kg/kg', str(r))
w = warnings_for(humid, humid_known)
check("Feuchte Luft: keine Unit-Warnungen", w == [], str([x.explanation for x in w]))

rad = ["Q_rad = epsilon * sigma * A * T_surface^4", "lambda_max = Wien(T_surface)",
       "E_spectral = Eb(T_surface, L)", "f_visible = Blackbody(T_surface, 0.38e-6, 0.75e-6)"]
rad_known = {'T_surface': 'K', 'epsilon': '', 'A': 'm^2', 'sigma': 'W/(m^2*K^4)', 'L': 'm'}
r = propagate(rad, rad_known)
check("Strahlung: Einheiten",
      same_dim(r.get('Q_rad'), 'W') and same_dim(r.get('lambda_max'), 'm')
      and same_dim(r.get('E_spectral'), 'W/m^3') and r.get('f_visible') == '', str(r))
w = warnings_for(rad, rad_known)
check("Strahlung: keine Unit-Warnungen", w == [], str([x.explanation for x in w]))

w = check_all_unit_consistency({'x': 2.86, 'r': 3.0}, {'(x*log(x)) - (r)': 'x*ln(x) = r'}, {'r': ''})
check("Einheitenloses System -> keine Unit-Warnungen", w == [])

print("=== Anzeige-Labels aus den Faktoren, IF/max, Herkunft dimensionsloser Größen ===")
r = propagate(["n = V_dot/V", "t = V/V_dot", "d = A/L", "w = q*t_B", "p = R*T/v", "F = m*a", "q_V = h/v"],
              {'V_dot': 'm^3/h', 'V': 'm^3', 'A': 'mm^2', 'L': 'mm', 'q': 'W/m', 't_B': 'h',
               'R': 'J/(kg*K)', 'T': 'K', 'v': 'm^3/kg', 'm': 'kg', 'a': 'm/s^2', 'h': 'kJ/kg'})
check("Gekürzte Einheit bleibt: V_dot/V -> 1/h, V/V_dot -> h, A/L -> mm",
      (r.get('n'), r.get('t'), r.get('d')) == ('1/h', 'h', 'mm'), str(r))
check("Leistung mal Zeit je Länge -> kWh/m (nicht N); Kraft bleibt N", (r.get('w'), r.get('F')) == ('kWh/m', 'N'), str(r))
check("Druck aus R*T/v bleibt bar (Energie je Volumen nur per Startwert-Einheit)",
      (r.get('p'), r.get('q_V')) == ('bar', 'bar'), str(r))
r = propagate(["V_a = IF(n, 3.5, V_1, V_1, V_2)", "V_b = max(V_1, V_2)", "L_a = min(L_1, L_2)"],
              {'V_1': 'm^3/h', 'V_2': 'm^3/h', 'n': '', 'L_1': 'mm', 'L_2': 'mm'})
check("IF/max/min mit gleicher Eingabe-Einheit behalten sie",
      (r.get('V_a'), r.get('V_b'), r.get('L_a')) == ('m^3/h', 'm^3/h', 'mm'), str(r))
w = warnings_for(["Q_B = Q_HL*(T_i - T_B)/(T_i - T_a)", "Q_B = Q_1 + k_2*(T_B - T_s)"],
                 {'Q_HL': 'W', 'T_i': 'K', 'T_a': 'K', 'T_s': '', 'Q_1': 'W', 'k_2': 'W/K'})
check("Warnung nennt die ohne Einheit eingegebene Größe (T_s), nicht die berechnete (T_B)",
      len(w) == 1 and w[0].variable == 'T_s' and 'T_s dimensionslos (ohne Einheit eingegeben?)' in w[0].explanation,
      str([(x.variable, x.explanation) for x in w]))
# Herkunft über die ganze Gleichung als Summe - unabhängig von der Schreibweise wird T_s genannt
for lines in (["T_B = T_s + 2", "Q = k*(T_i - T_B)"], ["T_B - T_s = 2", "Q = k*(T_i - T_B)"]):
    w = warnings_for(lines, {'T_s': '', 'k': 'W/K', 'T_i': 'K'})
    check(f"Warnung nennt die Eingabe ohne Einheit (T_s): {lines[0]}",
          w and w[0].variable == 'T_s' and 'T_s' in w[0].explanation and 'ohne Einheit eingegeben' in w[0].explanation,
          str([(x.variable, x.explanation) for x in w]))
from unit_constraints import si_number_literals
found = si_number_literals(eqs("f = 24/(24 - t_S)", "p_2 = p_1 - 0.2", "x = 1 - eta", "T_2 = T_1 + 10",
                               "y = t_S*2 + 0"),
                           {'t_S': 'h', 'p_1': 'bar', 'eta': '%', 'T_1': '°C'})
check("Zahl in Summe mit Nicht-SI-Eingabe: 24 - t_S (h) -> 24 s, 0.2 bar -> Pa; nicht %, °C, 0",
      [(n, name, unit, si) for _, n, name, unit, si in found] == [(24.0, 't_S', 'h', 's'), (0.2, 'p_1', 'bar', 'Pa')],
      str(found))

# ---------------------------------------------------------------------------
print("=== Allgemeingültigkeit der Einheiten-Ableitung ===")
# HumidAir: x ist dort die Feuchtebeladung (= w), nicht der Dampfgehalt der Stoffwertfunktionen
r = propagate(["h_M = HumidAir(h, T=T_M, x=x_M, p=p)"], {'p': 'Pa', 'h_M': 'J/kg'})
check("HumidAir x= wie w= (kg/kg)", r.get('x_M') == 'kg/kg', str(r))
r = propagate(["h = enthalpy(water, T=T_1, x=x_1)"], {'T_1': 'K'})
check("Stoffwert x= bleibt Dampfgehalt (dimensionslos)", r.get('x_1') == '', str(r))
# ln-Regel nur für Paare c*ln(a) - c*ln(b) mit gleichem Faktor
r = propagate(["ds = c_p*ln(T_2) - c_p*ln(T_1) - R*ln(p_2) + R*ln(p_1)"],
              {'c_p': 'J/(kg*K)', 'R': 'J/(kg*K)', 'T_1': 'K', 'T_2': 'K', 'p_1': 'Pa', 'ds': 'J/(kg*K)'})
check("ln-Paare je Faktor: p_2 ist ein Druck (nicht Temperatur)", same_dim(r.get('p_2'), 'Pa'), str(r))
# Anzeige: Größenart aus den Faktoren, nicht aus der Dimension; Gleichstand -> Reihenfolge im Blatt
r = propagate(["k = F/L"], {'F': 'N', 'L': 'm'})
check("F/L in N/m (nicht kWh/m^2)", r.get('k') == 'N/m', str(r))
# Wärmestrom je Länge (Rohrleitung, Raum im 2D-Schnitt): eigenes Label W/m - früher kg*m/s^3 ohne Auswahl
r = propagate(["Q_l = H*q", "q_l = Q/L", "Q_k = 2*pi*lam*dT/ln(2)", "Q_s = Q_l + Q_k", "w = q_l*t_B", "Q_ges = Q_l*L",
               "U_l = Q_k/dT"],
              {'H': 'm', 'q': 'W/m^2', 'Q': 'W', 'L': 'm', 'lam': 'W/(m*K)', 'dT': 'delta_K', 't_B': 'h'})
check("Wärmestrom je Länge -> W/m: Länge mal W/m^2, W durch m, W/(m K) mal K, Summe davon",
      (r.get('Q_l'), r.get('q_l'), r.get('Q_k'), r.get('Q_s')) == ('W/m',) * 4, str(r))
check("W/m mal Zeit -> kWh/m, mal Länge -> kW, durch K -> W/(m*K) (wie mit eingegebenem W/m)",
      (r.get('w'), r.get('Q_ges'), r.get('U_l')) == ('kWh/m', 'kW', 'W/(m*K)'), str(r))
r = propagate(["q_2 = 2*q_1", "Q = q_1*L"], {'q_1': 'kW/m', 'L': 'm'})
check("in kW/m eingegeben: Vielfache bleiben kW/m", (r.get('q_2'), r.get('Q')) == ('kW/m', 'kW'), str(r))
r = propagate(["F_t = F/t", "k = F/L"], {'F': 'N', 't': 's', 'L': 'm'})
check("gleiche Dimension aus Kraft je Zeit: ebenfalls W/m (ein Label je Dimension); N/m bleibt N/m",
      (r.get('F_t'), r.get('k')) == ('W/m', 'N/m'), str(r))
r = propagate(["Q_a = q*t_H"], {'q': 'W/m^2', 't_H': 'h'})
check("Leistung je Fläche mal Zeit -> kWh/m^2", r.get('Q_a') == 'kWh/m^2', str(r))
r = propagate(["K_E = k_E*value(Q_a, kWh/m^2)"], {'k_E': ''})
check("value(Q_a, kWh/m^2) legt die Anzeige-Einheit fest", r.get('Q_a') == 'kWh/m^2', str(r))
for first, second, expected in (("V_3 = 2*V_1", "V_3 = 4*V_2", 'm3/h'), ("V_3 = 4*V_2", "V_3 = 2*V_1", 'L/s')):
    r = propagate([first, second], {'V_1': 'm3/h', 'V_2': 'L/s'})
    check(f"Gleichstand der Labels: zuerst im Blatt ({expected})", r.get('V_3') == expected, str(r))
# Konsistenzprüfung ohne Namensliste: Einheiten in value() sind Text, Variablen namens m/W/g zählen
w = warnings_for(["n = value(p, bar)", "T_VL = quantity(20 + 1.5*(20 - value(T_a, °C)), °C)"],
                 {'p': 'Pa', 'T_a': 'K'})
check("value(p, bar): keine Warnung 'bar unbekannt'", not w, str(w))
w = warnings_for(["Q_3 = W*g + m"], {'W': 'm', 'g': '', 'm': 'kg'})
check("Variablen W, g, m wie jede andere geprüft", len(w) == 1, str(w))
# Punktsumme: Gesetz-Summanden (Q/(m*c)) als offen Temperatur/Differenz, nicht Ausnahme der Gleichung
from unit_constraints import temperature_sum_conflicts, numeric_value_form
known = {'T_1': 'K', 'T_2': 'K', 'x': 'K', 'Q': 'W', 'm': 'kg/s', 'c': 'J/(kg*K)', 'T_0': 'K', 'T_c': 'K'}
for text, expected in (("T_3 = T_1 + T_2 + Q/(m*c)", 1), ("T_3 = T_1 + x + Q/(m*c)", 1),
                       ("T_3 = T_1 + Q/(m*c)", 0), ("EER*(T_c - T_0) = T_0", 0), ("T_1 + T_2 = 2*p*v/R", 0)):
    n = len(temperature_sum_conflicts(eqs(text), {**known, 'p': 'Pa', 'v': 'm^3/kg', 'R': 'J/(kg*K)'}))
    check(f"Punktsumme mit Gesetz-Summand: {text} -> {expected}", n == expected, str(n))
check("Zahlenwert-Schreibweise mit Gesetz-Summand",
      numeric_value_form("T_3 = T_1 + T_2 + Q/(m*c)", ['T_1', 'T_2', 'T_3'], '°C', {**known, 'T_3': 'K'})
      == "value(T_3, °C) = value(T_1, °C) + value(T_2, °C) + value(Q / (m * c), K)")

# Winkel: Exponent aus der Einheit über Summen/Produkte, nie aus Namen; Schreibweise mit Grad
from unit_constraints import angle_exponents, angle_function_forms, angle_sum_numbers
declared = {'omega': 1, 't': 0, 'r': 0, 'theta': 0, 'alpha': 1, 'z': 0}
forms = angle_function_forms(["(y) - (sin(omega*t))", "(c) - (cos(theta))", "(g) - (asin(z))",
                              "(k) - (g + alpha)", "(w) - (sin(asin(z)))"], declared)
check("Winkelgröße: sin(omega*t) -> sin(value(omega*t, 'deg'))",
      forms.get("(y) - (sin(omega*t))") == "(y) - (sin(value(omega*t, 'deg')))", str(forms))
check("Winkelgröße: asin als Winkel verwendet -> quantity(asin(z), 'deg')",
      forms.get("(g) - (asin(z))") == "(g) - (quantity(asin(z), 'deg'))", str(forms))
check("Zahl ohne Einheit bleibt Grad: cos(theta), sin(asin(z))",
      "(c) - (cos(theta))" not in forms and "(w) - (sin(asin(z)))" not in forms, str(forms))
check("Winkel-Exponent: phi = omega*t, u = omega*r, keine Namensregel",
      angle_exponents(["(phi) - (omega*t)", "(u) - (omega*r)", "(x) - (theta*2)"], declared)
      == {'phi': 1, 'u': 1}, str(angle_exponents(["(phi) - (omega*t)", "(u) - (omega*r)", "(x) - (theta*2)"], declared)))
check("Winkel: Reihenfolge der Summanden egal (theta + alpha wie alpha + theta)",
      angle_function_forms(["(y) - (sin(theta + alpha))"], declared)
      and angle_function_forms(["(y) - (sin(alpha + theta))"], declared))
found = angle_sum_numbers({"(h) - (90 - alpha)": "h = 90 - alpha", "(q) - (omega*r + v)": "q = omega*r + v"},
                          declared, set(), {'alpha': 'deg', 'omega': 'rad/s', 'r': 'm', 'v': 'm/s'})
check("Zahl in Summe mit Winkel -> Hinweis; u = omega*r + v (m/s) nicht",
      found == [("h = 90 - alpha", "90", "alpha")], str(found))

# IG:-Stoffe (NASA): molarmass in kg/kmol angezeigt (Wert SI), molare Größen, Zellspannung
units = propagate_all_units_complete({
    "(M) - (molarmass('IG:H2O'))": "M = molarmass(IG:H2O)",
    "(h_m) - (enthalpy('IG:H2O', T=298.15)*M)": "h_m = enthalpy(IG:H2O, T=298.15)*M",
    "(s_m) - (entropy('IG:H2O', T=298.15, p=1e5)*M)": "s_m = entropy(IG:H2O, T=298.15, p=1e5)*M",
    "(g) - (gibbs('IG:H2O(L)', T=298.15, p=1e5))": "g = gibbs(IG:H2O(L), T=298.15, p=1e5)",
    "(E) - (-g*M/(2*F))": "E = -g*M/(2*F)"}, {'F': 'C/mol'})
check("IG: molarmass kg/kmol, h*M kJ/mol, s*M J/(mol*K), gibbs J/kg, -g*M/(2F) in V",
      units.get('M') == 'kg/kmol' and units.get('h_m') == 'kJ/mol' and units.get('s_m') == 'J/(mol*K)'
      and same_dim(units.get('g'), 'J/kg') and units.get('E') == 'V', str(units))
check("Label molare Größen und Elektrochemie aus der Dimension",
      [unit_from_dimensionality(ureg.Quantity(1.0, u).dimensionality) for u in ('J/mol', 'kg/mol', 'A/m^2')]
      == ['kJ/mol', 'kg/kmol', 'A/m^2'])

# EQUILIBRIUM: Austrittsmengen in der Einheit der Eintrittsmengen, T absolute Temperatur, p Druck
eq_call = "(a) - (equilibrium('IG:H2', 'IG:CH4|IG:O2', 'IG:CH4|IG:H2|IG:CO', T_x, p_x, n_1, n_2))"
units = propagate_all_units_complete({eq_call: "a = equilibrium('IG:H2', 'IG:CH4|IG:O2', 'IG:CH4|IG:H2|IG:CO', T_x, p_x, n_1, n_2)"},
                                     {'n_1': 'mol/s', 'n_2': 'mol/s'})
check("EQUILIBRIUM: Ergebnis mol/s wie die Eintrittsmengen, T_x in K, p_x in Pa",
      same_dim(units.get('a'), 'mol/s') and units.get('T_x') == 'K' and same_dim(units.get('p_x'), 'Pa'), str(units))
warnings_ = check_all_unit_consistency(
    {'a': 1.0, 'n_1': 1.0, 'n_2': 1.0, 'T_x': 1000.0, 'p_x': 1e5},
    {eq_call: "a = equilibrium('IG:H2', 'IG:CH4|IG:O2', 'IG:CH4|IG:H2|IG:CO', T_x, p_x, n_1, n_2)"},
    {'n_1': 'mol/s', 'n_2': 'mol', 'T_x': 'K', 'p_x': 'Pa'})
check("EQUILIBRIUM: Eintrittsmengen in mol und mol/s gemischt -> Einheitenwarnung", bool(warnings_), str(warnings_))

# ---------------------------------------------------------------------------
print("=== Codeprüfung November 2026: Temperatur-Charakter ===")


def display(lines, known, open_k=()):
    """Anzeige-Labels wie main._assign_result_units (ohne Nullpunkt-Test)."""
    return propagate_all_units_complete(eqs(*lines), dict(known), open_temperatures=set(open_k),
                                        undetermined_temperature='K', differences_in_products=True)


gas = {'T_1': 'K', 'p_1': 'Pa', 'p_2': 'Pa', 'kappa': '', 'r': '', 'V': 'm^3', 'm': 'kg', 'R': 'J/(kg*K)',
       'c_v': 'J/(kg*K)', 'Q': 'J', 'c': 'J/(kg*K)'}
# Differenz zweier absoluter Temperaturen, eine davon aus einem Gesetz in Kelvin: früher erschien
# die Differenz als absolute Temperatur (324 K als 51 °C, 58.9 K als -214 °C)
for title, lines in (("Isentrope", ("T_2 = T_1*(p_2/p_1)^((kappa-1)/kappa)", "dT = T_1 - T_2")),
                     ("Isentrope, umgekehrt", ("T_2 = T_1*(p_2/p_1)^((kappa-1)/kappa)", "dT = T_2 - T_1")),
                     ("skaliert", ("T_2 = T_1*r", "dT = T_1 - T_2")),
                     ("isochor", ("p_1/T_1 = p_2/T_2", "dT = T_1 - T_2")),
                     ("isochor, Summe links", ("p_1/T_1 = p_2/T_2", "T_1 - T_2 = dT")),
                     ("Gasgesetz + Q = m*c_v*dT", ("p_2*V = m*R*T_2", "dT = T_1 - T_2", "Q = m*c_v*dT")),
                     ("geometrisches Mittel", ("T_2 = sqrt(T_1*T_1)", "dT = T_1 - T_2"))):
    units = display(lines, gas)
    check(f"Differenz in K, Temperatur absolut: {title}", units.get('dT') == 'delta_K' and units.get('T_2') == 'K',
          str({k: units.get(k) for k in ('T_2', 'dT')}))
# Gegenproben: die bisher richtigen Anzeigen bleiben
units = display(("Q = m*c*theta", "T_2 = T_1 - theta"), gas)
check("theta aus Q = m*c*theta bleibt Differenz, T_2 = T_1 - theta absolut",
      units.get('theta') == 'delta_K' and units.get('T_2') == 'K', str(units))
units = display(("T_out = T_1 - x",), {**gas, 'x': 'K'}, open_k={'x'})
check("In K eingegebener Summand ohne bestimmten Charakter: T_out bleibt absolut (keine Aussage über x)",
      units.get('T_out') == 'K', str(units))
units = display(("p*v = R*T",), {'p': 'Pa', 'v': 'm^3/kg', 'R': 'J/(kg*K)'})
check("Gasgesetz allein: T in K (wie bisher)", units.get('T') == 'delta_K', str(units))
units = display(("dT_1 = T_h1 - T_c2", "dT_2 = T_h2 - T_c1", "dT_m = (dT_1 - dT_2)/ln(dT_1/dT_2)"),
                {'T_h1': 'K', 'T_h2': 'K', 'T_c1': 'K', 'T_c2': 'K'})
check("Mittlere logarithmische Temperaturdifferenz bleibt eine Differenz",
      units.get('dT_m') == 'delta_K' and units.get('dT_1') == 'delta_K', str(units))
# Thermodynamische Mitteltemperatur (T_2 - T_1)/ln(T_2/T_1): absolut verwendbar, kein Fehlalarm
mean = {'T_1': 'K', 'T_2': 'K', 'T_u': 'K', 'p': 'Pa'}
for title, lines in (("als T= einer Stoffwertfunktion", ("T_m = (T_2 - T_1)/ln(T_2/T_1)", "c_m = cp(air, T=T_m, p=p)")),
                     ("in einer Differenz", ("T_m = (T_2 - T_1)/ln(T_2/T_1)", "dT = T_m - T_u")),
                     ("in Stefan_Boltzmann", ("T_m = (T_2 - T_1)/ln(T_2/T_1)", "E = Stefan_Boltzmann(T_m)"))):
    conflicts = temperature_sum_conflicts(eqs(*lines), mean)
    check(f"Log. Mitteltemperatur {title}: keine 'Kombination absoluter Temperaturen'", not conflicts, str(conflicts))
units = display(("T_m = (T_2 - T_1)/ln(T_2/T_1)", "dT = T_m - T_u"), mean)
check("Log. Mitteltemperatur absolut, T_m - T_u Differenz", units.get('T_m') == 'K' and units.get('dT') == 'delta_K',
      str(units))
check("T_3 = T_1 + T_2 bleibt ein Fehler (Summe von Temperaturpunkten)",
      len(temperature_sum_conflicts(eqs("T_3 = T_1 + T_2"), mean)) == 1)


# --- Codeprüfung November 2026, zweite Runde -----------------------------------
# Anzeige-Label eines Quotienten: m3 ist dieselbe Einheit wie m^3 (früher 1/s statt 1/h, V/V_dot in s)
for volume in ('m3', 'm^3', 'm³'):
    units = propagate(("n = V_dot/V", "t = V/V_dot"), {'V_dot': f'{volume}/h', 'V': volume})
    check(f"Luftwechsel mit {volume}/h und {volume}: 1/h bzw. h", units.get('n') == '1/h' and units.get('t') == 'h', str(units))
units = propagate(("d = A/L",), {'A': 'mm2', 'L': 'mm'})
check("A/L mit mm2 und mm: mm", units.get('d') == 'mm', str(units))
units = propagate(("u = V_dot/A",), {'V_dot': 'm3/h', 'A': 'm2'})
check("V_dot/A mit m3/h und m2: keine einzelne Einheit bleibt -> SI aus der Dimension (Gegenprobe)",
      units.get('u') == 'm/s', str(units))

# ---------------------------------------------------------------------------
print("=== Wurzelregel: Temperatur als n-te Wurzel (Gegenstück zur Potenzregel) ===")
from parser import parse_equations as _parse
from solver import _calculate_residual, _get_eval_context


def character(text, known, zero_point_values=None, undetermined='delta_K'):
    """Anzeige-Labels wie main._assign_result_units; mit Werten auch der Nullpunkt-Test."""
    originals = _parse(text, parse_units=False)[4]
    zero_point = None
    if zero_point_values is not None:
        context = _get_eval_context()
        zero_point = (dict(zero_point_values), lambda equation, trial: _calculate_residual(equation, trial, context))
    return propagate_all_units_complete(originals, dict(known), undetermined_temperature=undetermined,
                                        differences_in_products=True, zero_point=zero_point)


radiation = {'J': 'W/m^2', 'sigma': 'W/(m^2*K^4)', 'J_1': 'W/m^2', 'J_2': 'W/m^2', 'F_1': '', 'F_2': ''}
_T = (450 / 5.670374419e-8) ** 0.25
# mit dem Nullpunkt-Test galt eine allein als Wurzel definierte Temperatur als Differenz (nur K wählbar),
# die umgestellte Form sigma*T^4 = J als absolut
for title, text in (("^(1/4)", "T_r = (J/sigma)^(1/4)"), ("^0.25", "T_r = (J/sigma)^0.25"),
                    ("sqrt(sqrt())", "T_r = sqrt(sqrt(J/sigma))"), ("Wurzel links", "(J/sigma)^(1/4) = T_r"),
                    ("Summe in der Wurzel", "T_r = ((F_1*J_1 + F_2*J_2)/sigma)^(1/4)"),
                    ("umgestellt (Potenzregel)", "sigma*T_r^4 = J")):
    values = {'T_r': _T, 'J': 450.0, 'sigma': 5.670374419e-8, 'J_1': 450.0, 'J_2': 450.0, 'F_1': 0.4, 'F_2': 0.6}
    units = character(text, radiation, values)
    check(f"Strahlungstemperatur {title}: absolut (K, in °C wählbar)", units.get('T_r') == 'K', str(units.get('T_r')))
units = character("T_1 = (J_1/sigma)^(1/4)\nT_2 = (J_2/sigma)^(1/4)\ndT = T_1 - T_2", radiation,
                  {'T_1': _T, 'T_2': _T - 5, 'dT': 5.0, 'J_1': 450.0, 'J_2': 420.0, 'sigma': 5.670374419e-8})
check("Differenz zweier Strahlungstemperaturen ist eine Differenz",
      (units.get('T_1'), units.get('T_2'), units.get('dT')) == ('K', 'K', 'delta_K'), str(units))
units = character("T_r = (J/sigma)^(1/4)\nT_op = (T_r + T_L)/2", {**radiation, 'T_L': 'K'},
                  {'T_r': _T, 'T_L': 295.15, 'T_op': (_T + 295.15) / 2, 'J': 450.0, 'sigma': 5.670374419e-8}, undetermined='K')
check("Mittel aus Strahlungs- und Lufttemperatur: beide absolut", (units.get('T_r'), units.get('T_op')) == ('K', 'K'), str(units))
# enthält die Wurzel Temperaturgrößen, folgt der Charakter aus ihnen (früher: geometrisches Mittel zweier
# Differenzen als absolute Temperatur, 17.3 K als -255.8 °C)
units = character("dT_m = sqrt(dT_1*dT_2)", {'dT_1': 'delta_K', 'dT_2': 'delta_K'},
                  {'dT_1': 30.0, 'dT_2': 10.0, 'dT_m': 300 ** 0.5}, undetermined='K')
check("Geometrisches Mittel zweier Differenzen ist eine Differenz", units.get('dT_m') == 'delta_K', str(units))
units = character("dT_1 = T_a - T_b\ndT_2 = T_c - T_b\ndT_m = (dT_1*dT_2)^(1/2)", {'T_a': 'K', 'T_b': 'K', 'T_c': 'K'},
                  {'T_a': 353.15, 'T_b': 293.15, 'T_c': 313.15, 'dT_1': 60.0, 'dT_2': 20.0, 'dT_m': 1200 ** 0.5}, undetermined='K')
check("Geometrisches Mittel berechneter Differenzen ist eine Differenz", units.get('dT_m') == 'delta_K', str(units))
units = character("T_m = sqrt(T_1*T_2)\ndT = T_1 - T_m", {'T_1': 'K', 'T_2': 'K'},
                  {'T_1': 300.0, 'T_2': 400.0, 'T_m': 120000 ** 0.5, 'dT': 300 - 120000 ** 0.5})
check("Geometrisches Mittel zweier absoluter Temperaturen ist absolut", (units.get('T_m'), units.get('dT')) == ('K', 'delta_K'),
      str(units))
# eine Summe entscheidet vor der Wurzelregel (wie vor der Potenzregel): dT = Wurzel und T_m = T_a + dT
units = character("dT = (q/a_2)^(1/2)\nT_m = T_a + dT", {'q': 'W/m^2', 'a_2': 'W/(m^2*K^2)', 'T_a': 'K'},
                  {'q': 90.0, 'a_2': 0.1, 'dT': 30.0, 'T_a': 293.15, 'T_m': 323.15})
check("Wurzel einer Größe, die als Differenz in einer Summe steht: Differenz", (units.get('dT'), units.get('T_m')) == ('delta_K', 'K'),
      str(units))
# Gegenproben: der Nullpunkt-Test entscheidet weiter, wo keine Wurzel steht
units = character("dT = Q/(m*c)", {'Q': 'J', 'm': 'kg', 'c': 'J/(kg*K)'}, {'Q': 1000.0, 'm': 1.0, 'c': 100.0, 'dT': 10.0}, undetermined='K')
check("Gegenprobe dT = Q/(m*c): Differenz", units.get('dT') == 'delta_K', str(units))
units = character("m_3 = m_1 + m_2\nm_3*T_3 = m_1*T_1 + m_2*T_2", {'m_1': 'kg/s', 'm_2': 'kg/s', 'T_1': 'K', 'T_2': 'K'},
                  {'m_1': 1.0, 'm_2': 3.0, 'm_3': 4.0, 'T_1': 293.15, 'T_2': 333.15, 'T_3': 323.15}, undetermined='delta_K')
check("Gegenprobe Mischung: absolut", units.get('T_3') == 'K', str(units))
units = character("Nu = 0.5*(dT/L)^(1/4)", {'dT': 'delta_K', 'L': 'm'}, {'dT': 10.0, 'L': 1.0, 'Nu': 0.889})
check("Gegenprobe: Wurzel ohne Temperatur-Dimension betrifft die Regel nicht", units.get('dT') == 'delta_K', str(units))

# ---------------------------------------------------------------------------
print()
print(f"{len(PASSED)}/{len(PASSED) + len(FAILED)} Tests bestanden")
if FAILED:
    print("FEHLGESCHLAGEN:")
    for f in FAILED:
        print("  -", f)
    sys.exit(1)
print("ALLE TESTS OK")
