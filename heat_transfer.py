"""
Wärmeübertragung: Nußelt-Korrelationen, Sichtfaktoren, Wärmeübertrager (ε-NTU) und Korrekturfaktor F der
mittleren logarithmischen Temperaturdifferenz.

Aufruf im Blatt wie HumidAir - das erste Argument nennt die Anordnung, danach Schlüsselwörter:

    Nu_L   = Nusselt(plate, Re=Re_L, Pr=Pr)
    phi_12 = ViewFactor(rectangles_parallel, x=a, y=b, L=h)
    eps    = Effectiveness(counterflow, NTU=NTU, C=C_star)
    F      = CorrectionFactor(crossflow_unmixed, NTU=NTU, C=C_star)

Wärmeübertrager in den Bezeichnungen des Skriptums: NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max (Argument C),
Q_dot = ε·C_dot_min·(T_h,in - T_c,in) bzw. Q_dot = U·A·ΔT_log·F - dieselben NTU und C für beide Funktionen.

Der Katalog CATALOG ist die eine Quelle für Rechnung, Signaturprüfung beim Einlesen, Einheitenprüfung,
Hinweise auf verlassene Gültigkeitsbereiche und das Auswahlfenster (Titel, Skizze, Formel, Quelle,
eingefügter Text). Texte des Katalogs sind englisch wie die Oberfläche, Meldungen deutsch.

Festlegungen:
- Alle Funktionen rechnen mit SI-Werten und sind vektorisiert (Parameterstudien).
- Längen dürfen in jeder Einheit stehen (das Programm rechnet in m); es zählen nur Verhältnisse.
- Winkel in Grad (wie sin/cos: eine Zahl ohne Einheit ist Grad; Größen mit Winkeleinheit rechnet
  der Parser um).
- Außerhalb des Gültigkeitsbereichs wird gerechnet und nicht abgebrochen - die Oberfläche zeigt einen
  Hinweis (range_notes). Ein Fehler ist nur, was nicht berechenbar ist (Re <= 0, Tabelle verlassen,
  Geometrie unmöglich).

Quellen: VDI-Wärmeatlas, 11. Auflage (2013); Marek/Nitsche: Praxis der Wärmeübertragung (2007);
Hamilton/Morgan, NACA TN 2836 (1952); Mitchell/Braun: Principles of Heating, Ventilation, and Air
Conditioning in Buildings (2012); Churchill/Bernstein (1977); Dittus/Boelter (1930); Hollands et al.
(1976). Die Sichtfaktoren, die ε-NTU-Beziehungen und die Korrekturfaktoren sind in
test_waermeuebertragung.py gegen unabhängige numerische Lösungen geprüft.
"""

import os
import re
import textwrap
import unicodedata
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

# Skizzen der Anordnungen (erzeugt von sketches.py): <Skizze>_light.png und <Skizze>_dark.png
SKETCH_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'sketches')

# =====================================================================================================
# Katalog: Datenmodell
# =====================================================================================================

NUSSELT, VIEW_FACTOR, EFFECTIVENESS = 'Nusselt', 'ViewFactor', 'Effectiveness'
CORRECTION_FACTOR = 'CorrectionFactor'
FAMILIES = (NUSSELT, VIEW_FACTOR, EFFECTIVENESS, CORRECTION_FACTOR)
FAMILY_TITLES = {NUSSELT: 'Nusselt Correlations', VIEW_FACTOR: 'View Factors',
                 EFFECTIVENESS: 'Heat Exchangers (ε-NTU)', CORRECTION_FACTOR: 'LMTD Correction Factor F'}
# Überschrift der Angabe Entry.length im Auswahlfenster und in der README-Tabelle
NOTE_HEADINGS = {NUSSELT: 'Characteristic length', VIEW_FACTOR: 'Note', EFFECTIVENESS: 'Definitions',
                 CORRECTION_FACTOR: 'Definitions'}

# Art eines Arguments (Einheitenprüfung): Zahl, Länge (> 0), Abstand mit Vorzeichen, Winkel
NUMBER, LENGTH, OFFSET, ANGLE = 'number', 'length', 'offset', 'angle'


class Argument(NamedTuple):
    name: str               # Schlüsselwort im Aufruf (Re, Pr, d, gamma)
    kind: str               # NUMBER (dimensionslos), LENGTH, OFFSET oder ANGLE
    description: str        # für das Auswahlfenster
    variable: str           # Größe im eingefügten Aufruf (Re_L, Pr, d)


class Limit(NamedTuple):
    label: str              # geprüfte Größe als Text (Re, Ra*f1(Pr), d/L)
    value: Callable         # Wert aus den Argumenten
    low: Optional[float]
    high: Optional[float]


class Entry(NamedTuple):
    family: str
    key: str                # Name der Anordnung im Blatt
    title: str
    group: str
    sketch: str             # Name der Skizze (sketches.py)
    arguments: Tuple[Argument, ...]
    function: Callable
    result: str             # Größe links im eingefügten Aufruf
    formula: str            # für das Auswahlfenster
    validity: str           # Gültigkeitsbereich als Text
    source: str
    length: str = ''        # charakteristische Länge bzw. Definitionen (Überschrift: NOTE_HEADINGS)
    remark: str = ''
    limits: Tuple[Limit, ...] = ()
    regime_limits: Optional[Callable] = None        # Grenzen, die vom Strömungsbereich abhängen


CATALOG: Dict[Tuple[str, str], Entry] = {}


def _add(family, key, title, group, sketch, arguments, function, result, formula, validity, source, **more):
    CATALOG[(family, key)] = Entry(family, key, title, group, sketch, tuple(arguments), function, result,
                                   formula, validity, source, **more)


def entries(family: str) -> List[Entry]:
    """Die Anordnungen einer Familie in der Reihenfolge des Katalogs."""
    return [entry for entry in CATALOG.values() if entry.family == family]


def groups(family: str) -> List[str]:
    """Gruppen einer Familie in der Reihenfolge des Katalogs."""
    seen: List[str] = []
    for entry in entries(family):
        if entry.group not in seen:
            seen.append(entry.group)
    return seen


def family_name(name: str) -> Optional[str]:
    """Name der Familie (Nusselt, ViewFactor ...) zu einem Funktionsnamen in beliebiger Schreibweise."""
    for family in FAMILIES:
        if family.lower() == str(name).lower():
            return family
    return None


def find(function: str, config: str) -> Entry:
    """Katalogeintrag zu Funktion und Anordnung (Groß-/Kleinschreibung egal); sonst ValueError."""
    family = family_name(function)
    if family is None:
        raise ValueError(f"Unbekannte Funktion '{function}'")
    entry = CATALOG.get((family, str(config).strip().lower()))
    if entry is None:
        import difflib
        keys = [e.key for e in entries(family)]
        near = difflib.get_close_matches(str(config).lower(), keys, n=3, cutoff=0.5)
        hint = f" - meinten Sie {', '.join(near)}?" if near else ""
        raise ValueError(f"{family}: unbekannte Anordnung '{config}'{hint} (Auswahl mit Skizzen: "
                         f"Functions ▾ über dem Gleichungsblatt; Liste: Help > Function Reference)")
    return entry


def call_error(function: str, config: str, keys) -> Optional[str]:
    """
    Fehlertext für einen Aufruf mit diesen Schlüsselwörtern oder None (Signaturprüfung beim Einlesen
    und beim Rechnen dieselbe Regel).
    """
    try:
        entry = find(function, config)
    except ValueError as error:
        return str(error)
    expected = {argument.name.lower(): argument.name for argument in entry.arguments}
    given = [str(key) for key in keys]
    lowered = [key.lower() for key in given]
    signature = f"{entry.family}({entry.key}, " + ", ".join(f"{a.name}=..." for a in entry.arguments) + ")"
    unknown = [key for key in given if key.lower() not in expected]
    if unknown:
        return f"{entry.family}({entry.key}): unbekanntes Argument '{unknown[0]}' - erwartet wird {signature}"
    double = [key for key in given if lowered.count(key.lower()) > 1]
    if double:
        return f"{entry.family}({entry.key}): Argument '{double[0]}' steht mehrfach"
    missing = [name for low, name in expected.items() if low not in lowered]
    if missing:
        return f"{entry.family}({entry.key}): Argument {', '.join(missing)} fehlt - erwartet wird {signature}"
    return None


def argument_kinds(function: str, config: str) -> Dict[str, str]:
    """Art je Schlüsselwort (klein geschrieben): number, length, offset, angle - für die Einheitenprüfung."""
    try:
        entry = find(function, config)
    except ValueError:
        return {}
    return {argument.name.lower(): argument.kind for argument in entry.arguments}


def sketch_file(entry: Entry, theme: str) -> str:
    """Bilddatei der Skizze einer Anordnung; theme: 'light' oder 'dark'."""
    return os.path.join(SKETCH_DIRECTORY, f"{entry.sketch}_{theme}.png")


def signature(entry: Entry) -> str:
    """Aufruf mit den Namen der Argumente: plate(Re, Pr)."""
    return f"{entry.key}(" + ", ".join(argument.name for argument in entry.arguments) + ")"


# -----------------------------------------------------------------------------------------------------
# Darstellung der Formelzeichen (Wunsch des Nutzers 07.12.2026: Punkt über dem C, min und max als Index,
# wie im Skriptum). Die Texte des Katalogs bleiben in der Schreibweise des Blatts (C_dot_min, T_h,in); für die
# Anzeige zerlegt typeset() sie in Stücke mit und ohne Tiefstellung. Der eingefügte Text für das Blatt
# (insert_text) bleibt unverändert - dort sind es die Namen, die man eintippt.
# -----------------------------------------------------------------------------------------------------

_SYMBOL = re.compile(r"(?<![A-Za-z0-9_])(Δ?[A-Za-zΑ-Ωα-ω]{1,3})((?:_[A-Za-z0-9∞]+(?:,[A-Za-z0-9]+)*)+)(?![A-Za-z0-9_])")
_SUBSCRIPTS = dict(zip("0123456789aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"))
DOT_ABOVE = "\u0307"


def typeset(text: str) -> List[Tuple[str, bool]]:
    """
    Formelzeichen eines Katalogtexts für die Anzeige: Stücke (Text, tiefgestellt).
    'C_dot_min' -> ('Ċ', False), ('min', True); 'm_dot' -> 'ṁ'; 'T_h,in' -> T mit Index h,in; 'Nu_lam', 'φ_12'.
    Ein Formelzeichen hat höchstens drei Buchstaben (auch mit Δ davor). Unverändert bleiben die Namen der
    Anordnungen (crossflow_unmixed_exact) und Aufrufe im Text (Effectiveness(..., C=C_star)).
    """
    keys = {entry.key for entry in CATALOG.values()}
    calls = [match.span() for match in re.finditer(r"(?:%s)\([^()]*\)" % "|".join(FAMILIES), text)]
    pieces, position = [], 0
    for match in _SYMBOL.finditer(text):
        start, end = match.span()
        if match.group(0) in keys or any(a <= start < b for a, b in calls):
            continue
        base, parts = match.group(1), match.group(2).split("_")[1:]
        if parts[0] == "dot":                                   # Punkt über dem Zeichen: Ċ, ṁ, Q̇
            base, parts = unicodedata.normalize("NFC", base + DOT_ABOVE), parts[1:]
        pieces.append((text[position:start] + base, False))
        if parts:
            pieces.append((",".join(parts), True))
        position = end
    pieces.append((text[position:], False))
    return [(piece, low) for piece, low in pieces if piece]


def typeset_plain(text: str) -> str:
    """
    Dasselbe für Beschriftungen ohne Formatierung (Titel, Kacheln): der Index als tiefgestellte Zeichen, wo es
    sie alle gibt (Ċₘᵢₙ, Ċₘₐₓ), sonst mit Unterstrich (T_h,in).
    """
    return "".join(piece if not low else
                   "".join(_SUBSCRIPTS[c] for c in piece) if all(c in _SUBSCRIPTS for c in piece) else "_" + piece
                   for piece, low in typeset(text))


def typeset_markdown(text: str) -> str:
    """Dasselbe für die README: Index als <sub>...</sub>."""
    return "".join(f"<sub>{piece}</sub>" if low else piece for piece, low in typeset(text))


def help_segments(width: int = 70) -> List[List[Tuple[str, bool]]]:
    """
    Die Zeilen von help_lines() für das Hilfe-Fenster, je Zeile als Stücke (Text, tiefgestellt): Aufruf und
    Schlüsselwörter wörtlich (L_0, R_1 tippt man so), Titel und Gruppen mit gesetzten Formelzeichen.
    """
    result = []
    for line in help_lines(width):
        if "): " in line and line.startswith("  ") and not line.startswith("   "):
            head, tail = line.split("): ", 1)
            result.append([(head + "): ", False)] + typeset(tail))
        elif line.startswith("      ") or (line.startswith(" ") and not line.startswith("  ")):
            result.append(typeset(line))                        # Fortsetzung eines Titels bzw. Gruppe
        else:
            result.append([(line, False)] if line else [])
    return result


def help_lines(width: int = 70) -> List[str]:
    """Liste aller Anordnungen für Help > Function Reference (Zeilen höchstens `width` Zeichen)."""
    lines: List[str] = []
    for family in FAMILIES:
        header = f"{family}(arrangement, name=value, ...) - {FAMILY_TITLES[family]}:"
        if len(header) > width:
            header = f"{family}(arrangement, ...) - {FAMILY_TITLES[family]}:"
        lines += ["", header]
        for group in groups(family):
            lines.append(f" {group}")
            for entry in entries(family):
                if entry.group == group:
                    lines += textwrap.wrap(f"{signature(entry)}: {entry.title}", width=width,
                                           initial_indent="  ", subsequent_indent="      ")
    return lines[1:]


def table_lines() -> List[str]:
    """
    Tabellen aller Anordnungen für die README (Markdown), eine je Familie. Gilt die Angabe Entry.length für
    alle Anordnungen einer Familie (Definitionen von NTU und C*), steht sie einmal über der Tabelle.
    """
    def cell(text):
        return typeset_markdown(text).replace('|', '/').replace('*', '\\*')

    lines: List[str] = []
    for family in FAMILIES:
        notes = {entry.length for entry in entries(family)}
        common = notes.pop() if len(notes) == 1 else ''
        heading = "Validity" if common else f"{NOTE_HEADINGS[family]}, validity"
        lines += ["", f"**{family}** - {FAMILY_TITLES[family]}", ""]
        if common:
            lines += [f"{NOTE_HEADINGS[family]} for all arrangements: {cell(common)}", ""]
        lines += [f"| Arrangement | Arguments | Description | {heading} |", "|---|---|---|---|"]
        for entry in entries(family):
            note = "; ".join(text for text in ((entry.validity,) if common else (entry.length, entry.validity))
                             if text)
            lines.append(f"| `{entry.key}` | {', '.join(a.name for a in entry.arguments)} | "
                         f"{cell(entry.title)} | {cell(note)} |")
    return lines[1:]


COMMENT_WIDTH = 80                      # längere Kommentare des eingefügten Texts werden geteilt


def insert_text(entry: Entry) -> str:
    """Text, den das Auswahlfenster in das Gleichungsblatt einfügt: Kommentarzeile und Aufruf."""
    def comment(*parts):
        return "{" + "; ".join(part for part in parts if part).replace("{", "(").replace("}", ")") + "}"

    lines = [comment(entry.title, entry.length, entry.validity)]
    if len(lines[0]) > COMMENT_WIDTH and entry.validity:
        lines = [comment(entry.title, entry.length), comment("valid for " + entry.validity)]
    if len(lines[0]) > COMMENT_WIDTH and entry.length:           # Titel und Bezug in eigenen Zeilen
        lines = [comment(entry.title), comment(entry.length)] + lines[1:]
    call = f"{entry.result} = {entry.family}({entry.key}, " + ", ".join(
        f"{a.name}={a.variable}" for a in entry.arguments) + ")"
    return "\n".join(lines + [call])


# =====================================================================================================
# Auswertung
# =====================================================================================================

def _values(entry: Entry, kwargs: dict) -> dict:
    error = call_error(entry.family, entry.key, kwargs.keys())
    if error:
        raise ValueError(error)
    names = {argument.name.lower(): argument for argument in entry.arguments}
    values = {}
    for key, value in kwargs.items():
        argument = names[key.lower()]
        number = np.asarray(value, dtype=float)
        if argument.kind == LENGTH and np.any(number <= 0):
            raise ValueError(f"{entry.family}({entry.key}): {argument.name} = {_shown(number)} - "
                             f"eine Länge muss positiv sein")
        values[argument.name] = number
    return values


def _shown(number) -> str:
    number = np.asarray(number, dtype=float)
    return f"{float(number.reshape(-1)[0]):.6g}" if number.size == 1 else f"{float(np.nanmin(number)):.6g} ..."


def _evaluate(function: str, config: str, kwargs: dict):
    entry = find(function, config)
    values = _values(entry, kwargs)
    with np.errstate(all='ignore'):
        result = entry.function(**values)
    result = np.asarray(result, dtype=float)
    return float(result) if result.ndim == 0 else result


def Nusselt(config: str, **kwargs):
    """Mittlere Nußelt-Zahl einer Anordnung, z.B. Nusselt('plate', Re=1e5, Pr=0.7)."""
    return _evaluate(NUSSELT, config, kwargs)


def ViewFactor(config: str, **kwargs):
    """Sichtfaktor von Fläche 1 nach Fläche 2, z.B. ViewFactor('plates_parallel', B=2, H=1)."""
    return _evaluate(VIEW_FACTOR, config, kwargs)


def Effectiveness(config: str, **kwargs):
    """Betriebscharakteristik eines Wärmeübertragers, z.B. Effectiveness('counterflow', NTU=2, C=0.5)."""
    return _evaluate(EFFECTIVENESS, config, kwargs)


def CorrectionFactor(config: str, **kwargs):
    """Korrekturfaktor F in Q_dot = U·A·ΔT_log·F, z.B. CorrectionFactor('crossflow_unmixed', NTU=2, C=0.5)."""
    return _evaluate(CORRECTION_FACTOR, config, kwargs)


HEAT_TRANSFER_FUNCTIONS = {
    'Nusselt': Nusselt, 'nusselt': Nusselt,
    'ViewFactor': ViewFactor, 'viewfactor': ViewFactor,
    'Effectiveness': Effectiveness, 'effectiveness': Effectiveness,
    'CorrectionFactor': CorrectionFactor, 'correctionfactor': CorrectionFactor,
}


def range_violations(function: str, config: str, **kwargs) -> List[Tuple[str, float, str]]:
    """
    Verlassene Gültigkeitsbereiche eines Aufrufs mit skalaren Werten:
    [(Größe, Wert, Bereich als Text), ...] - leer, wenn alle eingehalten sind.
    """
    entry = find(function, config)
    try:
        values = {name: float(value) for name, value in _values(entry, kwargs).items()}
    except (ValueError, TypeError):
        return []
    limits = list(entry.limits)
    if entry.regime_limits is not None:
        limits += list(entry.regime_limits(**values))
    found = []
    for limit in limits:
        with np.errstate(all='ignore'):
            value = float(limit.value(**values))
        if not np.isfinite(value):
            continue
        if (limit.low is not None and value < limit.low) or (limit.high is not None and value > limit.high):
            found.append((limit.label, value, _range_text(limit.low, limit.high)))
    return found


def range_notes(function: str, config: str, **kwargs) -> List[str]:
    """Die verlassenen Bereiche als Text: 'Re = 2.5e+07 (gültig: 10 ... 1e+07)'."""
    return [f"{label} = {value:.4g} (gültig: {valid})"
            for label, value, valid in range_violations(function, config, **kwargs)]


def _range_text(low, high) -> str:
    if low is None:
        return f"bis {high:g}"
    if high is None:
        return f"ab {low:g}"
    return f"{low:g} ... {high:g}"


def _positive(entry_text: str, **values):
    """Kennzahlen müssen positiv sein (NaN läuft durch: gescheiterter Punkt einer Studie)."""
    for name, value in values.items():
        if np.any(np.asarray(value) <= 0):
            raise ValueError(f"{entry_text}: {name} = {_shown(value)} muss positiv sein")


def _cos_deg(angle):
    return np.cos(np.radians(angle))


def _table(angle, angles, factors, text):
    """Tabellenwert linear zwischen den Stützstellen; außerhalb der Tabelle keine Extrapolation."""
    angle = np.asarray(angle, dtype=float)
    if np.any(angle < angles[0] - 1e-9) or np.any(angle > angles[-1] + 1e-9):
        raise ValueError(f"{text} = {_shown(angle)}° liegt außerhalb der Tabelle "
                         f"({angles[0]:g}° ... {angles[-1]:g}°)")
    return np.interp(angle, angles, factors)


# =====================================================================================================
# Nußelt-Korrelationen
# =====================================================================================================

_VDI = "VDI Heat Atlas (VDI-Wärmeatlas, 11th ed., 2013)"
RE_LAMINAR, RE_TURBULENT = 2300.0, 1.0e4        # Rohrströmung: laminar bis 2300, turbulent ab 1e4


def _lam(Re, Pr):
    return 0.664 * np.sqrt(Re) * np.cbrt(Pr)


def _turb(Re, Pr):
    return 0.037 * Re ** 0.8 * Pr / (1 + 2.443 * Re ** -0.1 * (Pr ** (2 / 3) - 1))


def _f1(Pr):
    return (1 + (0.492 / Pr) ** (9 / 16)) ** (-16 / 9)


def _f2(Pr):
    return (1 + (0.322 / Pr) ** (11 / 20)) ** (-20 / 11)


def _f3(Pr):
    return (1 + (0.559 / Pr) ** (9 / 16)) ** (-16 / 9)


def _plate(Re, Pr):
    _positive("Nusselt(plate)", Re=Re, Pr=Pr)
    return np.sqrt(_lam(Re, Pr) ** 2 + _turb(Re, Pr) ** 2)


def _plate_laminar(Re, Pr):
    _positive("Nusselt(plate_laminar)", Re=Re, Pr=Pr)
    return _lam(Re, Pr)


def _plate_turbulent(Re, Pr):
    _positive("Nusselt(plate_turbulent)", Re=Re, Pr=Pr)
    return _turb(Re, Pr)


def _plate_unheated_start(Re, Pr, L_0, L):
    _positive("Nusselt(plate_unheated_start)", Re=Re, Pr=Pr)
    ratio = L_0 / L
    if np.any(ratio > 1 + 1e-12):
        raise ValueError(f"Nusselt(plate_unheated_start): die beheizte Länge L_0 ist größer als die "
                         f"Gesamtlänge L (L_0/L = {_shown(ratio)})")
    ratio = np.minimum(ratio, 1.0)
    return _lam(Re, Pr) * (1 - (1 - ratio) ** 0.75) ** (2 / 3) / ratio


def _cylinder_cross(Re, Pr):
    _positive("Nusselt(cylinder_cross)", Re=Re, Pr=Pr)
    return 0.3 + np.sqrt(_lam(Re, Pr) ** 2 + _turb(Re, Pr) ** 2)


_INCLINED_ANGLES = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0)
_INCLINED_FACTORS = (0.50, 0.63, 0.75, 0.86, 0.95, 0.99, 1.00, 1.00)


def _cylinder_inclined(Re, Pr, phi):
    _positive("Nusselt(cylinder_inclined)", Re=Re, Pr=Pr)
    factor = _table(phi, _INCLINED_ANGLES, _INCLINED_FACTORS, "Nusselt(cylinder_inclined): phi")
    return factor * (0.3 + np.sqrt(_lam(Re, Pr) ** 2 + _turb(Re, Pr) ** 2))


def _cylinder_churchill_bernstein(Re, Pr):
    _positive("Nusselt(cylinder_churchill_bernstein)", Re=Re, Pr=Pr)
    return (0.3 + 0.62 * np.sqrt(Re) * np.cbrt(Pr) / (1 + (0.4 / Pr) ** (2 / 3)) ** 0.25
            * (1 + (Re / 282000.0) ** (5 / 8)) ** (4 / 5))


def _sphere(Re, Pr):
    _positive("Nusselt(sphere)", Re=Re, Pr=Pr)
    return 2 + np.sqrt(_lam(Re, Pr) ** 2 + _turb(Re, Pr) ** 2)


def _pipe_laminar(Re, Pr, ratio, heat_flux, developing=True):
    """Laminare Rohrströmung, ratio = d/L; mit hydrodynamischem Anlauf (Nu_3) oder ausgebildet."""
    graetz = Re * Pr * ratio
    if heat_flux:
        nu_1, shift, nu_2 = 4.364, 0.6, 1.953 * np.cbrt(graetz)
        nu_3 = 0.924 * np.cbrt(Pr) * np.sqrt(Re * ratio)
    else:
        nu_1, shift, nu_2 = 3.66, 0.7, 1.615 * np.cbrt(graetz)
        nu_3 = (2 / (1 + 22 * Pr)) ** (1 / 6) * np.sqrt(graetz)
    if not developing:
        nu_3 = 0.0
    return np.cbrt(nu_1 ** 3 + shift ** 3 + (nu_2 - shift) ** 3 + nu_3 ** 3)


def _pipe_turbulent(Re, Pr, ratio):
    xi = (1.8 * np.log10(Re) - 1.5) ** -2
    return (xi / 8) * Re * Pr / (1 + 12.7 * np.sqrt(xi / 8) * (Pr ** (2 / 3) - 1)) * (1 + ratio ** (2 / 3))


def _pipe_all(name, Re, Pr, d, L, heat_flux):
    _positive(f"Nusselt({name})", Re=Re, Pr=Pr)
    ratio = d / L
    Re = np.asarray(Re, dtype=float)
    laminar = _pipe_laminar(np.minimum(Re, RE_LAMINAR), Pr, ratio, heat_flux)
    turbulent = _pipe_turbulent(np.maximum(Re, RE_TURBULENT), Pr, ratio)
    gamma = np.clip((Re - RE_LAMINAR) / (RE_TURBULENT - RE_LAMINAR), 0.0, 1.0)
    return (1 - gamma) * laminar + gamma * turbulent        # laminar, Übergang, turbulent - stetig


def _pipe(Re, Pr, d, L):
    return _pipe_all("pipe", Re, Pr, d, L, heat_flux=False)


def _pipe_q(Re, Pr, d, L):
    return _pipe_all("pipe_q", Re, Pr, d, L, heat_flux=True)


def _pipe_developed(Re, Pr, d, L):
    _positive("Nusselt(pipe_developed)", Re=Re, Pr=Pr)
    return _pipe_laminar(Re, Pr, d / L, heat_flux=False, developing=False)


def _pipe_developed_q(Re, Pr, d, L):
    _positive("Nusselt(pipe_developed_q)", Re=Re, Pr=Pr)
    return _pipe_laminar(Re, Pr, d / L, heat_flux=True, developing=False)


def _pipe_dittus_boelter(Re, Pr, n):
    _positive("Nusselt(pipe_dittus_boelter)", Re=Re, Pr=Pr)
    return 0.023 * Re ** 0.8 * Pr ** n


def _pipe_limits(heat_flux):
    def limits(Re, Pr, d, L):
        result = [Limit('d/L', lambda Re, Pr, d, L: d / L, None, 1.0)]
        if Re < RE_LAMINAR:
            if heat_flux:
                result.append(Limit('Pr', lambda Re, Pr, d, L: Pr, 0.7, 1000.0))
        elif Re < RE_TURBULENT:
            result.append(Limit('Pr', lambda Re, Pr, d, L: Pr, 0.6, 1000.0))
        else:
            result.append(Limit('Re', lambda Re, Pr, d, L: Re, None, 1.0e6))
            result.append(Limit('Pr', lambda Re, Pr, d, L: Pr, 0.1, 1000.0))
        return result
    return limits


def _free_vertical_plate(Ra, Pr):
    _positive("Nusselt(free_vertical_plate)", Ra=Ra, Pr=Pr)
    return (0.825 + 0.387 * (Ra * _f1(Pr)) ** (1 / 6)) ** 2


def _free_vertical_cylinder(Ra, Pr, H, D):
    _positive("Nusselt(free_vertical_cylinder)", Ra=Ra, Pr=Pr)
    return (0.825 + 0.387 * (Ra * _f1(Pr)) ** (1 / 6)) ** 2 + 0.435 * H / D


def _inclination(name, gamma):
    if np.any(np.asarray(gamma) < 0) or np.any(np.asarray(gamma) >= 90):
        raise ValueError(f"Nusselt({name}): gamma = {_shown(gamma)}° - der Winkel gegen die Lotrechte "
                         f"liegt zwischen 0° und 90°")


def _free_inclined_down(Ra, Pr, gamma):
    _positive("Nusselt(free_inclined_down)", Ra=Ra, Pr=Pr)
    _inclination("free_inclined_down", gamma)
    return (0.825 + 0.387 * (Ra * _cos_deg(gamma) * _f1(Pr)) ** (1 / 6)) ** 2


def critical_rayleigh(gamma):
    """Obergrenze des laminaren Bereichs der geneigten Wand (gamma in Grad gegen die Lotrechte)."""
    return 10.0 ** (8.9 - 0.00178 * np.asarray(gamma, dtype=float) ** 1.82)


def _free_inclined_up(Ra, gamma):
    _positive("Nusselt(free_inclined_up)", Ra=Ra)
    _inclination("free_inclined_up", gamma)
    ra_c = critical_rayleigh(gamma)
    return 0.56 * (ra_c * _cos_deg(gamma)) ** 0.25 + 0.13 * (np.cbrt(Ra) - np.cbrt(ra_c))


def _free_horizontal_up(Ra, Pr):
    _positive("Nusselt(free_horizontal_up)", Ra=Ra, Pr=Pr)
    x = Ra * _f2(Pr)
    return np.where(x <= 7.0e4, 0.766 * x ** 0.2, 0.15 * np.cbrt(x))


def _free_horizontal_down(Ra, Pr):
    _positive("Nusselt(free_horizontal_down)", Ra=Ra, Pr=Pr)
    return 0.6 * (Ra * _f1(Pr)) ** 0.2


def _free_horizontal_cylinder(Ra, Pr):
    _positive("Nusselt(free_horizontal_cylinder)", Ra=Ra, Pr=Pr)
    return (0.752 + 0.387 * (Ra * _f3(Pr)) ** (1 / 6)) ** 2


def _free_sphere(Ra, Pr):
    _positive("Nusselt(free_sphere)", Ra=Ra, Pr=Pr)
    return 2 + 0.56 * (Pr / (0.846 + Pr) * Ra) ** 0.25


def _free_cube(Ra, Pr):
    _positive("Nusselt(free_cube)", Ra=Ra, Pr=Pr)
    return 5.748 + 0.752 * (Ra * _f1(Pr)) ** 0.252          # f_4(Pr) = 1/f_1(Pr)


def _layer_horizontal(Ra):
    _positive("Nusselt(layer_horizontal)", Ra=Ra)
    Ra = np.asarray(Ra, dtype=float)
    return np.where(Ra < 1708.0, 1.0, np.where(Ra <= 2.2e4, 0.208 * Ra ** 0.25, 0.092 * Ra ** 0.33))


_LAYER_ANGLES = (0.0, 30.0, 45.0, 60.0, 90.0)
_LAYER_FACTORS = (0.049, 0.057, 0.059, 0.065, 0.069)


def _layer_inclined(Ra, Pr, gamma):
    _positive("Nusselt(layer_inclined)", Ra=Ra, Pr=Pr)
    factor = _table(gamma, _LAYER_ANGLES, _LAYER_FACTORS, "Nusselt(layer_inclined): gamma")
    return factor * Ra ** 0.33 * Pr ** 0.074


def _layer_inclined_hollands(Ra, beta):
    _positive("Nusselt(layer_inclined_hollands)", Ra=Ra)
    if np.any(np.asarray(beta) < 0) or np.any(np.asarray(beta) >= 90):
        raise ValueError(f"Nusselt(layer_inclined_hollands): beta = {_shown(beta)}° - die Neigung gegen "
                         f"die Waagrechte liegt zwischen 0° und 90°")
    x = Ra * _cos_deg(beta)
    first = np.maximum(1 - 1708.0 / x, 0.0)
    second = 1 - 1708.0 * np.sin(np.radians(1.8 * beta)) ** 1.6 / x
    third = np.maximum(np.cbrt(x / 5830.0) - 1, 0.0)
    return 1 + 1.44 * first * second + third


def _layer_vertical(Ra, Pr, h, s):
    _positive("Nusselt(layer_vertical)", Ra=Ra, Pr=Pr)
    Ra = np.asarray(Ra, dtype=float)
    return np.where(Ra < 1.0e7, 0.42 * Pr ** 0.012 * Ra ** 0.25 * (h / s) ** -0.25, 0.049 * Ra ** 0.33)


def _mixed_aiding(Nu_forced, Nu_free):
    return np.cbrt(np.asarray(Nu_forced) ** 3 + np.asarray(Nu_free) ** 3)


def _mixed_opposing(Nu_forced, Nu_free):
    return np.cbrt(np.asarray(Nu_forced) ** 3 - np.asarray(Nu_free) ** 3)


_RE_L = Argument('Re', NUMBER, 'Reynolds number w·L/ν', 'Re_L')
_RE_D = Argument('Re', NUMBER, 'Reynolds number w·d/ν', 'Re_d')
_PR = Argument('Pr', NUMBER, 'Prandtl number', 'Pr')
_RA = Argument('Ra', NUMBER, 'Rayleigh number Gr·Pr = g·β·ΔT·L³/(ν·a)', 'Ra_L')
_PIPE_ARGUMENTS = (_RE_D, _PR, Argument('d', LENGTH, 'inner diameter', 'd'),
                   Argument('L', LENGTH, 'pipe length', 'L'))
_GAMMA = Argument('gamma', ANGLE, 'angle against the vertical', 'gamma')
_LAM_TEXT = "Nu_lam = 0.664·√Re·Pr^(1/3)"
_TURB_TEXT = "Nu_turb = 0.037·Re^0.8·Pr\n          / [1 + 2.443·Re^(-0.1)·(Pr^(2/3) - 1)]"
_FLUID_MEAN = "Fluid properties at the mean fluid temperature."
_FILM = "Fluid properties at (T_S + T_∞)/2; expansion coefficient β at T_∞."


def _re(Re, **_):
    return Re


def _pr(Pr, **_):
    return Pr


def _ra(Ra, **_):
    return Ra


_FORCED_EXTERNAL = 'Forced convection - external flow'
_FORCED_PIPE = 'Forced convection - pipe flow'
_FREE_EXTERNAL = 'Free convection - bodies'
_FREE_LAYER = 'Free convection - enclosed layers'
_MIXED = 'Mixed convection'

_add(NUSSELT, 'plate', 'Flat plate in parallel flow', _FORCED_EXTERNAL, 'nu_plate', (_RE_L, _PR), _plate, 'Nu_L',
     f"Nu = √(Nu_lam² + Nu_turb²)\n{_LAM_TEXT}\n{_TURB_TEXT}",
     "10 < Re < 1e7, 0.5 < Pr < 2000", _VDI, length="L = plate length", remark=_FLUID_MEAN,
     limits=(Limit('Re', _re, 10.0, 1.0e7), Limit('Pr', _pr, 0.5, 2000.0)))
_add(NUSSELT, 'plate_laminar', 'Flat plate, laminar boundary layer', _FORCED_EXTERNAL, 'nu_plate', (_RE_L, _PR),
     _plate_laminar, 'Nu_L', _LAM_TEXT, "Re < 1e5, Pr > 0.5", _VDI, length="L = plate length", remark=_FLUID_MEAN,
     limits=(Limit('Re', _re, None, 1.0e5), Limit('Pr', _pr, 0.5, None)))
_add(NUSSELT, 'plate_turbulent', 'Flat plate, turbulent boundary layer', _FORCED_EXTERNAL, 'nu_plate',
     (_RE_L, _PR), _plate_turbulent, 'Nu_L', _TURB_TEXT, "5e5 < Re < 1e7, 0.5 < Pr < 2000", _VDI,
     length="L = plate length", remark=_FLUID_MEAN,
     limits=(Limit('Re', _re, 5.0e5, 1.0e7), Limit('Pr', _pr, 0.5, 2000.0)))
_add(NUSSELT, 'plate_unheated_start', 'Flat plate with unheated starting length (laminar)', _FORCED_EXTERNAL,
     'nu_plate_unheated_start',
     (_RE_L, _PR, Argument('L_0', LENGTH, 'heated length', 'L_0'),
      Argument('L', LENGTH, 'total length from the leading edge', 'L')),
     _plate_unheated_start, 'Nu_L',
     "Nu = 0.664·√Re·Pr^(1/3)·f\nf = [1 - (1 - L_0/L)^(3/4)]^(2/3) / (L_0/L)",
     "Re < 1e5", _VDI, length="L = total length",
     remark="α = Nu·λ/L is the mean over the heated length L_0. " + _FLUID_MEAN
            + " Turbulent boundary layer: plate_turbulent with L = L_0 (0.1 ≤ L_0/L ≤ 1).",
     limits=(Limit('Re', _re, None, 1.0e5),))
_add(NUSSELT, 'cylinder_cross', 'Cylinder in cross flow', _FORCED_EXTERNAL, 'nu_cylinder_cross', (_RE_L, _PR),
     _cylinder_cross, 'Nu_L', f"Nu = 0.3 + √(Nu_lam² + Nu_turb²)\n{_LAM_TEXT}\n{_TURB_TEXT}",
     "10 < Re < 1e7, 0.6 < Pr < 1000", _VDI, length="L = π/2·D",
     remark="L is the length of flow over the surface. Pipes, wires and profiles; other profiles: "
            "L = wetted surface / projected perimeter (rectangle a × b: L = a + b). " + _FLUID_MEAN,
     limits=(Limit('Re', _re, 10.0, 1.0e7), Limit('Pr', _pr, 0.6, 1000.0)))
_add(NUSSELT, 'cylinder_inclined', 'Cylinder in inclined flow', _FORCED_EXTERNAL, 'nu_cylinder_inclined',
     (_RE_L, _PR, Argument('phi', ANGLE, 'angle between flow and cylinder axis (90° = cross flow)', 'phi')),
     _cylinder_inclined, 'Nu_L',
     f"Nu = C(φ)·[0.3 + √(Nu_lam² + Nu_turb²)]\n{_LAM_TEXT}\n{_TURB_TEXT}\n"
     "φ   90°   80°   70°   60°   50°   40°   30°   20°\n"
     "C   1.00  1.00  0.99  0.95  0.86  0.75  0.63  0.50\n(linear in between)",
     "10 < Re < 1e7, 0.6 < Pr < 1000, 20° ≤ φ ≤ 90°", _VDI, length="L = π/2·D", remark=_FLUID_MEAN,
     limits=(Limit('Re', _re, 10.0, 1.0e7), Limit('Pr', _pr, 0.6, 1000.0)))
_add(NUSSELT, 'cylinder_churchill_bernstein', 'Cylinder in cross flow (Churchill-Bernstein)', _FORCED_EXTERNAL,
     'nu_cylinder_cross', (Argument('Re', NUMBER, 'Reynolds number w·D/ν', 'Re_D'), _PR),
     _cylinder_churchill_bernstein, 'Nu_D',
     "Nu = 0.3 + 0.62·√Re·Pr^(1/3) / [1 + (0.4/Pr)^(2/3)]^(1/4)\n"
     "           · [1 + (Re/282000)^(5/8)]^(4/5)",
     "Re·Pr ≥ 0.2", "Churchill, Bernstein (1977), J. Heat Transfer 99, 300-306", length="L = D (diameter)",
     remark="Fluid properties at the film temperature (T_S + T_∞)/2.",
     limits=(Limit('Re·Pr', lambda Re, Pr: Re * Pr, 0.2, None),))
_add(NUSSELT, 'sphere', 'Sphere in a flow', _FORCED_EXTERNAL, 'nu_sphere',
     (Argument('Re', NUMBER, 'Reynolds number w·D/ν', 'Re_D'), _PR), _sphere, 'Nu_D',
     f"Nu = 2 + √(Nu_lam² + Nu_turb²)\n{_LAM_TEXT}\n{_TURB_TEXT}",
     "1 < Re < 1e6, 0.7 < Pr < 600", "Baehr, Stephan: Wärme- und Stoffübertragung (2010)",
     length="L = D (diameter)", remark=_FLUID_MEAN,
     limits=(Limit('Re', _re, 1.0, 1.0e6), Limit('Pr', _pr, 0.7, 600.0)))

_PIPE_T_TEXT = ("Re < 2300 (laminar, with hydrodynamic entrance):\n"
                "  Nu = [3.66³ + 0.7³ + (Nu_2 - 0.7)³ + Nu_3³]^(1/3)\n"
                "  Nu_2 = 1.615·(Re·Pr·d/L)^(1/3)\n"
                "  Nu_3 = [2/(1 + 22·Pr)]^(1/6)·(Re·Pr·d/L)^(1/2)\n")
_PIPE_Q_TEXT = ("Re < 2300 (laminar, with hydrodynamic entrance):\n"
                "  Nu = [4.364³ + 0.6³ + (Nu_2 - 0.6)³ + Nu_3³]^(1/3)\n"
                "  Nu_2 = 1.953·(Re·Pr·d/L)^(1/3)\n"
                "  Nu_3 = 0.924·Pr^(1/3)·(Re·d/L)^(1/2)\n")
_PIPE_TURB_TEXT = ("Re ≥ 1e4 (turbulent):\n"
                   "  Nu = (ξ/8)·Re·Pr / [1 + 12.7·√(ξ/8)·(Pr^(2/3) - 1)]\n"
                   "       · [1 + (d/L)^(2/3)]\n"
                   "  ξ = (1.8·lg Re - 1.5)^(-2)\n"
                   "2300 ≤ Re < 1e4 (transition):\n"
                   "  Nu = (1 - γ)·Nu_lam(Re = 2300) + γ·Nu_turb(Re = 1e4)\n"
                   "  γ = (Re - 2300)/(1e4 - 2300)")
_add(NUSSELT, 'pipe', 'Pipe flow, constant wall temperature', _FORCED_PIPE, 'nu_pipe', _PIPE_ARGUMENTS, _pipe,
     'Nu_d', _PIPE_T_TEXT + _PIPE_TURB_TEXT,
     "Re ≤ 1e6, d/L ≤ 1, 0.6 ≤ Pr ≤ 1000", _VDI, length="L = d",
     remark="One function for laminar, transitional and turbulent flow (continuous in Re). Range of Pr: "
            "no limit in laminar flow, 0.6 ... 1000 in the transition, 0.1 ... 1000 in turbulent flow. "
            + _FLUID_MEAN + " Non-circular ducts, turbulent: hydraulic diameter.",
     regime_limits=_pipe_limits(False))
_add(NUSSELT, 'pipe_q', 'Pipe flow, constant heat flux', _FORCED_PIPE, 'nu_pipe_q', _PIPE_ARGUMENTS, _pipe_q,
     'Nu_d', _PIPE_Q_TEXT + _PIPE_TURB_TEXT,
     "Re ≤ 1e6, d/L ≤ 1, 0.7 ≤ Pr ≤ 1000", _VDI,
     length="L = d",
     remark="One function for laminar, transitional and turbulent flow (continuous in Re). Range of Pr: "
            "0.7 ... 1000 in laminar flow, 0.6 ... 1000 in the transition, 0.1 ... 1000 in turbulent flow. "
            + _FLUID_MEAN,
     regime_limits=_pipe_limits(True))
_add(NUSSELT, 'pipe_developed', 'Laminar pipe flow, developed, constant wall temperature', _FORCED_PIPE,
     'nu_pipe', _PIPE_ARGUMENTS, _pipe_developed, 'Nu_d',
     "Nu = [3.66³ + 0.7³ + (Nu_2 - 0.7)³]^(1/3)\nNu_2 = 1.615·(Re·Pr·d/L)^(1/3)",
     "Re < 2300", _VDI, length="L = d",
     remark=_FLUID_MEAN + " Hydrodynamically developed flow (thermal entrance only).",
     limits=(Limit('Re', _re, None, RE_LAMINAR),))
_add(NUSSELT, 'pipe_developed_q', 'Laminar pipe flow, developed, constant heat flux', _FORCED_PIPE, 'nu_pipe_q',
     _PIPE_ARGUMENTS, _pipe_developed_q, 'Nu_d',
     "Nu = [4.364³ + 0.6³ + (Nu_2 - 0.6)³]^(1/3)\nNu_2 = 1.953·(Re·Pr·d/L)^(1/3)",
     "Re < 2300", _VDI, length="L = d",
     remark=_FLUID_MEAN + " Hydrodynamically developed flow (thermal entrance only).",
     limits=(Limit('Re', _re, None, RE_LAMINAR),))
_add(NUSSELT, 'pipe_dittus_boelter', 'Turbulent pipe flow (Dittus-Boelter)', _FORCED_PIPE, 'nu_pipe',
     (_RE_D, _PR, Argument('n', NUMBER, 'exponent: 0.4 fluid is heated, 0.3 fluid is cooled', '0.4')),
     _pipe_dittus_boelter, 'Nu_d', "Nu = 0.023·Re^0.8·Pr^n\nn = 0.4 (fluid is heated), n = 0.3 (fluid is cooled)",
     "Re ≥ 1e4, 0.6 ≤ Pr ≤ 160, L/d ≥ 10", "Dittus, Boelter (1930); see e.g. Incropera et al., "
     "Fundamentals of Heat and Mass Transfer", length="L = d",
     remark="Fully developed turbulent flow in smooth pipes, moderate temperature differences. "
            "Fluid properties at the mean fluid temperature.",
     limits=(Limit('Re', _re, 1.0e4, None), Limit('Pr', _pr, 0.6, 160.0)))

_CHURCHILL_TEXT = "f_1(Pr) = [1 + (0.492/Pr)^(9/16)]^(-16/9)"
_add(NUSSELT, 'free_vertical_plate', 'Vertical wall', _FREE_EXTERNAL, 'nu_free_vertical_plate', (_RA, _PR),
     _free_vertical_plate, 'Nu_L', f"Nu = {{0.825 + 0.387·[Ra·f_1(Pr)]^(1/6)}}²\n{_CHURCHILL_TEXT}",
     "0.1 < Ra < 1e12, Pr > 0.001", _VDI, length="L = H (height)", remark=_FILM,
     limits=(Limit('Ra', _ra, 0.1, 1.0e12), Limit('Pr', _pr, 0.001, None)))
_add(NUSSELT, 'free_vertical_cylinder', 'Vertical cylinder', _FREE_EXTERNAL, 'nu_free_vertical_cylinder',
     (_RA, _PR, Argument('H', LENGTH, 'height', 'H'), Argument('D', LENGTH, 'diameter', 'D')),
     _free_vertical_cylinder, 'Nu_L',
     f"Nu = {{0.825 + 0.387·[Ra·f_1(Pr)]^(1/6)}}² + 0.435·H/D\n{_CHURCHILL_TEXT}",
     "0.1 < Ra < 1e12, Pr > 0.001", _VDI, length="L = H (height)", remark=_FILM,
     limits=(Limit('Ra', _ra, 0.1, 1.0e12), Limit('Pr', _pr, 0.001, None)))
_add(NUSSELT, 'free_inclined_down', 'Inclined wall, heated side facing down', _FREE_EXTERNAL,
     'nu_free_inclined_down', (_RA, _PR, _GAMMA), _free_inclined_down, 'Nu_L',
     f"Nu = {{0.825 + 0.387·[Ra·cos(γ)·f_1(Pr)]^(1/6)}}²\n{_CHURCHILL_TEXT}",
     "0.1 < Ra < 1e12, Pr > 0.001", _VDI, length="L = length along the slope",
     remark=_FILM + " Heat release at the lower side or cooling at the upper side (stable layering).",
     limits=(Limit('Ra', _ra, 0.1, 1.0e12), Limit('Pr', _pr, 0.001, None)))
_add(NUSSELT, 'free_inclined_up', 'Inclined wall, heated side facing up', _FREE_EXTERNAL, 'nu_free_inclined_up',
     (_RA, _GAMMA), _free_inclined_up, 'Nu_L',
     "Nu = 0.56·[Ra_c·cos(γ)]^(1/4) + 0.13·[Ra^(1/3) - Ra_c^(1/3)]\n"
     "Ra_c = 10^(8.9 - 0.00178·γ^1.82)   (γ in degrees)",
     "Ra > Ra_c", _VDI, length="L = length along the slope",
     remark=_FILM + " Heat release at the upper side or cooling at the lower side. Measured with water "
                    "(Pr ≈ 7). Below Ra_c the boundary layer is laminar: free_inclined_down.",
     limits=(Limit('Ra/Ra_c', lambda Ra, gamma: Ra / critical_rayleigh(gamma), 1.0, None),))
_add(NUSSELT, 'free_horizontal_up', 'Horizontal plate, heated side facing up', _FREE_EXTERNAL,
     'nu_free_horizontal_up', (_RA, _PR), _free_horizontal_up, 'Nu_L',
     "Ra·f_2(Pr) ≤ 7e4 (laminar):   Nu = 0.766·[Ra·f_2(Pr)]^(1/5)\n"
     "Ra·f_2(Pr) > 7e4 (turbulent): Nu = 0.15·[Ra·f_2(Pr)]^(1/3)\n"
     "f_2(Pr) = [1 + (0.322/Pr)^(11/20)]^(-20/11)",
     "Pr > 0", _VDI, length="L = A/U",
     remark="L = area/perimeter (rectangle: a·b/(2a + 2b), disk: D/4). " + _FILM
            + " Heat release at the upper side or cooling at the lower side.")
_add(NUSSELT, 'free_horizontal_down', 'Horizontal plate, heated side facing down', _FREE_EXTERNAL,
     'nu_free_horizontal_down', (_RA, _PR), _free_horizontal_down, 'Nu_L',
     f"Nu = 0.6·[Ra·f_1(Pr)]^(1/5)\n{_CHURCHILL_TEXT}",
     "1e3 < Ra·f_1(Pr) < 1e10, Pr > 0.001", _VDI, length="L = A/U",
     remark="L = area/perimeter (rectangle: a·b/(2a + 2b), disk: D/4). " + _FILM
            + " Heat release at the lower side or cooling at the upper side.",
     limits=(Limit('Ra·f_1(Pr)', lambda Ra, Pr: Ra * _f1(Pr), 1.0e3, 1.0e10), Limit('Pr', _pr, 0.001, None)))
_add(NUSSELT, 'free_horizontal_cylinder', 'Horizontal cylinder', _FREE_EXTERNAL, 'nu_free_horizontal_cylinder',
     (_RA, _PR), _free_horizontal_cylinder, 'Nu_L',
     "Nu = {0.752 + 0.387·[Ra·f_3(Pr)]^(1/6)}²\nf_3(Pr) = [1 + (0.559/Pr)^(9/16)]^(-16/9)",
     "Pr > 0", _VDI, length="L = π/2·D", remark=_FILM)
_add(NUSSELT, 'free_sphere', 'Sphere', _FREE_EXTERNAL, 'nu_free_sphere', (_RA, _PR), _free_sphere, 'Nu_D',
     "Nu = 2 + 0.56·[Pr/(0.846 + Pr)·Ra]^(1/4)", "", _VDI, length="L = D (diameter)", remark=_FILM)
_add(NUSSELT, 'free_cube', 'Cube', _FREE_EXTERNAL, 'nu_free_cube', (_RA, _PR), _free_cube, 'Nu_L',
     "Nu = 5.748 + 0.752·[Ra/f_4(Pr)]^0.252\nf_4(Pr) = [1 + (0.492/Pr)^(9/16)]^(16/9)",
     "", _VDI, length="L = A/D, D = √(4·A_proj/π)",
     remark="A is the total surface, A_proj its projection onto a horizontal plane. " + _FILM)

_add(NUSSELT, 'layer_horizontal', 'Horizontal layer, heated from below', _FREE_LAYER, 'nu_layer_horizontal',
     (Argument('Ra', NUMBER, 'Rayleigh number with the layer thickness s', 'Ra_s'),), _layer_horizontal, 'Nu_s',
     "Ra < 1708:          Nu = 1   (conduction)\n"
     "1708 ≤ Ra ≤ 2.2e4:  Nu = 0.208·Ra^0.25\n"
     "Ra > 2.2e4:         Nu = 0.092·Ra^0.33",
     "", _VDI, length="L = s",
     remark="Heat flow upwards, adiabatic side walls; q = Nu·λ/s·(T_S1 - T_S2). The correlation jumps "
            "at Ra = 1708 (from 1 to 1.34).")
_add(NUSSELT, 'layer_inclined', 'Inclined layer, heated from below', _FREE_LAYER, 'nu_layer_inclined',
     (Argument('Ra', NUMBER, 'Rayleigh number with the layer thickness s', 'Ra_s'), _PR, _GAMMA),
     _layer_inclined, 'Nu_s',
     "Nu = C(γ)·Ra^0.33·Pr^0.074\n"
     "γ   0°     30°    45°    60°    90°\n"
     "C   0.049  0.057  0.059  0.065  0.069   (linear in between)",
     "Ra > 1.5e5, 0° ≤ γ ≤ 90°", _VDI, length="L = s",
     remark="Heat flow upwards, adiabatic end walls; γ = 0°: vertical layer.",
     limits=(Limit('Ra', _ra, 1.5e5, None),))
_add(NUSSELT, 'layer_inclined_hollands', 'Inclined air layer (Hollands)', _FREE_LAYER, 'nu_layer_inclined_beta',
     (Argument('Ra', NUMBER, 'Rayleigh number with the layer thickness s', 'Ra_s'),
      Argument('beta', ANGLE, 'tilt against the horizontal', 'beta')),
     _layer_inclined_hollands, 'Nu_s',
     "Nu = 1 + 1.44·[1 - 1708/(Ra·cos β)]⁺\n"
     "            ·[1 - 1708·(sin 1.8β)^1.6/(Ra·cos β)]\n"
     "       + [(Ra·cos β/5830)^(1/3) - 1]⁺\n"
     "[x]⁺ = x for x > 0, otherwise 0",
     "air, 0° ≤ β ≤ 75°, H/s > 12",
     "Hollands, Unny, Raithby, Konicek (1976), J. Heat Transfer 98, 189-193",
     length="L = s",
     remark="Air layers heated from below, e.g. between absorber and cover of a solar collector. "
            "β = 0°: horizontal layer.",
     limits=(Limit('beta', lambda Ra, beta: beta, 0.0, 75.0),))
_add(NUSSELT, 'layer_vertical', 'Vertical layer', _FREE_LAYER, 'nu_layer_vertical',
     (Argument('Ra', NUMBER, 'Rayleigh number with the layer thickness s', 'Ra_s'), _PR,
      Argument('h', LENGTH, 'height of the layer', 'h'), Argument('s', LENGTH, 'layer thickness', 's')),
     _layer_vertical, 'Nu_s',
     "Ra < 1e7 (laminar):\n  Nu = 0.42·Pr^0.012·Ra^0.25·(h/s)^(-0.25)\n"
     "Ra ≥ 1e7 (turbulent):\n  Nu = 0.049·Ra^0.33",
     "1e4 < Ra < 1e9, 1 < h/s < 80", _VDI, length="L = s",
     remark="Horizontal heat flow, adiabatic top and bottom.",
     limits=(Limit('Ra', _ra, 1.0e4, 1.0e9), Limit('h/s', lambda Ra, Pr, h, s: h / s, 1.0, 80.0)))

_MIXED_ARGUMENTS = (Argument('Nu_forced', NUMBER, 'Nusselt number of forced convection', 'Nu_forced'),
                    Argument('Nu_free', NUMBER, 'Nusselt number of free convection', 'Nu_free'))
_MIXED_REMARK = ("Both Nusselt numbers with the same characteristic length. "
                 "Churchill (1977), AIChE J. 23, 10-16.")
_add(NUSSELT, 'mixed_aiding', 'Mixed convection, aiding flow', _MIXED, 'nu_mixed_aiding', _MIXED_ARGUMENTS,
     _mixed_aiding, 'Nu_mixed', "Nu = (Nu_forced³ + Nu_free³)^(1/3)", "0.1 ≤ Pr ≤ 100", _VDI,
     remark="Forced flow in the direction of the buoyancy flow. " + _MIXED_REMARK)
_add(NUSSELT, 'mixed_opposing', 'Mixed convection, opposing flow', _MIXED, 'nu_mixed_opposing',
     _MIXED_ARGUMENTS, _mixed_opposing, 'Nu_mixed', "Nu = (Nu_forced³ - Nu_free³)^(1/3)",
     "0.1 ≤ Pr ≤ 100, Nu_free/Nu_forced < 0.8", _VDI,
     remark="Forced flow against the buoyancy flow. " + _MIXED_REMARK,
     limits=(Limit('Nu_free/Nu_forced', lambda Nu_forced, Nu_free: Nu_free / Nu_forced, None, 0.8),))


# =====================================================================================================
# Sichtfaktoren (von Fläche 1 nach Fläche 2)
# =====================================================================================================

_MAREK = "Marek, Nitsche: Praxis der Wärmeübertragung (2007)"
_STRINGS = "Hottel's crossed-strings method (exact for long surfaces)"
_TEXTBOOK = "e.g. Incropera et al., Fundamentals of Heat and Mass Transfer; checked by numerical integration"
_STRIP_ELEMENT = ("Integration of the two-dimensional kernel 1/2·cos β dβ over the plate "
                  "(β from the normal of the element); checked by numerical integration")
_CYLINDER_SENSOR = "Reciprocity with plate_cylinder (angle subtended by the plate); checked by numerical integration"
_LONG = 'Long surfaces (2-D)'
_FINITE = 'Finite surfaces (3-D)'
_ELEMENT = 'Small elements'


def _length(name, description, variable=None):
    return Argument(name, LENGTH, description, variable or name)


def _disks_coaxial(R_1, R_2, L):
    x1, x2 = R_1 / L, R_2 / L
    s = 1 + (1 + x2 ** 2) / x1 ** 2
    return 0.5 * (s - np.sqrt(s ** 2 - 4 * (x2 / x1) ** 2))


def _rectangles_parallel(x, y, L):
    X, Y = x / L, y / L
    return 2 / (np.pi * X * Y) * (
        0.5 * np.log((1 + X ** 2) * (1 + Y ** 2) / (1 + X ** 2 + Y ** 2))
        + X * np.sqrt(1 + Y ** 2) * np.arctan(X / np.sqrt(1 + Y ** 2))
        + Y * np.sqrt(1 + X ** 2) * np.arctan(Y / np.sqrt(1 + X ** 2))
        - X * np.arctan(X) - Y * np.arctan(Y))


def _rectangles_perpendicular(x, y, z):
    W, H = y / x, z / x
    s = W ** 2 + H ** 2
    return (W * np.arctan(1 / W) + H * np.arctan(1 / H) - np.sqrt(s) * np.arctan(1 / np.sqrt(s))
            + 0.25 * np.log((1 + W ** 2) * (1 + H ** 2) / (1 + s))
            + 0.25 * W ** 2 * np.log(W ** 2 * (1 + s) / ((1 + W ** 2) * s))
            + 0.25 * H ** 2 * np.log(H ** 2 * (1 + s) / ((1 + H ** 2) * s))) / (np.pi * W)


def _inside(name, outer, inner):
    if np.any(np.asarray(inner) > np.asarray(outer)):
        raise ValueError(f"ViewFactor({name}): R_2 ist größer als R_1 - Fläche 1 ist die äußere, "
                         f"Fläche 2 die innere")


def _cylinders_concentric(R_1, R_2):
    _inside("cylinders_concentric", R_1, R_2)
    return R_2 / R_1


def _spheres_concentric(R_1, R_2):
    _inside("spheres_concentric", R_1, R_2)
    return (R_2 / R_1) ** 2


def _cylinders_parallel(R_1, R_2, L):
    xi = R_2 / R_1
    eta = 1 + xi + L / R_1
    return (np.pi + np.sqrt(eta ** 2 - (xi + 1) ** 2) - np.sqrt(eta ** 2 - (xi - 1) ** 2)
            + (xi - 1) * np.arccos((xi - 1) / eta) - (xi + 1) * np.arccos((xi + 1) / eta)) / (2 * np.pi)


def _plates_parallel(B, H):
    return np.sqrt(1 + (H / B) ** 2) - H / B


def _plates_perpendicular(B, H):
    return 0.5 * (1 + H / B - np.sqrt(1 + (H / B) ** 2))


def _plates_parallel_symmetric(B_1, B_2, H):
    return (np.sqrt((B_1 + B_2) ** 2 + 4 * H ** 2) - np.sqrt((B_2 - B_1) ** 2 + 4 * H ** 2)) / (2 * B_1)


def _plates_inclined(alpha):
    if np.any(np.asarray(alpha) <= 0) or np.any(np.asarray(alpha) > 180):
        raise ValueError(f"ViewFactor(plates_inclined): alpha = {_shown(alpha)}° - der Winkel zwischen den "
                         f"Platten liegt zwischen 0° und 180°")
    return 1 - np.sin(np.radians(alpha) / 2)


def _triangle(w_1, w_2, w_3):
    sides = [np.asarray(w, dtype=float) for w in (w_1, w_2, w_3)]
    for i in range(3):
        if np.any(sides[i] > sides[(i + 1) % 3] + sides[(i + 2) % 3]):
            raise ValueError("ViewFactor(triangle): aus diesen drei Breiten lässt sich kein Dreieck bilden "
                             "(eine Seite ist länger als die beiden anderen zusammen)")
    return (w_1 + w_2 - w_3) / (2 * w_1)


def _sphere_rectangle(x, y, z):
    return np.arctan(x * y / (z * np.sqrt(x ** 2 + y ** 2 + z ** 2))) / (4 * np.pi)


def _element_rectangle_parallel(a, b, c):
    A, B = a / c, b / c
    return (A / np.sqrt(1 + A ** 2) * np.arctan(B / np.sqrt(1 + A ** 2))
            + B / np.sqrt(1 + B ** 2) * np.arctan(A / np.sqrt(1 + B ** 2))) / (2 * np.pi)


def _element_rectangle_perpendicular(a, b, c):
    r = np.sqrt(a ** 2 + c ** 2)
    return (np.arctan(b / c) - c / r * np.arctan(b / r)) / (2 * np.pi)


def _sphere_disk(R, L):
    return 0.5 * (1 - 1 / np.sqrt(1 + (R / L) ** 2))


def _plate_cylinder(R, A, B, H):
    if np.any(np.asarray(R) >= np.asarray(H)):
        raise ValueError("ViewFactor(plate_cylinder): der Zylinder berührt die Ebene der Platte (R >= H)")
    if np.any(np.asarray(A) >= np.asarray(B)):
        raise ValueError("ViewFactor(plate_cylinder): A ist der Abstand der nahen, B der der fernen "
                         "Plattenkante von der Zylinderachse (A < B)")
    return R / (B - A) * (np.arctan(B / H) - np.arctan(A / H))


def _plate_edges(name, A, B, reference):
    if np.any(np.asarray(A) >= np.asarray(B)):
        raise ValueError(f"ViewFactor({name}): A ist der Abstand der nahen, B der der fernen "
                         f"Plattenkante {reference} (A < B)")


def _element_plate_parallel(A, B, H):
    # langes ebenes Flächenelement: dφ = 1/2·cos β dβ, β von der Flächennormale; sin β = x/√(x² + H²)
    _plate_edges("element_plate_parallel", A, B, "von der Normale des Elements")
    return 0.5 * (B / np.hypot(B, H) - A / np.hypot(A, H))


def _element_plate_perpendicular(H, C):
    if np.any(np.asarray(C) < 0):
        raise ValueError(f"ViewFactor(element_plate_perpendicular): C = {_shown(C)} - der Abstand der Platte "
                         f"vom Element ist nicht negativ (C >= 0)")
    # die Platte reicht von β = 90° (Fußpunkt in der Ebene des Elements) bis sin β = C/√(C² + H²)
    return 0.5 * (1 - C / np.hypot(C, H))


def _cylinder_plate(A, B, H):
    # Anteil des Vollwinkels, unter dem die Platte von der Achse aus erscheint (Gegenrichtung von plate_cylinder)
    _plate_edges("cylinder_plate", A, B, "von der Zylinderachse")
    return (np.arctan(B / H) - np.arctan(A / H)) / (2 * np.pi)


def _plate_cylinder_row(D, L):
    if np.any(np.asarray(D) > np.asarray(L)):
        raise ValueError("ViewFactor(plate_cylinder_row): der Durchmesser D ist größer als die Teilung L")
    ratio = D / L
    return 1 - np.sqrt(1 - ratio ** 2) + ratio * np.arctan(np.sqrt(1 / ratio ** 2 - 1))


_add(VIEW_FACTOR, 'plates_parallel', 'Long parallel plates of equal width', _LONG, 'vf_plates_parallel',
     (_length('B', 'width of both plates'), _length('H', 'distance')), _plates_parallel, 'phi_12',
     "φ_12 = φ_21 = √(1 + (H/B)²) - H/B", "", _MAREK)
_add(VIEW_FACTOR, 'plates_parallel_symmetric', 'Long parallel plates of different width', _LONG,
     'vf_plates_parallel_symmetric',
     (_length('B_1', 'width of plate 1'), _length('B_2', 'width of plate 2'), _length('H', 'distance')),
     _plates_parallel_symmetric, 'phi_12',
     "φ_12 = [√((B_1 + B_2)² + 4·H²) - √((B_2 - B_1)² + 4·H²)]\n       / (2·B_1)", "", _MAREK,
     remark="Plates centred above each other.")
_add(VIEW_FACTOR, 'plates_perpendicular', 'Long perpendicular plates with a common edge', _LONG,
     'vf_plates_perpendicular', (_length('B', 'width of plate 1'), _length('H', 'width of plate 2')),
     _plates_perpendicular, 'phi_12', "φ_12 = 1/2·[1 + H/B - √(1 + (H/B)²)]", "", _MAREK)
_add(VIEW_FACTOR, 'plates_inclined', 'Long plates of equal width with a common edge', _LONG, 'vf_plates_inclined',
     (Argument('alpha', ANGLE, 'angle between the plates', 'alpha'),), _plates_inclined, 'phi_12',
     "φ_12 = φ_21 = 1 - sin(α/2)", "0° < α ≤ 180°", _STRINGS)
_add(VIEW_FACTOR, 'triangle', 'Long enclosure of three plates', _LONG, 'vf_triangle',
     (_length('w_1', 'width of plate 1'), _length('w_2', 'width of plate 2'),
      _length('w_3', 'width of plate 3')), _triangle, 'phi_12',
     "φ_12 = (w_1 + w_2 - w_3) / (2·w_1)", "", _STRINGS)
_add(VIEW_FACTOR, 'cylinders_concentric', 'Long concentric cylinders', _LONG, 'vf_cylinders_concentric',
     (_length('R_1', 'radius of the outer cylinder (surface 1)'),
      _length('R_2', 'radius of the inner cylinder (surface 2)')), _cylinders_concentric, 'phi_12',
     "φ_12 = R_2/R_1", "R_2 ≤ R_1", _MAREK, remark="φ_21 = 1, φ_11 = 1 - R_2/R_1.")
_add(VIEW_FACTOR, 'cylinders_parallel', 'Long parallel cylinders', _LONG, 'vf_cylinders_parallel',
     (_length('R_1', 'radius of cylinder 1'), _length('R_2', 'radius of cylinder 2'),
      _length('L', 'gap between the surfaces')), _cylinders_parallel, 'phi_12',
     "φ_12 = 1/(2π)·{π + √(η² - (ξ + 1)²) - √(η² - (ξ - 1)²)\n"
     "   + (ξ - 1)·arccos[(ξ - 1)/η] - (ξ + 1)·arccos[(ξ + 1)/η]}\n"
     "ξ = R_2/R_1,  η = 1 + ξ + L/R_1", "", _MAREK)
_add(VIEW_FACTOR, 'plate_cylinder', 'Long cylinder and parallel plate', _LONG, 'vf_plate_cylinder',
     (_length('R', 'radius of the cylinder'),
      Argument('A', OFFSET, 'distance of the near edge of the plate from the cylinder axis (negative: the plate reaches below the cylinder)', 'A'),
      Argument('B', OFFSET, 'distance of the far edge of the plate from the cylinder axis', 'B'),
      _length('H', 'height of the cylinder axis above the plate')), _plate_cylinder, 'phi_12',
     "φ_12 = R/(B - A)·[arctan(B/H) - arctan(A/H)]", "H > R, B > A", _TEXTBOOK,
     remark="Surface 1 is the plate, surface 2 the cylinder.")
_add(VIEW_FACTOR, 'plate_cylinder_row', 'Row of long cylinders and large plate', _LONG, 'vf_plate_cylinder_row',
     (_length('D', 'diameter of the cylinders'), _length('L', 'spacing of the cylinder axes')),
     _plate_cylinder_row, 'phi_12',
     "φ_12 = 1 - √(1 - (D/L)²) + D/L·arctan√((L/D)² - 1)", "D ≤ L", _TEXTBOOK,
     remark="Surface 1 is the (infinite) plate, surface 2 the row of cylinders.")
_add(VIEW_FACTOR, 'cylinder_plate', 'Long cylinder (sensor) and parallel plate', _LONG, 'vf_cylinder_plate',
     (Argument('A', OFFSET, 'distance of the near edge of the plate from the cylinder axis (negative: the plate reaches below the cylinder)', 'A'),
      Argument('B', OFFSET, 'distance of the far edge of the plate from the cylinder axis', 'B'),
      _length('H', 'distance of the cylinder axis from the plane of the plate')), _cylinder_plate, 'phi_12',
     "φ_12 = 1/(2π)·[arctan(B/H) - arctan(A/H)]", "B > A, cylinder radius < H", _CYLINDER_SENSOR,
     remark="Surface 1 is the cylinder, e.g. a thin sensor for the mean radiant temperature: "
            "σ·T_r⁴ = Σ φ_1j·J_j. The result does not depend on its radius. "
            "Reverse direction of plate_cylinder.")
_add(VIEW_FACTOR, 'element_plate_parallel', 'Long plane element and parallel plate', _LONG,
     'vf_element_plate_parallel',
     (Argument('A', OFFSET, 'distance of the near edge of the plate from the normal of the element (negative: the plate reaches past the element)', 'A'),
      Argument('B', OFFSET, 'distance of the far edge of the plate from the normal of the element', 'B'),
      _length('H', 'distance of the plate from the element')), _element_plate_parallel, 'phi_12',
     "φ_12 = 1/2·[B/√(B² + H²) - A/√(A² + H²)]", "H > 0, B > A", _STRIP_ELEMENT,
     remark="Surface 1 is one side of a long, narrow plane element (strip) parallel to the plate. "
            "Plane radiant temperature of this side: σ·T_pr⁴ = Σ φ_1j·J_j (radiant temperature asymmetry: "
            "difference of the two sides).")
_add(VIEW_FACTOR, 'element_plate_perpendicular', 'Long plane element and perpendicular plate', _LONG,
     'vf_element_plate_perpendicular',
     (_length('H', 'height of the plate above the plane of the element'),
      Argument('C', OFFSET, 'distance of the plate from the element', 'C')),
     _element_plate_perpendicular, 'phi_12',
     "φ_12 = 1/2·[1 - C/√(C² + H²)]", "H > 0, C ≥ 0", _STRIP_ELEMENT,
     remark="Surface 1 is one side of a long, narrow plane element (strip); the plate stands on the plane "
            "of the element. A plate that begins above this plane: subtract two plates.")

_add(VIEW_FACTOR, 'disks_coaxial', 'Coaxial parallel disks', _FINITE, 'vf_disks_coaxial',
     (_length('R_1', 'radius of disk 1'), _length('R_2', 'radius of disk 2'), _length('L', 'distance')),
     _disks_coaxial, 'phi_12',
     "φ_12 = 1/2·[η - √(η² - 4·(ξ_2/ξ_1)²)]\nη = (ξ_1² + ξ_2² + 1)/ξ_1²,  ξ_1 = R_1/L,  ξ_2 = R_2/L", "", _MAREK)
_add(VIEW_FACTOR, 'rectangles_parallel', 'Parallel rectangles of equal size', _FINITE, 'vf_rectangles_parallel',
     (_length('x', 'side of the rectangles'), _length('y', 'other side of the rectangles'),
      _length('L', 'distance')), _rectangles_parallel, 'phi_12',
     "φ_12 = 2/(π·ξ·η)·{1/2·ln[(1 + ξ²)(1 + η²)/(1 + ξ² + η²)]\n"
     "        + ξ·√(1 + η²)·arctan[ξ/√(1 + η²)]\n"
     "        + η·√(1 + ξ²)·arctan[η/√(1 + ξ²)]\n"
     "        - ξ·arctan ξ - η·arctan η}\n"
     "ξ = x/L,  η = y/L", "", _MAREK, remark="Rectangles directly opposite each other.")
_add(VIEW_FACTOR, 'rectangles_perpendicular', 'Perpendicular rectangles with a common edge', _FINITE,
     'vf_rectangles_perpendicular',
     (_length('x', 'length of the common edge'), _length('y', 'width of rectangle 1'),
      _length('z', 'height of rectangle 2')), _rectangles_perpendicular, 'phi_12',
     "φ_12 = 1/(π·ξ)·{ξ·arctan(1/ξ) + η·arctan(1/η)\n"
     "        - √(ξ² + η²)·arctan[1/√(ξ² + η²)]\n"
     "        + 1/4·ln[(1 + ξ²)(1 + η²)/(1 + ξ² + η²)]\n"
     "        + ξ²/4·ln[ξ²·(1 + ξ² + η²)/((1 + ξ²)(ξ² + η²))]\n"
     "        + η²/4·ln[η²·(1 + ξ² + η²)/((1 + η²)(ξ² + η²))]}\n"
     "ξ = y/x,  η = z/x", "", _MAREK)
_add(VIEW_FACTOR, 'spheres_concentric', 'Concentric spheres', _FINITE, 'vf_spheres_concentric',
     (_length('R_1', 'radius of the outer sphere (surface 1)'),
      _length('R_2', 'radius of the inner sphere (surface 2)')), _spheres_concentric, 'phi_12',
     "φ_12 = (R_2/R_1)²", "R_2 ≤ R_1", "Reciprocity A_1·φ_12 = A_2·φ_21 with φ_21 = 1",
     remark="φ_21 = 1, φ_11 = 1 - (R_2/R_1)².")
_add(VIEW_FACTOR, 'sphere_disk', 'Sphere and coaxial disk', _FINITE, 'vf_sphere_disk',
     (_length('R', 'radius of the disk'), _length('L', 'distance of the disk from the centre of the sphere')),
     _sphere_disk, 'phi_12', "φ_12 = 1/2·[1 - 1/√(1 + (R/L)²)]", "sphere radius < L",
     _TEXTBOOK, remark="Surface 1 is the sphere; the result does not depend on its radius.")

_add(VIEW_FACTOR, 'sphere_rectangle', 'Small sphere and rectangle', _ELEMENT, 'vf_sphere_rectangle',
     (_length('x', 'side of the rectangle'), _length('y', 'other side of the rectangle'),
      _length('z', 'distance of the sphere from the corner')), _sphere_rectangle, 'phi_12',
     "φ_12 = 1/(4π)·arctan[ξ·η/√(1 + ξ² + η²)]\nξ = x/z,  η = y/z", "",
     "Hamilton, Morgan (1952), NACA TN 2836",
     remark="The sphere lies on the normal through one corner of the rectangle. Other positions: "
            "add or subtract rectangles.")
_add(VIEW_FACTOR, 'element_rectangle_parallel', 'Plane element and parallel rectangle', _ELEMENT,
     'vf_element_rectangle_parallel',
     (_length('a', 'side of the rectangle'), _length('b', 'other side of the rectangle'),
      _length('c', 'distance')), _element_rectangle_parallel, 'phi_12',
     "φ_12 = 1/(2π)·{A/√(1 + A²)·arctan[B/√(1 + A²)]\n"
     "              + B/√(1 + B²)·arctan[A/√(1 + B²)]}\n"
     "A = a/c,  B = b/c", "", _TEXTBOOK,
     remark="The element lies opposite one corner of the rectangle and faces it. Other positions: "
            "add or subtract rectangles.")
_add(VIEW_FACTOR, 'element_rectangle_perpendicular', 'Plane element and perpendicular rectangle', _ELEMENT,
     'vf_element_rectangle_perpendicular',
     (_length('a', 'height of the rectangle above the plane of the element'),
      _length('b', 'width of the rectangle'), _length('c', 'distance of the element from the rectangle')),
     _element_rectangle_perpendicular, 'phi_12',
     "φ_12 = 1/(2π)·{arctan(b/c)\n              - c/√(a² + c²)·arctan[b/√(a² + c²)]}", "", _TEXTBOOK,
     remark="The rectangle stands on the plane of the element; the element lies on the normal "
            "through one lower corner.")


# =====================================================================================================
# Wärmeübertrager: Betriebscharakteristik ε = f(NTU, C*)
# =====================================================================================================
#
# Bezeichnungen wie im Skriptum (NTU- und LMTD-Methode, Gl. 3.1 - 3.14; Festlegung des Nutzers 07.12.2026):
# U Wärmedurchgangskoeffizient, U·A Übertragungsfähigkeit, C_dot = m_dot·c_p Wärmekapazitätsstrom,
# C_dot_min / C_dot_max der kleinere / größere der beiden Ströme, C* = C_dot_min/C_dot_max,
# NTU = U·A/C_dot_min. Effectiveness und CorrectionFactor verwenden dieselben Größen NTU und C.

_MITCHELL = "Mitchell, Braun: Principles of Heating, Ventilation, and Air Conditioning in Buildings (2012)"
_KAYS = "e.g. Kays, London: Compact Heat Exchangers; Incropera et al.; checked by numerical solution"
_HX_DEFINITIONS = "NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max"
_NTU = Argument('NTU', NUMBER, 'number of transfer units, NTU = U·A/C_dot_min', 'NTU')
_C = Argument('C', NUMBER, 'capacity rate ratio C* = C_dot_min/C_dot_max (0 ... 1)', 'C_star')
_BASIC = 'Basic arrangements'
_CROSS = 'Cross flow'
_SHELL = 'Shell and tube'
_HX_SYMBOLS = ("U·A: overall conductance (UA value); C_dot = m_dot·c_p: capacity rate of a stream; C_dot_min and "
               "C_dot_max: the smaller and the larger one of C_dot_h (hot stream) and C_dot_c (cold stream).")
_NTU_REMARK = ("ε = Q_dot/Q_dot_max with Q_dot_max = C_dot_min·(T_h,in - T_c,in), hence "
               "Q_dot = ε·C_dot_min·(T_h,in - T_c,in). " + _HX_SYMBOLS)


def _ntu_arguments(name, NTU, C=None, family=EFFECTIVENESS):
    if np.any(np.asarray(NTU) < 0):
        raise ValueError(f"{family}({name}): NTU = {_shown(NTU)} darf nicht negativ sein")
    if C is not None and (np.any(np.asarray(C) < 0) or np.any(np.asarray(C) > 1 + 1e-9)):
        raise ValueError(f"{family}({name}): C = {_shown(C)} - das Verhältnis C_dot_min/C_dot_max liegt "
                         f"zwischen 0 und 1")


def _single_stream(NTU):
    _ntu_arguments("single_stream", NTU)
    return -np.expm1(-NTU)


def _counter(NTU, C):
    """Gegenstrom, stetig bis C = 1 (dort NTU/(1 + NTU))."""
    a = NTU * (1 - C)
    denominator = (1 - C) - C * np.expm1(-a)                # = 1 - C*exp(-a)
    equal = np.abs(1 - C) < 1e-9
    return np.where(equal, NTU / (1 + NTU), -np.expm1(-a) / np.where(equal, 1.0, denominator))


def _counterflow(NTU, C):
    _ntu_arguments("counterflow", NTU, C)
    return _counter(NTU, C)


def _parallelflow(NTU, C):
    _ntu_arguments("parallelflow", NTU, C)
    return -np.expm1(-NTU * (1 + C)) / (1 + C)


def _over(numerator, C, limit):
    """numerator/C, für C -> 0 der Grenzwert."""
    small = np.asarray(C) < 1e-12
    return np.where(small, limit, numerator / np.where(small, 1.0, C))


def _crossflow_unmixed(NTU, C):
    _ntu_arguments("crossflow_unmixed", NTU, C)
    exponent = _over(NTU ** 0.22 * np.expm1(-C * NTU ** 0.78), C, -NTU)
    return -np.expm1(exponent)


NTU_SERIES_LIMIT = 1000.0                # Reihenlösung: bis zu dieser NTU ausgewertet


def _crossflow_unmixed_exact(NTU, C):
    """
    Exakte Lösung (Nußelt, in der Form von Mason 1955): Reihe über regularisierte unvollständige
    Gammafunktionen, eps = 1/(C*NTU) * Summe_k P(k, NTU) * P(k, C*NTU) für k = 1, 2, ...
    """
    _ntu_arguments("crossflow_unmixed_exact", NTU, C)
    from scipy.special import gammainc
    NTU, C = np.broadcast_arrays(np.asarray(NTU, dtype=float), np.asarray(C, dtype=float))
    finite = NTU[np.isfinite(NTU)]
    top = float(finite.max()) if finite.size else 0.0
    if top > NTU_SERIES_LIMIT:
        raise ValueError(f"Effectiveness(crossflow_unmixed_exact): NTU = {top:.6g} - die Reihe wird nur bis "
                         f"NTU = {NTU_SERIES_LIMIT:g} ausgewertet")
    terms = int(top + 12 * np.sqrt(top) + 40)               # danach sind die Glieder < 1e-16
    k = np.arange(1, terms + 1, dtype=float).reshape((-1,) + (1,) * NTU.ndim)
    x = C * NTU
    series = (gammainc(k, NTU) * gammainc(k, x)).sum(axis=0)
    small = x < 1e-12                                       # C -> 0 bzw. NTU -> 0: 1 - exp(-NTU)
    return np.where(small, -np.expm1(-NTU), series / np.where(small, 1.0, x))


def _crossflow_cmax_mixed(NTU, C):
    _ntu_arguments("crossflow_cmax_mixed", NTU, C)
    return _over(-np.expm1(C * np.expm1(-NTU)), C, -np.expm1(-NTU))


def _crossflow_cmin_mixed(NTU, C):
    _ntu_arguments("crossflow_cmin_mixed", NTU, C)
    return -np.expm1(_over(np.expm1(-C * NTU), C, -NTU))


def _crossflow_mixed(NTU, C):
    _ntu_arguments("crossflow_mixed", NTU, C)
    NTU, C = np.asarray(NTU, dtype=float), np.asarray(C, dtype=float)
    zero = NTU < 1e-12
    n = np.where(zero, 1.0, NTU)
    small = C * n < 1e-12                                   # C/(1 - exp(-C*NTU)) -> 1/NTU für C -> 0
    second = np.where(small, 1 / n, C / np.where(small, 1.0, -np.expm1(-C * n)))
    value = 1 / (1 / -np.expm1(-n) + second - 1 / n)
    return np.where(zero, 0.0, value)


def _crossflow_2pass(NTU, C):
    _ntu_arguments("crossflow_2pass", NTU, C)
    return (1 + 0.0643 * C * np.expm1(-0.548 * NTU)) * _counter(NTU, C)


def _crossflow_3pass(NTU, C):
    _ntu_arguments("crossflow_3pass", NTU, C)
    return (1 + 0.0411 * C * np.expm1(-0.414 * NTU)) * _counter(NTU, C)


def _shell(NTU, C):
    """Ein Mantelgang, 2, 4, 6 ... Rohrgänge."""
    NTU = np.asarray(NTU, dtype=float)
    root = np.sqrt(1 + C ** 2)
    zero = NTU < 1e-12
    x = np.where(zero, 1.0, NTU) * root
    value = 2 / (1 + C + root * (1 + np.exp(-x)) / -np.expm1(-x))
    return np.where(zero, 0.0, value)


def _shell_tube(NTU, C):
    _ntu_arguments("shell_tube", NTU, C)
    return _shell(NTU, C)


def _shell_tube_n(NTU, C, n):
    _ntu_arguments("shell_tube_n", NTU, C)
    n = np.asarray(n, dtype=float)
    if np.any(n < 1) or np.any(n != np.round(n)):
        raise ValueError(f"Effectiveness(shell_tube_n): n = {_shown(n)} - die Zahl der Mantelgänge ist "
                         f"eine ganze Zahl ab 1")
    single = _shell(NTU / n, C)
    equal = np.abs(1 - C) < 1e-9
    factor = ((1 - single * C) / (1 - single)) ** n
    return np.where(equal, n * single / (1 + (n - 1) * single),
                    (factor - 1) / np.where(equal, 1.0, factor - C))


_COUNTER_TEXT = ("ε_cf = [1 - exp(-NTU·(1 - C*))] / [1 - C*·exp(-NTU·(1 - C*))]\n"
                 "ε_cf = NTU/(1 + NTU)   for C* = 1")


def _add_eps(key, title, group, sketch, arguments, function, formula, validity, source, remark=""):
    _add(EFFECTIVENESS, key, title, group, sketch, arguments, function, 'eps', formula, validity, source,
         length=_HX_DEFINITIONS, remark=(remark + " " if remark else "") + _NTU_REMARK)


_add_eps('counterflow', 'Counterflow', _BASIC, 'hx_counterflow', (_NTU, _C), _counterflow,
         "ε = [1 - exp(-NTU·(1 - C*))] / [1 - C*·exp(-NTU·(1 - C*))]\nε = NTU/(1 + NTU)   for C* = 1",
         "", _MITCHELL)
_add_eps('parallelflow', 'Parallel flow', _BASIC, 'hx_parallelflow', (_NTU, _C), _parallelflow,
         "ε = [1 - exp(-NTU·(1 + C*))] / (1 + C*)", "", _MITCHELL)
_add_eps('single_stream', 'One stream at constant temperature (C* = 0)', _BASIC, 'hx_single_stream',
         (_NTU,), _single_stream, "ε = 1 - exp(-NTU)", "", _MITCHELL,
         "Evaporator, condenser or C_dot_max much larger than C_dot_min - for every flow arrangement.")

_add_eps('crossflow_unmixed', 'Cross flow, both streams unmixed', _CROSS, 'hx_crossflow_unmixed',
         (_NTU, _C), _crossflow_unmixed,
         "ε = 1 - exp{NTU^0.22/C*·[exp(-C*·NTU^0.78) - 1]}", "", _MITCHELL,
         "Approximation of the exact solution; deviates from it by up to about 4 % "
         "(see crossflow_unmixed_exact).")
_add_eps('crossflow_unmixed_exact', 'Cross flow, both streams unmixed (exact)', _CROSS,
         'hx_crossflow_unmixed', (_NTU, _C), _crossflow_unmixed_exact,
         "ε = 1/(C*·NTU)·Σ P(k, NTU)·P(k, C*·NTU),   k = 1, 2, 3, ...\n"
         "P(k, x) = 1 - exp(-x)·[1 + x + x²/2! + ... + x^(k-1)/(k-1)!]",
         "NTU ≤ 1000", "Nusselt (1930); series of Mason (1955); checked by numerical solution",
         "Exact solution of the cross-flow equations.")
_add_eps('crossflow_cmax_mixed', 'Cross flow, C_dot_max mixed, C_dot_min unmixed', _CROSS,
         'hx_crossflow_cmax_mixed', (_NTU, _C), _crossflow_cmax_mixed,
         "ε = 1/C*·{1 - exp[-C*·(1 - exp(-NTU))]}", "", _MITCHELL,
         "One pass; the stream with the larger capacity rate is mixed.")
_add_eps('crossflow_cmin_mixed', 'Cross flow, C_dot_min mixed, C_dot_max unmixed', _CROSS,
         'hx_crossflow_cmin_mixed', (_NTU, _C), _crossflow_cmin_mixed,
         "ε = 1 - exp{-1/C*·[1 - exp(-C*·NTU)]}", "", _KAYS,
         "One pass; the stream with the smaller capacity rate is mixed.")
_add_eps('crossflow_mixed', 'Cross flow, both streams mixed', _CROSS, 'hx_crossflow_mixed',
         (_NTU, _C), _crossflow_mixed,
         "ε = 1 / {1/[1 - exp(-NTU)] + C*/[1 - exp(-C*·NTU)] - 1/NTU}", "", _KAYS)
_add_eps('crossflow_2pass', 'Cross-counterflow, two passes', _CROSS, 'hx_crossflow_2pass',
         (_NTU, _C), _crossflow_2pass,
         "ε = [1 - 0.0643·C*·(1 - exp(-0.548·NTU))]·ε_cf\n" + _COUNTER_TEXT, "", _MITCHELL,
         "Approximation: counterflow with a correction for two cross-flow passes. Checked against the exact "
         "solution with both streams unmixed within a pass and mixed between the passes: within 0.008 in ε "
         "up to NTU = 5 (passes of a single tube row: up to 0.04).")
_add_eps('crossflow_3pass', 'Cross-counterflow, three passes', _CROSS, 'hx_crossflow_3pass',
         (_NTU, _C), _crossflow_3pass,
         "ε = [1 - 0.0411·C*·(1 - exp(-0.414·NTU))]·ε_cf\n" + _COUNTER_TEXT, "", _MITCHELL,
         "Approximation: counterflow with a correction for three cross-flow passes. Checked against the "
         "exact solution with both streams unmixed within a pass and mixed between the passes: within 0.005 "
         "in ε up to NTU = 5 (passes of a single tube row: up to 0.02).")

_SHELL_TEXT = ("ε_1 = 2/{1 + C* + Γ·[1 + exp(-NTU_1·Γ)]/[1 - exp(-NTU_1·Γ)]}\n"
               "Γ = √(1 + C*²)")
_add_eps('shell_tube', 'Shell and tube, one shell pass', _SHELL, 'hx_shell_tube', (_NTU, _C), _shell_tube,
         "ε = 2/{1 + C* + Γ·[1 + exp(-NTU·Γ)]/[1 - exp(-NTU·Γ)]}\nΓ = √(1 + C*²)", "", _MITCHELL,
         "One shell pass and 2, 4, 6 ... tube passes.")
_add_eps('shell_tube_n', 'Shell and tube, n shell passes', _SHELL, 'hx_shell_tube_n',
         (_NTU, _C, Argument('n', NUMBER, 'number of shell passes', '2')), _shell_tube_n,
         "ε = (X - 1)/(X - C*),  X = [(1 - ε_1·C*)/(1 - ε_1)]^n\n"
         "ε = n·ε_1 / [1 + (n - 1)·ε_1]   for C* = 1\n" + _SHELL_TEXT + ",  NTU_1 = NTU/n",
         "", _KAYS,
         "n shell passes in series in overall counterflow, each with 2, 4, 6 ... tube passes; "
         "NTU is the total of all shells.")


# =====================================================================================================
# Korrekturfaktor F der mittleren logarithmischen Temperaturdifferenz:  Q_dot = U·A·ΔT_log·F
# =====================================================================================================
#
# ΔT_log ist die logarithmische Temperaturdifferenz des Gegenstroms mit denselben Ein- und Austritts-
# temperaturen; F = NTU_Gegenstrom/NTU bei gleicher Effektivität. NTU und C sind dieselben Größen wie bei
# Effectiveness: NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max (Skriptum Gl. 3.9, 3.10, 3.13).
#
# Die Näherung F = 1/(1 + a·C^(d·b)·NTU^b)^c (Konstanten nach VDI-Wärmeatlas) ist nur für d = 0.5 symmetrisch
# in den beiden Strömen. Für d ≠ 0.5 passen die Konstanten zu NTU und C EINES bestimmten Stroms der
# Stromführung (hier "Strom 1": die Rohrseite bei den Rohrreihen, der Strom mit einem Durchgang bei den
# Platten - belegt durch den Vergleich mit den exakten Lösungen in test_waermeuebertragung.py). Mit NTU und
# C* gilt die Gleichung deshalb wörtlich, wenn Strom 1 den kleineren Wärmekapazitätsstrom führt. Führt ihn der
# andere Strom, sind die Größen von Strom 1: NTU_1 = NTU·C* und C_1 = 1/C*, also
#     F = 1/(1 + a·C*^((1 - d)·b)·NTU^b)^c.
# Diese Stromführungen stehen deshalb zweimal im Katalog, nach der Lage von C_dot_min - wie crossflow_cmax_mixed
# und crossflow_cmin_mixed bei Effectiveness. Wörtlich mit d gerechnet, obwohl C_dot_min im anderen Strom
# fließt, wäre die Abweichung von der exakten Lösung ein Vielfaches (bis 10 % statt 2 % bei C* >= 0.5).

_F_ROWS_IN = 'Tube rows in cross flow, C_dot_min in the tubes'
_F_ROWS_OUT = 'Tube rows in cross flow, C_dot_min outside the tubes'
_F_PLATE_1 = 'Plate heat exchangers, C_dot_min in the single pass'
_F_PLATE_N = 'Plate heat exchangers, C_dot_max in the single pass'
_F_GENERAL = 'General'
_F_USE = ("Q_dot = U·A·ΔT_log·F with ΔT_log = [(T_h,in - T_c,out) - (T_h,out - T_c,in)] / "
          "ln[(T_h,in - T_c,out)/(T_h,out - T_c,in)], the logarithmic mean temperature difference of "
          "counterflow. " + _HX_SYMBOLS)
_F_ACCURACY = (" Approximation fitted to the exact solution: for F ≥ 0.75 within 2.5 % if C* ≥ 0.5 and "
               "within 6.5 % if C* ≥ 0.2 (checked numerically), less accurate for smaller F. "
               "Exact: CorrectionFactor(effectiveness, ...).")
_F_AS_FITTED = (" The equation is not symmetric in the two streams (d ≠ 0.5): the constants were fitted for "
                "NTU and C* of the {first}, which carries C_dot_min here.")
_F_MIRRORED = (" The equation is not symmetric in the two streams (d ≠ 0.5): the constants were fitted for "
               "the {first}. Here C_dot_min flows {second}, and with NTU and C* as defined the exponent d·b "
               "becomes (1 - d)·b.")


def _factor_arguments(name, NTU, C):
    _ntu_arguments(name, NTU, C, family=CORRECTION_FACTOR)


def _factor_counterflow(NTU, C):
    _factor_arguments("counterflow", NTU, C)
    return 1.0 + 0.0 * (np.asarray(NTU, dtype=float) + np.asarray(C, dtype=float))     # NaN bleibt NaN


def _factor_fit(name, a, b, c, d, mirrored=False):
    """
    Näherung F = 1/(1 + a·C*^(e·b)·NTU^b)^c mit den Konstanten einer Stromführung; e = d, wenn der Strom, für
    den die Konstanten gelten, C_dot_min führt, sonst (mirrored) e = 1 - d.
    """
    exponent = ((1 - d) if mirrored else d) * b

    def function(NTU, C):
        _factor_arguments(name, NTU, C)
        NTU, C = np.asarray(NTU, dtype=float), np.asarray(C, dtype=float)
        return (1 + a * C ** exponent * NTU ** b) ** -c
    return function


def _factor_npass(NTU, C, n):
    _factor_arguments("crossflow_npass", NTU, C)
    n = np.asarray(n, dtype=float)
    if np.any(n < 1) or np.any(n != np.round(n)):
        raise ValueError(f"CorrectionFactor(crossflow_npass): n = {_shown(n)} - die Zahl der Durchgänge ist "
                         f"eine ganze Zahl ab 1")
    x = np.asarray(NTU, dtype=float) * np.sqrt(C) / n
    small = x < 1e-4                                        # 3·sinh(x)/[x·(1 + 2·cosh(x))] -> 1 - x²/6
    xs = np.where(small, 1.0, x)
    return np.where(small, 1 - x * x / 6, 3 * np.tanh(xs) / (2 + 1 / np.cosh(xs)) / xs)


def _factor_effectiveness(eps, NTU, C):
    """Exakt für jede Stromführung: F = NTU des Gegenstroms mit derselben Effektivität / NTU."""
    _factor_arguments("effectiveness", NTU, C)
    eps, NTU, C = (np.asarray(v, dtype=float) for v in (eps, NTU, C))
    if np.any(eps < 0) or np.any(eps >= 1):
        raise ValueError(f"CorrectionFactor(effectiveness): eps = {_shown(eps)} - gebraucht wird "
                         f"0 <= eps < 1 (sonst gibt es keinen Gegenstrom mit dieser Effektivität)")
    equal = np.abs(1 - C) < 1e-12
    rest = np.where(equal, 1.0, 1 - C)
    counter = np.where(equal, eps / (1 - eps), np.log1p(eps * rest / (1 - eps)) / rest)
    zero = NTU < 1e-300
    return np.where(zero, 1.0, counter / np.where(zero, 1.0, NTU))


def _fit_text(a, b, c, d, mirrored=False):
    exponent = "(1 - d)·b" if mirrored else "d·b"
    return (f"F = 1 / [1 + a·C*^({exponent})·NTU^b]^c\n"
            f"a = {a:g},  b = {b:.2f},  c = {c:.3f},  d = {d:.3f}")


def _add_factor(key, title, group, sketch, arguments, function, formula, validity, source, remark="", **more):
    """remark: das Besondere der Anordnung - es steht vor der für alle gleichen Erläuterung von ΔT_log."""
    _add(CORRECTION_FACTOR, key, title, group, sketch, arguments, function, 'F', formula, validity, source,
         length=_HX_DEFINITIONS, remark=(remark.strip() + " " if remark.strip() else "") + _F_USE, **more)


def _add_fit(key, title, group, sketch, constants, mirrored=False, extra=""):
    _add_factor(key, title, group, sketch, (_NTU, _C), _factor_fit(key, *constants, mirrored=mirrored),
                _fit_text(*constants, mirrored=mirrored), "", _VDI, extra + _F_ACCURACY)


_add_factor('counterflow', 'Counterflow', _BASIC, 'hx_counterflow', (_NTU, _C), _factor_counterflow,
            "F = 1", "", "by definition of F",
            " Also F = 1 when one stream changes phase (C* = 0), for every flow arrangement.")
_add_fit('parallelflow', 'Parallel flow', _BASIC, 'hx_parallelflow', (0.671, 2.11, 0.534, 0.500))
_add_fit('shell_tube', 'Shell and tube, one shell pass, two tube passes', _SHELL, 'hx_shell_tube',
         (0.317, 2.09, 0.543, 0.500))
_add_fit('shell_tube_4', 'Shell and tube, one shell pass, four tube passes', _SHELL, 'hx_shell_tube_4',
         (0.274, 2.08, 0.624, 0.508),
         extra=" With d = 0.508 it hardly matters whether C_dot_min flows on the shell side or in the tubes: "
               "both cases agree within 0.6 % (C* ≥ 0.5, F ≥ 0.75) and fit the exact solution equally well.")
_add_fit('crossflow_unmixed', 'Cross flow, both streams unmixed', _CROSS, 'hx_crossflow_unmixed',
         (0.433, 1.60, 0.267, 0.500))

_add_factor('crossflow_npass', 'Cross-counterflow, n tube rows, n passes', _CROSS, 'hx_rows_npass',
            (_NTU, _C, Argument('n', NUMBER, 'number of passes (one tube row each)', '4')), _factor_npass,
            "F = 3·sinh(x) / {x·[1 + 2·cosh(x)]}\nx = NTU·√C* / n", "n ≥ 4", _VDI,
            " One tube row per pass, opposite directions in successive rows; symmetric in the two streams. "
            "Approximation: for F ≥ 0.75 within 1.5 % if C* = 1 and within 4.5 % if C* ≥ 0.5 (checked "
            "numerically), less accurate for more unequal capacity rates. "
            "Exact: CorrectionFactor(effectiveness, ...).",
            limits=(Limit('n', lambda NTU, C, n: n, 4, None),))

# Rohrreihen: die Konstanten gelten für NTU und C der Rohrseite. Im Fenster je Lage von C_dot_min eine Gruppe.
_ROWS = (('crossflow_2rows', 'Cross flow, two tube rows, one pass', 'hx_rows_2',
          (0.158, 1.53, 0.705, 0.617), ""),
         ('crossflow_3rows', 'Cross flow, three tube rows, one pass', 'hx_rows_3',
          (0.150, 1.38, 0.722, 0.596), ""),
         ('crossflow_2rows_2pass', 'Cross-counterflow, two tube rows, two passes', 'hx_rows_2pass',
          (0.0737, 1.97, 0.553, 0.640), " The tube stream flows in opposite directions in the two rows."),
         ('crossflow_3rows_3pass', 'Cross-counterflow, three tube rows, three passes', 'hx_rows_3pass',
          (0.0332, 2.01, 0.540, 0.640), " The tube stream flows in opposite directions in successive rows."))
for _key, _title, _sketch, _constants, _extra in _ROWS:
    _add_fit(_key + '_cmin_tubes', _title + ', C_dot_min in the tubes', _F_ROWS_IN, _sketch + '_cmin_tubes',
             _constants, extra=_extra + _F_AS_FITTED.format(first="tube-side stream"))
for _key, _title, _sketch, _constants, _extra in _ROWS:
    _add_fit(_key + '_cmin_outside', _title + ', C_dot_min outside the tubes', _F_ROWS_OUT,
             _sketch + '_cmin_outside', _constants, mirrored=True,
             extra=_extra + _F_MIRRORED.format(first="tube-side stream", second="outside the tubes"))

# Platten: die Konstanten gelten für NTU und C des Stroms mit einem Durchgang; im Namen stehen die Durchgänge
# des Stroms mit C_dot_min zuerst (plate_1_2: C_dot_min ein Durchgang, plate_2_1: C_dot_min zwei Durchgänge)
_PLATES = ((2, (0.272, 1.86, 0.529, 0.322), "one pass in counterflow, one in parallel flow"),
           (3, (0.211, 1.85, 0.582, 0.292), "two passes in counterflow, one in parallel flow"),
           (4, (0.244, 1.90, 0.577, 0.323), "two passes in counterflow, two in parallel flow"))
for _passes, _constants, _split in _PLATES:
    _add_fit(f'plate_1_{_passes}', f'Plate heat exchanger, C_dot_min in 1 pass, C_dot_max in {_passes} passes',
             _F_PLATE_1, f'hx_plate_1_{_passes}', _constants,
             extra=f" The stream with {_passes} passes: {_split}."
                   + _F_AS_FITTED.format(first="stream with one pass"))
for _passes, _constants, _split in _PLATES:
    _add_fit(f'plate_{_passes}_1', f'Plate heat exchanger, C_dot_min in {_passes} passes, C_dot_max in 1 pass',
             _F_PLATE_N, f'hx_plate_{_passes}_1', _constants, mirrored=True,
             extra=f" The stream with {_passes} passes: {_split}."
                   + _F_MIRRORED.format(first="stream with one pass",
                                        second=f"in the stream with {_passes} passes"))

_add_factor('effectiveness', 'Any arrangement: F from the effectiveness (exact)', _F_GENERAL, 'hx_lmtd',
            (Argument('eps', NUMBER, 'effectiveness ε of the arrangement at this NTU and C*', 'eps'), _NTU, _C),
            _factor_effectiveness,
            "F = NTU_cf / NTU\nNTU_cf = ln[(1 - ε·C*)/(1 - ε)] / (1 - C*)\nNTU_cf = ε/(1 - ε)   for C* = 1", "",
            "definition of F (NTU of the counterflow exchanger with the same ε)",
            " Exact for every arrangement, e.g. with eps = Effectiveness(crossflow_unmixed_exact, "
            "NTU=NTU, C=C_star).")

# =====================================================================================================
# Selbsttest
# =====================================================================================================

def _self_test() -> int:
    """Stichproben: Grenzfälle, Stetigkeit, Summen- und Gegenseitigkeitsregel, Vektoren, Meldungen."""
    failures = []

    def check(name, value, expected, tolerance=1e-9):
        if not np.all(np.abs(np.asarray(value) - expected) <= tolerance * max(1.0, abs(expected))):
            failures.append(f"{name}: {value} statt {expected}")

    # Nußelt: Grenzwerte und Stetigkeit der Rohrströmung
    check("Rohr, laminar, sehr lang -> 3.66", Nusselt('pipe_developed', Re=100, Pr=0.7, d=0.01, L=1e9), 3.66, 2e-3)
    check("Rohr q, laminar, sehr lang -> 4.364", Nusselt('pipe_developed_q', Re=100, Pr=0.7, d=0.01, L=1e9),
          4.364, 2e-3)
    for key in ('pipe', 'pipe_q'):
        for boundary in (RE_LAMINAR, RE_TURBULENT):
            below = Nusselt(key, Re=boundary * (1 - 1e-9), Pr=5.0, d=0.02, L=2.0)
            above = Nusselt(key, Re=boundary * (1 + 1e-9), Pr=5.0, d=0.02, L=2.0)
            check(f"{key}: stetig bei Re = {boundary:g}", below, above, 1e-6)
    xi = (1.8 * 5 - 1.5) ** -2
    check("Rohr turbulent Re=1e5, Pr=0.7", Nusselt('pipe', Re=1e5, Pr=0.7, d=1.0, L=1e12),
          xi / 8 * 1e5 * 0.7 / (1 + 12.7 * (xi / 8) ** 0.5 * (0.7 ** (2 / 3) - 1)), 1e-6)
    check("Platte laminar", Nusselt('plate_laminar', Re=4e4, Pr=1.0), 0.664 * 200.0)
    check("Vorschaltstrecke L_0 = L", Nusselt('plate_unheated_start', Re=4e4, Pr=1.0, L_0=2.0, L=2.0), 132.8)
    check("Mischkonvektion", Nusselt('mixed_aiding', Nu_forced=3.0, Nu_free=4.0), 91.0 ** (1 / 3))
    check("Hollands, waagrecht, Ra < 1708", Nusselt('layer_inclined_hollands', Ra=1000.0, beta=0.0), 1.0)
    check("geneigte Wand bei gamma = 0 = senkrechte Wand", Nusselt('free_inclined_down', Ra=1e8, Pr=0.7, gamma=0),
          Nusselt('free_vertical_plate', Ra=1e8, Pr=0.7))

    # Sichtfaktoren: Summenregel im Würfel, Grenzfälle, Gegenseitigkeit
    check("Würfel: 1 gegenüber + 4 angrenzend = 1",
          ViewFactor('rectangles_parallel', x=1, y=1, L=1) + 4 * ViewFactor('rectangles_perpendicular', x=1, y=1, z=1),
          1.0, 1e-12)
    check("gleich breite Platten", ViewFactor('plates_parallel_symmetric', B_1=2, B_2=2, H=1),
          ViewFactor('plates_parallel', B=2, H=1))
    check("rechter Winkel, gleiche Breite", ViewFactor('plates_inclined', alpha=90),
          ViewFactor('plates_perpendicular', B=1, H=1))
    check("gleichseitiges Dreieck", ViewFactor('triangle', w_1=1, w_2=1, w_3=1), 0.5)
    check("Scheiben: Gegenseitigkeit", ViewFactor('disks_coaxial', R_1=0.8, R_2=0.5, L=0.6) * 0.8 ** 2,
          ViewFactor('disks_coaxial', R_1=0.5, R_2=0.8, L=0.6) * 0.5 ** 2)
    check("Kugel vor unendlicher Ebene", ViewFactor('sphere_disk', R=1e9, L=1.0), 0.5, 1e-8)
    check("Element unter unendlicher Viertelebene", ViewFactor('element_rectangle_parallel', a=1e9, b=1e9, c=1), 0.25,
          1e-8)
    check("dichte Zylinderreihe", ViewFactor('plate_cylinder_row', D=1, L=1), 1.0)

    # ε-NTU: Grenzfälle
    for key in ('counterflow', 'parallelflow', 'crossflow_unmixed', 'crossflow_unmixed_exact',
                'crossflow_cmax_mixed', 'crossflow_cmin_mixed', 'crossflow_mixed', 'crossflow_2pass',
                'crossflow_3pass', 'shell_tube'):
        check(f"{key}: C = 0", Effectiveness(key, NTU=1.7, C=0.0), 1 - np.exp(-1.7), 1e-12)
        check(f"{key}: NTU = 0", Effectiveness(key, NTU=0.0, C=0.6), 0.0)
        check(f"{key}: C -> 0 stetig", Effectiveness(key, NTU=1.7, C=1e-10), 1 - np.exp(-1.7), 1e-8)
    check("Kreuzstrom exakt, NTU = 3, C = 1", Effectiveness('crossflow_unmixed_exact', NTU=3.0, C=1.0),
          0.68129110805, 1e-9)
    check("Gegenstrom C = 1", Effectiveness('counterflow', NTU=3.0, C=1.0), 0.75)
    check("Gegenstrom C -> 1 stetig", Effectiveness('counterflow', NTU=3.0, C=1 - 1e-7), 0.75, 1e-6)
    check("ein Mantelgang als n = 1", Effectiveness('shell_tube_n', NTU=2.0, C=0.7, n=1),
          Effectiveness('shell_tube', NTU=2.0, C=0.7))
    check("Mantelgänge C -> 1 stetig", Effectiveness('shell_tube_n', NTU=2.0, C=1 - 1e-7, n=3),
          Effectiveness('shell_tube_n', NTU=2.0, C=1.0, n=3), 1e-6)

    # Korrekturfaktor: Grenzfälle; unsymmetrische Stromführungen nach der Lage von C_dot_min
    for entry in entries(CORRECTION_FACTOR):
        if len(entry.arguments) == 2:
            check(f"F {entry.key}: NTU = 0", CorrectionFactor(entry.key, NTU=0.0, C=0.6), 1.0)
            check(f"F {entry.key}: C = 0", CorrectionFactor(entry.key, NTU=2.0, C=0.0), 1.0)
    for direct, mirrored in (('crossflow_2rows_cmin_tubes', 'crossflow_2rows_cmin_outside'),
                             ('crossflow_3rows_3pass_cmin_tubes', 'crossflow_3rows_3pass_cmin_outside'),
                             ('plate_1_3', 'plate_3_1')):
        check(f"F {direct} / {mirrored}: gleich bei C = 1", CorrectionFactor(direct, NTU=1.5, C=1.0),
              CorrectionFactor(mirrored, NTU=1.5, C=1.0), 1e-14)
        if abs(CorrectionFactor(direct, NTU=1.5, C=0.5) - CorrectionFactor(mirrored, NTU=1.5, C=0.5)) < 1e-3:
            failures.append(f"F {direct} / {mirrored}: kein Unterschied bei C = 0.5")
    check("F 2 Reihen, 2 Durchgänge, C_dot_min außen: Exponent (1 - d)·b",
          CorrectionFactor('crossflow_2rows_2pass_cmin_outside', NTU=2.0, C=0.5),
          (1 + 0.0737 * 0.5 ** (0.36 * 1.97) * 2.0 ** 1.97) ** -0.553, 1e-13)
    check("F aus ε: Gegenstrom", CorrectionFactor('effectiveness', eps=Effectiveness('counterflow', NTU=2.0, C=0.7),
                                                 NTU=2.0, C=0.7), 1.0, 1e-12)

    # Vektoren, Schreibweise, Meldungen, Hinweise
    values = np.asarray(Nusselt('PLATE', re=np.array([1e4, 1e5, np.nan]), pr=0.7))
    if not (values.shape == (3,) and np.isnan(values[2]) and values[0] < values[1]):
        failures.append(f"Vektor: {values}")
    for bad, text in (((NUSSELT, 'plate', {'Re': 1e5}), 'fehlt'),
                      ((NUSSELT, 'plate', {'Re': 1e5, 'Pr': 0.7, 'x': 1}), 'unbekanntes Argument'),
                      ((NUSSELT, 'platte', {'Re': 1e5, 'Pr': 0.7}), 'unbekannte Anordnung'),
                      ((NUSSELT, 'plate', {'Re': -1.0, 'Pr': 0.7}), 'positiv'),
                      ((NUSSELT, 'cylinder_inclined', {'Re': 1e4, 'Pr': 0.7, 'phi': 10}), 'Tabelle'),
                      ((VIEW_FACTOR, 'plates_parallel', {'B': 0.0, 'H': 1.0}), 'Länge'),
                      ((VIEW_FACTOR, 'triangle', {'w_1': 5, 'w_2': 1, 'w_3': 1}), 'Dreieck'),
                      ((EFFECTIVENESS, 'counterflow', {'NTU': 1.0, 'C': 1.5}), 'zwischen 0 und 1'),
                      ((CORRECTION_FACTOR, 'crossflow_unmixed', {'NTU': 1.0, 'C': 1.5}), 'zwischen 0 und 1'),
                      ((CORRECTION_FACTOR, 'effectiveness', {'eps': 1.0, 'NTU': 1.0, 'C': 0.5}), '0 <= eps < 1')):
        try:
            _evaluate(bad[0], bad[1], bad[2])
            failures.append(f"keine Meldung: {bad}")
        except ValueError as error:
            if text not in str(error):
                failures.append(f"Meldung {bad}: {error}")
    if range_notes('Nusselt', 'plate', Re=5e7, Pr=0.7) != ['Re = 5e+07 (gültig: 10 ... 1e+07)']:
        failures.append(f"Hinweis: {range_notes('Nusselt', 'plate', Re=5e7, Pr=0.7)}")
    if range_notes('Nusselt', 'pipe', Re=5e4, Pr=0.7, d=0.02, L=2.0):
        failures.append("Hinweis im Gültigkeitsbereich")

    # Katalog: Skizzen vorhanden, eingefügter Text
    try:
        import sketches
        for entry in CATALOG.values():
            if entry.sketch not in sketches.SKETCHES:
                failures.append(f"Skizze fehlt: {entry.sketch}")
    except ImportError:
        pass
    if insert_text(find('nusselt', 'plate')).splitlines()[1] != "Nu_L = Nusselt(plate, Re=Re_L, Pr=Pr)":
        failures.append(insert_text(find('nusselt', 'plate')))
    if insert_text(find('effectiveness', 'counterflow')).splitlines() != [
            "{Counterflow; NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max}",
            "eps = Effectiveness(counterflow, NTU=NTU, C=C_star)"]:
        failures.append(insert_text(find('effectiveness', 'counterflow')))
    for family in (EFFECTIVENESS, CORRECTION_FACTOR):           # dieselben Definitionen und Argumente
        for entry in entries(family):
            if entry.length != _HX_DEFINITIONS or _NTU not in entry.arguments:
                failures.append(f"Definitionen: {family}({entry.key})")

    for line in failures:
        print("FEHLER:", line)
    counts = ", ".join(f"{len(entries(family))} {family}" for family in FAMILIES)
    print(f"heat_transfer.py: {'OK' if not failures else f'{len(failures)} Fehler'} ({counts})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
