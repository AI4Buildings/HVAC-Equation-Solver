"""
Gleichungsparser des HVAC Equation Solvers

Unterstützte Syntax:
- Gleichungen: x + y = 10
- Zuweisungen: T1 = 300
- Vektoren: T = 0:10:100 (start:step:end) oder T = 0:100 (start:end, step=1)
- Operatoren: +, -, *, /, ^ (Potenz)
- Funktionen: sin, cos, tan, exp, ln, log10, sqrt, abs, max, min, IF(a, b, x, y, z)
- Thermodynamik: enthalpy(water, T=373.15, p=1e5), density(R134a, T=25 °C, x=1) (SI bzw. mit Einheit)
- Kommentare: "..." oder {...}
"""

import ast
import keyword
import re
from dataclasses import dataclass, field
import numpy as np
from typing import Any, List, Set, Tuple, Dict, Union, Optional

# Einheiten-Modul (optional, falls nicht vorhanden wird ohne Einheiten gearbeitet)
try:
    from units import (parse_value_with_unit, UnitValue, unit_value_strict, UnknownUnitError,
                       check_unit_dimension, unit_affine, unit_number, unit_quantity, ureg, normalize_unit,
                       unit_not_allowed)
    UNITS_AVAILABLE = True
except ImportError:
    UNITS_AVAILABLE = False
    UnitValue = None

    class UnknownUnitError(Exception):
        """Platzhalter, wenn das Einheiten-Modul fehlt."""


from physical_constants import CONSTANTS, MARKER as CONSTANT_MARKER, PREFIX as CONSTANT_PREFIX, names_text

# Mathematische Funktionen die unterstützt werden
MATH_FUNCTIONS = {
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan',
    'sinh', 'cosh', 'tanh',
    'exp', 'ln', 'lg', 'log10', 'sqrt', 'abs', 'sign', 'ceil', 'floor', 'round',
    'pi', 'max', 'min', 'IF', 'value', 'quantity'
}

# Zahlenwertgleichungen: value(x, Einheit) = Zahlenwert von x in der Einheit,
# quantity(z, Einheit) = Größe aus dem Zahlenwert z (units.unit_number/unit_quantity)
UNIT_VALUE_FUNCTIONS = {'value', 'quantity'}

# Thermodynamik-Funktionen (CoolProp; mit Präfix IG: die NASA-Datenbank, ideal_gas.py)
THERMO_FUNCTIONS = {
    'enthalpy', 'entropy', 'density', 'volume', 'intenergy',
    'quality', 'temperature', 'pressure',
    'viscosity', 'conductivity', 'prandtl',
    'cp', 'cv', 'soundspeed', 'gibbs', 'molarmass'
}

# Strahlungs-Funktionen (Schwarzkörper)
RADIATION_FUNCTIONS = {
    'eb', 'blackbody', 'blackbody_cumulative', 'wien', 'stefan_boltzmann'
}

# Humid Air Functions
HUMID_AIR_FUNCTIONS = {
    'humidair'
}

# Wärmeübertragung (heat_transfer.py): Nusselt, ViewFactor, Effectiveness, CorrectionFactor - wie HumidAir
# mit einem Namen als erstem Argument (der Anordnung) und Schlüsselwörtern
HEAT_TRANSFER_FUNCTIONS = {
    'nusselt', 'viewfactor', 'effectiveness', 'correctionfactor'
}

# Chemisches Gleichgewicht: die Anweisung EQUILIBRIUM erzeugt je Austrittsstoff einen Aufruf
# equilibrium(Stoff, Eintrittsstoffe, Austrittsstoffe, T, p, Mengen...) (equilibrium.py)
EQUILIBRIUM_FUNCTIONS = {'equilibrium'}

# Mapping der Gleichungssyntax zu Python
FUNCTION_MAP = {
    'ln': 'log',      # ln -> numpy.log
    '^': '**',        # Potenz
}

# Regex für Vektor-Syntax: start:step:end oder start:end
VECTOR_PATTERN_3 = re.compile(r'^([+-]?\d+\.?\d*):([+-]?\d+\.?\d*):([+-]?\d+\.?\d*)$')  # start:step:end
VECTOR_PATTERN_2 = re.compile(r'^([+-]?\d+\.?\d*):([+-]?\d+\.?\d*)$')  # start:end (step=1)

# Python-Schlüsselwörter, die als Variablennamen vorkommen können (z.B. lambda
# für die Wärmeleitfähigkeit λ). eval() kann sie nicht als Namen verwenden,
# daher werden sie intern umbenannt: lambda -> _kw_lambda. Für die Anzeige
# macht display_name()/unmangle() das rückgängig.
# and/or/not bleiben Operatoren, True/False/None Konstanten.
KEYWORD_PREFIX = '_kw_'
_MANGLED_KEYWORDS = sorted(set(keyword.kwlist) - {'True', 'False', 'None', 'and', 'or', 'not'})
_KEYWORD_PATTERN = re.compile(r'\b(' + '|'.join(_MANGLED_KEYWORDS) + r')\b')
_MANGLED_PATTERN = re.compile(r'\b' + KEYWORD_PREFIX + r'(' + '|'.join(_MANGLED_KEYWORDS) + r')\b')


# Größen mit Index (x[3], V_dot[12]): jedes Element ist eine eigene, gewöhnliche Größe - kein Feld als
# Objekt. Intern ein gültiger Bezeichner (_ix_3_x), für die Anzeige wieder x[3] (unmangle). Ein Index,
# der keine ganze Zahl ist (Laufvariable, Vorgabe, Rechnung), wird vorher aufgelöst (expand_fields).
INDEX_PREFIX = '_ix_'
_INDEXED_NAME = re.compile(r'(?<![\w.])([A-Za-z_]\w*)\[\s*(\d+)\s*\]')
_MANGLED_INDEX = re.compile(r'\b' + INDEX_PREFIX + r'(\d+)_([A-Za-z_]\w*)')


def indexed_name(name: str) -> Optional[Tuple[str, int]]:
    """(Name ohne Index, Index) einer Größe mit Index in interner Schreibweise: _ix_3_x -> ('x', 3); sonst None."""
    match = _MANGLED_INDEX.fullmatch(name)
    return (match.group(2), int(match.group(1))) if match else None


def mangle_indexed(text: str) -> str:
    """x[3] -> _ix_3_x (nur ganze Zahlen als Index; alles andere bleibt und wird als Fehler gemeldet)."""
    return _INDEXED_NAME.sub(lambda m: f"{INDEX_PREFIX}{int(m.group(2))}_{m.group(1)}", text) if '[' in text else text


# IF( in jeder Schreibweise (if, If, IF) ist die Fallunterscheidung - ein Name
# direkt vor '(' kann keine Variable sein
_IF_CALL_PATTERN = re.compile(r'\bif(?=\s*\()', re.IGNORECASE)


# Funktionsnamen als Größen (cp = cp(air, T=T_1, p=p_1), danach cp_2 = cp(...)): steht der Name
# NICHT vor einer Klammer, ist er eine Größe und wird wie ein Schlüsselwort intern umbenannt
# (cp -> _kw_cp). Sonst verdrängte der Wert der Größe die Funktion im Auswertungskontext - der
# nächste Aufruf meldete "'float' object is not callable", je nach Reihenfolge der Zeilen.
_function_name_patterns: List[Any] = []


def _function_patterns():
    """(Muster für Funktionsnamen als Größe, Muster zum Zurückbenennen) - nach dem Laden des Moduls."""
    if not _function_name_patterns:
        names = sorted(CALLABLE_NAMES | {'ln', 'lg'}, key=len, reverse=True)
        alternatives = '|'.join(re.escape(name) for name in names)
        _function_name_patterns.append(re.compile(r'(?<![\w.:])(' + alternatives + r')(?![\w(]|\s*\()'))
        _function_name_patterns.append(
            re.compile(r'\b' + KEYWORD_PREFIX + r'(' + '|'.join(_MANGLED_KEYWORDS) + '|' + alternatives + r')\b'))
        # erstes Argument eines Stoffwert-/HumidAir-Aufrufs: Stoff- bzw. Eigenschaftsname, keine
        # Größe (HumidAir(cp, T=...) - cp ist dort die gesuchte Eigenschaft)
        special = '|'.join(sorted(THERMO_FUNCTIONS | HUMID_AIR_FUNCTIONS | HEAT_TRANSFER_FUNCTIONS,
                                  key=len, reverse=True))
        _function_name_patterns.append(
            re.compile(r'\b((?:' + special + r')\s*\(\s*)' + KEYWORD_PREFIX + r'(?=\w)', re.IGNORECASE))
    return _function_name_patterns


def mangle_keywords(text: str) -> str:
    """
    Benennt Python-Schlüsselwörter als Bezeichner um (lambda -> _kw_lambda), ebenso
    Funktionsnamen, die als Größe stehen (nicht vor einer Klammer: cp -> _kw_cp). Text in
    Hochkommas (Stoffnamen und Einheiten erzeugter Gleichungen) bleibt unverändert.
    """
    as_quantity, _, first_argument = _function_patterns()
    parts = text.split("'")
    for index in range(0, len(parts), 2):
        # Größen mit Index zuerst (lambda[2] -> _ix_2_lambda: ein Name, kein Schlüsselwort mehr), dann
        # die Konstanten des Programms (sigma# -> _cn_sigma): e# und c# sind keine Größen e, c
        part = _CONSTANT_PATTERN.sub(
            lambda m: CONSTANT_PREFIX + m.group(1) if m.group(1) in CONSTANTS else m.group(0),
            mangle_indexed(parts[index]))
        part = _IF_CALL_PATTERN.sub('IF', part)
        part = _KEYWORD_PATTERN.sub(lambda m: KEYWORD_PREFIX + m.group(1), part)
        part = as_quantity.sub(lambda m: KEYWORD_PREFIX + m.group(1), part)
        parts[index] = first_argument.sub(lambda m: m.group(1), part)
    return "'".join(parts)


def unmangle(text: str) -> str:
    """Macht mangle_keywords() rückgängig (für Anzeige von Namen und Gleichungen)."""
    text = _function_patterns()[1].sub(lambda m: m.group(1), text)
    text = _MANGLED_CONSTANT.sub(
        lambda m: m.group(1) + CONSTANT_MARKER if m.group(1) in CONSTANTS else m.group(0), text)
    return _MANGLED_INDEX.sub(lambda m: f"{m.group(2)}[{m.group(1)}]", text) if INDEX_PREFIX in text else text


# Konstanten des Programms (physical_constants): im Blatt name# (sigma#, g#, R#) - ein eigener
# Namensraum, damit Größen des Blatts (sigma, g, R) frei bleiben und eine Konstante nicht
# überschreiben. Intern _cn_name (ein gültiger Bezeichner; '#' wäre für Python ein Kommentar)
_CONSTANT_PATTERN = re.compile(r'(?<![\w.])([A-Za-z_][A-Za-z0-9_]*)' + re.escape(CONSTANT_MARKER))
_MANGLED_CONSTANT = re.compile(r'\b' + CONSTANT_PREFIX + r'([A-Za-z0-9_]+?)\b')


def is_constant_name(name: str) -> bool:
    """Interner Name einer Konstante des Programms (_cn_sigma)?"""
    return name.startswith(CONSTANT_PREFIX) and name[len(CONSTANT_PREFIX):] in CONSTANTS


def _reject_constant_assignment(name: str) -> None:
    """sigma# = 5: eine Konstante des Programms lässt sich nicht belegen."""
    if is_constant_name(name):
        constant = CONSTANTS[name[len(CONSTANT_PREFIX):]]
        raise EquationSyntaxError(
            f"{constant.name}{CONSTANT_MARKER} ist eine Konstante des Programms ({constant.value:.10g} "
            f"{constant.unit}) und kann nicht belegt werden - für einen eigenen Wert einen eigenen "
            f"Namen verwenden ({constant.name} = ...)")


def commercial_round(x):
    """
    round(x): kaufmännisch gerundet - bei genau 0.5 vom Nullpunkt weg (2.5 -> 3, -2.5 -> -3), wie
    in der Schule und in Tabellenkalkulationen. Früher numpy.round (zur geraden Zahl: 2.5 -> 2,
    0.5 -> 0). Elementweise für Arrays; ohne Addition von 0.5 (0.49999999999999994 + 0.5 = 1).
    """
    magnitude = np.abs(x)
    whole = np.floor(magnitude)
    return np.sign(x) * (whole + (magnitude - whole >= 0.5)) + 0.0


# Anzeige der aus EQUILIBRIUM erzeugten Gleichungen: interne Form -> "EQUILIBRIUM (Zeile n): IG:B = var"
# (zuletzt eingelesene Blätter; die interne Form bleibt die Gleichung für Einheiten, Prüfungen, ...)
_EQUILIBRIUM_LABELS: Dict[str, str] = {}


def readable(text: str) -> str:
    """
    Text für die Anzeige (Meldungen, Residuen, Warnungen): Schlüsselwörter zurück (_kw_lambda ->
    lambda), aus EQUILIBRIUM erzeugte Gleichungen als Anweisung mit Zeile statt der internen Form
    var = equilibrium('IG:B', 'IG:A|...', 'IG:B|...', T, p, ...).
    """
    if text and 'equilibrium(' in text:
        for internal in sorted(_EQUILIBRIUM_LABELS, key=len, reverse=True):
            if internal in text:
                text = text.replace(internal, _EQUILIBRIUM_LABELS[internal])
        # aufeinanderfolgende Gleichungen derselben Anweisung zusammenfassen:
        # 'EQUILIBRIUM (Zeile 6): IG:N2 = a', 'EQUILIBRIUM (Zeile 6): IG:O2 = b' -> '...: IG:N2 = a, IG:O2 = b'
        pattern = re.compile(r"'(EQUILIBRIUM \(Zeile \d+\)): ([^']*)'(?:, |; )'\1: ")
        while pattern.search(text):
            text = pattern.sub(lambda m: f"'{m.group(1)}: {m.group(2)}, ", text)
    return unmangle(text)


def display_name(name: str) -> str:
    """Anzeigename einer Variable (_kw_lambda -> lambda)."""
    return unmangle(name)


def if_function(a, b, x, y, z):
    """
    Fallunterscheidung: IF(a, b, x, y, z) ist x für a < b, y für
    a = b und z für a > b. Alle Argumente sind beim Aufruf bereits ausgewertet.
    Elementweise für Arrays (vektorisierte Parameterstudien).
    Ist a oder b ungültig (NaN, komplex), ist auch das Ergebnis ungültig -
    sonst würde stillschweigend der Zweig z gewählt.
    """
    def real(v):
        if np.iscomplexobj(v):
            return np.where(np.imag(v) == 0, np.real(v), np.nan)
        return v

    a, b = real(a), real(b)
    if np.ndim(a) == 0 and np.ndim(b) == 0:
        if np.isnan(a) or np.isnan(b):
            return float('nan')
        return x if a < b else (y if a == b else z)
    result = np.where(np.less(a, b), x, np.where(np.equal(a, b), y, z))
    return np.where(np.isnan(a) | np.isnan(b), np.nan, result)


def sign_function(x):
    """
    Vorzeichen: sign(x) ist -1 für x < 0, 0 für x = 0 und 1 für x > 0 - eine Zahl ohne Einheit,
    welche Einheit x auch hat. Elementweise für Arrays; NaN bleibt NaN, ein komplexer Wert
    (ungültiger Zwischenwert) ergibt NaN.
    """
    if np.iscomplexobj(x):
        x = np.where(np.imag(x) == 0, np.real(x), np.nan)
    result = np.sign(x)
    return float(result) if np.ndim(result) == 0 else result


class EquationSyntaxError(Exception):
    """Gleichung ist syntaktisch nicht auswertbar (z.B. fehlendes '*')."""


def parse_vector(value_str: str) -> Union[np.ndarray, None]:
    """
    Parst einen Vektor-String im MATLAB-Stil.

    Syntax:
        start:step:end  -> numpy array von start bis end mit Schrittweite step
        start:end       -> numpy array von start bis end mit Schrittweite 1

    Returns:
        numpy array oder None wenn kein Vektor-Format
    """
    value_str = value_str.strip()

    # Werteliste [v1 v2 ...] (Messdaten, per Zwischenablage eingefügt)
    if value_str.startswith('[') and value_str.endswith(']'):
        return _parse_value_list(value_str[1:-1])

    # Prüfe auf start:step:end Format
    match3 = VECTOR_PATTERN_3.match(value_str)
    if match3:
        start = float(match3.group(1))
        step = float(match3.group(2))
        end = float(match3.group(3))
        if step == 0:
            raise VectorSyntaxError(f"'{value_str}': Schrittweite 0 - start:Schritt:ende mit einer "
                                    f"Schrittweite ungleich 0")
        vector = _build_vector(start, step, end)
        if vector is None:
            # nicht still als Gleichung weiterlesen (MATLAB: leerer Vektor)
            raise VectorSyntaxError(
                f"'{value_str}': mit der Schrittweite {match3.group(2)} wird der Endwert vom Startwert "
                f"aus nicht erreicht - Vorzeichen der Schrittweite prüfen, z.B. "
                f"{match3.group(1)}:{_negated(match3.group(2))}:{match3.group(3)}")
        return vector

    # Prüfe auf start:end Format (step=1)
    match2 = VECTOR_PATTERN_2.match(value_str)
    if match2:
        start = float(match2.group(1))
        end = float(match2.group(2))
        if end < start:
            # nicht still Schrittweite -1 annehmen (MATLAB: leerer Vektor)
            raise VectorSyntaxError(f"'{value_str}': Endwert kleiner als Startwert - Schrittweite "
                                    f"angeben, z.B. {match2.group(1)}:-1:{match2.group(2)}")
        return _build_vector(start, 1.0, end)

    return None


class VectorSyntaxError(EquationSyntaxError):
    """Parameterstudie a:b:c bzw. Werteliste [ ... ] ist fehlerhaft (Schrittweite, Dezimalkomma,
    keine Zahl) - ein Einlesefehler wie jeder andere, die Zeilennummer ergänzt parse_equations."""


def _negated(number: str) -> str:
    """Zahl als Text mit umgekehrtem Vorzeichen ('1' -> '-1', '-0.5' -> '0.5')."""
    return number[1:] if number.startswith('-') else '-' + number.lstrip('+')


# Zahl in Dezimalschreibweise - float() läse auch 'inf', 'nan', 'infinity' als Zahl, das sind in
# der Gleichungssprache gewöhnliche Namen (y = inf mit einer Größe inf)
_DECIMAL_NUMBER = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')

_NUMBER_RANGE = "Zahl außerhalb des darstellbaren Bereichs (Betrag über 1.8e308)"


def _parse_value_list(inner: str) -> np.ndarray:
    """
    Werteliste wie "1.5 2.0 2.5" oder "1.5; 2.0; 2.5" oder "1.5, 2.0" (auch mit
    Zeilenumbrüchen/Tabulatoren, wie aus Excel/CSV kopiert). Dezimalzeichen ist
    der Punkt; ein Dezimalkomma ("1,5 2,0") wird erkannt und gemeldet.
    """
    tokens = inner.split()
    if len(tokens) > 1 and any(re.fullmatch(r'-?\d+,\d+', t) for t in tokens):
        raise VectorSyntaxError("Dezimalkomma in der Werteliste? Dezimalzahlen mit Punkt schreiben "
                                "(1.5 statt 1,5); Werte durch Leerzeichen, ';' oder ',' trennen")
    values = []
    for token in re.split(r'[\s,;]+', inner.strip()):
        if not token:
            continue
        try:
            values.append(float(token))
        except ValueError:
            raise VectorSyntaxError(f"'{token}' ist keine Zahl (Werteliste [ ... ])") from None
        if np.isinf(values[-1]):
            raise VectorSyntaxError(f"'{token}': {_NUMBER_RANGE} (Werteliste [ ... ])")
    if not values:
        raise VectorSyntaxError("Leere Werteliste [ ]")
    return np.array(values, dtype=float)


def _build_vector(start: float, step: float, end: float) -> Union[np.ndarray, None]:
    """
    Erzeugt einen Vektor mit MATLAB-Semantik: start, start+step, ...
    Der Endwert ist nur enthalten, wenn er exakt auf dem Raster liegt
    (0:0.3:1 -> 0, 0.3, 0.6, 0.9 - die Schrittweite wird nie verfälscht).
    """
    n_steps_exact = (end - start) / step
    if n_steps_exact < -1e-9:
        return None  # Schrittweite zeigt vom Endwert weg
    # Toleranz gegen Float-Rundung: liegt end (fast) exakt auf dem Raster?
    n_rounded = round(n_steps_exact)
    if abs(n_steps_exact - n_rounded) < 1e-9 * max(1.0, abs(n_steps_exact)):
        n_steps = int(n_rounded)
    else:
        n_steps = int(np.floor(n_steps_exact))
    return start + step * np.arange(n_steps + 1)


def is_vector_assignment(line: str, parse_units: bool = False) -> Tuple[bool, str, str, str]:
    """
    Prüft ob eine Zeile eine Vektor-Zuweisung ist.

    Args:
        line: Die zu prüfende Zeile
        parse_units: Ob Einheiten geparst werden sollen

    Returns:
        (is_vector, var_name, vector_string, unit_string)
        unit_string ist leer wenn keine Einheit gefunden wurde
    """
    if '=' not in line or (':' not in line and '[' not in line):
        return False, '', '', ''

    parts = line.split('=', 1)
    if len(parts) != 2:
        return False, '', '', ''

    left = parts[0].strip()
    right = parts[1].strip()

    # Links muss eine einfache Variable sein
    if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', left):
        return False, '', '', ''

    # Werteliste: x = [v1 v2 ...] [Einheit]
    list_match = re.match(r'^(\[[^\[\]]*\])\s*(.*)$', right, re.DOTALL)
    if list_match:
        unit_part = list_match.group(2).strip() if parse_units else ''
        return True, left, list_match.group(1), unit_part

    # Rechts muss Vektor-Syntax sein
    if parse_vector(right) is not None:
        return True, left, right, ''

    # Wenn Einheiten aktiviert: Versuche Einheit vom Ende abzutrennen
    if parse_units and UNITS_AVAILABLE:
        # Versuche verschiedene Trennungen: "100:20:200 °C" oder "100:20:200°C"
        # Suche nach dem letzten Zahlenwert im Vektor-Teil
        vec_unit_match = re.match(r'^([+-]?\d+\.?\d*):([+-]?\d+\.?\d*):([+-]?\d+\.?\d*)\s*(.+)$', right)
        if vec_unit_match:
            vec_part = f"{vec_unit_match.group(1)}:{vec_unit_match.group(2)}:{vec_unit_match.group(3)}"
            unit_part = vec_unit_match.group(4).strip()
            if parse_vector(vec_part) is not None:
                return True, left, vec_part, unit_part

        # Auch start:end Format mit Einheit
        vec_unit_match2 = re.match(r'^([+-]?\d+\.?\d*):([+-]?\d+\.?\d*)\s*(.+)$', right)
        if vec_unit_match2:
            vec_part = f"{vec_unit_match2.group(1)}:{vec_unit_match2.group(2)}"
            unit_part = vec_unit_match2.group(3).strip()
            if parse_vector(vec_part) is not None:
                return True, left, vec_part, unit_part

    return False, '', '', ''


def remove_comments(text: str) -> str:
    """Entfernt Kommentare aus dem Text.

    Kommentare:
    - "..." (Anführungszeichen)
    - {...} (geschweifte Klammern, auch verschachtelt)

    Ein Zeichenautomat für beide Arten: ein Anführungszeichen beginnt nur AUSSERHALB von {...}
    einen Kommentar. In einem {...}-Kommentar ist es Text - ein Zollzeichen ({Rohr 1/2" }) fasste
    sonst alles bis zum nächsten Anführungszeichen zu einem Kommentar zusammen (Zeilen dazwischen
    fielen still weg). Wie find_start_values_block.

    Zeilenumbrüche INNERHALB von Kommentaren bleiben erhalten, damit die
    Zeilennummern mit dem Originaltext übereinstimmen (sonst verrutscht nach
    einem mehrzeiligen Kommentar die Zuordnung Gleichung -> Originalzeile).
    """
    result = []
    depth = 0
    unmatched_start = None  # Position des ersten unbalancierten '{'
    unmatched_result_len = 0  # Länge von result beim ersten unbalancierten '{'
    i, length = 0, len(text)
    while i < length:
        char = text[i]
        if char == '"' and depth == 0:
            end = text.find('"', i + 1)
            if end != -1:
                # "..." Kommentar (Zeilenumbrüche behalten)
                result.append('\n' * text.count('\n', i, end))
                i = end + 1
                continue
            result.append(char)     # ohne schließendes Zeichen: bleibt stehen (Fehler dieser Zeile)
        elif char == '{':
            if depth == 0:
                unmatched_start = i
                unmatched_result_len = len(result)
            depth += 1
        elif char == '}':
            if depth > 0:
                depth -= 1
                if depth == 0:
                    unmatched_start = None
        elif depth == 0 or char == '\n':
            result.append(char)
        i += 1
    if depth > 0 and unmatched_start is not None:
        # Unbalancierter Kommentar: Text ab dem offenen '{' unverändert lassen
        result = result[:unmatched_result_len]
        result.append(text[unmatched_start:])
    return ''.join(result)


def _comments_only(text: str) -> str:
    """
    Gegenstück zu remove_comments: nur die Kommentare (mit ihren Klammern bzw. Anführungszeichen),
    alles andere entfällt; Zeilenumbrüche bleiben. Derselbe Zeichenautomat.
    """
    result = []
    depth = 0
    i, length = 0, len(text)
    while i < length:
        char = text[i]
        if char == '"' and depth == 0:
            end = text.find('"', i + 1)
            if end != -1:
                result.append(text[i:end + 1])
                i = end + 1
                continue
        elif char == '{':
            depth += 1
            result.append(char)
        elif char == '}':
            if depth > 0:
                depth -= 1
                result.append(char)
        elif depth > 0 or char == '\n':
            result.append(char)
        i += 1
    return ''.join(result)


def comment_mask(text: str) -> List[bool]:
    """
    Je Zeichen des Texts: True, wenn es zu einem Kommentar gehört ("..." bzw. {...} samt ihren
    Begrenzern). Derselbe Zeichenautomat wie remove_comments - ein nicht geschlossener Kommentar
    ist keiner (der Text ab dem offenen '{' bleibt Code, der Fehler meldet sich in seiner Zeile).
    """
    mask = [False] * len(text)
    depth = 0
    unmatched_start = None
    i, length = 0, len(text)
    while i < length:
        char = text[i]
        if char == '"' and depth == 0:
            end = text.find('"', i + 1)
            if end != -1:
                mask[i:end + 1] = [True] * (end + 1 - i)
                i = end + 1
                continue
        elif char == '{':
            if depth == 0:
                unmatched_start = i
            depth += 1
            mask[i] = True
        elif char == '}':
            mask[i] = True          # ein '}' ohne offenen Kommentar entfällt in remove_comments ebenso
            if depth > 0:
                depth -= 1
                if depth == 0:
                    unmatched_start = None
        elif depth > 0:
            mask[i] = True
        i += 1
    if depth > 0 and unmatched_start is not None:
        mask[unmatched_start:] = [False] * (length - unmatched_start)
    return mask


CONTINUATION_MARK = '...'


def join_continuations(text: str) -> str:
    """
    Fortsetzungszeichen '...': endet der Code einer Zeile (Kommentare und Leerzeichen dahinter
    zählen nicht) mit drei Punkten, geht die Zeile in der nächsten weiter:
        Q_dot = m_dot*c_p*(T_2 - T_1) ...   "Wasser"
                + U*A*(T_u - T_m)
    Die Fortsetzung rückt in die erste Zeile, die verbrauchten Zeilen werden Leerzeilen - die
    Zeilennummern bleiben, und alles Weitere (Gleichungen, Anweisungen, Wertelisten, Meldungen)
    sieht eine gewöhnliche Zeile. Kommentare bleiben stehen; drei Punkte in einem Kommentar sind
    Text. Ohne Fortsetzungszeichen kommt der Text unverändert zurück (mehrfach anwendbar).
    """
    if CONTINUATION_MARK not in text:
        return text
    mask = comment_mask(text)
    lines = text.split('\n')
    marks: List[Optional[int]] = []       # je Zeile: Spalte des Fortsetzungszeichens oder None
    offset = 0
    for line in lines:
        code = [k for k, char in enumerate(line) if not mask[offset + k] and not char.isspace()]
        last = code[-3:]
        marked = (len(last) == 3 and last[2] - last[0] == 2
                  and line[last[0]:last[2] + 1] == CONTINUATION_MARK)
        marks.append(last[0] if marked else None)
        offset += len(line) + 1
    if not any(mark is not None for mark in marks[:-1]):
        return text
    result = []
    i = 0
    while i < len(lines):
        j = i
        parts = []
        while marks[j] is not None and j + 1 < len(lines):
            parts.append(lines[j][:marks[j]] + lines[j][marks[j] + len(CONTINUATION_MARK):])
            j += 1
        if j == i:
            result.append(lines[i])
        else:
            parts.append(lines[j])
            result.append(' '.join([parts[0].rstrip()] + [part.strip() for part in parts[1:]]))
            result.extend([''] * (j - i))
        i = j + 1
    return '\n'.join(result)


# =====================================================================================================
# Felder: Größen mit Index (x[3]), Feld-Zuweisung (x[1..3] = [4 5 6] Einheit), FOR ... END
# =====================================================================================================
#
# Jedes Element ist eine eigene, gewöhnliche Größe (mangle_indexed) - Löser, Einheiten und Anzeige kennen
# keine Felder. expand_fields formt den Text VOR dem Einlesen um: eine Rechnung im Index wird zur Zahl
# (x[N-1] mit N = 10 -> x[9]), eine Feld-Zuweisung zu einer Zeile je Element, eine FOR-Schleife zu ihren
# Gleichungen je Wert der Laufvariable. Die erzeugten Zeilen kommen ans Ende des Texts, ihre Quellzeilen
# werden Leerzeilen - die Zeilennummern bleiben; `origin` nennt je erzeugter Zeile die Quellzeile.

MAX_GENERATED_LINES = 20000
_FOR_PATTERN = re.compile(r'^\s*FOR\s+([A-Za-z_]\w*)\s*=\s*(.*?)\s*$', re.IGNORECASE)
_END_PATTERN = re.compile(r'^\s*END(?:FOR)?\s*$', re.IGNORECASE)
_INDEX_EXPRESSION = re.compile(r'(?<![\w.])([A-Za-z_]\w*)\[([^\[\]]*)\]')
_PLAIN_INDEX = re.compile(r'\s*\d+\s*')
_INTEGER_CONSTANT = re.compile(r'^\s*([A-Za-z_]\w*)\s*=\s*([+-]?\d+)\s*$')
_ASSIGNED_NAME = re.compile(r'^\s*([A-Za-z_]\w*)\s*=(?!=)')
_FIELD_ASSIGNMENT = re.compile(r'^\s*([A-Za-z_]\w*)\[([^\[\]]*?)\.\.([^\[\]]*?)\]\s*=\s*(.*)$', re.DOTALL)
_STATEMENT_WORD = re.compile(r'^\s*(MINIMIZE|MAXIMIZE|EQUILIBRIUM|REFERENCE)\s+\S', re.IGNORECASE)
_FIELD_SYNTAX = "x[1..3] = [4 5 6] Einheit (ein Wert je Element) oder x[1..3] = Wert"
_FOR_SYNTAX = "FOR i = 1:10 (oder start:Schritt:ende), darunter die Gleichungen mit x[i], dann END"
_MISSING = object()


def _integer_value(expression: str, constants: Dict[str, Optional[int]]) -> int:
    """
    Ganze Zahl eines Index bzw. einer Schleifengrenze: ganze Zahlen, ganzzahlige Vorgaben des Blatts
    (N = 10), + - * / und Klammern. ValueError mit der Ursache, wenn es keine ganze Zahl ist.
    """
    text = expression.strip()
    try:
        tree = ast.parse(text, mode='eval').body
    except SyntaxError:
        raise ValueError(f"'{text}' ist keine ganze Zahl") from None

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            found = constants.get(node.id, _MISSING)
            if found is _MISSING:
                raise ValueError(f"'{node.id}' ist keine ganze Zahl - erlaubt sind ganze Zahlen, die Laufvariable "
                                 f"einer FOR-Schleife und ganzzahlige Vorgaben des Blatts wie N = 10")
            if found is None:
                raise ValueError(f"'{node.id}' ist im Blatt mehrfach mit verschiedenen Werten vorgegeben")
            return found
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = value(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if right == 0 or left % right:
                raise ValueError(f"'{text}': {left}/{right} ist keine ganze Zahl")
            return left // right
        raise ValueError(f"'{text}' ist keine ganze Zahl (erlaubt: ganze Zahlen, + - * / und Klammern)")

    return value(tree)


def _resolve_indices(line: str, constants: Dict[str, Optional[int]], comment: Optional[List[bool]] = None) -> str:
    """Rechnet jeden Index der Zeile aus: x[N-1] -> x[9]. comment: je Zeichen True = Kommentar (bleibt)."""
    def number(match):
        if comment is not None and comment[match.start()]:
            return match.group(0)
        name, inner = match.group(1), match.group(2)
        shown = f"{name}[{inner.strip()}]"
        if '..' in inner:
            raise ValueError(f"{shown}: ein Bereich a..b steht nur links in einer Feld-Zuweisung - {_FIELD_SYNTAX}")
        if ',' in inner:
            raise ValueError(f"{shown}: eine Größe hat einen Index (mehrere Indizes gibt es nicht)")
        try:
            index = _integer_value(inner, constants)
        except ValueError as exc:
            raise ValueError(f"Index von {shown}: {exc}") from None
        if index < 0:
            raise ValueError(f"{shown}: der Index {index} ist negativ - Indizes sind ganze Zahlen ab 0")
        return f"{name}[{index}]"

    return _INDEX_EXPRESSION.sub(number, line)


def _field_assignment(line: str, constants: Dict[str, Optional[int]]) -> Optional[List[Tuple[str, str]]]:
    """
    Feld-Zuweisung x[a..b] = [v1 v2 ...] Einheit bzw. x[a..b] = Wert: [(Zeile je Element, Name des
    Elements)]; None, wenn die Zeile keine Feld-Zuweisung ist.
    """
    match = _FIELD_ASSIGNMENT.match(line)
    if match is None:
        return None
    name, right = match.group(1), match.group(4).strip()
    try:
        first, last = _integer_value(match.group(2), constants), _integer_value(match.group(3), constants)
    except ValueError as exc:
        raise ValueError(f"Bereich von {name}[{match.group(2).strip()}..{match.group(3).strip()}]: {exc}") from None
    shown = f"{name}[{first}..{last}]"
    if first < 0 or last < first:
        raise ValueError(f"{shown}: der Bereich a..b braucht ganze Zahlen mit 0 <= a <= b")
    count = last - first + 1
    if not right:
        raise ValueError(f"{shown}: rechts vom '=' fehlt der Wert - {_FIELD_SYNTAX}")
    if not right.startswith('['):
        return [(f"{name}[{k}] = {right}", f"{name}[{k}]") for k in range(first, last + 1)]
    close = right.find(']')
    if close < 0:
        raise ValueError(f"{shown}: der Werteliste fehlt die schließende Klammer ']'")
    values = [token for token in re.split(r'[\s;,]+', right[1:close]) if token]
    unit = right[close + 1:].strip()
    if len(values) != count:
        raise ValueError(f"{shown} hat {count} Element{'e' if count != 1 else ''}, die Liste aber "
                         f"{len(values)} Wert{'e' if len(values) != 1 else ''}")
    return [(f"{name}[{first + k}] = {value}{' ' + unit if unit else ''}", f"{name}[{first + k}]")
            for k, value in enumerate(values)]


def _is_unit_symbol(name: str) -> bool:
    """Ist der Name ein Einheitenzeichen (m, s, h, K)? Als Laufvariable würde er Einheiten ersetzen."""
    if not UNITS_AVAILABLE:
        return False
    try:
        unit_value_strict(1.0, name, '')
        return True
    except Exception:
        return False


def expand_fields(text: str) -> Tuple[str, Dict[int, Tuple[int, str]]]:
    """
    Löst Index-Rechnungen, Feld-Zuweisungen und FOR-Schleifen auf (siehe oben). Liefert den umgeformten
    Text und origin = {Zeilennummer im neuen Text: (Zeilennummer im Blatt, Marke wie 'i = 3')} für jede
    erzeugte oder geänderte Zeile. Ein Blatt ohne solche Zeilen kommt unverändert zurück - auch ein
    schon umgeformter Text (mehrfach anwendbar). Fehler als EquationSyntaxError mit Zeilennummer.
    """
    if '[' not in text and not re.search(r'^\s*(?:FOR\s|END(?:FOR)?\s*$)', text, re.IGNORECASE | re.MULTILINE):
        return text, {}
    raw = text.split('\n')
    code = remove_comments(text).split('\n')
    if len(code) != len(raw):
        return text, {}

    def needs_work(line: str) -> bool:
        return bool(_FOR_PATTERN.match(line) or _END_PATTERN.match(line)
                    or any(not _PLAIN_INDEX.fullmatch(m.group(2)) for m in _INDEX_EXPRESSION.finditer(line)))

    if not any(needs_work(line) for line in code):
        return text, {}

    # Aufbau: Zeilen und Schleifen (verschachtelt)
    items: List[Any] = []
    stack: List[Tuple[dict, list]] = []
    current = items
    for index, line in enumerate(code):
        header = _FOR_PATTERN.match(line)
        if header:
            block = {'line': index, 'var': header.group(1), 'range': header.group(2), 'body': [], 'end': None}
            current.append(block)
            stack.append((block, current))
            current = block['body']
        elif _END_PATTERN.match(line):
            if not stack:
                raise EquationSyntaxError(f"Zeile {index + 1}: END ohne FOR - {_FOR_SYNTAX}")
            block, current = stack.pop()
            block['end'] = index
        else:
            current.append(index)
    if stack:
        raise EquationSyntaxError(f"Zeile {stack[-1][0]['line'] + 1}: FOR ohne END - {_FOR_SYNTAX}")

    # ganzzahlige Vorgaben des Blatts (N = 10) und alle im Blatt vorgegebenen Namen (außerhalb von Schleifen)
    constants: Dict[str, Optional[int]] = {}
    assigned: Dict[str, int] = {}
    for index in (entry for entry in items if isinstance(entry, int)):
        name = _ASSIGNED_NAME.match(code[index])
        if name:
            assigned.setdefault(name.group(1), index + 1)
        number = _INTEGER_CONSTANT.match(code[index])
        if number:
            value = int(number.group(2))
            constants[number.group(1)] = value if constants.get(number.group(1), value) == value else None

    mask = comment_mask(text)
    offsets, position = [], 0
    for line in raw:
        offsets.append(position)
        position += len(line) + 1
    generated: List[Tuple[str, int, str]] = []        # (Zeile, Quellzeile ab 0, Marke)
    replaced: Dict[int, str] = {}
    blank: Set[int] = set()

    def substitute(line: str, bindings) -> str:
        for var, value in bindings:           # nicht vor '=' (Schlüsselwort eines Aufrufs: n=2), '(' oder '['
            line = re.sub(rf'(?<![\w.#]){re.escape(var)}(?![\w(\[#]|\s*=(?!=))', str(value), line)
        return line

    def emit(entries, bindings):
        label = ', '.join(f"{var} = {value}" for var, value in bindings)
        local = {**constants, **dict(bindings)}
        position = 0
        while position < len(entries):
            entry = entries[position]
            position += 1
            if isinstance(entry, dict):
                loop(entry, bindings)
                continue
            index, line = entry, code[entry]
            if not line.strip():
                continue
            used = [index]
            field = _FIELD_ASSIGNMENT.match(line)
            # Werteliste einer Feld-Zuweisung über mehrere Zeilen
            while (field and line.count('[') > line.count(']') and position < len(entries)
                   and isinstance(entries[position], int)):
                line += ' ' + code[entries[position]]
                used.append(entries[position])
                position += 1
            where = f"Zeile {index + 1}{f' ({label})' if label else ''}"
            if bindings and _STATEMENT_WORD.match(line):
                raise EquationSyntaxError(f"{where}: Anweisungen (MINIMIZE, MAXIMIZE, EQUILIBRIUM, REFERENCE) "
                                          f"stehen nicht in einer FOR-Schleife")
            try:
                if field:
                    for element, mark in _field_assignment(substitute(line, bindings), local):
                        generated.append((_resolve_indices(element, local), index,
                                          ', '.join(part for part in (label, mark) if part)))
                    blank.update(used)
                elif bindings:
                    generated.append((_resolve_indices(substitute(line, bindings), local).strip(), index, label))
                    blank.add(index)
                elif needs_work(line):
                    start = offsets[index]
                    replaced[index] = _resolve_indices(raw[index], local, mask[start:start + len(raw[index])])
            except ValueError as exc:
                raise EquationSyntaxError(f"{where}: {exc}") from None
            if len(generated) > MAX_GENERATED_LINES:
                raise EquationSyntaxError(f"{where}: die Schleifen erzeugen mehr als {MAX_GENERATED_LINES} Gleichungen")

    def loop(block, bindings):
        var, where = block['var'], f"Zeile {block['line'] + 1}"
        if any(var == outer for outer, _ in bindings):
            raise EquationSyntaxError(f"{where}: die Laufvariable {var} gehört schon zur äußeren Schleife")
        if var in assigned:
            raise EquationSyntaxError(f"{where}: {var} ist im Blatt eine Größe (Zeile {assigned[var]}) - für die "
                                      f"Laufvariable einen anderen Namen wählen")
        if _is_unit_symbol(var):
            raise EquationSyntaxError(f"{where}: {var} ist ein Einheitenzeichen - für die Laufvariable einen "
                                      f"anderen Namen wählen (i, j, k)")
        parts = block['range'].split(':')
        if len(parts) not in (2, 3) or not all(part.strip() for part in parts):
            raise EquationSyntaxError(f"{where}: Bereich der Schleife als start:ende - {_FOR_SYNTAX}")
        local = {**constants, **dict(bindings)}
        try:
            numbers = [_integer_value(part, local) for part in parts]
        except ValueError as exc:
            raise EquationSyntaxError(f"{where}: Bereich der Schleife: {exc}") from None
        start, step, end = (numbers[0], 1, numbers[1]) if len(numbers) == 2 else numbers
        if step == 0:
            raise EquationSyntaxError(f"{where}: Schrittweite 0 - {_FOR_SYNTAX}")
        values = range(start, end + (1 if step > 0 else -1), step)
        if not values:
            raise EquationSyntaxError(f"{where}: mit der Schrittweite {step} wird der Endwert {end} vom Startwert "
                                      f"{start} aus nicht erreicht (z.B. {start}:{-step}:{end})")
        blank.update((block['line'], block['end']))
        for value in values:
            emit(block['body'], bindings + [(var, value)])

    emit(items, [])
    comments = _comments_only(text).split('\n')
    lines = [(comments[index] if index < len(comments) else '') if index in blank else replaced.get(index, line)
             for index, line in enumerate(raw)]
    origin = {index + 1: (index + 1, '') for index in replaced}
    for line, source, label in generated:
        lines.append(line)
        origin[len(lines)] = (source + 1, label)
    return '\n'.join(lines), origin


# --- Eigene Funktionen: FUNCTION name(a, b) = Ausdruck ------------------------------------------------
#
# Eine Funktion des Blatts ist ein Ausdruck mit Namen. Jeder Aufruf wird VOR dem Einlesen durch den
# Ausdruck ersetzt (Argumente eingesetzt, alles in Klammern) - Löser und Einheiten-Ableitung sehen eine
# gewöhnliche Gleichung; Fallunterscheidungen im Ausdruck mit IF(a, b, x, y, z).

_FUNCTION_WORD = re.compile(r'^\s*FUNCTION\s+[A-Za-z_]', re.IGNORECASE)
_FUNCTION_DEFINITION = re.compile(r'^\s*FUNCTION\s+([A-Za-z_]\w*)\s*\(([^()]*)\)\s*=\s*(.+?)\s*$', re.IGNORECASE)
_FUNCTION_SYNTAX = "FUNCTION name(a, b) = Ausdruck (eine Zeile; länger mit ... am Zeilenende)"
_FUNCTION_DEPTH = 40
_PLAIN_ARGUMENT = re.compile(r'[A-Za-z_]\w*(?:\[[^\[\]]*\])?#?|\d+\.?\d*(?:[eE][+-]?\d+)?')


def _number_with_unit(text: str) -> bool:
    """Ist der Text eine Zahl mit Einheit (2 bar, 20 °C)?"""
    if not UNITS_AVAILABLE:
        return False
    try:
        return bool(parse_value_with_unit(text)[1])
    except ValueError:
        return False

_first_argument_pattern: List[Any] = []


def _first_argument_spans(text: str) -> List[Tuple[int, int]]:
    """Bereiche der ersten Argumente von Stoffwert-, HumidAir- und Wärmeübertragungsfunktionen (Namen)."""
    if not _first_argument_pattern:
        special = '|'.join(sorted(THERMO_FUNCTIONS | HUMID_AIR_FUNCTIONS | HEAT_TRANSFER_FUNCTIONS, key=len, reverse=True))
        _first_argument_pattern.append(re.compile(r'\b(?:' + special + r')\s*\(\s*([A-Za-z_][\w:]*)', re.IGNORECASE))
    return [match.span(1) for match in _first_argument_pattern[0].finditer(text)]


def _split_arguments(text: str) -> List[str]:
    """Teilt eine Argumentliste an den Kommas der obersten Ebene."""
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char in '([':
            depth += 1
        elif char in ')]':
            depth -= 1
        elif char == ',' and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


def _expand_calls(line: str, functions: Dict[str, Tuple[List[str], str]]) -> str:
    """Ersetzt die Aufrufe eigener Funktionen in einer Zeile (ohne Kommentare), auch verschachtelte."""
    pattern = re.compile(r'(?<![\w.#])(' + '|'.join(re.escape(name) for name in sorted(functions, key=len, reverse=True))
                         + r')\s*\(')
    for _ in range(_FUNCTION_DEPTH):
        match = pattern.search(line)
        if match is None:
            return line
        name = match.group(1)
        depth, end = 0, None
        for index in range(match.end() - 1, len(line)):
            if line[index] == '(':
                depth += 1
            elif line[index] == ')':
                depth -= 1
                if depth == 0:
                    end = index
                    break
        if end is None:
            raise ValueError(f"{name}(...): die schließende Klammer des Aufrufs fehlt")
        parameters, body = functions[name]
        arguments = _split_arguments(line[match.end():end])
        if len(arguments) != len(parameters) or not all(arguments):
            raise ValueError(f"{name}() erwartet {len(parameters)} Argument{'e' if len(parameters) != 1 else ''}: "
                             f"{name}({', '.join(parameters)})")
        values = dict(zip(parameters, arguments))
        protected = _first_argument_spans(body)

        def insert(found):
            if any(start <= found.start() < stop for start, stop in protected):
                return found.group(0)
            value = values[found.group(0)]
            # ein Name, eine Zahl oder eine Zahl mit Einheit (als Argument eines Stoffwerts: p=2 bar)
            # steht ohne Klammern, alles andere als Ausdruck in Klammern
            return value if _PLAIN_ARGUMENT.fullmatch(value) or _number_with_unit(value) else f"({value})"

        # alle Parameter in einem Durchgang; nicht vor '=' (Schlüsselwort eines Aufrufs: T=T) und nicht vor '('
        expression = re.sub(r'(?<![\w.#])(?:' + '|'.join(re.escape(p) for p in sorted(parameters, key=len, reverse=True))
                            + r')(?![\w(#]|\s*=(?!=))', insert, body)
        line = f"{line[:match.start()]}({expression}){line[end + 1:]}"
    raise ValueError("eine Funktion des Blatts ruft sich selbst auf (direkt oder über eine andere) - "
                     "Funktionen sind Ausdrücke und können nicht rekursiv sein")


def expand_functions(text: str) -> str:
    """
    Setzt die Funktionen des Blatts ein: Zeilen 'FUNCTION name(a, b) = Ausdruck' werden Leerzeilen, jeder
    Aufruf name(x, y) wird zum Ausdruck in Klammern mit eingesetzten Argumenten - an Ort und Stelle, die
    Zeilennummern bleiben. Ohne Funktionen kommt der Text unverändert zurück (mehrfach anwendbar).
    Fehler als EquationSyntaxError mit Zeilennummer.
    """
    if not re.search(r'^\s*FUNCTION\s', text, re.IGNORECASE | re.MULTILINE):
        return text
    raw = text.split('\n')
    code = remove_comments(text).split('\n')
    if len(code) != len(raw):
        return text
    functions: Dict[str, Tuple[List[str], str]] = {}
    defined: Dict[str, int] = {}
    builtin = {name.lower() for name in CALLABLE_NAMES} | {'ln', 'lg', 'if'}
    for index, line in enumerate(code):
        if not _FUNCTION_WORD.match(line):
            continue
        where = f"Zeile {index + 1}"
        definition = _FUNCTION_DEFINITION.match(line)
        if definition is None:
            raise EquationSyntaxError(f"{where}: Funktion des Blatts als {_FUNCTION_SYNTAX}")
        name, body = definition.group(1), definition.group(3)
        parameters = [part.strip() for part in definition.group(2).split(',')]
        if not all(re.fullmatch(r'[A-Za-z_]\w*', parameter) for parameter in parameters):
            raise EquationSyntaxError(f"{where}: die Parameter von {name} sind Namen, durch Komma getrennt - {_FUNCTION_SYNTAX}")
        if len(set(parameters)) != len(parameters):
            raise EquationSyntaxError(f"{where}: ein Parameter von {name} kommt doppelt vor")
        if name.lower() in builtin:
            raise EquationSyntaxError(f"{where}: {name} ist schon eine Funktion des Programms - anderen Namen wählen")
        if name in defined:
            raise EquationSyntaxError(f"{where}: die Funktion {name} ist schon in Zeile {defined[name]} festgelegt")
        if len(_split_at_equals(body)) != 1:
            raise EquationSyntaxError(f"{where}: rechts vom '=' steht ein Ausdruck, keine Gleichung - {_FUNCTION_SYNTAX}")
        functions[name], defined[name] = (parameters, body), index + 1
    if not functions:
        return text
    mask = comment_mask(text)
    comments = _comments_only(text).split('\n')
    lines, offset = [], 0
    for index, line in enumerate(raw):
        start, offset = offset, offset + len(line) + 1
        if index + 1 in defined.values():
            lines.append(comments[index] if index < len(comments) else '')     # die Festlegung selbst
            continue
        try:
            expanded = _expand_calls(code[index], functions)
        except ValueError as exc:
            raise EquationSyntaxError(f"Zeile {index + 1}: {exc}") from None
        if expanded == code[index]:
            lines.append(line)
            continue
        # Kommentare der Zeile bleiben: was vor dem Code steht, bleibt vorn, alles andere kommt ans Ende
        flags = mask[start:start + len(line)]
        first = next((k for k, char in enumerate(line) if not flags[k] and not char.isspace()), len(line))
        trailing = ''.join(char for k, char in enumerate(line) if k >= first and flags[k])
        lines.append(line[:first] + expanded.strip() + (f"  {trailing}" if trailing else ''))
    return '\n'.join(lines)


def prepare_sheet(text: str) -> Tuple[str, Dict[int, Tuple[int, str]]]:
    """
    Blatt für das Einlesen: Fortsetzungszeilen zusammenfügen, die Funktionen des Blatts einsetzen, dann
    Felder und Schleifen auflösen. origin wie bei expand_fields.
    """
    return expand_fields(expand_functions(join_continuations(text)))


def _statement_lines(text: str) -> List[str]:
    """Zeilen für die Anweisungen (MINIMIZE, EQUILIBRIUM): aufbereitet, ohne Kommentare, x[3] als Name."""
    return [mangle_indexed(line) for line in remove_comments(prepare_sheet(text)[0]).split('\n')]


# Erwartete Einheit (Dimension) der Argumente von Stoffwert-/HumidAir-Funktionen
ARG_EXPECTED_UNITS = {
    't': 'K', 'p': 'Pa', 'p_tot': 'Pa', 'p_w': 'Pa',
    'h': 'J/kg', 'u': 'J/kg', 's': 'J/(kg*K)',
    'rho': 'kg/m^3', 'd': 'kg/m^3', 'v': 'm^3/kg',
    'x': 'dimensionless', 'rh': 'dimensionless', 'rf': 'dimensionless', 'w': 'dimensionless',
    't_dp': 'K', 't_wb': 'K', 'phi': 'dimensionless',
}

# Erwartete Einheiten der Positionsargumente der Strahlungsfunktionen (nach T)
RADIATION_ARG_UNITS = {
    'eb': ('K', 'm'), 'blackbody': ('K', 'm', 'm'), 'blackbody_cumulative': ('K', 'm'),
    'wien': ('K',), 'stefan_boltzmann': ('K',),
}


def _convert_arg_units(arg: str) -> str:
    """
    Converts units in a function argument to SI base units.

    Examples:
        'T=25°C' -> 'T=298.15'
        'p_tot=1bar' -> 'p_tot=100000'
        'T=T_1' -> 'T=T_1' (variable, unchanged)
        'rh=0.5' -> 'rh=0.5' (no unit)
    """
    if '=' not in arg:
        return arg

    key, value = arg.split('=', 1)
    key = key.strip()
    value = value.strip()

    # Check if value is a variable (starts with letter/underscore, no digits after unit patterns)
    if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', value):
        return arg  # Variable, keep unchanged

    # Try to parse as value with unit
    if UNITS_AVAILABLE:
        try:
            magnitude, unit_str = parse_value_with_unit(value)
        except ValueError:
            return arg  # Kein "Zahl + Einheit" (z.B. Ausdruck) -> unverändert
        if unit_str:
            # Unbekannte Einheit -> UnknownUnitError (nicht still dimensionslos)
            unit_value = unit_value_strict(magnitude, unit_str, arg)
            expected = ARG_EXPECTED_UNITS.get(key.lower())
            if expected:
                check_unit_dimension(unit_value, expected, arg)
            # Use SI base value for calculations
            return f"{key}={unit_value.si_value}"

    return arg


def _split_call_args(args_str: str) -> List[str]:
    """
    Teilt einen Argument-String an Kommas auf Klammertiefe 0 - nicht in Texten
    ('IG:C8H18,isooctane'). Ein Text beginnt nur am Anfang eines Arguments; ein Apostroph
    im Namen (IG:Cr2O3(I')) ist Teil des Namens.
    """
    args = []
    current_arg = ""
    paren_depth = 0
    quote = None

    for char in args_str:
        if quote:
            current_arg += char
            if char == quote:
                quote = None
        elif char in "'\"" and not current_arg.strip():
            quote = char
            current_arg += char
        elif char == '(':
            paren_depth += 1
            current_arg += char
        elif char == ')':
            paren_depth -= 1
            current_arg += char
        elif char == ',' and paren_depth == 0:
            args.append(current_arg.strip())
            current_arg = ""
        else:
            current_arg += char

    if current_arg.strip():
        args.append(current_arg.strip())

    return args


def _convert_call_parts(func_name: str, args_str: str, keep_case: bool = False) -> str:
    """
    Konvertiert einen Thermodynamik-/HumidAir-Aufruf aus dem Blatt zu Python-Syntax:
    erstes Argument (Stoffname bzw. Output-Eigenschaft) wird gequotet,
    Einheiten in key=value Argumenten werden zu SI konvertiert.

    Blatt:  enthalpy(water, T=100°C, p=1bar)
    Python: enthalpy('water', T=373.15, p=100000)

    Blatt:  HumidAir(h, T=25°C, rh=0.5, p_tot=1bar)
    Python: HumidAir('h', T=298.15, rh=0.5, p_tot=100000)
    """
    args = _split_call_args(args_str)
    if len(args) < 1:
        return f"{func_name}({args_str})"

    # IG:-Stoffnamen mit Komma (IG:C8H18,isooctane) bilden ein Argument
    if func_name.lower() in THERMO_FUNCTIONS:
        try:
            from ideal_gas import species_argument_count
        except ImportError:
            species_argument_count = None
        if species_argument_count is not None:
            count = species_argument_count(args)
            args = [','.join(args[:count])] + args[count:]

    # Erstes Argument (Stoffname/Output-Eigenschaft) in Anführungszeichen setzen; ein Apostroph
    # im Namen (IG:Cr2O3(I')) als \x27 - "..." ist im Blatt ein Kommentar, kein Text
    first = args[0]
    if not (first.startswith("'") or first.startswith('"')):
        first = "'" + first.replace("'", "\\x27") + "'"

    # Restliche Argumente (key=value Paare) - konvertiere Einheiten zu SI
    rest_args = [_convert_arg_units(arg) for arg in args[1:]]

    name = _call_name(func_name) if keep_case else func_name.lower()
    new_args = [first] + rest_args
    return f"{name}({', '.join(new_args)})"


def _call_name(func_name: str) -> str:
    """
    Name eines HumidAir-/Strahlungsaufrufs für die Auswertung: wie geschrieben, wenn der
    Auswertungskontext diese Schreibweise kennt (HumidAir, Eb, Blackbody), sonst klein -
    Groß-/Kleinschreibung ist bei diesen Funktionen egal (HUMIDAIR, BlackBody, WIEN).
    """
    return func_name if func_name in CALLABLE_NAMES else func_name.lower()


def _iter_call_spans(text: str, func_names_lower: Set[str]):
    """
    Findet Aufrufe func(...) mit BALANCIERTEN Klammern (auch verschachtelt).

    Yields:
        (start, open_idx, close_idx, func_name) - Indizes im Text
    """
    for m in re.finditer(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', text):
        if m.group(1).lower() not in func_names_lower:
            continue
        open_idx = m.end() - 1
        depth = 0
        close_idx = -1
        for i in range(open_idx, len(text)):
            if text[i] == '(':
                depth += 1
            elif text[i] == ')':
                depth -= 1
                if depth == 0:
                    close_idx = i
                    break
        if close_idx < 0:
            continue  # Unbalanciert - überspringen
        yield m.start(), open_idx, close_idx, m.group(1)


def _convert_positional_call(func_name: str, args_str: str, keep_case: bool = True) -> str:
    """
    Konvertiert Einheiten in POSITIONSargumenten zu SI (Strahlungsfunktionen):
    Eb(500°C, 5µm) -> Eb(773.15, 5e-06). Argumente ohne Einheit bleiben unverändert
    (SI wie jede Zahl: Eb(1000, 5) sind 5 m).
    """
    args = []
    expected_units = RADIATION_ARG_UNITS.get(func_name.lower(), ())
    for index, arg in enumerate(_split_call_args(args_str)):
        converted = arg
        if UNITS_AVAILABLE and '=' not in arg:
            try:
                magnitude, unit_str = parse_value_with_unit(arg)
            except ValueError:
                magnitude, unit_str = None, ''
            if unit_str:
                unit_value = unit_value_strict(magnitude, unit_str, arg)
                if index < len(expected_units):
                    check_unit_dimension(unit_value, expected_units[index], f"{func_name}({args_str})")
                converted = repr(unit_value.calc_value)
        args.append(converted)
    return f"{_call_name(func_name)}({', '.join(args)})"


def _convert_heat_transfer_call(func_name: str, args_str: str, keep_case: bool = True) -> str:
    """
    Nusselt(plate, Re=Re_L, Pr=0.7) -> Nusselt('plate', Re=Re_L, Pr=0.7). Einheiten in den
    Argumenten je nach Art des Arguments (heat_transfer.argument_kinds): Längen nach SI
    (d=20 mm -> 0.02), Winkel als Zahl in Grad wie bei sin/cos (gamma=0.5 rad -> 28.65),
    Kennzahlen dimensionslos (C=50 % -> 0.5).
    """
    args = _split_call_args(args_str)
    if not args:
        return f"{_call_name(func_name)}({args_str})"
    first = args[0]
    if not first.startswith(("'", '"')):
        first = "'" + first + "'"
    try:
        from heat_transfer import argument_kinds
        kinds = argument_kinds(func_name, first.strip("'\""))
    except ImportError:
        kinds = {}
    rest = [_convert_heat_transfer_argument(arg, kinds) for arg in args[1:]]
    return f"{_call_name(func_name)}({', '.join([first] + rest)})"


def _convert_heat_transfer_argument(arg: str, kinds: Dict[str, str]) -> str:
    """Ein Argument Schlüssel=Wert: 'Zahl Einheit' wird zur Zahl, die die Funktion erwartet."""
    if '=' not in arg or not UNITS_AVAILABLE:
        return arg
    key, value = (part.strip() for part in arg.split('=', 1))
    if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', value):
        return arg                              # Größe: unverändert
    try:
        magnitude, unit_str = parse_value_with_unit(value)
    except ValueError:
        return arg                              # Ausdruck: unverändert
    if not unit_str:
        return arg
    unit_value = unit_value_strict(magnitude, unit_str, arg)
    kind = kinds.get(key.lower())
    from units import angle_exponent
    is_angle = angle_exponent(unit_str) != 0
    if kind == 'angle':
        if not is_angle:
            raise UnknownUnitError(f"Einheit '{unit_str}' passt nicht (erwartet: Winkel in deg oder rad) "
                                   f"in: {arg}")
        check_unit_dimension(unit_value, 'dimensionless', arg)
        return f"{key}={unit_number(unit_value.si_value, 'deg')!r}"
    if kind in ('length', 'offset'):
        check_unit_dimension(unit_value, 'm', arg)
    elif kind == 'number':
        if is_angle:
            raise UnknownUnitError(f"Einheit '{unit_str}' passt nicht (erwartet: Zahl ohne Einheit) in: {arg}")
        check_unit_dimension(unit_value, 'dimensionless', arg)
    return f"{key}={unit_value.si_value!r}"


_NUMBER_LITERAL = re.compile(r'\s*[+]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*')


def wavelength_literals(equations: Dict[str, str]) -> List[Tuple[str, float]]:
    """
    Zahlen ohne Einheit als Wellenlänge einer Strahlungsfunktion (Eb(1000, 5)): wie jede
    Zahl SI-Werte (5 m). Nur für einen Hinweis - die Rechnung bleibt unverändert.

    Returns:
        [(Originalgleichung, Zahl), ...]
    """
    names = {name for name, units in RADIATION_ARG_UNITS.items() if 'm' in units}
    found = []
    for parsed, original in equations.items():
        source = original or parsed
        text = remove_comments(source)
        for _, open_idx, close_idx, func in _iter_call_spans(text, names):
            expected = RADIATION_ARG_UNITS[func.lower()]
            for index, arg in enumerate(_split_call_args(text[open_idx + 1:close_idx])):
                if index < len(expected) and expected[index] == 'm' and _NUMBER_LITERAL.fullmatch(arg):
                    found.append((source, float(arg)))
    return found


def _convert_unit_function_call(func_name: str, args_str: str, keep_case: bool = False) -> str:
    """
    value(T_a, °C) -> value(T_a, '°C'): die Einheit wird geprüft (unbekannte Einheit
    -> UnknownUnitError mit Zeilennummer) und als Text übergeben.
    """
    args = _split_call_args(args_str)
    if len(args) != 2 or args[1].strip().startswith(("'", '"')):
        return f"{func_name.lower()}({args_str})"
    unit_text = unmangle(args[1].strip())       # 'in' (Zoll) ist kein Variablenname
    if UNITS_AVAILABLE:
        reason = unit_not_allowed(unit_text)
        if reason:
            raise UnknownUnitError(f"Unbekannte Einheit '{unit_text}' ({reason})")
        unit_affine(unit_text)
    return f"{func_name.lower()}({args[0]}, {unit_text!r})"


def _replace_calls_balanced(text: str, func_names: Set[str], keep_case: bool = False,
                            converter=None) -> str:
    """
    Ersetzt alle func(...)-Aufrufe (auch verschachtelte) via _convert_call_parts
    (bzw. den übergebenen converter). Verschachtelte Aufrufe in den Argumenten
    werden zuerst konvertiert.
    """
    if converter is None:
        converter = _convert_call_parts
    names_lower = {n.lower() for n in func_names}

    # Wiederhole bis stabil: pro Durchlauf wird der erste Aufruf konvertiert,
    # dessen Konvertierung den Text tatsächlich ändert (idempotent -> terminiert).
    for _ in range(100):  # Sicherheitslimit
        changed = False
        for start, open_idx, close_idx, name in _iter_call_spans(text, names_lower):
            args_str = text[open_idx + 1:close_idx]
            # Innere Aufrufe in den Argumenten zuerst konvertieren
            args_converted = _replace_calls_balanced(args_str, func_names, keep_case, converter) \
                if any(f in args_str.lower() for f in names_lower) else args_str
            converted = converter(name, args_converted, keep_case=keep_case)
            if converted != text[start:close_idx + 1]:
                text = text[:start] + converted + text[close_idx + 1:]
                changed = True
                break
        if not changed:
            break
    return text


def tokenize_equation(equation: str) -> str:
    """Konvertiert die Gleichungssyntax zu Python-Syntax."""
    # Ersetze ^ durch **
    equation = equation.replace('^', '**')

    # Ersetze ln durch log (numpy), lg durch log10 (nur als Funktionsaufruf)
    equation = re.sub(r'\bln\b', 'log', equation)
    equation = re.sub(r'\blg(?=\s*\()', 'log10', equation)

    # Malpunkt als Multiplikation (0.475·10^-6)
    equation = equation.replace('·', '*').replace('⋅', '*')

    # Ersetze log10
    equation = re.sub(r'\blog10\b', 'log10', equation)

    # Konvertiere Thermodynamik-Funktionsaufrufe (balanciert, auch verschachtelt)
    equation = _replace_calls_balanced(equation, THERMO_FUNCTIONS, keep_case=False)

    # Konvertiere FeuchteLuft-Funktionsaufrufe
    equation = _replace_calls_balanced(equation, HUMID_AIR_FUNCTIONS, keep_case=True)

    # Wärmeübertragung: Nusselt(plate, Re=..., Pr=...), ViewFactor(...), Effectiveness(...)
    equation = _replace_calls_balanced(equation, HEAT_TRANSFER_FUNCTIONS, keep_case=True,
                                       converter=_convert_heat_transfer_call)

    # Strahlungsfunktionen: Einheiten in Positionsargumenten (Eb(500°C, 5µm))
    equation = _replace_calls_balanced(equation, RADIATION_FUNCTIONS, keep_case=True,
                                       converter=_convert_positional_call)

    # Zahlenwertgleichungen: Einheit als Text (value(T_a, °C) -> value(T_a, '°C'))
    equation = _replace_calls_balanced(equation, UNIT_VALUE_FUNCTIONS, keep_case=False,
                                       converter=_convert_unit_function_call)

    return equation


def _reduce_special_calls_to_tokens(equation: str) -> str:
    """
    Ersetzt Thermodynamik-/HumidAir-Aufrufe durch die Variablen-Tokens ihrer
    Argument-WERTE (kwarg-Keys, Stoffnamen und Zahlen fallen weg).
    Verschachtelte Aufrufe werden von innen nach außen aufgelöst.

    Beispiel: "enthalpy(water, T=temperature(water, p=p1, s=s1), p=p2)" -> " p1 s1 p2 "
    """
    special_funcs = {f.lower() for f in (THERMO_FUNCTIONS | HUMID_AIR_FUNCTIONS | HEAT_TRANSFER_FUNCTIONS)}

    for _ in range(100):  # Sicherheitslimit gegen Endlosschleifen
        # Suche einen INNERSTEN Aufruf (Argumente ohne weitere Spezial-Aufrufe)
        replaced = False
        for start, open_idx, close_idx, _name in _iter_call_spans(equation, special_funcs):
            args_str = equation[open_idx + 1:close_idx]
            if any(re.search(rf'\b{f}\s*\(', args_str, flags=re.IGNORECASE) for f in special_funcs):
                continue  # Enthält inneren Aufruf - der wird zuerst verarbeitet
            # die Argument-AUSDRÜCKE bleiben stehen (in Klammern): extract_variables behandelt sie
            # wie jeden Ausdruck - Funktionsnamen darin (T=max(T_1, T_2), p=p_0*exp(-k)) sind dann
            # keine Unbekannten (früher: alle Bezeichner, also auch 'max', 'exp')
            values = []
            for arg in _split_call_args(args_str)[1:]:  # erstes Argument (Stoff/Property) fällt weg
                values.append(arg.split('=', 1)[1] if '=' in arg else arg)
            equation = (equation[:start] + ' ' + ' '.join(f"({value})" for value in values) + ' '
                        + equation[close_idx + 1:])
            replaced = True
            break
        if not replaced:
            break

    return equation


def extract_variables(equation: str) -> Set[str]:
    """Extrahiert alle Variablennamen aus einer Gleichung."""
    # Ersetze komplette Thermodynamik-/HumidAir-Funktionsaufrufe durch die
    # Variablen-Tokens ihrer Argumente (balanciert, auch verschachtelt)
    temp_eq = _reduce_special_calls_to_tokens(equation)
    # Texte sind nie Variablen (Einheit in value(x, 'bar'), Stoffnamen)
    temp_eq = re.sub(r"'[^']*'|\"[^\"]*\"", ' ', temp_eq)

    # Entferne Funktionsnamen aus der Suche - NUR wenn sie als Funktionen verwendet werden
    # (d.h. mit Klammern dahinter), nicht wenn sie als Variablen verwendet werden
    for func in MATH_FUNCTIONS:
        # Entferne nur func(...) Aufrufe, nicht alleinstehende func
        temp_eq = re.sub(rf'\b{func}\s*\(', '(', temp_eq)

    for func in THERMO_FUNCTIONS:
        # Entferne nur func(...) Aufrufe, nicht alleinstehende func
        temp_eq = re.sub(rf'\b{func}\s*\(', '(', temp_eq, flags=re.IGNORECASE)

    for func in RADIATION_FUNCTIONS:
        # Entferne nur func(...) Aufrufe, nicht alleinstehende func
        temp_eq = re.sub(rf'\b{func}\s*\(', '(', temp_eq, flags=re.IGNORECASE)

    for func in HUMID_AIR_FUNCTIONS | EQUILIBRIUM_FUNCTIONS | HEAT_TRANSFER_FUNCTIONS:
        # Entferne nur func(...) Aufrufe, nicht alleinstehende func
        temp_eq = re.sub(rf'\b{func}\s*\(', '(', temp_eq, flags=re.IGNORECASE)

    # Zahlen sind keine Bezeichner: der Exponent von 1.E-3 bzw. 2.e5 zählte sonst als Variable E/e
    temp_eq = re.sub(r'(?<![\w.])(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?', ' ', temp_eq)

    # Finde alle Bezeichner (Variablen)
    # Variablen können Buchstaben, Zahlen und Unterstriche enthalten
    # aber nicht mit einer Zahl beginnen
    variables = set(re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\b', temp_eq))

    # Entferne Python-Keywords und mathematische Konstanten
    # NICHT die Funktionsnamen entfernen - sie können als Variablen verwendet werden
    # (z.B. cp = cv + R). Die Funktionsaufrufe wurden bereits oben aus temp_eq entfernt.
    # Aber pi und e sind Konstanten (keine Funktionen), daher hier filtern.
    python_keywords = {'and', 'or', 'not', 'True', 'False', 'None', 'log', 'log10'}
    math_constants = {'pi'}  # Mathematische Konstanten (keine Funktionen), e bleibt Variable

    variables -= python_keywords
    variables -= math_constants

    return variables


def _get_const_eval_context() -> dict:
    """
    Eval-Kontext für rein numerische Konstanten-Ausdrücke.
    Trigonometrie in GRAD - identisch für Pass 1 und Pass 2.
    """
    def _sin(x): return np.sin(np.radians(x))
    def _cos(x): return np.cos(np.radians(x))
    def _tan(x): return np.tan(np.radians(x))
    def _asin(x): return np.degrees(np.arcsin(x))
    def _acos(x): return np.degrees(np.arccos(x))
    def _atan(x): return np.degrees(np.arctan(x))

    return {
        'pi': np.pi,     # e ist eine normale Variable (Eulersche Zahl: exp(1)), auch hier
        'sin': _sin, 'cos': _cos, 'tan': _tan,
        'asin': _asin, 'acos': _acos, 'atan': _atan,
        'sqrt': np.sqrt, 'log': np.log, 'log10': np.log10,
        'exp': np.exp, 'abs': abs, 'sign': sign_function,
        'ceil': np.ceil, 'floor': np.floor, 'round': commercial_round,
        'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh,
        'max': max, 'min': min, 'IF': if_function,
        'value': unit_number, 'quantity': unit_quantity,
    }


_INVERSE_TRIG_CALL = re.compile(r'\b(?:asin|acos|atan)\s*\(')
_TRIG_CALL = re.compile(r'\b(?:sin|cos|tan)\s*\(')


_QUANTITY_CALL = re.compile(r'\bquantity\s*\(')


def _angle_dependent(expr: str) -> bool:
    """
    Darf ein Ausdruck ohne Variablen NICHT beim Einlesen zu einer Zahl ausgewertet werden?
    - asin(0.5): Zahl in Grad oder Winkelgröße je nach Verwendung (_angle_function_forms)
    - quantity(45, deg), quantity(20, °C): eine Größe MIT Einheit - als Zahl ginge die Einheit
      verloren (sin(b) rechnete 0.785 Grad, die Größe galt als dimensionslos)
    Die Zeile bleibt dann eine Gleichung wie mit einer Variablen als Argument; Einheiten-Ableitung
    und Winkel-Umschreibung behandeln sie wie jede andere.
    """
    return bool(_INVERSE_TRIG_CALL.search(expr) or _QUANTITY_CALL.search(expr))


def _eval_constant_expression(expr: str) -> Optional[float]:
    """
    Wertet einen rein numerischen Ausdruck aus (ohne Variablen).

    Args:
        expr: Ausdruck in Python-Syntax (bereits tokenisiert: ** statt ^, log statt ln)

    Returns:
        float-Wert oder None, wenn der Ausdruck nicht auswertbar ist
    """
    try:
        value = eval(expr, {"__builtins__": {}}, _get_const_eval_context())
        # Nur echte Zahlen - kein bool (aus Vergleichen wie "3 > 2"), keine Listen/Tupel
        if (isinstance(value, (int, float, np.floating)) and not isinstance(value, (bool, np.bool_))
                and np.isfinite(value)):
            return float(value)
    except Exception:
        pass
    return None


def _split_expression_with_unit(right: str) -> Optional[Tuple[float, str]]:
    """
    Trennt 'numerischer Ausdruck + Einheit', z.B. '10000/3600 kg/s'.

    Die Einheit muss als letztes, durch Leerzeichen getrenntes Token stehen
    und mit einem Buchstaben (oder °/µ) beginnen; der Rest muss ein rein
    numerischer Ausdruck sein. So wird 'x + 2' oder '2 * m' nie als
    Wert+Einheit fehlinterpretiert.

    Returns:
        (wert, einheit) oder None
    """
    if not UNITS_AVAILABLE:
        return None

    tokens = right.split()
    if len(tokens) < 2:
        return None

    unit_part = tokens[-1]
    expr_part = ' '.join(tokens[:-1]).strip()

    # Einheit muss mit Buchstabe/°/µ/% (oder 1/ für Kehrwerte) beginnen und darf kein Operator-Rest sein
    if not re.match(r'^(?:[a-zA-Z°µ\u03bc%‰Ω\u2126]|1/)', unit_part):
        return None
    # Ausdruck muss mindestens eine Ziffer enthalten
    if not re.search(r'\d', expr_part):
        return None

    # Einheit validieren (mit Dummy-Wert 1)
    try:
        _, unit_str = parse_value_with_unit(f"1 {unit_part}")
    except (ValueError, Exception):
        return None
    if not unit_str:
        return None

    # Ausdruck muss rein numerisch auswertbar sein
    expr_python = re.sub(r'\bln\b', 'log', expr_part.replace('^', '**'))
    expr_python = re.sub(r'\blg(?=\s*\()', 'log10', expr_python).replace('·', '*').replace('⋅', '*')
    value = _eval_constant_expression(expr_python)
    if value is None:
        return None

    return value, unit_str


# Namen, die in Gleichungen als Funktion aufgerufen werden dürfen
# (wie im Auswertungskontext des Solvers; Strahlungsfunktionen in beiden Schreibweisen)
CALLABLE_NAMES = (
    (MATH_FUNCTIONS - {'pi', 'ln'}) | {'log', 'log10'} | THERMO_FUNCTIONS
    | {'HumidAir', 'humidair'} | EQUILIBRIUM_FUNCTIONS
    | {'Eb', 'eb', 'Blackbody', 'blackbody', 'Blackbody_cumulative', 'blackbody_cumulative',
       'Wien', 'wien', 'Stefan_Boltzmann', 'stefan_boltzmann'}
    | {'Nusselt', 'nusselt', 'ViewFactor', 'viewfactor', 'Effectiveness', 'effectiveness',
       'CorrectionFactor', 'correctionfactor'}
)


def _python_to_display(text: str) -> str:
    """Python-Form einer Gleichung zurück in Eingabe-Schreibweise (für Meldungen)."""
    text = text.replace('**', '^')
    text = re.sub(r'\blog\(', 'ln(', text)
    # 'water' -> water, 'IG:N2' -> IG:N2, 'IG:Cr2O3(I\x27)' -> IG:Cr2O3(I'), 'IG:CH4|IG:O2' -> IG:CH4|IG:O2
    text = re.sub(r"'((?:[A-Za-z0-9_():+,.|-]|\\x27)+)'", lambda m: m.group(1).replace('\\x27', "'"), text)
    return unmangle(text)


def _excerpt(equation: str, offset: int) -> str:
    """Textausschnitt um eine Fundstelle (offset 0-basiert) in Eingabe-Schreibweise."""
    start = max(0, offset - 18)
    end = min(len(equation), offset + 18)
    # Nicht mitten in einem Bezeichner schneiden (z.B. "lo…" statt "ln(")
    while start > 0 and (equation[start - 1].isalnum() or equation[start - 1] == '_'):
        start -= 1
    while end < len(equation) and (equation[end].isalnum() or equation[end] == '_'):
        end += 1
    if equation[end:end + 1] == '(':
        end += 1
    # Texte (Stoffnamen 'IG:C8H18,isooctane') nicht zerschneiden
    for literal in re.finditer(r"'[^']*'|\"[^\"]*\"", equation):
        if literal.start() < start < literal.end():
            start = literal.start()
        if literal.start() < end < literal.end():
            end = literal.end()
    before = _python_to_display(equation[start:offset])
    after = _python_to_display(equation[offset:end])
    prefix = '…' if start > 0 else ''
    suffix = '…' if end < len(equation) else ''
    return f"{prefix}{before}▶{after}{suffix}"


# Anzahl der Positionsargumente der Funktionen (Signaturprüfung beim Einlesen)
_ONE_ARGUMENT = {'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh',
                 'exp', 'log', 'log10', 'sqrt', 'abs', 'sign', 'ceil', 'floor', 'round'}
_RADIATION_ARGS = {'eb': 2, 'blackbody': 3, 'blackbody_cumulative': 2, 'wien': 1, 'stefan_boltzmann': 1}


def _known_fluid(name: str) -> bool:
    """Ist der Name ein CoolProp-Fluid oder ein Kurzname (Groß-/Kleinschreibung egal)?"""
    try:
        from thermodynamics import FLUID_ALIASES, get_available_fluids
    except ImportError:
        return True
    if name.lower() in FLUID_ALIASES or any(c in name for c in ':&['):
        return True  # Kurzname bzw. CoolProp-Spezialsyntax (INCOMP::, Gemische)
    return name.lower() in {f.lower() for f in get_available_fluids()}


def _ideal_gas_species(fluid: str, where: str = ''):
    """Spezies zu 'IG:N2' (NASA-Datenbank), None ohne Präfix IG:; unbekannt/mehrdeutig -> Fehler."""
    try:
        from ideal_gas import species_part, find_species
    except ImportError:
        return None
    name = species_part(fluid)
    if name is None:
        return None
    try:
        return find_species(name)
    except ValueError as exc:
        raise EquationSyntaxError(f"{exc}{', ' + where if where else ''}") from None


def _check_call_signature(node, func_name: str, text: str, offset: int) -> None:
    """
    Prüft einen Funktionsaufruf gegen die Signatur der Funktion (generisch für
    alle Funktionen): Anzahl der Argumente, Fluid- und Eigenschaftsnamen,
    Parameternamen. Fehler werden sonst erst beim Lösen sichtbar - oder gar
    nicht ("keine numerische Lösung").
    """
    shown = func_name
    where = f"bei: {_excerpt(text, offset)}"
    n_args, keywords = len(node.args), [k.arg for k in node.keywords]
    lower = func_name.lower()

    if func_name in _ONE_ARGUMENT:
        if n_args != 1 or keywords:
            raise EquationSyntaxError(f"{_python_to_display(shown + '(')[:-1]}() erwartet genau 1 Argument, {where}")
        return
    if func_name in ('max', 'min'):
        if n_args < 2 or keywords:
            raise EquationSyntaxError(f"{func_name}() erwartet mindestens 2 Argumente, {where}")
        return
    if func_name in UNIT_VALUE_FUNCTIONS:
        unit = node.args[1] if n_args == 2 else None
        if (n_args != 2 or keywords or not isinstance(unit, ast_module().Constant)
                or not isinstance(unit.value, str)):
            raise EquationSyntaxError(
                f"{func_name}(x, Einheit) erwartet eine Größe bzw. Zahl und eine Einheit "
                f"(z.B. value(T_a, °C), quantity(20, °C)), {where}")
        return
    if func_name == 'IF':
        if n_args != 5 or keywords:
            raise EquationSyntaxError(
                f"IF(a, b, x, y, z) erwartet 5 Argumente (x für a < b, y für a = b, z für a > b), "
                f"gegeben {n_args}, {where}")
        return
    if lower in _RADIATION_ARGS:
        if n_args != _RADIATION_ARGS[lower] or keywords:
            raise EquationSyntaxError(
                f"{func_name}() erwartet {_RADIATION_ARGS[lower]} Argument(e), gegeben {n_args}, {where}")
        return

    first = node.args[0] if node.args else None
    first_text = first.value if isinstance(first, ast_module().Constant) and isinstance(first.value, str) else None

    if lower in THERMO_FUNCTIONS:
        from thermodynamics import INPUT_MAP as THERMO_INPUTS
        if n_args != 1 or first_text is None:
            raise EquationSyntaxError(f"{lower}(fluid, ...) braucht als erstes Argument den Stoff, {where}")
        species = _ideal_gas_species(first_text, where)
        if species is not None:
            from ideal_gas import call_error
            error = call_error(lower, species, keywords)
            if error:
                raise EquationSyntaxError(f"{error}, {where}")
            return
        if lower == 'molarmass':
            if not _known_fluid(first_text):
                raise EquationSyntaxError(f"Unbekanntes Fluid '{first_text}' (siehe Help > Fluid List), {where}")
            if keywords:
                raise EquationSyntaxError(f"molarmass(fluid) hat keine Zustandsgrößen (nur den Stoff), {where}")
            return
        if not _known_fluid(first_text):
            humid = (" - feuchte Luft: HumidAir(Eigenschaft, T=..., rh=..., p_tot=...)"
                     if first_text.lower() in ('airh2o', 'humidair', 'feuchteluft', 'moistair') else "")
            raise EquationSyntaxError(
                f"Unbekanntes Fluid '{first_text}' (siehe Help > Fluid List){humid}, {where}")
        bad = [k for k in keywords if k is None or k.lower() not in THERMO_INPUTS]
        if bad:
            raise EquationSyntaxError(
                f"{lower}(): unbekannter Parameter '{bad[0]}' (gültig: T, p, h, s, x, rho, d, u, v), {where}")
        if len(keywords) != 2:
            raise EquationSyntaxError(
                f"{lower}() braucht genau 2 Zustandsgrößen (z.B. T=..., p=...), gegeben {len(keywords)}, {where}")
        return

    if lower == 'equilibrium':
        texts = [a for a in node.args[:3] if isinstance(a, ast_module().Constant) and isinstance(a.value, str)]
        if n_args < 6 or len(texts) != 3 or keywords:
            raise EquationSyntaxError(
                f"equilibrium() wird aus der Anweisung EQUILIBRIUM erzeugt ({_EQUILIBRIUM_SYNTAX}), {where}")
        return

    if lower in HEAT_TRANSFER_FUNCTIONS:
        from heat_transfer import call_error as heat_transfer_error, family_name
        family = family_name(lower)
        if n_args != 1 or first_text is None or any(k is None for k in keywords):
            raise EquationSyntaxError(
                f"{family}(Anordnung, Name=Wert, ...) braucht als erstes Argument den Namen der Anordnung "
                f"und danach Schlüsselwörter - Auswahl mit Skizzen: Functions ▾ über dem Gleichungsblatt, {where}")
        error = heat_transfer_error(lower, first_text, keywords)
        if error:
            raise EquationSyntaxError(f"{error}, {where}")
        return

    if lower == 'humidair':
        from humid_air import OUTPUT_MAP as HA_OUTPUTS, INPUT_MAP as HA_INPUTS, display_names
        if n_args != 1 or first_text is None or first_text.lower() not in HA_OUTPUTS:
            raise EquationSyntaxError(
                f"HumidAir: unbekannte Eigenschaft '{first_text}' (gültig: "
                f"{display_names(HA_OUTPUTS)}), {where}")
        bad = [k for k in keywords if k is None or k.lower() not in HA_INPUTS]
        if bad:
            raise EquationSyntaxError(
                f"HumidAir(): unbekannter Parameter '{bad[0]}' (gültig: {display_names(HA_INPUTS)}), {where}")
        if len(keywords) != 3:
            raise EquationSyntaxError(
                f"HumidAir() braucht genau 3 Zustandsgrößen (z.B. T=..., rh=..., p_tot=...), "
                f"gegeben {len(keywords)}, {where}")


def ast_module():
    import ast
    return ast


def _allowed_nodes():
    import ast
    return (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load, ast.Constant,
            ast.keyword, ast.Tuple,  # Tuple: eigene Meldung (Dezimalkomma)
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
            ast.USub, ast.UAdd)


_ALLOWED_NODES = _allowed_nodes()
_UNSUPPORTED_NODES = {
    'List': "Wertelisten [..] nur als eigene Zeile 'x = [v1 v2 ...] Einheit' (Parameterstudie)",
    'Subscript': "Der Index einer Größe ist eine ganze Zahl ab 0 (x[3]); eine Laufvariable gibt es nur in "
                 "FOR i = 1:n ... END, eine Rechnung im Index nur mit ganzen Zahlen des Blatts (x[N-1] mit N = 10)",
    'Attribute': "Punkt-Zugriff (a.b) ist nicht erlaubt - Dezimalzahlen ohne Ziffer vor dem Punkt? (0.5 statt .5)",
    'Compare': "Vergleiche (<, >, ==) werden nicht unterstützt - Fallunterscheidung mit "
               "IF(a, b, x, y, z): x für a < b, y für a = b, z für a > b",
    'BoolOp': "Logische Verknüpfungen (and/or) werden nicht unterstützt",
    'IfExp': "if/else wird nicht unterstützt - Fallunterscheidung mit IF(a, b, x, y, z)",
    'Dict': "Ausdruck { } wird nicht unterstützt - Kommentare in {...} müssen geschlossen sein",
    'Set': "Ausdruck { } wird nicht unterstützt - Kommentare in {...} müssen geschlossen sein",
    'Lambda': "lambda als Funktion ist nicht erlaubt",
}
# Operatoren, die Python kennt, die Gleichungssprache aber nicht (Schreibweise für die Meldung)
_UNSUPPORTED_OPERATORS = {'BitAnd': '&', 'BitOr': '|', 'BitXor': '^', 'LShift': '<<', 'RShift': '>>',
                          'MatMult': '@', 'Invert': '~', 'Not': 'not'}


def _check_equation_syntax(left: str, right: str) -> None:
    """
    Prüft beide Seiten einer Gleichung (Python-Syntax) VOR dem Lösen - generisch
    über den Syntaxbaum, ohne Annahmen über die Form einzelner Gleichungen:
    - nicht parsebar (Syntaxfehler) -> Meldung mit Fundstelle
    - Aufruf von etwas, das keine Funktion ist (Variable, Zahl, Klammer-
      ausdruck vor '(') -> Meldung mit Fundstelle
    Die Zeilennummer ergänzt parse_equations.
    """
    import ast
    for side in (left, right):
        try:
            tree = ast.parse(side.strip(), mode='eval')
        except SyntaxError as exc:
            text = side.strip()
            offset = min(len(text), max(0, (exc.offset or 1) - 1))
            hint = (" - Dezimalkomma? Dezimalzahlen mit Punkt schreiben (0.71 statt 0,71)"
                    if re.search(r'\d,\d', text) else "")
            if not hint and re.search(r'[-+*/^(,=]\s*$', text):
                # Zeile endet mit einem Operator: Fortsetzung nur mit '...' oder in einer offenen Klammer
                hint = _CONTINUATION_HINT
            if not hint and CONTINUATION_MARK in text:
                hint = (" - '...' setzt eine Zeile in der nächsten fort und steht nur am Zeilenende "
                        "(dahinter höchstens ein Kommentar)")
            raise EquationSyntaxError(
                f"Syntaxfehler ({exc.msg}) bei: {_excerpt(text, offset)}{hint}") from None

        text = side.strip()
        encoded = text.encode('utf-8')

        def position(node, end=False):
            offset = node.end_col_offset if end else node.col_offset
            return len(encoded[:offset].decode('utf-8', errors='ignore'))

        for node in ast.walk(tree):
            # Positivliste der erlaubten Ausdrucksformen: alles andere ist in der
            # Gleichungssprache nicht vorgesehen (und wird so auch nie an eval übergeben)
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Constant):
                # Eckige Klammern direkt nach einer Zahl: kein Index möglich -
                # Einheit in eckigen Klammern "1 [kg/s]"
                raise EquationSyntaxError(
                    f"Eckige Klammern nach einer Zahl - Einheiten ohne Klammern schreiben "
                    f"(1 kg/s statt 1 [kg/s]); Wertelisten als eigene Zeile x = [1 2 3] Einheit, "
                    f"bei: {_excerpt(text, position(node.slice) - 1)}")
            if isinstance(node, (ast.BinOp, ast.UnaryOp)) and not isinstance(node.op, _ALLOWED_NODES):
                # Operator-Knoten tragen keine Position: Fundstelle aus dem Ausdruck (bei a & b
                # hinter dem linken Operanden)
                symbol = _UNSUPPORTED_OPERATORS.get(type(node.op).__name__, type(node.op).__name__)
                where = position(node)
                if isinstance(node, ast.BinOp):
                    found = text.find(symbol, position(node.left, end=True))
                    where = found if found >= 0 else position(node.left, end=True)
                raise EquationSyntaxError(
                    f"Operator '{symbol}' wird nicht unterstützt - erlaubt sind + - * / ^ und "
                    f"Funktionen wie abs(x), bei: {_excerpt(text, where)}")
            if not isinstance(node, _ALLOWED_NODES):
                raise EquationSyntaxError(
                    f"{_UNSUPPORTED_NODES.get(type(node).__name__, 'Nicht unterstützter Ausdruck')}, "
                    f"bei: {_excerpt(text, position(node))}")
            if isinstance(node, ast.Constant) and node.value is Ellipsis:
                # drei Punkte mitten in der Zeile bzw. am Ende der letzten Zeile des Blatts
                raise EquationSyntaxError(
                    f"'...' setzt eine Zeile in der nächsten fort und steht nur am Zeilenende (dahinter "
                    f"höchstens ein Kommentar; es muss eine Zeile folgen), bei: {_excerpt(text, position(node))}")
            if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, str)):
                raise EquationSyntaxError(f"Nicht unterstützter Wert, bei: {_excerpt(text, position(node))}")
            if isinstance(node, ast.Constant) and isinstance(node.value, float) and np.isinf(node.value):
                raise EquationSyntaxError(f"{_NUMBER_RANGE}, bei: {_excerpt(text, position(node))}")
            # Komma außerhalb eines Funktionsaufrufs: in Gleichungen nie sinnvoll
            # (meist Dezimalkomma: "0,71" ergibt sonst stillschweigend ein Tupel)
            if isinstance(node, ast.Tuple):
                raise EquationSyntaxError(
                    f"Komma außerhalb eines Funktionsaufrufs - Dezimalkomma? Dezimalzahlen mit "
                    f"Punkt schreiben (0.71 statt 0,71), bei: {_excerpt(text, position(node))}")
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in CALLABLE_NAMES:
                _check_call_signature(node, func.id, text, position(node))
                continue
            # Fundstelle: erste '(' nach dem aufgerufenen Ausdruck (AST-Offsets sind UTF-8-Bytes)
            func_end = len(encoded[:func.end_col_offset].decode('utf-8', errors='ignore'))
            paren = text.find('(', func_end)
            func_text = ast.get_source_segment(text, func) or ''
            name = unmangle(func.id) if isinstance(func, ast.Name) else _python_to_display(func_text)
            known = name.lower() if name.lower() in CALLABLE_NAMES else ''
            reason = (f"Funktionsnamen klein schreiben: {'ln' if known == 'log' else known}(...)" if known
                      else "vor '(' fehlt ein Operator oder der Funktionsname ist falsch")
            raise EquationSyntaxError(
                f"'{name}' ist keine Funktion - {reason}, bei: "
                f"{_excerpt(text, paren if paren >= 0 else func_end)}")


_CONTINUATION_HINT = (" - eine Gleichung geht nur mit '...' am Zeilenende oder in einer offenen Klammer in der "
                      "nächsten Zeile weiter: x = a + b ... ⏎ + c bzw. x = (a + b ⏎ + c)")
_CONTINUES_AFTER = ('(', ',', '+', '-', '*', '/', '^', '·')
_CONTINUES_BEFORE = (')', ',', '+', '-', '*', '/', '^', '·')


def _join_bracket_lines(lines: List[str], spans: Optional[Dict[int, int]] = None) -> List[str]:
    """
    Fügt eine über mehrere Zeilen gehende Werteliste "x = [ ... ]" zu einer
    Zeile zusammen (z.B. eine aus Excel eingefügte Spalte), ebenso eine Gleichung,
    die in einer offenen Klammer weitergeht (wie in Python), wenn die Zeile mit
    '(', ',' oder einem Operator endet bzw. die nächste damit beginnt:
        y = IF(a, 1, 10,
               20, 30)
    Eine vergessene ')' ohne solche Fortsetzung bleibt ein Fehler dieser Zeile.
    Die verbrauchten Zeilen werden zu Leerzeilen, damit die Zeilennummern erhalten
    bleiben; spans erhält {erste Zeile: letzte Zeile} (Indizes ab 0).
    """
    result = list(lines)
    i = 0
    while i < len(result):
        line = result[i]
        if line.count('[') > line.count(']') and '=' in line:
            j = i
            joined = line
            while joined.count('[') > joined.count(']') and j + 1 < len(result):
                j += 1
                joined += ' ' + result[j]
                result[j] = ''
            result[i] = joined
            if spans is not None and j > i:
                spans[i] = j
            i = j
        elif line.count('(') > line.count(')') and '=' in line:
            j, joined = i, line
            while (joined.count('(') > joined.count(')') and j + 1 < len(result)
                   and (joined.rstrip().endswith(_CONTINUES_AFTER)
                        or result[j + 1].lstrip().startswith(_CONTINUES_BEFORE))):
                j += 1
                joined += ' ' + result[j].strip()
            if j > i and joined.count('(') == joined.count(')'):
                result[i] = joined
                for k in range(i + 1, j + 1):
                    result[k] = ''
                if spans is not None:
                    spans[i] = j
                i = j
        i += 1
    return result


def _split_at_equals(line: str) -> List[str]:
    """
    Teilt eine Zeile am Gleichheitszeichen auf oberster Ebene - nicht an einem '=' in einer
    Klammer: enthalpy(water, T=T_1, p=p_1) = h_1 -> ['enthalpy(water, T=T_1, p=p_1) ', ' h_1'].
    Ohne solches '=' die ganze Zeile.
    """
    depth = 0
    for index, char in enumerate(line):
        if char in '([{':
            depth += 1
        elif char in ')]}':
            depth -= 1
        elif char == '=' and depth == 0:
            return [line[:index], line[index + 1:]]
    return [line]


def _mangle_line(line: str) -> str:
    """
    Wendet mangle_keywords() auf eine Eingabezeile an - aber nicht auf eine
    Einheit auf der rechten Seite ("d = 2 in" bleibt, "in" ist dort Zoll).
    """
    if '=' not in line:
        return mangle_keywords(line)
    parts = _split_at_equals(line)
    if len(parts) != 2:
        return mangle_keywords(line)
    left, right = parts
    right_stripped = right.strip()
    keep_right = False
    if UNITS_AVAILABLE and right_stripped:
        try:
            _, unit_str = parse_value_with_unit(right_stripped)
            keep_right = bool(unit_str)
        except ValueError:
            pass
        if not keep_right:
            keep_right = (_split_expression_with_unit(right_stripped) is not None or
                          is_vector_assignment(line, parse_units=True)[0])
    return mangle_keywords(left) + '=' + (right if keep_right else mangle_keywords(right))


def parse_equations(text: str, parse_units: bool = True) -> Tuple[List[str], Set[str], dict, dict, dict, dict]:
    """
    Parst den Eingabetext (siehe _parse_equations). Einlesefehler (Syntax,
    unbekannte/unpassende Einheit) werden mit der Zeilennummer ergänzt.
    """
    position = [0]
    text, origin = prepare_sheet(text)
    # EQUILIBRIUM: die Zeilen der Anweisung werden Leerzeilen (Nummern bleiben), die erzeugten
    # Gleichungen (eine je Austrittsstoff) kommen ans Ende; ihre Fehler nennen die Anweisungszeile
    statements = parse_equilibria(text)
    statement_line: Dict[int, int] = {}
    if statements:
        lines = text.split('\n')
        blank = {j for statement in statements for j in statement.lines}
        generated = []
        for statement in statements:
            for equation, (name, var) in zip(statement.equations(), statement.outputs):
                statement_line[len(lines) + len(generated) + 1] = statement.line
                generated.append(equation)
                if len(_EQUILIBRIUM_LABELS) > 5000:
                    _EQUILIBRIUM_LABELS.clear()
                for form in {equation.strip(), mangle_keywords(equation).strip()}:
                    _EQUILIBRIUM_LABELS[form] = statement.display(name, var)
        # Kommentare der Anweisungszeilen bleiben stehen: ein mehrzeiliger Kommentar, der in einer
        # Anweisungszeile beginnt oder endet, bliebe sonst ohne seine öffnende/schließende Klammer
        comments = _comments_only(text).split('\n')
        text = ('\n'.join(comments[j] if j in blank else line for j, line in enumerate(lines))
                + '\n' + '\n'.join(generated))
    try:
        result = _parse_equations(text, parse_units, position)
    except (EquationSyntaxError, UnknownUnitError) as exc:
        line, label = origin.get(position[0], (position[0], ''))     # aus einer Schleife bzw. Feld-Zuweisung
        line = statement_line.get(position[0], line)
        raise type(exc)(f"Zeile {line}{f' ({label})' if label else ''}: {exc}") from None
    return _angle_function_forms(text, *result)


def declared_angle_exponents(text: str, initial_values: dict, sweep_vars: dict,
                             unit_values: dict) -> Dict[str, int]:
    """
    Winkel-Exponent der vorgegebenen Größen aus ihrer Einheit (deg, rad -> 1, rad/s -> 1, m -> 0):
    Konstanten, Parameterstudien/Wertelisten, Grenzen von VARY und Startwerte mit Einheit.
    Ohne Einheit vorgegeben: 0 (Zahl - in sin/cos/tan Grad).
    """
    if not UNITS_AVAILABLE:
        return {}
    from units import angle_exponent
    declared = {name: 0 for name in list(initial_values) + list(sweep_vars)}
    sources = dict(unit_values)
    try:
        for goal in parse_optimization(text):
            for name in goal.names:
                declared.setdefault(name, 0)
            sources.update(goal.unit_values)
        for name, unit_value in start_value_units(text).items():
            sources.setdefault(name, unit_value)
    except Exception:
        pass                    # Fehler meldet das Einlesen der Anweisung bzw. der Startwerte
    for name, unit_value in sources.items():
        declared[name] = angle_exponent(getattr(unit_value, 'original_unit', '') or '')
    return declared


def _angle_function_forms(text, equations, variables, initial_values, sweep_vars,
                          original_equations, unit_values):
    """
    Winkel sind intern SI (rad); sin/cos/tan rechnen mit Zahlen in Grad (sin(30) = 0.5). Einer
    Winkelgröße (Einheit mit Winkel, auch berechnet: phi = omega*t) übergibt die Gleichung den
    Zahlenwert in Grad: sin(phi) -> sin(value(phi, 'deg')); asin/acos/atan liefern für eine
    Winkelgröße quantity(asin(z), 'deg') (unit_constraints.angle_function_forms).
    """
    declared = declared_angle_exponents(text, initial_values, sweep_vars, unit_values)
    if any(declared.values()) or any('value(' in eq or 'quantity(' in eq for eq in equations):
        from unit_constraints import angle_function_forms
        forms = angle_function_forms(equations, declared)
        if forms:
            equations = [forms.get(eq, eq) for eq in equations]
            original_equations = {forms.get(eq, eq): line for eq, line in original_equations.items()}
    return equations, variables, initial_values, sweep_vars, original_equations, unit_values


def _check_ascii_names(line: str) -> None:
    """
    Namen dürfen nur a-z, A-Z, 0-9 und _ enthalten. Griechische Buchstaben oder Umlaute
    (Φ, η, Q_wärme) würden sonst stillschweigend aus den Gleichungen fallen bzw. zu
    irreführenden Meldungen führen - Einheiten mit solchen Zeichen (µm) sind erlaubt.
    """
    for match in re.finditer(r'[^\W\d]\w*', line):
        token = match.group(0)
        if not any(ch.isalpha() and ord(ch) > 127 for ch in token):
            continue
        if UNITS_AVAILABLE:
            try:
                unit_affine(token)
                continue                      # Einheit (µm, µs, ...)
            except Exception:
                pass
        raise EquationSyntaxError(
            f"Name '{token}' enthält Zeichen außerhalb von a-z, A-Z, 0-9 und _ - griechische "
            f"Buchstaben ausschreiben (Phi, eta, lambda), Umlaute als ae, oe, ue, ss "
            f"(bei: {_excerpt(line.strip(), max(0, match.start() - (len(line) - len(line.lstrip()))))})")


def _parse_equations(text: str, parse_units: bool, position: List[int]
                     ) -> Tuple[List[str], Set[str], dict, dict, dict, dict]:
    """
    Parst den Eingabetext und extrahiert Gleichungen und Variablen.

    Unterstützt Einheiten-Syntax: T = 15°C, m = 10g, h = 2500kJ/kg

    Args:
        text: Der zu parsende Text
        parse_units: Wenn True, werden Einheiten erkannt und verarbeitet

    Returns:
        equations: Liste von Gleichungen in Python-Syntax (als f(x) = 0 Form)
        variables: Set aller gefundenen Variablen (ohne Sweep-Variable)
        initial_values: Dict mit vorgegebenen Werten
        sweep_vars: Dict mit Vektor-Variablen {name: numpy.array}
        original_equations: Dict Mapping parsed -> original für Anzeige
        unit_values: Dict mit Einheiten-Informationen {var_name: UnitValue}
    """
    # Speichere Original-Text vor Kommentar-Entfernung für Mapping
    original_text = text

    # Entferne Kommentare (Zeilenumbrüche bleiben erhalten -> Zeilen bleiben synchron)
    text = remove_comments(text)
    # Optimierungsanweisungen (MINIMIZE/MAXIMIZE ... VARY ...) sind keine Gleichungen -
    # parse_optimization liest sie; hier werden sie zu Leerzeilen (Nummern bleiben)
    raw_lines = text.split('\n')
    for _, used in _optimization_line_groups(raw_lines):
        for j in used:
            raw_lines[j] = ''
    # ebenso die Bezugszustände (REFERENCE R717 IIR, parse_reference_states)
    raw_lines = ['' if _REFERENCE_PATTERN.match(line) else line for line in raw_lines]
    text = '\n'.join(raw_lines)

    # Teile in Zeilen auf; Python-Schlüsselwörter als Variablennamen intern
    # umbenennen (lambda -> _kw_lambda), auch in den Originalzeilen, damit die
    # Einheiten-Analyse dieselben Namen sieht. Anzeige: display_name()/unmangle()
    spans: Dict[int, int] = {}
    lines = []
    for line_index, line in enumerate(_join_bracket_lines(text.split('\n'), spans)):
        position[0] = line_index + 1        # eine fehlerhafte Parameterstudie meldet sich hier
        lines.append(_mangle_line(line))
    original_lines = [mangle_keywords(line) for line in original_text.split('\n')]
    for first, last in spans.items():      # mehrzeilige Gleichung: Original ebenso zusammen
        original_lines[first] = ' '.join(line.strip() for line in original_lines[first:last + 1])
    for line_index, line in enumerate(lines):
        position[0] = line_index + 1
        if '#' in line:
            unknown = _CONSTANT_PATTERN.search(line)
            if unknown:
                # name# ist die Schreibweise der Konstanten des Programms (sigma#, g#, R#)
                similar = [n for n in CONSTANTS if n.lower() == unknown.group(1).lower()]
                hint = f" - gemeint {similar[0]}{CONSTANT_MARKER}?" if similar else ""
                raise EquationSyntaxError(
                    f"Unbekannte Konstante '{unmangle(unknown.group(0))}'{hint} (vorhanden: {names_text()}; "
                    f"'#' ist kein Kommentarzeichen)")
            # Python verwirft beim Auswerten alles ab '#'; das letzte Wort dahinter galt dann als
            # Einheit (m = 5 # Masse in g -> 5 g) bzw. die Wörter als Unbekannte
            raise EquationSyntaxError(
                f"'#' ist kein Kommentarzeichen - Kommentare in {{...}} oder \"...\" setzen "
                f"(bei: {_excerpt(unmangle(line).strip(), unmangle(line).strip().index('#'))})")
        _check_ascii_names(line)

    equations = []
    all_variables = set()
    initial_values = {}
    sweep_vars = {}  # Vektor-Variablen für Parameterstudien
    original_equations = {}  # Mapping: parsed -> original
    unit_values = {}  # Einheiten-Informationen für Variablen

    # ZWEI-PASS-ANSATZ: Erst alle Konstanten identifizieren, dann Gleichungen verarbeiten
    # Dies ist notwendig, da Konstanten nach Gleichungen definiert sein können
    # z.B. "RWZ = (T-T0)/(T1-T0)" gefolgt von "RWZ = 0.75"

    # Pass 1: Identifiziere alle Konstanten (direkte Zuweisungen)
    pre_constants = set()
    for line_index, line in enumerate(lines):
        position[0] = line_index + 1
        line = line.strip()
        if not line or '=' not in line:
            continue
        # Prüfe auf Vektor-Zuweisung (kein Konstant)
        is_vec, var_name, _, _ = is_vector_assignment(line, parse_units=parse_units)
        if is_vec:
            continue
        parts = line.split('=', 1)
        if len(parts) != 2:
            continue
        left = parts[0].strip()
        right = parts[1].strip()
        # Prüfe ob links eine einzelne Variable steht
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', left):
            continue
        var_name = left
        # Prüfe ob rechts eine Zahl, Zahl mit Einheit oder rein numerischer Ausdruck ist
        # Zahl mit Einheit
        if UNITS_AVAILABLE:
            try:
                magnitude, unit_str = parse_value_with_unit(right)
                if unit_str:
                    pre_constants.add(var_name)
                    continue
            except ValueError:
                pass
            # Numerischer Ausdruck mit Einheit (z.B. "10000/3600 kg/s")
            if _split_expression_with_unit(right) is not None:
                pre_constants.add(var_name)
                continue
        # Reine Zahl (inf, nan sind Namen)
        if _DECIMAL_NUMBER.fullmatch(right):
            pre_constants.add(var_name)
            continue
        # Numerischer Ausdruck (ohne Variablen)
        # Gleicher Eval-Kontext wie Pass 2, damit beide Pässe konsistent erkennen
        right_tokenized = tokenize_equation(right)
        vars_in_right = extract_variables(right_tokenized)
        if (not vars_in_right and not _angle_dependent(right_tokenized)
                and _eval_constant_expression(right_tokenized) is not None):
            pre_constants.add(var_name)

    def _repeated_assignment(var_name: str, value: float, magnitude: Optional[float] = None,
                             unit_str: str = '') -> bool:
        """
        Zweite Vorgabe derselben Größe (x = 5 ... x = 3): nicht still überschreiben, sondern als
        Prüfgleichung aufnehmen - gleiche Werte sind zulässig, verschiedene meldet die
        Widerspruchsprüfung mit der Zeile. Mit Einheit als quantity(Zahl, Einheit): die
        Einheiten-Ableitung sieht dann dieselbe Größe wie in der ersten Vorgabe (T = 20 °C zweimal
        ist Temperatur = Temperatur, keine Summe aus einer Temperatur und einer bloßen Zahl).
        """
        if var_name in sweep_vars:
            raise EquationSyntaxError(f"'{display_name(var_name)}' ist bereits eine Parameterstudie/"
                                      f"Werteliste - eine Größe nur einmal vorgeben")
        if var_name not in initial_values:
            return False
        if unit_str and magnitude is not None:
            equation = f"({var_name}) - (quantity({float(magnitude)!r}, {unit_str.strip()!r}))"
        else:
            equation = f"({var_name}) - ({value!r})"
        equations.append(equation)
        original_equations[equation] = original_line
        return True

    # Pass 2: Normale Verarbeitung
    for i, line in enumerate(lines):
        position[0] = i + 1
        line = line.strip()

        # Hole Original-Zeile (mit Kommentaren, falls vorhanden)
        original_line = original_lines[i].strip() if i < len(original_lines) else line

        # Überspringe leere Zeilen
        if not line:
            continue

        # Jede Zeile außer Kommentaren und Anweisungen ist eine Gleichung - eine Zeile ohne '='
        # (Tippfehler im Schlüsselwort: REFERENZ R717 IIR, Ausdruck ohne '=') fiele sonst still weg;
        # ebenso ein '=' nur in einem Aufruf (Fortsetzung '+ enthalpy(water, T=T_1, p=p_1)' ohne Klammer)
        if len(_split_at_equals(line)) != 2:
            continuation = _CONTINUATION_HINT if line.startswith(_CONTINUES_BEFORE) else ""
            raise EquationSyntaxError(
                f"'{unmangle(line)[:60]}' ist keine Gleichung (kein '='){continuation} - Text als "
                f"Kommentar in {{...}} oder \"...\" setzen; Anweisungen: REFERENCE, MINIMIZE, MAXIMIZE, EQUILIBRIUM")

        # Prüfe auf Vektor-Zuweisung (z.B. T = 0:10:100 oder T = 0:10:100 °C)
        is_vec, var_name, vec_str, vec_unit = is_vector_assignment(line, parse_units=parse_units)
        if is_vec:
            try:
                vec_array = parse_vector(vec_str)
            except VectorSyntaxError as exc:
                raise EquationSyntaxError(str(exc)) from None
            # Prüfe ob Vektor erfolgreich geparst wurde
            if vec_array is None:
                continue
            _reject_constant_assignment(var_name)
            if var_name in sweep_vars or var_name in initial_values:
                raise EquationSyntaxError(f"'{display_name(var_name)}' ist bereits vorgegeben - "
                                          f"eine Größe nur einmal vorgeben")
            # Wenn Einheit angegeben: Konvertiere zu Standard-Berechnungseinheit
            if vec_unit and UNITS_AVAILABLE:
                try:
                    from units import UnitValue
                    # Konvertiere IMMER elementweise: nur so werden Offset-Einheiten
                    # (°C -> K: +273.15) korrekt behandelt. Ein multiplikativer
                    # Faktor wäre bei 20:10:50 °C für alle Werte außer dem ersten falsch.
                    calc_values = np.array([
                        unit_value_strict(float(v), vec_unit, line).calc_value
                        for v in vec_array
                    ])
                    sweep_vars[var_name] = calc_values
                    # Speichere UnitValue für Anzeige (erster Wert)
                    unit_values[var_name] = UnitValue.from_input(float(vec_array[0]), vec_unit)
                except UnknownUnitError:
                    raise
                except Exception as exc:
                    # nie unumgerechnet weiterrechnen
                    raise EquationSyntaxError(f"Einheit '{vec_unit}' lässt sich nicht umrechnen ({exc})") from None
            else:
                sweep_vars[var_name] = vec_array
            # Variable NICHT zu all_variables hinzufügen (wird separat behandelt)
            continue

        # Behandle == als Vergleich (falls jemand das schreibt)
        if '==' in line:
            line = line.replace('==', '=')

        # Teile beim '=' auf oberster Ebene (nicht T= in einem Funktionsaufruf links)
        parts = _split_at_equals(line)
        if len(parts) != 2:
            continue

        left = parts[0].strip()
        right = parts[1].strip()

        # FRÜHE PRÜFUNG: Ist links eine einzelne Variable und rechts ein Wert mit Einheit?
        # Dies muss VOR tokenize_equation passieren, da Einheiten sonst falsch geparst werden
        if UNITS_AVAILABLE and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', left):
            try:
                from units import UnitValue
                magnitude, unit_str = None, ''
                try:
                    magnitude, unit_str = parse_value_with_unit(right)
                except ValueError:
                    pass
                if not unit_str:
                    # Numerischer Ausdruck mit Einheit (z.B. "10000/3600 kg/s")
                    expr_unit = _split_expression_with_unit(right)
                    if expr_unit is not None:
                        magnitude, unit_str = expr_unit
                if unit_str and magnitude is not None:
                    # Wert mit Einheit gefunden (z.B. "15°C", "10g", "10000/3600 kg/s")
                    var_name = left
                    _reject_constant_assignment(var_name)

                    # °C/°F sind immer absolute Temperaturen (mit Offset), unabhängig vom
                    # Namen; Temperaturdifferenzen werden in K angegeben (kein Offset)
                    # Unbekannte Einheit -> UnknownUnitError (kein ValueError,
                    # wird also unten NICHT verschluckt)
                    unit_value = unit_value_strict(magnitude, unit_str, line)
                    if not np.isfinite(unit_value.calc_value):
                        raise EquationSyntaxError(f"'{unmangle(line)[:60]}': {_NUMBER_RANGE}")
                    # Verwende calc_value für Berechnungen (konvertiert zu Standard-Einheit)
                    # z.B. 10 kg/h → 0.00278 kg/s, 20 °C → 293.15 K
                    if _repeated_assignment(var_name, unit_value.calc_value, magnitude, unit_str):
                        continue
                    initial_values[var_name] = unit_value.calc_value

                    # Speichere Einheiten-Info nur wenn parse_units aktiviert
                    if parse_units:
                        unit_values[var_name] = unit_value
                    continue
            except ValueError:
                pass  # Kein gültiger Wert mit Einheit, normale Verarbeitung

        # Konvertiere zu Python-Syntax
        left = tokenize_equation(left)
        right = tokenize_equation(right)

        # Extrahiere Variablen
        vars_left = extract_variables(left)
        vars_right = extract_variables(right)

        # Prüfe ob es eine direkte Zuweisung ist (z.B. T1 = 300 oder m = 10000/3600)
        # WICHTIG: Links muss ein REINER Variablenname stehen (wie in Pass 1).
        # "x + 5 = 2", "sin(alpha) = 0.5" oder "x^2 = 9" sind GLEICHUNGEN,
        # keine Zuweisungen - sonst würde z.B. alpha = 0.5 statt 30 gesetzt!
        # asin/acos/atan: Ergebnis Zahl in Grad oder Winkelgröße je nach Verwendung (siehe
        # _angle_dependent) - daher eine Gleichung wie mit einer Variablen als Argument
        if (re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', left) and len(vars_right) == 0
                and not _angle_dependent(right)):
            var_name = left

            # Versuche als einfache Zahl
            try:
                value = float(right)
            except ValueError:
                # Versuche als arithmetischen Ausdruck auszuwerten
                # (Trigonometrie in GRAD, gleicher Kontext wie Pass 1)
                value = _eval_constant_expression(right)
            if value is not None and not np.isfinite(value):
                # 1e400 wäre als Vorgabe inf (früher: "cannot convert float infinity to integer")
                raise EquationSyntaxError(f"'{unmangle(line)[:60]}': {_NUMBER_RANGE}")
            if value is not None:
                _reject_constant_assignment(var_name)
            if value is not None:
                if not _repeated_assignment(var_name, value):
                    initial_values[var_name] = value
                continue

        # Füge Variablen hinzu (nur wenn keine direkte Zuweisung)
        # WICHTIG: Entferne vor-identifizierte Konstanten (aus Pass 1)
        all_vars = vars_left | vars_right
        all_vars -= pre_constants  # Konstanten nie als Variablen zählen
        all_variables |= all_vars

        # Erstelle Gleichung in der Form: left - right = 0
        _check_equation_syntax(left, right)
        if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', right) and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', left):
            # f(T) = h wird gelöst wie h = f(T): steht nur rechts ein einzelner Name, kommt er intern
            # nach links (direkte Auswertung, Tearing und Mehrfach-Tearing erkennen "Name = Ausdruck").
            # Sonst hinge die Lösbarkeit von der Schreibweise ab; Anzeige und Meldungen nennen
            # weiter die Zeile, wie sie im Blatt steht
            left, right = right, left
        equation = f"({left}) - ({right})"
        equations.append(equation)

        # Speichere Original-Zeile für Anzeige
        original_equations[equation] = original_line

    # Entferne Sweep-Variablen aus der Variablenliste (sie sind keine Unbekannten)
    all_variables -= set(sweep_vars.keys())

    # Konstanten des Programms (sigma#, intern _cn_sigma), die in den Gleichungen vorkommen: Vorgaben
    # mit SI-Wert und Einheit - für Solver, Einheiten-Ableitung und Anzeige gewöhnliche gegebene Größen
    for name, constant in CONSTANTS.items():
        key = CONSTANT_PREFIX + name
        if not any(re.search(r'\b' + re.escape(key) + r'\b', equation) for equation in equations):
            continue
        initial_values[key] = constant.value
        if parse_units and UNITS_AVAILABLE and constant.unit:
            unit_values[key] = unit_value_strict(constant.value, constant.unit)

    # Entferne Konstanten aus der Variablenliste (sie sind keine Unbekannten)
    all_variables -= set(initial_values.keys())

    return equations, all_variables, initial_values, sweep_vars, original_equations, unit_values


# ---------------------------------------------------------------------------
# Startwerte im Blatt: Kommentarblock {$Startwerte ... $} (Solve > Initial Values
# schreibt ihn, beim Lösen wird er gelesen). Als Kommentar stört er weder das
# Gleichungssystem noch ältere Programmversionen und bleibt beim Speichern,
# Kopieren und Weitergeben des Blatts erhalten.
# ---------------------------------------------------------------------------
START_VALUES_KEYWORD = '$Startwerte'
_START_BLOCK_PATTERN = re.compile(r'\{\s*\$\s*Startwerte\b', re.IGNORECASE)


def find_start_values_block(text: str) -> Optional[Tuple[int, Optional[int]]]:
    """
    Zeichenbereich [start, end) des Startwerte-Blocks einschließlich der
    Klammern, end = None bei fehlender schließender Klammer. None ohne Block.
    Gesucht wird nur auf oberster Ebene (nicht in anderen Kommentaren).
    """
    if not _START_BLOCK_PATTERN.search(text):
        return None
    depth, start, in_quote = 0, None, False
    for i, char in enumerate(text):
        if in_quote:
            in_quote = char != '"'
        elif char == '"' and depth == 0:
            in_quote = True
        elif char == '{':
            if depth == 0 and _START_BLOCK_PATTERN.match(text, i):
                start = i
            depth += 1
        elif char == '}' and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                return start, i + 1
    return (start, None) if start is not None else None


def _single_assignment(line: str):
    """
    Wertet eine einzelne Zuweisung 'Name = Wert [Einheit]' genau wie im Blatt aus
    (Einheit -> SI; °C/°F immer absolut, Differenzen in K - unabhängig vom Namen).
    Liefert (interner Name, SI-Wert, UnitValue oder None) bzw. None, wenn die
    Zeile keine solche Zuweisung ist. Einlesefehler werden weitergereicht.
    """
    equations, _, constants, sweeps, _, unit_values = _parse_equations(line, True, [0])
    if len(constants) != 1 or equations or sweeps:
        return None
    name, value = next(iter(constants.items()))
    return name, value, unit_values.get(name)


def parse_start_value(line: str) -> Tuple[str, float]:
    """
    Liest einen Startwert 'Name = Wert [Einheit]' (wie eine Zuweisung im Blatt:
    T_2 = 15 °C, p = 2 bar, x = 0.5). Liefert (interner Name, SI-Wert).
    """
    try:
        result = _single_assignment(line)
    except (EquationSyntaxError, UnknownUnitError) as exc:
        raise type(exc)(f"{exc} (Startwert: {line.strip()})") from None
    if result is None:
        raise EquationSyntaxError(
            f"Startwert als 'Name = Wert Einheit' angeben (z.B. T_2 = 15 °C), nicht: {line.strip()}")
    return result[0], result[1]


def parse_start_values(text: str) -> Dict[str, float]:
    """
    Startwerte aus dem Block {$Startwerte ... $} des Blatts {Name: SI-Wert}.
    Eine Angabe je Zeile (oder durch ';' getrennt); Fehler mit Zeilennummer.
    """
    return {name: value for name, (value, _) in start_value_entries(text).items()}


def start_value_entries(text: str) -> Dict[str, Tuple[float, str]]:
    """Wie parse_start_values, je Name zusätzlich die Angabe im Blatt ('T_2 = 15 °C')."""
    span = find_start_values_block(text)
    if span is None:
        return {}
    start, end = span
    first_line = text.count('\n', 0, start) + 1
    if end is None:
        raise EquationSyntaxError(
            f"Zeile {first_line}: Startwerte-Block nicht geschlossen - am Ende '$}}' ergänzen")
    header = _START_BLOCK_PATTERN.match(text, start)
    inner = remove_comments(text[header.end():end - 1])
    inner = re.sub(r'\$\s*$', '', inner)  # '$' vor der schließenden Klammer
    values = {}
    for offset, line in enumerate(inner.split('\n')):
        for part in line.split(';'):
            if not part.strip():
                continue
            try:
                name, value = parse_start_value(part)
            except (EquationSyntaxError, UnknownUnitError) as exc:
                raise type(exc)(f"Zeile {first_line + offset}: {exc}") from None
            values[name] = (value, part.strip())
    return values


def start_value_units(text: str) -> Dict[str, object]:
    """
    Einheiten der mit Einheit angegebenen Startwerte {Name: UnitValue}. Sie gelten auch
    als Einheitenangabe für berechnete Größen, deren Einheit aus den Gleichungen allein
    nicht folgt.
    """
    units = {}
    for name, (_, line) in start_value_entries(text).items():
        try:
            result = _single_assignment(line)
        except Exception:
            continue
        if result is not None and result[2] is not None and result[2].original_unit:
            units[name] = result[2]
    return units


def start_values_edit(text: str, lines: List[str]) -> Tuple[int, int, str]:
    """
    Änderung, die den Startwerte-Block durch 'lines' ersetzt: (start, end, neu)
    = ersetze text[start:end] durch neu. Ohne Zeilen wird der Block entfernt,
    ohne vorhandenen Block wird er am Ende angehängt.
    """
    span = find_start_values_block(text)
    block = '\n'.join(['{' + START_VALUES_KEYWORD] + lines + ['$}']) if lines else ''
    if span is None or span[1] is None:
        if not lines:
            return len(text), len(text), ''
        if not text.strip():
            return 0, len(text), block + '\n'
        separator = ('' if text.endswith('\n\n') else '\n' if text.endswith('\n') else '\n\n')
        return len(text), len(text), separator + block + '\n'
    start, end = span
    if not lines and not text[end:].strip():
        # Block am Ende entfernen: auch die Leerzeilen davor
        before = text[:start].rstrip()
        return len(before), len(text), '\n' if before else ''
    return start, end, block


# ---------------------------------------------------------------------------
# Optimierung: MINIMIZE ziel VARY x = a .. b Einheit[, y = c .. d Einheit]
# Eine eigene Zeile (endet sie mit ',', geht sie in der nächsten weiter). Die
# variierten Größen sind keine Unbekannten mehr - optimizer.py wählt sie so,
# dass die Zielgröße minimal bzw. maximal wird.
# ---------------------------------------------------------------------------
# Anweisung: Schlüsselwort und Name der Zielgröße (minimize = 3 ist eine Variable)
# Anweisung: EQUILIBRIUM allein oder mit folgendem Namen (eine Variable equilibrium = 3 bleibt
# erlaubt, wie bei MINIMIZE); IN/OUT sind nur Schlüsselwörter, wenn ein Eintrag "Stoff = ..." bzw. ein
# Stoff IG: folgt (Variablen in, out bleiben möglich: in = 3, IG:N2 = in, auch direkt vor OUT)
_EQUILIBRIUM_PATTERN = re.compile(r'^\s*EQUILIBRIUM\s*(?:$|\s(?=\s*[A-Za-z]))', re.IGNORECASE)
_EQUILIBRIUM_SECTION = re.compile(r'(?:^|\s)(IN|OUT)\s+(?=IG:|[^\s=]+\s*=)', re.IGNORECASE)
_EQUILIBRIUM_PART_LINE = re.compile(r'(IN|OUT)\s+(?:IG:|[^\s=]+\s*=)', re.IGNORECASE)
_EQUILIBRIUM_SYNTAX = ("EQUILIBRIUM T=..., p=...  IN IG:Stoff = Menge, ...  OUT IG:Stoff = Variable, ... "
                       "(IN und OUT auch in eigenen Zeilen, nach ',' weiter in der nächsten Zeile)")


@dataclass
class EquilibriumStatement:
    """Eine Anweisung EQUILIBRIUM (Gibbs-Minimierung, equilibrium.py)."""
    line: int                          # Zeilennummer der Anweisung
    lines: List[int]                   # alle Zeilen (Indizes ab 0)
    T: str                             # Ausdruck bzw. SI-Zahl
    p: str
    inputs: List[Tuple[str, str]]      # (Stoff 'IG:CH4', Menge als Ausdruck bzw. SI-Zahl)
    outputs: List[Tuple[str, str]]     # (Stoff, Name der Variable)

    def display(self, name: str, var: str) -> str:
        """Anzeige der erzeugten Gleichung in Meldungen und Residuen."""
        return f"EQUILIBRIUM (Zeile {self.line}): {name} = {unmangle(var)}"

    def equations(self) -> List[str]:
        """Eine Gleichung je Austrittsstoff (Eingabe-Schreibweise, Stoffnamen als Text)."""
        def text(value):
            return "'" + value.replace("'", "\\x27") + "'"
        in_list = text('|'.join(name for name, _ in self.inputs))
        out_list = text('|'.join(name for name, _ in self.outputs))
        amounts = ', '.join(amount for _, amount in self.inputs)
        return [f"{var} = equilibrium({text(name)}, {in_list}, {out_list}, {self.T}, {self.p}, {amounts})"
                for name, var in self.outputs]


def _equilibrium_line_groups(lines: List[str]) -> List[Tuple[int, List[int]]]:
    """
    (erste Zeile, alle Zeilen) jeder Anweisung EQUILIBRIUM: dazu gehören Folgezeilen, die mit
    IN oder OUT beginnen, und Zeilen nach einem ',' am Zeilenende.
    """
    groups = []
    i = 0
    while i < len(lines):
        if _EQUILIBRIUM_PATTERN.match(lines[i]):
            used = [i]
            while True:
                # Leer- und Kommentarzeilen innerhalb der Anweisung überspringen
                j = used[-1] + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j >= len(lines):
                    break
                last = next(lines[k] for k in reversed(used) if lines[k].strip())
                if last.rstrip().endswith(',') or _EQUILIBRIUM_PART_LINE.match(lines[j].strip()):
                    used.extend(range(used[-1] + 1, j + 1))
                else:
                    break
            groups.append((i, used))
            i = used[-1] + 1
        else:
            i += 1
    return groups


def _split_items(text: str) -> List[str]:
    """
    Teilt 'IG:CH4 = a, IG:C8H18,isooctane = x' an Kommas: ein Teil ohne '=' ist der Anfang des
    Stoffnamens des nächsten Eintrags (Namen mit Komma).
    """
    items: List[str] = []
    pending: List[str] = []
    for piece in _split_call_args(text):
        if (not pending and items and re.match(r'\d', piece)
                and re.search(r'=\s*-?\d+\s*$', items[-1])):
            raise EquationSyntaxError(
                f"Dezimalkomma? Dezimalzahlen mit Punkt schreiben (bei: {items[-1].strip()},{piece.strip()})")
        if '=' in piece:
            items.append(','.join(pending + [piece]))
            pending = []
        else:
            pending.append(piece)
    if pending:
        items.append(','.join(pending))
    return items


def _statement_value(value: str, expected: Optional[str], what: str, line_no: int) -> str:
    """Wert einer Anweisung: Zahl mit Einheit -> SI-Zahl (Dimension geprüft), sonst der Ausdruck."""
    value = value.strip()
    if not value:
        raise EquationSyntaxError(f"Zeile {line_no}: EQUILIBRIUM: {what} fehlt - {_EQUILIBRIUM_SYNTAX}")
    if re.match(r'^-?[\d.]+\s*:\s*-?[\d.]+', value):
        raise EquationSyntaxError(
            f"Zeile {line_no}: EQUILIBRIUM: {what} = {value} - eine Parameterstudie als eigene Zeile "
            f"vorgeben (z.B. T = 20:10:80 °C) und hier die Variable verwenden (T=T)")
    if UNITS_AVAILABLE:
        try:
            magnitude, unit_str = parse_value_with_unit(value)
        except ValueError:
            magnitude, unit_str = None, ''
        if unit_str:
            try:
                unit_value = unit_value_strict(magnitude, unit_str, value)
                if expected == 'amount':
                    dims = dict(ureg.Quantity(1.0, normalize_unit(unit_str)).dimensionality)
                    if dims.get('[substance]') != 1:
                        raise EquationSyntaxError(
                            f"{what}: '{value}' ist keine Stoffmenge (mol, mol/s, kmol/h, ...)")
                elif expected:
                    check_unit_dimension(unit_value, expected, value)
            except (EquationSyntaxError, UnknownUnitError) as exc:
                raise type(exc)(f"Zeile {line_no}: EQUILIBRIUM: {exc}") from None
            # als quantity(): die Einheiten-Ableitung sieht die Einheit (Ergebnis in mol, T in K)
            return f"quantity({magnitude!r}, {unit_str!r})"
    # Ausdruck: dieselbe Syntaxprüfung wie für jede Gleichung, die Meldung nennt aber die Angabe in
    # der Anweisung (nicht den erzeugten Aufruf)
    try:
        _check_equation_syntax('x', tokenize_equation(mangle_keywords(value)))
    except EquationSyntaxError as exc:
        raise EquationSyntaxError(f"Zeile {line_no}: EQUILIBRIUM: {what} = {value}: {exc}") from None
    return value


def parse_equilibria(text: str) -> List[EquilibriumStatement]:
    """
    Liest alle Anweisungen EQUILIBRIUM T=..., p=... IN Stoff = Menge, ... OUT Stoff = Variable, ...
    Stoffe mit Präfix IG: (NASA-Datenbank); Mengen als Variable, Ausdruck oder Zahl mit Einheit
    (mol, mol/s, ...); T und p ebenso (Zahl mit Einheit -> SI). Fehler mit Zeilennummer.
    """
    lines = _statement_lines(text)
    statements = []
    for start, used in _equilibrium_line_groups(lines):
        line_no = start + 1
        joined = ' '.join(lines[j].strip() for j in used)
        if ';' in joined:
            raise EquationSyntaxError(
                f"Zeile {line_no}: EQUILIBRIUM: Angaben mit ',' trennen (nicht ';') - {_EQUILIBRIUM_SYNTAX}")
        # Zeilen, die nur wegen ',' am Ende der Zeile davor zur Anweisung gehören (für die Meldung)
        attached = {}
        for k, j in enumerate(used[1:], 1):
            before = [lines[i] for i in used[:k] if lines[i].strip()]
            if (lines[j].strip() and before and before[-1].rstrip().endswith(',')
                    and not _EQUILIBRIUM_PART_LINE.match(lines[j].strip())):
                attached[lines[j].strip().partition('=')[0].strip()] = j + 1
        body = _EQUILIBRIUM_PATTERN.sub('', joined, count=1)
        marks = list(_EQUILIBRIUM_SECTION.finditer(' ' + body + ' '))
        names = [m.group(1).upper() for m in marks]
        if names != ['IN', 'OUT']:
            raise EquationSyntaxError(
                f"Zeile {line_no}: EQUILIBRIUM braucht genau einen Teil IN und danach einen Teil OUT - "
                f"{_EQUILIBRIUM_SYNTAX}")
        padded = ' ' + body + ' '
        header = padded[:marks[0].start()]
        in_text = padded[marks[0].end():marks[1].start()]
        out_text = padded[marks[1].end():]
        state = {}
        for item in _split_call_args(header.strip()):
            key, _, value = item.partition('=')
            key = key.strip().lower()
            if key not in ('t', 'p') or not value.strip() or key in state:
                raise EquationSyntaxError(
                    f"Zeile {line_no}: EQUILIBRIUM: '{item.strip()}' - erwartet T=... und p=... ({_EQUILIBRIUM_SYNTAX})")
            state[key] = _statement_value(value, 'K' if key == 't' else 'Pa',
                                          'T' if key == 't' else 'p', line_no)
        if set(state) != {'t', 'p'}:
            raise EquationSyntaxError(
                f"Zeile {line_no}: EQUILIBRIUM: T=... und p=... angeben (Druck ohne stilles 1 bar) - "
                f"{_EQUILIBRIUM_SYNTAX}")

        def species_list(part, kind):
            result, seen = [], set()
            try:
                items = _split_items(part.strip())
            except EquationSyntaxError as exc:
                raise EquationSyntaxError(f"Zeile {line_no}: EQUILIBRIUM {kind}: {exc}") from None
            if not items:
                raise EquationSyntaxError(f"Zeile {line_no}: EQUILIBRIUM: Teil {kind} ist leer - {_EQUILIBRIUM_SYNTAX}")
            for item in items:
                name, sep, value = item.partition('=')
                name = name.strip()
                if not sep or re.search(r'\s', name):
                    raise EquationSyntaxError(
                        f"Zeile {line_no}: EQUILIBRIUM {kind}: '{item.strip()}' - erwartet Stoff = "
                        f"{'Menge' if kind == 'IN' else 'Variable'}")
                try:
                    species = _ideal_gas_species(name)
                except EquationSyntaxError as exc:
                    raise EquationSyntaxError(f"Zeile {line_no}: EQUILIBRIUM {kind}: {exc}") from None
                if species is None:
                    hint = (f" - oder: Zeile {attached[name]} gehört wegen ',' am Ende der Zeile davor zur "
                            f"Anweisung (Komma entfernen)" if name in attached else "")
                    raise EquationSyntaxError(
                        f"Zeile {line_no}: EQUILIBRIUM {kind}: '{name}' - Stoffe mit Präfix IG: angeben "
                        f"(NASA-Datenbank, z.B. IG:CH4){hint}")
                label = f"IG:{species.name}"
                if label in seen and kind == 'IN':
                    # derselbe Stoff in zwei Eintrittsströmen (Reformat + Zusatzdampf): Mengen addieren
                    position = [n for n, _ in result].index(label)
                    amount = _statement_value(value, 'amount', f"Menge von {label}", line_no)
                    result[position] = (label, f"({result[position][1]}) + ({amount})")
                    continue
                if label in seen:
                    raise EquationSyntaxError(f"Zeile {line_no}: EQUILIBRIUM {kind}: {label} steht doppelt")
                seen.add(label)
                if kind == 'OUT':
                    var = mangle_keywords(value.strip())
                    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', var):
                        raise EquationSyntaxError(
                            f"Zeile {line_no}: EQUILIBRIUM OUT: '{value.strip()}' - rechts steht der Name der "
                            f"Variable für die Menge im Gleichgewicht")
                    result.append((label, var))
                else:
                    result.append((label, _statement_value(value, 'amount', f"Menge von {label}", line_no)))
            return result

        inputs = species_list(in_text, 'IN')
        outputs = species_list(out_text, 'OUT')
        out_vars = [v for _, v in outputs]
        twice = sorted({v for v in out_vars if out_vars.count(v) > 1})
        if twice:
            raise EquationSyntaxError(
                f"Zeile {line_no}: EQUILIBRIUM OUT: {', '.join(unmangle(v) for v in twice)} steht mehrfach")
        try:
            from ideal_gas import find_species
            charged = [n for n, _ in inputs + outputs
                       if any(element.upper() == 'E' for element, _ in find_species(n[3:]).elements)]
            if charged:
                # geladene Stoffe (Element E = Elektron in thermo.inp): das Verfahren führt keine
                # Ladungsbilanz - ihre Menge kam stets als 0 heraus (Argon bei 10000 K "nicht ionisiert")
                raise EquationSyntaxError(
                    f"Zeile {line_no}: EQUILIBRIUM: {', '.join(dict.fromkeys(charged))} "
                    f"{'ist ein geladener Stoff' if len(set(charged)) == 1 else 'sind geladene Stoffe'} "
                    f"(Ion/Elektron) - das Gleichgewicht rechnet ohne Ladungsbilanz, Ionen werden nicht "
                    f"unterstützt (ihre Stoffwerte, z.B. enthalpy(IG:Ar+, T=...), bleiben verfügbar)")
            if all(find_species(n[3:]).condensed for n, _ in outputs):
                raise EquationSyntaxError(
                    f"Zeile {line_no}: EQUILIBRIUM OUT: mindestens einen gasförmigen Stoff angeben")
            out_elements = {e for n, _ in outputs for e, _ in find_species(n[3:]).elements}
            missing = sorted({e for n, _ in inputs for e, _ in find_species(n[3:]).elements} - out_elements)
            if missing:
                raise EquationSyntaxError(
                    f"Zeile {line_no}: EQUILIBRIUM: Element {', '.join(missing)} der Eintrittsstoffe kommt "
                    f"in keinem Stoff unter OUT vor - einen Stoff mit {', '.join(missing)} angeben")
        except ImportError:
            pass
        statements.append(EquilibriumStatement(line_no, used, state['t'], state['p'], inputs, outputs))
    return statements


_OPTIMIZE_PATTERN = re.compile(r'^\s*(MINIMIZE|MAXIMIZE)\s+[A-Za-z_]', re.IGNORECASE)
_OPTIMIZE_SYNTAX = "MAXIMIZE ziel VARY x = a .. b Einheit (mehrere Größen durch Komma getrennt)"


@dataclass
class OptimizationGoal:
    """Eine Anweisung MINIMIZE/MAXIMIZE ... VARY ... (Werte in SI)."""
    sense: str                    # 'min' oder 'max'
    objective: str                # Zielgröße (interner Name)
    names: List[str]              # variierte Größen (interne Namen)
    lower: List[float]            # Grenzen in SI
    upper: List[float]
    line: int                     # Zeilennummer der Anweisung
    unit_values: Dict[str, object] = field(default_factory=dict)  # Anzeige-Einheit je Größe


def _optimization_line_groups(lines: List[str]) -> List[Tuple[int, List[int]]]:
    """(erste Zeile, alle Zeilen) jeder Optimierungsanweisung (Indizes ab 0)."""
    groups = []
    i = 0
    while i < len(lines):
        if _OPTIMIZE_PATTERN.match(lines[i]):
            used = [i]
            while lines[used[-1]].rstrip().endswith(',') and used[-1] + 1 < len(lines):
                used.append(used[-1] + 1)
            groups.append((i, used))
            i = used[-1] + 1
        else:
            i += 1
    return groups


def _bound_in_si(name: str, value_text: str, unit: str, line_no: int):
    """Grenze 'Wert' + Einheit in SI (wie eine Zuweisung; °C absolut, unabhängig vom Namen)."""
    try:
        result = _single_assignment(f"{name} = {value_text} {unit}".strip())
    except (EquationSyntaxError, UnknownUnitError) as exc:
        raise type(exc)(f"Zeile {line_no}: {exc} (Grenze von {unmangle(name)})") from None
    if result is None:
        raise EquationSyntaxError(
            f"Zeile {line_no}: Grenze von {unmangle(name)} ist keine Zahl: '{value_text}'")
    return result[1], result[2]


def parse_optimization(text: str) -> List[OptimizationGoal]:
    """
    Liest alle Anweisungen MINIMIZE/MAXIMIZE ziel VARY x = a .. b Einheit aus dem
    Blatt. Die Einheit am Ende gilt für beide Grenzen (wie bei Parameterstudien);
    eine Grenze darf auch eine eigene Einheit haben. Fehler mit Zeilennummer.
    """
    lines = _statement_lines(text)
    goals = []
    seen = {}
    for start, used in _optimization_line_groups(lines):
        line_no = start + 1
        statement = ' '.join(lines[j].strip() for j in used)
        if re.search(r'\d,\d', statement):
            raise EquationSyntaxError(
                f"Zeile {line_no}: Dezimalkomma? Zahlen mit Punkt schreiben (0.5 statt 0,5)")
        match = re.match(r'^(MINIMIZE|MAXIMIZE)\s+([A-Za-z_]\w*)\s+VARY\s+(.+)$', statement, re.IGNORECASE)
        if not match:
            raise EquationSyntaxError(f"Zeile {line_no}: Optimierung so schreiben: {_OPTIMIZE_SYNTAX}")
        goal = OptimizationGoal(sense='min' if match.group(1).upper() == 'MINIMIZE' else 'max',
                                objective=mangle_keywords(match.group(2)),
                                names=[], lower=[], upper=[], line=line_no)
        for spec in match.group(3).split(','):
            spec_match = re.match(r'^\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*\.\.\s*(.+?)\s*$', spec)
            if not spec_match:
                raise EquationSyntaxError(
                    f"Zeile {line_no}: '{spec.strip()}' - Bereich als x = a .. b Einheit angeben "
                    f"(z.B. m_dot = 0.1 .. 4 kg/s)")
            name = mangle_keywords(spec_match.group(1))
            lo_text, hi_text = spec_match.group(2), spec_match.group(3)
            try:
                lo_value, lo_unit = parse_value_with_unit(lo_text) if UNITS_AVAILABLE else (float(lo_text), '')
                hi_value, hi_unit = parse_value_with_unit(hi_text) if UNITS_AVAILABLE else (float(hi_text), '')
            except ValueError:
                raise EquationSyntaxError(
                    f"Zeile {line_no}: Grenzen von {unmangle(name)} sind keine Zahlen: '{spec.strip()}'") from None
            # Einheit am Ende gilt für beide Grenzen (0.1 .. 4 kg/s), sonst je Grenze
            lo_unit, hi_unit = lo_unit or hi_unit, hi_unit or lo_unit
            lower, unit_value = _bound_in_si(name, repr(lo_value), lo_unit, line_no)
            upper, _ = _bound_in_si(name, repr(hi_value), hi_unit, line_no)
            if not lower < upper:
                raise EquationSyntaxError(
                    f"Zeile {line_no}: Untere Grenze von {unmangle(name)} muss kleiner als die obere sein")
            if name in seen:
                raise EquationSyntaxError(
                    f"Zeile {line_no}: {unmangle(name)} wird schon in Zeile {seen[name]} variiert")
            seen[name] = line_no
            goal.names.append(name)
            goal.lower.append(lower)
            goal.upper.append(upper)
            if unit_value is not None:
                goal.unit_values[name] = unit_value
        if goal.objective in goal.names:
            raise EquationSyntaxError(
                f"Zeile {line_no}: Die Zielgröße {unmangle(goal.objective)} kann nicht selbst variiert werden")
        goals.append(goal)
    return goals


# ---------------------------------------------------------------------------
# Bezugszustand eines Fluids: REFERENCE R717 IIR - eigene Zeile, gilt
# für das ganze Blatt; IIR, ASHRAE, NBP oder DEFAULT (CoolProp-Standard)
# ---------------------------------------------------------------------------
_REFERENCE_PATTERN = re.compile(r'^\s*REFERENCE\b[^=]*$', re.IGNORECASE)
_REFERENCE_SYNTAX = "REFERENCE Fluid IIR (oder ASHRAE, NBP, DEFAULT), z.B. REFERENCE R717 IIR"


def parse_reference_states(text: str) -> Dict[str, str]:
    """
    Liest alle Zeilen REFERENCE Fluid Bezugszustand -> {Fluid: Bezugszustand}.
    Fehler mit Zeilennummer (unbekanntes Fluid, Bezugszustand nicht möglich,
    dasselbe Fluid zweimal).
    """
    states, seen = {}, {}
    for index, line in enumerate(remove_comments(join_continuations(text)).split('\n')):
        if not _REFERENCE_PATTERN.match(line):
            continue
        line_no = index + 1
        parts = line.split()
        if len(parts) != 3:
            raise EquationSyntaxError(f"Zeile {line_no}: Bezugszustand so angeben: {_REFERENCE_SYNTAX}")
        fluid, reference = parts[1].strip("'\""), parts[2]
        if _ideal_gas_species(fluid) is not None:
            raise EquationSyntaxError(
                f"Zeile {line_no}: REFERENCE gilt nicht für IG:-Stoffe - h enthält die "
                f"Bildungsenthalpie (h = Δh_f bei 25 °C), s ist die absolute Entropie (NASA-Daten)")
        if not _known_fluid(fluid):
            raise EquationSyntaxError(f"Zeile {line_no}: Unbekanntes Fluid '{fluid}' (Help > Fluid List)")
        try:
            from thermodynamics import reference_offsets, canonical_fluid
            reference_offsets(fluid, reference)
            key = canonical_fluid(fluid)
        except ImportError:
            key = fluid.lower()
        except ValueError as exc:
            raise EquationSyntaxError(f"Zeile {line_no}: {exc}") from None
        if key in seen:
            raise EquationSyntaxError(
                f"Zeile {line_no}: Bezugszustand von {fluid} steht schon in Zeile {seen[key]}")
        seen[key] = line_no
        states[fluid] = reference
    return states


def validate_system(equations: List[str], variables: Set[str], constants: Optional[Dict[str, float]] = None) -> Tuple[bool, str]:
    """
    Validiert das Gleichungssystem.

    Prüft ob die Anzahl der Gleichungen mit der Anzahl der Unbekannten übereinstimmt.
    Zählt Constraint-Gleichungen (wo die LHS-Variable eine Konstante ist) korrekt.

    Args:
        equations: Liste der geparsten Gleichungen
        variables: Menge der Unbekannten
        constants: Dict der Konstanten (optional, für Constraint-Zählung)
    """
    n_eq = len(equations)
    n_var = len(variables)

    if n_eq == 0:
        return False, "Keine Gleichungen gefunden."

    if n_var == 0:
        # Nur Vorgaben und Kontrollgleichungen: der Solver prüft die Gleichungen
        return True, f"System: {n_eq} Prüfgleichungen ohne Unbekannte."

    if n_eq < n_var:
        return False, f"Unterbestimmtes System: {n_eq} Gleichungen, aber {n_var} Unbekannte.\nVariablen: {', '.join(sorted(variables))}"

    # Mehr Gleichungen als Unbekannte ist erlaubt: der Solver löst ein quadratisches
    # Teilsystem und prüft die übrigen Gleichungen (widerspruchsfrei -> Lösung, sonst
    # "Widersprüchliches System"). Unabhängig von der Schreibweise der Gleichungen.
    if n_eq > n_var:
        return True, f"System: {n_eq} Gleichungen, {n_var} Unbekannte (überbestimmt, wird geprüft)."

    return True, f"System OK: {n_eq} Gleichungen, {n_var} Unbekannte."


if __name__ == "__main__":
    # Test 1: Normale Gleichungen
    print("=== Test 1: Normale Gleichungen ===")
    test_input = """
    "Dies ist ein Kommentar"
    x + y = 10
    x - y = 2
    {Noch ein Kommentar}
    """

    equations, variables, initial, sweep, originals, units_info = parse_equations(test_input)
    print("Gleichungen:", equations)
    print("Variablen:", variables)
    print("Initialwerte:", initial)
    print("Sweep-Variablen:", sweep)
    print("Original-Gleichungen:", originals)
    print(validate_system(equations, variables))
    print()

    # Test 2: Vektor-Syntax
    print("=== Test 2: Vektor-Syntax ===")
    test_vector = """
    T = 0:10:100 °C
    p = 1 bar
    h = enthalpy(water, T=T, p=p)
    """

    equations, variables, initial, sweep, originals, units_info = parse_equations(test_vector)
    print("Gleichungen:", equations)
    print("Variablen:", variables)
    print("Initialwerte:", initial)
    print("Sweep-Variablen:")
    for name, arr in sweep.items():
        print(f"  {name}: {arr} ({len(arr)} Werte)")
    print()

    # Test 3: Verschiedene Vektor-Formate
    print("=== Test 3: Vektor-Formate ===")
    print("0:10:100 ->", parse_vector("0:10:100"))
    print("0:100 ->", parse_vector("0:100")[:5], "... (", len(parse_vector("0:100")), "Werte)")
    print("0:0.5:5 ->", parse_vector("0:0.5:5"))
