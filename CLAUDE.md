# HVAC Equation Solver

Equation solver for teaching and rapid calculation of thermodynamic state changes in HVAC systems. Integrates CoolProp for thermodynamic properties and humid air calculations. Also used for developing benchmark tests for AI agents in building services engineering.

## Installation

### Erforderliche Bibliotheken

```bash
pip install numpy scipy CoolProp matplotlib pint customtkinter
```

| Bibliothek | Version | Zweck |
|------------|---------|-------|
| numpy | >= 1.24, < 3 | Array-Operationen, mathematische Funktionen |
| scipy | >= 1.10, < 2 | Numerische Solver (least_squares, fsolve, brentq) |
| CoolProp | >= 6.6, < 8 | Thermodynamische Stoffdaten |
| matplotlib | >= 3.7, < 4 | Diagramme und Plots |
| pint | >= 0.23, < 1 | Einheitenhandling und Dimensionsanalyse |
| customtkinter | >= 5.2, < 6 | Moderne GUI |
| Pillow | mit matplotlib installiert | Skizzen im Auswahlfenster der Funktionen (kein eigener Eintrag in requirements.txt) |
| tkinter | - | GUI (in Python Standard-Library enthalten) |

### Programm starten

```bash
python3 main.py
```

### Installation für Studierende (offline nutzbar)

Anleitung: `INSTALLATION.md`. Die Skripte `installieren_windows.bat`,
`installieren_mac.command` (→ `install.sh`) und `install.sh` legen im Programmordner
eine eigene Umgebung `.venv` an und installieren `requirements.txt`; gestartet wird
mit `starten_windows.bat` / `starten_mac.command` / `start.sh`. Internet nur für
Installation und Update (neues Release bzw. `git pull`, dann Installation erneut).
Programmversion: `version.py` (Titel- und Statusleiste). `.bat`-Dateien müssen CRLF und
ASCII bleiben (siehe `.gitattributes`).

## Architektur

```
equation_solver/
├── main.py              # Tkinter GUI (Hauptanwendung)
├── parser.py            # Equation syntax → Python conversion
├── solver.py            # Block-Dekomposition + Bracket-Suche Solver
├── optimizer.py         # MINIMIZE/MAXIMIZE ... VARY ... (Raster, dann Brent bzw. Powell/Nelder-Mead, je Punkt)
├── thermodynamics.py    # CoolProp Wrapper mit Einheitenumrechnung
├── ideal_gas.py         # Ideale Gase/kondensierte Stoffe aus NASA thermo.inp (Präfix IG:)
├── equilibrium.py       # Chemisches Gleichgewicht (Gibbs-Minimierung, Anweisung EQUILIBRIUM)
├── data/nasa/           # thermo.inp, LICENSE.txt, NOTICE.txt (NASA CEA, Apache 2.0, unverändert)
├── humid_air.py         # CoolProp HumidAirProp Wrapper für feuchte Luft
├── radiation.py         # Schwarzkörper-Strahlungsfunktionen (Planck, vektorisiert)
├── heat_transfer.py     # Nusselt, ViewFactor, Effectiveness, CorrectionFactor: Katalog aller Anordnungen (Rechnung, Texte, Grenzen)
├── function_browser.py  # Auswahlfenster mit Skizzen (Schaltfläche Functions)
├── array_table.py       # Tabelle der Größen mit Index (Reiter Arrays)
├── sketches.py          # zeichnet die Skizzen (matplotlib) nach data/sketches/, hell und dunkel
├── data/sketches/       # Skizzen als PNG + source.sha256 (erzeugt: python3 sketches.py)
├── physical_constants.py  # Konstanten des Programms (sigma#, g#, R# ...) mit Wert und Einheit
├── units.py             # Einheitenhandling und Konvertierung (v3.0)
├── unit_constraints.py  # Einheiten-Propagation und Konsistenzprüfung (v3.0)
├── diagnostics.py       # Generische Fehleranalyse (Struktur, Numerik, Namens-Hinweise)
├── pdf_export.py        # PDF-Export von Gleichungen und Lösung (Bausteine -> Seiten, matplotlib)
├── version.py           # Programmversion (Titel- und Statusleiste)
├── requirements.txt     # Benötigte Pakete (mit getesteten Versionsbereichen)
├── install.sh, start.sh, installieren_*/starten_*  # Installation/Start je OS
├── INSTALLATION.md      # Installations- und Update-Anleitung (Studierende)
├── test_regressions.py  # Regressionstests Parser/Solver/Einheiten
├── test_unit_constraints.py  # Tests Einheiten-Propagation/Dimensionsprüfung
├── test_berechnungen.py # Berechnungsaufgaben Thermodynamik/Wärmeübertragung
├── test_optimierung.py  # Optimierung gegen analytische/scipy-Referenzen
├── test_waermeuebertragung.py  # Nusselt/ViewFactor/Effectiveness/CorrectionFactor gegen numerische Lösungen
├── test_gui.py          # GUI-Tests (das Fenster holt kurz den Fokus)
```

### Tests

```bash
python3 test_regressions.py       # Parser, Solver, Einheiten (~1 min)
python3 test_unit_constraints.py  # Einheiten-Propagation, Dimensionsprüfung
python3 test_berechnungen.py      # 82 Aufgaben mit/ohne Einheiten gegen Referenzwerte
python3 test_optimierung.py       # Optimierung (MINIMIZE/MAXIMIZE), unabhängige Referenzen
python3 test_waermeuebertragung.py  # Nusselt, ViewFactor, Effectiveness, CorrectionFactor (numerische Referenzen, ~20 s)
python3 test_gui.py               # GUI headless (holt kurz den Fokus - nicht tippen)
```

`test_regressions.py` deckt Parser (Direktzuweisungs-Erkennung, Vektoren, Einheiten-Sweeps,
Schlüsselwörter, Kommentare), Solver (Wurzelwahl, Widerspruchserkennung, Parameterstudien,
Tearing, Determinismus) und Einheiten-System (SI-Umrechnung, Startwerte, delta_K,
Offset-Konvertierungen, Strahlung) ab. `test_berechnungen.py` rechnet Aufgaben aus
Thermodynamik und Wärmeübertragung jeweils MIT und OHNE Einheiten und vergleicht mit
unabhängig berechneten Referenzwerten (CoolProp direkt, analytisch; IG: gegen Literaturwerte
für Heizwert, Zellspannung, JANAF).
Zusätzlich haben die Rechenmodule einen Selbsttest: `python3 <modul>.py` (parser, solver, optimizer, units,
unit_constraints, thermodynamics, humid_air, radiation, ideal_gas, equilibrium, heat_transfer, pdf_export;
`diagnostics.py` hat keinen, `physical_constants.py` druckt seine Tabelle, `sketches.py` zeichnet die Skizzen neu,
`main.py` startet das Programm).

### Entwicklung: Arbeitsweise und Prüfablauf

- **Alle Regeln generisch**: aus der Struktur des Gleichungssystems, nie für bestimmte
  Gleichungsformen und nie abhängig von Variablennamen (bei Gleichstand: Reihenfolge im Blatt)
- **Intern immer SI, Temperaturen immer Kelvin**: keine Regel, die Zahlen oder Gleichungen nach
  dem Zusammenhang anders deutet (keine andere Temperaturskala, keine Einheit nach der Größe einer
  Zahl) - vermutete Fehleingaben nur als Hinweis "ⓘ", die Rechnung bleibt unverändert
- Neue Funktion: Tests in den Suiten, Hilfe (`FUNCTION_HELP_TEXT`, Zeilen ≤ 70 Zeichen - getestet),
  README.md, CLAUDE.md; das Beispielblatt (`main._insert_example`, Werte in `test_gui.py` geprüft)
  soll die Funktionen zeigen
- **Lokal, nicht in diesem Repo** (`Testbeispiele/` in `.gitignore`, hier nie committen - der Ordner ist ein
  eigenes, privates Git-Repository): 134 Lehrbeispiele mit
  Lösungsblättern und Testberichten, 11 Funktionsbeispiele (`Testbeispiele/Funktionsbeispiele/`: jede
  Anordnung von Nusselt, ViewFactor, Effectiveness, CorrectionFactor in einem Blatt mit unabhängig gerechnetem
  Referenzwert - `Pruefskripte/funktionen_abdeckung.py` meldet eine Anordnung ohne Beispiel),
  `Testbeispiele/PROJEKTSTAND.md` (Stand, Festlegungen, offene
  Punkte - bei Weiterarbeit zuerst lesen) und `Testbeispiele/Pruefskripte/alle_pruefungen.sh` -
  vor jedem Push: alle Suiten und alle Beispielblätter mit Einheiten, ohne Einheiten (alles SI),
  mit neutral umbenannten Variablen sowie Vergleich der Anzeige-Einheiten (rund 20 min, fast durchgehend
  mit Fenstern, die den Fokus holen)
- Git: Arbeitsbranch (derzeit `fix/review-2026-10`), `main` per Fast-Forward; Commit, Push,
  Aktualisieren von `main` und Releases nur auf ausdrücklichen Wunsch
- Release: Versionsnummer in `version.py`, README-Badge, `INSTALLATION.md` ("Version x.y.z") und hier
  ("Aktuell vx.y.z"),
  Commit "Version x.y.z", annotierter Tag `vx.y.z`, `gh release create vx.y.z --verify-tag`
  (Notizen englisch mit Installation und Lizenzvermerk); Quellarchiv vorher prüfen (`git archive`:
  `data/nasa/thermo.inp` byte-gleich, `.bat` mit CRLF). Aktuell v4.5.0

## Kernfunktionen

### Parser (parser.py)
- Converts equation syntax to Python: `^` → `**`, `ln` → `log`
- Comments: `"..."` and `{...}` (auch verschachtelt und mehrzeilig). Ein Zeichenautomat für beide
  Arten (`remove_comments`): `"` beginnt nur AUSSERHALB von `{...}` einen Kommentar - ein Zollzeichen
  (`{Rohr 1/2" }`) fasste früher alles bis zum nächsten `"` zusammen, Zeilen dazwischen fielen still weg.
  `#` ist kein Kommentarzeichen und wird mit Zeile gemeldet (Python verwarf sonst den Rest der Zeile,
  das letzte Wort dahinter galt als Einheit: `m = 5 # Masse in g` -> 5 g)
- **Konstanten des Programms** (`physical_constants.py`, Wunsch des Nutzers 10.11.2026): im Blatt mit
  angehängtem `#` (`sigma#`, `g#`, `R#`, `k#`, `N_A#`, `F#`, `h#`, `c#`, `e#`, `C_1#`, `C_2#`, `b#`, `p_n#`,
  `T_n#`) - ein eigener Namensraum: eine Größe `sigma`, `g`, `R`, `e`, `c` des Blatts bleibt frei und
  kann eine Konstante nicht überschreiben. `mangle_keywords` benennt `name#` in `_cn_name` um (Anzeige
  über `unmangle`/`display_name` wieder `name#`); `_parse_equations` trägt jede verwendete Konstante
  als Vorgabe mit SI-Wert und Einheit ein - für Solver, Einheiten-Ableitung, Parameterstudien und
  Anzeige eine gewöhnliche gegebene Größe (auch in Stoffwert- und EQUILIBRIUM-Argumenten).
  `sigma# = ...` (auch mit Einheit, als Studie, als Startwert) ist ein Fehler; `Sigma#`, `foo#` ->
  "Unbekannte Konstante" mit Liste; ein sonstiges `#` bleibt "kein Kommentarzeichen". Werte: SI 2019 /
  CODATA 2018, sigma und R wie in radiation.py / ideal_gas.py (`sigma#*T^4` ist exakt
  `Stefan_Boltzmann(T)`). Die Einheit einer Konstante macht ein Zahlenblatt nicht zu einem Blatt mit
  Einheiten (`main._sheet_has_units`). Eine Quelle für Menü, Hilfe und README-Tabelle
  (`physical_constants.table_lines`)
- Vorzeichen vor einer Zahl mit Einheit: auch `+` (`T=+5 °C`, `A=+0.5 m`, `T = +5:5:+20 °C`, EQUILIBRIUM
  `T=+1000 K`; `units.VALUE_WITH_UNIT_PATTERN` und die Muster der Parameterstudie mit `[+-]?`). Bis 4.4.0
  ging nur `-`; `+` war in Funktionsargumenten, Parameterstudien und EQUILIBRIUM ein Syntaxfehler (als
  Vorgabe `T = +5 °C` ging es über "Ausdruck + Einheit"). `a +5 m` und `++5 °C` bleiben Fehler
- Dezimalkomma wird als Fehler gemeldet (Punkt verwenden); `·` als Malzeichen; `lg` = `log10`;
  Operatoren außerhalb der Sprache (`&`, `|`, `<<`, `~`, `not`) mit Fundstelle (`_UNSUPPORTED_OPERATORS`)
- **Fallunterscheidung** `IF(a, b, x, y, z)`: x für a < b, y für a = b, z für a > b
  (`parser.if_function`, elementweise für Arrays; NaN/komplexes a oder b -> NaN). Jede
  Schreibweise `if(`/`If(` wird in `mangle_keywords` zu `IF(` (sonst Python-Schlüsselwort);
  `if` ohne Klammer bleibt Variablenname. Alle Argumente werden ausgewertet (auch der nicht
  gewählte Zweig - Division durch null dort ist ein Auswertungsfehler). Einheiten: a, b gleiche
  Dimension, Ergebnis = Dimension der Zweige (`unit_constraints._same_dimension_result`)
- **Startwerte im Blatt**: Kommentarblock `{$Startwerte ... $}` (`parser.parse_start_values`,
  `start_values_edit`). Der Text ist die einzige Quelle: Solve liest den Block, der Dialog
  Solve > Initial Values schreibt ihn (ein Undo-Schritt; mit Einheit eingegebene Werte bleiben
  wie geschrieben, reine Zahlen sind SI). Fehler im Block mit Zeilennummer
- Einheiten-Kehrwerte nach Leerzeichen: `n = 0.3 1/h`, `1/K`, `h^-1`
- `%` und `‰` sind Einheiten (pint): `eta = 89.2 %` -> 0.892, auch in Sweeps, Wertelisten,
  Funktionsargumenten (`rh=50 %`) und zusammengesetzt (`%/K`); `a % b` zwischen Variablen
  bleibt der Modulo-Operator
- Konstanten OHNE Einheit gelten in Blättern mit Einheiten als dimensionslos - außer dem
  Wert 0: null ist in jeder Einheit null (wie die Zahl 0 in einer Summe), ihre Einheit folgt
  aus den Gleichungen (`Q_12 = 0` neben `Q_12 + W_12 = m*c_v*(T_2 - T_1)` -> kJ, keine
  Warnung; `main._dimensionless_constants`)
- Signaturprüfung beim Einlesen: Fluidname, Eigenschafts-/Parameternamen und
  Argumentanzahl aller Funktionen (enthalpy, HumidAir, Eb, sqrt, max, ...)
- **Größen mit Index, Feld-Zuweisung, FOR, FUNCTION** (Issue #1 von fschittl; Konzept am 16.12.2026 mit
  dem Nutzer festgelegt - er folgte allen fünf Empfehlungen: `x[3]` als eigener Name statt echter Felder,
  eigene Schreibweise für die Feld-Zuweisung, `FOR i = 1:10` mit Indexrechnung und Grenze aus einer
  Vorgabe, Elemente als eigene Ergebniszeilen, Funktionen als Ausdruck in einer Zeile). Alles ist eine
  **Umformung des Texts vor dem Einlesen** (`parser.prepare_sheet` = `join_continuations` ->
  `expand_functions` -> `expand_fields`; mehrfach anwendbar, in jedem Einstieg aufgerufen wie `...`) -
  Löser, Einheiten-Ableitung, Diagnose und Anzeige sehen nur gewöhnliche Größen und Gleichungen und
  kennen weder Felder noch Schleifen noch eigene Funktionen:
  - **`x[3]`** ist ein Name wie `x_3`: `mangle_indexed` (in `mangle_keywords`, zuerst) macht daraus
    `_ix_3_x`, `unmangle`/`display_name` wieder `x[3]`; auch `lambda[2]`, `cp[1]`. Index = ganze Zahl ab 0,
    EIN Index. Eine Rechnung im Index wird vorher zur Zahl (`_resolve_indices`, `_integer_value`: ganze
    Zahlen, + - * /, Klammern, ganzzahlige Vorgaben des Blatts wie `N = 10`, in Schleifen die
    Laufvariable). Es gibt KEIN Feld als Objekt - keine Rechnung über ganze Felder, kein `sum(x)`.
  - **Feld-Zuweisung** `x[1..3] = [4 5 6] Einheit` (ein Wert je Element, auch über mehrere Zeilen) bzw.
    `x[1..3] = Wert` (für alle): eine Zeile je Element. **Die Werteliste OHNE Index bleibt die
    Parameterstudie** (`x = [4 5 6]`) - dieselbe Zeile soll nicht je nach Zusammenhang etwas anderes
    heißen (Festlegung "keine Umdeutung").
  - **`FOR i = 1:10` ... `END`** (auch `start:Schritt:ende`, `ENDFOR`, verschachtelt): die Gleichungen
    des Rumpfs je Wert der Laufvariable; sie ist dort eine Zahl (`x[i+1] = x[i] + i`), wird aber nicht
    vor `=`, `(` oder `[` ersetzt (Schlüsselwort `n=` eines Aufrufs bleibt). Laufvariable darf weder
    Einheitenzeichen (m, s, h) noch eine Größe des Blatts sein; leerer Bereich und Schrittweite 0 sind
    Fehler wie bei Parameterstudien; MINIMIZE/EQUILIBRIUM/REFERENCE stehen nicht in einer Schleife.
  - Erzeugte Zeilen (Schleife, Feld-Zuweisung) hängen am Ende des Texts, ihre Quellzeilen werden
    Leerzeilen (Kommentare bleiben) - die Zeilennummern bleiben. `origin` = {neue Zeile: (Zeile im
    Blatt, Marke)}: Einlesefehler nennen `Zeile 8 (i = 2)` bzw. `Zeile 1 (x[1])`,
    `diagnostics._source_line_numbers` findet die Zeile im Blatt (mehrere Gleichungen einer Zeile werden
    einmal genannt, `_format_lines`). Anweisungen lesen über `_statement_lines` (MINIMIZE, VARY, OUT mit
    Elementen), Startwerte `x[1] = -1` im Block gehen über dieselbe Umbenennung.
  - **`FUNCTION name(a, b) = Ausdruck`** (eine Zeile, länger mit `...`): `expand_functions` ersetzt jeden
    Aufruf an Ort und Stelle durch den Ausdruck in Klammern mit eingesetzten Argumenten (ein Name, eine
    Zahl, eine Zahl mit Einheit ohne Klammern - `p=2 bar` als Stoffwert-Argument; Parameter nicht vor `=`
    und nicht als erstes Argument eines Stoffwert-/HumidAir-/Wärmeübertragungs-Aufrufs). Verschachtelt
    bis zur Tiefe 40, Rekursion ist ein Fehler; Name nicht der einer Funktion des Programms. Weil
    eingesetzt wird, gehen Einheiten und Tearing/Linearität durch die Funktion; **Residuen und Meldungen
    zeigen den eingesetzten Ausdruck**, nicht den Aufruf. Keine Blöcke mit IF/THEN/ELSE (bewusst: eine
    eigene Programmiersprache; Fallunterscheidung mit `IF(a, b, x, y, z)`).
  - Offen bzw. bewusst nicht: zwei Indizes `T[i,j]`, Tabelle je Feld in der Anzeige, Plot über dem Index,
    Interpolation in Kennlinien-Tabellen.
- **Namen nur aus a-z, A-Z, 0-9 und _** (`parser._check_ascii_names`): griechische Buchstaben und
  Umlaute (Φ, η, Q_wärme) werden beim Einlesen mit Zeile gemeldet (sonst fielen sie still aus den
  Gleichungen); Einheiten wie µm sind erlaubt
- `ceil`, `floor`, `round` (z.B. Anzahl Geräte); Einheit wie das Argument. `round` rundet kaufmännisch
  (`parser.commercial_round`: 2.5 -> 3, -2.5 -> -3; Festlegung 10.11.2026, früher numpy zur geraden Zahl)
- `sign(x)` (Issue #1, 16.12.2026; `parser.sign_function`): -1, 0, 1 - eine Zahl ohne Einheit, welche Einheit
  x auch hat (`unit_constraints._eval_call` und `_complete_inference`: Ergebnis dimensionslos, das Argument
  wird nur in sich geprüft); elementweise, NaN und komplexe Zwischenwerte -> NaN. Für den Druckverlust mit
  Strömungsrichtung `dp = C*V_dot^2*sign(V_dot)`; die Umkehrung (V_dot aus dp) löst die 1-D-Suche
- **Funktionsname als Größe** (`cp = cp(air, T=T_1, p=p_1)`, danach `cp_2 = cp(...)`): steht der Name
  nicht vor einer Klammer, ist er eine Größe und wird wie ein Schlüsselwort intern umbenannt
  (`mangle_keywords`: `cp` -> `_kw_cp`, Anzeige wieder `cp`). Früher verdrängte der Wert die Funktion im
  Auswertungskontext: "'float' object is not callable", je nach Reihenfolge der Zeilen. Das erste
  Argument eines Stoffwert-/HumidAir-Aufrufs bleibt ein Name (`HumidAir(cp, ...)`), Text in Hochkommas
  (Einheiten erzeugter Gleichungen) unverändert; `value(t, min)`: die Einheit wird zurückbenannt
- Funktionsnamen: mathematische klein (`SIN(30)` -> Meldung mit der richtigen Schreibweise);
  Stoffwert-, HumidAir- und Strahlungsfunktionen in jeder Schreibweise (`parser._call_name`:
  `HUMIDAIR`, `BlackBody`, `WIEN` - früher "ist keine Funktion")
- Zahlen: `1e400` (inf) ist als Vorgabe, in einer Werteliste und als Literal in einer Gleichung ein
  Fehler mit Zeile (früher "cannot convert float infinity to integer"); `inf`, `nan`, `infinity` sind
  Namen, keine Zahlen (`_DECIMAL_NUMBER` statt `float()` im ersten Durchgang)
- Parameterstudie `10:1:0` (Schrittweite führt vom Endwert weg) bzw. Schrittweite 0: Meldung mit Zeile
  und Vorschlag (`VectorSyntaxError` ist ein `EquationSyntaxError`; früher ohne Zeile bzw.
  "Unbekannte Einheit ':10'")
- **Einzelner Name rechts** (`enthalpy(water, T=T_1, p=p_1) = h_1`): intern steht der Name links
  (`(h_1) - (...)`), damit direkte Auswertung, Tearing und Mehrfach-Tearing die Gleichung wie
  `h_1 = ...` behandeln - die Lösbarkeit hing sonst von der Schreibweise ab (6 von 134 Lehrbeispielen
  scheiterten mit vertauschten Seiten). Anzeige und Meldungen nennen die Zeile wie im Blatt
  (`solver._written_reversed` für "links = ..., rechts = ...")
- **Fortsetzungszeilen**: eine Gleichung geht in einer offenen Klammer weiter, wenn die Zeile mit
  `(`, `,` oder einem Operator endet bzw. die nächste damit beginnt (`parser._join_bracket_lines`,
  Original für Meldungen ebenso zusammengefügt); eine vergessene `)` ohne Fortsetzung bleibt ein
  Fehler ihrer Zeile; endet die fehlerhafte Zeile mit einem Operator, nennt die Meldung beide Regeln
- **Fortsetzungszeichen `...`** (Issue #4, 16.12.2026; `parser.join_continuations`): endet der CODE einer
  Zeile mit drei Punkten (dahinter höchstens Kommentare und Leerzeichen), geht sie in der nächsten weiter.
  Umgesetzt als Umformung des Texts vor allem anderen: die Fortsetzung rückt in die erste Zeile, die
  verbrauchten Zeilen werden Leerzeilen (Zeilennummern bleiben), Kommentare bleiben stehen - danach sieht
  jeder Teil des Programms eine gewöhnliche Zeile (Gleichungen, Wertelisten, MINIMIZE, EQUILIBRIUM,
  REFERENCE, Einheiten, Meldungen mit der ersten Zeile). Mehrfach anwendbar, daher in jedem Einstieg
  aufgerufen (`parse_equations`, `parse_equilibria`, `parse_optimization`, `parse_reference_states`,
  `diagnostics._source_line_numbers`). Was Kommentar ist, sagt `parser.comment_mask` (je Zeichen; derselbe
  Automat wie `remove_comments`, im Test gegeneinander geprüft) - drei Punkte in einem Kommentar sind Text.
  `...` mitten in der Zeile bzw. am Ende der letzten Zeile: Meldung "steht nur am Zeilenende"; die Grenzen
  `a .. b` von VARY (zwei Punkte) sind nicht betroffen
- **Bezugszustand** `REFERENCE R717 IIR` (eigene Zeile; `parser.parse_reference_states`,
  `thermodynamics.set_reference_states` je Lösungslauf): IIR (h = 200 kJ/kg, s = 1 kJ/(kg K) für
  siedende Flüssigkeit bei 0 °C), ASHRAE (0 bei -40 °C), NBP (0 beim Normalsiedepunkt), DEFAULT
  (CoolProp). Verschiebt h, u, s um Konstanten (Ein- und Ausgaben), gilt für alle Namen des Fluids
  (`canonical_fluid`: R717 = ammonia); ohne Zeile CoolProp-Standard (für die meisten Kältemittel
  schon IIR, nicht Ammoniak/Wasser). Fehler mit Zeile (Fluid unbekannt, Bezugspunkt nicht im
  Nassdampfgebiet, Fluid doppelt)
- **Python-Schlüsselwörter als Variablennamen** (`lambda` für λ, `in`, `is`, ...) sind
  erlaubt: intern umbenannt (`lambda` → `_kw_lambda`), angezeigt wieder als `lambda`
  (`parser.display_name()` / `parser.unmangle()`)
- Thermodynamic function calls: `enthalpy(water, T=100, p=1)` → `enthalpy('water', T=100, p=1)`
- **Syntaxprüfung beim Einlesen** (generisch über den Python-Syntaxbaum): nicht parsebare
  Zeilen und Aufrufe von etwas, das keine Funktion ist (Variable/Zahl/Klammer vor `(`),
  werden mit Zeilennummer und Fundstelle `▶` gemeldet, z.B.
  `Zeile 14: 'r_1' ist keine Funktion - ... bei: 1 /( r_1  ▶( (1/r_1/h_i) + ln(…`
- Extracts variables from equations (filters function names and parameter keys)
- Vector syntax: `T = 0:10:100` (start:step:end) or `T = 0:100` (start:end, step=1)
  - MATLAB-Semantik: Die Schrittweite wird nie verfälscht; der Endwert ist nur
    enthalten, wenn er exakt auf dem Raster liegt (`0:0.3:1` → 0, 0.3, 0.6, 0.9)
  - Sweeps mit Offset-Einheiten (`T = 20:10:50 °C`) werden elementweise korrekt
    konvertiert (Offset, kein Faktor); °C ist immer absolut, Differenzen in K
- **Wertelisten** (Messdaten): `T_a = [-5.2 -4.8 -3.9] °C`, Trennzeichen Leerzeichen,
  Tabulator, Zeilenumbruch, `;` oder `,`; Dezimalpunkt (Dezimalkomma wird gemeldet).
  Eine Liste darf über mehrere Zeilen gehen (Spalte aus Excel/CSV/TXT zwischen `[`
  und `]` einfügen); Zeilennummern in Fehlermeldungen bleiben erhalten. Mehrere
  Listen/Sweeps werden punktweise kombiniert (gleiche Länge). `1 [kg/s]`
  (Einheit in eckigen Klammern) wird mit Hinweis abgelehnt
- **Direct assignments** like `T_1 = 450`, `m = 10000/3600` or `m_dot = 10000/3600 kg/s`
  (numerischer Ausdruck + Einheit) are treated as constants
- **Doppelte Vorgabe** derselben Größe (`x = 5` ... `x = 3`): die zweite Zeile ist eine Prüfgleichung
  - gleiche Werte zulässig, verschiedene -> "Widersprüchliches System" mit der Zeile (früher gewann
  still die letzte); bei Parameterstudien/Wertelisten ein Fehler. Mit Einheit steht sie intern als
  `quantity(Zahl, Einheit)` (dieselbe Größe wie die erste Vorgabe: `T = 20 °C` zweimal ist Temperatur
  = Temperatur, früher Fehlalarm "Kombination absoluter Temperaturen")
- `name = quantity(Zahl, Einheit)` bleibt eine Gleichung (`parser._angle_dependent`): als beim Einlesen
  ausgewertete Zahl ginge die Einheit verloren (`b = quantity(45, deg)`, `sin(b)` rechnete 0.785 Grad)
- Argument-Ausdrücke von Stoffwert-/HumidAir-Aufrufen werden wie jeder Ausdruck gelesen
  (`_reduce_special_calls_to_tokens`): `T=max(T_1, T_2)`, `p=p_0*exp(-k)` - Funktionsnamen darin sind
  keine Unbekannten; Zahlen wie `1.E-3`, `2.e5` sind Zahlen (kein Bezeichner E/e)
- Eine Zeile ohne `=` auf oberster Ebene ist ein Fehler, auch wenn `=` nur in einem Aufruf steht
  (`+ enthalpy(water, T=T_1, p=p_1)` als Fortsetzung ohne Klammer fiel früher still weg; Meldung
  nennt die Fortsetzung in einer offenen Klammer)
- Eine Zeile wird am `=` auf oberster Ebene geteilt (`enthalpy(water, T=T_1, p=p_1) = h_1` geht);
  `e` ist überall eine Variable (Eulersche Zahl: `exp(1)`), auch in "Ausdruck + Einheit";
  `MINIMIZE`/`MAXIMIZE` nur mit folgendem Namen (eine Variable `minimize = 3` ist erlaubt)
- **Wichtig:** Eine Zeile ist nur dann eine Direktzuweisung, wenn links ein REINER
  Variablenname steht. `x + 5 = 2`, `sin(alpha) = 0.5` oder `x^2 = 9` sind
  Gleichungen und werden iterativ gelöst

### Solver (solver.py)

#### Lösungsstrategie (Block-Dekomposition)
1. **Konstanten zuweisen**: Explizite Definitionen wie `T_1 = 450`
2. **Direkte Auswertung**: Gleichungen der Form `var = ausdruck` werden sequentiell berechnet
3. **Einzelne Unbekannte**: Gleichungen mit nur einer Unbekannten werden mit Bracket-Suche + Brent's Methode gelöst
4. **Blockweise Lösung**: Zusammenhängende Gleichungsblöcke (Reihenfolge = Eingabereihenfolge,
   unabhängig vom Hash-Seed) werden gelöst:
   - **Tearing** zuerst: Lässt sich der Block mit EINER geschätzten Variable der Reihe nach
     direkt auswerten (z.B. Filmtemperatur-Iteration: T_s → T_f → Stoffwerte → Ra → Nu →
     Wärmestrom), wird nur über diese Variable mit Bracket-Suche iteriert - robust auch
     bei schlechten Startwerten. Zuerst nur explizite Zuweisungen; danach Ketten, in denen
     eine Gleichung mit genau einer offenen Größe, die strukturell nur LINEAR vorkommt
     (`eta = (h_1 - h_2)/(h_1 - h_2s)` nach h_2, Massenbilanz als Summe), exakt aufgelöst
     wird (`_LinearStep`: zwei Auswertungen, `_is_linear_in` am Syntaxbaum) - die natürliche
     implizite Schreibweise ist damit so schnell wie die explizite (Mehrfach-Tearing nur explizit)
   - **Mehrfach-Tearing**: sonst wenige Tearing-Variablen (z.B. Radiositäten + Oberflächen-
     temperaturen), alle übrigen der Reihe nach direkt; `least_squares` über k Variablen,
     Residuen fest gewichtet mit der Termgröße am Startpunkt (mitlaufende Normierung wäre
     nicht glatt, wenn Terme gegen null gehen, z.B. adiabate Wand)
   - sonst simultan mit `least_squares` (Levenberg-Marquardt) / `fsolve`, Zeitbudget ~20 s
   - gescheiterte Blöcke werden nicht erneut versucht; unabhängig gelöste Teilblöcke bleiben
     in der (Teil-)Lösung
   - **Zerlegung vor dem Lösen** (auch Blöcke ab 3 Größen): minimaler gekoppelter Kern zuerst,
     nachgelagerte Gleichungen danach. Der Kern ist exakt (Block-Dreiecksform,
     `_smallest_independent_component`: Zuordnung Gleichung <-> Unbekannte, starke
     Zusammenhangskomponenten nach Tarjan; die kleinste, die von keiner anderen abhängt,
     Gleichstand Blattreihenfolge) - die frühere gierige Erweiterung zog nachgelagerte Gleichungen
     in den Kern (SOFC-Anode 15 statt 11 Größen); gierig nur noch ohne vollständige Zuordnung.
     Gelöste Kerne bleiben bei Zeitlimit in der Teillösung (`_partial_solution`). Scheitert ein Kern, werden seine Größen gesperrt und der
     nächste Kern unter den übrigen Gleichungen gesucht (`_solve_block_iteratively`) - eine nicht
     auswertbare Folgegleichung (`z = ln(-y)`, übersättigte Mischung) reißt den lösbaren Kern nicht
     mit; die Meldung nennt die Ursache (auch Auswertungsfehler der 1-D-Suchen eines gescheiterten
     Blocks, z.B. Stoffwert außerhalb des Datenbereichs in der Energiebilanz). Jeder gelöste Kern wird
     auf Eindeutigkeit geprüft (`_non_unique_solution` bzw. `_plateau_solution`): eine abhängige
     Schleife (für jeden Wert erfüllt) legt ihre Größen nicht fest - ihr beliebiger Wert machte alle
     nachgelagerten Kerne widersprüchlich (Bsp05 als Umkehraufgabe: Zeitlimit). Der Block bricht ab
     (`_DEPENDENT_CORES`, Meldung "nicht eindeutig"); ein überbestimmter Block versucht dann zuerst
     Teilsysteme ohne eine der abhängigen Gleichungen (sie wird Prüfgleichung) - Bsp05-Umkehr 17 s
   - Zeitbudget eines simultanen Versuchs (~20 s) gilt auch INNERHALB eines least_squares-Laufs
     (Residuenfunktion bricht ab) - ein unlösbarer Punkt einer Parameterstudie verliert so nicht
     alle Werte durch das Gesamtlimit
   - Startvarianten: zusätzlich kleine, je Größe gestaffelte relative Verschiebungen (±2-6 %) -
     ein Start genau auf einem gegebenen Wert (0/0 in `(T_2 - T_3)/(T_2 - T_6)`) wird verlassen
   - **Überbestimmter Block** (mehr Gleichungen als Unbekannte, z.B. eine redundante Bilanz):
     nur der überbestimmte Kern nach Dulmage-Mendelsohn (`_overdetermined_part`: von überzähligen
     Gleichungen über alternierende Pfade erreichbar; Folgegleichungen danach) - darin ein
     strukturell lösbares quadratisches Teilsystem lösen (`_square_subsets`: perfekte
     Zuordnung, Blatt-Reihenfolge; bei singulärer Auswahl Varianten - zuerst ohne eine der
     Gleichungen, die `_non_unique_solution` als abhängig erkennt; sonst erreichten die
     Varianten bei einer langen Kette nach der redundanten Bilanz nie eine davon), die übrigen Gleichungen
     bleiben als Constraints offen und werden geprüft -> Lösung oder "Widersprüchliches System"
     mit der verletzten Gleichung. Unabhängig von der Schreibweise (`a = x + y` / `x + y = a`);
     `parser.validate_system` lehnt mehr Gleichungen als Unbekannte nicht mehr ab; ein Blatt nur
     aus Vorgaben und Kontrollgleichungen (keine Unbekannte) wird ebenso geprüft
   - **Eindeutigkeit** (`_non_unique_solution`): nach jedem gelösten Block mit >= 2 Größen
     Jacobi-Matrix am Lösungspunkt (Zeilen/Spalten normiert); ist sie singulär UND lässt sich
     die Lösung entlang der Nullraum-Richtung fortsetzen (Größe verschoben, Rest neu gelöst),
     ist die Lösung nicht eindeutig -> Meldung "Lösung nicht eindeutig: Gleichungen ... sind
     voneinander abhängig" statt eines beliebigen Punkts (`x + y = 1`, `2*x + 2*y = 2`;
     vertauschte Bilanz). Doppelwurzeln (isoliert) bestehen den Fortsetzungstest nicht.
     **Plateau** (`_plateau_solution`, auch Blöcke mit 1 Größe und Größen ohne Wirkung auf die
     Jacobi-Matrix): bleiben alle Gleichungen bei relativ verschobener Größe (1e-3) erfüllt, ist sie
     nicht bestimmt -> "Lösung nicht eindeutig: ... für einen ganzen Bereich von x erfüllt"
     (`y = max(0, x - 5) + 3` mit y = 3; Kondensatmenge 0 oberhalb des Taupunkts). Skalenfrei
     (`_all_satisfied`): Residuum <= 1e-12 der Termgröße ohne Untergrenze, mindestens eine Gleichung
     mit Termen ungleich null - verschwinden alle Terme, ist es Underflow (`exp(-x^2) = 0`,
     `1e-300*sin(y)`), kein Plateau; bei x = 0 keine Aussage (kein Maßstab). Ebenso in der 1-D-Suche
     (f und Nachbarpunkt exakt 0, Terme ungleich 0).
     **Größe ohne Wirkung** (`_without_effect`): verschwinden alle Terme, fehlt dieser Maßstab - dann
     zählt, ob Residuum UND Terme für Werte jeder Größenordnung und beider Vorzeichen exakt null bleiben
     (`0*x = 0`: Massenstrom 0 in `Q = m*c*(T_2 - T_1)` mit Q = 0). Dann ist die Größe nicht bestimmt
     -> "Lösung nicht eindeutig" (früher "Lösung gefunden" mit beliebigem Wert: 1 K, 20 °C, 0.25 je nach
     Schreibweise; in einer Studie am Punkt m = 0). Underflow gilt nur weit draußen und bleibt ohne
     Lösung. In `_non_unique_solution` ist eine Nullzeile der Jacobi-Matrix (keine Blockgröße wirkt auf
     die Gleichung: `a*y = 0` mit a = 0) fehlender Rang, kein Grund für "eindeutig"; in der 1-D-Suche:
     an ALLEN gültigen Testpunkten exakt null -> nicht eindeutig.
     Schrittweite der Jacobi-Matrix: bis 40 Vergrößerungen (je Faktor 100), bis die Größe wirkt -
     eine numerisch verschwindende Größe (3.5e-30 statt 0) galt nach zwölf als Plateau
   - **Asymptote** (`_isolated_root`): ein Block aus einer Gleichung mit einer Unbekannten, den der
     simultane Löser annimmt, muss wie in der 1-D-Suche eine echte Nullstelle sein (|f| klein gegen
     |f| bei x ± 5 %) - `eps = 1 - exp(-NTU)` mit eps = 1 bzw. `tanh(x) = 1` lieferten sonst einen
     beliebigen großen Wert als Lösung (NTU = 25.5); jetzt "nicht eindeutig" (ab NTU ≈ 37 ist die
     Gleichung in Gleitkommazahlen exakt erfüllt)
   - **Größe hebt sich heraus** (`_cancels_out`): `x = x + 1` ist weit draußen (x = 5e30) nur durch
     Rundung "erfüllt" - kein Bereich von Lösungen, sondern ein Widerspruch. Kriterium: an allen
     auswertbaren Punkten (jede Größenordnung, beide Vorzeichen) weicht das Residuum höchstens um die
     Rundung der Terme vom Wert am best aufgelösten Punkt ab, und dieser liegt an mindestens sechs
     Punkten klar darüber. Meldung "hebt sich aus der Gleichung heraus" (auch über eine Tearing-Kette:
     `x = y + 1`, `y = x`); echte Plateaus bleiben "nicht eindeutig"
5. **Iteration**: Schritte 2-4 werden wiederholt bis alle Gleichungen gelöst sind

#### Robuste Wurzelfindung für einzelne Gleichungen
- **Skalenunabhängig**: eine Wurzel gilt nur, wenn das Residuum RELATIV zur Termgröße klein
  ist; Umgebung (`is_credible_root`), Ableitungsschritt und Konvergenz relativ zu x, brentq-
  Toleranz relativ zum Intervall, keine Ober-/Untergrenzen in SI. Früher absolut `|f| < 1e-10`
  und Umgebung ±0.05: bei kleinen SI-Werten war jeder Punkt eine "Lösung" (`A = pi*d^2/4` mit
  A = 3.14e-12 m² -> d = 7.8 µm statt 2 µm, `x^3 = 0` -> 3.4e-4); Werte > 1e15 bzw. |f| > 1e20
  wurden verworfen (`K = 1/y` mit K = 1e30)
- **Bracket-Suche**: Testpunkte (auch negative) über Größenordnungen von 1e-30 bis ±1e30
- **Adaptive Verfeinerung**: Bei großen relativen Funktionsänderungen wird das Intervall verfeinert
- **Brent's Methode**: Robuste Wurzelfindung bei Vorzeichenwechsel (Polstellen werden
  über einen Plausibilitätscheck verworfen, ebenso Underflow-Plateaus abklingender Funktionen)
- **Wurzelauswahl**: Bei mehreren Wurzeln wird die dem Startwert nächstgelegene gewählt
  (Tie-Break bis auf Rundung gleicher Abstände: positive Wurzel); `sin(alpha) = 0.5` liefert 30,
  nicht 150 oder −210. Auch die schnelle Newton-Phase: eine Newton-Wurzel gilt nur, wenn die Funktion
  im Intervall Startwert ± Abstand monoton ist (`nearer_root_possible`: 65 zum Startwert hin verdichtete
  Stützstellen, kein weiterer Vorzeichenwechsel UND kein Richtungswechsel) - sonst entscheidet die
  Bracket-Suche. Früher nur Vorzeichenwechsel an gleichabständigen Stützstellen: bei periodischen
  Funktionen sprang Newton über viele Perioden (`tan(be) = 40` ab 0.5 -> 13948 statt 88.57; 37 von
  1700 Gleichungen cos/tan(al) = c), gleiche Abstände ließen den Verlauf monoton erscheinen (Aliasing).
  **Blöcke per Tearing**: Abstand ALLER Blockgrößen zu ihren Startwerten (je relativ zum
  Startwert, `block_anchors`; Gleichstand: größere Werte in Blattreihenfolge) - nicht nur der
  Tearing-Größe, sonst hinge die Lösung von der Schreibweise ab (`u = v^2` mit `v = u - 6` bzw.
  `u = v + 6`: früher (4; -2) bzw. (9; 3), jetzt beide (4; -2)). Ebenso simultan gelöste Blöcke
  (least_squares) und Mehrfach-Tearing: alle Startvarianten werden gerechnet, verschiedene
  Lösungen gesammelt und die nach derselben Regel nächste genommen (`_nearest_block_solution`;
  nach der ersten Lösung kürzere Suchen: kleineres Auswertungsbudget, kleine Startverschiebungen
  bzw. zweite Gewichtung eines schon konvergierten Starts entfallen; im Mehrfach-Tearing und im
  simultanen Löser sucht es höchstens zehnmal so lange wie bis zur ersten Lösung, mindestens 2 s, auch
  mitten in einem Lauf -
  billige Blöcke durchsuchen so alle Varianten (K-Form-Gleichgewicht 0.5 s), teure (Gleichgewicht
  je Auswertung ~50 ms) brauchten sonst je Variante bis 20 s: Rückführungs-Studie 31 -> 9 s.
  Zeitabhängig wie die 20-s-Grenze je Block; die gefundene Lösung bleibt immer) -
  früher die erste konvergierte Variante, damit hing ein Gleichgewicht von der Reihenfolge der
  Gleichungen ab (negative Stoffmengen statt der physikalischen, näheren Wurzel). Grenze: konvergiert
  nur eine Variante, bzw. liegen die Wurzeln vom Startwert gleich weit entfernt (mol/s ohne
  typischen Startwert: Anker 1), entscheidet ein Startwert
- **Näherungslösungen eines Blocks** (least_squares, Mehrfach-Tearing): nur näherungsweise
  erfüllte Gleichungen zählen nur, wenn ein kleiner relativer Schritt aller Blockgrößen sie
  beseitigen könnte (`_stuck_equations`: linearisierter Block, Zeilen relativ zur Termgröße,
  Spalten relativ zur Größe, J*dx = -r nach kleinsten Quadraten, Rest <= 10 %, |dx| <= 1e-4).
  Auf einem min/max-Plateau bzw. bei davonlaufender Lösung mit sich aufhebenden Termen
  (`W = a - min(a, b)`, a -> 1e3) ist das Residuum relativ zur Termgröße beliebig klein, die
  Gleichung aber verletzt - früher "Lösung gefunden" mit lambda = 371792; ebenso, wenn sich der
  Widerspruch auf zwei Gleichungen verteilt (`n_D = min(n_a, n_s)`, `W = n_a - n_D`)
- **Genauigkeit**: akzeptierte Wurzeln (Newton, bei 1e-9 relativ) und Blocklösungen
  (least_squares/fsolve/Mehrfach-Tearing, bei 1e-8) werden mit höchstens zwei bzw. drei
  Newton-Schritten nachiteriert, nur wenn das Residuum sinkt (`polish_root`,
  `_polish_block_solution`) - sonst erbte eine kleine Folgegröße den Rest sich aufhebender großer
  Terme (C*T_1 - C*T_2 in K: Wärmestrom ~1e-7 relativ) und eine Optimierung "fand" Rechenfehler
  als besseres Optimum (mit/ohne Einheiten verschieden)
- **Standard-Startwert**: 1.0 für alle Variablen bzw. einheitenbasiert (kein Mittel aller bekannten
  Werte - eine unbeteiligte Konstante darf die gewählte Lösung nicht bestimmen)
  (`units.initial_values_from_units`): typischer Wert je Dimension (`typical_value_from_unit`;
  ohne typischen Wert - mol/s, A, V, J/mol - KEIN Einheiten-Startwert, sonst verdrängte der
  Ersatzwert 1.0 den Startwert aus der Struktur: Molenströme ~1e-4 mol/s); unbekannte ABSOLUTE
  Temperaturen starten beim Mittel der vorgegebenen Temperaturen (statt pauschal 350 K,
  sonst falsches Vorzeichen von Differenzen wie T_Raum - T_Scheibe -> Ra^(1/6) nicht reell).
  Mehrfach-Tearing startet gleichartige Größen mit gleichem Startwert zusätzlich gestaffelt
  (in der Reihenfolge im Blatt, nicht nach Namen).
  Ohne Einheit (auch in Blättern ganz ohne Einheiten): Startwert aus der STRUKTUR - Variablen,
  die als eigene Summanden in derselben Summe/Differenz stehen, bilden ein Netz (gleiche
  Dimension); Unbekannte eines gekoppelten Blocks starten beim Mittel ihrer Nachbarn im Netz,
  bekannte Werte fest (Interpolation: `T_R - T_G1`, `T_G1 - T_G2`, `T_G2 - T_G3`, `T_G3 - T_a`
  -> 285.65 / 278.15 / 270.65 K; nie genau auf einem Randwert, Differenz null wäre singulär).
  Bekannte zusammengesetzte Summanden zählen als feste Nachbarn (`sigma*T_D^4 - J_2`),
  Zahlenliterale nicht (`solver._structural_start_hints`). Nur Iterationsstart, nicht Anker
  der Wurzelauswahl.
- **Keine Abhängigkeit von Formelzeichen**: Startwerte, Wurzelauswahl, Tearing-Auswahl und
  Blockbildung hängen nicht von Variablennamen ab (bei Gleichstand entscheidet die Reihenfolge
  im Blatt, `solver._appearance_order`; keine Startwerte aus Namensähnlichkeit). Geprüft:
  alle Lehrbeispiele mit neutral umbenannten Variablen liefern dieselben Ergebnisse.
  Auch Temperaturdifferenzen: keine Namenskonvention (Differenzen in K, Charakter aus der Struktur)
- **Residuen-Bewertung**: relativ zur Größenordnung der Gleichungsterme - Divergenz
  zur Asymptote (z.B. `1/(x-2) = 0`) wird NICHT als Lösung akzeptiert. Ausnahme Rauschen der
  Auswertung (`continuous_sign_change`): ein auf Maschinengenauigkeit eingegrenzter Vorzeichenwechsel
  einer STETIGEN Funktion ist eine Wurzel, auch wenn das Residuum relativ zu den Termen groß ist
  (kleine Kondensatmenge = Differenz großer Mengen aus NASA-Polynomen, ~1e-10 relativ): daneben
  (1e-6 relativ) entgegengesetzte Vorzeichen, |f| an der Wurzel und ganz nahe daneben (1e-11
  relativ) <= 1e-4 * |f| daneben - Pol und Sprung (IF, floor) bestehen das nicht.
  brentq mit voller Auflösung (rtol 4 eps, Wurzel nahe einem Knick)
- **Meldung bei erfolgloser 1-D-Suche**: die Fehlermeldung des ungültigen Testpunkts, der dem besten
  gültigen am nächsten liegt (Rand des Definitionsbereichs), wird als Auswertungsfehler gemeldet -
  implizit `h = HumidAir(h, T=T_P, w=…)` im Nebelgebiet -> "Zustand übersättigt" (`_LAST_SEARCH_ERROR`,
  je Lösungslauf geleert). Die gemerkten Punkte sind Kopien (fsolve verändert sein Array weiter -
  früher nannte die Meldung die falsche Grenze: T = 20000 K statt 199 K). Dieselbe Ursache in mehreren
  Gleichungen steht einmal in der Meldung (`_grouped_errors`). Sind alle betroffenen Gleichungen direkte
  Auswertungen aus festen Werten (`var = Ausdruck` ohne ungelöste Größe, `diagnostics._direct_from_known`),
  heißt es "die Auswertung mit den vorgegebenen Werten ist nicht möglich - Eingaben prüfen" statt
  "ungünstige Startwerte"
- Statuszeile: "Lösung gefunden (14 direkt, 4 iterativ, 2 Blöcke (3+5 Größen))" - intern zerlegte
  Komponenten zählen mit ihren echten gekoppelten Kernen
- **Einstellbar: Genauigkeit und Zeitlimits** (Issue #2 des Nutzers, 16.12.2026; seine Wahl: "relative
  Genauigkeit und Zeitbudget", im Settings-Dialog). `solver.RESIDUAL_TOLERANCE` (Vorgabe 1e-8, zulässig
  1e-12 ... 1e-5): die Annahme-Schwellen der Verfahren stehen dazu in festem Verhältnis
  (`_residual_limit(default)`: 1e-9 Newton-Wurzel, 1e-8 eingegrenzte Wurzel und Blocklösung, 1e-6 Schließen
  einer Tearing-Kette und beste Näherung - bei der Vorgabe genau diese Zahlen, Faktor 1.0). Nicht daran
  gebunden: Prüfgleichungen (`CHECK_TOLERANCE`), Eindeutigkeit/Plateau (1e-12, skalenfrei), Asymptoten-Test.
  Akzeptierte Lösungen werden wie bisher nachiteriert - gut gestellte Systeme liefern bei jeder Schwelle
  dieselben Zahlen; sichtbar wird die Schwelle bei schlecht bestimmten Wurzeln (dreifache Wurzel im Test).
  `solver.SOLVE_TIME_LIMIT` (60 s, zulässig 1 ... 3600 s) und `optimizer.OPTIMIZE_TIME_LIMIT` (120 s); die
  Teilbudgets (Block 20 s, Einzelgleichung 10 s) wachsen mit einem LÄNGEREN Gesamtlimit im selben Verhältnis
  (`_time_budget`), mit einem kürzeren bleiben sie. Eine "Anzahl Iterationen" gibt es nicht (Zeitbudgets
  statt Zählern). Oberfläche: `main.solver_setting_rows` ist die eine Tabelle (Beschriftung, Modul, Bereich,
  Vorgabe) für Dialog, Prüfung (`set_solver_setting` liefert '' oder die Meldung) und den Vermerk im PDF
  (`solver_settings_text`, festgehalten beim Lösen in `_solved_settings`). Gilt für die Sitzung (keine
  Einstellungsdatei, Festlegung 10.11.2026); Settings-Dialog seither zweispaltig (links Anzeige, rechts Solver)
- **Zeitbudget**: max. ~10 s pro Einzelgleichung und `solver.SOLVE_TIME_LIMIT` = 60 s pro
  Lösungslauf (bzw. pro Punkt einer Parameterstudie). Bei Überschreitung: Teillösung +
  Meldung "Abbruch nach Zeitlimit" mit den offenen Unbekannten; bei einer Teillösung nennt die
  Meldung auch erkannte Widersprüche und abhängige Gleichungen gelöster Teile (`SolveTimeout` ist
  BaseException, damit die `except Exception`-Fallbacks das Limit nicht verschlucken)
- **Komplexe Zwischenwerte** (z.B. `Ra^(1/6)` mit negativem `Ra`) gelten als ungültige
  Auswertung, nicht als Absturz
- **Konsistenzprüfung**: Constraint-Gleichungen (0 Unbekannte) mit großem Residuum
  führen zu "Widersprüchliches System" statt stillschweigendem Erfolg. Maß (`_check_violated`,
  `CHECK_TOLERANCE` = 1e-3, Festlegung 10.11.2026): Abweichung relativ zum größeren Betrag der beiden
  Seiten (`_check_scale`); ist eine Seite null (`... = 0`), stehen sich die positiven und negativen
  Summanden der obersten Ebene gegenüber - `m_3 = m_1 + m_2` und `m_1 + m_2 - m_3 = 0` werden gleich
  bewertet. Ein gerundeter Kontrollwert (4.18 statt 4.1823) gilt als erfüllt, 4.3 nicht. Dazu das
  Rauschen der Auswertung (1e-6 der inneren Termgröße, numerisch null gegenüber gleichartigen
  Größen). Früher 1e-4 relativ zur INNEREN Termgröße: bei `Q = m*c*(T_1 - T_2)` zählte `m*c*T_1` in
  Kelvin - 3 % Abweichung galten als erfüllt. Folge der Kelvin-Rechnung: bei Temperaturen sind
  1e-3 etwa 0.3 K
- **Prüfgleichung gegen eine Wurzelwahl** (`_checks_first`): widerspricht eine Prüfgleichung einer
  Größe, die iterativ aus einer Gleichung mit mehreren Wurzeln bestimmt wurde (`x^2 = 4` -> 2, danach
  `x^3 = -8`), wird einmal mit der Prüfgleichung vor dieser Gleichung neu gelöst - sonst hinge
  "widersprüchlich" von der Reihenfolge im Blatt ab. Echte Widersprüche bleiben
- **Parameterstudien**: Warm-Start - die Lösung des Vorpunkts ist Startwert des nächsten
  Punkts (verhindert Sprünge zwischen Lösungsästen)
- **Auswertungsfehler** (0/0, CoolProp-/HumidAir-Fehlermeldungen) werden in der Meldung
  mit Originalzeile genannt statt "keine Lösung" - auch in der GUI vor der generischen
  Diagnose (`analysis.evaluation_errors`)
- Parameterstudien: gescheiterte Punkte werden gemeldet (Nummer + Grund), gelöste Größen
  dieser Punkte bleiben erhalten; sweep-unabhängige Größen erscheinen als Einzelwert.
  Scheitern zwei Punkte hintereinander am Zeitlimit, wird die Studie abgebrochen
  (ohne Warm-Start scheitern sonst meist alle weiteren: n Punkte x 60 s)

#### Parameterstudien
- Sweep-Variablen werden als Konstanten für jeden Punkt behandelt
- Für jeden Sweep-Punkt wird `solve_system` mit Block-Dekomposition aufgerufen
- Vektorisierte Auswertung für direkte Funktionen ohne Iteration
- Alle Studien/Wertelisten müssen gleich lang sein (`solver.sweep_length_error`) - geprüft VOR der
  vektorisierten Auswertung und auch in Blättern ohne Gleichungen (früher blieben verschieden lange
  Spalten stehen, wenn keine Gleichung beide zugleich enthielt)

### Optimierung (optimizer.py)

Anweisung im Blatt (eigene Zeile, nach ',' Fortsetzung in der nächsten Zeile):
`MINIMIZE ziel VARY x = a .. b Einheit[, y = c .. d Einheit]` bzw. `MAXIMIZE ...`
(`parser.parse_optimization` -> `OptimizationGoal`, Grenzen in SI; die Zeilen sind für
`parse_equations` Leerzeilen). Einheit am Ende gilt für beide Grenzen (wie bei Sweeps).
- Die variierten Größen sind keine Unbekannten (das Blatt hat je Größe eine Gleichung
  weniger); Struktur-/Einheitenprüfung mit der Bereichsmitte als Platzhalter
  (`main._check_optimization`: kein fester Wert, keine Sweep-Variable, muss vorkommen)
- Generisch: für jeden Kandidaten löst `solve_system` das übrige System (Warm-Start);
  Zielfunktion = Wert der Zielgröße. Raster über den ganzen Bereich (21 Punkte bzw. ~100
  bei mehreren Größen, Schlangenlinie), dann lokal: Brent beschränkt (1 Größe) bzw. Powell
  beschränkt (mehrere) in normierten Koordinaten [0, 1]; log. Raster bei > 2 Dekaden.
  Kandidaten ohne Lösung gelten als schlecht (Strafwert), nicht als Abbruch.
  Mehrere Größen (`_local_search`): Powell abwechselnd mit Nelder-Mead vom jeweils besten Punkt,
  fertig erst, wenn ein Verfahren konvergiert UND das vorige nicht mehr verbessert - Powell allein
  blieb in schmalen, schräg oder gekrümmt liegenden Tälern stehen und meldete ein "Minimum", das
  keines war (`(x+y-3)^2 + 1000*(x-y)^2 + 1`: 7.5 % zu hoch; Rosenbrock 0.011 statt 0). Ohne
  Konvergenz: kein Erfolg, Meldung "Die Suche ist nicht konvergiert"
- Meldungen: Minimum/Maximum, "x an der Unter-/Obergrenze", Zahl der Lösungen und der
  Kandidaten ohne Lösung; Zielgröße konstant -> "ändert sich nicht" (Teillösung)
- Mehrere Anweisungen: der Reihe nach; Prüfung, ob jede Zielgröße bei den Endwerten ihr
  Optimum behält (sonst lokale Runden, max. `MAX_ROUNDS` = 20), und Kopplungstest durch Verschieben
  der Größen der anderen Anweisungen -> Hinweis "beeinflussen sich gegenseitig". Sind die Runden
  erschöpft, ohne dass das Ergebnis stimmig ist: kein Erfolg, Meldung "noch kein stimmiges Ergebnis"
  (früher wurde der Zwischenstand als Gleichgewicht ausgegeben)
- Mit Parameterstudie/Wertelisten: Optimum je Punkt (`optimize_parametric` ->
  `solve_parametric(point_solver=..., extra_result_vars=...)`), Optimum des Vorpunkts als
  zusätzlicher Kandidat
- Zeitlimit `OPTIMIZE_TIME_LIMIT` = 120 s je Optimierung (je Punkt); danach bestes Ergebnis
  mit Meldung "Zeitlimit der Optimierung ..." - das beste GERECHNETE der laufenden Anweisung
  (früher blieb der Startpunkt, die Bereichsmitte, stehen)
- `solver._inferred_units` speichert die Einheiten-Propagation je Gleichungssatz zwischen
  (sonst ~80 % der Rechenzeit bei vielen Lösungen desselben Systems)

### Fehleranalyse (diagnostics.py)

**Grundsatz:** Fehleranalysen sind immer GENERISCH - sie arbeiten auf der Struktur des
Gleichungssystems bzw. auf Namen, nie auf der Form einzelner Gleichungen. Keine
Sonderbehandlung für bestimmte Gleichungstypen.

1. **Syntax** (parser.py, je Zeile): Python-Syntaxbaum, Zeile + Fundstelle
2. **Struktur** (`analyze_structure`): Dulmage-Mendelsohn-Zerlegung des bipartiten
   Graphen Gleichungen ↔ Unbekannte (maximales Matching). Liefert den unterbestimmten
   Teil (welche Unbekannten in welchen Zeilen, wie viele Gleichungen fehlen) und den
   überbestimmten Teil - auch wenn die Gesamtzahl von Gleichungen und Unbekannten stimmt
3. **Numerik** (`describe_unsolved`): Unbekannte, die trotz korrekter Struktur nicht
   gelöst wurden, mit Zeilen und möglichen Ursachen
4. **Namens-Hinweise** (`name_hints`): Unbekannte, die nur in EINER Gleichung vorkommen,
   daraus implizit berechnet werden und deren Name einem vorhandenen Namen bis auf
   Schreibweise gleicht oder aus zwei vorhandenen Namen besteht (`r_1h_i` = `r_1`+`h_i`).
   Nur Hinweis (GUI: "ⓘ HINWEISE (n)", klickbar) - ein formal lösbares System mit
   Tippfehler kann strukturell nicht als Fehler erkannt werden

Überbestimmte, aber widerspruchsfreie Teile sind erlaubt (der Solver prüft die
zusätzlichen Gleichungen); bei Widerspruch nennt die Meldung beide Seiten.

Zeilennummern der Meldungen (`_source_line_numbers`): über den Text der Originalzeile, nur in Zeilen,
die Code tragen - derselbe Text in einem mehrzeiligen Kommentar (auskommentierte erste Fassung) ist
nicht die Gleichung. Eine wörtlich doppelte Zeile erscheint mit jeder ihrer Zeilen ("Zeilen 2, 3, 4").

### Thermodynamik (thermodynamics.py)
- CoolProp wrapper with intuitive syntax
- Functions: `enthalpy`, `entropy`, `density`, `volume`, `intenergy`, `quality`, `temperature`, `pressure`, `viscosity`, `conductivity`, `prandtl`, `cp`, `cv`, `soundspeed`, `gibbs` (g = h - T·s; mit
  REFERENCE um dh - T·ds verschoben), `molarmass(fluid)` (kg/mol SI, Anzeige kg/kmol; auch CoolProp)
- Input parameters: `T`, `p`, `h`, `s`, `x`, `rho`, `d`, `u`, `v`
- **Nur in einer Phase definiert** (`_SINGLE_PHASE_ONLY`): cp, cv, viscosity, conductivity, prandtl,
  soundspeed sind im Nassdampfgebiet (0 < x < 1, auch aus p,h oder T,rho) eine Meldung mit Verweis auf
  x=0 bzw. x=1 - CoolProp lieferte dort Zahlen ohne Bedeutung (Wasser 100 °C: cp = 11.8 kJ/(kg K) bei
  x = 0.3, 2.65 bei x = 0.5). Festlegung 10.11.2026
- **Unter dem Tripelpunkt** (Festlegung 10.11.2026: "wichtig ist, dass es richtig ist, und wenn nicht,
  dass es einen Hinweis gibt"): im Gleichgewicht ist der Stoff dort Dampf oder fest.
  - **Dampf** (T unter der Tripeltemperatur, p höchstens der Sublimationsdruck) wird richtig gerechnet:
    CoolProp nimmt dort (T, p) nicht an, wohl aber (T, rho) - die Dichte so, dass der Druck stimmt
    (`_vapour_density`).
  - **Sättigung** (x gegeben): p und T liegen auf der Sublimationslinie (`_sublimation_pressure`,
    `_sublimation_temperature`): `pressure(water, T=-10 °C, x=1)` = 259.9 Pa über Eis, `temperature(water,
    p=400 Pa, x=1)` = Reifpunkt -5.05 °C, x = 1 ist der Dampf über Eis. Es gibt im Gleichgewicht nur
    EINEN Sättigungsdruck - die 286 Pa der über den Tripelpunkt verlängerten Siedelinie (unterkühltes
    Wasser, +10 %; bei -20 °C +22 %) lieferte das Programm am 10.11. kurzzeitig mit Hinweis; der Nutzer
    hat das zu Recht beanstandet. Passt zu HumidAir (p_w bei rh = 1 = Sublimationsdruck mal f).
    Daten der festen Phase führt CoolProp nur für Wasser (Eis nach IAPWS, `HAProps_Aux('p_ws')`,
    `_has_solid_data`) - eine Frage der Datenlage, keine Sonderregel für einen Stoff.
  - **Kondensierte Phase** (Flüssigkeitsgebiet mit T, p; x < 1; Stoffe ohne Daten der festen Phase):
    keine richtigen Daten. Geliefert wird die unterkühlte Flüssigkeit (metastabil), solange sie
    thermodynamisch stabil gerechnet wird (cp > 0, (dp/drho)_T > 0, `_stable_state`) und nicht unter
    der stoffabhängigen Grenze liegt (`_metastable_limit`: Wasser -40.6 °C) - mit Hinweis "ⓘ ... nicht
    für den stabilen Zustand" (`main._supercooled_hints`; `thermodynamics.collecting_supercooled`
    sammelt die Zustände beim Auswerten mit der Lösung, alle Punkte einer Studie). Darunter (Wasser
    -52 °C lieferte Dichte 3790 kg/m³) und im Gebiet der festen Phase (zwischen Sublimations- und
    Tripeldruck) eine Meldung. Mit Schmelzdruckkurve (CoolProp: Wasser, CO2, N2, Propan;
    `_melting_temperature`) zählt die Schmelztemperatur beim Druck des Zustands: Wasser bei -0.5 °C und
    200 bar ist stabil flüssig (Schmelztemperatur -1.54 °C) - kein Hinweis; ohne Daten der festen Phase ist "Dampf oder fest" nicht entscheidbar
    (Meldung).
  - Toleranz relativ 1e-4: 0 °C gilt bei Wasser (0.01 °C) nicht als unter dem Tripelpunkt
    (`enthalpy(water, T=0 °C, x=0)` war früher ein Fehler). Kältemittel bei Minusgraden sind nicht
    betroffen. Geprüft gegen die unabhängig programmierte IAPWS-Formel (R14-08), ISO 13788 und HumidAir
- Stoffname mit Präfix `IG:` -> `ideal_gas.py` (vor CoolProp, ohne REFERENCE)

### Ideale Gase und kondensierte Stoffe (ideal_gas.py, Präfix IG:)
- Daten: `data/nasa/thermo.inp` aus NASA CEA (github.com/nasa/cea, Commit 2f79a64, Kopie
  12.10.2026, **unverändert**, byte-gleich - `.gitattributes`: `data/nasa/** -text`, thermo.inp hat
  CRLF), Apache 2.0: `LICENSE.txt` und `NOTICE.txt` daneben (`.gitignore`-Ausnahme für *.txt),
  Quelle McBride/Zehe/Gordon NASA TP-2002-211556. `data/nasa/*` ist von der MIT-Lizenz
  ausgenommen (README "License", `LICENSE`: MIT, Copyright Christian Heschl, mit Vermerk zu data/nasa); keine NASA-Marken, Herkunft nennen ist erlaubt. Datei nie ändern
  (sonst Änderung kennzeichnen, Apache §4b) - Sonderfälle der Daten behandelt der Leser
- Leser `parse_thermo_inp` (feste Spalten, NASA-9-Polynome, Exponenten geprüft): Produkte bis
  END PRODUCTS und Reaktanten bis END REACTANTS; Spezies ohne T-Bereich (JP-4, CH4(L)) und leere
  Bereiche (Tmax <= Tmin, Rest der NASA-Überarbeitung 2021) übersprungen; gleicher Name mehrfach
  (Fe(a) unter/über Curie-Punkt) -> eine Spezies. 2045 Spezies (1276 Gase, 769 kondensiert)
- Namen: `IG:`/`IG::` ohne Groß-/Kleinschreibung; Spezies exakt, sonst ohne Groß-/Kleinschreibung
  wenn eindeutig (`IG:co` -> Fehler "CO, Co"); unbekannt -> Vorschläge (Teilstring, difflib).
  Namen mit Klammern/Komma (`IG:H2O(L)`, `IG:C8H18,isooctane`): `species_argument_count`
  fasst Argumente ohne `=` zum längsten bekannten Namen zusammen; `_split_call_args` beachtet Texte
  (ein Text beginnt nur am Argumentanfang). Apostroph im Namen (`IG:ZnSO4(a')`, 4 Spezies) wird im
  Python-Text als `\x27` geschrieben - `"..."` ist im Blatt ein Kommentar und wäre in der
  Einheiten-Ableitung verschwunden. Lokale Menüprüfung ruft alle 2045 Spezies der Fluidliste auf
- Massebezogen in SI wie CoolProp; h mit Bildungsenthalpie, s absolut (dritter Hauptsatz);
  R = 8.314462618 J/(mol K), p° = 1 bar. Gase: h, u, cp, cv, soundspeed nur aus T (p erlaubt,
  ohne Wirkung); entropy, gibbs, volume, density brauchen p (kein stilles 1 bar), s = s° - R ln(p/p°);
  Zustand aus T/h/u und p/s/v/rho (`call_error`, beim Einlesen und Rechnen dieselbe Regel: T und h
  zusammen legen nichts fest). Umkehrung (temperature aus h, u, s+p) mit brentq über den ganzen
  Datenbereich. Kondensiert: h, s, g, cp aus T, h oder s, ohne Druckeinfluss; volume/density/cv/
  intenergy -> Fehler mit Hinweis. T außerhalb des Datenbereichs -> Fehler mit Bereich (viele Gase
  erst ab 300 K, IG:Air 300 ... 6000 K) - keine Extrapolation. Vektorisiert (Parameterstudien)
- Signaturprüfung `parser._ideal_gas_species` + `ideal_gas.call_error`; `REFERENCE IG:...` ist ein
  Fehler; REFERENCE water verschiebt IG:H2O nicht
- Einheiten: `_THERMO_OUT` gibbs J/kg, molarmass kg/kmol (Label; Wert SI kg/mol); Labels für
  molare Größen und Elektrochemie (`_LABEL_ENTRIES`: J/mol -> kJ/mol, J/(mol*K), kg/mol -> kg/kmol,
  mol/s, V, A, A/m^2, C/mol; Auswahl in `COMPATIBLE_UNITS`, dazu MJ/kg für Heizwerte)
- Hilfe: Abschnitt in `FUNCTION_HELP_TEXT` (Beispiele werden in test_gui gelöst), Help > Fluid List
  (CoolProp, IG:) mit allen Spezies, Datenbereich, Quelle und Lizenz

### Chemisches Gleichgewicht (equilibrium.py, Anweisung EQUILIBRIUM)
- Anweisung im Blatt (`parser.parse_equilibria`, eigene Zeile wie MINIMIZE; IN/OUT auch in eigenen
  Zeilen, nach ',' Fortsetzung, Leer- und Kommentarzeilen dazwischen erlaubt):
  `EQUILIBRIUM T=..., p=...  IN IG:A = Menge, ...  OUT IG:B = Variable, ...`. Kommentare in den
  Anweisungszeilen bleiben beim Leeren stehen (`parser._comments_only`: ein mehrzeiliger Kommentar,
  der in einer Anweisungszeile beginnt oder endet, verlor sonst seine Klammer). Schlüsselwörter nur
  vor einem Namen (`EQUILIBRIUM` allein oder mit Text, IN/OUT vor dem Stoff): Variablen `equilibrium`,
  `in`, `out` bleiben möglich. `parse_equations` macht die Zeilen zu Leerzeilen und hängt je OUT-Stoff
  eine Gleichung `var = equilibrium('IG:B', 'IG:A|...', 'IG:B|...', T, p, Mengen...)` an (Fehler darin
  nennen die Anweisungszeile; Zahl mit Einheit als `quantity(...)`, die Einheit bleibt für die
  Ableitung); damit gelten Zerlegung, Tearing über T (adiabat), Parameterstudien, Einheiten
  (`unit_constraints`: Ergebnis wie die Eintrittsmengen, T absolut, p Druck) wie für jede Funktion.
  Die interne Gleichung bleibt das Original (Einheiten, Prüfungen, Prüfskripte lesen sie); Anzeige
  über `parser.readable()` (GUI: Meldungen, Residuen, Warnungen, Hinweise) als
  `EQUILIBRIUM (Zeile 6): IG:B = var`.
  Ausdrücke als Menge, T oder p: dieselbe Syntaxprüfung wie jede Gleichung, die Meldung nennt die
  Angabe (`Menge von IG:H2O = 0.5*n + 0.2 mol: Syntaxfehler ...`). IN/OUT sind Schlüsselwörter nur,
  wenn ein Eintrag `Stoff = ...` bzw. ein Stoff IG: folgt.
  Prüfungen beim Einlesen: Präfix IG:, Stoff bekannt, OUT doppelt, Element von IN in keinem OUT-Stoff,
  mindestens ein Gas unter OUT, Menge mit Einheit muss Stoffmenge sein (mol, mol/s), T/p-Dimension,
  OUT-Variable mehrfach (mit Namen), Dezimalkomma, ';' statt ',', Parameterstudie im Kopf (eigene
  Zeile), ',' am Ende (die nächste Zeile gehört dann zur Anweisung - Hinweis in der Meldung).
  Eine Variable mit falscher Dimension als Menge (Masse) bzw. T/p: Einheitenwarnung mit Ursache
  (`unit_constraints._argument_dimension_warnings`, auch T=/p= der Stoffwert-, HumidAir- und
  Strahlungsfunktionen; ersetzt die Folgewarnung "Inkompatible Terme" derselben Gleichung)
- Gibbs-Minimierung (konvex -> eindeutig, n >= 0) über Elementpotentiale wie NASA CEA: schnelles
  gemeinsames Newton-Verfahren (lambda, ln N); Rückfall global konvergent: innen für feste Gasmenge N
  die streng konvexe Funktion Phi(lambda) = sum N*exp(a_i*lambda - c_i) - b*lambda (gedämpftes Newton,
  Schritt <= 2, minimale Regularisierung bei Kondition 1e17), außen Brent für sum n(N) = N (Klammer
  aus den Atomzahlen); letzter Rückfall trust-constr (wie fmincon). Kondensierte Stoffe über aktive
  Mengen (Phase dazu, wenn g°/RT < a*lambda; weg, wenn Menge < 0); kondensierte Stoffe außerhalb
  ihres Datenbereichs werden ausgelassen (Menge 0, wie CEA: H2O(cr) bis 273.15 K, H2O(L) 273.15 bis
  600 K) - mit Hinweis ⓘ (`main._equilibrium_range_hints`, alle Punkte einer Studie, Vorschlag: kondensierte
  Stoffe gleicher Zusammensetzung für diese T, `equilibrium.excluded_condensed`; entfällt, wenn ein solcher
  schon unter OUT steht). Gase außerhalb ihres Datenbereichs (NO2, N2O, HO2 erst ab 300 K) werden ebenso
  ausgelassen (Festlegung des Nutzers 12.10.2026), mit Warnhinweis "Achtung ... Gas nicht berücksichtigt -
  nur für eine Spur unbedenklich" (keine Extrapolation; das Gas existiert dort, nur die Daten fehlen).
  Fallen alle Träger eines Elements bzw. alle Gase weg: Meldung mit den Datenbereichen. Stoffwertfunktionen
  (enthalpy(IG:NO2, T=...)) bleiben außerhalb des Bereichs ein Fehler. Nach Konvergenz bis zwei weitere Newton-
  Schritte (Maschinengenauigkeit: kleine Kondensatmenge = Differenz großer Mengen). Ergebnis je
  (Stoffe, T, p, Mengen) zwischengespeichert. Geprüft: 800 Zufallsfälle gegen Cantera mit denselben
  NASA-9-Daten (Abweichung <= 4e-5, Cantera selbst 1e-8 genau), KKT-Bedingungen inkl. Kondensat auf
  2e-13 (600 Fälle)
- Vor dem Lösen: Elementbilanz mit den OUT-Stoffen erfüllbar? (NNLS, `_feasibility_error`; sonst sofort
  "Überschuss an O ... z.B. IG:O2" mit den Eintrittsstoffen, die das Element enthalten und noch nicht
  unter OUT stehen - früher
  "keine Konvergenz" nach 30 s). Verschwindet die Gasphase (H2 + O2 stöchiometrisch unter der
  Siedetemperatur beim gegebenen Druck - aus der Gibbs-Minimierung, p > p_s(T): 81.6 °C bei 0.5 bar,
  100.0 °C bei 1 bar, 153.6 °C bei 5 bar mit NASA-Daten, Dampf als ideales Gas): lineares Programm über die kondensierten Stoffe und Optimalitätsbedingung
  sum_g exp(a_g*lambda - c_g) <= 1 (`_condensed_only`) -> Gase 0 (vorher künstliche Restgasphase;
  ln N erreicht 0 nie). Elementmengen mit einer Zweierpotenz normiert (exakt). Fehler werden wie
  Ergebnisse zwischengespeichert (`_equilibrium_or_error`; die 1-D-Suche rief einen unzulässigen Punkt
  hundertfach). Derselbe Stoff mehrfach unter IN: Mengen addiert (zwei Eintrittsströme); IN-Mengen
  in verschiedenen Einheiten (mol neben mol/s) -> Einheitenwarnung
- Erfüllen die Gase allein die Elementbilanz nicht (ein Element nur in kondensierten Stoffen:
  CaCO3 -> CaO + CO2; Kohlenstoff im Überschuss), findet das Verfahren ohne Kondensat keinen Start:
  dann zulässiger innerer Startpunkt (`_interior_start`: lineares Programm, größte Mindestmenge der
  Gase) mit den dafür nötigen kondensierten Stoffen, von dort dasselbe Verfahren über die
  Elementpotentiale. Der letzte Rückfall (trust-constr) dient nur noch als Startpunkt bzw. gilt nur,
  wenn er die Optimalitätsbedingungen erfüllt (`_is_optimal`) - früher wurde sein Ergebnis nur auf die
  Elementbilanz geprüft (Kalkbrennen: 0.67 mol CO2 bei jeder Temperatur; C + O2 mit C-Überschuss unter
  800 K "keine Konvergenz"). Geprüft gegen K = exp(-Δg°/RT) mit denselben NASA-Daten (6 Stellen)
- Geladene Stoffe (Ionen, Elektronen: Element E in thermo.inp, z.B. `IG:Ar+`, `IG:e-`) unter IN oder
  OUT werden beim Einlesen abgelehnt (Festlegung 10.11.2026): das Verfahren führt keine Ladungsbilanz,
  ihre Menge kam stets als 0 heraus. Stoffwerte der Ionen bleiben verfügbar
- Taupunkt: n_L = 0 gilt für jedes T oberhalb -> "Lösung nicht eindeutig" (Plateau, siehe Solver);
  Umkehraufgabe mit kleiner Menge (n_L = 1e-9*n_W) wird gelöst (Annahme stetiger Vorzeichenwechsel)
- Elementzusammensetzung aus thermo.inp (Spalten 11-50, `Species.elements`), `standard_gibbs_RT`

### Humid Air (humid_air.py)
- CoolProp HumidAirProp wrapper for psychrometric calculations
- Syntax: `HumidAir(property, T=..., rh=..., p_tot=...)`
- **Internal units: SI (K, Pa, J/kg)**
- **Output properties** (first argument):
  - `T` - Dry bulb temperature [K]
  - `h` - Specific enthalpy [J/kg_dry_air]
  - `rh` - Relative humidity [-] (0-1)
  - `w` - Humidity ratio [kg_water/kg_dry_air]
  - `p_w` - Partial pressure of water vapor [Pa]
  - `rho_tot` - Density of humid air [kg/m³]
  - `rho_a` - Density of dry air [kg/m³]
  - `rho_w` - Density of water vapor [kg/m³]
  - `T_dp` - Dew point temperature [K]
  - `T_wb` - Wet bulb temperature [K]
- **Input parameters** (exactly 3 required):
  - `T` - Temperature [K] (use `25 °C` or `298.15 K`)
  - `p_tot` - Total pressure [Pa] (use `1 bar` or `100000 Pa`)
  - `rh` - Relative humidity [-]
  - `w` - Humidity ratio [kg/kg]
  - `p_w` - Partial pressure water vapor [Pa]
  - `h` - Enthalpy [J/kg]
  - `T_dp` - Dew point [K], `T_wb` - Wet bulb temperature [K]
- Case-insensitive: `HumidAir` = `humidair`; Meldungen nennen die Namen wie dokumentiert
  (`humid_air.display_names`: T, rF, T_dp)
- Deutsche Notation: `x` = w (Wassergehalt; in HumidAir eindeutig), `phi` = rh, `p` = p_tot, Ausgabe
  `v` (m³/kg trockene Luft); `AirH2O` in Stoffwertfunktionen -> Verweis auf HumidAir; w/x tragen
  das Label kg/kg (Startwert 0.01, Anzeige umschaltbar auf g/kg); rh außerhalb 0…1 -> Meldung
  ("als Anteil (0.5) oder mit Einheit (50 %)")
- **Sättigung** (`humid_air._saturation`, für jede Eingabekombination): w > w_s(T, p)·(1 + 1e-6)
  -> Meldung "Zustand übersättigt: w = … > w_s = … bei T, p" (Nebel/Kondensat in der Bilanz
  vergessen) statt stiller Werte; gesättigte Luft ergibt rh = 1 (CoolProp lehnt rh = 1 + ε ab) -
  unter jedem Namen der relativen Feuchte (rh, phi: CoolProp-Schlüssel R) und nur, wenn der Zustand
  an der Sättigung liegt; ein negativer Wassergehalt ist eine Meldung (früher rh = 1)
- Zwei Angaben, die beide nur den Wassergehalt beschreiben (w, p_w, T_dp), legen die Temperatur nicht
  fest: Meldung (früher lief die Suche nach T an ihren Rand: "übersättigt ... bei T = -60 °C")

**Examples:**
```
{Calculate enthalpy - result in J/kg}
T_air = 25 °C
p = 1 bar
h = HumidAir(h, T=T_air, rh=0.5, p_tot=p)

{Calculate temperature from enthalpy}
h_in = 50000 J/kg
T = HumidAir(T, h=h_in, rh=0.5, p_tot=p)

{Dew point temperature}
T_dp = HumidAir(T_dp, T=30°C, w=0.012, p_tot=1bar)

{Different parameter combinations}
w = HumidAir(w, T=25°C, rh=0.6, p_tot=1bar)
rh = HumidAir(rh, T=298.15K, w=0.01, p_tot=100000Pa)
rho = HumidAir(rho_tot, T=25°C, rh=0.5, p_tot=1bar)
```

### Strahlung (radiation.py)
- Schwarzkörper-Funktionen basierend auf dem Planck'schen Strahlungsgesetz
- **Alle Funktionen vektorisiert** (unterstützen numpy-Arrays)
- Funktionen:
  - `Eb(T, lambda)` - Spektrale Emissionsleistung [W/m³] (Anzeige: W/(m²·µm))
  - `Blackbody(T, lambda1, lambda2)` - Anteil der Energie im Wellenlängenbereich [-]
  - `Blackbody_cumulative(T, lambda)` - Kumulativer Anteil von 0 bis λ [-]
  - `Wien(T)` - Wellenlänge maximaler Emission [m] (Anzeige: µm)
  - `Stefan_Boltzmann(T)` - Gesamtemission [W/m²]
- Einheiten intern SI wie überall: T in K, λ in m (`L = 5 µm` → 5e-6 m)
- Zahlen ohne Einheit sind wie überall SI-Werte, keine Deutung nach der Größe: `Eb(1000, 5)`
  sind 5 m, `L = 5` sind 5 m (wie `T = 20` → 20 K). Eine Zahl als Wellenlänge im Aufruf
  ergibt einen Hinweis "ⓘ" mit Wert in m und µm (`parser.wavelength_literals`)
- Einheiten auch direkt in den Argumenten: `Eb(500 °C, 5 µm)`, `Wien(500 °C)`
- Eingabe: `T = 500 °C` oder `T = 773.15 K`
- Groß-/Kleinschreibung egal: `Eb` = `eb` = `EB`, `Blackbody` = `blackbody` = `BlackBody`
- Nicht definierte Argumente (NaN, gescheiterter Punkt einer Studie) ergeben NaN (früher Anteil 1 bzw. 0)

### Wärmeübertragung (heat_transfer.py: Nusselt, ViewFactor, Effectiveness, CorrectionFactor)
- Wunsch des Nutzers (07.12.2026): Auswahl mit Skizzen statt langer Gleichungen. Vier Familien nach dem
  Muster von HumidAir - erstes Argument der Name der Anordnung, danach Schlüsselwörter:
  `Nu_L = Nusselt(plate, Re=Re_L, Pr=Pr)`, `phi_12 = ViewFactor(rectangles_parallel, x=a, y=b, L=h)`,
  `eps = Effectiveness(counterflow, NTU=NTU, C=C_star)`, `F = CorrectionFactor(crossflow_unmixed, NTU=NTU,
  C=C_star)`. Ergebnis dimensionslos (mittlere Nußelt-Zahl, Sichtfaktor von Fläche 1 nach 2, Effektivität ε,
  Korrekturfaktor F).
- **Wärmeübertrager: Bezeichnungen wie im Skriptum des Nutzers** (Festlegung 07.12.2026, `Unterlagen/`,
  Gl. 3.1 - 3.14): U statt k (U·A Übertragungsfähigkeit, im Blatt `UA`), Wärmekapazitätsströme `C_dot_h`,
  `C_dot_c`, `C_dot_min`, `C_dot_max`, C* = C_dot_min/C_dot_max (Argument `C`, im Blatt `C_star`),
  NTU = U·A/C_dot_min, Q_dot = ε·C_dot_min·(T_h,in - T_c,in) bzw. Q_dot = U·A·ΔT_log·F mit ΔT_log aus
  T_h,in, T_h,out, T_c,in, T_c,out. **Effectiveness und CorrectionFactor erhalten dieselben NTU und C**
  (dieselben `Argument`-Objekte `_NTU`, `_C`, dieselbe Angabe `_HX_DEFINITIONS` in Fenster, Kommentarzeile und
  README; C außerhalb 0 ... 1 ist bei beiden eine Meldung). Formeln im Fenster schreiben C*. Hilfe, README,
  Beispielblatt und Tests verwenden diese Namen.
- **Darstellung der Formelzeichen** (Wunsch des Nutzers 07.12.2026: "den Punkt auch über den C setzen und min und
  max etc. als Index ... wie es auch im Skript dargestellt ist"): die Katalogtexte bleiben in der Schreibweise
  des Blatts (`C_dot_min`, `T_h,in`, `Nu_lam`); für die Anzeige zerlegt `heat_transfer.typeset()` sie in Stücke
  (Text, tiefgestellt) - `_dot` wird der Punkt über dem Zeichen (Ċ, ṁ, Q̇ über Unicode NFC), der Rest der Index.
  Ein Formelzeichen hat höchstens drei Buchstaben (auch mit Δ); Namen von Anordnungen und Aufrufe im Text
  (`Effectiveness(..., C=C_star)`) bleiben wörtlich. Drei Ausgaben: Textfelder mit Marke `sub`
  (`function_browser.insert_segments`: kleinere Schrift, tiefer - am Tk-Textfeld eingerichtet, weil
  `CTkTextbox.tag_config` keine Schrift zulässt) für die Einzelansicht des Auswahlfensters
  (`details_segments`) und das Hilfe-Fenster (`main.function_help_segments`: Erklärung der Wärmeübertrager
  `HEAT_EXCHANGER_HELP` und Titel der Anordnungen; Beispiele und Schlüsselwörter wörtlich); `typeset_plain`
  für Beschriftungen ohne Formatierung (Titel, Kacheln, Gruppen: Ċₘᵢₙ mit tiefgestellten Unicode-Zeichen, wo
  es alle gibt, sonst mit Unterstrich); `typeset_markdown` (`<sub>`) für die README-Tabellen. Gilt für alle
  vier Familien (Nu_lam, φ_12, f_1). **Nicht gesetzt wird, was man tippt**: der eingefügte Text für das Blatt
  (`insert_text`), die Schlüsselwörter in der Spalte ARGUMENTS, `FUNCTION_HELP_TEXT` (roh, von den Tests
  gelesen) und die Meldungen.
- **Ein Katalog** (`heat_transfer.CATALOG`, 28 Nusselt, 20 ViewFactor, 12 Effectiveness, 21 CorrectionFactor)
  ist die Quelle
  für Rechnung, Signaturprüfung (`call_error`), Art der Argumente (`argument_kinds`: number, length,
  offset = Länge mit Vorzeichen, angle), Grenzen (`range_violations`), Hilfe (`help_lines`), README
  (`table_lines`), Auswahlfenster und eingefügten Text (`insert_text`). Texte des Katalogs englisch wie die
  Oberfläche, Meldungen deutsch. Neue Anordnung: `_add(...)` im Katalog, Skizze in `sketches.py`, `python3
  sketches.py`, Vergleichswert in `test_waermeuebertragung.py`, README-Tabellen neu aus `table_lines()`.
- **Festlegungen**: Sichtfaktoren erhalten die Maße der Skizze (Längen in beliebiger Einheit, es zählen
  Verhältnisse), nicht ξ/η. Winkel wie bei sin/cos: Zahl = Grad, Größen mit Winkeleinheit rechnet der
  Parser um (`unit_constraints._angle_analysis`: Winkel-Argumente wie die Argumente von sin, `gamma=gamma`
  -> `gamma=value(gamma, 'deg')`; Einheit im Aufruf `alpha=0.5 rad` -> Zahl in Grad,
  `parser._convert_heat_transfer_argument`). **Außerhalb des Gültigkeitsbereichs wird gerechnet** und ein
  Hinweis "ⓘ" gegeben (`main._heat_transfer_range_hints`: jeder Aufruf mit der Lösung ausgewertet, alle
  Punkte einer Studie, innere Aufrufe laufen mit); ein Fehler ist nur, was nicht berechenbar ist (Re <= 0,
  Tabelle verlassen, Geometrie unmöglich, C außerhalb 0 ... 1).
- **Nußelt** (Skriptum in Anlehnung an VDI-Wärmeatlas 2013): `pipe` und `pipe_q` decken laminar (bis 2300,
  mit hydrodynamischem Anlauf), Übergang (Interpolation bis 1e4) und turbulent (Gnielinski) in EINER
  Funktion stetig ab - das Blatt braucht kein IF und der Solver keinen Sprung; die Grenze ist einheitlich
  2300 (im Skriptum einmal 2320). `pipe_developed(_q)`: ausgebildete Laminarströmung. Sprünge der Quelle
  bleiben (waagrechte Schicht bei Ra = 1708: 1 -> 1.34; horizontale Platte bei Ra·f_2 = 7e4; senkrechte
  Schicht bei 1e7). Tabellen C(φ), C(γ) linear dazwischen, außerhalb eine Meldung (keine Extrapolation).
  Jede Korrelation gehört zu einer Bezugslänge (`cylinder_cross`: L = π/2·D) - sie steht im Fenster und in
  der eingefügten Kommentarzeile. Ergänzt und an Quellen bestätigt: Churchill-Bernstein, Dittus-Boelter,
  Hollands (geneigte Luftschicht, Winkel gegen die Waagrechte).
- **Sichtfaktoren**: 9 aus dem Skriptum (Marek/Nitsche 2007, Hamilton/Morgan 1952), 2 von Folien des
  Nutzers (Zylinder - Platte, Zylinderreihe - Platte), ergänzt: geneigte Platten, Dreieck, Flächenelement
  parallel/senkrecht zu einem Rechteck, Kugel - Kreisscheibe, konzentrische Kugeln. ALLE gegen numerische
  Integration geprüft (in 2-D der Kern cos1·cos2/(2r), Strahlverfolgung bei Verdeckung); Rechtecke mit
  gemeinsamer Kante über das Flächenelement integriert (der Kern des Flächenintegrals ist an der Kante
  singulär) und über die Summenregel im Quader.
  **Strahlungstemperatur in einem Punkt eines langen Raums** (Issue #5 des Nutzers, 16.12.2026; Gruppe
  "Long surfaces (2-D)", Fläche 1 ist der Fühler bzw. das Element - das Ergebnis geht direkt in die Bilanz
  σ·T⁴ = Σ φ·J): `cylinder_plate(A, B, H)` = [arctan(B/H) - arctan(A/H)]/(2π), dünner Zylinderfühler für die
  mittlere Strahlungstemperatur (Gegenrichtung von `plate_cylinder`, unabhängig vom Radius);
  `element_plate_parallel(A, B, H)` = ½·[B/√(B² + H²) - A/√(A² + H²)] und
  `element_plate_perpendicular(H, C)` = ½·[1 - C/√(C² + H²)], eine Seite eines langen, schmalen
  Flächenelements (Strahlungstemperatur eines Halbraums; Differenz beider Seiten = Strahlungsasymmetrie nach
  ISO 7726/7730). Das ebene Element gewichtet die Richtungen mit cos β (Kern ½·cos β dβ), der Zylinder alle
  gleich - ein in zwei Hälften geteilter Zylinder ergibt eine kleinere Asymmetrie (im Beispiel -1,70 statt
  -2,11 K). A, B: Abstände der Plattenkanten von der Normale des Elements bzw. der Zylinderachse (`offset`,
  negativ = jenseits), C >= 0 (`offset` mit eigener Prüfung, C = 0 ergibt ½). Geprüft: Integration des
  2-D-Kerns für einen Punkt, Grenzfall der 3-D-Elementfunktionen für große Tiefe (× 2), Doppelintegral
  Zylinder - Platte für zwei Radien, Gegenseitigkeit mit `plate_cylinder`, Summenregel je Seite im Raum und
  die Zahlen der Beispielaufgabe (Raum 6 m × 3 m; privates Funktionsbeispiel ViewFactor 03).
- **ε-NTU** (Tabelle des Nutzers nach Mitchell/Braun 2012): Gegen-/Gleichstrom, Rohrbündel und Kreuzstrom
  mit einem vermischten Strom gegen numerische Lösungen der Bilanzgleichungen (1e-9 und besser).
  `crossflow_unmixed` ist die Näherung der Tabelle (bis rund 4 % neben der exakten Lösung),
  `crossflow_unmixed_exact` die exakte Reihe (Mason: Summe P(k, NTU)·P(k, C·NTU)/(C·NTU) mit der
  regularisierten unvollständigen Gammafunktion; gegen ein Kastenverfahren 2e-10). `crossflow_2pass`,
  `crossflow_3pass`: Näherungen der Tabelle (Gegenstrom mal Korrektur), mit Table 13.1 des Buchs verglichen
  (Bild des Nutzers 07.12.2026: alle Zeilen wie im Programm; Fußnote Kays/London 1964, Incropera 2011 - dort
  stehen diese beiden Näherungen meines Wissens nicht, vermutlich Ausgleichskurven der Autoren). Prüfung auf
  Druckfehler: gegen die exakte Lösung des Kreuzgegenstroms (im Durchgang beide Ströme unvermischt, dazwischen
  vermischt - Kastenverfahren, Verkettung) höchstens 0.008 bzw. 0.005 in ε bis NTU = 5; eine eigene
  Ausgleichsrechnung derselben Form ergibt Konstanten gleicher Größe (a 0.058 ... 0.066, b 0.38 ... 0.48 bzw.
  a 0.039 ... 0.048, b 0.24 ... 0.34) und ist kaum genauer (0.0046 / 0.0035). Kein Hinweis auf einen
  Druckfehler; eine Abweichung in der dritten Stelle wäre so nicht erkennbar. Mit nur EINER Rohrreihe je
  Durchgang (ein Strom quer vermischt, wie die Überschrift der Tabellenzeile) liegt die exakte Lösung bei
  großer NTU deutlich tiefer (bis 0.04 bei NTU = 5): die Näherungen passen zu Registern mit mehreren
  Rohrreihen je Durchgang. Skripte: `Testbeispiele/Pruefskripte/laeufe/2026-12-07_funktionen/`.
  Die Zeile "Kreuzstrom, Fluidgemisch" der Tabelle ist C_dot_max vermischt / C_dot_min unvermischt; ergänzt:
  C_dot_min vermischt, beide vermischt, n Mantelgänge. Stetig bei C -> 0 und C -> 1 (expm1, Grenzwerte).
- **Korrekturfaktor F** (`CorrectionFactor`, Vorschlag des Nutzers 07.12.2026; Skriptum Gl. 3.13, 3.14 und
  Tabelle 3.2 nach VDI-Wärmeatlas 2013): Näherung F = 1/(1 + a·C*^(d·b)·NTU^b)^c für 11 Stromführungen
  (Gleichstrom, Rohrbündel 1-2 und 1-4, reiner Kreuzstrom, 2/3 Rohrreihen in einem Durchgang, Kreuzgegenstrom
  mit 2/3 Rohrreihen und Durchgängen, Platten 1-2, 1-3, 1-4), `crossflow_npass` (Gl. 3.14, n >= 4 Durchgänge,
  darunter Hinweis), `counterflow` (F = 1) und `effectiveness` (exakt für jede Stromführung:
  F = NTU_Gegenstrom(ε, C*)/NTU, mit log1p stetig bei C* -> 1).
  **Unsymmetrische Stromführungen stehen zweimal im Katalog** (21 Einträge): die Gleichung ist nur für d = 0.5
  symmetrisch in den beiden Strömen. Für d ≠ 0.5 gehören die Konstanten zu NTU und C EINES Stroms ("Strom 1":
  Rohrseite bei den Rohrreihen, Strom mit einem Durchgang bei den Platten). Mit NTU = U·A/C_dot_min und C* gilt
  die Gleichung wörtlich, wenn dieser Strom C_dot_min führt; führt ihn der andere, sind seine Größen NTU·C* und
  1/C*, also F = 1/(1 + a·C*^((1 - d)·b)·NTU^b)^c (`_factor_fit(..., mirrored=True)`). Deshalb
  `crossflow_2rows_cmin_tubes` / `crossflow_2rows_cmin_outside` (ebenso 3rows, 2rows_2pass, 3rows_3pass) und
  `plate_1_2` / `plate_2_1` (ebenso 3, 4; im Namen die Durchgänge des Stroms mit C_dot_min zuerst) - wie
  `crossflow_cmax_mixed` / `crossflow_cmin_mixed` bei Effectiveness; die Skizzen tragen an den Strömen die
  Marken Ċ_min und Ċ_max. Zuerst (bis zum Abend des 07.12.) nahm die Funktion NTU und C von Strom 1 mit C > 1;
  der Nutzer wollte auch hier C = C_dot_min/C_dot_max wie im Skriptum und hat die zwei Anordnungen am 07.12.2026
  bestätigt ("es sollte so korrekt wie möglich sein" - ein Eintrag je Zeile, wörtlich nach Gl. 3.13, ist verworfen).
  Beleg (exakte Lösungen: lineares Randwertproblem je Stromführung über das Matrixexponential, Platten als
  Reihen-/Parallelschaltung, F = NTU_Gegenstrom/NTU): wörtlich mit d gerechnet, obwohl C_dot_min im anderen
  Strom fließt, ist die Abweichung ein Vielfaches (C* >= 0.5: bis 10 % statt 2 %; C* >= 0.2: bis 29 % statt
  5 %; im Test geprüft). Das betrifft den häufigsten Fall der Gebäudetechnik: Register mit Wasser in den Rohren
  und der Luft als kleinerem Wärmekapazitätsstrom außen (alle Beispiele des Skriptums) - dort ist
  `..._cmin_outside` die richtige Anordnung. Das Skriptum schreibt Gl. 3.13 mit C* und NTU ohne diese
  Unterscheidung. Beim Rohrbündel 1-4 (d = 0.508) ist der Unterschied höchstens 0.6 %: ein Eintrag. Jede Zeile
  trifft bei C* = 1 die exakte Lösung auf 1 %; Genauigkeit für F >= 0.75: 2.5 % bei C* >= 0.5, 6.5 % bei
  C* >= 0.2 (steht im Fenster, im Test geprüft); Gl. 3.14: 1.5 % bei C* = 1, 4.5 % bei C* >= 0.5.
  Der VDI-Wärmeatlas selbst lag nicht vor.
- **Einbau**: `parser.HEAT_TRANSFER_FUNCTIONS` (Erkennung in jeder Schreibweise, erstes Argument ein Name,
  `_convert_heat_transfer_call`, Signaturprüfung mit Zeile und Vorschlag "meinten Sie plate?"), Größen mit
  dem Namen der Funktion gehen wie bei `cp = cp(...)`; `unit_constraints._heat_transfer_arguments`
  (Ergebnis dimensionslos, Längen-Argumente -> m, Kennzahlen dimensionslos, Warnung bei falscher Dimension);
  `solver._get_eval_context`. Vektorisiert (Parameterstudien), NaN bleibt NaN. Eine Zahl als Argument ist
  ein SI-Wert, auch mit Vorzeichen (`A=-0.5 m`, `A=-0.5`): `_argument_dimension_warnings` überspringt
  Zahlen samt Vorzeichen - bis 4.4.0 ergab eine negative Zahl in einem Blatt mit Einheiten die Warnung
  "hat die Einheit 1" (Zahlen ohne Vorzeichen nicht).
- **Skizzen** (`sketches.py`, Festlegung 07.12.2026: Python/matplotlib statt PowerPoint): jede Skizze eine
  kleine Funktion aus gemeinsamen Bausteinen (Maßlinie, Strömungspfeile, Flächenmarke, Winkelbogen,
  schiefe Parallelprojektion) im Feld 8 x 6; Sichtfaktoren: Fläche 1 hellrot, Fläche 2 blau (Wunsch des
  Nutzers 07.12.2026: phi_12 gilt von 1 nach 2, und Strahlung vom Warmen zum Kalten liest sich am
  leichtesten); Strömung blau, Wärme und g rot. Bilder für hell und dunkel in `data/sketches/` (200 dpi), `source.sha256` hält die Prüfsumme von
  `sketches.py` fest - `test_gui` meldet veraltete Bilder (`sketches.images_current()`). Die Skizzen zeigen
  nur Geometrie und Formelzeichen der Argumente (dieselbe Skizze dient mehreren Korrelationen); bei den
  unsymmetrischen Stromführungen des Korrekturfaktors tragen die Ströme die Marken Ċ_min und Ċ_max (zwei
  Skizzen je Stromführung aus einem Baustein, `sketches._register`), die Skizze `hx_lmtd` die Temperaturen
  T_h,in, T_h,out, T_c,in, T_c,out der Gleichung für ΔT_log.

## Einheiten

**Wichtig:** Alle Berechnungen erfolgen intern in **SI-Basiseinheiten** (K, Pa, J, W).
Eingaben mit anderen Einheiten (°C, bar, kJ) werden automatisch konvertiert.

| Größe | Interne Einheit (SI) | Eingabe-Beispiele |
|-------|----------------------|-------------------|
| Temperatur T | K | `25 °C`, `298.15 K` |
| Druck p | Pa | `1 bar`, `100000 Pa` |
| Enthalpie h | J/kg | `100 kJ/kg`, `100000 J/kg` |
| Entropie s | J/(kg·K) | `1 kJ/(kg*K)`, `1000 J/(kg*K)` |
| Innere Energie u | J/kg | |
| Spez. Wärme cp, cv | J/(kg·K) | `1000 J/(kg*K)`, `1 kJ/(kg*K)` |
| Gaskonstante R | J/(kg·K) | `287 J/(kg*K)` |
| Dichte rho | kg/m³ | |
| Spez. Volumen v | m³/kg | |
| Energie | J | `1 kJ`, `1000 J` |
| Leistung | W | `1 kW`, `1000 W` |
| Dampfqualität x | - (0-1) | |
| Länge, Wellenlänge λ | m | `5 µm`, `20 cm`, `5e-6 m` |
| Fläche, Volumen | m², m³ | `50 cm^2`, `200 L` |
| Spektrale Emission Eb | W/m³ (Anzeige W/(m²·µm)) | |
| Gesamtemission E | W/m² | |
| Winkel | rad (wie SI) | `30 deg` (-> 0.5236), `10 rad/s`, `15 deg/h` |
| Molmasse | kg/mol (Anzeige kg/kmol) | `28.97 kg/kmol`, `molarmass(IG:N2)` |
| Molare Enthalpie, freie Enthalpie | J/mol (Anzeige kJ/mol) | `h*molarmass(IG:H2O)` |
| Molare Entropie | J/(mol·K) | |
| Spannung, Strom, Faraday | V, A, C/mol | `F = 96485.33212 C/mol` |

### Humid Air Units

| Property | Internal Unit (SI) |
|----------|-------------------|
| Enthalpy h | J/kg_dry_air |
| Humidity ratio w | kg_water/kg_dry_air |
| Relative humidity rh | - (0-1) |
| Partial pressure p_w | Pa |
| Total pressure p_tot | Pa |
| Densities rho_tot, rho_a, rho_w | kg/m³ |
| Dew point temperature T_dp | K (Anzeige: °C wählbar) |
| Wet bulb temperature T_wb | K (Anzeige: °C wählbar) |

### Trigonometrische Funktionen

Eine **Zahl ohne Einheit** ist in den Winkelfunktionen **Grad** (Festlegung der Eingabesprache):

```
cos(60) = 0.5       {60°}
sin(30) = 0.5       {30°}
tan(45) = 1.0       {45°}
acos(0.5) = 60      {Ergebnis in Grad}
asin(0.5) = 30      {Ergebnis in Grad}
atan(1) = 45        {Ergebnis in Grad}
```

Hyperbolische Funktionen (`sinh`, `cosh`, `tanh`) verwenden Radiant.

**Winkel mit Einheit sind intern SI (rad)** wie alle Größen, auch zusammengesetzt (`30 deg` ->
0.5236, `15 deg/h` -> rad/s): `s = alpha*r`, `u = omega*r` stimmen. sin/cos/tan lesen eine
**Winkelgröße in ihrer Einheit** (`sin(alpha)`, `sin(omega*t)`, `cos(w*t)` mit w in deg/h);
asin/acos/atan liefern die Winkelgröße, wenn das Ergebnis als Winkel mit Einheit verwendet wird
(`k = asin(x) + alpha`, Startwert mit Einheit deg), sonst eine Zahl in Grad. Umsetzung
(`parser._angle_function_forms` nach dem Einlesen, `unit_constraints.angle_function_forms`):
Winkel-Exponent jeder Größe aus den Einheiten (deg, rad, rad/s -> 1; Summen/Produkte wie
Dimensionen; Summen: ein Winkel macht die Summe zum Winkel, unabhängig von der Reihenfolge;
widersprechende Gleichungen ausgelassen - rad = 1 erlaubt `u = omega*r` in m/s; nicht bestimmbar
-> Zahl), dann `sin(phi)` -> `sin(value(phi, 'deg'))`, `asin(z)` -> `quantity(asin(z), 'deg')`.
Eine Zuweisung `g = asin(0.5)` bzw. `y = sin(quantity(30, deg))` ist deshalb eine Gleichung,
keine beim Einlesen ausgewertete Konstante (`parser._angle_dependent`). Quellen: Einheiten von
Konstanten, Parameterstudien, Wertelisten, VARY-Grenzen und Startwerten; ohne Einheit 0 (Zahl).
Berechnete Winkel werden in rad angezeigt (umschaltbar deg; `main._angle_quantities`).
Zahl/Größe ohne Einheit in einer Summe mit einem dimensionslosen Winkel (`90 - alpha`,
`omega*t + phi_0`): ein SI-Wert in rad -> Hinweis "ⓘ" (`unit_constraints.angle_sum_numbers`).
Drehzahlen (`rpm`, `U/min` = 1/min) sind keine Winkel je Zeit. Früher waren Winkel intern Grad,
zusammengesetzte (rad/s) aber rad: `sin(omega*t)` und `s = alpha*r` waren still falsch.

## Einheiten-System (v3.0)

### Units Module (units.py)
- Einheiten-Parsing und Konvertierung basierend auf `pint`
- `UnitValue`-Klasse speichert SI-Wert und Original-Einheit
- Automatische Konvertierung zu SI für Berechnungen - für JEDE Einheit (auch cm², L,
  kW/m², kW/(m²K), mPa·s, mm²/s, µm); die Einheiten-Strings sind nur Anzeige-Labels
- Startwerte aus der Einheit über die Dimension (`get_initial_from_unit`), z.B.
  K → 350, delta_K → 10, W/(m²K) → 10, 1/K → 0.0034
- Unterstützte Einheiten: °C, K, bar, Pa, kJ, W, kg/s, m²/s, W/m²K, µm, etc.

### Unit Constraints Module (unit_constraints.py)
- **Zweistufige Einheiten-Ableitung** (wie Olsson 2025, "Improved Unit Inference and Checking in
  Modelica", Dymola): Stufe 1 = lokale Propagation (`_infer_dimensions`, hält lesbare Labels wie
  kW, kJ/kg); Stufe 2 = vollständige Hindley-Milner-Ableitung nach Kennedy (`_complete_inference`):
  jede Gleichung/jeder Teilausdruck liefert eine Einheiten-Gleichung (Summe: gleich, Produkt:
  Exponenten addieren, x^n: n-fach, sqrt: halb, sin/exp/ln: Argument dimensionslos; Zahlen in
  Produkten dimensionslos, allein in Summen beliebig) - ein lineares System in den Exponenten der
  SI-Basiseinheiten, gemeinsam exakt (Brüche) eliminiert. Findet gekoppelte Einheiten
  (a*b = X, a/b = Y; v*x = w, v*v = k). Widersprüchliche Gleichungen werden ausgelassen.
  Variable Exponenten (y^n): nur Exponent dimensionslos, keine Willkür-Inferenz der Basis
- **Fehlende Einheitenangaben** (`missing_unit_annotations`): Größen, deren Einheit aus den
  Gleichungen nicht folgt, und je Gruppe die freien Größen der Elimination (Rang-Defekt) -
  gibt man deren Einheit an, folgen alle übrigen. GUI-Hinweis "Einheit nicht bestimmbar ...
  Einheit von q angeben" (nur in Blättern mit Einheiten). Angabe als Startwert mit Einheit
  (`parser.start_value_units`)
- **Einheiten-Propagation**: Leitet Einheiten für berechnete Variablen ab
- **Dimensionsanalyse**: Verwendet AST-Parsing für algebraische Ausdrücke
- **Rückwärts-Propagation**: Bei `q = h*dT` wird `h = q/dT` abgeleitet
- **Konsistenzprüfung**: Warnt bei inkonsistenten Einheiten; bei einer Summe mit verschiedenen
  Einheiten nennt die Warnung Terme und Einheiten und als Größe den Verdächtigen
  (`_incompatible_sum`: "h_9 - h_11s: h_9 in J/kg, h_11s dimensionslos (ohne Einheit eingegeben?)");
  ist die dimensionslose Größe berechnet, nennt sie die ohne Einheit eingegebene Größe, von der sie
  die Dimension über Summen erbt (`_dimensionless_sources`: T_B - T_s mit T_s = -10 -> T_s)
- **Additive Ketten**: Bei `A + B - C = 0` erhalten alle Terme die gleiche Dimension

**Wichtige Funktionen:**
- `propagate_all_units_complete()`: Einheiten-Propagation (Stufe 1 `_infer_dimensions`, Stufe 2
  `_complete_inference`); `analyze_equation()`, `propagate_all_units()` und
  `compute_expression_dimension()` sind dünne Hüllen darum (Test-Schnittstelle)
- `check_all_unit_consistency()`: Einheitenwarnungen (Einheiten in value()/quantity() sind Text,
  keine Namensliste); gleicher Warnungstext in mehreren Gleichungen einmal mit allen Gleichungen
  (`_merge_same_warnings`)
- Schlüsselwort-Argumente je Funktionsfamilie (`function_argument_unit`): `x=` ist bei Stoffwerten
  der Dampfgehalt, bei HumidAir die Feuchtebeladung (= `w`, kg/kg)
- ln-Regel: nur Paare `c*ln(a) - c*ln(b)` mit gleichem Faktor machen a und b gleichartig
- Anzeige-Labels: Gleichstand -> zuerst im Blatt gefunden (nicht Alphabet); die in `value(x, Einheit)`
  genannte Einheit ist eine Angabe (Q_a in kWh/m²); Energie je Fläche nur aus Leistung mal Zeit
  als kWh/m² (sonst N/m, gleiche Dimension)
- `temperature_sum_conflicts()`: Summen von Temperaturen, die mit keinem Charakter (absolut 1 /
  Differenz 0) aufgehen - typisch eine Differenz in °C angegeben (GUI: Fehler, `_point_sum_errors`).
  Gesetz-Summanden (`Q/(m*c)`, `EER*(T_c - T_0)`) zählen offen als Temperatur (mal Zahlenfaktor)
  oder Differenz - sie nehmen die übrige Summe nicht von der Prüfung aus

### Einheiten-Syntax

```
T_s = 90 °C              {Temperatur}
p = 1 bar                {Druck}
sigma = 5.67e-8 W/m^2K^4 {Stefan-Boltzmann}
L = 4 µm                 {Wellenlänge}
h = 25 W/m^2K            {Wärmeübergangskoeffizient}
A = 20 cm2               {Exponent auch ohne ^: m2, m3/h, kg/m3, W/m2K, W/m2K4}
U = 0.3 W/(m²·K)         {Malpunkt erlaubt}
sigma = 5.67e-8 W/(m²·K⁴) {hochgestellte Exponenten: alle Ziffern und ⁻ (s⁻¹, kg·m⁻³) -> ^n}
```

- **Positivliste der Einheitenzeichen** (Festlegung 10.11.2026, `units.unit_not_allowed`, geprüft in
  `unit_value_strict` und für `value()`/`quantity()`): pint liest fast jede Buchstabenfolge als Einheit
  (`5 Min` = Mega-Inch = 127 km, `75 PS` = Petasiemens, `20 qm`, `5 M`, `20 ct/kWh`, `T = 20 Grad` =
  Giga-Radiant, `35 m^3/(h*P)` mit P = Poise). Als Eingabe gelten nur: die Zeichen aus den eigenen
  Tabellen (`_program_unit_symbols`) und `_EXTRA_UNITS` (d, a, sr, in, ppm, ha, PJ, EJ, gon, turn);
  ein SI-Vorsatz (`_SI_PREFIXES`) vor einer SI-Einheit (`_PREFIXABLE_UNITS`), wenn pint das Zeichen
  genauso liest (`hbar` ist bei pint die Planck-Konstante); zusammengeschriebene Zeichen wie bisher
  (kgK). Eine Ziffer 1 direkt nach einem Zeichen ist kein Exponent (`h3 = 2 h1`: Malzeichen vergessen
  - früher 2 Stunden). `KW`, `KJ`, `KPa` werden mit Hinweis auf die Schreibweise gemeldet (früher
  still K·W), ausgeschriebene Namen mit dem Zeichen (`sec` -> s). Die Liste gilt nur für eingegebene
  Einheiten, nicht für intern erzeugte Labels. Alle 81 verschiedenen Einheiten der 134 Lehrbeispiele
  sind zulässig. Aliase (U/min, rpm, W/mK) gelten als Ganzes. Griechisches μ (U+03BC) wie das
  Mikro-Zeichen (U+00B5); `in` (Zoll) auch in `value(d, in)`
- Unbekannte Einheiten sind ein **Fehler** ("Unbekannte Einheit 'qcm'") - früher wurde
  der Zahlenwert stillschweigend unumgerechnet übernommen. Auch eine Einheit, die pint liest, aber
  nicht nach SI umrechnen kann, ist ein Fehler (nie unumgerechnet weiterrechnen).
- Zusammengeschriebene Zeichen (`units._compound_symbol`, im Zähler, im Nenner und in Klammern gleich:
  `kJ/kgK` = `kJ/(kgK)`): was pint als Ganzes kennt, liest pint (`kg/kWh`, `1/kPa`, `kg/MJ`, `W/hPa` -
  Präfixe bleiben Präfixe; früher k = Boltzmann-Konstante, M = molar). Ein unbekanntes Zeichen (`kgK`,
  `cmK`, `kg°C`) zerlegt das Programm nur an einer Zeichengrenze (vor einem Großbuchstaben bzw. vor
  °C/°F) und nur in Einheitenzeichen, die es selbst verwendet (`_program_unit_symbols`, aus den eigenen
  Tabellen). Wörter wie Tag, Std, sek, Pers, Jahr sind damit unbekannte Einheiten - früher wurden sie in
  alles zerlegt, was pint kennt (`l/Tag` = Tesla·Jahr·Gramm, `km/Std` = Stokes·Tag, ohne Meldung).
  Feste Schreibweise: m vor einer Temperatureinheit in einer zusammengesetzten Einheit ist das Meter
  (`W/mK`, `W/(mK)`, `W/m°C` = W/(m·K), nicht W/Millikelvin); `mK` allein bleibt Millikelvin
- `UnitValue.from_si_base` rechnet für jede Einheit zurück (auch `°C/h`, `kW/°C`: Quantity statt
  Multiplikation, sonst Nullpunkt und Faktor aus `unit_affine`) - nie der SI-Wert unter dem Label
- Einheiten-Auswahl (`get_compatible_units`): Liste gleicher Dimension UND gleichen Winkel-Exponenten
  (rad ist in pint dimensionslos - 1/h, rpm, Hz bekamen sonst die Liste von rad/s)
- °C/°F in zusammengesetzten Einheiten sind Kelvin-Differenzen (`2 °C/h`, `1/°C`, `W/(m²·°C)`)
- Drehzahl: `rpm`, `U/min` = 1/min, `rps`, `U/s` = 1/s (Umdrehungen je Zeit, u = π·D·n; pint
  rechnete rpm als 2π/min und U als Enzym-Einheit)
- Ohm: `ohm`, `Ω`, `Ω` (U+2126), `Ohm` (auch kΩ, mΩ, `Ω*cm²`) - früher Syntaxfehler bzw. unbekannt
- Einheiten in Funktionsargumenten werden auf die Dimension geprüft: `T=` Temperatur,
  `p=`/`p_tot=` Druck, `h=` J/kg, `s=` J/(kg·K), `x=`/`rh=`/`w=` dimensionslos, Strahlung
  `(T, λ, ...)` - `enthalpy(water, T=20 Grad, p=1 bar)` ergibt eine Fehlermeldung.

### Konsistente SI-Berechnung

Mit SI-Basiseinheiten funktioniert die Einheiten-Arithmetik korrekt:
```
{Ideale Gasgleichung: p*v = R*T}
T = 20 °C               {wird zu 293.15 K}
R = 287 J/(kg*K)        {bleibt 287 J/(kg·K)}
p = 1 bar               {wird zu 100000 Pa}
p*v = R*T               {v = 287*293.15/100000 = 0.84134 m³/kg}
```

### Automatische Einheiten-Ableitung

Bei Gleichungen wie:
```
q_dot = h*(T_s - T_inf)
```
wird automatisch erkannt, dass `q_dot` die Einheit `W/m²` hat.

### Einheiten-Propagation bei Addition/Subtraktion

Bei Gleichungen mit Addition/Subtraktion müssen alle Terme die gleiche Dimension haben.
Die Einheiten-Propagation erkennt dies automatisch:

```
{Massenbilanz - m_dot_3 wird automatisch als kg/s erkannt}
m_dot_1 = 1 kg/s
m_dot_2 = 2 kg/s
m_dot_1 + m_dot_2 - m_dot_3 = 0

{Energiebilanz - h_3 wird automatisch als kJ/kg erkannt}
h_1 = 100 kJ/kg
h_2 = 200 kJ/kg
m_dot_1*h_1 + m_dot_2*h_2 - m_dot_3*h_3 = 0
```

**Funktioniert für:**
- Beliebige Anzahl von Termen: `A + B + C + D + E - F = 0`
- Komplexe Ausdrücke: `dT/ln(T2/T1) + dT2*sin(x) + dT5*22 = 0`
- Numerische Konstanten (0, 1, etc.) werden ignoriert - sie sind dimensional neutral

### Dimensionslose Größen

Dimensionslose Zahlen werden automatisch erkannt:
- Nusselt-Zahl: `Nu = h*L/k`
- Grashof-Zahl: `Gr = g*beta*L^3*dT/nu^2`
- Prandtl-Zahl: `Pr = nu/alpha`
- Strahlungsanteile: `F = Blackbody(T, lambda1, lambda2)`

### Unterstützte Einheiten-Typen

| Kategorie | Einheiten |
|-----------|-----------|
| Temperatur | °C, K, °F |
| Temperaturdifferenz | K (Eingabe und Anzeige; intern delta_K) - aus der Struktur, nicht aus dem Namen |
| Druck | bar, Pa, kPa, MPa, atm, psi |
| Energie | kJ, J, kWh |
| Leistung | kW, W |
| Kraft | N, kN |
| Beschleunigung | m/s², m/s^2 |
| Masse | kg, g |
| Massenstrom | kg/s, kg/h |
| Wärmestromdichte | W/m² |
| Wärmestrom je Länge | W/m, kW/m |
| Wärmeübergangskoeff. | W/m²K |
| Wärmedurchlasswiderstand | m²K/W |
| Wellenlänge | µm, nm, m |
| Stefan-Boltzmann | W/m²K⁴ |
| Kinematische Viskosität | m²/s |
| Wärmeleitfähigkeit | W/mK |

### Temperaturdifferenzen (immer in K)

**Festlegung:** `°C`/`°F` sind IMMER absolute Temperaturen (Offset); Temperaturdifferenzen
werden in `K` eingegeben (K hat keinen Offset - der SI-Wert ist für Temperatur und
Differenz derselbe). Damit ist jeder Zahlenwert ohne Blick auf den Namen richtig; es gibt
KEINE Namenskonvention mehr (früher: `dT...`/`delta...`).

Ob eine Größe eine absolute Temperatur (Gewicht 1) oder eine Differenz (0) ist, folgt aus
der Struktur (`unit_constraints._resolve_temperature_weights`, ohne Namen):
- in °C/°F eingegeben: absolut; in K eingegeben: offen (aus den Gleichungen bestimmt,
  `open_temperatures`)
- `T_1 - T_2` Differenz; `T_abs ± Differenz` absolut; `(T_1 + T_2)/2` absolut;
  `T=`-Argumente von Stoffwert-/HumidAir-/Strahlungsfunktionen absolut
- jede Temperaturgröße ist absolut ODER Differenz: in `T_2 = T_1 + x` (T_1 absolut) ist
  daher x die Differenz und T_2 absolut (`_integral_weight_candidates`)
- Anzeige zusätzlich (niedrigste Priorität, `differences_in_products=True`): eine Temperatur
  in einem Produkt/Quotienten, dessen Dimension KEINE Temperatur ist, ist eine Differenz
  (Konvention wie COMSOL): `Q = m*c*(T1 - T2)` -> (T1 - T2) Differenz, mit T1 absolut also
  T2 absolut (°C); `Q = m*c*theta` -> theta Differenz (K). Nur Kandidaten mit Ergebnis 0/1
  (Mittelwert (T_1 + T_2)/2 im Produkt bleibt absolut). Mathematischer Hintergrund: absolute
  Temperaturen sind Punkte (Torsor), Differenzen Vektoren (Punkt - Punkt = Vektor,
  Punkt ± Vektor = Punkt, Punkt + Punkt undefiniert)
- Anzeige zusätzlich: eine Temperatur-VARIABLE mit ganzzahligem Exponenten >= 2 (`sigma*T^4`)
  ist absolut (Kelvin-Verhältnisskala); gebrochene Exponenten/Summen als Basis bleiben offen
  (`(T_s - T_inf)^(1/3)`). Damit: `dT_solar = T_ms - T_s` mit T_ms, T_s aus T^4 -> Differenz
- Anzeige, **Wurzelregel** als Gegenstück dazu (`_temperature_root`, `_root_candidates`, 16.12.2026;
  ToDo des Nutzers vom 09.12.): die umgestellte Form derselben Gleichung soll denselben Charakter
  ergeben. Steht eine Temperatur als n-te Wurzel (`x^(1/n)` mit ganzzahligem n >= 2, `sqrt`) eines
  Ausdrucks OHNE Temperaturgrößen - `T_r = (J/sigma#)^(1/4)`, die Kelvin kommen aus der Einheit einer
  Größe -, ist sie wie in `sigma#*T_r^4 = J` absolut (gleiche, niedrigste Priorität wie die Potenzregel).
  Der Nullpunkt-Test entscheidet in einer solchen Gleichung nicht mehr: er hielt die Größe für eine
  Differenz (sie "verschiebt sich nicht mit"), sie erschien nur in K, und die Auswahl bot kein °C an
  (Strahlungstemperatur eines Fühlers, Beispiel 2.16). Enthält die Wurzel Temperaturgrößen, folgt der
  Charakter aus ihnen: alle Differenzen -> Differenz (`sqrt(dT_1*dT_2)`, geometrisches Mittel - erschien
  bis 4.4.0 als absolute Temperatur: 17,3 K als -255,8 °C), alle absolut -> absolut; gemischt oder offen:
  keine Aussage. Eine Summe entscheidet davor (`dT = (q/a_2)^(1/2)` mit `T_m = T_a + dT` -> Differenz).
  Grenze wie bei der Potenzregel: eine NUR als Wurzel stehende Größe mit einem Koeffizienten je K²
  (`dT = (q/a_2)^(1/2)` ohne weitere Verwendung) wird wie `a_2*dT^2 = q` als absolut gelesen (vorher K;
  in der Auswahl lässt sich K wählen)
- Anzeige, vor der Produktregel: **Nullpunkt-Test** mit der Lösung (`_zero_point_candidates`,
  `main._zero_point_evaluator`): eine Gleichung bleibt gültig, wenn der Nullpunkt der
  Temperaturskala verschoben wird - absolute Temperaturen verschieben sich mit, Differenzen
  nicht. Je freier Temperaturgröße (übrige mit Charakter 0/1) numerisch: `dT = Q/(m*c)`,
  `x = q*R_si`, `y = (dT/dt)*t` -> Differenz (K); Mischung `m_3*T_3 = m_1*T_1 + m_2*T_2` mit
  m_3 = m_1 + m_2 -> absolut (°C). Nur für Gleichungen, die in allen Temperaturen linear sind
  (nicht sigma*T^4, Korrelationen, Stoffwertfunktionen), nur Ergebnis genau 0 oder 1;
  physikalische Gesetze in Kelvin (`p*v = R*T`, `T = p*v/R`) ergeben wie die Produktregel K.
  Umgestellte Formen derselben Gleichung (`Q = m*c*dT` / `dT = Q/(m*c)`) erhalten denselben
  Charakter
- nicht bestimmbar: berechnete Größen gelten als absolut (°C nach Settings; Startwerte wie
  absolut), in K eingegebene Größen werden wie eingegeben in K angezeigt
  (`main._kelvin_display`) - eine in K eingegebene Differenz erscheint nie als -263 °C
- Anzeige: berechnete Größen, deren Charakter nicht bestimmbar ist und die über die Gleichungen nur mit
  ebensolchen, in K eingegebenen Größen zusammenhängen, erscheinen wie eingegeben in K
  (`main._kelvin_like_inputs`: `dT = 10 K`, `dT_h = dT/2` erschien als -268.15 °C; ebenso `2*dT`,
  `a - b`). Trifft die Kette auf eine Temperatur mit bestimmtem Charakter oder eine in °C eingegebene,
  bleibt es bei der Vorgabe
- Anzeige: eine als Summe von Temperaturen DEFINIERTE Größe (`dT = T_1 - T_2`), deren Charakter sonst
  nicht bestimmt ist, erhält ihn aus ihren Summanden (`_settle_defined_sums`) statt eines eigenen
  Vorgabewerts - sonst wäre Punkt - Punkt ein Punkt (`T_2 = T_1*(p_2/p_1)^k`, `dT = T_1 - T_2`:
  324 K erschienen als 51 °C). In K eingegebene Summanden ohne bestimmten Charakter bleiben offen
- Anzeige: die Produktregel gilt nicht in einem Gesetz auf der Verhältnisskala Kelvin
  (`_ratio_scale_law`): steht eine sicher absolute Temperatur als Faktor in einem Produkt/Quotienten
  ohne Temperatur-Dimension (`p_1/T_1 = p_2/T_2`, `1 - T_u/T_m`), sind die übrigen Temperaturen dort
  keine Differenzen (sonst T_2 "Differenz" und `dT = T_1 - T_2` absolut: 58.9 K als -214 °C). Ebenso
  eine Mischung, deren Gewichte sich nicht zu eins ergänzen (`m_3*T_3 = m_1*T_1 + m_2*T_2` mit
  m_3 ungleich m_1 + m_2, verschiedene Wärmekapazitäten): T_3 ist absolut (früher über die
  Produktregel in K angezeigt)
- Schwingt die Iteration der Charaktere (zwei Größen bestimmen sich gegenseitig aus verschiedenen
  Regeln), sind die wechselnden Größen nicht bestimmt (früher hing das Ergebnis von der Zahl der
  Durchläufe ab)
- Faktor auf der Verhältnisskala (`DimensionInfo.ratio`): eine dimensionslose Zahl, gebildet mit einer
  ABSOLUTEN Temperatur (`T_2/T_1`, `ln(T_2/T_1)`, `1 - T_u/T_m`). Differenz mal diesem Faktor ist
  nicht notwendig eine Differenz - `T_m = (T_2 - T_1)/ln(T_2/T_1)` (thermodynamische
  Mitteltemperatur) bleibt offen und ist absolut verwendbar (früher Fehlalarm "Kombination
  absoluter Temperaturen", sobald T_m als `T=` oder in `T_m - T_u` stand). Die mittlere
  logarithmische Temperaturdifferenz (Quotient zweier Differenzen) bleibt eine Differenz
- Grenze: `T_id = p*v/R` (kein Faktor mit sicher absoluter Temperatur) mit `dT = T_1 - T_id` ist
  strukturell nicht von `theta` aus `Q = m*c*theta` mit `T_2 = T_1 - theta` zu unterscheiden -
  gelesen wird die zweite Form (dT absolut); eindeutig ist die Schreibweise `dT = T_id - T_1`
- Umrechnung im Excel-Stil `T + 273.15` (`scale_offset_literals`): eine Zahl gleich dem
  Nullpunkt einer Temperaturskala (273.15, 459.67 - aus pint) in einer Summe mit einer
  Temperatur -> Hinweis "ⓘ": T ist bereits in K, die Zahl verschiebt den Nullpunkt erneut
- Zahl ohne Einheit in einer Summe mit einer in einer Nicht-SI-Einheit eingegebenen Größe
  (`24/(24 - t_S)` mit t_S = 2 h -> 24 s; `si_number_literals`, ohne Temperaturen, dimensionslose
  Summen und 0) -> Hinweis "ⓘ" (die Zahl ist ein SI-Wert)
- **Gerechnet wird IMMER in Kelvin** - keine Regel rechnet eine Gleichung auf einer anderen
  Skala oder deutet Zahlen nach dem Zusammenhang um (allgemeingültig).
- **Summe von Temperaturpunkten ohne festgelegten Ursprung ist ein Fehler** (affines Modell, Punkte
  und Differenzen wie mp-units/pint): Summanden mit Faktor ±1, deren Koeffizientensumme weder 1
  (Punkt: Mittelwert, 2*T_2 - T_1) noch 0 (Differenz) ist (`temperature_sum_conflicts`):
  T_3 = T_1 + T_2 hinge vom Nullpunkt ab (°C-Zahlenwerte 60 °C, Kelvin-Werte 333.15 °C) ->
  `main._point_sum_errors`: keine Lösung, Meldung mit Zeile und den eindeutigen Schreibweisen
  (`unit_constraints.numeric_value_form`: `value(T_3, °C) = value(T_1, °C) + value(T_2, °C)` bzw.
  in K; value() legt den Ursprung fest). Ebenso eine Differenz in °C (`x = 10 °C`, T_2 = T_1 + x).
  Summanden, die eine Temperatur skalieren (`T_1*(p_2/p_1)^0.286`, `2*T_1`, `T_1*r`,
  `EER_C*(T_c - T_0) = T_0`; `_kelvin_law_term`), sind Gesetze auf der Verhältnisskala Kelvin
  (Festlegung der Eingabesprache) und werden nicht geprüft
- Anzeige: Differenzen in K (`pretty_unit('delta_K')` = 'K', DIN 1345 / ISO 80000-5; die
  Einheiten-Auswahl bietet nur K an - °C/°F sind immer absolut), absolute Temperaturen nach
  Settings (°C/K)

## Bekannte Einschränkungen / Design-Entscheidungen

0. **Temperaturskala / Zahlenwertgleichungen**: Temperaturen werden intern in Kelvin
   gerechnet. Physikalische Gesetze (p·v = R·T, σT⁴, Isentrope) funktionieren direkt;
   Formeln, die nur für Zahlenwerte in bestimmten Einheiten gelten (Heizkurve in °C,
   Magnus-Formel, cp(ϑ)-Polynome, h = 5.7 + 3.8·v), werden mit `value(x, Einheit)` und
   `quantity(z, Einheit)` geschrieben (units.unit_number/unit_quantity, Nullpunkt und Faktor
   aus pint; Winkel intern rad, `value(alpha, deg)` = Zahlenwert in Grad). Ohne diese Funktionen: falsches Ergebnis ohne Meldung -
   eine Zahlenwertgleichung ist strukturell nicht von einem Gesetz in K unterscheidbar.
   Die Einheiten-Ableitung kennt beide Funktionen (Argument von value hat die Dimension der
   Einheit, quantity liefert sie; °C/°F -> absolute Temperatur; falsche Einheit -> Warnung).

1. **T und p auf der Sättigungslinie** (Sattdampf mit T und p angegeben) -> Meldung "Dampfgehalt
   angeben (x=1 ...)" statt der englischen CoolProp-Meldung.
   **Unter dem Tripelpunkt**: Dampf und Sättigung über der festen Phase richtig (Wasser -10 °C:
   259.9 Pa über Eis); wo die kondensierte Phase gebraucht wird, die unterkühlte Flüssigkeit mit
   Hinweis "ⓘ"; Meldung im Gebiet der festen Phase und jenseits der Stabilität (siehe Thermodynamik).
   Für die feste Phase selbst gibt es keine Stoffdaten.
   **Dampfgehalt x**: nur Rundungsfehler (±1e-6) werden auf [0, 1] begrenzt; x deutlich
   außerhalb (x = 2, x = quality(...) = -1 eines einphasigen Zustands) ist eine Meldung
   "Dampfgehalt x = … liegt außerhalb von 0 ... 1" (thermodynamics.py) - für den Solver ein
   ungültiger Iterationspunkt. `quality()` liefert außerhalb des Nassdampfgebiets -1
   (unterkühlt, überhitzt, überkritisch) - für jedes Eingabepaar (CoolProp liefert für rho mit u/h/s
   10000; `calculate_property` bildet alles außerhalb 0 ... 1 auf -1 ab) - dann Hinweis "ⓘ"
   (`main._single_phase_quality_hints`: jeder quality-Aufruf wird mit der Lösung ausgewertet, in einer
   Parameterstudie an allen Punkten).

2. **Volumen als Input**: `v` wird intern zu Dichte umgerechnet (`rho = 1/v`), da CoolProp mit Dichte arbeitet.

3. **Indirekte Berechnungen**: Manche Kombinationen (z.B. `quality(water, h=2000, T=0)`) werden von CoolProp nicht direkt unterstützt. Workaround: Als iteratives Problem formulieren:
   ```
   h_ziel = 2000
   T = 0
   h_berechnet = enthalpy(water, T=T, x=x)
   h_berechnet = h_ziel
   ```

4. **Manuelle Startwerte**: Bei sehr speziellen Gleichungssystemen kann der Dialog "Solve → Initial Values..." zur manuellen Anpassung verwendet werden. Die Werte stehen danach als Block `{$Startwerte ... $}` im Blatt und werden mit der Datei gespeichert.

5. **Mehrdeutige Wurzeln**: Bei mehreren Lösungen wird die dem Startwert nächstgelegene
   gewählt (Startwert manuell bzw. aus der Einheit, sonst 1) - bei Bedarf Startwert im
   Dialog setzen (wird als Block `{$Startwerte ... $}` im Blatt gespeichert).

## GUI-Features

- File: New, Open, Save, Save As (.hes, .txt), Export PDF (Gleichungen und/oder Lösung)
- **Rückfrage bei ungespeicherten Gleichungen** (Issue #4, 16.12.2026; `main._confirm_discard`): Examples,
  New, Open und das Schließen (Fensterknopf, File > Exit, macOS Cmd+Q über `::tk::mac::Quit`) ersetzten das
  Blatt bisher ohne Rückfrage. Gefragt wird nur, wenn der Editor Text enthält, der seit dem Speichern,
  Öffnen bzw. Einfügen des Beispiels geändert wurde (`_has_unsaved_changes`: Tks `edit_modified`, von
  `_reset_document_state`, `_save_to_file` und `_insert_example` zurückgesetzt): Ja speichert (Save bzw.
  Save As) und fährt nur fort, wenn wirklich gespeichert wurde, Nein verwirft, Abbrechen lässt alles stehen.
  Das Beispielblatt ist ein Blatt OHNE Dateinamen (`current_file = None`) - vorher überschrieb Save nach
  Examples die zuvor geöffnete Datei mit dem Beispiel. Clear All bleibt ohne Rückfrage (per Undo
  rückgängig). Tests und Prüfskripte ersetzen `messagebox.askyesnocancel`; die Rückfrage erkennt man am
  Titel `main.UNSAVED_TITLE`
- **Konstanten einfügen**: Schaltfläche "Constants ▾" über den Gleichungen bzw. Edit > Insert Constant -
  Menü mit Name, Wert, Einheit, Bedeutung; die Auswahl fügt `name#` an der Schreibmarke ein
  (`insert_constant`)
- **Funktionen der Wärmeübertragung einfügen**: Schaltfläche "Functions ▾" neben Constants bzw. Edit >
  Insert Function - Menü mit den vier Familien, jede öffnet das Auswahlfenster (`function_browser.py`,
  `show_function_browser`; ein offenes Fenster wird nach vorn geholt). Links Kacheln mit Skizze je Gruppe,
  rechts große Skizze, Formel, Bezugslänge bzw. Definitionen (NTU, C*), Gültigkeit, Argumente, Quelle und der änderbare Text für das
  Blatt; Insert (oder Doppelklick auf eine Kachel) fügt Kommentarzeile(n) und Aufruf als eigene Zeilen an
  der Schreibmarke ein (`insert_function_text`, ein Undo-Schritt) und schließt das Fenster. Bilder als
  `CTkImage` mit hellem und dunklem Bild (schaltet mit dem Erscheinungsbild um); fehlt eine Bilddatei,
  zeichnet `sketches.image` sie im Speicher. Das Fenster ist nur über einem SICHTBAREN Hauptfenster
  "transient": mit verstecktem Hauptfenster (GUI-Tests) fand Tk für den rollbaren Bereich mit Kacheln keine
  Ruhelage und `update()` kehrte nicht zurück. Beim Schließen bricht das Fenster die Zeitgeber seiner Teile ab
  (`function_browser.cancel_timers`): jedes CTkTextbox (customtkinter 5.2) hält eine after-Schleife mit einem
  lambda am Laufen und beendet sie beim Zerstören nicht; Tk löscht den Rückruf, der Zeitgeber feuert 0.2 s
  später trotzdem - und weil tkinter Rückrufe nach ihrer Speicheradresse benennt, traf er in der Menüprüfung
  (71-mal öffnen, einfügen, schließen) Rückrufe der Kacheln des nächsten Fensters ("<lambda>() missing 1
  required positional argument"). Die Hilfe-Fenster haben dieselbe Eigenheit der Bibliothek, dort ohne
  beobachtete Folge
- **Kommentare im Editor blau** (Wunsch des Nutzers 16.12.2026: "im Editor sollten die Kommentare auch
  eingefärbt sein ... verwende blau"; `main._highlight_comments`, Marke `COMMENT_TAG` am Tk-Textfeld,
  Farbe `COLORS["comment"]` hell/dunkel): dieselbe Erkennung wie beim Einlesen (`parser.comment_mask`, je
  Zeichen) - beide Kommentararten, mehrzeilig, ein nicht geschlossener Kommentar bleibt in Textfarbe (so
  liest ihn auch der Parser). Aktuell gehalten von der Überwachung der Zeilennummern
  (`_watch_line_numbers`: Text bzw. Erscheinungsbild geändert -> neu färben, höchstens 0.1 s später;
  `refresh_comment_colors()` sofort, `comment_ranges()` für Tests); die Marke liegt unter der Auswahl.
  Im PDF ebenfalls blau (`pdf_export.COLORS["comment"]`; Issue #3 verlangte grün, der Nutzer am 16.12.2026: "im PDF auch blau")
- **Zeilennummern** neben den Gleichungen (`self.line_numbers`, ein tk.Canvas links vom Editor;
  View > Line Numbers bzw. F7, Vorgabe: eingeblendet). Gezeichnet aus `dlineinfo` der sichtbaren Zeilen
  in der Schrift des Editors; `_watch_line_numbers` vergleicht zehnmal je Sekunde eine kleine Signatur
  (erste sichtbare Zeile, Zeilenzahl, Schrift, Höhe, Erscheinungsbild) und zeichnet nur bei Änderung -
  Tk meldet Textänderungen nicht als ein Ereignis. `refresh_line_numbers()` zeichnet sofort (Tests)
- **Hell/Dunkel** (`toggle_theme`: Schaltfläche ☀/☾, View > Light Mode (Projector), F6): `COLORS` enthält
  je Farbe (hell, dunkel); `ctk.set_appearance_mode` färbt alle customtkinter-Widgets um, auch offene
  Dialoge. Hell = weißer Grund, schwarze Schrift (Projektor im Hörsaal). Nur Tk-eigene Teile brauchen
  `theme_color()` (Canvas der Zeilennummern, ttk-Stil). Neue Widgets: Farben immer aus `COLORS`, bei
  Schaltflächen/Auswahlfeldern auf Flächenfarben `text_color=COLORS["text"]` setzen (das Standard-Weiß
  wäre auf hellem Grund unlesbar)
  **Farben in Karteireitern und rollbaren Bereichen**: ein Karteireiter (CTkTabview) gibt seine Farbe
  als FESTEN Wert des gerade gültigen Erscheinungsbilds weiter, und an einem CTkScrollableFrame endet
  die Weitergabe an die Kinder - mit `fg_color="transparent"` blieben Ergebniszeilen, Tabellenkopf und
  Residuals im hellen Modus schwarz (Bild des Nutzers 10.11.2026). Daher: rollbare Bereiche mit
  eigenem Farbpaar (`fg_color=COLORS["bg_input"]`), und `toggle_theme` leitet übernommene feste
  Hintergrundfarben neu ab (`_refresh_backgrounds`). Der Trennbalken zwischen den Panels ist ein
  `tk.PanedWindow` (der des ttk-Widgets folgt auf macOS dem Erscheinungsbild des Systems: schwarzer
  Balken im hellen Modus); Aufteilung 2 : 1 über `_place_sash`/`_remember_sash`. Geprüft wird in
  `test_gui.py` an den TATSÄCHLICH gezeichneten Farben (`drawn_color_problems`: Tk-Optionen der
  Zeichenflächen, Beschriftungen, Textfelder) - nicht an den Einstellungen der Widgets, die den Fehler
  nicht zeigten
- **Reiter Arrays** (`array_table.py`, `main._show_arrays`; Wunsch des Nutzers 16.12.2026: "die arrays ...
  nicht im solution window anzuzeigen sondern einen eigenen Reiter mit einem Table ... zeilen sind dann die
  nummern und die spalten die variablen ... inkl. einheiten ... schieber ... damit hätte man einen besseren
  Überblick"): Größen mit Index (`parser.indexed_name`) stehen NICHT in der Ergebnisliste, sondern als
  Tabelle - Zeilen = Index, Spalten = Größen (alphabetisch), Einheit im Spaltenkopf; in der Liste steht
  ein anklickbarer Verweis (`arrays_hint`). Der Reiter erscheint nur, wenn das Blatt solche Größen enthält
  (`CTkTabview.insert(1, ...)`; beim Entfernen Tabelle und Fläche selbst zerstören - `delete` nimmt die
  Fläche nur aus der Anzeige, ihre Zeichenflächen blieben mit alten Farben bestehen). Das Widget zeichnet
  auf vier Tk-Zeichenflächen (Ecke, Kopf, Indexspalte, Zellen) wie die Zeilennummern: Kopf und Indexspalte
  bleiben beim Rollen stehen (gleiche Rollschritte auf allen Flächen), Schieber für Zeilen und Spalten,
  Mausrad senkrecht und mit Umschalt waagrecht; `redraw()` nach dem Umschalten des Erscheinungsbilds. Es
  kennt weder Löser noch Einheiten. Einheit einer Spalte: gemeinsame Anzeige-Einheit der Elemente wie in
  der Liste; Klick auf den Kopf (Marke ▾) öffnet die Auswahl, `set_array_unit` rechnet alle Elemente aus
  dem SI-Wert der Lösung um. Haben die Elemente verschiedene Einheiten (jedes ist eine eigene Größe),
  steht die Einheit in der Zelle und der Kopf bleibt leer; ein fehlendes Element ist eine leere Zelle; in
  einer Parameterstudie zeigt die Zelle die Reihe wie die Liste (`[n× erster→letzter]`). PDF: dieselbe
  Tabelle (Abschnitt "Arrays"), Elemente einer Studie zusätzlich in der Studientabelle
- Ergebniszeile: Wert und Einheit werden vor dem Namen eingepasst - bei schmaler Spalte weicht der Name,
  der Wert wird nie beschnitten (`5.670374e-08` erschien als "670374e-08"). **Wertespalte**
  (`_fit_value_column`, 16.12.2026): so breit, wie der längste angezeigte Wert braucht (60 ... 120, für
  alle Zeilen gleich; nach einer anderen Einheit neu gemessen) - mit den früher festen 120 blieben dem
  Namen in der schmalen Liste 38 Pixel, und `C_pipe[1]`, `C_pipe[2]`, `C_pipe[3]` erschienen dreimal als
  "C_pipe" (am Bild des Rohrnetz-Beispiels bemerkt und im Fenster ausgemessen). Reicht der Platz dennoch
  nicht, wird der Name in der MITTE gekürzt (`main.fitted_name`, `_fit_row_name` am `<Configure>` des
  Namensfelds - gemessen wird das Namensfeld selbst, sein inneres Textfeld ist bei dem Ereignis noch nicht
  angeordnet; nur am sichtbaren Fenster, der volle Name steht in `label.full_name`): das Ende bleibt, weil
  dort steht, was gleichartige Größen unterscheidet (`dp[1]` / `dp[2]`, `DELTAT_pr_h` / `DELTAT_pr_v`)
- Ergebniszeilen **alphabetisch** nach dem angezeigten Namen (`cp`, `lambda`, `sigma#`, nicht dem internen),
  wie man einen Namen in der Liste sucht (`main.name_sort_key`, Wunsch des Nutzers 2.12.2026): ohne
  Unterschied zwischen Groß- und Kleinschreibung (nach Zeichencodes standen alle Großbuchstaben vor allen
  kleinen: `Q_zu`, `T_1` vor `eta`, `h_1`), Ziffernfolgen nach ihrem Wert (`T_2` vor `T_10`), bei sonst
  gleichem Namen klein vor groß (`m` vor `M`). Dieselbe Reihenfolge im Dialog Initial Values, in der
  Auswahl der Plot-Dialoge (nach den Größen der Studie) und im PDF
- **PDF-Export** (File > Export PDF: "Equations and Solution..." bzw. Strg+P, "Equations...", "Solution...";
  `main.export_pdf`, `pdf_export.py`; Wunsch des Nutzers 2.12.2026): Gleichungen (lange Zeilen umbrochen,
  Fortsetzung mit ↪) und die Lösung. Seit Issue #3 (16.12.2026): **Kommentare farbig (blau wie im Editor)**
  (`pdf_export.Code.comments` = `parser.comment_mask(text)`, je Zeichen; `wrap_code_marked` nimmt die Marken
  beim Umbrechen mit, `marked_runs` zerlegt die Zeile in Stücke, jedes an der gemessenen Breite des Texts
  davor gezeichnet) und **Zeilennummern nur auf Wunsch** (Schalter File > Export PDF > Line Numbers,
  `main.pdf_line_numbers`, Vorgabe aus - die Wahl von Claude; ohne Nummern beginnt der Text am linken Rand,
  ↪ steht im Einzug der Fortsetzung). `pdf_export` kennt den Parser weiter nicht. Die Lösung erscheint, wie das
  Fenster sie zeigt - Status und Meldung (ungekürzt, `_full_message`), Ergebnisse in den angezeigten Einheiten (auch
  nach einer Auswahl in der Liste: Wert aus `value_labels`, Einheit aus `unit_dropdowns`), alle Punkte
  einer Parameterstudie als Tabelle (Studiengrößen zuerst; zu breite Tabellen werden geteilt, jede mit
  Punktnummer und Studiengröße; Punkt ohne Lösung "–"), Einheiten-Warnungen, Hinweise, Residuen (ohne
  Vorgaben). Kopf: Dateiname, Pfad, Datum, Programm- und CoolProp-Version. `pdf_export` kennt weder Löser
  noch Fenster: `main._report_blocks` liefert Bausteine (Title, Heading, Paragraph, Code, Table, Space),
  `layout()` setzt sie auf A4-Seiten (Zeichenbefehle; `page_lines()` liefert die Textzeilen - damit prüfen
  die Tests den Inhalt ohne PDF-Leser), `write_pdf()` zeichnet mit dem PDF-Backend von matplotlib (keine
  neue Abhängigkeit; DejaVu-Schriften aus matplotlib, Text kopierbar: `pdf.fonttype` 42, `parse_math=False`
  - ein `$` im Blatt ist keine Formel; ⓘ fehlt der Schrift und wird "(i)"). Geschrieben wird in eine
  Zwischendatei daneben und dann umbenannt (eine geöffnete/gesperrte Zieldatei bleibt heil, Meldung).
  **Lösung und Text müssen zusammengehören**: `_solved_text` ist der Text beim letzten Lösen (None nach
  New/Open/Clear); weicht der Editor davon ab oder wurde nicht gelöst, fragt der Export (Ja: lösen und
  exportieren, Nein: exportieren mit Vermerk im PDF, Abbrechen). `_solve_impl` verwirft `last_analysis`
  schon vor dem Einlesen (sonst stünden nach einem Einlesefehler Warnungen des vorigen Laufs im PDF)
- **Undo/Redo** (`_setup_undo_bindings`): die Tasten legt Tk je Fenstersystem in den virtuellen Ereignissen
  `<<Undo>>`/`<<Redo>>` fest (Windows Strg+Z / Strg+Y, macOS Cmd+Z / Cmd+Umschalt+Z, X11 Strg+Z /
  Strg+Umschalt+Z, je mit Feststelltaste); das Programm bindet diese Ereignisse und ergänzt nur
  (`_EXTRA_UNDO_KEYS`: macOS Cmd+Y und Strg+Z/Y, Windows Strg+Umschalt+Z, X11 Strg+Y). **Nie `Command`
  (= Mod1) außerhalb von macOS binden**: unter Windows ist Mod1 der Zustand von NumLock (unter X11 meist
  Alt) - die frühere Bindung `<Command-z>`/`<Command-y>` machte unter Windows bei eingeschaltetem NumLock
  aus jedem kleinen z ein Rückgängig und aus jedem y ein Wiederherstellen (die Buchstaben ließen sich nicht
  tippen; Z, Y und x gingen). `test_gui.py` stellt Windows nach (virtuelle Ereignisse wie in Tk für
  Windows, Zustandsbit Mod1 = NumLock); Cmd+Umschalt+Z lässt sich unter macOS nicht als Ereignis erzeugen
  (Tk macht aus Umschalt+z das Zeichen Z) - geprüft wird dort Tks Zuordnung
- Beispielblatt ("☰ Examples" / Edit > Insert Example): Wasser/Dampf, feuchte Luft, Strahlung,
  Heizkurve (value/quantity, Spreizung in K), Rohrströmung (IF), wirtschaftliche Dämmdicke
  (MINIMIZE), NH3 mit REFERENCE, ideale Gase (IG: Heizwert CH4, Zellspannung H2/O2, Dampfreformer
  mit EQUILIBRIUM), Wärmeübertragung (Nusselt(pipe) für das Rohr aus Beispiel 5, Gegenströmer mit
  Effectiveness in den Bezeichnungen des Skriptums - C_dot_min, C_star, NTU = UA/C_dot_min -, Korrekturfaktor
  für Kreuzstrom mit denselben NTU und C, Sichtfaktor Boden - Decke);
  `test_gui.py` prüft die Werte (Dämmdicke gegen die analytische Lösung)
- View: Schriftgröße 6-36pt (Standard: 16pt)
- Solve: F5 oder Button, Initial Values Dialog (Werte auch mit Einheit; schreibt den Block `{$Startwerte ... $}` ins Blatt)
- Zwischenablage: Kopieren/Ausschneiden im Editor schreibt zusätzlich fest in die
  System-Zwischenablage (macOS `pbcopy`, Linux `wl-copy`/`xclip`/`xsel`) - Tk stellt
  Inhalte sonst nur bereit, solange das Programm läuft (nach Neustart wäre er weg)
- Einheiten-Warnungen nur, wo Einheiten etwas bedeuten: Konstanten ohne Einheit gelten nur in
  Blättern MIT Einheiten als dimensionslos (`sheet_has_units` direkt nach dem Einlesen - die
  Anzeige trägt berechnete Größen samt Einheit in `unit_values` ein); "Einheit unbekannt" in
  Blättern ohne Einheiten entfällt, echte Widersprüche zwischen Funktionsausgaben (h + T) bleiben
- Einheiten-Warnungen: Klick auf "⚠ UNIT WARNINGS (n)" im Results-Tab springt zu den
  Warnungen im Residuals-Tab (Variable, Gleichung, links/rechts in SI-Einheiten) - auch in
  Parameterstudien (Warnungen und Hinweise wie ohne Studie). Farbe der Residuen nach dem Residuum
  RELATIV zur Termgröße (wie im Solver), nicht absolut in SI
- Größe ohne bekannte Einheit (Blatt ohne Einheiten): SI-Wert ohne Einheit und ohne Auswahl;
  dimensionslos ("-", umschaltbar %, ‰, g/kg) nur, was die Einheiten-Ableitung so ergibt
- Widersprüchliches (überbestimmtes) System: Meldung nennt vorgegebenen und berechneten
  Wert, z.B. "q_dot ist vorgegeben (50), aus 'q_dot=...' folgt 29.06"
- Anzeige-Einheiten berechneter Größen: Vielfache bzw. Summen gleichartiger Eingaben behalten deren
  Einheit (`V_dot = n*V_dot_P` mit m3/h -> m3/h, `d_i = d_a - 2*s` in mm, `x_3 = x_1 + 0.001` in g/kg,
  `eta*0.5` in %; `unit_constraints._scaled_label`, `main._assign_result_units` übergibt die eingegebenen
  Einheiten als Labels) - außer wo die Settings bestimmen (Leistung, Energie, Druck, J/kg, J/(kg·K),
  Temperatur: `x = 2*P_el` mit P_el in MW erscheint in kW); dimensionslose Ergebnisse umschaltbar
  (-, %, ‰, g/kg), Feuchtebeladung mit Label kg/kg, 1/s auch in 1/h. Produkte/Quotienten zweier
  Größen mit Einheit (`_composed_label`): kürzt sich die Einheit auf eine (V_dot/V mit m3/h -> 1/h,
  V/V_dot -> h, A/L in mm), bleibt sie; Leistung mal Zeit je Länge/Volumen -> kWh/m, kWh/m³ (statt
  N/bar). **Wärmestrom je Länge** hat seit 07.12.2026 ein eigenes Label mit Auswahl (`W/m`, `kW/m`;
  `units.STANDARD_UNITS`, `COMPATIBLE_UNITS`, `unit_constraints._LABEL_ENTRIES`) - vorher erschien `Q_l = H*q`
  (m mal W/m²), `q_l = Q/L` oder `2*pi*lam*dT` als `kg*m/s^3` ohne Auswahl (Befund an einer Raumbilanz im
  2D-Schnitt, Wunsch des Nutzers: "Einheit W/m integrieren"). Ein Label je Dimension: auch Kraft je Zeit hieße
  W/m. Bewusst KEIN typischer Startwert für diese Dimension - Startwerte und Wurzelwahl bleiben, wie sie waren
  (Anzeige aller 144 Blätter vorher/nachher gleich). IF/max/min behalten eine gemeinsame Eingabe-Einheit. Ein Startwert mit Einheit legt die
  Anzeige fest: `q_V = 600 kJ/m^3` -> kJ/m³ statt bar (gleiche Dimension
  wie Druck - die Größenart folgt nicht aus der Dimension, p = R*T/v bleibt bar). Rundungsrest
  nach Offset-Umrechnung (-1.7e-13 °C) wird als 0 angezeigt (`main._si_to_unit`)
- Quotient zweier Größen mit Einheit: `m3` ist dieselbe Einheit wie `m^3` (`_composed_label` über
  `normalize_unit`; `n = V_dot/V` mit m3/h und m3 erschien als 1/s statt 1/h). Winkel-Ergebnisse
  lassen sich auch als Zahl "-" anzeigen (Kennzahl mit rad/s im Produkt: `Re = omega*d^2/nu`)
- Dialog Initial Values: die Spalte Unit nennt die Einheit der SI-Zahl (`_si_unit_text`: W, Pa, J/kg,
  "-") - die abgeleitete Einheit kann ein Anzeige-Label sein, "kW" stand neben 100000
- Einheiten-Auswahl je Größe (`_on_unit_changed`): rechnet aus dem SI-Wert der Lösung - eine Quelle für
  alle Größen (der gespeicherte UnitValue einer variierten Größe ist ihre untere Grenze; die Auswahl
  zeigte sie statt des Optimums)
- Ergebnisanzeige: Wert und Einheit stammen immer aus derselben Einheit. Die Settings
  (°C/K, bar/Pa, kJ/J, kW/W) gelten für Temperaturen, Drücke, J/kJ, J/kg, J/(kg·K), W/kW;
  andere Einheiten (MW, kWh, W/(m²K), W/K, ...) bleiben wie eingegeben bzw. abgeleitet.
  Parameterstudien und Plots werden ebenfalls in diesen Einheiten angezeigt.
- Plot: Diagramme für Parameterstudien (erfordert matplotlib)
  - New Plot Window: Mehrere Y-Variablen, Labels, Titel, Optionen
  - Quick Plot X-Y: Schneller einfacher Plot
  - **Interaktive Toolbar**: Zoom, Pan, Home, Save (oben im Plot-Fenster)
- Help: Function Reference (Syntax, Einheiten, Funktionen inkl. IF, Startwerte, Meldungen; die Liste der
  Wärmeübertragungs-Anordnungen aus `heat_transfer.help_lines`), Fluid List
  (aus `thermodynamics.FLUID_ALIASES` und der CoolProp-Fluidliste erzeugt - alle 124 Fluide; dazu
  alle IG:-Spezies aus thermo.inp mit Datenbereich, Quelle und Lizenz)
- Settings: Anzeige-Einheiten (°C/K, bar/Pa, kJ/J, kW/W) wirken sofort auf die Ergebnisse; rechte Spalte
  "Solver": relatives Residuum und Zeitlimits (ab dem nächsten Solve, siehe Solver)
- Einheiten werden als °C, °F, µm angezeigt (intern pint-Namen degC, degF, um)

## Parameterstudien (Sweep)

Vektor-Syntax für Parameter-Sweeps:
```
p_1 = 25:5:50       {start:step:end -> 25, 30, 35, 40, 45, 50}
T = 0:100           {start:end mit step=1}
h = enthalpy(water, T=T, x=0)
```

Direkte Funktionsauswertung (ohne Iteration):
```
L = 0.5:0.5:20 µm
E = Eb(300 °C, L)   {Spektrale Emission bei 300 °C über der Wellenlänge}
```

Nach dem Lösen: Plot → New Plot Window oder Quick Plot X-Y

## Beispiel: Dampfkraftprozess

```
{Frischdampf}
m_dot_1 = 10000/3600 kg/s
T_1 = 450 °C
p_1 = 30 bar
h_1 = enthalpy(water, p=p_1, T=T_1)
s_1 = entropy(water, p=p_1, T=T_1)

{Hochdruck-Turbine}
p_2 = 2.5 bar
eta_s_i_T = 0.8
h_2s = enthalpy(water, p=p_2, s=s_1)
eta_s_i_T = (h_2-h_1)/(h_2s-h_1)

{Kondensator}
x_4 = 0
T_4 = 50 °C
p_4 = pressure(water, x=x_4, T=T_4)
h_4 = enthalpy(water, x=x_4, T=T_4)

{Wirkungsgrad}
W_dot_T = m_dot_1*(h_1-h_2)
Q_dot = m_dot_1*(h_1-h_4)
eta_th = W_dot_T/Q_dot
```

## Example: Humid Air - Air Conditioning

```
{Outdoor air (State 1)}
T_1 = 35 °C
rh_1 = 0.6
p = 1 bar

{Calculate state properties}
h_1 = HumidAir(h, T=T_1, rh=rh_1, p_tot=p)
w_1 = HumidAir(w, T=T_1, rh=rh_1, p_tot=p)
T_dp_1 = HumidAir(T_dp, T=T_1, rh=rh_1, p_tot=p)
T_wb_1 = HumidAir(T_wb, T=T_1, rh=rh_1, p_tot=p)

{Conditioned air (State 2)}
T_2 = 22 °C
rh_2 = 0.5
h_2 = HumidAir(h, T=T_2, rh=rh_2, p_tot=p)
w_2 = HumidAir(w, T=T_2, rh=rh_2, p_tot=p)

{Cooling load}
m_dot_a = 1000/3600 kg/s
Q_dot_cool = m_dot_a*(h_1-h_2)
m_dot_condensate = m_dot_a*(w_1-w_2)
```

## Example: Mechanics - Force Calculation

```
{Force calculation: F = m * g}
m = 100 kg
g = 9.81 m/s^2
F = m * g
{Result: F = 981 N}
```

## Example: Thermal Radiation

```
{Surface temperature and properties}
T_surface = 500 °C
epsilon = 0.85
A = 2 m^2
sigma = 5.67E-8 W/(m^2*K^4)

{Stefan-Boltzmann radiation}
Q_rad = epsilon * sigma * A * T_surface^4

{Peak wavelength (Wien's law)}
lambda_max = Wien(T_surface)

{Spectral emissive power}
L = 5 µm
E_spectral = Eb(T_surface, L)

{Fraction of energy in visible range}
f_visible = Blackbody(T_surface, 0.38 µm, 0.75 µm)
```
