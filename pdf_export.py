"""
PDF-Export eines Blatts: Gleichungen und Lösung als PDF (A4 hoch), damit sich Rechnung und
Ergebnisse später nachvollziehen lassen.

Das Modul kennt weder Löser noch Fenster. Es bekommt den Bericht als Folge von Bausteinen
(Title, Heading, Paragraph, Code, Table, Space), setzt sie auf Seiten (`layout`) und schreibt
die Seiten als PDF (`write_pdf`). Gezeichnet wird mit dem PDF-Backend von matplotlib und den
dort mitgelieferten DejaVu-Schriften: auf jedem System dieselbe Schrift, mit °, µ, ², →,
griechischen Buchstaben; der Text bleibt im PDF durchsuchbar und kopierbar.

Selbsttest: python3 pdf_export.py
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import List, Optional

import matplotlib
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.textpath import text_to_path

# Seite A4 in Punkt (1/72 Zoll) und Satzspiegel
PAGE_WIDTH, PAGE_HEIGHT = 595.276, 841.890
LEFT, RIGHT = 56.0, PAGE_WIDTH - 48.0
TOP, BOTTOM = PAGE_HEIGHT - 62.0, 58.0

SANS, MONO = "DejaVu Sans", "DejaVu Sans Mono"
BODY_SIZE = 9.5      # Fließtext (Meldungen, Hinweise)
CODE_SIZE = 9.0      # Gleichungen
TABLE_SIZE = 8.5     # Tabellen
LEADING = 1.38       # Zeilenabstand als Vielfaches der Schriftgröße
CONTINUATION = "↪"   # Marke einer umbrochenen Gleichungszeile (statt einer Zeilennummer)
COLUMN_GAP = 2       # Zeichen zwischen zwei Tabellenspalten

COLORS = {
    "text": "#000000",
    "dim": "#5b6470",
    "rule": "#9aa3af",
    "success": "#15803d",
    "comment": "#1d4ed8",    # Kommentare im Gleichungsteil (blau wie im Editor)
    "warning": "#b45309",
    "error": "#b91c1c",
    "info": "#1d4ed8",
}

# Zeichen, die das Programm selbst ausgibt und die den DejaVu-Schriften fehlen
_REPLACEMENTS = {"ⓘ": "(i)", "\t": "    ", "\r": ""}


# --- Bausteine eines Berichts ----------------------------------------------------------------

@dataclass
class Title:
    """Kopf des Berichts: Titel (Dateiname) und Zeilen darunter (Pfad, Datum, Programm)."""
    text: str
    lines: List[str] = field(default_factory=list)


@dataclass
class Heading:
    """Überschrift; level 1 mit Linie darunter, level 2 ohne."""
    text: str
    level: int = 1


@dataclass
class Paragraph:
    """Fließtext, am rechten Rand umbrochen. bullet: Zeichen vor dem ersten Wort (hängender Einzug)."""
    text: str
    color: str = "text"
    bold: bool = False
    indent: float = 0.0
    bullet: str = ""
    mono: bool = False


@dataclass
class Code:
    """Text des Blatts, mit oder ohne Zeilennummern (die Meldungen nennen "Zeile n"). Lange Zeilen
    werden umbrochen; die Fortsetzung trägt statt einer Nummer die Marke ↪.
    comments: je Zeichen von text True, wenn es zu einem Kommentar gehört - Kommentare erscheinen
    in blauer Schrift wie im Editor (None: alles in Textfarbe)."""
    text: str
    first_line: int = 1
    line_numbers: bool = True
    comments: Optional[List[bool]] = None


@dataclass
class Table:
    """
    Tabelle in Festbreitenschrift. columns: Überschriften; units: zweite Kopfzeile (oder None);
    rows: Zellen als Text; align: je Spalte 'l' oder 'r' (fehlende: 'l').
    Passen die Spalten nicht nebeneinander, folgen mehrere Tabellen untereinander - jede beginnt
    mit den ersten key_columns Spalten (Punktnummer, Größe der Parameterstudie).
    wrap_column: Spalte, deren Text umbrochen wird, wenn die Zeile zu breit ist (Gleichungen).
    Der Kopf wird auf jeder Seite wiederholt.
    """
    columns: List[str]
    rows: List[List[str]]
    units: Optional[List[str]] = None
    align: str = ""
    key_columns: int = 0
    wrap_column: Optional[int] = None


@dataclass
class Space:
    height: float = 6.0


# --- Text messen und umbrechen ---------------------------------------------------------------

def printable(text: str) -> str:
    """Text, wie er gezeichnet wird (Tabulator als Leerzeichen, ⓘ als (i))."""
    for old, new in _REPLACEMENTS.items():
        if old in text:
            text = text.replace(old, new)
    return text


@lru_cache(maxsize=8192)
def text_width(text: str, family: str, size: float, bold: bool = False) -> float:
    """Breite eines Texts in Punkt (Vorschub der Schrift, Leerzeichen zählen mit)."""
    prop = FontProperties(family=family, size=size, weight="bold" if bold else "normal")
    return text_to_path.get_text_width_height_descent(text, prop, ismath=False)[0]


def char_width(size: float) -> float:
    """Zeichenbreite der Festbreitenschrift in Punkt."""
    return text_width("0" * 20, MONO, size) / 20


def available_columns(size: float = TABLE_SIZE) -> int:
    """Zeichen der Festbreitenschrift, die in eine Zeile des Satzspiegels passen."""
    return int((RIGHT - LEFT) / char_width(size))


def wrap_text(text: str, family: str, size: float, max_width: float, bold: bool = False) -> List[str]:
    """Bricht Fließtext an Leerzeichen um; ein Wort, das allein zu breit ist (lange Gleichung
    ohne Leerzeichen), wird nach Zeichen geteilt - es geht kein Zeichen verloren."""
    def fits(candidate):
        return text_width(candidate, family, size, bold) <= max_width

    lines = []
    for paragraph in text.split("\n"):
        current = ""
        for word in paragraph.split(" "):
            trial = word if not current else f"{current} {word}"
            if fits(trial):
                current = trial
                continue
            if current:
                lines.append(current)
            while word and not fits(word):
                low, high = 1, len(word)          # größte Zeichenzahl, die passt (mindestens 1)
                while low < high:
                    middle = (low + high + 1) // 2
                    low, high = (middle, high) if fits(word[:middle]) else (low, middle - 1)
                lines.append(word[:low])
                word = word[low:]
            current = word
        lines.append(current)
    return lines


def wrap_code_marked(line: str, marks: Optional[List[bool]], width: int,
                     continuation_indent: int = 4) -> List[tuple]:
    """Wie wrap_code, je Teil aber (Text, Marken): marks nennt je Zeichen von line, ob es
    hervorgehoben wird (Kommentar); die Marken wandern beim Umbrechen mit ihren Zeichen mit."""
    chars, flags = [], []
    for index, char in enumerate(line):
        shown = printable(char)
        chars.append(shown)
        flags += [bool(marks[index]) if marks is not None and index < len(marks) else False] * len(shown)
    line = "".join(chars)
    if len(line) <= width:
        return [(line, flags)]
    parts, first = [], True
    while line:
        room = width if first else width - continuation_indent
        if len(line) <= room:
            piece, piece_flags, line, flags = line, flags, "", []
        else:
            cut = line.rfind(" ", room // 2, room + 1)
            cut = cut if cut > 0 else room
            rest = line[cut:].lstrip(" ")
            piece, piece_flags = line[:cut], flags[:cut]
            line, flags = rest, flags[len(flags) - len(rest):]
        if first:
            parts.append((piece, piece_flags))
        else:
            parts.append((" " * continuation_indent + piece, [False] * continuation_indent + piece_flags))
        first = False
    return parts


def wrap_code(line: str, width: int, continuation_indent: int = 4) -> List[str]:
    """Bricht eine Zeile in Festbreitenschrift nach `width` Zeichen um, möglichst an einem
    Leerzeichen im letzten Teil der Zeile. Fortsetzungen sind eingerückt."""
    return [text for text, _ in wrap_code_marked(line, None, width, continuation_indent)]


def marked_runs(text: str, flags: List[bool]) -> List[tuple]:
    """Zerlegt eine Zeile in Stücke gleicher Marke: [(Spalte, Text, markiert)], ohne Leerzeichen
    an den Rändern der Stücke (die Spalte zählt sie mit) und ohne leere Stücke."""
    runs, start = [], 0
    for index in range(1, len(text) + 1):
        if index == len(text) or flags[index] != flags[start]:
            piece = text[start:index]
            stripped = piece.strip(" ")
            if stripped:
                runs.append((start + len(piece) - len(piece.lstrip(" ")), stripped, flags[start]))
            start = index
    return runs


# --- Seiten setzen ---------------------------------------------------------------------------

class _Flow:
    """Setzt Zeilen von oben nach unten und beginnt eine neue Seite, wenn der Platz nicht reicht.
    Eine Seite ist eine Liste von Zeichenbefehlen:
    ("text", x, y, Text, Größe, Schrift, Farbe, fett, Ausrichtung) und ("line", x0, x1, y, Breite, Farbe)."""

    def __init__(self):
        self.pages = [[]]
        self.y = TOP

    def room(self, height: float):
        """Sorgt dafür, dass unter der Schreibposition noch `height` Punkt frei sind."""
        if self.y - height < BOTTOM and self.pages[-1]:
            self.pages.append([])
            self.y = TOP

    def text(self, x, text, size, family=SANS, color="text", bold=False, align="left"):
        """Schreibt eine Zeile; die Grundlinie liegt eine Schriftgröße unter der Schreibposition."""
        if text:
            self.pages[-1].append(("text", x, self.y - size, text, size, family, color, bold, align))

    def line(self, text, size, x=LEFT, **style):
        """Eine Zeile samt Zeilenvorschub."""
        self.room(size * LEADING)
        self.text(x, text, size, **style)
        self.y -= size * LEADING

    def rule(self, x0=LEFT, x1=RIGHT, width=0.5, color="rule"):
        self.pages[-1].append(("line", x0, x1, self.y, width, color))

    def space(self, height: float):
        if self.y < TOP:                    # nicht am Seitenanfang
            self.y -= height


def _title(flow: _Flow, block: Title):
    for text in wrap_text(printable(block.text), SANS, 17, RIGHT - LEFT, bold=True):
        flow.line(text, 17, bold=True)
    flow.space(2)
    for entry in block.lines:
        for text in wrap_text(printable(entry), SANS, 8.5, RIGHT - LEFT):
            flow.line(text, 8.5, color="dim")
    flow.space(6)


def _heading(flow: _Flow, block: Heading):
    size = 13.0 if block.level == 1 else 10.5
    flow.space(14 if block.level == 1 else 8)
    # eine Überschrift steht nie allein am Seitenende
    flow.room(size * LEADING + 4 * BODY_SIZE * LEADING)
    flow.line(printable(block.text), size, bold=True)
    if block.level == 1:
        flow.y -= 1
        flow.rule()
        flow.y -= 6
    else:
        flow.y -= 2


def _paragraph(flow: _Flow, block: Paragraph):
    family, size = (MONO, CODE_SIZE) if block.mono else (SANS, BODY_SIZE)
    x = LEFT + block.indent
    bullet = f"{block.bullet} " if block.bullet else ""
    hang = text_width(bullet, family, size, block.bold) if bullet else 0.0
    lines = wrap_text(printable(block.text), family, size, RIGHT - x - hang, block.bold)
    for index, text in enumerate(lines):
        flow.room(size * LEADING)
        if index == 0 and bullet:
            flow.text(x, bullet.rstrip(), size, family, block.color, block.bold)
        flow.text(x + hang, text.rstrip(), size, family, block.color, block.bold)
        flow.y -= size * LEADING
    flow.y -= 2


def _code(flow: _Flow, block: Code):
    lines = block.text.split("\n")
    marks, offset = [], 0                       # Kommentar-Marken je Zeile
    for line in lines:
        marks.append(block.comments[offset:offset + len(line)] if block.comments is not None else None)
        offset += len(line) + 1
    while lines and not lines[-1].strip():      # Leerzeilen am Ende des Blatts
        lines.pop()
    width = char_width(CODE_SIZE)
    if block.line_numbers:
        digits = max(3, len(str(block.first_line + len(lines) - 1)))
        x_number = LEFT + digits * width
        x_code = x_number + 2 * width
    else:
        x_number, x_code = None, LEFT           # die Marke ↪ steht dann im Einzug der Fortsetzung
    columns = int((RIGHT - x_code) / width)
    for number, source in enumerate(lines, start=block.first_line):
        for index, (text, flags) in enumerate(wrap_code_marked(source, marks[number - block.first_line], columns)):
            flow.room(CODE_SIZE * LEADING)
            if x_number is not None:
                flow.text(x_number, str(number) if index == 0 else CONTINUATION, CODE_SIZE, MONO, "dim",
                          align="right")
            elif index:
                flow.text(x_code, CONTINUATION, CODE_SIZE, MONO, "dim")
            for column, piece, comment in marked_runs(text, flags):
                # Lage aus der gemessenen Breite des Texts davor (auch bei Zeichen, die der Schrift fehlen)
                x = x_code + (text_width(text[:column], MONO, CODE_SIZE) if column else 0.0)
                flow.text(x, piece, CODE_SIZE, MONO, "comment" if comment else "text")
            flow.y -= CODE_SIZE * LEADING


def _cell(text: str, width: int, align: str) -> str:
    if len(text) > width:
        text = text[:max(width - 1, 0)] + "…"
    return text.rjust(width) if align == "r" else text.ljust(width)


def _table(flow: _Flow, block: Table):
    count = len(block.columns)
    if not count:
        return
    align = (block.align + "l" * count)[:count]
    units = [printable(u or "") for u in (block.units or [])]
    units = (units + [""] * count)[:count] if block.units else None
    columns = [printable(c) for c in block.columns]
    rows = [[printable(str(cell)) for cell in (list(row) + [""] * count)[:count]] for row in block.rows]

    available = available_columns()
    widths = [max([len(columns[i]), len(units[i]) if units else 0] + [len(row[i]) for row in rows])
              for i in range(count)]
    keys = list(range(min(block.key_columns, count)))
    for i in keys:
        widths[i] = min(widths[i], available // (2 * len(keys)))     # die ersten Spalten höchstens die halbe Breite
    key_width = sum(widths[i] + COLUMN_GAP for i in keys)

    wrap = block.wrap_column if block.wrap_column is not None and block.wrap_column < count else None
    if wrap is not None and wrap not in keys:
        # die umbrechende Spalte bekommt, was die anderen übrig lassen
        others = sum(widths[i] + COLUMN_GAP for i in range(count) if i != wrap)
        widths[wrap] = max(12, min(widths[wrap], available - others))
    for i in range(len(keys), count):
        # eine Spalte, die auch allein nicht neben die ersten Spalten passt: Zellen kürzen ("…")
        widths[i] = max(1, min(widths[i], available - key_width))

    # Spalten auf Tabellen verteilen: die ersten Spalten in jeder, die übrigen der Reihe nach
    groups, current, used = [], [], key_width
    for i in range(len(keys), count):
        if current and used + widths[i] > available:
            groups.append(current)
            current, used = [], key_width
        current.append(i)
        used += widths[i] + COLUMN_GAP
    groups.append(current)

    line_height = TABLE_SIZE * LEADING
    for number, group in enumerate(groups):
        shown = keys + group
        total = sum(widths[i] for i in shown) + COLUMN_GAP * (len(shown) - 1)
        x_end = LEFT + total * char_width(TABLE_SIZE)

        def row_text(cells):
            return (" " * COLUMN_GAP).join(_cell(cells[i], widths[i], align[i]) for i in shown).rstrip()

        def head():
            flow.text(LEFT, row_text(columns), TABLE_SIZE, MONO, bold=True)
            flow.y -= line_height
            if units:
                flow.text(LEFT, row_text(units), TABLE_SIZE, MONO, "dim")
                flow.y -= line_height
            flow.y -= 1.5
            flow.rule(LEFT, x_end)
            flow.y -= 2.5

        head_height = line_height * (2 if units else 1) + 4
        flow.space(10 if number else 3)
        flow.room(head_height + 3 * line_height)       # Kopf nie ohne Zeilen am Seitenende
        head()
        for cells in rows:
            pieces = [cells]
            if wrap is not None and wrap in shown and len(cells[wrap]) > widths[wrap]:
                # Zelle umbrechen: weitere Zeilen tragen nur den Rest dieser Spalte
                parts = wrap_code(cells[wrap], widths[wrap], continuation_indent=2)
                pieces = [[parts[0] if i == wrap else cell for i, cell in enumerate(cells)]]
                pieces += [[part if i == wrap else "" for i in range(count)] for part in parts[1:]]
            if flow.y - line_height * len(pieces) < BOTTOM:
                flow.pages.append([])
                flow.y = TOP
                head()
            for piece in pieces:
                flow.text(LEFT, row_text(piece), TABLE_SIZE, MONO)
                flow.y -= line_height
    flow.y -= 4


def layout(blocks) -> List[list]:
    """Setzt die Bausteine auf Seiten. Liefert je Seite die Liste der Zeichenbefehle."""
    flow = _Flow()
    for block in blocks:
        if isinstance(block, Title):
            _title(flow, block)
        elif isinstance(block, Heading):
            _heading(flow, block)
        elif isinstance(block, Paragraph):
            _paragraph(flow, block)
        elif isinstance(block, Code):
            _code(flow, block)
        elif isinstance(block, Table):
            _table(flow, block)
        elif isinstance(block, Space):
            flow.space(block.height)
        else:
            raise TypeError(f"Unbekannter Baustein: {type(block).__name__}")
    return flow.pages


def page_lines(page) -> List[str]:
    """Textzeilen einer gesetzten Seite von oben nach unten (Teile einer Zeile von links nach
    rechts, durch ein Leerzeichen getrennt) - zum Prüfen des Inhalts ohne PDF-Leser."""
    rows = {}
    for command in page:
        if command[0] == "text":
            rows.setdefault(round(command[2], 1), []).append((command[1], command[3]))
    return [" ".join(text for _, text in sorted(parts)) for _, parts in sorted(rows.items(), reverse=True)]


# --- PDF schreiben ---------------------------------------------------------------------------

def _draw_text(figure, x, y, text, size, family=SANS, color="text", bold=False, align="left"):
    figure.text(x / PAGE_WIDTH, y / PAGE_HEIGHT, text, fontsize=size, fontfamily=family,
                fontweight="bold" if bold else "normal", color=COLORS.get(color, color),
                ha=align, va="baseline", parse_math=False)      # "$" im Blatt ist keine Formel


def _draw_line(figure, x0, x1, y, width=0.5, color="rule"):
    figure.add_artist(Line2D([x0 / PAGE_WIDTH, x1 / PAGE_WIDTH], [y / PAGE_HEIGHT, y / PAGE_HEIGHT],
                             transform=figure.transFigure, linewidth=width, color=COLORS.get(color, color)))


def write_pdf(path: str, blocks, title: str = "", program: str = "", created: Optional[datetime] = None) -> int:
    """
    Schreibt den Bericht als PDF nach `path`. title steht links, program rechts im Seitenkopf;
    im Fuß Datum und Seitenzahl. Liefert die Zahl der Seiten.
    Geschrieben wird zuerst in eine Datei daneben und dann umbenannt: scheitert das Schreiben
    (Datei in einem PDF-Betrachter geöffnet, kein Schreibrecht), bleibt eine vorhandene Datei heil.
    """
    created = created or datetime.now()
    pages = layout(blocks)
    stamp = created.strftime("%Y-%m-%d %H:%M")
    head = printable(title)
    while head and text_width(head, SANS, 8.5, True) > (RIGHT - LEFT) * 0.6:
        head = head[:-2].rstrip() + "…"

    # (keine Datei aus tempfile: deren Zugriffsrechte gelten nur für den eigenen Benutzer)
    directory, name = os.path.split(os.path.abspath(path))
    temporary = os.path.join(directory, f".{name}.{os.getpid()}.tmp")
    try:
        # Schrift als TrueType einbetten (Text kopierbar), keine Formel- oder TeX-Deutung
        with matplotlib.rc_context({"pdf.fonttype": 42, "text.usetex": False}):
            metadata = {"Title": title or "HVAC Equation Solver", "Creator": program or "HVAC Equation Solver",
                        "CreationDate": created}
            # die Datei selbst öffnen: scheitert das, gibt es eine Fehlermeldung ohne Umweg über PdfPages
            with open(temporary, "wb") as stream, PdfPages(stream, metadata=metadata) as pdf:
                for number, page in enumerate(pages, start=1):
                    figure = Figure(figsize=(PAGE_WIDTH / 72, PAGE_HEIGHT / 72))
                    _draw_text(figure, LEFT, PAGE_HEIGHT - 36, head, 8.5, color="dim", bold=True)
                    _draw_text(figure, RIGHT, PAGE_HEIGHT - 36, printable(program), 8.5, color="dim", align="right")
                    _draw_line(figure, LEFT, RIGHT, PAGE_HEIGHT - 42)
                    _draw_line(figure, LEFT, RIGHT, 42)
                    _draw_text(figure, LEFT, 30, stamp, 8.5, color="dim")
                    _draw_text(figure, RIGHT, 30, f"Page {number} of {len(pages)}", 8.5, color="dim", align="right")
                    for command in page:
                        if command[0] == "text":
                            _draw_text(figure, *command[1:])
                        else:
                            _draw_line(figure, *command[1:])
                    pdf.savefig(figure)
        os.replace(temporary, path)
    except OSError as error:
        # die Meldung nennt die gewählte Datei, nicht die Zwischendatei
        raise OSError(error.errno, error.strerror, path) from error
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return len(pages)


# --- Selbsttest ------------------------------------------------------------------------------

if __name__ == "__main__":
    import re
    import tempfile

    failed = []

    def _umask():
        current = os.umask(0)
        os.umask(current)
        return current

    def check(name, condition, extra=""):
        print("OK  " if condition else "FAIL", name, "" if condition else extra)
        if not condition:
            failed.append(name)

    sheet = "\n".join(["{Frischdampf}", "T_1 = 450 °C", "p_1 = 30 bar", "h_1 = enthalpy(water, p=p_1, T=T_1)", "",
                       "Q = " + " + ".join(f"m_dot_{i}*(h_{i} - h_{i + 1})" for i in range(1, 14)),
                       "{$Startwerte", "x = 2 $ und $ noch ein Zeichen", "$}", "", ""])
    study = Table(["#", "T"] + [f"y_{i}" for i in range(1, 15)],
                  [[str(n + 1), f"{20 + n}"] + [f"{(n + 1) * i * 1.2345:.6g}" for i in range(1, 15)] for n in range(70)],
                  units=["", "°C"] + ["kJ/kg"] * 14, align="r" * 16, key_columns=2)
    report = [
        Title("Beispiel.hes", ["/Users/name/Thermodynamik/Beispiel.hes", "Exported 2026-12-02 10:15"]),
        Heading("Equations"), Code(sheet),
        Heading("Solution"),
        Paragraph("● SOLUTION FOUND", color="success", bold=True),
        Paragraph("ⓘ Hinweis: " + "Die Wellenlänge 5 ohne Einheit gilt als 5 m = 5e+06 µm. " * 6, bullet="•"),
        Table(["Variable", "Value", "Unit"], [["h_1", "3344.66", "kJ/kg"], ["p_1", "30", "bar"], ["T_1", "450", "°C"]],
              align="lrl"),
        Heading("Parametric Study", 2), study,
        Table(["Equation", "Step", "Residual"],
              [["eta = " + "(h_1 - h_2)/(h_1 - h_2s) + " * 6 + "0", "block 1", "1.2E-12"], ["a = 1", "direct", "0.0E+00"]],
              align="llr", wrap_column=0),
    ]
    pages = layout(report)
    lines = [page_lines(page) for page in pages]
    flat = [line for page in lines for line in page]

    check("Zeilennummern wie im Blatt, Leerzeilen am Ende entfallen",
          "2 T_1 = 450 °C" in flat and "9 $}" in flat and not any(line.startswith("10 ") for line in flat[:20]))
    long_line = [i for i, line in enumerate(flat) if line.startswith("6 Q = ")]
    check("Lange Gleichung umbrochen, Fortsetzung mit Marke statt Nummer, kein Zeichen verloren",
          bool(long_line) and flat[long_line[0] + 1].startswith(CONTINUATION)
          and "".join(part.split(" ", 1)[1].strip() for part in flat[long_line[0]:long_line[0] + 4]
                      if part.startswith(("6 ", CONTINUATION))).replace(" ", "")
          == sheet.split("\n")[5].replace(" ", ""))
    # ohne Zeilennummern, Kommentare hervorgehoben (die Marken kommen vom Aufrufer)
    marked = 'a = 1 "eins"\n{zwei}\nb = ' + "a + " * 40 + "a {drei " + "und noch mehr " * 8 + "}"
    in_comment = [False] * len(marked)
    for begin, end in ((6, 12), (13, 19), (marked.index("{drei"), len(marked))):
        in_comment[begin:end] = [True] * (end - begin)
    plain = layout([Code(marked, line_numbers=False, comments=in_comment)])[0]
    texts = [(command[3], command[6]) for command in plain if command[0] == "text"]
    check("Ohne Zeilennummern: Text am linken Rand, Fortsetzung mit Marke im Einzug",
          min(command[1] for command in plain) == LEFT and (CONTINUATION, "dim") in texts
          and not any(text.isdigit() for text, _ in texts), str(texts[:6]))
    check("Kommentare als eigene Stücke in der Farbe 'comment', auch über den Umbruch hinweg",
          texts[:3] == [("a = 1", "text"), ('"eins"', "comment"), ("{zwei}", "comment")]
          and "".join(text for text, color in texts if color == "comment").replace(" ", "")
          == ('"eins"{zwei}' + marked[marked.index("{drei"):]).replace(" ", "")
          and "".join(text for text, color in texts if color == "text").replace(" ", "")
          == ("a=1b=" + "a+" * 40 + "a"), str(texts))
    check("wrap_code_marked: Marken wandern mit den Zeichen, wrap_code liefert denselben Text",
          all(len(text) == len(flags) for text, flags in wrap_code_marked(marked.split("\n")[2], in_comment[20:], 60))
          and [text for text, _ in wrap_code_marked("x" * 150, None, 60)] == wrap_code("x" * 150, 60)
          and marked_runs("ab  cd", [False, False, False, True, True, True]) == [(0, "ab", False), (4, "cd", True)])
    check("ⓘ wird als (i) geschrieben (fehlt in der Schrift)", any("(i) Hinweis" in line for line in flat)
          and not any("ⓘ" in line for line in flat))
    check("Fließtext umbrochen: jede Zeile passt in den Satzspiegel",
          all(command[1] + text_width(command[3], command[5], command[4], command[7]) <= RIGHT + 0.5
              for page in pages for command in page if command[0] == "text" and command[8] == "left"))
    check("Alles innerhalb des Satzspiegels (oben/unten)",
          all(BOTTOM - 1 <= command[2] <= TOP for page in pages for command in page if command[0] == "text"))
    heads = [line for line in flat if line.split()[:2] == ["#", "T"]]
    check("Breite Tabelle in mehrere geteilt, jede mit Punktnummer und T; Kopf auf jeder Seite wiederholt",
          len(set(heads)) >= 2 and len(heads) > len(set(heads))
          and all(any(f"y_{i}" in line.split() for line in heads) for i in range(1, 15)), str(len(heads)))
    check("Alle 70 Punkte in jeder Teiltabelle",
          sum(1 for line in flat if line.split()[:2] == ["70", "89"]) == len(set(heads)))
    wrapped = [i for i, line in enumerate(flat) if line.startswith("eta = (h_1")]
    equation = report[-1].rows[0][0]
    last = flat.index("a = 1".ljust(len(flat[wrapped[0]].rsplit("block 1", 1)[0])) + "direct    0.0E+00") if wrapped else 0
    check("Tabellenzelle mit langer Gleichung umbrochen, Residuum in der ersten Zeile, kein Zeichen verloren",
          bool(wrapped) and flat[wrapped[0]].endswith("block 1   1.2E-12") and last > wrapped[0] + 1
          and (flat[wrapped[0]].rsplit("block 1", 1)[0] + "".join(flat[wrapped[0] + 1:last])).replace(" ", "")
          == equation.replace(" ", ""), str(flat[wrapped[0]:last + 1]) if wrapped else "")
    narrow = layout([Table(["Name", "Text"], [["a", "x" * 300]], key_columns=1)])
    check("Zelle, die in keine Zeile passt, wird mit … gekürzt (ohne wrap_column)",
          any(line.endswith("…") and len(line) <= available_columns() for line in page_lines(narrow[0])))
    check("wrap_text teilt ein überlanges Wort ohne Verlust",
          "".join(wrap_text("x" * 400, SANS, BODY_SIZE, 200)) == "x" * 400
          and all(text_width(part, SANS, BODY_SIZE) <= 200 for part in wrap_text("x" * 400, SANS, BODY_SIZE, 200)))

    folder = tempfile.mkdtemp(prefix="pdf_export_")
    target = os.path.join(folder, "Beispiel.pdf")
    written = write_pdf(target, report, title="Beispiel.hes", program="HVAC Equation Solver")
    with open(target, "rb") as stream:
        data = stream.read()
    check("PDF geschrieben, Seitenzahl wie gesetzt", data.startswith(b"%PDF-") and written == len(pages)
          and len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", data)) == written, f"{written} Seiten")
    check("Datei mit den üblichen Zugriffsrechten (nicht nur für den eigenen Benutzer lesbar)",
          os.name == "nt" or os.stat(target).st_mode & 0o044 == 0o044 & ~_umask(), oct(os.stat(target).st_mode))
    check("Keine Zwischendatei bleibt liegen", os.listdir(folder) == ["Beispiel.pdf"], str(os.listdir(folder)))
    try:
        write_pdf(os.path.join(folder, "gibt", "es", "nicht.pdf"), report)
        check("Nicht schreibbares Ziel: Fehler", False)
    except OSError:
        check("Nicht schreibbares Ziel: Fehler, vorhandene Datei bleibt",
              os.listdir(folder) == ["Beispiel.pdf"])

    print()
    print(f"Beispiel: {target}")
    print("FEHLGESCHLAGEN: " + ", ".join(failed) if failed else "ALLE TESTS OK")
    raise SystemExit(1 if failed else 0)
