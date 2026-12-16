"""
Tabelle der Größen mit Index (Reiter "Arrays" im Lösungsbereich).

Zeilen = Index, Spalten = Größen (C_pipe, V_dot, dp ...), die Einheit steht im Spaltenkopf. Kopfzeile und
Indexspalte bleiben beim Rollen stehen; ein Klick auf einen Spaltenkopf öffnet die Auswahl der Einheit.

Das Widget kennt weder Löser noch Einheiten: es zeigt Texte. Was in den Zellen steht und was eine andere
Einheit bedeutet, bestimmt der Aufrufer (main._show_arrays, main.set_array_unit).

Gezeichnet wird auf vier Zeichenflächen (Ecke, Kopf, Indexspalte, Zellen) in den Farben des
Erscheinungsbilds - wie die Zeilennummern des Editors; customtkinter färbt Tk-Zeichenflächen nicht selbst
um, redraw() zeichnet nach dem Umschalten neu.
"""
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import font as tkfont
from typing import Callable, Dict, List, Optional, Tuple

import customtkinter as ctk

CHOICE_MARK = " ▾"          # hinter der Einheit eines Spaltenkopfs mit Auswahl
PADDING = 12                # Abstand des Texts vom Spaltenrand
MIN_COLUMN_WIDTH = 72


@dataclass
class Column:
    """Eine Spalte: angezeigter Name der Größe, Einheit im Kopf ('' = keine gemeinsame), Texte je Index
    und die wählbaren Einheiten (mehr als eine: der Kopf ist anklickbar)."""
    name: str
    unit: str = ""
    cells: Dict[int, str] = field(default_factory=dict)
    choices: List[str] = field(default_factory=list)


class ArrayTable(ctk.CTkFrame):
    """Rollbare Tabelle mit feststehender Kopfzeile und Indexspalte."""

    def __init__(self, master, colors: dict, theme_color: Callable[[str], str],
                 on_unit: Optional[Callable[[str, str], None]] = None, **kwargs):
        super().__init__(master, fg_color=colors["bg_input"], corner_radius=0, **kwargs)
        self._theme_color = theme_color
        self._on_unit = on_unit
        self.columns: List[Column] = []
        self.indices: List[int] = []
        self._spans: List[Tuple[int, int]] = []         # (links, rechts) je Spalte in der Zellenfläche

        # Schrift wie die Ergebnisliste, so wie customtkinter sie am Bildschirm setzt (Skalierung)
        probe = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=12))
        actual = tkfont.Font(font=probe._label.cget("font")).actual()
        probe.destroy()
        self._font = tkfont.Font(**actual)
        self._bold = tkfont.Font(**{**actual, "weight": "bold"})
        self._row_height = self._font.metrics("linespace") + 10
        self._head_height = 2 * self._font.metrics("linespace") + 14

        self.corner = tk.Canvas(self, height=self._head_height, highlightthickness=0, borderwidth=0)
        # gleiche Rollschritte wie die Zellen: Kopf und Indexspalte stehen sonst um einen Bruchteil versetzt
        self.header = tk.Canvas(self, height=self._head_height, xscrollincrement=24, highlightthickness=0,
                                borderwidth=0)
        self.index = tk.Canvas(self, yscrollincrement=self._row_height, highlightthickness=0, borderwidth=0)
        self.body = tk.Canvas(self, yscrollincrement=self._row_height, xscrollincrement=24,
                              highlightthickness=0, borderwidth=0)
        self.v_bar = ctk.CTkScrollbar(self, orientation="vertical", command=self._yview)
        self.h_bar = ctk.CTkScrollbar(self, orientation="horizontal", command=self._xview)
        self.body.configure(yscrollcommand=self._y_scrolled, xscrollcommand=self._x_scrolled)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.corner.grid(row=0, column=0, sticky="nsew")
        self.header.grid(row=0, column=1, sticky="nsew")
        self.index.grid(row=1, column=0, sticky="nsew")
        self.body.grid(row=1, column=1, sticky="nsew")
        self.v_bar.grid(row=1, column=2, sticky="ns")
        self.h_bar.grid(row=2, column=1, sticky="ew")

        for canvas in (self.corner, self.header, self.index, self.body):
            canvas.bind("<MouseWheel>", self._wheel)
            canvas.bind("<Shift-MouseWheel>", lambda event: self._wheel(event, horizontal=True))
            canvas.bind("<Button-4>", self._wheel)
            canvas.bind("<Button-5>", self._wheel)
        self.header.bind("<Button-1>", self._heading_clicked)
        self.redraw()

    # --- Inhalt ---

    def show(self, columns: List[Column], indices: List[int]):
        """Zeigt die Spalten für die Indizes (Zeilen); eine Zelle ohne Eintrag bleibt leer."""
        self.columns, self.indices = list(columns), list(indices)
        self._layout()
        self.redraw()
        self._yview("moveto", 0)
        self._xview("moveto", 0)

    def update_column(self, column: Column):
        """Ersetzt die Spalte gleichen Namens (andere Einheit gewählt); die Rollposition bleibt."""
        self.columns = [column if existing.name == column.name else existing for existing in self.columns]
        self._layout()
        self.redraw()

    def column(self, name: str) -> Optional[Column]:
        return next((column for column in self.columns if column.name == name), None)

    def cell(self, name: str, index: int) -> str:
        """Text der Zelle (Größe, Index); '' wenn es das Element nicht gibt."""
        column = self.column(name)
        return column.cells.get(index, "") if column is not None else ""

    def drawn_texts(self, part: str = "body") -> List[str]:
        """Die gezeichneten Texte einer Fläche ('corner', 'header', 'index', 'body') - für Tests."""
        canvas = getattr(self, part)
        return [canvas.itemcget(item, "text") for item in canvas.find_all() if canvas.type(item) == "text"]

    # --- Zeichnen ---

    def _layout(self):
        """Breite der Indexspalte und der Spalten aus den Texten, Rollbereiche der Flächen."""
        widest_index = max((self._font.measure(str(index)) for index in self.indices), default=0)
        self._index_width = max(widest_index, self._bold.measure("#")) + 2 * PADDING
        self._spans, left = [], 0
        for column in self.columns:
            unit = column.unit + (CHOICE_MARK if len(column.choices) > 1 else "")
            width = max([self._bold.measure(column.name), self._font.measure(unit), MIN_COLUMN_WIDTH - 2 * PADDING]
                        + [self._font.measure(text) for text in column.cells.values()]) + 2 * PADDING
            self._spans.append((left, left + width))
            left += width
        total_width, total_height = left, len(self.indices) * self._row_height
        self.corner.configure(width=self._index_width)
        self.index.configure(width=self._index_width, scrollregion=(0, 0, self._index_width, total_height))
        self.header.configure(scrollregion=(0, 0, total_width, self._head_height))
        self.body.configure(scrollregion=(0, 0, total_width, total_height))

    def redraw(self):
        """Zeichnet alle vier Flächen in den Farben des aktuellen Erscheinungsbilds."""
        color = self._theme_color
        background, head, text, dim, value, line, accent = (color(name) for name in (
            "bg_input", "bg_frame", "text", "text_dim", "value", "border", "accent"))
        for canvas, fill in ((self.corner, head), (self.header, head), (self.index, head), (self.body, background)):
            canvas.delete("all")
            canvas.configure(background=fill)
        if not self.columns:
            return
        linespace = self._font.metrics("linespace")
        total_width = self._spans[-1][1]
        total_height = len(self.indices) * self._row_height
        # Ecke und Kopf: Name fett, darunter die Einheit (mit Marke, wenn sie wählbar ist)
        self.corner.create_text(self._index_width - PADDING, 7 + linespace // 2, text="#", anchor="e",
                                font=self._bold, fill=dim)
        for column, (left, right) in zip(self.columns, self._spans):
            self.header.create_text(right - PADDING, 6, text=column.name, anchor="ne", font=self._bold, fill=text)
            choosable = len(column.choices) > 1
            self.header.create_text(right - PADDING, 8 + linespace, anchor="ne", font=self._font,
                                    text=column.unit + (CHOICE_MARK if choosable else ""),
                                    fill=accent if choosable else dim)
        for canvas, width in ((self.corner, self._index_width), (self.header, total_width)):
            canvas.create_line(0, self._head_height - 1, width, self._head_height - 1, fill=line)
        # Zeilen: Index links, Werte rechtsbündig in ihrer Spalte, dünne Linie unter jeder Zeile
        for row, index in enumerate(self.indices):
            middle = row * self._row_height + self._row_height // 2
            bottom = (row + 1) * self._row_height - 1
            self.index.create_text(self._index_width - PADDING, middle, text=str(index), anchor="e",
                                   font=self._font, fill=dim)
            self.body.create_line(0, bottom, total_width, bottom, fill=line)
            for column, (left, right) in zip(self.columns, self._spans):
                cell = column.cells.get(index)
                if cell:
                    self.body.create_text(right - PADDING, middle, text=cell, anchor="e", font=self._font, fill=value)
        for canvas, height in ((self.corner, self._head_height), (self.index, max(total_height, 1))):
            canvas.create_line(self._index_width - 1, 0, self._index_width - 1, height, fill=line)
        self.header.configure(cursor="hand2" if any(len(column.choices) > 1 for column in self.columns) else "")

    # --- Rollen: Kopf folgt waagrecht, Indexspalte senkrecht ---

    def _yview(self, *args):
        self.body.yview(*args)
        self.index.yview(*args)

    def _xview(self, *args):
        self.body.xview(*args)
        self.header.xview(*args)

    def _y_scrolled(self, first, last):
        self.v_bar.set(first, last)
        self.index.yview_moveto(first)

    def _x_scrolled(self, first, last):
        self.h_bar.set(first, last)
        self.header.xview_moveto(first)

    def _wheel(self, event, horizontal: bool = False):
        if getattr(event, "num", None) in (4, 5):               # X11
            steps = -1 if event.num == 4 else 1
        else:
            steps = -1 if event.delta > 0 else 1
        (self._xview if horizontal else self._yview)("scroll", steps, "units")
        return "break"

    # --- Einheit einer Spalte wählen ---

    def column_at(self, x: float) -> Optional[Column]:
        """Spalte unter der waagrechten Lage x der Kopfzeile (Fensterkoordinate der Kopf-Fläche)."""
        position = self.header.canvasx(x)
        for column, (left, right) in zip(self.columns, self._spans):
            if left <= position < right:
                return column
        return None

    def _heading_clicked(self, event):
        column = self.column_at(event.x)
        if column is None or len(column.choices) < 2 or self._on_unit is None:
            return
        menu = tk.Menu(self, tearoff=0)
        for unit in column.choices:
            menu.add_command(label=unit, command=lambda chosen=unit, name=column.name: self._on_unit(name, chosen))
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
