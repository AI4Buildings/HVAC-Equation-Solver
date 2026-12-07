"""
Auswahlfenster der Wärmeübertragungs-Funktionen (Functions ▾): Nußelt-Korrelationen, Sichtfaktoren,
Wärmeübertrager (ε-NTU), Korrekturfaktor F der logarithmischen Temperaturdifferenz.

Links die Anordnungen als Kacheln mit Skizze, rechts die gewählte Anordnung mit großer Skizze,
Formel, Bezugslänge bzw. Definitionen (NTU, C*), Gültigkeitsbereich, Argumenten und Quelle. "Insert"
fügt eine Kommentarzeile und den Funktionsaufruf in das Gleichungsblatt ein (der Text lässt sich
vorher ändern).

Das Fenster kennt weder Parser noch Löser: alle Inhalte kommen aus heat_transfer.CATALOG, die Bilder
aus data/sketches/ (fehlt eine Datei, zeichnet sketches.py sie im Speicher).
"""
import tkinter as tk
from tkinter import font as tkfont
from typing import Any, Callable, Dict, List, Optional, Tuple

import customtkinter as ctk

import heat_transfer

THUMBNAIL = (168, 126)          # Skizze in der Kachel (4 : 3)
DETAIL = (380, 285)             # Skizze der gewählten Anordnung
COLUMNS = 3
TILE_WIDTH = THUMBNAIL[0] + 16

_PICTURES: Dict[tuple, Any] = {}          # (Skizze, 'light' | 'dark') -> PIL-Bild oder None


def sketch_picture(entry, theme: str) -> Optional[Any]:
    """PIL-Bild der Skizze einer Anordnung (aus der Bilddatei, sonst im Speicher gezeichnet)."""
    key = (entry.sketch, theme)
    if key not in _PICTURES:
        picture = None
        try:
            from PIL import Image
            with Image.open(heat_transfer.sketch_file(entry, theme)) as stored:
                picture = stored.convert("RGB")
        except Exception:
            try:
                import sketches
                picture = sketches.image(entry.sketch, theme).convert("RGB")
            except Exception:
                picture = None
        _PICTURES[key] = picture
    return _PICTURES[key]


def sketch_image(entry, size) -> Optional[ctk.CTkImage]:
    """Skizze für helles und dunkles Erscheinungsbild; None, wenn kein Bild verfügbar ist."""
    light, dark = sketch_picture(entry, "light"), sketch_picture(entry, "dark")
    if light is None or dark is None:
        return None
    return ctk.CTkImage(light_image=light, dark_image=dark, size=size)


def details_segments(entry) -> List[Tuple[str, bool]]:
    """
    Formel, Bezugslänge bzw. Definitionen, Gültigkeit, Argumente, Anmerkung und Quelle als Stücke
    (Text, tiefgestellt): Formelzeichen wie im Skriptum mit Punkt und Index (heat_transfer.typeset).
    Die Schlüsselwörter der Argumente bleiben, wie man sie tippt (L_0, R_1).
    """
    math = heat_transfer.typeset
    lines: List[List[Tuple[str, bool]]] = [[("FORMULA", False)]]
    lines += [[("  ", False)] + math(line) for line in entry.formula.splitlines()] + [[]]
    if entry.length:                                        # Bezugslänge bzw. Definitionen
        lines += [[(heat_transfer.NOTE_HEADINGS[entry.family].upper(), False)], [("  ", False)] + math(entry.length), []]
    if entry.validity:
        lines += [[("RANGE OF VALIDITY", False)], [("  ", False)] + math(entry.validity), []]
    lines += [[("ARGUMENTS", False)]]
    width = max(len(argument.name) for argument in entry.arguments)
    for argument in entry.arguments:
        unit = {heat_transfer.LENGTH: " (length)", heat_transfer.OFFSET: " (length)",
                heat_transfer.ANGLE: " (angle: number in degrees or with unit)"}.get(argument.kind, "")
        lines.append([(f"  {argument.name:<{width}}  ", False)] + math(argument.description + unit))
    if entry.family == heat_transfer.VIEW_FACTOR:
        lines += [[], [("RESULT", False)], [("  view factor from surface 1 to surface 2", False)]]
    if entry.remark:
        lines += [[], [("REMARK", False)], [("  ", False)] + math(entry.remark)]
    lines += [[], [("SOURCE", False)], [("  " + entry.source, False)]]
    segments: List[Tuple[str, bool]] = []
    for index, line in enumerate(lines):
        segments += line + ([("\n", False)] if index + 1 < len(lines) else [])
    return segments


def details_text(entry) -> str:
    """Der Text der Einzelansicht, wie er im Fenster steht (ohne die Tiefstellung)."""
    return "".join(text for text, _ in details_segments(entry))


SUBSCRIPT = "sub"                       # Marke der tiefgestellten Stücke in den Textfeldern


def insert_segments(textbox, segments, family: str = "Courier", size: int = 12) -> None:
    """
    Schreibt Stücke (Text, tiefgestellt) an das Ende eines CTkTextbox: Indizes kleiner und tiefer.
    Die Marke wird am Tk-Textfeld selbst eingerichtet (CTkTextbox.tag_config lässt keine Schrift zu) und
    folgt der Skalierung des Fensters.
    """
    inner = getattr(textbox, "_textbox", textbox)
    scaling = textbox._get_widget_scaling() if hasattr(textbox, "_get_widget_scaling") else 1.0
    font = tkfont.Font(root=inner, family=family, size=-max(7, round(0.76 * size * scaling)))
    inner._subscript_font = font                            # sonst gibt Python die Schrift frei
    inner.tag_configure(SUBSCRIPT, font=font, offset=-round(0.28 * size * scaling))
    for text, low in segments:
        inner.insert("end", text, (SUBSCRIPT,) if low else ())


def cancel_timers(window) -> int:
    """
    Bricht die noch anstehenden Zeitgeber (after) eines Fensters und seiner Teile ab; liefert ihre Zahl.

    Jedes CTkTextbox (customtkinter 5.2) hält eine Zeitschleife am Laufen (after(200, lambda: ...)) und bricht
    sie beim Zerstören nicht ab. Tk löscht mit dem Fenster zwar den Rückruf, der Zeitgeber bleibt aber stehen
    und ruft nach 0.2 s seinen Namen auf. Namen von Rückrufen bildet tkinter aus der Speicheradresse - wird
    in dieser Zeit ein neuer Rückruf angelegt (Kacheln des nächsten Fensters, Einträge eines Menüs), kann er
    denselben Namen erhalten und wird dann vom verwaisten Zeitgeber aufgerufen (belegt in der Menüprüfung:
    "<lambda>() missing 1 required positional argument" beim schnellen Öffnen und Schließen).
    """
    names, stack = set(), [window]
    while stack:
        widget = stack.pop()
        names.update(getattr(widget, "_tclCommands", None) or ())
        stack.extend(widget.winfo_children())
    cancelled = 0
    for timer in window.tk.splitlist(window.tk.call("after", "info")):
        try:
            script = window.tk.splitlist(window.tk.call("after", "info", timer))[0]
        except tk.TclError:                                # inzwischen abgelaufen
            continue
        if script in names:
            window.tk.call("after", "cancel", timer)
            cancelled += 1
    return cancelled


class FunctionBrowser(ctk.CTkToplevel):
    """Fenster zur Auswahl einer Anordnung; on_insert(text) fügt den Text in das Blatt ein."""

    def __init__(self, master, colors: dict, on_insert: Callable[[str], None],
                 family: str = heat_transfer.NUSSELT):
        super().__init__(master)
        self.colors, self.on_insert = colors, on_insert
        self.entry = None
        self.tiles: Dict[str, ctk.CTkFrame] = {}
        self.title("Functions")
        width = min(1160, self.winfo_screenwidth() - 60)
        height = min(860, self.winfo_screenheight() - 110)
        self.geometry(f"{width}x{height}")
        self.minsize(900, 560)
        # Nur über einem sichtbaren Hauptfenster "transient": mit verstecktem Hauptfenster (GUI-Tests)
        # bleibt das Fenster ungezeichnet, und Tk findet für den rollbaren Bereich mit seinen Kacheln
        # keine Ruhelage - update() kehrt dann nicht zurück
        if master.winfo_viewable():
            self.transient(master)
        self.configure(fg_color=colors["bg_dark"])
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        titles = [heat_transfer.FAMILY_TITLES[name] for name in heat_transfer.FAMILIES]
        self._family_of = dict(zip(titles, heat_transfer.FAMILIES))
        self.family_var = tk.StringVar(value=heat_transfer.FAMILY_TITLES[family])
        self.selector = ctk.CTkSegmentedButton(
            self, values=titles, variable=self.family_var, command=lambda _: self._show_family(),
            font=ctk.CTkFont(size=13, weight="bold"), text_color=colors["text"],
            fg_color=colors["bg_dark"], unselected_color=colors["bg_frame"],
            unselected_hover_color=colors["border"], selected_color=colors["accent"],
            selected_hover_color=colors["accent_hover"])       # wie die Karteireiter des Hauptfensters
        self.selector.grid(row=0, column=0, columnspan=2, sticky="w", padx=12, pady=(12, 8))

        # links: Kacheln (rollbar, eigenes Farbpaar - siehe CLAUDE.md zu rollbaren Bereichen)
        self.gallery = ctk.CTkScrollableFrame(self, fg_color=colors["bg_frame"], corner_radius=10,
                                              width=COLUMNS * (TILE_WIDTH + 12) + 4)
        self.gallery.grid(row=1, column=0, sticky="nsw", padx=(12, 6), pady=(0, 12))

        # rechts: die gewählte Anordnung
        detail = ctk.CTkFrame(self, fg_color=colors["bg_frame"], corner_radius=10)
        detail.grid(row=1, column=1, sticky="nsew", padx=(6, 12), pady=(0, 12))
        detail.grid_columnconfigure(0, weight=1)
        detail.grid_rowconfigure(2, weight=1)
        self.title_label = ctk.CTkLabel(detail, text="", font=ctk.CTkFont(size=16, weight="bold"),
                                        text_color=colors["text"], anchor="w", justify="left", wraplength=460)
        self.title_label.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 6))
        self.picture_label = ctk.CTkLabel(detail, text="", fg_color=colors["bg_input"], corner_radius=6,
                                          width=DETAIL[0], height=DETAIL[1])
        self.picture_label.grid(row=1, column=0, padx=14, pady=(0, 8))
        self.details = ctk.CTkTextbox(detail, font=ctk.CTkFont(family="Courier", size=12), wrap="word",
                                      fg_color=colors["bg_input"], text_color=colors["text"], height=120)
        self.details.grid(row=2, column=0, sticky="nsew", padx=14, pady=(0, 8))
        ctk.CTkLabel(detail, text="Text for the equation sheet (can be changed before inserting):",
                     font=ctk.CTkFont(size=12), text_color=colors["text_dim"], anchor="w"
                     ).grid(row=3, column=0, sticky="ew", padx=14)
        self.insert_box = ctk.CTkTextbox(detail, font=ctk.CTkFont(family="Courier", size=13), wrap="word",
                                         fg_color=colors["bg_input"], text_color=colors["text"], height=98,
                                         border_width=1, border_color=colors["border"])
        self.insert_box.grid(row=4, column=0, sticky="ew", padx=14, pady=(2, 8))
        buttons = ctk.CTkFrame(detail, fg_color="transparent")
        buttons.grid(row=5, column=0, sticky="e", padx=14, pady=(0, 12))
        self.insert_button = ctk.CTkButton(buttons, text="Insert", width=110, command=self.insert,
                                           fg_color=colors["accent"], hover_color=colors["accent_hover"],
                                           text_color="#ffffff", font=ctk.CTkFont(size=13, weight="bold"))
        self.insert_button.pack(side="left", padx=(0, 8))
        ctk.CTkButton(buttons, text="Close", width=90, command=self.destroy, fg_color=colors["bg_dark"],
                      hover_color=colors["border"], border_width=1, border_color=colors["border"],
                      text_color=colors["text"]).pack(side="left")

        self.bind("<Escape>", lambda _: self.destroy())
        self._show_family()
        self.after(60, self.lift)

    def destroy(self):
        """Schließt das Fenster; seine Zeitgeber enden mit ihm (siehe cancel_timers)."""
        cancel_timers(self)
        super().destroy()

    # --- Auswahl ---
    @property
    def family(self) -> str:
        return self._family_of[self.family_var.get()]

    def show(self, family: str):
        """Wechselt zur Familie (Aufruf aus dem Menü bei offenem Fenster)."""
        self.family_var.set(heat_transfer.FAMILY_TITLES[family])
        self._show_family()
        self.lift()
        self.focus_set()

    def _show_family(self):
        """Baut die Kacheln der gewählten Familie auf und wählt die erste Anordnung."""
        for child in self.gallery.winfo_children():
            child.destroy()
        self.tiles = {}
        row = 0
        for group in heat_transfer.groups(self.family):
            ctk.CTkLabel(self.gallery, text=heat_transfer.typeset_plain(group),
                         font=ctk.CTkFont(size=13, weight="bold"),
                         text_color=self.colors["text"], anchor="w"
                         ).grid(row=row, column=0, columnspan=COLUMNS, sticky="ew", padx=6, pady=(10, 2))
            row += 1
            members = [entry for entry in heat_transfer.entries(self.family) if entry.group == group]
            for index, entry in enumerate(members):
                tile = self._tile(entry)
                tile.grid(row=row + index // COLUMNS, column=index % COLUMNS, padx=5, pady=5, sticky="n")
            row += (len(members) + COLUMNS - 1) // COLUMNS
        first = heat_transfer.entries(self.family)[0]
        self.select(first.key)
        try:
            self.gallery._parent_canvas.yview_moveto(0)
        except Exception:
            pass

    def _tile(self, entry) -> ctk.CTkFrame:
        tile = ctk.CTkFrame(self.gallery, fg_color=self.colors["bg_input"], corner_radius=8, border_width=2,
                            border_color=self.colors["border"], width=TILE_WIDTH)
        image = sketch_image(entry, THUMBNAIL)
        picture = ctk.CTkLabel(tile, text="" if image else entry.key, image=image, width=THUMBNAIL[0],
                               height=THUMBNAIL[1], text_color=self.colors["text_dim"])
        picture.pack(padx=6, pady=(6, 2))
        caption = ctk.CTkLabel(tile, text=heat_transfer.typeset_plain(entry.title), font=ctk.CTkFont(size=11),
                               wraplength=THUMBNAIL[0],
                               text_color=self.colors["text"], justify="center", height=30)
        caption.pack(padx=6, pady=(0, 6))
        for widget in (tile, picture, caption):
            widget.bind("<Button-1>", lambda _, key=entry.key: self.select(key))
            widget.bind("<Double-Button-1>", lambda _, key=entry.key: (self.select(key), self.insert()))
        self.tiles[entry.key] = tile
        return tile

    def select(self, key: str):
        """Zeigt eine Anordnung rechts an."""
        entry = heat_transfer.find(self.family, key)
        if self.entry is not None and self.entry.key in self.tiles:
            self.tiles[self.entry.key].configure(border_color=self.colors["border"])
        self.entry = entry
        self.tiles[key].configure(border_color=self.colors["accent"])
        self.title_label.configure(text=heat_transfer.typeset_plain(entry.title))
        image = sketch_image(entry, DETAIL)
        self.picture_label.configure(image=image, text="" if image else "(no sketch)")
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        insert_segments(self.details, details_segments(entry))
        self.details.configure(state="disabled")
        self.insert_box.delete("1.0", "end")
        self.insert_box.insert("1.0", heat_transfer.insert_text(entry))

    def insert(self):
        """Fügt den (gegebenenfalls geänderten) Text in das Gleichungsblatt ein und schließt das Fenster."""
        text = self.insert_box.get("1.0", "end-1c").strip("\n")
        if text.strip():
            self.on_insert(text)
        self.destroy()
