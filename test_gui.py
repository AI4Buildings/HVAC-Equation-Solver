"""
Headless GUI-Regressionstests für main.py (EquationSolverApp).

Deckt die im GUI-Review (Oktober 2026) gefundenen und behobenen Fehler ab:
Datei-Operationen, Undo-Stack, Tastenkürzel, Startwerte-Dialog,
Re-Entrancy von solve(), Fehlermeldungen, Hilfetexte, Schriftgröße.

Ausführen mit:  python3 test_gui.py
Das Hauptfenster wird versteckt (withdraw); Dialoge von messagebox und
filedialog werden durch Attrappen ersetzt, damit nichts blockiert.
Hinweis: Der Tastenkürzel-Test holt das Fenster kurz in den Vordergrund -
währenddessen nicht tippen, sonst landen die Zeichen im Test-Editor.
"""
import faulthandler
import os
import re
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
# Wachhund: hängt ein Test (z.B. modaler Dialog), Traceback + Abbruch
faulthandler.dump_traceback_later(600, exit=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from tkinter import filedialog, messagebox
from tkinter import font as _tkfont
import customtkinter as ctk

import main
from main import EquationSolverApp, FUNCTION_HELP_TEXT, FONT_SIZE_MIN, FONT_SIZE_MAX
from parser import parse_equations, display_name
from solver import solve_system

PASSED = []
FAILED = []


def check(name, cond, extra=""):
    (PASSED if cond else FAILED).append(name)
    print(("OK  " if cond else "FAIL"), name, extra)


# --- Attrappen für modale Dialoge -----------------------------------------
MESSAGES = []
for _name in ("showinfo", "showerror", "showwarning"):
    setattr(messagebox, _name, lambda *a, _n=_name, **k: MESSAGES.append((_n, a)))

# Rückfrage des PDF-Exports (lösen vor dem Export?): Antwort None = abbrechen
ASKED = []
_next_answer = [None]
# Rückfrage bei ungespeicherten Gleichungen (Examples, New, Open, Schließen): Antwort False = verwerfen
UNSAVED = []
_unsaved_answer = [False]


def _ask_yes_no_cancel(*a, **k):
    if a and a[0] == main.UNSAVED_TITLE:
        UNSAVED.append(a)
        return _unsaved_answer[0]
    ASKED.append(a)
    return _next_answer[0]


messagebox.askyesnocancel = _ask_yes_no_cancel

_next_open_path = [""]
_next_save_path = [""]
_open_calls = []
filedialog.askopenfilename = lambda **k: (_open_calls.append(1), _next_open_path[0])[1]
filedialog.asksaveasfilename = lambda **k: _next_save_path[0]

TMP = tempfile.mkdtemp(prefix="test_gui_")

app = EquationSolverApp()
app.withdraw()
INITIAL_FONT_SIZE = app.font_size


def set_text(text):
    app.equations_text.delete("1.0", "end")
    app.equations_text.insert("1.0", text)


def get_text():
    return app.equations_text.get("1.0", "end-1c")


def solve(text):
    set_text(text)
    app.solve()


def shown_rows():
    """Variablennamen der angezeigten Ergebniszeilen (in Anzeigereihenfolge)."""
    return [row.winfo_children()[0].cget("text")
            for row in app.var_rows_container.winfo_children()]


def all_children(widget):
    for child in widget.winfo_children():
        yield child
        yield from all_children(child)


def open_dialog(show_func):
    """Öffnet einen Dialog und liefert das neue CTkToplevel-Fenster."""
    before = {str(w) for w in app.winfo_children()}
    show_func()
    app.update_idletasks()
    new = [w for w in app.winfo_children()
           if isinstance(w, ctk.CTkToplevel) and str(w) not in before]
    return new[-1] if new else None


def dialog_button(dialog, text):
    return [w for w in all_children(dialog)
            if isinstance(w, ctk.CTkButton) and w.cget("text") == text][0]


def value_entries(dialog):
    return [w for w in all_children(dialog) if isinstance(w, ctk.CTkEntry)]


def write_file(name, data: bytes):
    path = os.path.join(TMP, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


# ---------------------------------------------------------------------------
print("=== #7 Konstanten + Sweep ohne Gleichungen ===")
solve("T = 20:10:50 °C\np = 1 bar")
sol = app.last_solution or {}
check("Sweep bleibt erhalten (T ist Array)",
      isinstance(sol.get("T"), np.ndarray) and len(sol["T"]) == 4)
check("Konstante bleibt erhalten (p)", abs(sol.get("p", 0) - 1e5) < 1e-6)
check("Beide Zeilen angezeigt", sorted(shown_rows()) == ["T", "p"], str(shown_rows()))

solve("p = 1 bar")
check("Nur Konstanten weiterhin OK",
      (app.last_solution or {}).get("p") == 1e5 and shown_rows() == ["p"])

# ---------------------------------------------------------------------------
print("\n=== #9 Fehlermeldung wird nicht überschrieben ===")
solve("a = 5\nb = 3\nc = a + b\na = b + 1")
info = app.info_label.cget("text")
check("Widerspruchs-Meldung sichtbar", "Widersprüch" in info, repr(info))
check("Teillösung trotzdem angezeigt", "c" in shown_rows())
check("Status: PARTIAL SOLUTION",
      "PARTIAL" in app.result_status_label.cget("text"))
check("Statusleiste: Contradictory system",
      app.status_label.cget("text") == "Contradictory system")

solve("x = 2\ny = x + 1\nz^2 = -1")
info = app.info_label.cget("text")
check("Konvergenz-Meldung des Solvers sichtbar (nicht 'Equations: ...')",
      info and not info.startswith("Equations:"), repr(info))

solve("x = 2\ny = x + 1")
check("Nach Erfolg: Info-Zeile wieder normal",
      app.info_label.cget("text").startswith("Equations:")
      and app.info_label.cget("text_color") == main.COLORS["text_dim"])

# ---------------------------------------------------------------------------
print("\n=== #10 Undo-Stack wird bei Open/New zurückgesetzt ===")
path_b = write_file("B.hes", "y = 2 {document B}\n".encode("utf-8"))
set_text("x = 1 {document A}")
_next_open_path[0] = path_b
app.open_file()
check("Open lädt Datei B", get_text() == "y = 2 {document B}\n")
app._undo()
app._undo()
check("Undo nach Open stellt Dokument A NICHT wieder her",
      get_text() == "y = 2 {document B}\n", repr(get_text()))
app.save_file()
with open(path_b, encoding="utf-8") as f:
    check("Save nach Undo überschreibt Datei B nicht", f.read() == "y = 2 {document B}\n")

set_text("x = 1 {document A}")
app.new_file()
app._undo()
check("Undo nach New stellt altes Dokument NICHT wieder her", get_text() == "")

set_text("q = 1")
app.clear_all()
app._undo()
check("Clear All bleibt per Undo rückgängig machbar", get_text() == "q = 1")

# ---------------------------------------------------------------------------
print("\n=== #11 Fehlgeschlagenes Save As ===")
app.new_file()
set_text("x = 1")
MESSAGES.clear()
_next_save_path[0] = "/nonexistent_dir_test_gui/file.hes"
app.save_file_as()
check("Fehlermeldung angezeigt", any(m[0] == "showerror" for m in MESSAGES))
check("current_file NICHT gesetzt", app.current_file is None)
check("Label NICHT 'Saved'", "Saved" not in app.file_label.cget("text"),
      app.file_label.cget("text"))

good_path = os.path.join(TMP, "ok.hes")
_next_save_path[0] = good_path
app.save_file_as()
check("Erfolgreiches Save As setzt current_file + Label",
      app.current_file == good_path and "Saved" in app.file_label.cget("text"))

# ---------------------------------------------------------------------------
print("\n=== #12 Tastenkürzel verändern den Text nicht ===")
app.deiconify()
app.update()
tb = app.equations_text._textbox
original = "T_1 = 450 °C\nh = enthalpy(water, T=T_1, p=1 bar)"
for seq in ("<Control-o>", "<Control-s>", "<Control-p>", "<Control-plus>", "<Control-minus>",
            "<Control-equal>"):
    set_text(original)
    _next_open_path[0] = ""            # Open-Dialog "abgebrochen"
    app.current_file = good_path       # Save schreibt in Temp-Datei
    tb.focus_force()
    tb.mark_set("insert", "1.7")       # Cursor mitten in "450"
    app.update()
    n_open = len(_open_calls)
    tb.event_generate(seq)
    app.update()
    check(f"{seq} im Editor lässt Text unverändert", get_text() == original,
          repr(get_text()[:30]))
    if seq == "<Control-o>":
        check("<Control-o> öffnet genau einen Dialog", len(_open_calls) == n_open + 1)
    if seq == "<Control-p>":
        check("<Control-p> ruft den PDF-Export genau einmal auf (Rückfrage, da nicht gelöst)", len(ASKED) == 1,
              str(len(ASKED)))

print("\n=== Undo/Redo: klassische Tasten, z und y bleiben Buchstaben ===")
# Zustandsbits eines Tastenereignisses in Tk: Umschalt, Feststelltaste, Strg, Mod1.
# Mod1 ist unter macOS die Befehlstaste (Command), unter Windows der Zustand von NumLock.
SHIFT, LOCK, CTRL, MOD1 = 0x1, 0x2, 0x4, 0x8
TWO_STEPS = "a = 1\nb = 2"


def typed(*keys):
    """Editor mit zwei Undo-Schritten ('a = 1', dann Zeile 'b = 2'), Tasten (Zeichen, Zustand)
    senden - liefert den Text danach."""
    app.equations_text.delete("1.0", "end")
    tb.edit_reset()
    for part in ("a = 1", "\nb = 2"):
        tb.insert("end", part)
        tb.edit_separator()
    tb.mark_set("insert", "end-1c")
    tb.focus_force()
    app.update()
    for key in keys:
        if isinstance(key, str):                      # virtuelles Ereignis, z.B. "<<Redo>>"
            tb.event_generate(key)
        else:
            tb.event_generate(f"<KeyPress-{key[0]}>", state=key[1])
        app.update()
    return get_text()


for letter, state in (("z", 0), ("y", 0), ("Z", SHIFT), ("Y", SHIFT), ("x", 0)):
    check(f"Taste {letter} schreibt den Buchstaben", typed((letter, state)) == TWO_STEPS + letter,
          repr(typed((letter, state))))
native = MOD1 if sys.platform == "darwin" else CTRL
check("Rückgängig mit der Taste des Systems (macOS Cmd+Z, sonst Strg+Z)", typed(("z", native)) == "a = 1",
      repr(typed(("z", native))))
check("Zweimal Rückgängig", typed(("z", native), ("z", native)) == "", repr(typed(("z", native), ("z", native))))
check("Wiederherstellen mit Y (Strg+Y bzw. Cmd+Y)", typed(("z", native), ("y", native)) == TWO_STEPS,
      repr(typed(("z", native), ("y", native))))
check("Virtuelle Ereignisse <<Undo>> / <<Redo>> (die Tasten legt Tk je System fest)",
      typed("<<Undo>>") == "a = 1" and typed("<<Undo>>", "<<Redo>>") == TWO_STEPS, repr(typed("<<Undo>>", "<<Redo>>")))
if sys.platform == "darwin":
    # Cmd+Umschalt+Z lässt sich unter macOS nicht als Ereignis erzeugen (Tk macht aus Umschalt+z das
    # Zeichen Z, ein echter Tastendruck mit Befehlstaste liefert z) - geprüft wird Tks Zuordnung
    check("macOS: Cmd+Umschalt+Z ist weiter Wiederherstellen (Zuordnung von Tk unverändert)",
          "<Shift-Mod1-Key-z>" in tb.tk.splitlist(tb.tk.call("event", "info", "<<Redo>>"))
          and "<Mod1-Key-z>" in tb.tk.splitlist(tb.tk.call("event", "info", "<<Undo>>")),
          str(tb.tk.call("event", "info", "<<Redo>>")))
    check("macOS: Strg+Z / Strg+Y gelten weiter", typed(("z", CTRL)) == "a = 1"
          and typed(("z", CTRL), ("y", CTRL)) == TWO_STEPS, repr(typed(("z", CTRL), ("y", CTRL))))
check("Befehlstaste (Mod1) ist nur unter macOS an Undo/Redo gebunden",
      not [seq for system in ("win32", "x11")
           for sequences in EquationSolverApp._EXTRA_UNDO_KEYS[system].values() for seq in sequences
           if re.search(r"Command|Mod1|M1-", seq)]
      and not [seq for seq in tb.bind() if re.search(r"Key-[zyZY]>", seq)], str(tb.bind()))

if sys.platform in ("darwin", "win32"):
    # Windows nachgestellt: die virtuellen Ereignisse wie in Tk für Windows (tk.tcl), dazu die
    # Bindungen des Programms für Windows. Tk meldet dort NumLock als Mod1 - mit <Command-z>
    # am Editor wurde aus dem kleinen z ein Rückgängig, aus dem y ein Wiederherstellen.
    WINDOWS_EVENTS = {
        "<<Undo>>": ("<Control-Key-z>", "<Control-Lock-Key-Z>"),
        "<<Redo>>": ("<Control-Key-y>", "<Control-Lock-Key-Y>"),
        "<<Cut>>": ("<Control-Key-x>", "<Shift-Key-Delete>", "<Control-Lock-Key-X>"),
        "<<Copy>>": ("<Control-Key-c>", "<Control-Key-Insert>", "<Control-Lock-Key-C>"),
        "<<Paste>>": ("<Control-Key-v>", "<Shift-Key-Insert>", "<Control-Lock-Key-V>"),
    }

    def set_virtual_events(events):
        for virtual, sequences in events.items():
            for seq in tb.tk.splitlist(tb.tk.call("event", "info", virtual)):
                tb.tk.call("event", "delete", virtual, seq)
            tb.tk.call("event", "add", virtual, *sequences)

    saved_events = {virtual: tb.tk.splitlist(tb.tk.call("event", "info", virtual)) for virtual in WINDOWS_EVENTS}
    # macOS: "bind Text <Command-KeyPress> {# nothing}" - das gibt es unter Windows nicht
    saved_class_binding = tb.tk.call("bind", "Text", "<Mod1-KeyPress>")
    try:
        set_virtual_events(WINDOWS_EVENTS)
        tb.tk.call("bind", "Text", "<Mod1-KeyPress>", "")
        app._setup_undo_bindings("win32")
        NUM = MOD1
        for name, keys, expected in (
                ("z bei NumLock schreibt z", [("z", NUM)], TWO_STEPS + "z"),
                ("y bei NumLock schreibt y", [("y", NUM)], TWO_STEPS + "y"),
                ("x bei NumLock schreibt x", [("x", NUM)], TWO_STEPS + "x"),
                ("Z (Umschalt) bei NumLock schreibt Z", [("Z", NUM | SHIFT)], TWO_STEPS + "Z"),
                ("z bei NumLock und Feststelltaste schreibt Z", [("Z", NUM | LOCK)], TWO_STEPS + "Z"),
                ("z ohne NumLock schreibt z", [("z", 0)], TWO_STEPS + "z"),
                ("Strg+Z macht rückgängig (NumLock an)", [("z", CTRL | NUM)], "a = 1"),
                ("Strg+Z macht rückgängig (NumLock aus)", [("z", CTRL)], "a = 1"),
                ("Strg+Z mit Feststelltaste macht rückgängig", [("Z", CTRL | LOCK | NUM)], "a = 1"),
                ("Strg+Y stellt wieder her (NumLock an)", [("z", CTRL | NUM), ("y", CTRL | NUM)], TWO_STEPS),
                ("Strg+Y stellt wieder her (NumLock aus)", [("z", CTRL), ("y", CTRL)], TWO_STEPS),
                ("Strg+Umschalt+Z stellt wieder her", [("z", CTRL | NUM), ("Z", CTRL | SHIFT | NUM)], TWO_STEPS),
                ("y nach Strg+Z schreibt y, stellt nicht wieder her", [("z", CTRL | NUM), ("y", NUM)], "a = 1y"),
                ("z nach Strg+Z schreibt z, kein zweites Rückgängig", [("z", CTRL | NUM), ("z", NUM)], "a = 1z"),
        ):
            result = typed(*keys)
            check(f"Windows: {name}", result == expected, repr(result))
    finally:
        set_virtual_events(saved_events)
        tb.tk.call("bind", "Text", "<Mod1-KeyPress>", saved_class_binding)
        app._setup_undo_bindings()
    check("Tasten des eigenen Systems nach dem Windows-Test wiederhergestellt",
          all(tuple(tb.tk.splitlist(tb.tk.call("event", "info", virtual))) == tuple(sequences)
              for virtual, sequences in saved_events.items())
          and typed(("z", native)) == "a = 1" and typed(("z", 0)) == TWO_STEPS + "z")

print("\n=== Zwischenablage: Einfügen, Kopieren, Ausschneiden ===")
import subprocess
# Die Tests benutzen die echte System-Zwischenablage: Textinhalt sichern und
# am Ende wiederherstellen (Bilder o.ä. lassen sich so nicht sichern)
_clipboard_backup = None
if sys.platform == "darwin":
    _clipboard_backup = subprocess.run(["pbpaste"], capture_output=True).stdout
paste_keys = ["<<Paste>>"] + (["<Command-v>"] if sys.platform == "darwin" else ["<Control-v>"])
for how in paste_keys:
    set_text("x = 1\n")
    tb.edit_reset()
    tb.focus_force()
    app.clipboard_clear()
    app.clipboard_append("A = 20 cm2\nT_1 = 20 °C")
    tb.mark_set("insert", "end")
    tb.event_generate(how)
    app.update()
    check(f"Einfügen per {how}", get_text() == "x = 1\nA = 20 cm2\nT_1 = 20 °C", repr(get_text()))
tb.event_generate("<Command-z>" if sys.platform == "darwin" else "<Control-z>")
app.update()
check("Rückgängig nach Einfügen", get_text() == "x = 1\n", repr(get_text()))
set_text("q_dot = 50 W/m2")
tb.tag_add("sel", "1.0", "1.5")
tb.event_generate("<<Copy>>")
app.update()
check("Kopieren in die Zwischenablage", app.clipboard_get() == "q_dot" and get_text() == "q_dot = 50 W/m2")
tb.tag_add("sel", "1.0", "1.8")
tb.event_generate("<<Cut>>")
app.update()
check("Ausschneiden", app.clipboard_get() == "q_dot = " and get_text() == "50 W/m2", repr(get_text()))

# Kopieren übergibt den Text fest an die System-Zwischenablage
exported = []
_original_export = main.export_to_system_clipboard
main.export_to_system_clipboard = lambda text: exported.append(text) or True
set_text("T_1 = 20 °C")
tb.tag_add("sel", "1.0", "end-1c")
tb.event_generate("<<Copy>>")
app.update()
main.export_to_system_clipboard = _original_export
check("Kopieren -> Export an System-Zwischenablage", exported == ["T_1 = 20 °C"], str(exported))

if sys.platform == "darwin":
    # Echter Ablauf: kopieren, Programm beenden, danach einfügen
    child = (
        "import sys, warnings; warnings.filterwarnings('ignore');"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r});"
        "from main import EquationSolverApp;"
        "app = EquationSolverApp(); app.deiconify(); app.update();"
        "tb = app.equations_text._textbox;"
        "app.equations_text.insert('1.0', 'A = 20 cm² ⋅ µm'); tb.focus_force(); app.update();"
        "tb.tag_add('sel', '1.0', 'end-1c'); tb.event_generate('<<Copy>>'); app.update();"
        "app.destroy()")
    subprocess.run(["pbcopy"], input=b"vorher")
    subprocess.run([sys.executable, "-c", child], capture_output=True, timeout=60)
    after_exit = subprocess.run(["pbpaste"], capture_output=True,
                                env=dict(os.environ, LANG="en_US.UTF-8")).stdout.decode("utf-8")
    check("Zwischenablage bleibt nach Programmende erhalten", after_exit == "A = 20 cm² ⋅ µm", repr(after_exit))
    # Neu gestartetes Programm (frischer Prozess) fügt ein
    restarted = (
        "import sys, warnings; warnings.filterwarnings('ignore');"
        f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r});"
        "from main import EquationSolverApp;"
        "app = EquationSolverApp(); app.deiconify(); app.update();"
        "tb = app.equations_text._textbox; tb.focus_force(); app.update();"
        "tb.event_generate('<<Paste>>'); app.update();"
        "sys.stdout.buffer.write(app.equations_text.get('1.0', 'end-1c').encode('utf-8'));"
        "app.destroy()")
    pasted = subprocess.run([sys.executable, "-c", restarted], capture_output=True,
                            timeout=60).stdout.decode("utf-8")
    check("Nach Neustart einfügbar", pasted == "A = 20 cm² ⋅ µm", repr(pasted))

# Messdaten-Spalte (z.B. aus Excel/TXT kopiert) in eine Werteliste einfügen und lösen
set_text("T = [\n] °C\nT_u = 10 °C\ny = 2*(T - T_u)")
tb.focus_force()
app.clipboard_clear()
app.clipboard_append("20\r\n25\r\n30\r\n")
tb.mark_set("insert", "1.5")
tb.event_generate("<<Paste>>")
app.update()
app.solve()
app.update()
check("Eingefügte Messdaten-Spalte als Werteliste gelöst",
      app.last_solution is not None and np.allclose(app.last_solution.get("T", []), [293.15, 298.15, 303.15]),
      get_text() + " | " + app.info_label.cget("text"))

# Zeitlimit: Meldung nennt den Abbruch, Teillösung wird angezeigt
import solver as _solver_module
_old_limit = _solver_module.SOLVE_TIME_LIMIT
_solver_module.SOLVE_TIME_LIMIT = 3.0
set_text("p = 1 bar\na = exp(b) + c^2 + 1 + enthalpy(water, T=T_1, p=p)/1e6\nb = exp(c) + a^2 + 1\n"
         "c = exp(a) + b^2 + 1\nT_1 = 300 + d\nd^2 + e^2 = -1 - a^2\ne = d + f\nf*g = 1 + a\n"
         "g = sin(f) + 1\ny = 2*k\nk = 5")
app.solve()
app.update()
_solver_module.SOLVE_TIME_LIMIT = _old_limit
check("Zeitlimit: Meldung + Teillösung in der GUI",
      "Zeitlimit (3 s)" in app.info_label.cget("text") and "y" in app.value_labels
      and "PARTIAL" in app.result_status_label.cget("text"), app.info_label.cget("text"))

if _clipboard_backup is not None:
    subprocess.run(["pbcopy"], input=_clipboard_backup)
app.set_font_size(main.FONT_SIZE_DEFAULT)
app.withdraw()
app.update()

# ---------------------------------------------------------------------------
print("\n=== #13 Manuelle Startwerte (Block {$Startwerte ... $} im Blatt) ===")
app.new_file()
solve("x^2 = 9\n{$Startwerte\nx = -3\n$}")
check("Startwert aus dem Block wirkt (x = -3)", abs(app.last_solution["x"] + 3) < 1e-6)
app.new_file()
check("New löscht manuelle Startwerte", app.manual_initial_values == {})
solve("x^2 = 16")
check("Nach New: Standard-Wurzel x = +4", abs(app.last_solution["x"] - 4) < 1e-6)
app.manual_initial_values = {"x": -3.0}
app.solve()
check("Ohne Block keine Startwerte aus dem Speicher (Text ist die Quelle)",
      abs(app.last_solution["x"] - 4) < 1e-6 and app.manual_initial_values == {})

app.manual_initial_values = {"x": -3.0}
_next_open_path[0] = write_file("C.hes", "x^2 = 16\n\n{$Startwerte\nx = -3\n$}\n".encode("utf-8"))
app.open_file()
check("Open löscht manuelle Startwerte des vorigen Blatts", app.manual_initial_values == {})
app.solve()
check("Startwert aus der geöffneten Datei wirkt (x = -4)", abs(app.last_solution["x"] + 4) < 1e-6)

# Fehler im Block: Meldung mit Zeilennummer
MESSAGES.clear()
solve("x^2 = 9\n{$Startwerte\nx = 2*y\n$}")
check("Fehler im Startwerte-Block mit Zeilennummer",
      "Zeile 3" in app.info_label.cget("text") and "Startwert" in app.info_label.cget("text"),
      app.info_label.cget("text"))

# Dialog: OK ohne Eingabe speichert KEINE grauen Auto-Werte
SHEET = "T_1 = 20 °C\np = 1 bar\nh_x = 100 kJ/kg\nh_x = enthalpy(water, T=T_x, p=p)"
solve(SHEET)
dlg = open_dialog(app.show_initial_values_dialog)
entries = value_entries(dlg)
# Auto-Startwert unbekannter Temperatur = Mittel der vorgegebenen Temperaturen (T_1 = 20 °C)
auto_expected = "293.15"
check("Dialog zeigt grauen Auto-Wert (Mittel der gegebenen Temperaturen)",
      len(entries) == 1 and entries[0].get() == auto_expected,
      str([e.get() for e in entries]))
check("Keine editierbare Einheiten-ComboBox mehr (manual_units entfernt)",
      not any(isinstance(w, ctk.CTkComboBox) for w in all_children(dlg)))
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
check("OK ohne Eingabe speichert nichts", app.manual_initial_values == {} and get_text() == SHEET,
      str(app.manual_initial_values))
check("Kein manual_units-Attribut", not hasattr(app, "manual_units"))

dlg = open_dialog(app.show_initial_values_dialog)
entry = value_entries(dlg)[0]
entry.delete(0, "end")
entry.insert(0, "300")
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
check("Eingetippter Wert wird gespeichert", app.manual_initial_values == {"T_x": 300.0})
check("Wert steht als Block im Blatt (SI-Wert mit Einheit)",
      get_text() == SHEET + "\n\n{$Startwerte\nT_x = 300 K\n$}\n", repr(get_text()))
app.equations_text._textbox.edit_undo()
check("Undo entfernt den Block in einem Schritt", get_text() == SHEET, repr(get_text()))
app.equations_text._textbox.edit_redo()
check("Redo stellt ihn wieder her", "T_x = 300 K" in get_text())

dlg = open_dialog(app.show_initial_values_dialog)
entry = value_entries(dlg)[0]
check("Gespeicherter Wert wird wieder angezeigt", entry.get() == "300")
entry.delete(0, "end")
entry.insert(0, "abc")
MESSAGES.clear()
before = get_text()
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
check("Ungültige Eingabe: Fehler + alte Werte bleiben",
      any(m[0] == "showerror" for m in MESSAGES)
      and app.manual_initial_values == {"T_x": 300.0} and get_text() == before)
entry.delete(0, "end")
entry.insert(0, "30 °C")
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
check("Wert mit Einheit: bleibt im Blatt wie eingegeben",
      abs(app.manual_initial_values["T_x"] - 303.15) < 1e-9
      and "{$Startwerte\nT_x = 30 °C\n$}" in get_text() and get_text().count("$Startwerte") == 1,
      repr(get_text()))

# Von Hand geänderter Block wird im Dialog angezeigt und beim Lösen verwendet
set_text(get_text().replace("T_x = 30 °C", "T_x = 40 °C"))
dlg = open_dialog(app.show_initial_values_dialog)
entry = value_entries(dlg)[0]
check("Von Hand geänderter Block erscheint im Dialog", entry.get() == "313.15", entry.get())
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
check("Unveränderter Wert: Angabe im Blatt bleibt (40 °C)", "T_x = 40 °C" in get_text(), repr(get_text()))
app.solve()
check("Lösen mit Startwert-Block", app.last_solution is not None
      and abs(app.last_solution["T_x"] - 297.0) < 5, str(app.last_solution and app.last_solution.get("T_x")))

dlg = open_dialog(app.show_initial_values_dialog)
dialog_button(dlg, "Clear All").invoke()
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
check("Alle Werte gelöscht: Block wird entfernt", get_text().rstrip() == SHEET and app.manual_initial_values == {},
      repr(get_text()))

# Speichern und Öffnen: Block bleibt erhalten
set_text("x^2 = 25")
app.solve()
dlg = open_dialog(app.show_initial_values_dialog)
entry = value_entries(dlg)[0]
entry.delete(0, "end")
entry.insert(0, "-1")
dialog_button(dlg, "OK").invoke()
app.update_idletasks()
_next_save_path[0] = os.path.join(TMP, "startwerte.hes")
app.save_file_as()
app.new_file()
_next_open_path[0] = _next_save_path[0]
app.open_file()
app.solve()
check("Startwert übersteht Speichern + Öffnen (x = -5)",
      abs(app.last_solution["x"] + 5) < 1e-6, get_text())
app.manual_initial_values = {}

# ---------------------------------------------------------------------------
print("\n=== #14 Kein Re-Entrancy in solve() ===")
set_text("a = 2\nb = a*3")
app.after(0, app.solve)      # zweites F5, während der erste Lauf update() ruft
app.solve()
app.update()
check("Ergebniszeilen nicht doppelt", shown_rows() == ["a", "b"], str(shown_rows()))
check("Guard nach dem Lösen zurückgesetzt", app._solving is False)
check("Solve-Button wieder aktiv", app.solve_btn.cget("state") == "normal")

calls = []
app._solving = True
set_text("q = 1")
app.new_file()
app.clear_all()
check("New/Clear während des Lösens ignoriert", get_text() == "q = 1")
app._solving = False

# ---------------------------------------------------------------------------
print("\n=== #15 Hilfetexte in SI ===")
check("Hilfe nennt keine bar/kJ-Interneinheiten",
      not re.search(r"\[(bar|kJ/kg|kJ/\(kg K\))\]", FUNCTION_HELP_TEXT))
check("Hilfe nennt [Pa] und [J/kg]",
      "Pressure [Pa]" in FUNCTION_HELP_TEXT and "enthalpy [J/kg]" in FUNCTION_HELP_TEXT)
check("Keine Beispiele mit p=1 / p_tot=1 ohne Einheit",
      not re.search(r"p(_tot)?=1\s*\)", FUNCTION_HELP_TEXT))

too_long = [line for line in FUNCTION_HELP_TEXT.splitlines() if len(line) > 70]
check("Hilfe: alle Zeilen <= 70 Zeichen", not too_long, str(too_long))
# Alle Funktionsaufruf-Beispiele müssen lösbar sein (mit Konstanten-Kontext)
results = {}
for block in re.split(r"\n\s*\n", FUNCTION_HELP_TEXT):
    context = []
    for line in block.splitlines():
        code = re.sub(r"\s*\{[^}]*\}\s*$", "", line.strip())
        if re.match(r"^[A-Za-z_]\w* = [-\d.]+\s*\S*$", code) or code.startswith("FUNCTION "):
            context.append(code)                     # z.B. T_s = 500 °C; Funktion des Blatts
        elif re.match(r"^[A-Za-z_]\w* = \w+\(.*\)$", code) and "(...)" not in code:
            eqs, variables, consts, _, orig, _ = parse_equations("\n".join(context + [code]))
            ok, sol, msg = solve_system(eqs, variables, {}, constants=consts,
                                        original_equations=orig)
            var = code.split("=")[0].strip()
            results[code] = (ok, sol.get(var))
            check(f"Hilfe-Beispiel lösbar: {code}", ok, "" if ok else msg)
check("Hilfe-Beispiel einer Funktion des Blatts: dp_R(25, -2) = -100",
      results.get("dp_1 = dp_R(C_1, V_1)") == (True, -100.0), str(results.get("dp_1 = dp_R(C_1, V_1)")))
h_water = results.get("h = enthalpy(water, T=100 °C, p=1 bar)", (False, 0))[1] or 0
check("enthalpy(water, 100 °C, 1 bar) ≈ 2675.8 kJ/kg", abs(h_water - 2675766) < 100)
h_air = results.get("h = HumidAir(h, T=25 °C, rh=0.5, p_tot=1 bar)", (False, 0))[1] or 0
check("HumidAir(h, 25 °C, 50 %, 1 bar) ≈ 50.77 kJ/kg", abs(h_air - 50766) < 50)

def shown(var):
    """(Wert als float, Einheiten-Label) der Ergebniszeile einer Variable."""
    text = app.value_labels[var].cget("text")
    dd = app.unit_dropdowns.get(var)
    if dd is not None:
        unit = dd.get()
    else:
        unit = next(row.winfo_children()[1].cget("text")
                    for row in app.var_rows_container.winfo_children()
                    if row.winfo_children()[0].cget("text") == display_name(var))
    try:
        value = float(text)
    except ValueError:
        value = text
    return value, unit


app._insert_example()
check("Beispiel-Kopf nennt SI-Einheiten", "p[Pa], h[J/kg]" in get_text())
app.solve()
check("Eingebautes Beispiel löst", "SOLUTION FOUND" in app.result_status_label.cget("text"))
# Beispiel 10: Rohrnetz mit Größen mit Index, Feld-Zuweisung, FOR, FUNCTION und Fortsetzung mit ...
_rows = [row.winfo_children()[0].cget("text") for row in app.var_rows_container.winfo_children()]
check("Beispiel: Größen mit Index stehen im Reiter Arrays, nicht in der Ergebnisliste",
      not any("[" in name or name.startswith("_ix_") for name in _rows) and "dp_sum" in _rows
      and app.array_table is not None and [column.name for column in app.array_table.columns]
      == ["C_fit", "C_net", "C_pipe", "dp_net", "V_net"] and app.array_table.indices == [1, 2, 3], str(_rows[:12]))
app.set_array_unit("dp_net", "Pa")
app.unit_dropdowns["dp_sum"].set("Pa")
app._on_unit_changed("dp_sum", "Pa")
check("Beispiel: Rohrnetz - dp_net[2] = 79.375 Pa, Rückströmung negativ, Summe 98.36 Pa",
      app.array_table.cell("dp_net", 2) == "79.375" and app.array_table.column("dp_net").unit == "Pa"
      and app.array_table.cell("dp_net", 3).startswith("-") and abs(shown("dp_sum")[0] - 98.36) < 1e-9
      and app.array_table.cell("C_net", 3) == "44.06" and app.array_table.column("C_net").unit == "Pa/(m^3/h)^2",
      f"{app.array_table.cell('dp_net', 2)} {shown('dp_sum')}")
check("Beispiel: Heizkurve mit value()/quantity() -> T_VL = 65 °C", shown("T_VL") == (65.0, "°C"), str(shown("T_VL")))
check("Beispiel: Spreizung in K, T_RL = 45 °C, Q = 41.9 kW",
      shown("sigma_w") == (20.0, "K") and shown("T_RL") == (45.0, "°C")
      and abs(shown("Q_dot_H")[0] - 41.9) < 1e-9, f"{shown('sigma_w')} {shown('T_RL')} {shown('Q_dot_H')}")
check("Beispiel: IF wählt turbulent (Re = 30000)", abs(app.last_solution["Nu"] - 0.023*30000**0.8*7**0.4) < 1e-9)
# Wirtschaftliche Dämmdicke analytisch: (R + s/lambda)^2 = k_E*dT*t/(a*k_ins*lambda)
s_opt = (np.sqrt(0.10*15*5000/1000/(0.08*120*0.035)) - 0.5)*0.035
check("Beispiel: Optimierung der Dämmdicke = analytisch", abs(app.last_solution["s_ins"] - s_opt) < 1e-4,
      f"{app.last_solution['s_ins']} / {s_opt}")
check("Beispiel: Energie je Fläche in kWh/m²", shown("Q_a")[1] == "kWh/m^2" and abs(shown("Q_a")[0] - 15.874) < 0.01,
      str(shown("Q_a")))
check("Beispiel: NH3 mit REFERENCE R717 IIR (h' 0 °C = 200 kJ/kg) und Carnot implizit",
      abs(shown("h_r1")[0] - 1450.274) < 0.01 and abs(shown("h_r3")[0] - 365.880) < 0.01
      and abs(app.last_solution["EER"] - 4.86227) < 1e-4 and abs(app.last_solution["EER_C"] - 263.15/45) < 1e-6,
      f"{shown('h_r1')} {shown('h_r3')} {app.last_solution.get('EER')} {app.last_solution.get('EER_C')}")
check("Beispiel: IG: Heizwert CH4 = 50.03 MJ/kg, Zellspannung 1.229 V, molare Enthalpie in kJ/mol",
      abs(app.last_solution["H_u"] - 50.03e6) < 0.05e6 and abs(app.last_solution["E_0"] - 1.2289) < 1e-3
      and shown("E_0")[1] == "V" and shown("h_CO2")[1] == "kJ/mol" and abs(shown("h_CO2")[0] + 393.51) < 0.01
      and shown("M_CH4")[1] == "kg/kmol" and abs(shown("M_CH4")[0] - 16.04246) < 1e-4,
      f"{shown('H_u')} {shown('E_0')} {shown('h_CO2')} {shown('M_CH4')}")
# Dampfreformer im Gleichgewicht (EQUILIBRIUM): unabhängig über die Gleichgewichtskonstanten
import ideal_gas as _ig
from scipy.optimize import fsolve as _fsolve
_T_R = 1023.15
_gr = {n: _ig.standard_gibbs_RT(_ig.find_species(n), _T_R) for n in ('CH4', 'H2O', 'CO', 'CO2', 'H2')}
_Ksr = np.exp(-(_gr['CO'] + 3 * _gr['H2'] - _gr['CH4'] - _gr['H2O']))
_Kwgs = np.exp(-(_gr['CO2'] + _gr['H2'] - _gr['CO'] - _gr['H2O']))
def _sr(v):
    ch4, co, co2 = v
    h2o, h2 = 3 - co - 2 * co2, 2 * (1 - ch4) + co + 2 * co2
    tot = ch4 + h2o + co + co2 + h2
    return [ch4 + co + co2 - 1, co * h2 ** 3 / (ch4 * h2o * tot ** 2) / _Ksr - 1, co2 * h2 / (co * h2o) / _Kwgs - 1]
_x_ref = 1 - _fsolve(_sr, [0.1, 0.6, 0.3], xtol=1e-14)[0]
check("Beispiel: Dampfreformer mit EQUILIBRIUM (Umsatz wie Gleichgewichtskonstanten, Mengen in mol)",
      abs(app.last_solution["X_CH4"] - _x_ref) < 1e-9 and shown("n_H2_eq")[1] == "mol",
      f"{app.last_solution.get('X_CH4')} {_x_ref} {shown('n_H2_eq')}")
import heat_transfer as _ht
_eps_ref = (1 - np.exp(-1.25)) / (1 - 0.5 * np.exp(-1.25))        # Gegenstrom, NTU = 2.5, C = 0.5
check("Beispiel: Nusselt(pipe) für das Rohr aus Beispiel 5 (Re = 30000, turbulent mit Einlauf), dimensionslos",
      abs(app.last_solution["Nu_pipe"] - _ht.Nusselt('pipe', Re=30000.0, Pr=7.0, d=0.02, L=4.0)) < 1e-9
      and shown("Nu_pipe")[1] == "-" and shown("alpha_pipe")[1] == "W/(m^2*K)",
      f"{app.last_solution.get('Nu_pipe')} {shown('Nu_pipe')} {shown('alpha_pipe')}")
check("Beispiel: Gegenströmer mit Effectiveness (analytisch) in den Bezeichnungen des Skriptums (C_dot_min, "
      "C_star, NTU = UA/C_dot_min), Leistung in kW; Korrekturfaktor mit denselben NTU und C; Sichtfaktor Boden - Decke",
      abs(app.last_solution["eps_hx"] - _eps_ref) < 1e-12 and shown("Q_dot_hx")[1] == "kW"
      and abs(shown("Q_dot_hx")[0] - _eps_ref * 2 * 70) < 1e-3
      and shown("C_dot_min") == (2.0, "kW/K") and shown("C_star") == (0.5, "-") and shown("NTU") == (2.5, "-")
      and abs(app.last_solution["phi_fc"] - _ht.ViewFactor('rectangles_parallel', x=5.0, y=4.0, L=2.6)) < 1e-12
      and abs(app.last_solution["F_cross"] - (1 + 0.433 * 0.5 ** (0.5 * 1.6) * 2.5 ** 1.6) ** -0.267) < 1e-12
      and shown("F_cross")[1] == "-",
      f"{app.last_solution.get('eps_hx')} {_eps_ref} {shown('Q_dot_hx')} {shown('C_dot_min')} {shown('C_star')} "
      f"{shown('NTU')} {app.last_solution.get('phi_fc')} "
      f"{app.last_solution.get('F_cross')}")
check("Beispiel: keine Einheitenwarnung, kein Hinweis",
      app.unit_warning_label.cget("text") == "" and app.hints_label.cget("text") == "",
      app.unit_warning_label.cget("text") + app.hints_label.cget("text"))

# ---------------------------------------------------------------------------
print("\n=== #16 Diverses ===")
# Kein zweites EquationSolverApp (zweiter Tk-Root) - das lässt update()
# in späteren solve()-Aufrufen sporadisch hängen; Startwert oben gemerkt
check("Standard-Schriftgröße 16", INITIAL_FONT_SIZE == 16, str(INITIAL_FONT_SIZE))
app.set_font_size(100)
check("Schriftgröße max. 36", app.font_size == FONT_SIZE_MAX == 36)
app.set_font_size(1)
check("Schriftgröße min. 6", app.font_size == FONT_SIZE_MIN == 6)
app.set_font_size(main.FONT_SIZE_DEFAULT)

solve("a = 2\nb = a*3")
app.new_file()
check("New löscht last_solution", app.last_solution is None)
solve("a = 2\nb = a*3")
app.clear_all()
check("Clear löscht last_solution", app.last_solution is None)
solve("a = 2\nb = a*3")
_next_open_path[0] = path_b
app.open_file()
check("Open löscht last_solution", app.last_solution is None)

_next_open_path[0] = write_file("latin1.txt", "T_1 = 450 °C\nT_2 = T_1 + 10\n".encode("latin-1"))
MESSAGES.clear()
app.open_file()
check("Latin-1-Datei öffnet ohne Fehler", not MESSAGES and "450 °C" in get_text(),
      repr(get_text()[:20]))
app.solve()
check("Latin-1-Datei: T_1 = 723.15 K", abs((app.last_solution or {}).get("T_1", 0) - 723.15) < 1e-9)

_next_open_path[0] = write_file("bom.hes", "﻿x = 3\n".encode("utf-8"))
app.open_file()
check("UTF-8-BOM wird entfernt", get_text() == "x = 3\n", repr(get_text()))

_next_open_path[0] = os.path.join(TMP, "does_not_exist.hes")
MESSAGES.clear()
set_text("keep me")
app.open_file()
check("Nicht lesbare Datei: Fehler, Editor unverändert",
      any(m[0] == "showerror" for m in MESSAGES) and get_text() == "keep me")

# ---------------------------------------------------------------------------
print("=== Einheiten-Anzeige (Wert und Label aus derselben Einheit) ===")




def close(value, ref, rtol=1e-4):
    return isinstance(value, float) and abs(value - ref) <= rtol * abs(ref)


solve("T_h_in = 90 °C\nT_c_out = 40 °C\nT_c_in = 20 °C\n"
      "dT_1 = T_h_in - T_c_out\ntheta = T_h_in - T_c_in")
check("Temperaturdifferenz dT_1 = 50 K (nicht -223.15 °C)", shown("dT_1") == (50.0, "K"),
      str(shown("dT_1")))
check("Temperaturdifferenz theta = 70 K", shown("theta") == (70.0, "K"), str(shown("theta")))

# Temperaturdifferenzen immer in K; Charakter aus der Struktur, nicht aus dem Namen
for diff, out in (("dT", "T_2"), ("a", "b")):
    solve(f"T_1 = 20 °C\n{diff} = 10 K\n{out} = T_1 + {diff}")
    check(f"Differenz in K ({diff}): {diff} = 10 K, {out} = 30 °C",
          shown(diff) == (10.0, "K") and shown(out) == (30.0, "°C"), f"{shown(diff)} {shown(out)}")
solve("T_1 = 20 °C\nx = 10 °C\nT_2 = T_1 + x")
info = app.info_label.cget("text")
check("Differenz in °C (x = 10 °C) -> Fehler mit Zeile und Abhilfe, keine Lösung",
      "ERROR" in app.result_status_label.cget("text") and app.last_solution is None
      and info.startswith("Zeile 3: 'T_2 = T_1 + x'") and "in K eingeben" in info, info)
solve("Q = 41.9 kW\nm = 1 kg/s\nc = 4.19 kJ/(kg*K)\nQ = m*c*theta")
check("Temperatur im Produkt ohne Temperatur-Dimension = Differenz: theta = 10 K", shown("theta") == (10.0, "K"),
      str(shown("theta")))
# Nutzerfälle: Differenz zweier °C-Werte in K; (T1 - T2) im Produkt ist Differenz -> T2 absolut
solve("T1=10°C\nT2=20°C\nT1=T2+x")
check("T1 = T2 + x mit T1, T2 in °C: x = -10 K", shown("x") == (-10.0, "K"), str(shown("x")))
for order, expected in (("T1-T2", 75.0), ("T2-T1", 85.0)):
    solve(f"T1=80°C\nQ_dot=20kW\nm_dot=1 kg/s\nc=4 kJ/kgK\nQ_dot=m_dot*c*({order})")
    check(f"Q = m*c*({order}) mit T1 = 80 °C: T2 = {expected} °C", shown("T2") == (expected, "°C"), str(shown("T2")))
# Kombination absoluter Temperaturen, die weder Temperatur noch Differenz ergibt (Koeffizientensumme
# nicht 1 oder 0): ohne festgelegten Ursprung keine zulässige Operation -> Fehler mit den eindeutigen
# Schreibweisen (value() legt den Ursprung fest). Gerechnet wird immer in Kelvin, keine Skalen-Regel
for text, line in (("T_1=20°C\nT_2=40°C\n\n\nT_3=T_2+T_1", 5), ("T_1 = 20 °C\nT_2 = 40 °C\nT_1 + T_2 - T_3 = 0", 3),
                   ("T_1 = 20 °C\nT_2 = 40 °C\nT_3 = T_2 + T_1 + 2*abs(T_2 - T_1)", 3)):
    solve(text)
    info = app.info_label.cget("text")
    check(f"Kombination absoluter Temperaturen -> Fehler: {text.splitlines()[-1]}",
          "ERROR" in app.result_status_label.cget("text") and app.last_solution is None
          and info.startswith(f"Zeile {line}:") and "value(T_3, °C)" in info and "value(T_3, K)" in info, info)
solve("T_1=20°C\nT_2=40°C\nT_3=T_2+T_1")
forms = [line.split(": ", 1)[1] for line in app.info_label.cget("text").splitlines() if "Zahlenwerte" in line or "Kelvin-Werte" in line]
for form, expected in zip(forms, (60.0, 333.15)):
    solve(f"T_1=20°C\nT_2=40°C\n{form}")
    check(f"Vorgeschlagene Schreibweise löst eindeutig: {form} -> T_3 = {expected} °C",
          close(shown("T_3")[0], expected) and shown("T_3")[1] == "°C", str(shown("T_3")))
check("Zwei Schreibweisen vorgeschlagen (°C-Zahlenwerte, Kelvin-Werte)", len(forms) == 2, str(forms))
# Summand, der eine Temperatur skaliert: Gesetz auf der Kelvin-Skala (Festlegung), kein Fehler
for text, name, expected in (("T_1 = 20 °C\nT_3 = 2*T_1", "T_3", 313.15),
                             ("T_1 = 20 °C\nr = 1.5\nT_3 = T_1*r", "T_3", 166.575)):
    solve(text)
    check(f"Temperatur mit Faktor in Kelvin: {text.splitlines()[-1]} -> {name} = {expected} °C",
          app.last_solution is not None and close(shown(name)[0], expected), str(shown(name)))
for text, name, expected in (("T_1 = 20 °C\nT_2 = 40 °C\nT_m = (T_1 + T_2)/2", "T_m", 30.0),
                             ("T_1 = 20 °C\nT_2 = 40 °C\nT_e = 2*T_2 - T_1", "T_e", 60.0),
                             ("T_1 = 20 °C\nT_2 = 40 °C\nT_4 = 10 °C\nT_m = (T_1 + T_2 + T_4)/3", "T_m", 23.3333)):
    solve(text)
    check(f"Affine Kombination (Koeffizientensumme 1) ist eine Temperatur: {name} = {expected} °C",
          close(shown(name)[0], expected) and shown(name)[1] == "°C", str(shown(name)))
solve("T_a = -5 °C\nT_VL = quantity(20 + 1.5*(20 - value(T_a, °C)), °C)")
check("Zahlenwertgleichung (Heizkurve in °C): T_VL = 57.5 °C", shown("T_VL") == (57.5, "°C"), str(shown("T_VL")))
solve("L_0 = 5 m\nn = 0.4\ny = L_0^n\nq = 2*y")
check("Einheit nicht bestimmbar -> Hinweis mit anzugebender Größe",
      app.hints_label.cget("text") == "ⓘ HINWEISE (1)" and "Einheit von q (oder von y) angeben"
      in app.last_analysis.hints[0], str(app.last_analysis.hints if app.last_analysis else None))
solve("L_0 = 5 m\nn = 0.4\ny = L_0^n\nq = 2*y\n{$Startwerte q = 2 m $}")
check("Startwert mit Einheit legt die Einheit fest (kein Hinweis)",
      shown("q")[1] == "m" and app.hints_label.cget("text") == "", str(shown("q")))
# Konstante 0 ohne Einheit: Einheit folgt aus den Gleichungen (null ist in jeder Einheit null)
solve("Q_12 = 0\nm = 2 kg\nc = 4.19 kJ/(kg*K)\nT_1 = 20 °C\nQ_12 + W_12 = m*c*(T_2 - T_1)\nW_12 = 10 kJ")
check("Konstante 0 ohne Einheit: keine Einheitenwarnung, Einheit kJ",
      app.unit_warning_label.cget("text") == "" and shown("Q_12") == (0.0, "kJ"), str(shown("Q_12")))
solve("x = 3\ny = 5 m\nz = y + x")
check("Konstante 3 ohne Einheit bleibt dimensionslos (Warnung bei y + x)", app.unit_warning_label.cget("text") != "")
# Nullpunkt-Test: Gleichung bleibt bei verschobenem Temperatur-Nullpunkt gültig
# (absolute Temperaturen verschieben sich mit, Differenzen nicht) - generisch, numerisch
for text, name, expected in (
        ("Q = 1 kJ\nm = 1 kg\nc = 0.1 kJ/(kg*K)\ndT = Q/(m*c)", "dT", (10.0, "K")),
        ("q = 50 W/m^2\nR_si = 0.13 m^2*K/W\nx = q*R_si", "x", (6.5, "K")),
        ("P = 100 W\nm = 500 kg\nc = 0.714 kJ/(kg*K)\nt = 1 h\nm*c*r = P\ny = r*t", "y", (1.0084, "K")),
        ("m_1 = 1 kg/s\nm_2 = 3 kg/s\nT_1 = 20 °C\nT_2 = 60 °C\nm_3 = m_1 + m_2\nm_3*T_3 = m_1*T_1 + m_2*T_2",
         "T_3", (50.0, "°C")),
        # m_3 ungleich m_1 + m_2: kein Ergebnis des Nullpunkt-Tests. T_1 ist eine sicher absolute
        # Temperatur als Faktor (Gesetz auf der Verhältnisskala Kelvin, wie eine Mischung mit
        # verschiedenen Wärmekapazitäten) - T_3 ist dann keine Differenz, sondern absolut
        # (bis 09.11.2026 über die Produktregel als 258.52 K angezeigt)
        ("m_1 = 1 kg/s\nm_2 = 3 kg/s\nT_1 = 20 °C\nT_2 = 60 °C\nm_3 = 5 kg/s\nm_3*T_3 = m_1*T_1 + m_2*T_2",
         "T_3", (-14.63, "°C")),
        ("T_1 = 20 °C\nT_2 = T_1*5^0.286", "T_2", (191.3603, "°C")),
        ("sigma = 5.67e-8 W/(m^2*K^4)\nq = 500 W/m^2\nT_u = 20 °C\nq = sigma*(T_s^4 - T_u^4)", "T_s", (83.6314, "°C"))):
    solve(text)
    value, unit = shown(name)
    check(f"Nullpunkt-Test: {text.splitlines()[-1][:40]} -> {expected[0]} {expected[1]}",
          unit == expected[1] and abs(value - expected[0]) < 1e-3, f"{value} {unit}")
# Wurzelregel (Gegenstück zur Potenzregel): eine Temperatur als n-te Wurzel ohne Temperaturgrößen ist absolut
# wie in der umgestellten Form sigma*T^4 = J - der Nullpunkt-Test hielt sie für eine Differenz (nur K wählbar)
_t_rad = (450 / 5.670374419e-8) ** 0.25 - 273.15
for text, name, expected in (
        ("J = 450 W/m^2\nT_r = (J/sigma#)^(1/4)", "T_r", (_t_rad, "°C")),
        ("J = 450 W/m^2\nT_r = sqrt(sqrt(J/sigma#))", "T_r", (_t_rad, "°C")),
        ("J = 450 W/m^2\nsigma#*T_r^4 = J", "T_r", (_t_rad, "°C")),
        ("F_1 = 0.4\nF_2 = 0.6\nJ_1 = 450 W/m^2\nJ_2 = 420 W/m^2\nT_L = 22 °C\n"
         "T_r = ((F_1*J_1 + F_2*J_2)/sigma#)^0.25\nT_op = (T_r + T_L)/2", "T_r",
         ((432 / 5.670374419e-8) ** 0.25 - 273.15, "°C")),
        ("J_1 = 450 W/m^2\nJ_2 = 420 W/m^2\nT_1 = (J_1/sigma#)^(1/4)\nT_2 = (J_2/sigma#)^(1/4)\ndT = T_1 - T_2", "dT",
         ((450 / 5.670374419e-8) ** 0.25 - (420 / 5.670374419e-8) ** 0.25, "K")),
        ("dT_1 = 30 K\ndT_2 = 10 K\ndT_m = sqrt(dT_1*dT_2)", "dT_m", (300 ** 0.5, "K")),
        ("T_a = 80 °C\nT_b = 20 °C\nT_c = 40 °C\ndT_1 = T_a - T_b\ndT_2 = T_c - T_b\ndT_m = sqrt(dT_1*dT_2)", "dT_m",
         (1200 ** 0.5, "K"))):
    solve(text)
    value, unit = shown(name)
    check(f"Wurzelregel: {text.splitlines()[-1][:44]} -> {expected[0]:.4g} {expected[1]}",
          unit == expected[1] and abs(value - expected[0]) < 1e-3, f"{value} {unit}")
solve("J = 450 W/m^2\nT_r = (J/sigma#)^(1/4)")
check("Wurzelregel: die Strahlungstemperatur lässt sich in °C und in K anzeigen",
      {"°C", "K"} <= set(app.unit_dropdowns["T_r"].cget("values")), str(app.unit_dropdowns["T_r"].cget("values")))
# Auswertungsfehler (Stoffwert außerhalb des Gültigkeitsbereichs, 0/0) erscheinen in der Meldung
for text, expected in (("p_2 = 90 bar\nh_3 = enthalpy(CO2, p=p_2, x=0)", "critical point"),
                       ("C_r = 1\nNTU = 2\neps = (1-exp(-NTU*(1-C_r)))/(1-C_r*exp(-NTU*(1-C_r)))",
                        "nicht definiert"),
                       ("T = 20 °C\np = 10 bar\nw = 0.01\nphi = HumidAir(rh, T=T, w=w, p_tot=p)",
                        "Zustand übersättigt")):
    solve(text)
    info = app.info_label.cget("text")
    check(f"GUI nennt Auswertungsfehler: {expected}", info.startswith("Auswertungsfehler:") and expected in info,
          info[:160])
solve("a = 2\nx + y = a\nx + 3*y = 4\nx + 2*y = 3")
check("GUI: überbestimmt, widerspruchsfrei -> Lösung", "SOLUTION FOUND" in app.result_status_label.cget("text")
      and shown("x")[0] == 1.0, app.info_label.cget("text"))
solve("p = 0.05 bar\nh = 2567 kJ/kg\nx = quality(water, p=p, h=h)")
check("quality() = -1 (überhitzt) -> Hinweis 'nicht im Nassdampfgebiet'",
      any("nicht im Nassdampfgebiet" in h for h in app.last_analysis.hints), str(app.last_analysis.hints))
solve("p = 1 bar\nh = 1500 kJ/kg\nx = quality(water, p=p, h=h)")
check("quality() im Nassdampfgebiet -> kein Hinweis", app.hints_label.cget("text") == "")
# Dimensionslose Ergebnisse umschaltbar (-, %, ‰, g/kg); Faktor/Summe behält die Eingabe-Einheit
solve("T = 26 °C\nphi_R = 40 %\np = 950 mbar\nx_R = HumidAir(x, T=T, phi=phi_R, p=p)\n"
      "n_P = 40\nV_dot_P = 35 m3/h\nV_dot = n_P*V_dot_P\nV_dot_2 = V_dot + V_dot_P")
app.unit_dropdowns["x_R"].set("g/kg"); app._on_unit_changed("x_R", "g/kg")
check("Wassergehalt in g/kg umschaltbar", abs(float(app.value_labels["x_R"].cget("text")) - 8.9725) < 1e-3,
      app.value_labels["x_R"].cget("text"))
check("n*V_dot_P und Summe behalten m3/h", shown("V_dot") == (1400.0, "m3/h") and shown("V_dot_2") == (1435.0, "m3/h"),
      f"{shown('V_dot')} {shown('V_dot_2')}")
solve("x_1 = 7 g/kg\nx_3 = x_1 + 0.001\neta = 80 %\neta_2 = eta*0.5\neta_3 = eta*eta")
check("Dimensionslose Einheiten bleiben (g/kg, %), Produkt zweier % ist eine Zahl",
      shown("x_3") == (8.0, "g/kg") and shown("eta_2") == (40.0, "%") and shown("eta_3")[1] == "-",
      f"{shown('x_3')} {shown('eta_2')} {shown('eta_3')}")
app._on_unit_changed("T2", "K")
solve("T1=10°C\nT2=20°C\nT1=T2+x")
app._on_unit_changed("x", "°C")
check("Differenz in °C umgestellt: ohne Offset (-10)", app.value_labels["x"].cget("text") == "-10",
      app.value_labels["x"].cget("text"))
solve("T_sun = 5800 K\nF = Blackbody_cumulative(T_sun, 4 µm)")
check("In K eingegebene absolute Temperatur (Strahlungsfunktion) nach Settings in °C",
      shown("T_sun") == (5526.85, "°C"), str(shown("T_sun")))

solve("R_si = 0.13 m^2*K/W\nd_1 = 20 cm\nlambda_1 = 2.3 W/mK\nT_i = 20 °C\nT_e = -10 °C\n"
      "U = 1/(R_si + d_1/lambda_1 + 0.04)\nq = U*(T_i - T_e)\nT_si = T_i - q*R_si")
v, u = shown("T_si")
check("Oberflächentemperatur T_si = 4.82 °C (absolut, nicht als Differenz)", close(v, 4.82164, 1e-3) and u == "°C",
      str((v, u)))
v, u = shown("U")
check("U-Wert in W/(m²K), nicht 0.0039 kW/m²K", close(v, 3.89171) and u.startswith("W/"), str((v, u)))

solve("p = 1 bar\nT_1 = 20 °C\nm_dot = 2 kg/s\nh_1 = enthalpy(water, T=T_1, p=p)\n"
      "Q_dot = m_dot*(enthalpy(water, T=80 °C, p=p) - h_1)")
v, u = shown("Q_dot")
check("Funktion im Ausdruck: Q_dot in kW (nicht kJ/kg)", close(v, 502.096) and u == "kW", str((v, u)))

solve("T = 1000 K\nlambda_max = Wien(T)\nL = 5 µm\nE_l = Eb(T, L)")
v, u = shown("lambda_max")
check("Wien: 2.898 µm (nicht 2.9e6 µm)", close(v, 2.89777) and u == "µm", str((v, u)))
v, u = shown("E_l")
check("Eb: 7139.6 W/(m²·µm)", close(v, 7139.62) and u == "W/(m^2*µm)", str((v, u)))
check("Eingabe 5 µm wird als 5 µm angezeigt", shown("L") == (5.0, "µm"), str(shown("L")))

solve("P_el = 2 MW\nUA = 500 W/K\nE = 3 MJ\nx = P_el*2")
check("2 MW bleibt '2 MW' (nicht '2000 MW')", shown("P_el") == (2.0, "MW"), str(shown("P_el")))
check("500 W/K bleibt '500 W/K' (nicht 'kW/K')", shown("UA") == (500.0, "W/K"), str(shown("UA")))
check("3 MJ bleibt '3 MJ'", shown("E") == (3.0, "MJ"), str(shown("E")))
v, u = shown("x")
check("Berechnete Leistung in kW (Settings)", close(v, 4000.0) and u == "kW", str((v, u)))

solve("T = 20:10:50 °C\nh = enthalpy(water, T=T, p=1 bar)")
check("Sweep T in °C angezeigt (nicht 293→323)",
      app.value_labels["T"].cget("text") == "[4× 20→50]" and shown("T")[1] == "°C",
      app.value_labels["T"].cget("text"))
check("Sweep h in kJ/kg angezeigt", shown("h")[1] == "kJ/kg" and "84.01" in app.value_labels["h"].cget("text"),
      app.value_labels["h"].cget("text"))
plot_T, plot_unit = app._display_values("T", app.last_solution["T"])
check("Plot-Daten in Anzeige-Einheit (°C)", np.allclose(plot_T, [20, 30, 40, 50]) and plot_unit == "°C")

solve("lambda = 0.6 W/mK\nd = 0.1 m\nalpha = 2*lambda/d")
check("Schlüsselwort 'lambda' als Variable, Anzeige als 'lambda'",
      "lambda" in shown_rows() and "_kw_lambda" not in shown_rows(), str(shown_rows()))
check("alpha = 12 aus lambda berechnet", close(shown("alpha")[0], 12.0))

solve("epsilon = 0.85\nsigma = 5.67E-8 W/(m^2*K^4)\nA = 2 m^2\nT_s = 500 °C\n"
      "Q_rad = epsilon*sigma*A*T_s^4")
v, u = shown("Q_rad")
check("Blatt mit Einheiten: Konstante ohne Einheit dimensionslos -> Q_rad in kW",
      close(v, 34.4419) and u == "kW", str((v, u)))

solve("m_dot = 2.78\np_1 = 3000000\nT_1 = 723.15\nh_1 = enthalpy(water, T=T_1, p=p_1)\n"
      "h_2 = enthalpy(water, T=373.15, p=100000)\nW_dot = m_dot*(h_1 - h_2)")
check("Reines Zahlen-Blatt: W_dot ohne (falsches) kJ/kg-Label und nicht dimensionslos", shown("W_dot")[1] == "",
      str(shown("W_dot")))
check("Reines Zahlen-Blatt: h_1 = enthalpy(...) weiterhin in kJ/kg", shown("h_1")[1] == "kJ/kg")

solve("alpha=10 W/m2K\n\nlambda=0.04 W/mK\n\nA=20cm2\n\nT_1=20°C\nT_2=15°C\n\nQ_dot=A*alpha*(T_1-T_2)")
v, u = shown("Q_dot")
check("Exponent ohne ^: Q_dot = 0.1 W mit Einheit (kW-Einstellung)", close(v, 1e-4) and u == "kW", str((v, u)))
check("Eingabe 20cm2 wird als '20 cm2' angezeigt", shown("A") == (20.0, "cm2"), str(shown("A")))

ROHR = """h_e=11 W/m2K
T_e=10°C
h_i=2000 W/m2K
T_i=90 °C
lambda_1=50 W/mK
lambda_2=0.04 W/mK
r_1=0.1 m
r_2=0.104 m
q_dot=50 W/m2

r_3=r_2+s

L=1 m
U_r_1  = 1 /( r_1  *( (1/r_1/h_i) + ln(r_2/r_1)/lambda_1 + ln(r_3/r_2)/lambda_2  +  (1/r_3/h_e) ) )
q_dot=U_r_1*2*r_1*pi*L*(T_i-T_e)"""
solve(ROHR)
check("Unit-Warnung angezeigt", app.unit_warning_label.cget("text") == "⚠ UNIT WARNINGS (1)",
      app.unit_warning_label.cget("text"))
section = app.unit_warnings_content
section.grid_remove()                       # Sektion zugeklappt
app.tab_view.set("Results")
app.unit_warning_label._label.event_generate("<Button-1>")   # Klick auf das Label
app.update()
check("Klick auf UNIT WARNINGS öffnet Residuals-Tab", app.tab_view.get() == "Residuals", app.tab_view.get())
check("Klick klappt die Warnungs-Sektion auf", bool(section.winfo_manager()))
warning_texts = [w.cget("text") for w in all_children(section) if isinstance(w, ctk.CTkLabel)]
check("Warnung nennt die Variable (q_dot)", "Variable: q_dot" in warning_texts, str(warning_texts))
check("Warnung mit lesbaren Einheiten (W/m^2 vs. W)",
      any("links: W/m^2 ≠ rechts: W" in t for t in warning_texts), str(warning_texts))
check("Kein sinnloses 'Faktor 0×'", not any("Faktor" in t for t in warning_texts), str(warning_texts))
app.tab_view.set("Results")

solve(ROHR.replace(" W/m2K", "").replace(" W/mK", "").replace("°C", "").replace(" °C", "")
      .replace(" W/m2", "").replace(" m\n", "\n").replace("r_3=r_2+s", "r_3=r_2+s\ns=0.1"))
info = app.info_label.cget("text")
check("Widerspruch nennt vorgegebenen und berechneten Wert",
      "q_dot ist vorgegeben (50)" in info and "29.0642" in info and "überbestimmt" in info, info)

solve(ROHR.replace("r_1  *( (1/r_1/h_i)", "r_1  ( (1/r_1/h_i)"))
info = app.info_label.cget("text")
check("Fehlendes '*': Zeile + Fundstelle statt 'Unvollständig'",
      "Zeile 14:" in info and "'r_1' ist keine Funktion" in info and "r_1  ▶(" in info, info)

ROHR_TYPO = ROHR.replace("q_dot=50 W/m2", "q_dot=50 W").replace("(1/r_1/h_i)", "(1/r_1h_i)")
solve(ROHR_TYPO)
info = app.info_label.cget("text")
check("Tippfehler r_1h_i: Strukturdiagnose statt Zählung",
      "Unterbestimmt" in info and "r_1h_i, r_3, s" in info and "Zeilen 11, 14" in info, info)
check("Tippfehler r_1h_i: Namens-Hinweis in der Meldung", "r_1 und h_i" in info, info)

solve(ROHR_TYPO.replace("r_3=r_2+s", "r_3=r_2+s\ns=0.1"))
check("Formal lösbar mit Tippfehler: Lösung + Hinweis-Label",
      "SOLUTION FOUND" in app.result_status_label.cget("text")
      and app.hints_label.cget("text") == "ⓘ HINWEISE (1)", app.hints_label.cget("text"))
app.deiconify()
app.update()
app.tab_view.set("Results")
app.update()
app.hints_label._label.event_generate("<Button-1>")
app.update()
check("Klick auf HINWEISE öffnet Residuals-Tab", app.tab_view.get() == "Residuals", app.tab_view.get())
hint_texts = [w.cget("text") for w in all_children(app.hints_content) if isinstance(w, ctk.CTkLabel)]
check("Hinweis-Sektion nennt r_1h_i", any("r_1h_i" in t for t in hint_texts), str(hint_texts))
app.tab_view.set("Results")
app.withdraw()
app.update()

solve("a = 2\nexp(z) = -a\nb = a*3")
check("Numerisch unlösbar: verständliche Meldung statt 'Unvollständig'",
      "Keine numerische Lösung für z (Zeile 2)" in app.info_label.cget("text"), app.info_label.cget("text"))

print("\n=== Settings, Plot-Dialoge, Fluidliste ===")
solve("T = 20 °C\ndT = 10 K\nT_2 = T + dT\np = 2 bar")
check("Anzeige vorher: T_2 = 30 °C", shown("T_2") == (30.0, "°C"), str(shown("T_2")))
app.temp_display_unit.set("K")
app.pressure_display_unit.set("Pa")
app.update()
check("Settings-Wechsel aktualisiert sofort: T_2 = 303.15 K", shown("T_2") == (303.15, "K"), str(shown("T_2")))
check("Settings-Wechsel aktualisiert sofort: p = 200000 Pa", shown("p") == (200000.0, "Pa"), str(shown("p")))
app.temp_display_unit.set("degC")
app.pressure_display_unit.set("bar")
app.update()
check("Zurück auf °C", shown("T_2") == (30.0, "°C"), str(shown("T_2")))

FIGS = []
class _RecordingFigure(main.Figure):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        FIGS.append(self)
main.Figure = _RecordingFigure
solve("T = 20:20:100 °C\np_s = pressure(water, T=T, x=0)\nh = enthalpy(water, T=T, x=0)")
app.deiconify()
app.update()
dialog = open_dialog(app.show_plot_dialog)
combos = [w for w in all_children(dialog) if isinstance(w, ctk.CTkComboBox)]
boxes = {w.cget("text"): w for w in all_children(dialog) if isinstance(w, ctk.CTkCheckBox)}
combos[0].set("T")
for name, box in boxes.items():
    if name in ("p_s", "h") and not box.get():
        box.toggle()
    elif name not in ("p_s", "h", "Grid", "Legend") and box.get():
        box.toggle()
dialog_button(dialog, "Plot").invoke()
app.update()
ax = FIGS[-1].axes[0] if FIGS else None
check("New Plot Window: zwei Kurven (p_s, h) über T in °C",
      ax is not None and len(ax.lines) == 2 and np.allclose(ax.lines[0].get_xdata(), [20, 40, 60, 80, 100])
      and ax.get_xlabel() == "T [°C]", str(ax and [l.get_label() for l in ax.lines]))
check("New Plot Window: Legende mit Einheiten",
      ax is not None and ax.get_legend() is not None
      and {t.get_text() for t in ax.get_legend().get_texts()} == {"h [kJ/kg]", "p_s [bar]"},
      str(ax and ax.get_legend() and [t.get_text() for t in ax.get_legend().get_texts()]))
dialog = open_dialog(app.show_quick_plot_dialog)
combos = [w for w in all_children(dialog) if isinstance(w, ctk.CTkComboBox)]
combos[0].set("T")
combos[1].set("p_s")
dialog_button(dialog, "Plot").invoke()
app.update()
ax = FIGS[-1].axes[0]
check("Quick Plot: eine Kurve p_s [bar] über T [°C]",
      len(ax.lines) == 1 and ax.get_xlabel() == "T [°C]" and ax.get_ylabel() == "p_s [bar]",
      f"{ax.get_xlabel()} / {ax.get_ylabel()}")
for window in app.winfo_children():
    if isinstance(window, ctk.CTkToplevel):
        window.destroy()
app.withdraw()
app.update()

fluids_text = main.fluid_help_text()
import CoolProp.CoolProp as _CP
all_fluids = _CP.get_global_param_string("fluids_list").split(",")
check("Fluidliste enthält alle CoolProp-Fluide", all(f in fluids_text for f in all_fluids),
      str([f for f in all_fluids if f not in fluids_text][:5]))
check("Fluidliste enthält alle Kurznamen", all(a in fluids_text for a in __import__("thermodynamics").FLUID_ALIASES))
_ig_names = __import__("ideal_gas").species_names()
_missing = [n for n in _ig_names if not re.search(r"(?<!\S)" + re.escape(n) + r" +\d", fluids_text)]
check("Fluidliste enthält alle IG:-Spezies mit Datenbereich, Quelle und Lizenz",
      not _missing and "Air              300-6000 K" in fluids_text and "Apache License 2.0" in fluids_text
      and "NASA TP-2002-211556" in fluids_text and max(len(l) for l in fluids_text.splitlines()) <= 75,
      str(_missing[:5]))

solve("e_1 = 0.94:-0.35:0.24\nT = 300 + 10*e_1")
check("Sweep-Anzeige: erster -> letzter Punkt (fallend)",
      app.value_labels["e_1"].cget("text") == "[3× 0.94→0.24]", app.value_labels["e_1"].cget("text"))
solve("C_r = 0.5:0.5:1.5\neps = (1-exp(-2*(1-C_r)))/(1-C_r*exp(-2*(1-C_r)))")
check("Sweep mit gescheitertem Punkt: Status PARTIAL + Grund",
      "PARTIAL" in app.result_status_label.cget("text") and "Punkt 2" in app.info_label.cget("text"),
      app.result_status_label.cget("text") + " | " + app.info_label.cget("text"))

solve("A = 20 qcm\nQ = A*2")
check("Unbekannte Einheit -> Fehlermeldung statt falscher Wert",
      "Unbekannte Einheit 'qcm'" in app.info_label.cget("text") and app.last_solution is None,
      app.info_label.cget("text"))

solve("T_1 = 20 °C\np = 1 bar\nh_1 = enthalpy(water, T=T_1, p=p)\nexp(z) = -1")
v, u = shown("h_1")
check("Teillösung: Werte mit Einheit (h_1 in kJ/kg)", close(v, 84.0061) and u == "kJ/kg", str((v, u)))

# ---------------------------------------------------------------------------
print("\n=== Optimierung (MINIMIZE/MAXIMIZE ... VARY ...) ===")
solve("y = (s - 0.0207)^2*1e4 + 1\nMINIMIZE y VARY s = 11 .. 30 mm")
v, u = shown("s")
check("Optimum in der Einheit der Grenzen (s in mm)", close(v, 20.7) and u == "mm", str((v, u)))
check("Status und Meldung der Optimierung",
      "SOLUTION FOUND" in app.result_status_label.cget("text")
      and "Minimum von y" in app.info_label.cget("text") and app.status_label.cget("text") == "Optimum found",
      app.info_label.cget("text"))
check("Residuals-Analyse beim Optimum vorhanden", app.last_analysis is not None)
check("Variierte Größe im Initial-Values-Dialog wählbar", "s" in app.known_variables)

solve("y = (s - 0.0207)^2\nMAXIMIZE y VARY s = 11 .. 30 mm")
check("Maximum am Rand wird gemeldet", "s an der Untergrenze" in app.info_label.cget("text"),
      app.info_label.cget("text"))

solve("a = 1\ns = 5 mm\ny = s^2 + a\nMINIMIZE y VARY s = 1 .. 9 mm")
check("Variierte Größe mit festem Wert -> Meldung mit Zeile",
      "Zeile 4: s hat im Blatt einen festen Wert" in app.info_label.cget("text"), app.info_label.cget("text"))
solve("y = a^2\na = 2\nMINIMIZE y VARY b = 1 .. 2")
check("Variierte Größe in keiner Gleichung -> Meldung",
      "b kommt in keiner Gleichung vor" in app.info_label.cget("text"), app.info_label.cget("text"))
solve("y = x^2\nMINIMIZE y VARY x 1 .. 2")
check("Syntaxfehler der Anweisung -> Meldung mit Zeile",
      "Zeile 2:" in app.info_label.cget("text") and "Bereich als x = a .. b" in app.info_label.cget("text"),
      app.info_label.cget("text"))
solve("y = 5 + 0*x\nMINIMIZE y VARY x = 0 .. 1")
check("Zielgröße unabhängig -> Teillösung mit Meldung",
      "PARTIAL" in app.result_status_label.cget("text") and "ändert sich nicht" in app.info_label.cget("text"),
      app.info_label.cget("text"))

solve("y = (x^2 - 4)^2 + x\nMINIMIZE y VARY x = -3 .. 3\n{$Startwerte\nx = 2\n$}")
check("Startwert im Block beim schlechteren Minimum: trotzdem globales Optimum",
      app.last_solution is not None and abs(app.last_solution["x"] + 2.0305) < 1e-3)

solve("a = [1 2 3] kg/s\nf = (m - a)^2\nMINIMIZE f VARY m = 0 .. 5 kg/s")
check("Optimum je Punkt einer Werteliste",
      isinstance(app.last_solution.get("m"), np.ndarray) and np.allclose(app.last_solution["m"], [1, 2, 3], atol=1e-4)
      and "Parametric Study: 3 points" in app.info_label.cget("text"), str(app.last_solution.get("m")))

# Bezugszustand im Blatt (REFERENCE R717 IIR) gilt nur für diesen Lauf
solve("REFERENCE R717 IIR\nh_1 = enthalpy(ammonia, T=0 °C, x=0)")
check("REFERENCE R717 IIR -> h' = 200 kJ/kg bei 0 °C", shown("h_1") == (200.0, "kJ/kg"), str(shown("h_1")))
solve("h_1 = enthalpy(ammonia, T=0 °C, x=0)")
check("Blatt ohne REFERENCE -> wieder CoolProp-Standard (345.7 kJ/kg)",
      shown("h_1")[0] is not None and abs(shown("h_1")[0] - 345.675) < 0.01, str(shown("h_1")))
solve("T_0 = -40 °C\nT_c = 25 °C\nEER_C*(T_c - T_0) = T_0")
check("Carnot implizit: EER_C*(T_c - T_0) = T_0 in Kelvin (3.587), kein Hinweis",
      abs(shown("EER_C")[0] - 3.58692) < 1e-4 and not app.last_analysis.hints, f"{shown('EER_C')}")
# Wellenlänge als Zahl ohne Einheit: SI (m) wie jede Zahl, keine µm-Deutung - Hinweis
solve("E_1 = Eb(573.15, 5)\nE_2 = Eb(573.15, 5 µm)")
check("Eb(573.15, 5) = 5 m (keine µm-Deutung) + Hinweis",
      app.last_solution["E_1"] < 1e-12 * app.last_solution["E_2"] and len(app.last_analysis.hints) == 1
      and "gilt als 5 m" in app.last_analysis.hints[0], str(app.last_analysis.hints))

# Anzeige: Startwert mit Einheit legt die Anzeige fest (q_V in kJ/m^3 statt bar), Energie je Länge,
# Rundungsrest nach Offset-Umrechnung, Zahl in Summe mit h-Eingabe -> Hinweis
solve("h_1 = 388 kJ/kg\nh_6 = 242 kJ/kg\nv_1 = 0.2367 m^3/kg\nq_V = (h_1 - h_6)/v_1\n"
      "{$Startwerte\nq_V = 600 kJ/m^3\n$}")
check("Startwert mit Einheit -> Anzeige q_V in kJ/m³", shown("q_V")[1] == "kJ/m^3"
      and abs(shown("q_V")[0] - 616.815) < 0.01, str(shown("q_V")))
solve("H = 3 m\nq = 20 W/m^2\nQ_l = H*q\nQ = 1 kW\nL = 20 m\nQ = q_x*L\nq_k = 0.5 kW/m\nq_2 = 2*q_k")
check("Wärmestrom je Länge: Anzeige in W/m (früher kg*m/s^3), auch als Unbekannte; in kW/m eingegeben bleibt kW/m",
      shown("Q_l") == (60.0, "W/m") and shown("q_x") == (50.0, "W/m") and shown("q_2") == (1.0, "kW/m")
      and app.unit_warning_label.cget("text") == "" and app.hints_label.cget("text") == "",
      f"{shown('Q_l')} {shown('q_x')} {shown('q_2')} {app.unit_warning_label.cget('text')} {app.hints_label.cget('text')}")
check("Auswahl der Zeile: W/m und kW/m",
      list(app.unit_dropdowns["Q_l"].cget("values")) == ["W/m", "kW/m"]
      and list(app.unit_dropdowns["q_2"].cget("values")) == ["kW/m", "W/m"],
      f"{app.unit_dropdowns['Q_l'].cget('values')} {app.unit_dropdowns['q_2'].cget('values')}")
app.unit_dropdowns["Q_l"].set("kW/m"); app._on_unit_changed("Q_l", "kW/m")
app.unit_dropdowns["q_2"].set("W/m"); app._on_unit_changed("q_2", "W/m")
check("Umstellen der Einheit: 60 W/m = 0.06 kW/m, 1 kW/m = 1000 W/m",
      shown("Q_l") == (0.06, "kW/m") and shown("q_2") == (1000.0, "W/m"), f"{shown('Q_l')} {shown('q_2')}")
solve("q_ES = 60 W/m\nt_B = 1800 h\nw_ES = q_ES*t_B")
check("Leistung je Länge mal Zeit -> 108 kWh/m (nicht N)", shown("w_ES") == (108.0, "kWh/m"), str(shown("w_ES")))
solve("T_0 = 0 °C\np_0 = pressure(ammonia, T=T_0, x=1)\nh_1 = enthalpy(ammonia, T=T_0, x=0.5)\n"
      "T_4 = temperature(ammonia, p=p_0, h=h_1)")
check("Kein Rundungsrest nach Offset-Umrechnung (T_4 = 0 °C)", shown("T_4") == (0.0, "°C"), str(shown("T_4")))
solve("Q_HL = 10 kW\nt_S = 2 h\nf = 24/(24 - t_S)\nQ_WP = Q_HL*f")
check("Zahl in Summe mit Zeit in h -> Hinweis 'gilt als 24 s'",
      any("gilt als 24 s" in h for h in app.last_analysis.hints), str(app.last_analysis.hints))

# Anzeige ohne nicht allgemeingültige Sonderregeln (Prüfung Oktober 2026)
solve("T_1 = 20 °C\nm = 2 kg/s\nc = 4.19 kJ/(kg*K)\nQ = 50 kW\nQ = m*c*(T_2 - T_1)\n{$Startwerte\nT_2 = 300 K\n$}")
check("Startwert in K für eine berechnete Größe: Einheit bleibt (°C)",
      close(shown("T_2")[0], 25.9666) and shown("T_2")[1] == "°C", str(shown("T_2")))
solve("T_1 = 80 °C\nT_2 = 20 °C\ntheta = T_1 - T_2")
check("Differenz: Einheitenauswahl nur K (°C ist immer absolut)",
      list(app.unit_dropdowns["theta"].cget("values")) == ["K"], str(app.unit_dropdowns["theta"].cget("values")))
solve("T = 300 K\nT_2 = 20 °C")
check("Nur Konstanten: in K eingegebene Temperatur wie eingegeben in K",
      shown("T") == (300.0, "K") and shown("T_2") == (20.0, "°C"), f"{shown('T')} {shown('T_2')}")
solve("T = 300\np = 100000\nR = 287\np*v = R*T")
check("Zahlenblatt: Einheit unbekannt, nicht dimensionslos (keine %-Auswahl)",
      shown("T")[1] == "" and "T" not in app.unit_dropdowns, str(shown("T")))
solve("Q = 5 W\nP = 2 W\nm = 1:1:3 kg/s\nZ = Q + P*m\nT_1 = 20:10:40 °C\nT_K = T_1 + 273.15")
check("Parameterstudie: Einheiten-Warnungen und Hinweise wie ohne Studie",
      app.unit_warning_label.cget("text") == "⚠ UNIT WARNINGS (1)" and app.hints_label.cget("text") == "ⓘ HINWEISE (1)",
      f"{app.unit_warning_label.cget('text')} {app.hints_label.cget('text')}")

# Winkel intern rad: berechnete Winkel in rad (umschaltbar deg), Zahl + Winkel -> Hinweis
solve("omega = 10 rad/s\nt = 2 s\nphi = omega*t\ny = sin(phi)\nalpha = 30 deg\nbeta = 2*alpha")
check("Winkel: phi = omega*t in rad, sin(phi) in rad, 2*alpha in deg",
      shown("phi") == (20.0, "rad") and close(shown("y")[0], 0.912945) and close(shown("beta")[0], 60)
      and shown("beta")[1] == "deg" and list(app.unit_dropdowns["phi"].cget("values")) == ["rad", "deg", "-"],
      f"{shown('phi')} {shown('y')} {shown('beta')}")
solve("alpha = 30 deg\nh = 90 - alpha")
check("Winkel: Zahl ohne Einheit in Summe mit Winkel -> Hinweis (rad)",
      app.hints_label.cget("text") == "ⓘ HINWEISE (1)" and "gilt als Wert in rad" in app.last_analysis.hints[0],
      str(app.last_analysis.hints if app.last_analysis else None))

# ---------------------------------------------------------------------------
print("\n=== EQUILIBRIUM: Meldungen nennen die Anweisung ===")
solve("n_1 = 1 mol\nn_2 = 0.1 mol\nEQUILIBRIUM T=100 K, p=1 bar\n  IN IG:N2 = n_1, IG:H2O = n_2\n"
      "  OUT IG:N2 = a, IG:H2O = b")
info = app.info_label.cget("text")
check("Auswertungsfehler zeigt 'EQUILIBRIUM (Zeile 3): IG:N2 = a' statt der internen Form",
      "EQUILIBRIUM (Zeile 3): IG:N2 = a" in info and "equilibrium(" not in info, repr(info[:200]))

solve("T = -10 °C\np = 1 bar\nEQUILIBRIUM T=T, p=p\n  IN IG:N2 = 0.07 mol/s, IG:H2O = 0.0226 mol/s\n"
      "  OUT IG:N2 = a, IG:H2O = b, IG:H2O(L) = c")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Hinweis: H2O(L) bei -10 °C ausgelassen, IG:H2O(cr) vorgeschlagen",
      any('IG:H2O(L)' in h and 'IG:H2O(cr) unter OUT' in h for h in hints), str(hints))
solve("T = -20:20:80 °C\np = 1 bar\nEQUILIBRIUM T=T, p=p\n  IN IG:N2 = 0.07 mol/s, IG:H2O = 0.0226 mol/s\n"
      "  OUT IG:N2 = a, IG:H2O = b, IG:H2O(L) = c, IG:H2O(cr) = e")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Kein Hinweis, wenn Eis und Wasser unter OUT stehen (Studie -20 ... 80 °C)",
      not any('nicht berücksichtigt' in h for h in hints), str(hints))
solve("T = 25 °C\np = 1 bar\nEQUILIBRIUM T=T, p=p\n  IN IG:H2 = 2 mol, IG:O2 = 1.5 mol, IG:N2 = 5.6 mol\n"
      "  OUT IG:H2O = a_D, IG:H2O(L) = a_L, IG:O2 = a_O2, IG:N2 = a_N2, IG:NO2 = a_NO2, IG:H2 = a_H2")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Gas außerhalb seines Datenbereichs (NO2 bei 25 °C): gelöst, Warnhinweis",
      (app.last_solution or {}).get('a_NO2') == 0 and any('Achtung' in h and 'IG:NO2' in h for h in hints), str(hints))

# --- Codeprüfung November 2026 ------------------------------------------------
# Optimierte Größe: die Einheiten-Auswahl rechnet aus der Lösung (früher: untere Grenze der VARY-Angabe)
solve("k_1 = 2\nk_2 = 0.5\nK = k_1*s/0.1 + k_2*0.1/s\nMINIMIZE K VARY s = 10 .. 400 mm")
app._on_unit_changed("s", "cm")
check("Optimierte Größe: Einheit umschalten zeigt das Optimum (5 cm), nicht die untere Grenze (1 cm)",
      abs(float(app.value_labels["s"].cget("text")) - 5.0) < 1e-4, app.value_labels["s"].cget("text"))
# Zusammengesetzte Einheit mit °C: Wert und Label aus derselben Einheit (früher SI-Wert unter °C/h)
solve("r = 2 °C/h\nq = 2*r")
check("Anzeige 2 °C/h und 4 °C/h (nicht 0.000556)", shown("r") == (2.0, "°C/h") and shown("q") == (4.0, "°C/h"),
      f"{shown('r')} {shown('q')}")
# Hinweise in Parameterstudien wie ohne Studie
solve("T_1 = 20:10:40 °C\nT_2 = 80 °C\nm = 2 kg/s\nc = 4.19 kJ/(kg*K)\nQ = m*c*(T_2 - T1)\nQ = 300 kW")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Parameterstudie: Namens-Hinweis (T1 neben T_1) wie ohne Studie",
      any('T1' in h and 'Tippfehler' in h for h in hints), str(hints))
solve("h = 1500:500:3000 kJ/kg\nx = quality(water, h=h, p=1 bar)")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Parameterstudie: quality = -1 erst am letzten Punkt -> Hinweis mit dem Punkt",
      any('nicht im Nassdampfgebiet' in h and 'Punkt 4' in h for h in hints), str(hints))
# Parameterstudien verschiedener Länge ohne Gleichung: Meldung statt Spalten verschiedener Länge
solve("T = 20:10:50 °C\nm = [1 2 3] kg/s")
check("Nur Parameterstudien verschiedener Länge: Meldung", "gleich viele Werte" in app.info_label.cget("text"),
      app.info_label.cget("text"))

# --- Codeprüfung November 2026, zweite Runde -----------------------------------
# Nur in K eingegebene Größen: daraus berechnete erscheinen wie eingegeben in K (früher -268.15 °C)
solve("dT = 10 K\ndT_h = dT/2\nx = 2*dT\na = 4 K\nc = dT - a")
check("dT = 10 K: dT/2, 2*dT und dT - a in K", shown("dT_h") == (5.0, "K") and shown("x") == (20.0, "K")
      and shown("c") == (6.0, "K"), f"{shown('dT_h')} {shown('x')} {shown('c')}")
solve("T_1 = 20 °C\ndT = 10 K\nx = dT/2\nT_2 = T_1 + dT")
check("Gegenprobe: mit T_1 in °C bleibt T_2 in °C, dT/2 in K", shown("T_2") == (30.0, "°C") and shown("x") == (5.0, "K"),
      f"{shown('T_2')} {shown('x')}")
# Luftwechsel: m3 wie m^3
solve("V_dot = 300 m3/h\nV = 150 m3\nn = V_dot/V")
check("Luftwechsel mit m3/h und m3: 2 1/h", shown("n") == (2.0, "1/h"), str(shown("n")))
# Stoffwerte unter dem Tripelpunkt: gerechnet, mit Hinweis
solve("h = enthalpy(water, T=-10 °C, p=1 bar)\np_s = pressure(water, T=-10 °C, x=1)\nh_g = enthalpy(water, T=-10 °C, x=1)")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Wasser bei -10 °C: Sättigungsdruck über Eis (259.9 Pa) und Sattdampf richtig, Flüssigkeit mit Hinweis",
      abs(app.last_solution['p_s'] - 259.874) < 0.01 and abs(app.last_solution['h_g'] - 2482559.5) < 1
      and abs(app.last_solution['h'] + 42363) < 1
      and [h for h in hints if 'nicht für den stabilen Zustand' in h] == [h for h in hints if "'h = enthalpy" in h]
      and sum('nicht für den stabilen Zustand' in h for h in hints) == 1, str(hints))
solve("h = enthalpy(water, T=5 °C, p=1 bar)\nh_0 = enthalpy(water, T=0 °C, x=0)\np_0 = pressure(R134a, T=-10 °C, x=1)")
hints = list(getattr(app.last_analysis, 'hints', []) or [])
check("Gegenprobe: Wasser bei 5 °C und 0 °C, R134a bei -10 °C ohne Hinweis",
      "SOLUTION" in app.result_status_label.cget("text") and not any('Tripelpunkt' in h for h in hints), str(hints))
solve("h = enthalpy(water, T=-52 °C, p=1 bar)")
check("Wasser bei -52 °C: Meldung statt unbrauchbarer Werte", "zu weit unter dem Tripelpunkt" in app.info_label.cget("text"),
      app.info_label.cget("text"))
solve("h = enthalpy(water, T=-10 °C, p=400 Pa)")
check("Wasser bei -10 °C und 400 Pa (Eis): Meldung", "Gebiet der festen Phase" in app.info_label.cget("text"),
      app.info_label.cget("text"))
# Name zugleich Größe und Funktion: Anzeige unter dem Namen aus dem Blatt
solve("T_1 = 20 °C\ncp = cp(air, T=T_1, p=1 bar)\ncp_2 = cp(air, T=80 °C, p=1 bar)")
check("cp = cp(...) und ein weiterer cp(...)-Aufruf: beide Zeilen, Name 'cp'", "cp" in shown_rows() and "cp_2" in shown_rows()
      and not any(name.startswith("_kw_") for name in shown_rows()), str(shown_rows()))
# Größe hebt sich heraus
solve("x = x + 1")
check("x = x + 1: Widerspruch statt 'nicht eindeutig'", "hebt sich" in app.info_label.cget("text"), app.info_label.cget("text"))
# Dialog Initial Values: Einheit der SI-Zahl (früher "kW" neben 100000)
unit_text = main.EquationSolverApp._si_unit_text
check("Initial Values: SI-Einheit zur Anzeige-Einheit",
      [unit_text(u) for u in (None, '', 'kW', 'bar', 'kJ/kg', '%', 'degC', 'kg/kmol', 'm3/h', 'W/(m^2*K)', 'kJ/mol')]
      == ['???', '-', 'W', 'Pa', 'J/kg', '-', 'K', 'kg/mol', 'm^3/s', 'W/(m^2*K)', 'J/mol'],
      str([unit_text(u) for u in (None, '', 'kW', 'bar', 'kJ/kg', '%', 'degC', 'kg/kmol', 'm3/h', 'W/(m^2*K)', 'kJ/mol')]))
# Winkel-Ergebnis: auch als Zahl wählbar (Kennzahl mit rad/s im Produkt)
solve("omega = 10 rad/s\nd = 0.2 m\nnu = 1e-6 m^2/s\nRe = omega*d^2/nu")
check("Kennzahl mit rad/s: Auswahl rad, deg, -", list(app.unit_dropdowns["Re"].cget("values")) == ['rad', 'deg', '-'],
      str(app.unit_dropdowns["Re"].cget("values")))
app._on_unit_changed("Re", "-")
check("Kennzahl als Zahl: 400000", abs(float(app.value_labels["Re"].cget("text")) - 4e5) < 1, app.value_labels["Re"].cget("text"))

# --- Konstanten des Programms (name#), Zeilennummern, Hell/Dunkel -----------------
import physical_constants
set_text("T = 500 K\nq = ")
app.equations_text.mark_set("insert", "2.4")
app.insert_constant("sigma")
check("Konstante einfügen: sigma# an der Schreibmarke", get_text().splitlines()[1] == "q = sigma#", get_text())
constants_menu = app._constants_menu(app)
labels = [constants_menu.entrycget(i, "label") for i in range(constants_menu.index("end") + 1)]
check("Menü Constants: alle Konstanten mit Wert, Einheit und Bedeutung",
      len(labels) == len(physical_constants.CONSTANTS) and labels[0].startswith("sigma#")
      and "5.670374419e-08" in labels[0] and "Stefan-Boltzmann" in labels[0], str(labels[:2]))
set_text("F_G = 2*")
app.equations_text.mark_set("insert", "1.end")
constants_menu.invoke(1)
check("Auswahl im Menü fügt g# ein", get_text().strip() == "F_G = 2*g#", get_text())
menubar = app.nametowidget(app.cget("menu"))
edit_menu = app.nametowidget(menubar.entrycget(1, "menu"))
view_menu = app.nametowidget(menubar.entrycget(2, "menu"))
check("Edit > Insert Constant, View > Line Numbers und Light Mode vorhanden",
      "Insert Constant" in [edit_menu.entrycget(i, "label") for i in range(edit_menu.index("end") + 1)]
      and [view_menu.entrycget(i, "label") for i in range(view_menu.index("end") + 1) if view_menu.type(i) == "checkbutton"]
      == ["Line Numbers", "Light Mode (Projector)"])
solve("T = 500 K\nA = 2 m^2\nQ = sigma#*A*T^4\nm = 2 kg\nF_G = m*g#\nsigma = 3\ny = 2*sigma")
check("Konstanten in den Ergebnissen: Name mit #, Wert und Einheit; eigene Größe sigma daneben",
      shown_rows() == ["A", "F_G", "g#", "m", "Q", "sigma", "sigma#", "T", "y"]
      and abs(shown("_cn_sigma")[0] - 5.670374e-08) < 1e-13 and shown("_cn_sigma")[1] == "W/(m^2*K^4)"
      and abs(shown("Q")[0] - 7.087968) < 1e-5 and shown("Q")[1] == "kW" and shown("F_G") == (19.6133, "N")
      and shown("y")[0] == 6.0, f"{shown_rows()} {shown('_cn_sigma')} {shown('Q')} {shown('F_G')}")
# Ergebniszeilen alphabetisch, wie man einen Namen in der Liste sucht: ohne Unterschied zwischen
# Groß- und Kleinschreibung (nach Zeichencodes standen alle Großbuchstaben vor allen kleinen),
# Ziffernfolgen nach ihrem Zahlenwert, angezeigte Namen (lambda, cp, sigma#)
solve("T_10 = 10\nT_2 = 2\nT_1 = 1\neta = 0.5\nQ_zu = 4\nh_1 = 3\nA = 7\na = 8\nm_dot = 1\nM = 2\nm = 3\n"
      "lambda = 0.04\nh_2s = 5\nh_2 = 6\nx = Q_zu*eta\nZ = 2*x\ny = Z + sigma#")
check("Ergebniszeilen alphabetisch (ohne Groß-/Kleinschreibung, T_2 vor T_10, klein vor groß)",
      shown_rows() == ["a", "A", "eta", "h_1", "h_2", "h_2s", "lambda", "m", "M", "m_dot", "Q_zu", "sigma#",
                       "T_1", "T_2", "T_10", "x", "y", "Z"], str(shown_rows()))
check("Sortierschlüssel: Unterstrich vor Buchstaben, Zahlen nach Wert, interne Namen wie angezeigt",
      sorted(["Ta", "T_a", "T", "T1", "T_1s", "T_1", "x_12", "x_2", "_kw_cp", "c_p", "p01", "p1"], key=main.name_sort_key)
      == ["c_p", "_kw_cp", "p01", "p1", "T", "T1", "T_1", "T_1s", "T_a", "Ta", "x_2", "x_12"],
      str(sorted(["Ta", "T_a", "T", "T1", "T_1s", "T_1", "x_12", "x_2", "_kw_cp", "c_p", "p01", "p1"],
                 key=main.name_sort_key)))
solve("T = 0:10:20 °C\nb = 2*value(T, K)\nB = 3*b\na_2 = b + 1\na_10 = b + 2\nc = 5")
check("Parameterstudie: Ergebniszeilen in derselben alphabetischen Reihenfolge",
      shown_rows() == ["a_2", "a_10", "b", "B", "c", "T"], str(shown_rows()))
dialog = open_dialog(app.show_initial_values_dialog)
names = [w.cget("text") for w in all_children(dialog) if isinstance(w, ctk.CTkLabel) and w.cget("text").endswith(":")]
dialog.destroy()
check("Initial Values: Größen in derselben Reihenfolge", [n for n in names if n in ("a_2:", "a_10:", "b:", "B:")]
      == ["a_2:", "a_10:", "b:", "B:"], str(names))
solve("sigma# = 5.67e-8\nq = sigma#*2")
check("sigma# belegen: Meldung mit Zeile", "Zeile 1" in app.info_label.cget("text")
      and "kann nicht belegt werden" in app.info_label.cget("text"), app.info_label.cget("text"))
# Zeilennummern neben den Gleichungen
set_text("\n".join(f"x_{i} = {i}" for i in range(1, 13)))
app.update()
app.refresh_line_numbers()
check("Zeilennummern: eingeblendet, 1 bis 12 neben den Zeilen",
      app.line_numbers.winfo_manager() == "grid" and app.line_number_texts() == [str(i) for i in range(1, 13)]
      and app.line_numbers_var.get(), str(app.line_number_texts()))
positions = app._line_number_positions()
line_height = app.equations_text._textbox.dlineinfo("1.0")[3]
check("Zeilennummern: Abstand wie die Zeilen des Editors",
      {positions[i + 1][1] - positions[i][1] for i in range(len(positions) - 1)} == {line_height}, str(positions[:3]))
set_text("\n".join(f"x_{i} = {i}" for i in range(1, 201)))
app.equations_text._textbox.see("150.0")
app.update()
app.refresh_line_numbers()
first_visible = int(app.equations_text._textbox.index("@0,0").split(".")[0])
check("Zeilennummern folgen dem Rollen (erste sichtbare Zeile, dreistellig)",
      first_visible > 100 and app.line_number_texts()[0] == str(first_visible) and "150" in app.line_number_texts(),
      str(app.line_number_texts()[:3]))
app.toggle_line_numbers()
app.update()
app.refresh_line_numbers()
check("Zeilennummern ausblenden (F7 / View)", app.line_numbers.winfo_manager() == "" and app.line_number_texts() == []
      and not app.line_numbers_var.get())
app.toggle_line_numbers()
app.update()
app.refresh_line_numbers()
check("Zeilennummern wieder einblenden", app.line_numbers.winfo_manager() == "grid" and len(app.line_number_texts()) > 5)
# Hell/Dunkel: ganzes Fenster, für den Projektor weißer Grund und schwarze Schrift
editor = app.equations_text._textbox
dark = (editor.cget("background"), editor.cget("foreground"))
app.toggle_theme()
app.update()
solve("T = 20 °C\nx = 2*T")
app.refresh_line_numbers()
value_label = app.value_labels["x"]
check("Light Mode: Editor weiß mit schwarzer Schrift, Ergebnisse und Leiste in hellen Farben",
      ctk.get_appearance_mode() == "Light" and (editor.cget("background"), editor.cget("foreground")) == ("#ffffff", "#000000")
      and value_label._apply_appearance_mode(value_label.cget("text_color")) == main.COLORS["value"][0]
      and app.line_numbers.cget("background") == main.COLORS["bg_frame"][0] and app.light_mode_var.get()
      and app.theme_btn.cget("text") == "☾" and "SOLUTION" in app.result_status_label.cget("text"),
      f"{ctk.get_appearance_mode()} {editor.cget('background')} {editor.cget('foreground')}")
app.toggle_theme()
app.update()
app.refresh_line_numbers()
check("Zurück zu Dark Mode: Farben wie vorher",
      ctk.get_appearance_mode() == "Dark" and (editor.cget("background"), editor.cget("foreground")) == dark
      and dark == (main.COLORS["bg_input"][1], main.COLORS["text"][1])
      and app.line_numbers.cget("background") == main.COLORS["bg_frame"][1] and not app.light_mode_var.get()
      and app.theme_btn.cget("text") == "☀", f"{editor.cget('background')} {editor.cget('foreground')}")

# --- Hell/Dunkel: die TATSÄCHLICH gezeichneten Farben ----------------------------
# (nicht die Einstellungen der Widgets: ein Karteireiter gab seine Farbe als festen Wert weiter, im
# hellen Modus blieben Ergebniszeilen, Tabellenkopf und Residuals mit schwarzem Grund stehen)
import tkinter as _tk


def _raw(widget, option):
    """Tk-Option direkt (customtkinter-Widgets lehnen cget('bg') ab)."""
    return str(widget.tk.call(widget._w, 'cget', '-' + option))


def _luminance(widget, color):
    r, g, b = [v / 65535 for v in widget.winfo_rgb(color)]
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4   # noqa: E731
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def drawn_color_problems(light):
    """
    (Flächen in der Farbe des anderen Erscheinungsbilds, Beschriftungen ohne Kontrast). Sichtbar
    sind Zeichenflächen samt ihrer Füllung, Beschriftungen, Textfelder, der Trennbalken und einfache
    Tk-Rahmen (auch der Inhalt eines rollbaren Bereichs); der Rahmen eines customtkinter-Widgets
    liegt unter seiner Zeichenfläche.
    """
    wrong, weak = [], []
    for w in all_children(app):
        if isinstance(w, _tk.Menu):
            continue
        colors = []
        if (isinstance(w, (_tk.Canvas, _tk.Label, _tk.Text, _tk.Entry, _tk.PanedWindow, ctk.CTkScrollableFrame))
                or type(w) is _tk.Frame):
            try:
                colors.append(_raw(w, 'bg'))
            except _tk.TclError:
                pass
        if isinstance(w, _tk.Canvas):
            for item in w.find_withtag('inner_parts'):
                try:
                    colors.append(w.itemcget(item, 'fill'))
                except _tk.TclError:
                    pass
        for color in colors:
            if not color:
                continue
            lum = _luminance(w, color)
            if (light and lum < 0.12) or (not light and lum > 0.75):
                wrong.append((color, type(w).__name__, type(w.master).__name__))
        if isinstance(w, (_tk.Label, _tk.Text, _tk.Entry)):
            text = _raw(w, 'text') if isinstance(w, _tk.Label) else type(w).__name__
            if isinstance(w, _tk.Label) and not text.strip():
                continue
            a, b = _luminance(w, _raw(w, 'fg')), _luminance(w, _raw(w, 'bg'))
            if (max(a, b) + 0.05) / (min(a, b) + 0.05) < 2.7:
                weak.append((text[:30], _raw(w, 'fg'), _raw(w, 'bg')))
    return sorted(set(wrong)), sorted(set(weak))


solve("T_1 = 20:10:40 °C\nT_2 = 80 °C\nm = 2 kg/s\nc = 4.19 kJ/(kg*K)\nQ = m*c*(T_2 - T1)\nQ = 300 kW\nx = 3\ny = 5 m\nz = y + x")
app.show_unit_warnings()
app.show_hints()
app.update()
check("Dark Mode: alle Flächen dunkel, alle Beschriftungen lesbar", drawn_color_problems(False) == ([], []),
      str(drawn_color_problems(False))[:400])
app.toggle_theme()
app.update()
check("Light Mode mit Zeilen, Warnungen und Hinweisen aus dem dunklen Modus: nichts bleibt dunkel",
      drawn_color_problems(True) == ([], []), str(drawn_color_problems(True))[:400])
app.tab_view.set("Results")
solve("x = 1\ny = 2")
check("Light Mode, neu gelöst (x = 1, y = 2): Tabellenkopf und Ergebniszeilen auf hellem Grund",
      drawn_color_problems(True) == ([], []), str(drawn_color_problems(True))[:400])
row = app.var_rows_container.winfo_children()[0]
check("Light Mode: Ergebniszeile gezeichnet in Weiß mit schwarzem Namen",
      _raw(row._canvas, 'bg') == "#ffffff" and (_raw(row.winfo_children()[0]._label, 'bg'),
                                                 _raw(row.winfo_children()[0]._label, 'fg')) == ("#ffffff", "#000000"),
      f"{_raw(row._canvas, 'bg')} {_raw(row.winfo_children()[0]._label, 'bg')}")
app.tab_view.set("Residuals")
app.update()
check("Light Mode, Karteireiter Residuals: heller Grund", drawn_color_problems(True) == ([], []),
      str(drawn_color_problems(True))[:400])
check("Trennbalken zwischen den Panels in der Fensterfarbe (hell)",
      isinstance(app.paned, _tk.PanedWindow) and _raw(app.paned, 'bg') == main.COLORS["bg_dark"][0], _raw(app.paned, 'bg'))
app.toggle_theme()
app.update()
check("Zurück zu Dark Mode mit Zeilen aus dem hellen Modus: nichts bleibt hell",
      drawn_color_problems(False) == ([], []) and _raw(app.paned, 'bg') == main.COLORS["bg_dark"][1],
      str(drawn_color_problems(False))[:400])
app.tab_view.set("Results")
app.update()
check("Dark Mode, Results: nichts bleibt hell", drawn_color_problems(False) == ([], []),
      str(drawn_color_problems(False))[:400])
# Ergebniszeile: der Name wird zuletzt eingepasst - bei schmaler Spalte weicht er, nicht der Wert
solve("T = 500 K\nq = sigma#*T^4")
row = next(r for r in app.var_rows_container.winfo_children() if r.winfo_children()[0].cget("text") == "sigma#")
check("Ergebniszeile: Wert und Einheit vor dem Namen eingepasst (5.670374e-08 wird nicht beschnitten)",
      row.pack_slaves()[-1] is row.winfo_children()[0] and app.value_labels["_cn_sigma"].cget("text") == "5.670374e-08",
      str([type(w).__name__ for w in row.pack_slaves()]))

# ---------------------------------------------------------------------------
print("\n=== PDF-Export: Gleichungen und Lösung ===")
import pdf_export
from datetime import datetime as _datetime
from CoolProp.CoolProp import PropsSI


def report_lines(equations=True, solution=True):
    """Textzeilen des Berichts, wie ihn der Export für den aktuellen Stand setzt."""
    blocks = app._report_blocks(get_text(), equations, solution, _datetime(2026, 12, 2, 10, 15))
    return [line for page in pdf_export.layout(blocks) for line in pdf_export.page_lines(page)]


def export_to(name, **parts):
    """Export in eine Datei im Testordner; liefert (Rückgabe, Pfad)."""
    path = os.path.join(TMP, name)
    if os.path.exists(path):
        os.remove(path)
    _next_save_path[0] = path
    return app.export_pdf(**parts), path


def pdf_pages(path):
    with open(path, "rb") as stream:
        data = stream.read()
    return len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", data)) if data.startswith(b"%PDF-") else 0


file_menu = app.nametowidget(menubar.entrycget(0, "menu"))
export_index = [i for i in range(file_menu.index("end") + 1)
                if file_menu.type(i) == "cascade" and file_menu.entrycget(i, "label") == "Export PDF"]
export_menu = app.nametowidget(file_menu.entrycget(export_index[0], "menu")) if export_index else None
check("File > Export PDF: beides, Gleichungen, Lösung und der Schalter Line Numbers",
      export_menu is not None
      and [(export_menu.type(i), "" if export_menu.type(i) == "separator" else export_menu.entrycget(i, "label"))
           for i in range(export_menu.index("end") + 1)]
      == [("command", "Equations and Solution..."), ("command", "Equations..."), ("command", "Solution..."),
          ("separator", ""), ("checkbutton", "Line Numbers")])

PDF_SHEET = ("{Erwärmung}\nm = 2 kg\nc = 4.18 kJ/(kg*K)\nT_1 = 20 °C\nT_2 = 60 °C\nQ = m*c*(T_2 - T_1)\n"
             "W = 5 bar\nE = Q + W\nx^2 + y^2 = 25\nx*y = 12\nlambda = 0.04 W/(m*K)\nE_b = Eb(T_2, 5)")
app.new_file()
app.current_file = os.path.join(TMP, "Aufgabe 3.hes")
solve(PDF_SHEET)
ASKED.clear()
written, path = export_to("aufgabe.pdf")
check("Export schreibt ein PDF, ohne Rückfrage bei aktueller Lösung", written is True and pdf_pages(path) >= 1
      and not ASKED and app.status_label.cget("text").startswith("Exported: aufgabe.pdf"),
      f"{written} {ASKED} {app.status_label.cget('text')}")
check("Seitenzahl der Datei wie gesetzt",
      pdf_pages(path) == len(pdf_export.layout(app._report_blocks(get_text(), True, True, _datetime.now()))))
lines = report_lines()
check("Kopf: Dateiname, Pfad, Programmversion", lines[0] == "Aufgabe 3.hes" and lines[1] == app.current_file
      and f"HVAC Equation Solver {main.__version__}" in lines[2], str(lines[:3]))
start = lines.index("Equations")
check("Vorgabe: Gleichungen ohne Zeilennummern", not app.pdf_line_numbers.get()
      and lines[start + 1:start + 13] == PDF_SHEET.split("\n"), str(lines[start + 1:start + 13]))
app.pdf_line_numbers.set(True)              # File > Export PDF > Line Numbers
lines = report_lines()
check("Schalter Line Numbers: Gleichungen mit den Zeilennummern des Editors",
      lines[start + 1:start + 13] == [f"{n} {text}" for n, text in enumerate(PDF_SHEET.split("\n"), start=1)],
      str(lines[start + 1:start + 13]))
check("Status und Meldung der Lösung", "● SOLUTION FOUND" in lines
      and "Equations: 5 Unknowns: 5 Status: OK" in [" ".join(line.split()) for line in lines],
      str(lines[lines.index("Solution"):lines.index("Solution") + 4]))
first = lines.index("Results (11)") + 2 if "Results (11)" in lines else 0
rows = [" ".join(line.split()) for line in lines[first:first + 11]]
check("Ergebnisse alphabetisch wie im Fenster, mit Wert und Einheit",
      [row.split()[0] for row in rows] == ["c", "E", "E_b", "lambda", "m", "Q", "T_1", "T_2", "W", "x", "y"]
      and [row.split()[0] for row in rows] == shown_rows() and rows[0] == "c 4.18 kJ/(kg*K)"
      and "Q 334.4 kJ" in rows and "T_2 60 °C" in rows and "lambda 0.04 W/(m*K)" in rows, str(rows))
app.unit_dropdowns["Q"].set("J")
app._on_unit_changed("Q", "J")
check("Im Fenster gewählte Einheit steht auch im PDF", "Q 334400 J" in [" ".join(row.split()) for row in report_lines()],
      str([row for row in report_lines() if row.startswith("Q ")]))
flat = "\n".join(lines)
check("Einheiten-Warnung mit Gleichung und Einheiten", "⚠ Unit Warnings (1)" in lines
      and "Variable: E - Dimensionsfehler" in lines and any("Q in J, W in Pa" in line for line in lines), flat[-900:])
check("Hinweis ausgeschrieben, ⓘ nicht als fehlendes Zeichen", "Hinweise (1)" in lines
      and "gilt als 5 m" in flat and "ⓘ" not in flat)
check("Residuen aller Gleichungen mit Lösungsweg",
      any(" ".join(line.split()) == "Q = m*c*(T_2 - T_1) direct 0.00E+00" for line in lines)
      and sum("block 1" in line for line in lines) == 2
      and "Block 1: x, y" in lines, flat[-600:])
check("Nur Gleichungen: keine Lösung im PDF", "Solution" not in report_lines(solution=False)
      and "6 Q = m*c*(T_2 - T_1)" in report_lines(solution=False))
check("Nur Lösung: keine Gleichungen im PDF", "Equations" not in report_lines(equations=False)
      and "● SOLUTION FOUND" in report_lines(equations=False))

# Lösung gehört nicht mehr zum Text: Rückfrage - Ja löst neu, Nein vermerkt es, Abbrechen schreibt nichts
set_text(PDF_SHEET.replace("m = 2 kg", "m = 4 kg"))
ASKED.clear()
_next_answer[0] = None
written, path = export_to("geaendert.pdf")
check("Geändertes Blatt: Rückfrage; Abbrechen schreibt keine Datei", written is False and len(ASKED) == 1
      and "geändert" in ASKED[0][1] and not os.path.exists(path), str(ASKED))
_next_answer[0] = False
written, path = export_to("geaendert.pdf")
lines = report_lines()
check("Nein: Export mit Vermerk, alte Ergebnisse bleiben als alt erkennbar", written is True and pdf_pages(path) >= 1
      and any(line.startswith("Achtung: Die Gleichungen wurden nach dieser Lösung geändert") for line in lines)
      and "2 m = 4 kg" in lines and any(" ".join(line.split()) == "m 2 kg" for line in lines),
      str([line for line in lines if line.startswith(("Achtung", "m "))]))
_next_answer[0] = True
written, path = export_to("geaendert.pdf")
lines = report_lines()
check("Ja: vor dem Export neu gelöst, kein Vermerk", written is True and abs(app.last_solution["Q"] - 668800.0) < 1e-6
      and any(" ".join(line.split()) == "Q 668.8 kJ" for line in lines)
      and not any(line.startswith("Achtung") for line in lines), str(app.last_solution.get("Q")))
ASKED.clear()
written, path = export_to("gleichungen.pdf", solution=False)
set_text(get_text() + "\n")
check("Nur Gleichungen: nie eine Rückfrage; Leerzeile am Ende ist keine Änderung", written is True and not ASKED
      and not app._solution_outdated(get_text()))

# Noch nicht gelöst
app.new_file()
set_text("a = 1\nb = 2*a")
_next_answer[0] = False
ASKED.clear()
written, path = export_to("ungeloest.pdf")
check("Nicht gelöstes Blatt: Rückfrage nennt es; ohne Lösen steht 'Nicht gelöst' im PDF",
      written is True and len(ASKED) == 1 and "noch nicht gelöst" in ASKED[0][1]
      and any(line.startswith("Nicht gelöst") for line in report_lines())
      and report_lines()[0] == "Untitled" and "Results" not in "\n".join(report_lines()))
app.new_file()
MESSAGES.clear()
written, path = export_to("leer.pdf")
check("Leeres Blatt: Meldung, keine Datei", written is False and not os.path.exists(path)
      and MESSAGES and MESSAGES[-1][0] == "showinfo", str(MESSAGES))

# Fehler beim Einlesen: Meldung im PDF, nichts vom vorigen Lauf (Warnungen, Hinweise, Residuen)
solve(PDF_SHEET)
solve("T = 20 Grad\ny = 2*T")
lines = report_lines()
check("Fehlermeldung im PDF, keine Warnungen/Residuen des vorigen Laufs", "● ERROR" in lines
      and any("Grad" in line and "Zeile 1" in line for line in lines)
      and not any(line.startswith(("⚠ Unit Warnings", "Hinweise", "Residuals", "Results")) for line in lines),
      str(lines[-6:]))
solve("x = 1")
app._show_error("Anfang " + "sehr lange Meldung " * 70 + "Ende der Meldung")
check("Lange Meldung: im Fenster gekürzt, im PDF vollständig", app.info_label.cget("text").endswith("...")
      and "Ende der Meldung" in "\n".join(report_lines()))

# Parameterstudie: alle Punkte als Tabelle, Größe der Studie zuerst, Punkt ohne Lösung als Strich
solve("T = [20 40 -400 80] °C\np = 2 bar\nh = enthalpy(water, T=T, p=p)\nb = 2*value(T, °C)\nB = 3")
lines = report_lines()
head = lines.index("Parametric Study (4 points)")
check("Parameterstudie: Kopf mit Einheiten, Studiengröße zuerst, übrige alphabetisch",
      lines[head + 1].split() == ["#", "T", "b", "h"] and lines[head + 2].split() == ["°C", "-", "kJ/kg"],
      str(lines[head + 1:head + 3]))
check("Parameterstudie: jeder Punkt eine Zeile, Punkt ohne Lösung mit Strich",
      [line.split()[:2] for line in lines[head + 3:head + 7]] == [["1", "20"], ["2", "40"], ["3", "-400"], ["4", "80"]]
      and lines[head + 3].split() == ["1", "20", "40", f"{PropsSI('H', 'T', 293.15, 'P', 2e5, 'Water') / 1000:.6g}"]
      and lines[head + 5].split()[2:] == ["-800", "–"], str(lines[head + 3:head + 7]))
check("Parameterstudie: Einzelwerte in der Liste, Meldung zu den gescheiterten Punkten",
      "Results (2)" in lines and any(" ".join(line.split()) == "p 2 bar" for line in lines)
      and "● PARTIAL SOLUTION" in lines and "Use Plot menu" not in "\n".join(lines), str(lines[:12]))
_next_answer[0] = None
written, path = export_to("studie.pdf")
check("Parameterstudie als PDF geschrieben", written is True and pdf_pages(path) >= 1)

# Schreibfehler: Meldung statt Absturz
MESSAGES.clear()
_next_save_path[0] = os.path.join(TMP, "gibt_es_nicht", "x.pdf")
check("Nicht schreibbares Ziel: Fehlermeldung mit dem gewählten Pfad, Rückgabe False", app.export_pdf() is False
      and MESSAGES and MESSAGES[-1][0] == "showerror" and _next_save_path[0] in MESSAGES[-1][1][1]
      and ".tmp" not in MESSAGES[-1][1][1] and app.status_label.cget("text") == "PDF export failed", str(MESSAGES))
check("Keine Zwischendateien im Zielordner", not [name for name in os.listdir(TMP) if name.endswith(".tmp")],
      str(os.listdir(TMP)))
app.current_file = None
app.pdf_line_numbers.set(False)

# Kommentare in blauer Schrift (beide Arten, mehrzeilig, hinter '...'); lange Zeile ohne Nummern mit Marke
_comment_sheet = ('a = 1 "Kommentar"\n{zwei\n Zeilen}\nb = 2*a ...   {dritter}\n    + 1\n'
                  'c = ' + ' + '.join(['a'] * 60) + ' {Ende}')
set_text(_comment_sheet)
_commands = [c for page in pdf_export.layout(app._report_blocks(get_text(), True, False, _datetime.now()))
             for c in page if c[0] == "text" and c[5] == pdf_export.MONO]
_colored = [(c[3], c[6]) for c in _commands]
check("PDF: Kommentare blau wie im Editor (helles Erscheinungsbild), Gleichungen in Textfarbe",
      _colored[:8] == [("a = 1", "text"), ('"Kommentar"', "comment"), ("{zwei", "comment"), ("Zeilen}", "comment"),
                       ("b = 2*a ...", "text"), ("{dritter}", "comment"), ("+ 1", "text"),
                       (_colored[7][0], "text")]
      and _colored[-1] == ("{Ende}", "comment") and pdf_export.COLORS["comment"] == main.COLORS["comment"][0],
      str(_colored))
_xs = sorted({round(c[1], 1) for c in _commands})
check("PDF ohne Zeilennummern: Text beginnt am linken Rand; umbrochene Zeile mit Marke ↪",
      _xs[0] == round(pdf_export.LEFT, 1) and (pdf_export.CONTINUATION, "dim") in _colored
      and "".join(text for text, color in _colored if color == "text").replace(" ", "").endswith("+a" * 59),
      f"{_xs[:3]} {_colored[-4:]}")
written, path = export_to("kommentare.pdf", solution=False)
check("PDF mit Kommentaren geschrieben", written is True and pdf_pages(path) == 1)
app.new_file()

# ---------------------------------------------------------------------------
print("\n=== Funktionsauswahl: Nusselt, ViewFactor, Effectiveness, CorrectionFactor ===")
# ---------------------------------------------------------------------------
import sketches as _sketches
from function_browser import FunctionBrowser, details_text

check("Skizzen: Bilddateien vollständig und aus dem jetzigen Stand von sketches.py erzeugt (python3 sketches.py)",
      _sketches.images_current())
_menu = app._functions_menu(app)
check("Schaltfläche Functions neben Constants; Menü mit den vier Familien",
      app.functions_btn.cget("text") == "Functions ▾"
      and [_menu.entrycget(i, "label") for i in range(_menu.index("end") + 1)]
      == ["Nusselt Correlations...", "View Factors...", "Heat Exchangers (ε-NTU)...", "LMTD Correction Factor F..."],
      str([_menu.entrycget(i, "label") for i in range(_menu.index("end") + 1)]))
browser = open_dialog(lambda: app.show_function_browser(_ht.NUSSELT))
app.update()
check("Auswahlfenster über dem versteckten Hauptfenster: update() kehrt zurück (nicht 'transient')",
      browser.winfo_exists() and not browser.transient())
check("Auswahlfenster: 28 Nußelt-Korrelationen als Kacheln, die erste ist gewählt",
      isinstance(browser, FunctionBrowser) and len(browser.tiles) == 28 and browser.entry.key == "plate"
      and browser.title_label.cget("text") == "Flat plate in parallel flow", str(len(browser.tiles)))
check("Auswahlfenster: jede Kachel und die Einzelansicht zeigen ein Bild",
      all(tile.winfo_children()[0].cget("image") is not None for tile in browser.tiles.values())
      and browser.picture_label.cget("image") is not None)
check("Auswahlfenster dunkel: gezeichnete Farben", drawn_color_problems(False) == ([], []),
      str(drawn_color_problems(False))[:400])
app.toggle_theme()
app.update()
check("Auswahlfenster hell (offen umgeschaltet): nichts bleibt dunkel", drawn_color_problems(True) == ([], []),
      str(drawn_color_problems(True))[:400])
app.toggle_theme()
app.update()
check("Erneuter Aufruf holt das offene Fenster, kein zweites", app.show_function_browser(_ht.VIEW_FACTOR) is browser
      and len(browser.tiles) == 20 and browser.entry.family == _ht.VIEW_FACTOR)
browser.show(_ht.EFFECTIVENESS)
app.update()
_details_eps = browser.details.get("1.0", "end-1c")
# Formelzeichen stehen im Fenster wie im Skriptum: Punkt über dem C, min und max als Index (tiefgestellt über
# eine Marke des Textfelds - im Text des Felds bleibt "Ċmin")
_definitions = ("DEFINITIONS", "NTU = U·A/Ċmin, C* = Ċmin/Ċmax",
                "number of transfer units, NTU = U·A/Ċmin",
                "capacity rate ratio C* = Ċmin/Ċmax (0 ... 1)")


def subscripts(textbox):
    """Die tiefgestellten Stücke eines Textfelds in ihrer Reihenfolge."""
    inner = textbox._textbox
    ranges = inner.tag_ranges("sub")
    return [inner.get(ranges[i], ranges[i + 1]) for i in range(0, len(ranges), 2)]
check("Wechsel der Familie: 12 Wärmeübertrager; Einzelansicht mit den Bezeichnungen des Skriptums (U·A, C_dot_min, "
      "C*, Q_dot = ε·C_dot_min·(T_h,in - T_c,in)), Text für das Blatt mit C_star",
      len(browser.tiles) == 12 and browser.entry.key == "counterflow"
      and all(part in _details_eps for part in _definitions + (
          "ε = [1 - exp(-NTU·(1 - C*))] / [1 - C*·exp(-NTU·(1 - C*))]", "Q̇ = ε·Ċmin·(Th,in - Tc,in)"))
      and "k·A" not in _details_eps and "C_min" not in _details_eps and "C_dot" not in _details_eps
      and browser.insert_box.get("1.0", "end-1c") == "{Counterflow; NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max}\n"
      "eps = Effectiveness(counterflow, NTU=NTU, C=C_star)", _details_eps[:400] + browser.insert_box.get("1.0", "end-1c"))
_low = subscripts(browser.details)
_inner = browser.details._textbox
check("Einzelansicht: Punkt über C, Q und m; Indizes tiefgestellt und kleiner (min, max, h,in, c,in, p) - "
      "der Text für das Blatt behält die Namen zum Tippen (C_dot_min, C_star)",
      {"min", "max", "h,in", "c,in", "p"} <= set(_low) and _low[:3] == ["min", "min", "max"]
      and "Ċ = ṁ·cp" in _details_eps and int(_inner.tag_cget("sub", "offset")) < 0
      and abs(_tkfont.Font(font=_inner.tag_cget("sub", "font")).actual("size"))
      < abs(_tkfont.Font(font=_inner.cget("font")).actual("size"))
      and "C_dot_min" in browser.insert_box.get("1.0", "end-1c") and not subscripts(browser.insert_box),
      f"{_low[:8]} {_inner.tag_cget('sub', 'offset')} {_inner.tag_cget('sub', 'font')}")
browser.select("crossflow_cmax_mixed")
app.update()
check("Titel, Kachel und Gruppe ohne Formatierung: Index als tiefgestellte Zeichen (Ċₘₐₓ, Ċₘᵢₙ)",
      browser.title_label.cget("text") == "Cross flow, Ċₘₐₓ mixed, Ċₘᵢₙ unmixed"
      and browser.tiles["crossflow_cmax_mixed"].winfo_children()[1].cget("text") == "Cross flow, Ċₘₐₓ mixed, Ċₘᵢₙ unmixed",
      browser.title_label.cget("text"))
browser.show(_ht.CORRECTION_FACTOR)
browser.select("crossflow_2rows_cmin_outside")
app.update()
_details = browser.details.get("1.0", "end-1c")
check("Wechsel der Familie: 21 Korrekturfaktoren; Einzelansicht mit denselben Definitionen wie bei Effectiveness, "
      "Formel mit (1 - d)·b für C_dot_min außerhalb der Rohre, Konstanten, Q_dot = U·A·ΔT_log·F",
      len(browser.tiles) == 21 and browser.picture_label.cget("image") is not None
      and browser.title_label.cget("text") == "Cross flow, two tube rows, one pass, Ċₘᵢₙ outside the tubes"
      and all(part in _details for part in _definitions + (
          "F = 1 / [1 + a·C*^((1 - d)·b)·NTU^b]^c", "a = 0.158,  b = 1.53,  c = 0.705,  d = 0.617",
          "Q̇ = U·A·ΔTlog·F", "(Th,in - Tc,out) - (Th,out - Tc,in)", "VDI Heat Atlas"))
      and {"log", "h,out", "c,out"} <= set(subscripts(browser.details))
      and "k·A" not in _details and "stream 1" not in _details
      and browser.insert_box.get("1.0", "end-1c") == "{Cross flow, two tube rows, one pass, C_dot_min outside the tubes}\n"
      "{NTU = U·A/C_dot_min, C* = C_dot_min/C_dot_max}\n"
      "F = CorrectionFactor(crossflow_2rows_cmin_outside, NTU=NTU, C=C_star)",
      _details[:300] + browser.insert_box.get("1.0", "end-1c"))
browser.select("crossflow_2rows_cmin_tubes")
app.update()
check("Die zweite Anordnung derselben Stromführung (C_dot_min in den Rohren): Formel mit d·b, eigenes Bild",
      "F = 1 / [1 + a·C*^(d·b)·NTU^b]^c" in browser.details.get("1.0", "end-1c")
      and _ht.find("CorrectionFactor", "crossflow_2rows_cmin_tubes").sketch
      != _ht.find("CorrectionFactor", "crossflow_2rows_cmin_outside").sketch
      and browser.picture_label.cget("image") is not None)
check("Auswahlfenster mit den Korrekturfaktoren: gezeichnete Farben (dunkel)", drawn_color_problems(False) == ([], []),
      str(drawn_color_problems(False))[:400])
browser.show(_ht.NUSSELT)
browser.select("cylinder_cross")
_details = browser.details.get("1.0", "end-1c")
check("Einzelansicht: Formel, Bezugslänge, Gültigkeit, Argumente, Quelle",
      all(part in _details for part in ("FORMULA", "Nu = 0.3 + √(Nulam² + Nuturb²)", "CHARACTERISTIC LENGTH",
                                        "L = π/2·D", "10 < Re < 1e7", "Reynolds number", "VDI Heat Atlas"))
      and _details == details_text(browser.entry), _details[:200])
check("Text für das Blatt: Kommentar und Aufruf",
      browser.insert_box.get("1.0", "end-1c") == "{Cylinder in cross flow; L = π/2·D; 10 < Re < 1e7, 0.6 < Pr < 1000}\n"
                                                  "Nu_L = Nusselt(cylinder_cross, Re=Re_L, Pr=Pr)")
set_text("Re_L = 2e5\nPr = 0.71\n")
app.equations_text.mark_set("insert", "end")
browser.insert()
app.update()
check("Insert: in der leeren Zeile an der Schreibmarke, das Fenster schließt",
      get_text() == "Re_L = 2e5\nPr = 0.71\n{Cylinder in cross flow; L = π/2·D; 10 < Re < 1e7, 0.6 < Pr < 1000}\n"
                    "Nu_L = Nusselt(cylinder_cross, Re=Re_L, Pr=Pr)" and not browser.winfo_exists(), repr(get_text()))
app.solve()
check("Eingefügter Aufruf löst: Nu_L wie die Funktion, ohne Hinweis und Warnung",
      abs(app.last_solution["Nu_L"] - _ht.Nusselt("cylinder_cross", Re=2e5, Pr=0.71)) < 1e-9
      and app.hints_label.cget("text") == "" and app.unit_warning_label.cget("text") == "",
      f"{app.last_solution.get('Nu_L')} {app.hints_label.cget('text')}")
set_text("a = 1\nb = 2")
app.equations_text._textbox.edit_reset()
app.equations_text.mark_set("insert", "1.2")
browser = open_dialog(lambda: app.show_function_browser(_ht.EFFECTIVENESS))
browser.insert_box.delete("1.0", "end")
browser.insert_box.insert("1.0", "eps_1 = Effectiveness(counterflow, NTU=a, C=0.5)")
browser.insert()
check("Insert mitten in einer Zeile: darunter als eigene Zeile; der geänderte Text wird übernommen",
      get_text() == "a = 1\neps_1 = Effectiveness(counterflow, NTU=a, C=0.5)\nb = 2", repr(get_text()))
app.equations_text._textbox.edit_undo()
check("Insert ist ein Undo-Schritt", get_text() == "a = 1\nb = 2", repr(get_text()))
browser = open_dialog(lambda: app.show_function_browser(_ht.VIEW_FACTOR))
browser.destroy()
app.update()


def orphaned_timers():
    """Zeitgeber, deren Rückruf es nicht mehr gibt (sie riefen sonst einen später gleich benannten Rückruf auf)."""
    orphans = []
    for timer in app.tk.splitlist(app.tk.call("after", "info")):
        try:
            script = app.tk.splitlist(app.tk.call("after", "info", timer))[0]
        except _tk.TclError:
            continue
        if " " not in script and not app.tk.call("info", "commands", script):
            orphans.append(script)
    return orphans


check("Geschlossenes Auswahlfenster hinterlässt keinen Zeitgeber ohne Rückruf (Textfelder von customtkinter)",
      orphaned_timers() == [], str(orphaned_timers()))
check("Geschlossenes Fenster: der nächste Aufruf öffnet ein neues",
      app.show_function_browser(_ht.NUSSELT).winfo_exists() and app.function_browser is not browser)
app.function_browser.destroy()

# Gültigkeitsbereich verlassen: der Wert wird gerechnet, ein Hinweis nennt Größe und Bereich
solve("Re_L = 5e7\nPr = 0.71\nNu_L = Nusselt(plate, Re=Re_L, Pr=Pr)")
check("Re über dem Gültigkeitsbereich: Lösung und Hinweis mit Größe, Wert und Bereich",
      "SOLUTION FOUND" in app.result_status_label.cget("text") and app.hints_label.cget("text") == "ⓘ HINWEISE (1)"
      and "Nusselt(plate) außerhalb des Gültigkeitsbereichs" in app.last_analysis.hints[0]
      and "Re = 5e+07, gültig: 10 ... 1e+07" in app.last_analysis.hints[0]
      and "'Nu_L = Nusselt(plate, Re=Re_L, Pr=Pr)'" in app.last_analysis.hints[0], str(app.last_analysis.hints))
solve("Re_L = [1e5 5e7 8e7]\nPr = 0.71\nNu_L = Nusselt(plate, Re=Re_L, Pr=Pr)")
check("Parameterstudie: Hinweis nennt die Zahl der Punkte und den ersten",
      len(app.last_analysis.hints) == 1 and "an 2 von 3 Punkten der Parameterstudie (zuerst Punkt 2)"
      in app.last_analysis.hints[0], str(app.last_analysis.hints))
solve("Nu_e = Nusselt(plate, Re=5e7, Pr=0.71)\nNu_m = Nusselt(mixed_aiding, Nu_forced=Nu_e, Nu_free=Nusselt(free_vertical_plate, Ra=1e15, Pr=0.71))")
check("Verschachtelter Aufruf: der innere wird mitgeprüft, jeder Hinweis einmal",
      len(app.last_analysis.hints) == 2 and "free_vertical_plate" in app.last_analysis.hints[1]
      and "Ra = 1e+15" in app.last_analysis.hints[1], str(app.last_analysis.hints))
solve("F = CorrectionFactor(crossflow_npass, NTU=1.5, C=0.8, n=3)\nF_2 = CorrectionFactor(plate_2_1, NTU=1.5, C=0.8)")
check("Korrekturfaktor: weniger als vier Durchgänge -> Hinweis mit Bereich; Platten mit C_dot_min in zwei Durchgängen",
      "SOLUTION FOUND" in app.result_status_label.cget("text") and len(app.last_analysis.hints) == 1
      and "CorrectionFactor(crossflow_npass) außerhalb des Gültigkeitsbereichs" in app.last_analysis.hints[0]
      and "n = 3, gültig: ab 4" in app.last_analysis.hints[0]
      and abs(app.last_solution["F_2"] - (1 + 0.272 * 0.8 ** (0.678 * 1.86) * 1.5 ** 1.86) ** -0.529) < 1e-12
      and shown("F")[1] == "-", str(app.last_analysis.hints))
solve("C_star = 1.6\nF = CorrectionFactor(plate_1_2, NTU=1.5, C=C_star)")
check("Korrekturfaktor mit C über 1: Meldung wie bei Effectiveness (C* = C_dot_min/C_dot_max liegt zwischen 0 und 1)",
      "SOLUTION FOUND" not in app.result_status_label.cget("text")
      and "C_dot_min/C_dot_max liegt zwischen 0 und 1" in app._full_message, app._full_message[:300])
solve("d = 20 mm\nL = 3 m\nNu_d = Nusselt(pipe, Re=5e4, Pr=6.1, d=d, L=L)\nphi_12 = ViewFactor(plates_parallel, B=d, H=L)")
check("Im Gültigkeitsbereich und mit Einheiten: kein Hinweis, keine Warnung; Ergebnisse dimensionslos",
      app.hints_label.cget("text") == "" and app.unit_warning_label.cget("text") == ""
      and shown("Nu_d")[1] == "-" and shown("phi_12")[1] == "-",
      f"{app.hints_label.cget('text')} {app.unit_warning_label.cget('text')} {shown('Nu_d')}")
solve("m = 2 kg\nB = 2 m\nphi_12 = ViewFactor(plates_parallel, B=B, H=m)")
check("Masse als Länge übergeben: Einheitenwarnung", "UNIT WARNINGS" in app.unit_warning_label.cget("text"),
      app.unit_warning_label.cget("text"))
solve("x = 1\nNu = Nusselt(platte, Re=2e5, Pr=0.71)")
check("Unbekannte Anordnung: Meldung mit Zeile und Vorschlag",
      "Zeile 2" in app._full_message and "meinten Sie plate" in app._full_message, app._full_message[:200])
from function_browser import cancel_timers as _cancel_timers
_help = app.show_function_help()
app.update()
_help_box = next(w for w in all_children(_help) if isinstance(w, ctk.CTkTextbox))
_help_text = _help_box.get("1.0", "end-1c")
check("Hilfe-Fenster: Wärmeübertrager mit gesetzten Formelzeichen (Ċmin, Q̇, ΔTlog, Index tiefgestellt), Titel der "
      "Anordnungen ebenso; Beispiele und Schlüsselwörter bleiben wörtlich; der Text selbst (FUNCTION_HELP_TEXT) in "
      "der Schreibweise des Blatts",
      all(part in _help_text for part in ("C* = Ċmin/Ċmax", "NTU = U·A/Ċmin", "Q̇ = ε·Ċmin·(Th,in - Tc,in)",
                                          "Q̇ = U·A·ΔTlog·F", "Cross flow, Ċmax mixed, Ċmin", "C_dot_min,",
                                          "plate_unheated_start(Re, Pr, L_0, L)", "Nu_L = Nusselt(plate, Re=2e5, Pr=0.71)"))
      and {"min", "max", "h,in", "c,out", "log", "p"} <= set(subscripts(_help_box))
      and len(_help_text.splitlines()) == len(FUNCTION_HELP_TEXT.splitlines())
      and "C* = C_dot_min/C_dot_max" in FUNCTION_HELP_TEXT and "Ċ" not in FUNCTION_HELP_TEXT,
      str(sorted(set(subscripts(_help_box)))))
_cancel_timers(_help)
_help.destroy()
app.update()
check("Hilfe: Abschnitt HEAT TRANSFER FUNCTIONS mit jeder Anordnung",
      "HEAT TRANSFER FUNCTIONS:" in FUNCTION_HELP_TEXT
      and all(f"  {_ht.signature(entry)}" in FUNCTION_HELP_TEXT.replace("\n      ", " ") or
              _ht.signature(entry) in FUNCTION_HELP_TEXT for entry in _ht.CATALOG.values()))

# ---------------------------------------------------------------------------
print("\n=== Reiter Arrays: Größen mit Index als Tabelle ===")
# ---------------------------------------------------------------------------
import array_table as _array_table


def _tab_names():
    """Karteireiter in der angezeigten Reihenfolge."""
    return list(app.tab_view._segmented_button.cget("values"))


_NET = ("FUNCTION dp_branch(C, V) = C*V^2*sign(V)\nC_pipe[1..3] = [25 312.5 39.06] Pa/(m^3/h)^2\n"
        "C_fit[1..3] = 5 Pa/(m^3/h)^2\nV_dot[1..3] = [1 0.5 -0.5] m^3/h\nFOR i = 1:3\n"
        "    C[i] = C_pipe[i] + C_fit[i]\n    dp[i] = dp_branch(C[i], V_dot[i])\nEND\ndp_tot = dp[1] + dp[2] + dp[3]")
solve("x = 1\ny = 2*x")
check("Blatt ohne Größen mit Index: kein Reiter Arrays, kein Verweis",
      app.arrays_tab is None and _tab_names() == ["Results", "Residuals"] and not app.arrays_hint.winfo_manager())
solve(_NET)
_table = app.array_table
check("Blatt mit Feldern: Reiter Arrays zwischen Results und Residuals, Verweis in der Ergebnisliste",
      _tab_names() == ["Results", "Arrays", "Residuals"] and _table is not None
      and app.arrays_hint.cget("text") == "▸ 5 indexed quantities (15 values): tab Arrays"
      and bool(app.arrays_hint.winfo_manager()), f"{_tab_names()} {app.arrays_hint.cget('text')}")
check("Ergebnisliste: nur die Einzelgrößen", shown_rows() == ["dp_tot"], str(shown_rows()))
check("Tabelle: Spalten = Größen (alphabetisch), Zeilen = Index",
      [column.name for column in _table.columns] == ["C", "C_fit", "C_pipe", "dp", "V_dot"] and _table.indices == [1, 2, 3])
check("Tabelle: Werte wie in der Ergebnisliste, Einheit im Spaltenkopf",
      [_table.cell("C_pipe", k) for k in (1, 2, 3)] == ["25", "312.5", "39.06"] and _table.column("C_pipe").unit == "Pa/(m^3/h)^2"
      and _table.cell("dp", 2) == "0.00079375" and _table.column("dp").unit == "bar"
      and _table.cell("V_dot", 3) == "-0.5" and _table.column("V_dot").unit == "m^3/h",
      str({column.name: (column.unit, column.cells) for column in _table.columns}))
check("Tabelle gezeichnet: Kopf mit Namen und Einheiten (▾ = wählbar), Indexspalte, 15 Zellen",
      _table.drawn_texts("corner") == ["#"] and _table.drawn_texts("index") == ["1", "2", "3"]
      and len(_table.drawn_texts("body")) == 15 and "dp" in _table.drawn_texts("header")
      and "bar" + _array_table.CHOICE_MARK in _table.drawn_texts("header"), str(_table.drawn_texts("header")))
app.set_array_unit("dp", "Pa")
check("Andere Einheit für eine Spalte: alle Elemente umgerechnet, die übrigen Spalten bleiben",
      [_table.cell("dp", k) for k in (1, 2, 3)] == ["30", "79.375", "-11.015"] and _table.column("dp").unit == "Pa"
      and _table.cell("C_pipe", 2) == "312.5" and "Pa" + _array_table.CHOICE_MARK in _table.drawn_texts("header"),
      str([_table.cell("dp", k) for k in (1, 2, 3)]))
_left, _right = _table._spans[[column.name for column in _table.columns].index("dp")]
check("Klick auf einen Spaltenkopf trifft die Spalte; ihre Auswahl enthält Pa und bar",
      _table.column_at((_left + _right) / 2).name == "dp" and {"Pa", "bar"} <= set(_table.column("dp").choices)
      and _table.column_at(10 ** 6) is None)
_colors = lambda light: [str(canvas.cget("background")).lower() for canvas in (_table.corner, _table.header, _table.index, _table.body)]
_dark = _colors(False)
check("Tabelle dunkel: Flächen in den Farben des Erscheinungsbilds",
      _dark == [main.COLORS["bg_frame"][1]] * 3 + [main.COLORS["bg_input"][1]]
      and {_table.body.itemcget(item, "fill").lower() for item in _table.body.find_all() if _table.body.type(item) == "text"}
      == {main.COLORS["value"][1]}, str(_dark))
app.toggle_theme(light=True)
check("Tabelle hell (offen umgeschaltet): Flächen und Schrift umgefärbt",
      _colors(True) == [main.COLORS["bg_frame"][0]] * 3 + [main.COLORS["bg_input"][0]]
      and {_table.body.itemcget(item, "fill").lower() for item in _table.body.find_all() if _table.body.type(item) == "text"}
      == {main.COLORS["value"][0]}, str(_colors(True)))
app.toggle_theme(light=False)
check("PDF: Größen mit Index als Tabelle mit Einheiten (gewählte Einheit Pa), nicht in der Liste der Einzelwerte",
      "Arrays (5)" in report_lines() and "Results (1)" in report_lines()
      and any(line.split() == ["#", "C", "C_fit", "C_pipe", "dp", "V_dot"] for line in report_lines())
      and any(line.split() == ["2", "317.5", "5", "312.5", "79.375", "0.5"] for line in report_lines()),
      str([line for line in report_lines() if "317.5" in line or line.startswith(("#", "Arrays"))]))
app.temp_display_unit.set("K")
app.update()
check("Wechsel einer Anzeige-Einstellung baut auch ein Blatt nur aus Feldern neu auf (Tabelle bleibt)",
      app.array_table is not None and app.array_table.cell("C_pipe", 2) == "312.5")
app.temp_display_unit.set("degC")
app.update()
solve("x[1..3] = [1 2 3] m\ny[2] = 5 kg\nz[1] = 1 m\nz[2] = 2 kg\ns = x[1] + x[3]")
_table = app.array_table
check("Fehlendes Element: leere Zelle; verschiedene Einheiten in einer Größe: Einheit in der Zelle, Kopf ohne",
      _table.cell("y", 1) == "" and _table.cell("y", 2) == "5" and _table.column("y").unit == "kg"
      and _table.column("z").unit == "" and [_table.cell("z", k) for k in (1, 2)] == ["1 m", "2 kg"]
      and _table.column("z").choices == [] and _table.indices == [1, 2, 3],
      str({column.name: (column.unit, column.cells) for column in _table.columns}))
solve("p = 1:3\nFOR i = 1:2\n y[i] = i*p\nEND")
check("Parameterstudie: jede Zelle zeigt die Reihe wie die Ergebnisliste (erster → letzter Wert)",
      app.array_table.cell("y", 2) == "[3× 2→6]" and shown_rows() == ["p"], app.array_table.cell("y", 2))
solve("FOR i = 1:60\n x[i] = i\n y[i] = 2*i\nEND")
_table = app.array_table
_table._yview("moveto", 1.0)
app.update()
check("Viele Zeilen: Rollbereich aus der Zeilenzahl, Indexspalte rollt mit den Zellen",
      len(_table.indices) == 60 and float(_table.body.cget("scrollregion").split()[3]) == 60 * _table._row_height
      and abs(_table.index.yview()[0] - _table.body.yview()[0]) < 1e-9, f"{_table.index.yview()} {_table.body.yview()}")
solve("x = 1\ny = 2*x")
check("Danach ein Blatt ohne Felder: Reiter und Verweis verschwinden wieder",
      app.arrays_tab is None and app.array_table is None and _tab_names() == ["Results", "Residuals"]
      and not app.arrays_hint.winfo_manager())
solve(_NET)
app.tab_view.set("Arrays")
app.clear_all()
check("Clear bei offenem Reiter Arrays: zurück zu Results, Reiter entfernt",
      app.arrays_tab is None and app.tab_view.get() == "Results")

# ---------------------------------------------------------------------------
print("\n=== Namen in einer schmalen Ergebnisspalte ===")
# ---------------------------------------------------------------------------
_width = lambda text: 7 * len(text)                    # Festbreite genügt für die Regel
check("Passender Name bleibt, wie er ist; ein kurzer wird durch das Kürzen nicht länger",
      main.fitted_name("C_pipe[1]", 100, _width) == "C_pipe[1]" and main.fitted_name("ab", 5, _width) == "ab"
      and main.fitted_name("x[1]", 5, _width) == "x[1]")
check("Zu langer Name mit Index: in der Mitte gekürzt, der Index bleibt (dreimal verschieden)",
      [main.fitted_name(f"C_pipe[{k}]", 50, _width) for k in (1, 2, 12)] == ["C_p…[1]", "C_p…[2]", "C_…[12]"],
      str([main.fitted_name(f"C_pipe[{k}]", 50, _width) for k in (1, 2, 12)]))
check("Zu langer Name ohne Index: das Ende bleibt (T_pr_xp und T_pr_xm unterscheidbar)",
      main.fitted_name("DELTAT_pr_h", 56, _width) == "DELT…r_h" and main.fitted_name("DELTAT_pr_v", 56, _width) == "DELT…r_v"
      and all(_width(main.fitted_name("DELTAT_pr_h", w, _width)) <= max(w, 28) for w in range(20, 90, 7)))
solve("C[1..2] = [5 25] Pa/(m^3/h)^2\nV = 2 m^3/h\ndp = C[2]*V^2")
_widths = {int(label.cget("width")) for label in app.value_labels.values()}
check("Wertespalte so breit wie der längste Wert braucht, für alle Zeilen gleich (früher fest 120)",
      len(_widths) == 1 and 60 <= min(_widths) < 120, str(_widths))
solve("P = 123456789.123 W\nx = 2*P")
app.unit_dropdowns["x"].set("W")
app._on_unit_changed("x", "W")
_wide = {int(label.cget("width")) for label in app.value_labels.values()}
check("Längerer Wert nach anderer Einheit: die Spalte wächst mit (der Wert wird nie beschnitten)",
      len(_wide) == 1 and min(_wide) > min(_widths) and shown("x")[1] == "W"
      and abs(shown("x")[0] - 246913578.246) < 1e-6 * 246913578.246, f"{_wide} {shown('x')}")
check("Ergebniszeile merkt sich den vollen Namen (verstecktes Fenster: nichts gekürzt)",
      all(getattr(row.winfo_children()[0], "full_name", None) == row.winfo_children()[0].cget("text")
          for row in app.var_rows_container.winfo_children()) or not app.var_rows_container.winfo_children())

# ---------------------------------------------------------------------------
print("\n=== Kommentare im Editor in Blau ===")
# ---------------------------------------------------------------------------
import time as _time_module
app.new_file()
set_text('a = 1 "eins"\n{zwei\nZeilen} b = 2\nc = 3 {Rohr 1/2" }\nd = 4 {offen')
app.refresh_comment_colors()
check("Editor: beide Kommentararten und mehrzeilige Kommentare gefärbt; ein offener Kommentar bleibt Text",
      app.comment_ranges() == [("1.6", "1.12"), ("2.0", "2.5"), ("3.0", "3.7"), ("4.6", "4.18")], str(app.comment_ranges()))
_box = app.equations_text._textbox
check("Editor: Kommentare im Blau des Erscheinungsbilds (dunkel), Text in Textfarbe",
      str(_box.tag_cget(main.COMMENT_TAG, "foreground")) == main.theme_color("comment") == main.COLORS["comment"][1]
      and main.COLORS["comment"][1] != main.COLORS["text"][1], str(_box.tag_cget(main.COMMENT_TAG, "foreground")))
app.toggle_theme(light=True)
check("Editor: nach dem Umschalten das Blau des hellen Erscheinungsbilds",
      str(_box.tag_cget(main.COMMENT_TAG, "foreground")) == main.COLORS["comment"][0]
      and len(app.comment_ranges()) == 4)
app.toggle_theme(light=False)
set_text('x = 1 {neu}\ny = 2*x')
_end = _time_module.time() + 0.5
while _time_module.time() < _end:                # die Überwachung vergleicht zehnmal je Sekunde
    app.update()
    _time_module.sleep(0.02)
check("Editor: geänderter Text wird von selbst neu gefärbt", app.comment_ranges() == [("1.6", "1.11")],
      str(app.comment_ranges()))
_box.insert("2.0", "{")                           # Kommentar beim Tippen geöffnet, dann geschlossen
app.refresh_comment_colors()
_open = app.comment_ranges()
_box.insert("2.end", "}")
app.refresh_comment_colors()
check("Editor: erst mit der schließenden Klammer wird die Zeile zum Kommentar",
      _open == [("1.6", "1.11")] and app.comment_ranges() == [("1.6", "1.11"), ("2.0", "2.9")], f"{_open} {app.comment_ranges()}")
set_text("p = 1 bar\ny = 2*p")
app.refresh_comment_colors()
check("Editor: Blatt ohne Kommentare - nichts gefärbt", app.comment_ranges() == [])
app.new_file()

# ---------------------------------------------------------------------------
print("\n=== Settings > Solver: Genauigkeit und Zeitlimits (Issue #2) ===")
# ---------------------------------------------------------------------------
import optimizer as _optimizer_module
main.reset_solver_settings()
check("Vorgaben: relatives Residuum 1e-8, 60 s je Lösungslauf, 120 s je Optimierung; kein Vermerk",
      (main.solver_setting("tolerance"), main.solver_setting("time_limit"), main.solver_setting("optimize_time_limit"))
      == (1e-8, 60.0, 120.0) and main.solver_settings_text() == "")
check("Gültige Eingaben werden übernommen (Text mit Leerzeichen, Großschreibung)",
      main.set_solver_setting("tolerance", " 1E-6 ") == "" and _solver_module.RESIDUAL_TOLERANCE == 1e-6
      and main.set_solver_setting("time_limit", "300") == "" and _solver_module.SOLVE_TIME_LIMIT == 300.0
      and main.set_solver_setting("optimize_time_limit", 240) == "" and _optimizer_module.OPTIMIZE_TIME_LIMIT == 240.0)
_rejected = [(key, text) for key, text in (("tolerance", "abc"), ("tolerance", ""), ("tolerance", "0"), ("tolerance", "1e-3"),
                                           ("tolerance", "nan"), ("tolerance", "1,5e-8"), ("tolerance", "-1e-8"),
                                           ("time_limit", "0.5"), ("time_limit", "5000"), ("optimize_time_limit", "inf"))
             if not main.set_solver_setting(key, text)]
check("Unzulässige Eingaben: Meldung, der bisherige Wert bleibt", not _rejected
      and (_solver_module.RESIDUAL_TOLERANCE, _solver_module.SOLVE_TIME_LIMIT, _optimizer_module.OPTIMIZE_TIME_LIMIT)
      == (1e-6, 300.0, 240.0) and "allowed range 1e-12 ... 1e-05" in main.set_solver_setting("tolerance", "1")
      and "is not a number" in main.set_solver_setting("time_limit", "sechzig"), str(_rejected))
check("Vermerk nennt die geänderten Einstellungen mit der Vorgabe",
      main.solver_settings_text() == "Solver settings: relative residual 1e-06 (default 1e-08), time limit per solve "
      "300 s (default 60 s), time limit per optimization 240 s (default 120 s)", main.solver_settings_text())
solve("x^2 + y^2 = 25\nx*y = 12")
check("PDF: geänderte Einstellungen des Lösers stehen bei der Lösung",
      any(line.startswith("Solver settings: relative residual 1e-06") for line in report_lines()),
      str(report_lines()[:8]))
main.reset_solver_settings()
check("Zurücksetzen: Vorgaben; das PDF der alten Lösung nennt weiter, womit gelöst wurde",
      (_solver_module.RESIDUAL_TOLERANCE, _solver_module.SOLVE_TIME_LIMIT, _optimizer_module.OPTIMIZE_TIME_LIMIT)
      == (1e-8, 60.0, 120.0) and any(line.startswith("Solver settings:") for line in report_lines()))
solve("x^2 + y^2 = 25\nx*y = 12")
check("Mit den Vorgaben gelöst: kein Vermerk im PDF", not any(line.startswith("Solver settings:") for line in report_lines()))
_settings = open_dialog(app.show_settings)
app.update()
_fields = getattr(_settings, "solver_entries", {})
check("Settings-Dialog: Felder des Lösers mit den aktuellen Werten, Anzeige-Einstellungen daneben",
      {key: entry.get() for key, entry in _fields.items()}
      == {"tolerance": "1e-08", "time_limit": "60", "optimize_time_limit": "120"}
      and len([w for w in all_children(_settings) if isinstance(w, ctk.CTkRadioButton)]) == 8,
      str({key: entry.get() for key, entry in _fields.items()}))
for _key, _text in (("tolerance", "1e-10"), ("time_limit", "sechzig"), ("optimize_time_limit", "200")):
    _fields[_key].delete(0, "end")
    _fields[_key].insert(0, _text)
dialog_button(_settings, "Close").invoke()
app.update()
check("Close übernimmt gültige Eingaben, die unzulässige nicht",
      (_solver_module.RESIDUAL_TOLERANCE, _solver_module.SOLVE_TIME_LIMIT, _optimizer_module.OPTIMIZE_TIME_LIMIT)
      == (1e-10, 60.0, 200.0) and not _settings.winfo_exists())
_settings = open_dialog(app.show_settings)
app.update()
check("Dialog zeigt beim Öffnen die geltenden Werte", _settings.solver_entries["tolerance"].get() == "1e-10"
      and _settings.solver_entries["optimize_time_limit"].get() == "200")
dialog_button(_settings, "Defaults").invoke()
app.update()
check("Defaults setzt Werte und Felder zurück",
      (_solver_module.RESIDUAL_TOLERANCE, _optimizer_module.OPTIMIZE_TIME_LIMIT) == (1e-8, 120.0)
      and _settings.solver_entries["tolerance"].get() == "1e-08")
dialog_button(_settings, "Close").invoke()
app.update()
main.reset_solver_settings()

# ---------------------------------------------------------------------------
print("\n=== Rückfrage bei ungespeicherten Gleichungen (Examples, New, Open, Schließen) ===")
# ---------------------------------------------------------------------------
_unsaved_answer[0] = False
app.new_file()
app.current_file = None
UNSAVED.clear()
app._insert_example()
check("Leeres Blatt: Examples ohne Rückfrage", not UNSAVED and "Example 1" in get_text())
app._insert_example()
app.new_file()
check("Unverändertes Beispiel: Examples und New ohne Rückfrage", not UNSAVED and get_text() == "")
app.equations_text.insert("1.0", "x = 1\ny = 2*x")
_unsaved_answer[0] = None                               # Abbrechen
app._insert_example()
check("Geänderte Gleichungen: Examples fragt; Abbrechen lässt das Blatt stehen",
      len(UNSAVED) == 1 and get_text() == "x = 1\ny = 2*x" and UNSAVED[0][1].startswith("Inserting the example"),
      str(UNSAVED))
_open_calls.clear()
_next_open_path[0] = path_b
app.new_file()
app.open_file()
check("New und Open fragen ebenso; Abbrechen: Blatt bleibt, kein Dateidialog",
      len(UNSAVED) == 3 and get_text() == "x = 1\ny = 2*x" and not _open_calls, f"{len(UNSAVED)} {_open_calls}")
app._on_close()
check("Schließen fragt; Abbrechen: das Fenster bleibt",
      len(UNSAVED) == 4 and "before closing" in UNSAVED[-1][1] and app.winfo_exists() and get_text() == "x = 1\ny = 2*x")
_path_u = os.path.join(TMP, "ungespeichert.hes")
_next_save_path[0] = _path_u
_unsaved_answer[0] = True                               # Ja: speichern
app._insert_example()
with open(_path_u, encoding="utf-8") as f:
    check("Ja: das Blatt wird gespeichert, dann ersetzt", f.read() == "x = 1\ny = 2*x" and "Example 1" in get_text())
check("Das Beispiel ist ein Blatt ohne Dateinamen (Save überschreibt die Datei davor nicht)",
      app.current_file is None and app.file_label.cget("text") == "Unsaved")
set_text("z = 3")
_next_save_path[0] = ""                                 # Ja, aber im Dateidialog abgebrochen
UNSAVED.clear()
app.new_file()
check("Ja, aber nicht gespeichert (Dateidialog abgebrochen): das Blatt bleibt", len(UNSAVED) == 1 and get_text() == "z = 3")
_unsaved_answer[0] = False                              # Nein: verwerfen
app.new_file()
check("Nein: das Blatt wird verworfen", len(UNSAVED) == 2 and get_text() == "")
set_text("q = 4")
_path_s = os.path.join(TMP, "gespeichert.hes")
_next_save_path[0] = _path_s
app.save_file()
UNSAVED.clear()
_unsaved_answer[0] = None
app._insert_example()
_next_save_path[0] = ""
app.save_file()
with open(_path_s, encoding="utf-8") as f:
    check("Gespeichertes Blatt: keine Rückfrage; Save nach Examples lässt die Datei unberührt",
          not UNSAVED and "Example 1" in get_text() and f.read() == "q = 4")
_next_open_path[0] = _path_s
app.open_file()
app.new_file()
check("Geöffnete, unveränderte Datei: keine Rückfrage", not UNSAVED and get_text() == "")
_unsaved_answer[0] = False

# ---------------------------------------------------------------------------
app.destroy()
faulthandler.cancel_dump_traceback_later()

print()
print(f"{len(PASSED)}/{len(PASSED) + len(FAILED)} Tests bestanden")
if FAILED:
    print("FEHLGESCHLAGEN:", *FAILED, sep="\n  - ")
    sys.exit(1)
print("ALLE TESTS OK")
