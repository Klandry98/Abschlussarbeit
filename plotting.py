"""
plotting.py - Gemeinsame Hilfsfunktionen für Grafiken.

Zweck:
    Alle Grafiken sollen gleich aussehen und gleich gespeichert werden:
    als PDF (für die Arbeit) und als PNG mit 300 dpi, mit deutschen
    Anzeigenamen statt interner Methodennamen.

Wie passt die Datei ins Projekt?
    Wird nicht direkt gestartet. 02, 03, 04 und 05 benutzen save_figure()
    und display_name().
"""
import matplotlib
# "Agg" = Abbildungen nur als Datei speichern, kein Fenster öffnen.
# Muss vor dem Import von pyplot stehen.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config


def display_name(method):
    """
    Anzeigename einer Methode, z. B. "SW_acc" -> "Schwellenwert (Acc)".

    Parameter:
        method: interner Name.

    Rückgabe:
        Name aus config.METHOD_DISPLAY_NAMES oder der interne Name, falls dort nicht eingetragen.
    """
    return config.METHOD_DISPLAY_NAMES.get(method, method)


def save_figure(fig, name):
    """
    Speichert eine Grafik als results/<name>.pdf und results/<name>.png und schließt sie.

    bbox_inches="tight" vergrößert den Rand automatisch, damit lange
    Beschriftungen nicht abgeschnitten werden.

    Parameter:
        fig:  matplotlib-Figure.
        name: Dateiname ohne Endung.
    """
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(config.RESULTS_DIR / f"{name}.{extension}", dpi=config.FIGURE_DPI,
                    bbox_inches="tight")
    plt.close(fig)
