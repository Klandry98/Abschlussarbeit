"""
config.py - Zentrale Einstellungen für alle Skripte.

Zweck:
    Hier stehen alle Zahlen und Pfade, die das Projekt braucht (Abtastrate,
    Filter, Fensterlänge, Schwellen, Random-Forest-Parameter ...).

Wie passt die Datei ins Projekt?
    Jede andere Datei schreibt am Anfang "import config" und liest dann z. B.
    config.FS. So muss man eine Einstellung nur an EINER Stelle ändern, und
    alle Skripte benutzen automatisch den neuen Wert.

WICHTIG: Trage unten bei SISFALL_DIR den Pfad zu deinem entpackten
SisFall-Ordner ein (der Ordner, in dem SA01 ... SA23 und SE01 ... SE15 liegen).
Alternativ kannst du die Umgebungsvariable SISFALL_DIR setzen.

Python-Hinweis "import":
    "import os" lädt ein fertiges Modul (eine Sammlung von Funktionen) aus der
    Python-Standardbibliothek. "from pathlib import Path" holt nur das eine
    Werkzeug "Path" aus dem Modul "pathlib", damit man kürzer "Path" statt
    "pathlib.Path" schreiben kann.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Pfade
# ---------------------------------------------------------------------------
# __file__ ist der Pfad dieser Datei. .resolve() macht daraus einen vollständigen
# Pfad, .parent ist der Ordner, in dem die Datei liegt = der Projektordner.
# So funktionieren die Pfade egal, von wo aus man das Skript startet.
PROJECT_DIR = Path(__file__).resolve().parent

# Standard: Ordner SisFall_dataset direkt im Projektordner.
# os.environ.get("SISFALL_DIR", ...) liest die Umgebungsvariable SISFALL_DIR;
# gibt es sie nicht, wird der zweite Wert (der Standardpfad) genommen.
# Beispiel Windows: Path(r"C:\Users\Andy\Bachelorarbeit\SisFall_dataset")
SISFALL_DIR = Path(os.environ.get("SISFALL_DIR", PROJECT_DIR / "SisFall_dataset"))

# Der Operator "/" verbindet bei Path-Objekten Ordner und Dateinamen.
CACHE_DIR = PROJECT_DIR / "cache"        # aufbereitete Daten (wird automatisch erzeugt)
RESULTS_DIR = PROJECT_DIR / "results"    # Tabellen und Abbildungen für die Arbeit
MODELS_DIR = PROJECT_DIR / "models"      # trainierte Random-Forest-Modelle für den Export

# ---------------------------------------------------------------------------
# Signalverarbeitung
# ---------------------------------------------------------------------------
FS_RAW = 200        # Hz, Abtastrate von SisFall (200 Messwerte pro Sekunde)
FS = 50             # Hz, Zielrate (realistisch für den Cortex-M4 / Nano 33 BLE Sense)
LOWPASS_HZ = 5.0    # Grenzfrequenz Tiefpass (Butterworth, kausal)
FILTER_ORDER = 4    # Ordnung des Filters: höher = steilere Kante, aber mehr Rechenaufwand

WINDOW_S = 2.0      # Fensterlänge in Sekunden
STEP_S = 0.5        # Schrittweite des Schiebefensters in Sekunden

# ---------------------------------------------------------------------------
# Schwellenwert-Baseline (Suchraster, Auswahl per LOSO auf den Trainingsprobanden)
# ---------------------------------------------------------------------------
# Python-Hinweis "List-Comprehension":
#     [AUSDRUCK for i in range(49)] baut eine Liste, indem der Ausdruck für
#     i = 0, 1, 2, ..., 48 ausgerechnet wird. Kurzform für eine for-Schleife,
#     die Werte an eine Liste anhängt.
# round(..., 2) rundet auf 2 Nachkommastellen, damit z. B. 1.3 nicht als
# 1.3000000000000003 gespeichert wird (Rundungsfehler von Kommazahlen).
ACC_THRESHOLDS_G = [round(1.2 + 0.1 * i, 2) for i in range(49)]   # 1.2 g ... 6.0 g
GYRO_THRESHOLDS_DPS = [20 * i for i in range(26)]                  # 0 ... 500 deg/s (0 = Gyro aus)

# Auswahlkriterium für den Schwellenwert: "balanced_accuracy" oder "f1"
THRESHOLD_CRITERION = "balanced_accuracy"

# Mehrstufige Schwelle SWD (02_schwellenwert.py). Alle Zeiten relativ zum Aufprall t.
#   Stufe 0 (optional): freier Fall, min |a| in [t-1 s, t] < T_ff
#   Stufe 1:            Aufprall, |a|(t) >= T_a (Variante Gyro: max |w| in t ± 1 s >= T_w)
#   Stufe 2:            Lage, Winkel zwischen mittlerem a-Vektor vor dem Aufprall
#                       und in [t+1 s, t+3 s] >= T_tilt
# Jede Stufe hat im Raster einen Wert, der sie ausschaltet (None bzw. 0). Steht er vorne,
# wird die Stufe bei Gleichstand auf den Trainingsdaten weggelassen.
SWD_ACC_THRESHOLDS_G = ACC_THRESHOLDS_G
SWD_GYRO_THRESHOLDS_DPS = [40 * i for i in range(13)]       # 0 ... 480 deg/s (0 = Gyro aus)
SWD_TILT_THRESHOLDS_DEG = [10 * i for i in range(10)]       # 0 ... 90 Grad (0 = Stufe 2 aus)
SWD_FREEFALL_THRESHOLDS_G = [None, 0.4, 0.5, 0.6, 0.7, 0.8]  # None = Stufe 0 aus
SWD_PRE_WINDOW_S = (-2.0, -1.0)     # Lage vorher: Mittelwert über [t-2 s, t-1 s]
SWD_POST_WINDOW_S = (1.0, 3.0)      # Lage nachher: Mittelwert über [t+1 s, t+3 s]
SWD_FREEFALL_WINDOW_S = (-1.0, 0.0)
SWD_GYRO_HALF_WINDOW_S = 1.0

# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------
# dict(name=wert, ...) erzeugt ein Wörterbuch (Schlüssel -> Wert).
# Später wird es mit **RF_PARAMS an den RandomForestClassifier übergeben:
# Die zwei Sterne "packen" das Wörterbuch aus, als hätte man
# RandomForestClassifier(n_estimators=50, max_depth=10, ...) geschrieben.
RF_PARAMS = dict(
    n_estimators=50,          # Anzahl Bäume; klein halten, muss später auf den Mikrocontroller
    max_depth=10,             # maximale Tiefe eines Baums (begrenzt Speicherbedarf)
    min_samples_leaf=2,       # jedes Blatt braucht mind. 2 Beispiele (gegen Auswendiglernen)
    class_weight="balanced",  # seltenere Klasse stärker gewichten
    n_jobs=-1,                # alle CPU-Kerne zum Trainieren benutzen
)
ADL_WINDOWS_PER_RECORDING = 10   # zufällige ADL-Fenster pro Aufnahme im Training
GATE_FALL_PERCENTILE = 1.0       # Hybrid: Vorfilter-Schwelle = 1. Perzentil der Sturz-Peaks (Training)
# Variation des Vorfilters (nur zusätzliche Auswertung, Hauptwert bleibt GATE_FALL_PERCENTILE)
GATE_PERCENTILE_VARIANTS = [0.0, 0.5, 1.0, 2.0, 5.0]

# Fester Startwert für den Zufallsgenerator: Jeder Lauf liefert dieselben
# Ergebnisse (wichtig, damit die Zahlen in der Arbeit reproduzierbar sind).
RANDOM_STATE = 42
# Robustheit: RF und Hybrid werden zusätzlich mit diesen Seeds wiederholt.
# Die Haupttabellen benutzen immer RANDOM_STATE.
ROBUSTNESS_SEEDS = [42, 43, 44, 45, 46]

# ---------------------------------------------------------------------------
# Statistik
# ---------------------------------------------------------------------------
ALPHA = 0.05   # Signifikanzniveau für alle Tests (nach Holm-Korrektur)
# Bootstrap über Probanden (04_vergleich.py): Anzahl Wiederholungen für die 95-%-Intervalle
# der Unterschiede zwischen zwei Methoden.
BOOTSTRAP_N = 10000

# ---------------------------------------------------------------------------
# Ereignisebene (07_ereignisse.py)
# ---------------------------------------------------------------------------
# Sperrzeit nach einem Alarm: Weitere Alarmfenster innerhalb dieser Zeit gehören zum
# selben Alarmereignis (das Gerät würde nicht zweimal hintereinander alarmieren).
ALARM_SPERRZEIT_S = 10.0

# ---------------------------------------------------------------------------
# Grafiken
# ---------------------------------------------------------------------------
FIGURE_DPI = 300   # Auflösung der PNG-Dateien; zusätzlich wird immer ein PDF gespeichert

# Anzeigenamen für Tabellen und Grafiken. Interne Namen (Dateinamen, Spalten)
# bleiben kurz, in der Arbeit erscheinen die ausgeschriebenen Namen.
# Neue Methoden hier eintragen; fehlt ein Name, wird der interne Name gezeigt.
METHOD_DISPLAY_NAMES = {
    "SW_acc": "Schwellenwert (Acc)",
    "SW_acc_gyro": "Schwellenwert (Acc+Gyro)",
    "SWD_acc": "Mehrstufige Schwelle (Acc)",
    "SWD_acc_gyro": "Mehrstufige Schwelle (Acc+Gyro)",
    "RF_acc": "Random Forest (Acc)",
    "RF_acc_gyro": "Random Forest (Acc+Gyro)",
    "HYB_acc": "Hybrid (Acc)",
    "HYB_acc_gyro": "Hybrid (Acc+Gyro)",
    "CNN_acc": "1D-CNN (Acc)",
    "CNN_acc_gyro": "1D-CNN (Acc+Gyro)",
    "CNN_acc_int8": "1D-CNN int8 (Acc)",
    "CNN_acc_gyro_int8": "1D-CNN int8 (Acc+Gyro)",
}

# ---------------------------------------------------------------------------
# Vergleich (04_vergleich.py)
# ---------------------------------------------------------------------------
# Grenzfälle für FF2. Vorschlag aus den Daten: ADL mit mind. 20 % Fehlalarmrate beim
# statischen Schwellenwert (SW_acc) und oft verpasste Sturzarten.
# Endgültige Liste mit der Betreuerin abstimmen; hier ändern, alles andere passt sich an.
GRENZFALL_ADL = ["D03", "D04", "D06", "D11", "D18", "D19"]
GRENZFALL_STURZ = ["F10", "F13", "F14"]

# Kernmethoden für die Restfehler-Auswertung ("in allen Kernmethoden falsch").
CORE_METHODS = ["SW_acc", "SW_acc_gyro", "RF_acc", "RF_acc_gyro", "HYB_acc", "HYB_acc_gyro"]

# Gerätegruppen (optional, aus dem Nullpunkt des Gyroskops abgeleitet, siehe Audit).
# Nur für eine zusätzliche Auswertung in 04; Probanden, die hier fehlen, zählen als "unbekannt".
DEVICE_GROUPS = {
    "A": ["SA01", "SA03", "SA04", "SA07", "SA08", "SA10", "SA13", "SE01", "SE03", "SE05"],
    "B": ["SA02", "SA05", "SA06", "SA09", "SA11", "SA12", "SE02", "SE04", "SE06"],
    "C": [f"SA{i:02d}" for i in range(14, 24)] + [f"SE{i:02d}" for i in range(7, 16)],
}
