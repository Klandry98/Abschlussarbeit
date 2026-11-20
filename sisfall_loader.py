"""
sisfall_loader.py - Einlesen und Aufbereiten des SisFall-Datensatzes.

Zweck:
    Liest alle SisFall-Textdateien (ca. 4500 Stück), rechnet die Rohwerte in
    physikalische Einheiten um (g und Grad pro Sekunde), filtert sie, reduziert
    die Abtastrate von 200 Hz auf 50 Hz und speichert das Ergebnis in einer
    Cache-Datei. Beim nächsten Start wird nur noch der Cache gelesen (Sekunden
    statt Minuten).

Wie passt die Datei ins Projekt?
    Wird nicht direkt gestartet. Die Skripte 01 bis 03 rufen load_dataset() auf.
    Die Tabelle ACTIVITIES (Kürzel -> Beschreibung) wird außerdem von
    evaluation.py, 01 und 04 für lesbare Tabellen benutzt.

Ergebnis von load_dataset():
    meta    : Tabelle (pandas DataFrame) mit einer Zeile pro Aufnahme
              (Dateiname, Aktivität, Proband, Sturz ja/nein, Gruppe, Dauer ...)
              recording_id = "<Ordner>/<Datei>" ist eindeutig, der Dateiname allein nicht.
    signals : Liste mit einem Array pro Aufnahme, Form (n_samples x 6):
              Spalten 0-2 = Beschleunigung x, y, z in g
              Spalten 3-5 = Drehrate x, y, z in Grad/s
              Die i-te Zeile von meta gehört zum i-ten Eintrag von signals.
"""
import io
import pickle
import re
import sys
from pathlib import Path

# "import numpy as np" lädt die Bibliothek numpy unter dem kurzen Namen "np".
# numpy = schnelles Rechnen mit Zahlenreihen und Tabellen (Arrays).
# pandas = Tabellen mit Spaltennamen (ähnlich wie Excel).
import numpy as np
import pandas as pd

import config
from preprocessing import downsample, lowpass_causal

# Umrechnungsfaktoren laut SisFall-Readme:
# Rohwert * (Messbereich gesamt) / (Anzahl möglicher Rohwerte) = physikalischer Wert
ADXL_SCALE = (2 * 16) / (2 ** 13)     # ADXL345: ±16 g, 13 bit  -> Rohwert in g
GYRO_SCALE = (2 * 2000) / (2 ** 16)   # ITG3200: ±2000 °/s, 16 bit -> Rohwert in deg/s
MMA_SCALE = (2 * 8) / (2 ** 14)       # MMA8451Q -> g (zweiter Beschleunigungssensor, nicht verwendet)

# Regulärer Ausdruck (ein Suchmuster für Text), der gültige Dateinamen erkennt,
# z. B. "D01_SA01_R01.txt". Die Klammern ( ) merken sich Teile des Namens:
#   Gruppe 1: Aktivität  (D oder F + 2 Ziffern, z. B. "D01")
#   Gruppe 2: Proband    (SA oder SE + 2 Ziffern, z. B. "SA01")
#   Gruppe 3: Wiederholung (2 Ziffern nach dem R, z. B. "01")
FILE_NAME_PATTERN = re.compile(r"^([DF]\d{2})_(S[AE]\d{2})_R(\d{2})\.txt$", re.IGNORECASE)
# Muster für Probandenordner, z. B. "SA01" oder "SE15".
SUBJECT_FOLDER_PATTERN = re.compile(r"^S[AE]\d{2}$")

# Wörterbuch (dict): Kürzel der Aktivität -> deutsche Beschreibung.
# D = Alltagsaktivität (ADL, "activity of daily living"), F = Sturz (fall).
ACTIVITIES = {
    "D01": "Langsam gehen",
    "D02": "Schnell gehen",
    "D03": "Langsam joggen",
    "D04": "Schnell joggen",
    "D05": "Treppe auf/ab, langsam",
    "D06": "Treppe auf/ab, schnell",
    "D07": "Langsam auf halbhohen Stuhl setzen, aufstehen",
    "D08": "Schnell auf halbhohen Stuhl setzen, aufstehen",
    "D09": "Langsam auf niedrigen Stuhl setzen, aufstehen",
    "D10": "Schnell auf niedrigen Stuhl setzen, aufstehen",
    "D11": "Sitzen, Aufstehversuch, in Stuhl zurückfallen",
    "D12": "Sitzen, langsam hinlegen, wieder aufsetzen",
    "D13": "Sitzen, schnell hinlegen, wieder aufsetzen",
    "D14": "Rückenlage in Seitenlage drehen, zurück",
    "D15": "Stehen, in die Knie gehen, aufstehen",
    "D16": "Stehen, bücken ohne Knie, aufrichten",
    "D17": "Ins Auto ein- und aussteigen",
    "D18": "Stolpern beim Gehen (ohne Sturz)",
    "D19": "Leicht springen (etwas Hohes greifen)",
    "F01": "Sturz vorwärts beim Gehen (Ausrutschen)",
    "F02": "Sturz rückwärts beim Gehen (Ausrutschen)",
    "F03": "Sturz seitlich beim Gehen (Ausrutschen)",
    "F04": "Sturz vorwärts beim Gehen (Stolpern)",
    "F05": "Sturz vorwärts beim Joggen (Stolpern)",
    "F06": "Vertikaler Sturz beim Gehen (Ohnmacht)",
    "F07": "Sturz beim Gehen, Abfangen an Tisch (Ohnmacht)",
    "F08": "Sturz vorwärts beim Aufstehen",
    "F09": "Sturz seitlich beim Aufstehen",
    "F10": "Sturz vorwärts beim Hinsetzen",
    "F11": "Sturz rückwärts beim Hinsetzen",
    "F12": "Sturz seitlich beim Hinsetzen",
    "F13": "Sturz vorwärts aus dem Sitzen (Ohnmacht/Einschlafen)",
    "F14": "Sturz rückwärts aus dem Sitzen (Ohnmacht/Einschlafen)",
    "F15": "Sturz seitlich aus dem Sitzen (Ohnmacht/Einschlafen)",
}

# Der Name der Cache-Datei enthält Abtastrate und Filterfrequenz, z. B.
# "sisfall_50hz_lp5.pkl". Ändert man diese Werte in config.py, wird
# automatisch ein neuer Cache angelegt statt eines falschen alten benutzt.
# f"..." ist ein f-String: Ausdrücke in {} werden in den Text eingesetzt.
# ":g" schreibt die Zahl ohne unnötige Nullen (5.0 -> "5").
CACHE_FILE = config.CACHE_DIR / f"sisfall_{config.FS}hz_lp{config.LOWPASS_HZ:g}.pkl"


def read_sisfall_file(path):
    """
    Liest eine einzelne SisFall-Datei und rechnet sie in physikalische Einheiten um.

    Parameter:
        path: Pfad zur .txt-Datei.

    Rückgabe:
        numpy-Array der Form (n x 6) bei 200 Hz:
        Spalten 0-2 Beschleunigung in g, Spalten 3-5 Drehrate in deg/s.

    Fehler:
        ValueError, wenn die Datei weniger als 6 Spalten hat.
    """
    # "with open(...) as file:" öffnet die Datei und schließt sie am Ende des
    # eingerückten Blocks automatisch wieder, auch wenn ein Fehler passiert.
    # errors="ignore" überspringt kaputte Zeichen, statt abzubrechen.
    with open(path, "r", encoding="utf-8", errors="ignore") as file:
        # Jede Zeile endet in SisFall mit ";". Das entfernen wir, damit
        # pandas die Zeilen als normale Komma-getrennte Werte lesen kann.
        text = file.read().replace(";", "")

    # io.StringIO macht aus dem Text ein "dateiähnliches" Objekt, das read_csv lesen kann.
    table = pd.read_csv(io.StringIO(text), header=None, skipinitialspace=True)

    # Leere Spalten und unvollständige Zeilen entfernen, dann in ein Zahlen-Array umwandeln.
    raw = table.dropna(axis=1, how="all").dropna(axis=0).to_numpy(dtype=float)
    if raw.ndim != 2 or raw.shape[1] < 6:
        raise ValueError(f"Unerwartetes Format ({raw.shape})")

    # raw[:, 0:3] heißt: alle Zeilen (:), Spalten 0, 1, 2 (die 3 ist nicht dabei).
    acc = raw[:, 0:3] * ADXL_SCALE    # ADXL345-Beschleunigung
    gyro = raw[:, 3:6] * GYRO_SCALE   # ITG3200-Gyroskop
    # Spalten 6-8 (MMA8451Q) werden nicht verwendet.

    # np.hstack klebt die beiden Arrays nebeneinander: (n x 3) + (n x 3) -> (n x 6)
    return np.hstack([acc, gyro])


def find_files(root):
    """
    Sucht alle gültigen SisFall-Dateien unterhalb eines Ordners (auch in Unterordnern).

    Der Proband wird aus dem ORDNERNAMEN bestimmt, nicht aus dem Dateinamen.
    Grund: Im Ordner SA15 liegen Dateien mit dem Namen D17_SE15_R0x.txt, die
    inhaltlich andere Aufnahmen sind als die gleichnamigen Dateien in SE15.
    Wenn Ordner und Dateiname sich widersprechen, gibt es eine Warnung und der
    Ordner gilt.

    Parameter:
        root: Ordner, in dem gesucht wird.

    Rückgabe:
        Liste von Tupeln (pfad, aktivität, proband, proband_laut_dateiname, wiederholung),
        z. B. (Path(".../SA01/D01_SA01_R01.txt"), "D01", "SA01", "SA01", 1). Sortiert nach Pfad.
    """
    files = []
    # rglob("*.txt") findet alle .txt-Dateien, auch in Unterordnern.
    # sorted(...) sorgt für eine feste Reihenfolge (wichtig für reproduzierbare Ergebnisse).
    for path in sorted(Path(root).rglob("*.txt")):
        match = FILE_NAME_PATTERN.match(path.name)
        if not match:   # nur Dateien, deren Name zum Muster passt (z. B. nicht "Readme.txt")
            continue
        activity = match.group(1).upper()
        file_subject = match.group(2).upper()
        trial = int(match.group(3))

        folder = path.parent.name.upper()
        if SUBJECT_FOLDER_PATTERN.match(folder):
            subject = folder
            if folder != file_subject:
                print(f"WARNUNG: Ordner und Dateiname passen nicht zusammen, Ordner gilt ({folder}): {path}")
        else:
            # Datei liegt nicht in einem Probandenordner: dann bleibt nur der Dateiname.
            subject = file_subject
        # Ein Tupel (a, b, c) ist wie eine Liste, die man nicht mehr verändern kann.
        files.append((path, activity, subject, file_subject, trial))
    return files


def build_dataset(root=None):
    """
    Liest alle SisFall-Dateien ein und bereitet sie auf (Filter + Heruntertasten).

    Parameter:
        root: Ordner des Datensatzes. None (Standard) = config.SISFALL_DIR.

    Rückgabe:
        (meta, signals) - siehe Beschreibung oben im Dateikopf.

    Beendet das Programm mit einer Meldung, wenn der Ordner fehlt oder leer ist.
    """
    # "root or config.SISFALL_DIR": ist root None (leer), wird der Wert aus config genommen.
    root = Path(root or config.SISFALL_DIR)
    if not root.exists():
        sys.exit(f"SisFall-Ordner nicht gefunden: {root}\n"
                 f"Bitte in config.py bei SISFALL_DIR den richtigen Pfad eintragen.")
    files = find_files(root)
    if not files:
        sys.exit(f"Keine SisFall-Dateien (z. B. D01_SA01_R01.txt) gefunden unter: {root}")

    meta_rows = []       # eine Zeile (dict) pro Aufnahme, wird später zur Tabelle
    signals = []         # ein Signal-Array pro Aufnahme
    skipped_files = []   # Dateien, die nicht gelesen werden konnten

    # enumerate(files, 1) liefert zusätzlich einen Zähler, der bei 1 beginnt.
    # Das Tupel aus find_files wird direkt in vier Variablen "ausgepackt".
    for file_number, (path, activity, subject, file_subject, trial) in enumerate(files, 1):
        # try/except: Versuche den Block; tritt ein Fehler auf, springe zu except,
        # statt das ganze Programm abzubrechen. Defekte Dateien werden protokolliert.
        try:
            signal = read_sisfall_file(path)
        except Exception as error:
            skipped_files.append((path.name, str(error)))
            continue   # weiter mit der nächsten Datei

        # Erst tiefpassfiltern, DANN heruntertasten. Sonst würden schnelle
        # Signalanteile beim Weglassen von Werten verfälscht ("Aliasing").
        signal = lowpass_causal(signal, config.FS_RAW, config.LOWPASS_HZ, config.FILTER_ORDER)
        # float32 statt float64 halbiert den Speicherbedarf, Genauigkeit reicht völlig.
        signal = downsample(signal, config.FS_RAW, config.FS).astype(np.float32)

        meta_rows.append(dict(
            # Eindeutige ID: Ordner/Datei. Der Dateiname allein ist NICHT eindeutig
            # (D17_SE15_R01.txt gibt es in SA15 und in SE15).
            recording_id=f"{path.parent.name}/{path.name}",
            file=path.name,
            activity=activity,
            subject=subject,               # aus dem Ordnernamen
            file_subject=file_subject,     # laut Dateiname (nur für die Prüfung in 01)
            trial=trial,
            is_fall=int(activity.startswith("F")),               # 1 = Sturz, 0 = ADL
            group="aelter" if subject.startswith("SE") else "jung",  # SE = ältere Probanden
            n_samples=len(signal),
            duration_s=len(signal) / config.FS,
        ))
        signals.append(signal)

        # % ist der Rest bei der Division: alle 250 Dateien eine Fortschrittsmeldung.
        if file_number % 250 == 0:
            print(f"  {file_number}/{len(files)} Dateien gelesen ...")

    meta = pd.DataFrame(meta_rows)   # Liste von dicts -> Tabelle
    # assert bricht mit Fehlermeldung ab, wenn die Bedingung nicht stimmt.
    assert meta.recording_id.is_unique, "recording_id ist nicht eindeutig"
    if skipped_files:
        print(f"WARNUNG: {len(skipped_files)} Dateien übersprungen:")
        for name, error_text in skipped_files[:20]:   # höchstens die ersten 20 anzeigen
            print(f"   {name}: {error_text}")
    return meta, signals


def load_dataset(force=False):
    """
    Lädt den aufbereiteten Datensatz aus dem Cache oder baut ihn neu auf.

    Parameter:
        force: True = Cache ignorieren und alles neu einlesen
               (nötig, wenn Filter oder Abtastrate geändert wurden).

    Rückgabe:
        (meta, signals) - siehe Beschreibung oben im Dateikopf.
    """
    if CACHE_FILE.exists() and not force:
        # pickle speichert/lädt beliebige Python-Objekte als Datei.
        # "rb" = read binary (Datei als Bytes lesen, nicht als Text).
        with open(CACHE_FILE, "rb") as file:
            meta, signals = pickle.load(file)
        if "recording_id" in meta.columns:
            return meta, signals
        # Alter Cache aus der Zeit, als der Proband noch aus dem Dateinamen kam.
        print("Cache ist veraltet (keine recording_id), baue ihn neu auf ...")

    print(f"Lese SisFall aus {config.SISFALL_DIR} (einmalig, dauert ein paar Minuten) ...")
    meta, signals = build_dataset()
    # parents=True legt fehlende Oberordner mit an, exist_ok=True: kein Fehler, wenn es ihn schon gibt.
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "wb") as file:   # "wb" = write binary
        pickle.dump((meta, signals), file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Cache gespeichert: {CACHE_FILE}")
    return meta, signals
