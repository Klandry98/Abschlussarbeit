"""
evaluation.py - Gemeinsame Auswertung für alle Methoden.

Zweck:
    Kennzahlen berechnen (Sensitivität, Spezifität, F1 ...), Fehlerprofil pro
    Aktivität erstellen, Vorhersagen als CSV speichern und Kennzahlen ausgeben.

Wie passt die Datei ins Projekt?
    Wird nicht direkt gestartet. 02 und 03 benutzen alle Funktionen, 04 benutzt
    metrics(). Weil alle Methoden dieselben Funktionen nutzen, werden sie auch
    garantiert gleich bewertet.

Bewertungseinheit ist die AUFNAHME (eine SisFall-Datei):
    Sturzaufnahme erkannt      -> TP (richtig positiv)
    Sturzaufnahme nicht erkannt -> FN (falsch negativ, verpasster Sturz)
    ADL-Aufnahme mit Alarm      -> FP (falsch positiv, Fehlalarm)
    ADL-Aufnahme ohne Alarm     -> TN (richtig negativ)
So sind alle Methoden auf exakt denselben Testeinheiten vergleichbar.

Hinweis zu Namen: Spalten- und Schlüsselnamen sind absichtlich ohne Umlaute
(z. B. "Sensitivitaet", "aelter"), damit CSV-Dateien überall gleich lesbar sind.
Nur ausgegebene Texte enthalten Umlaute.
"""
import json
import subprocess
from datetime import datetime
from importlib import metadata

import numpy as np
import pandas as pd

import config
from sisfall_loader import ACTIVITIES

# z-Wert für ein zweiseitiges 95-%-Intervall (Quantil der Normalverteilung bei 97,5 %).
Z_95 = 1.959963984540054

# Von den Skripten erzeugte Dateien. Sie zählen in write_run_info NICHT als
# "ungespeicherte Änderung", weil jeder Lauf sie neu schreibt.
GENERATED_PATHS = [
    "results",
    "firmware/referenz_python.csv", "firmware/testfenster_info.csv", "firmware/testaufnahmen_info.csv",
    "firmware/sturz_benchmark/sturz_config.h", "firmware/sturz_benchmark/testdaten.h",
    "firmware/sturz_benchmark/rf_acc_model.h", "firmware/sturz_benchmark/rf_acc_gyro_model.h",
    "firmware/build_logs", "firmware/serial_alle.txt",
]


def metrics(y_true, y_pred):
    """
    Berechnet die Konfusionsmatrix und die üblichen Kennzahlen.

    Parameter:
        y_true: wahre Labels pro Aufnahme (1 = Sturz, 0 = ADL).
        y_pred: Vorhersagen pro Aufnahme (1 = Alarm, 0 = kein Alarm).

    Rückgabe:
        dict mit TP, TN, FP, FN, Sensitivitaet, Spezifitaet, Praezision,
        Genauigkeit, F1 und Balanced_Accuracy. Ist eine Kennzahl nicht
        berechenbar (Division durch 0), steht dort NaN ("not a number").
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    # (y_true == 1) & (y_pred == 1) ergibt für jede Aufnahme True/False;
    # np.sum zählt die True-Werte.
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    # "x if Bedingung else y": Nenner 0 -> NaN statt Absturz.
    sensitivity = tp / (tp + fn) if tp + fn else np.nan   # Anteil erkannter Stürze
    specificity = tn / (tn + fp) if tn + fp else np.nan   # Anteil ADL ohne Fehlalarm
    precision = tp / (tp + fp) if tp + fp else np.nan     # Anteil echter Stürze unter allen Alarmen
    accuracy = (tp + tn) / max(len(y_true), 1)            # Anteil aller richtigen Entscheidungen
    # F1 = harmonisches Mittel aus Präzision und Sensitivität.
    # Ist einer der Werte 0 oder NaN, wird F1 auf 0 gesetzt.
    if precision and sensitivity and not np.isnan(precision + sensitivity):
        f1 = 2 * precision * sensitivity / (precision + sensitivity)
    else:
        f1 = 0.0

    return dict(TP=tp, TN=tn, FP=fp, FN=fn,
                Sensitivitaet=sensitivity, Spezifitaet=specificity,
                Praezision=precision, Genauigkeit=accuracy, F1=f1,
                # nanmean ignoriert NaN-Werte beim Mitteln.
                Balanced_Accuracy=np.nanmean([sensitivity, specificity]))


def per_activity_table(meta, y_pred):
    """
    Fehlerprofil pro Aktivität (Kern von FF1), zusätzlich getrennt nach jung/älter.

    Parameter:
        meta:   Tabelle der Aufnahmen (aus load_dataset).
        y_pred: Vorhersage pro Aufnahme, gleiche Reihenfolge wie meta.

    Rückgabe:
        DataFrame mit einer Zeile pro Aktivität (D01 ... F15), sortiert nach Kürzel.
        Bei ADL zählt ein Fehlalarm (FP) als Fehler, bei Stürzen ein verpasster Sturz (FN).
    """
    # .copy() erzeugt eine echte Kopie, damit meta selbst nicht verändert wird.
    table = meta[["activity", "group", "is_fall"]].copy()
    table["alarm"] = np.asarray(y_pred).astype(int)
    # Fehler = Alarm passt nicht zum wahren Label.
    table["fehler"] = (table["alarm"] != table["is_fall"]).astype(int)

    rows = []
    # groupby("activity") teilt die Tabelle in Teiltabellen, eine pro Aktivität.
    for activity, activity_rows in table.groupby("activity"):
        is_fall_activity = activity.startswith("F")
        row = dict(
            Aktivitaet=activity,
            Beschreibung=ACTIVITIES.get(activity, ""),   # .get: "" falls Kürzel unbekannt
            Typ="Sturz" if is_fall_activity else "ADL",
            Fehlerart="FN (verpasster Sturz)" if is_fall_activity else "FP (Fehlalarm)",
            n=len(activity_rows),
            Fehler=int(activity_rows["fehler"].sum()),
            Fehlerrate=activity_rows["fehler"].mean(),
        )
        for group in ("jung", "aelter"):
            group_rows = activity_rows[activity_rows["group"] == group]
            row[f"n_{group}"] = len(group_rows)
            row[f"Fehlerrate_{group}"] = group_rows["fehler"].mean() if len(group_rows) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("Aktivitaet").reset_index(drop=True)


def save_predictions(meta, y_pred, method, extra=None):
    """
    Speichert die Vorhersagen pro Aufnahme als CSV, damit 04_vergleich.py alle Methoden zusammenführen kann.

    Parameter:
        meta:   Tabelle der Aufnahmen.
        y_pred: Vorhersage pro Aufnahme.
        method: Name der Methode, z. B. "SW_acc" -> Datei predictions_SW_acc.csv.
        extra:  optionales dict {Spaltenname: Werte} mit zusätzlichen Spalten.

    Rückgabe:
        Pfad der geschriebenen Datei.
    """
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # recording_id steht vorne: sie ist der eindeutige Schlüssel, über den 04 die Methoden abgleicht.
    table = meta[["recording_id", "file", "subject", "group", "activity", "is_fall"]].copy()
    table["pred"] = np.asarray(y_pred).astype(int)
    if extra:
        # .items() liefert Paare (Schlüssel, Wert) aus einem dict.
        for column, values in extra.items():
            table[column] = values
    path = config.RESULTS_DIR / f"predictions_{method}.csv"
    table.to_csv(path, index=False)
    return path


def print_metrics(name, metric_values):
    """
    Gibt die wichtigsten Kennzahlen einer Methode lesbar auf dem Bildschirm aus.

    Parameter:
        name:       Name der Methode (Überschrift).
        metric_values: dict aus metrics().
    """
    # ":.3f" im f-String = Zahl mit 3 Nachkommastellen ausgeben.
    print(f"\n=== {name} ===")
    print(f"  Sensitivität {metric_values['Sensitivitaet']:.3f} | "
          f"Spezifität {metric_values['Spezifitaet']:.3f} | "
          f"F1 {metric_values['F1']:.3f} | Genauigkeit {metric_values['Genauigkeit']:.3f}")
    print(f"  Konfusionsmatrix: TP={metric_values['TP']} FN={metric_values['FN']} | "
          f"FP={metric_values['FP']} TN={metric_values['TN']}")


def wilson_interval(successes, n, z=Z_95):
    """
    Konfidenzintervall für einen Anteil nach Wilson.

    Besser als das einfache "p ± 1,96 * Standardfehler", weil es auch bei
    Anteilen nahe 0 oder 1 (z. B. Sensitivität 0,997) nicht über [0, 1] hinausgeht.

    Formel:
        mitte  = (p + z²/(2n)) / (1 + z²/n)
        breite = z * Wurzel(p(1-p)/n + z²/(4n²)) / (1 + z²/n)
        Intervall = [mitte - breite, mitte + breite]

    Parameter:
        successes: Anzahl "Treffer" (z. B. TP bei der Sensitivität).
        n:         Anzahl Versuche (z. B. TP + FN).
        z:         z-Wert, Standard 1,96 für 95 %.

    Rückgabe:
        (untere Grenze, obere Grenze); (NaN, NaN), wenn n = 0.
    """
    if n == 0:
        return np.nan, np.nan
    p = successes / n
    denominator = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return center - half_width, center + half_width


def holm_correction(p_values):
    """
    Holm-Korrektur für mehrere Tests (Kontrolle der familienweisen Fehlerrate).

    Vorgehen: p-Werte aufsteigend sortieren, den k-ten (ab 0 gezählt) mit
    (m - k) multiplizieren, danach dafür sorgen, dass die Werte nicht wieder
    kleiner werden, und bei 1 abschneiden. m = Anzahl Tests.

    Parameter:
        p_values: Liste oder Array der unkorrigierten p-Werte.

    Rückgabe:
        Array der korrigierten p-Werte in der ursprünglichen Reihenfolge.
    """
    p_values = np.asarray(p_values, dtype=float)
    n_tests = len(p_values)
    order = np.argsort(p_values)                  # Indizes vom kleinsten zum größten p
    adjusted_sorted = p_values[order] * (n_tests - np.arange(n_tests))
    # np.maximum.accumulate: laufendes Maximum, damit die Reihenfolge erhalten bleibt.
    adjusted_sorted = np.minimum(np.maximum.accumulate(adjusted_sorted), 1.0)
    adjusted = np.empty(n_tests)
    adjusted[order] = adjusted_sorted             # zurück in die ursprüngliche Reihenfolge
    return adjusted


def write_run_info(script_name, extra=None):
    """
    Schreibt Datum, Konfiguration, Paketversionen und Git-Commit nach results/run_info.json.

    Jedes Skript trägt sich unter seinem eigenen Namen ein; Einträge anderer
    Skripte bleiben erhalten. So ist später nachvollziehbar, mit welchem Stand
    welche Ergebnisdatei erzeugt wurde.

    Parameter:
        script_name: z. B. "02_schwellenwert.py".
        extra:       optionales dict mit weiteren Angaben (z. B. Kommandozeilen-Optionen).
    """
    path = config.RESULTS_DIR / "run_info.json"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        all_runs = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        all_runs = {}

    # Alle Einstellungen aus config.py: Namen in Großbuchstaben sind Einstellungen.
    settings = {name: getattr(config, name) for name in dir(config) if name.isupper()}

    versions = {}
    for package in ("numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "tensorflow",
                    "tensorflow-cpu", "emlearn"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass   # Paket nicht installiert -> nicht eintragen

    # Geprüft wird nur der CODE. Die Ergebnisdateien schreibt das Skript selbst kurz vorher;
    # würden sie mitzählen, stünde hier immer "ungespeicherte Änderungen" (PDFs enthalten
    # z. B. das Erstelldatum und ändern sich bei jedem Lauf).
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PROJECT_DIR,
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", "."]
                                + [f":(exclude){p}" for p in GENERATED_PATHS],
                                cwd=config.PROJECT_DIR, capture_output=True, text=True, check=True).stdout
        changed = [line[3:] for line in status.splitlines() if line.strip()]
        dirty = bool(changed)
    except (OSError, subprocess.CalledProcessError):
        commit, dirty, changed = None, None, None

    all_runs[script_name] = dict(
        datum=datetime.now().isoformat(timespec="seconds"),
        git_commit=commit,
        git_ungespeicherte_aenderungen=dirty,
        git_geaenderte_dateien=changed,
        pakete=versions,
        konfiguration=settings,
        **(extra or {}),
    )
    # default=str wandelt alles, was JSON nicht kennt (z. B. Path), in Text um.
    path.write_text(json.dumps(all_runs, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
