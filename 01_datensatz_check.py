"""
01_datensatz_check.py - Schritt 1: Datensatz einlesen und auf Plausibilität prüfen.

Zweck:
    Lädt SisFall (beim ersten Mal aus den Textdateien, danach aus dem Cache),
    gibt eine Übersicht aus (Anzahl Aufnahmen, Probanden, Aktivitäten, typische
    Werte) und prüft, ob die Zahlen zu den Angaben des Datensatzes passen.

Wie passt die Datei ins Projekt?
    Erstes Skript in der Reihenfolge 01 -> 02 -> 03 -> 04. Es legt den Cache
    an, den 02 und 03 danach benutzen.

Aufruf:
    python 01_datensatz_check.py          (Cache benutzen, falls vorhanden)
    python 01_datensatz_check.py --neu    (Cache neu erzeugen)

Ergebnisse in results/:
    datensatz_uebersicht.csv   Aufnahmen je Aktivität (jung / älter / gesamt)
    datensatz_probanden.csv    Aufnahmen je Proband (ADL / Sturz)
"""
import argparse

import numpy as np
import pandas as pd

import config
from evaluation import write_run_info
from preprocessing import acc_magnitude, gyro_magnitude
from sisfall_loader import ACTIVITIES, load_dataset


def print_check(ok, text):
    """
    Gibt eine Prüfzeile aus: [OK] wenn die Bedingung erfüllt ist, sonst [PRÜFEN].

    Parameter:
        ok:   True/False, Ergebnis der Prüfung.
        text: Beschreibung der Prüfung.
    """
    print(f"  [{'OK' if ok else 'PRÜFEN'}] {text}")


def main():
    """Liest den Datensatz, gibt Übersicht und Plausibilitätsprüfung aus und speichert zwei Tabellen."""
    # argparse liest Optionen von der Kommandozeile, hier "--neu".
    # action="store_true": wird --neu angegeben, ist args.neu True, sonst False.
    parser = argparse.ArgumentParser()
    parser.add_argument("--neu", action="store_true", help="Cache neu erzeugen")
    args = parser.parse_args()

    meta, signals = load_dataset(force=args.neu)

    # Für jede Aufnahme eine Kennzahl berechnen (List-Comprehension, siehe config.py)
    # und mit np.array in ein numpy-Array umwandeln, damit man damit rechnen kann.
    median_acc_per_rec = np.array([np.median(acc_magnitude(s)) for s in signals])
    max_acc_per_rec = np.array([acc_magnitude(s).max() for s in signals])
    max_gyro_per_rec = np.array([gyro_magnitude(s).max() for s in signals])

    # Masken: True/False pro Aufnahme. array[maske] wählt nur die Einträge mit True aus.
    is_fall = meta.is_fall == 1
    is_adl = meta.is_fall == 0

    n_subjects = meta.subject.nunique()   # nunique = Anzahl verschiedener Werte
    n_young = meta.loc[meta.group == "jung", "subject"].nunique()
    n_older = meta.loc[meta.group == "aelter", "subject"].nunique()
    n_adl = meta.activity.str.startswith("D").sum()
    n_fall = meta.is_fall.sum()
    n_activities = meta.activity.nunique()

    print("\n=== Überblick ===")
    print(f"  Aufnahmen: {len(meta)} ({n_adl} ADL, {n_fall} Sturz)")
    print(f"  Probanden: {n_subjects} ({n_young} jung, {n_older} älter)")
    print(f"  Aktivitäten: {n_activities} "
          f"({meta.loc[is_adl, 'activity'].nunique()} ADL, "
          f"{meta.loc[is_fall, 'activity'].nunique()} Sturz)")
    print(f"  Dauer je Aufnahme: Median {meta.duration_s.median():.1f} s, "
          f"min {meta.duration_s.min():.1f} s, max {meta.duration_s.max():.1f} s")
    print(f"  Abtastrate nach Aufbereitung: {config.FS} Hz")
    print(f"  Median |a| (über Aufnahmen): {np.median(median_acc_per_rec):.3f} g")
    print(f"  max |a| je Aufnahme: ADL Median {np.median(max_acc_per_rec[is_adl]):.2f} g, "
          f"Sturz Median {np.median(max_acc_per_rec[is_fall]):.2f} g")
    print(f"  max |w| je Aufnahme: ADL Median {np.median(max_gyro_per_rec[is_adl]):.0f} deg/s, "
          f"Sturz Median {np.median(max_gyro_per_rec[is_fall]):.0f} deg/s")

    # Erwartete Werte laut SisFall-Readme. Weicht etwas ab, stimmt evtl. der
    # Pfad, die Umrechnung oder das Einlesen nicht.
    print("\n=== Plausibilitätsprüfung ===")
    print_check(4400 <= len(meta) <= 4600, f"ca. 4500 Aufnahmen (gefunden: {len(meta)})")
    print_check(n_subjects == 38, f"38 Probanden (gefunden: {n_subjects})")
    print_check(n_activities == 34, f"34 Aktivitäten (gefunden: {n_activities})")
    # In Ruhe misst ein Beschleunigungssensor nur die Erdanziehung, also ca. 1 g.
    print_check(0.9 <= np.median(median_acc_per_rec) <= 1.1,
                f"Median |a| ungefähr 1 g ({np.median(median_acc_per_rec):.3f} g)")
    print_check(np.median(max_acc_per_rec[is_fall]) > np.median(max_acc_per_rec[is_adl]),
                "Stürze haben höhere Spitzen |a| als ADL")
    older_with_falls = meta.loc[(meta.group == "aelter") & is_fall, "subject"].unique()
    print(f"  Ältere Probanden mit Sturzaufnahmen: {', '.join(older_with_falls) or 'keine'}")

    # Eindeutigkeit der Aufnahmen. Der Dateiname allein ist in SisFall nicht
    # eindeutig, deshalb gibt es die recording_id (Ordner/Datei).
    print_check(meta.recording_id.is_unique,
                f"recording_id eindeutig ({meta.recording_id.nunique()} verschiedene)")
    duplicate_names = sorted(meta.loc[meta.file.duplicated(keep=False), "file"].unique())
    print_check(not duplicate_names,
                f"keine doppelten Dateinamen (gefunden: {len(duplicate_names)})")
    for name in duplicate_names:
        folders = ", ".join(meta.loc[meta.file == name, "recording_id"])
        print(f"      {name}: {folders}")
    mismatches = meta[meta.subject != meta.file_subject]
    print_check(mismatches.empty,
                f"Ordner und Dateiname passen zusammen (Widersprüche: {len(mismatches)}, Ordner gilt)")
    for recording_id in mismatches.recording_id:
        print(f"      {config.SISFALL_DIR / recording_id}")

    # Tabellen für die Arbeit
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # pivot_table zählt Aufnahmen: Zeilen = Aktivität, Spalten = Gruppe.
    activity_table = meta.pivot_table(index="activity", columns="group", values="file",
                                      aggfunc="count", fill_value=0)
    # Spalten in fester Reihenfolge; fehlt eine Gruppe, wird sie mit 0 ergänzt.
    activity_table = activity_table.reindex(columns=["jung", "aelter"], fill_value=0)
    activity_table["gesamt"] = activity_table.sum(axis=1)
    activity_table.insert(0, "Beschreibung", [ACTIVITIES.get(a, "") for a in activity_table.index])
    activity_table.to_csv(config.RESULTS_DIR / "datensatz_uebersicht.csv")

    # Pro Proband zählen, wie viele ADL- und Sturzaufnahmen es gibt.
    # np.where(bedingung, a, b) nimmt pro Zeile a, wenn die Bedingung stimmt, sonst b.
    subject_table = meta.assign(Typ=np.where(meta.is_fall == 1, "Sturz", "ADL")).pivot_table(
        index=["subject", "group"], columns="Typ", values="file", aggfunc="count", fill_value=0)
    subject_table.to_csv(config.RESULTS_DIR / "datensatz_probanden.csv")

    print("\n=== Aufnahmen je Aktivität ===")
    print(activity_table.to_string())
    write_run_info("01_datensatz_check.py", dict(optionen=vars(args)))
    print(f"\nErgebnisse gespeichert in: {config.RESULTS_DIR}")


# Dieser Block läuft nur, wenn die Datei direkt gestartet wird
# ("python 01_datensatz_check.py"), nicht wenn sie von einer anderen Datei importiert wird.
if __name__ == "__main__":
    pd.set_option("display.width", 140)   # breitere Tabellen-Ausgabe in der Konsole
    main()
