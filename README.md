# Sturzerkennung mit SisFall: Schwellenwert vs. ML

Python-Projekt zur Bachelorarbeit "Sturzerkennung auf eingebetteten Systemen:
Schwellenwertverfahren und ML im Vergleich in Grenzfällen".

## Ordnerinhalt

| Datei | Zweck |
|---|---|
| `config.py` | Alle Einstellungen. **Hier den Pfad zu SisFall eintragen.** |
| `sisfall_loader.py` | Liest die SisFall-Dateien, rechnet in g und °/s um, filtert, tastet herunter, speichert einen Cache |
| `preprocessing.py` | Tiefpass, Beträge, Schiebefenster, Merkmale für den Random Forest |
| `evaluation.py` | Kennzahlen, Wilson-Intervalle, Holm-Korrektur, Fehlerprofil, Speichern der Vorhersagen, `run_info.json` |
| `plotting.py` | Gemeinsames Speichern der Grafiken (PDF und PNG, 300 dpi) und Anzeigenamen |
| `01_datensatz_check.py` | Schritt 1: Daten einlesen und prüfen (auch doppelte Dateinamen, Ordner gegen Dateiname) |
| `02_schwellenwert.py` | Schritt 2: statische Schwelle SW und mehrstufige Schwelle SWD, Fehlerprofil (FF1) |
| `03_random_forest.py` | Schritt 3: Random Forest und Hybrid, Vorfilter-Variation, 5 Seeds |
| `05_cnn.py` | Schritt 5: 1D-CNN (TensorFlow), auch int8-quantisiert; `--seeds` für die Robustheit |
| `04_vergleich.py` | Schritt 4: Vergleich aller Methoden, Statistik, Bootstrap-Intervalle, Zerlegung, Grenzfälle (FF1, FF2) |
| `06_export.py` | Schritt 6: Export nach C, PC-Prüfung, übersetzte Modellgröße, Auswertung der Board-Messungen (FF3) |
| `07_ereignisse.py` | Schritt 7 (Zusatz): Alarmzeitpunkt und Fehlalarme pro Stunde auf Ereignisebene |
| `firmware/` | Arduino-Sketch und C-Code, siehe `firmware/README.md` |

Die Module ohne Nummer werden nicht direkt gestartet, sie werden von den Skripten benutzt.
Es werden automatisch die Ordner `cache/`, `results/` und `models/` angelegt.
Was in `results/` steht, erklärt `results/UEBERSICHT.md`; Änderungen gegenüber dem Stand vom
16.11.2026 stehen in `results/AENDERUNGEN.md`. Eine Erklärung in einfacher Sprache steht in `VERSTEHEN.md`.

## Einrichten (Linux, einmalig)

```bash
cd ~/PycharmProjects/Abschlussarbeit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Hinweis: Für Python 3.14 gibt es TensorFlow zurzeit nur als Vorabversion (`tensorflow-cpu 2.22.0rc1`).
emlearn braucht unter Python 3.12 und neuer zusätzlich `setuptools` (steht in `requirements.txt`).

Standardmäßig wird der Datensatz im Projektordner unter `SisFall_dataset/` gesucht
(nicht im Git-Repository, siehe `.gitignore`). Ein anderer Ort
geht über die Umgebungsvariable, z. B. `export SISFALL_DIR=/pfad/zu/SisFall_dataset`,
oder direkt in `config.py`.

## Einrichten (Windows, einmalig)

```bat
cd C:\Pfad\zu\sturzerkennung
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Dann in `config.py` die Zeile `SISFALL_DIR = ...` anpassen, zum Beispiel:

```python
SISFALL_DIR = Path(os.environ.get("SISFALL_DIR", r"C:\Users\Andy\Bachelorarbeit\SisFall_dataset"))
```

Gemeint ist der Ordner, in dem die Unterordner `SA01 ... SA23` und `SE01 ... SE15` liegen.
Der Lader sucht auch in Unterordnern, eine Ebene zu hoch ist also kein Problem.

## Ausführen (in dieser Reihenfolge)

```bat
python 01_datensatz_check.py
python 02_schwellenwert.py
python 03_random_forest.py --holdout SA01
python 05_cnn.py
python 05_cnn.py --seeds 43 44 45 46
python 04_vergleich.py
python 06_export.py
python 07_ereignisse.py
```

1. **01** liest beim ersten Mal alle ca. 4500 Dateien (einige Minuten) und legt einen Cache an.
   Danach geht es in Sekunden. Prüfe die Ausgabe: ca. 38 Probanden, Median |a| ungefähr 1 g.
   Mit `--neu` wird der Cache neu erzeugt (nötig, wenn du Filter oder Abtastrate in `config.py` änderst).
2. **02** sucht die Schwellen per LOSO und schreibt die Fehlerrate pro Aktivität.
   Das ist die erste Tabelle für FF1.
   Zusätzlich die mehrstufige Schwelle SWD (Aufprall und Lageänderung), ca. 1 Minute.
3. **03** trainiert pro Proband einen Random Forest (LOSO), dazu 4 weitere Seeds für die
   Robustheit (ca. 10 Minuten, mit `--ohne-robustheit` ca. 2 Minuten). `--holdout SA01` erzeugt
   zusätzlich Modelle ohne SA01 für den Board-Test.
4. **05** trainiert das 1D-CNN (LOSO, ca. 35 Minuten auf 8 Kernen). `--folds 2` für einen schnellen Test.
   `--seeds 43 44 45 46` wiederholt LOSO (nur float) mit den weiteren Seeds wie beim RF
   (ca. 35 Minuten je Seed); Seed 42 wird aus dem Hauptlauf übernommen, zusammen also 5 Seeds.
   Die Hauptergebnisse ändern sich dabei nicht.
5. **04** führt alles zusammen und prüft hart, dass alle Methoden dieselben 4505 Aufnahmen haben.
   `vergleich_heatmap`, `vergleich_zerlegung.txt`, `vergleich_wilcoxon.csv`, `vergleich_bootstrap.csv`,
   `vergleich_robustheit_alle.csv` und `grenzfall_auswertung.csv` sind die zentralen Ergebnisse für FF1 und FF2.
6. **06** exportiert alles nach C, prüft den C-Code auf dem PC gegen Python und bereitet die
   Board-Messungen vor. Die Board-Schritte stehen in `firmware/README.md` (in einem Durchgang:
   `./firmware/board_messung.sh`).
7. **07** spielt die Fensterentscheidungen zeitlich nach: Zeit vom Aufprall bis zum Alarm und
   Fehlalarm-Ereignisse pro Stunde ADL (ca. 3 Minuten, braucht `cache/cnn_fenster_seed42.npz` aus 05 für das CNN).

Zum Schluss den Stand mit Git sichern. `run_info.json` vermerkt je Skript den Commit und ob der
**Code** beim Lauf ungespeicherte Änderungen hatte (Ergebnisdateien zählen nicht mit).

## Hinweis zu den Modellen in `models/`

`rf_acc.pkl` und `rf_acc_gyro.pkl` sind auf **allen** SisFall-Daten trainiert und nur für den
Export auf den Mikrocontroller gedacht. Sie haben jede Aufnahme im Training gesehen und dürfen
**nicht** auf SisFall-Daten bewertet werden. Alle Kennzahlen der Arbeit stammen aus der
LOSO-Auswertung.

Für den Board-Test gibt es Modelle ohne einen Probanden:

```bash
python 03_random_forest.py --holdout SA01 --nur-modelle
```

Das erzeugt `models/rf_acc_ohne_SA01.pkl` und `models/rf_acc_gyro_ohne_SA01.pkl`. Die
Board-Entscheidungen für SA01 lassen sich damit fair mit Python vergleichen.

## Datengrundlage und Datenaufbereitung

Es werden keine eigenen Daten aufgenommen. Grundlage ist der öffentliche Datensatz SisFall
(Sucerquia et al., 2017): 38 Probanden (23 jüngere, 15 ältere), 19 Alltagsaktivitäten (D01 bis D19)
und 15 Sturzarten (F01 bis F15), aufgenommen mit einem an der Hüfte befestigten Sensorknoten
bei 200 Hz. Von den älteren Probanden hat nur einer die Stürze ausgeführt. Bitte die Angaben
mit der Readme-Datei des Datensatzes abgleichen, bevor sie in die Arbeit übernommen werden.

Die Aufbereitung in diesem Projekt ("Datenerstellung"):

1. **Einlesen und Umrechnen**: Beschleunigung des ADXL345 (±16 g, 13 bit) und Gyroskop ITG3200
   (±2000 °/s, 16 bit) aus den Rohwerten nach Formel der Readme. Der zweite Beschleunigungssensor
   (MMA8451Q) wird nicht verwendet.
2. **Filterung**: Butterworth-Tiefpass 4. Ordnung, 5 Hz, **kausal** (nur vergangene Werte),
   damit Python dasselbe rechnet wie später der Mikrocontroller.
3. **Abtastrate**: Reduktion von 200 Hz auf 50 Hz (realistisch für den Cortex-M4 und spart Speicher).
4. **Segmentierung**: Schiebefenster 2 s, Schrittweite 0,5 s.
5. **Labels**: Jede Datei ist entweder Sturz (F) oder ADL (D). Für das Training des Random Forest
   werden bei Sturzaufnahmen nur die Fenster um den Aufprall genommen, bei ADL zufällige Fenster
   plus das Fenster um den größten Peak (bewusste Grenzfälle).
6. **Bewertungseinheit**: die Aufnahme. Alarm, sobald ein Fenster als Sturz erkannt wird.
   So sind Schwellenwert, RF, Hybrid und später CNN auf exakt denselben Testeinheiten vergleichbar.
7. **Validierung**: Leave-One-Subject-Out. Auch die Schwellen der Baseline werden nur auf den
   Trainingsprobanden gewählt, damit es keine Leckage gibt.

## Wie die Forschungsfragen abgedeckt werden

* **FF1**: `sw_fehler_pro_aktivitaet.csv` und `.pdf`: Fehlerrate je Aktivität, getrennt nach FP (ADL)
  und FN (Sturz), zusätzlich nach jung/älter; `beispiele_signale`, `f14_diagnose`.
* **FF2**: `vergleich_aktivitaeten.csv`, `vergleich_heatmap(_ml)`, `vergleich_mcnemar.csv` und
  `vergleich_wilcoxon.csv` (Holm-korrigiert), `vergleich_bootstrap.csv` (Größe der Unterschiede
  mit 95-%-Intervall), `vergleich_robustheit_alle.csv` (RF, Hybrid, CNN über 5 Seeds),
  `vergleich_zerlegung.txt`, `grenzfall_*.csv`, `ereignis_*.csv` (Alarmzeitpunkt, Fehlalarme pro Stunde).
  Das 2x2-Design {Schwellenwert, RF} x {nur Acc, Acc+Gyro} zeigt die vier Einzeleffekte von
  Modell und Gyroskop. SWD ist die faire, stärkere Schwellenwert-Baseline.
* **FF3**: `ff3_messungen.csv` (Flash, RAM, Latenz, Übereinstimmung Board gegen Python),
  `ff3_modellgroessen.csv` (übersetzte Größe, nicht Quelltext), `hybrid_vorfilter.csv`
  (Anteil der RF-Aufrufe im Hybrid).

## Offene Entscheidungen (mit der Betreuerin klären)

* Auswahlkriterium der Schwelle: Balanced Accuracy (Standard) oder F1 (`THRESHOLD_CRITERION`).
* Bewertung pro Aufnahme (jetzt) oder zusätzlich pro Fenster.
* Umgang mit den älteren Probanden, die fast nur ADL haben (Spezifität bei Älteren separat berichten).
* Fensterlänge 2 s, Filter 5 Hz, Zielrate 50 Hz: übernehmen oder variieren.
* Grenzfall-Listen `GRENZFALL_ADL` und `GRENZFALL_STURZ` in `config.py`.
