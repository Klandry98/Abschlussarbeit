# Änderungen an Code und Ergebnissen

Referenz: Lauf vom 16.11.2026, gesichert in `results_v1_2026-11-16/`.

## Phase 1: Fehler korrigiert

### 1.1 Falsch zugeordnete Aufnahmen (SA15/SE15)

| | vorher | nachher |
|---|---|---|
| Proband bestimmt aus | Dateiname | **Ordnername** (Warnung mit Pfad bei Widerspruch) |
| `D17_SE15_R01..R05` im Ordner `SA15/` | als SE15 gezählt | als **SA15** gezählt |
| ADL von SA15 / SE15 | 74 / 63 | **79 / 58** |
| D17 bei SA15 / SE15 | 0 / 10 | **5 / 5** |
| Aufnahmen gesamt | 4505 | 4505 |
| eindeutiger Schlüssel | keiner (Dateiname doppelt) | `recording_id = <Ordner>/<Datei>`, per `assert` geprüft |

* Prüfung: Die 5 Dateien in `SA15/` haben **anderen Inhalt** (andere Prüfsummen und Messwerte)
  als die gleichnamigen in `SE15/`. Es sind eigene Aufnahmen mit falschem Dateinamen.
* `01_datensatz_check.py` meldet doppelte Dateinamen und Widersprüche zwischen Ordner und Dateiname.
* Alle `predictions_*.csv` enthalten jetzt die Spalte `recording_id`.
* Folge für die Kennzahlen: **keine Änderung** (siehe Tabelle unten). Die 5 Aufnahmen werden von
  allen Methoden richtig als ADL erkannt, und die gewählten Schwellen sind dieselben.
* Folge für `datensatz_uebersicht.csv`: Nur die Zeile D17 ändert sich (jung/älter 109/80 → **114/75**,
  gesamt 189). Alle anderen Zeilen sind gleich wie in der Referenz; dort stehen bei den Älteren
  bereits die richtigen Anzahlen.

### 1.2 Zerlegung Modell gegen Sensor

Vorher: "Anteil Modell ca. 83 %, Anteil Sensor ca. 17 %" (gemittelte Effekte).
Nachher: 2x2-Tabelle und alle vier Einzeleffekte, getrennt nach Fehler, FP und FN, ohne Prozentanteile.
Dateien: `vergleich_zerlegung.txt`, neu `vergleich_zerlegung.csv`.

| Effekt (positiv = weniger Fehler) | Fehler | FP | FN |
|---|---|---|---|
| Modell bei Acc (SW_acc - RF_acc) | 521 | 410 | 111 |
| Modell bei Acc+Gyro (SW_acc_gyro - RF_acc_gyro) | 340 | 180 | 160 |
| Sensor beim Schwellenwert (SW_acc - SW_acc_gyro) | 178 | 233 | -55 |
| Sensor beim RF (RF_acc - RF_acc_gyro) | -3 | 3 | -6 |
| Interaktion | 181 | 230 | -49 |

Beim Schwellenwert senkt das Gyroskop die Fehlalarme, erhöht aber die verpassten Stürze.
Beim RF bringt das Gyroskop nichts.

### 1.3 Statistik

* `vergleich_mcnemar.csv`: neue Spalten `p_Holm` und `signifikant_Holm` (α = 0,05, `config.ALPHA`).
* Neu `vergleich_wilcoxon.csv`: Wilcoxon-Vorzeichen-Rang-Test über 38 Probanden (Fehlerrate je Proband), Holm-korrigiert.

| Paar | McNemar p | McNemar p_Holm | Wilcoxon p | Wilcoxon p_Holm |
|---|---|---|---|---|
| SW_acc gegen RF_acc | 1,4e-129 | 1,8e-128 | 4,1e-7 | 5,2e-6 |
| RF_acc gegen RF_acc_gyro | 0,74 | 0,87 | 0,57 | 1 |
| RF_acc gegen HYB_acc | 0,035 | 0,14 | 0,33 | 1 |
| RF_acc_gyro gegen HYB_acc_gyro | 0,0013 | **0,0079** | 0,17 | 1 |

Achtung: RF_acc_gyro gegen HYB_acc_gyro ist nach McNemar signifikant (Aufnahmen gepoolt),
über die Probanden aber nicht. Die beiden Tests messen Verschiedenes; in der Arbeit beide nennen.

**Stand nach Phase 2:** Mit SWD und CNN gibt es 10 Methoden (ohne int8) und damit 45 Paare in der
Holm-Familie statt 15. Die Holm-Werte oben gelten für 15 Paare. Mit 45 Paaren: SW_acc gegen RF_acc
McNemar p_Holm 6,1e-128, Wilcoxon p_Holm 1,7e-5; RF_acc_gyro gegen HYB_acc_gyro McNemar
p_Holm 0,037 (weiterhin signifikant), Wilcoxon p_Holm 1. Die int8-Varianten sind nicht in der
Testfamilie (sie sind eine Prüfung der Quantisierung, keine eigene Methode).

### 1.4 Konfidenzintervalle

Neu `vergleich_gesamt_ki.csv`: 95-%-Intervalle nach Wilson (selbst implementiert in
`evaluation.wilson_interval`) für Sensitivität, Spezifität und Präzision.

### 1.5 Grafiken

* Alle Grafiken als PDF und PNG (300 dpi), gemeinsame Funktion `plotting.save_figure`.
* Anzeigenamen zentral in `config.METHOD_DISPLAY_NAMES`.
* `vergleich_heatmap`: vollständige Aktivitätsnamen; neu `vergleich_heatmap_ml` (RF, Hybrid, CNN, Skala 0 bis 0,15).
* `sw_schwellenkurve`: Fußnote "beschreibend, alle Daten", gewählte LOSO-Schwelle als Linie
  (alle 38 Folds wählen 2,3 g, deshalb hat der Bereich Min. bis Max. die Breite null).
* `beispiele_signale` wiederhergestellt (D19, D06, D18, D11, F13, F10 mit Schwellen).

### 1.6 Modelle

* Hinweis in Code, README und in jeder `.pkl` (Feld `hinweis`): Endmodelle auf allen Daten, nicht auf SisFall bewerten.
* Neu: `python 03_random_forest.py --holdout SA01 [--nur-modelle]` erzeugt `models/rf_*_ohne_SA01.pkl`.
  Der Vorfilter dieser Modelle kommt ebenfalls nur aus den Trainingsprobanden.

### Weitere Änderungen

* `04_vergleich.py`: harte Prüfung statt stillem Merge (Abbruch bei fehlenden, doppelten,
  zusätzlichen oder anders sortierten Aufnahmen und bei falschen Labels).
* `results/run_info.json`: Datum, Konfiguration, Paketversionen und Git-Commit je Skript.
* `03_random_forest.py`: zusätzliche Sicherheitsprüfung, dass kein Trainingsfenster vom Testprobanden stammt.

### Kennzahlen nach Phase 1 gegen Referenz

| Methode | TP | TN | FP | FN | Fehler | Änderung |
|---|---|---|---|---|---|---|
| SW_acc | 1681 | 2254 | 453 | 117 | 570 | keine |
| SW_acc_gyro | 1626 | 2487 | 220 | 172 | 392 | keine |
| RF_acc | 1792 | 2664 | 43 | 6 | 49 | keine |
| RF_acc_gyro | 1786 | 2667 | 40 | 12 | 52 | keine |
| HYB_acc | 1775 | 2670 | 37 | 23 | 60 | keine |
| HYB_acc_gyro | 1770 | 2669 | 38 | 28 | 66 | keine |

## Phase 2: neue Auswertungen

### 2.1 Mehrstufige Schwelle SWD (neu)

Aufprall (|a| >= T_a, optional |w| >= T_w um den Aufprall), danach Lageänderung >= T_tilt
(mittlerer a-Vektor in [t-2 s, t-1 s] gegen [t+1 s, t+3 s]), optional freier Fall vorher.
Raster: T_a 1,2 bis 6,0 g, T_w 0 bis 480 °/s, T_tilt 0 bis 90 Grad, T_ff aus/0,4 bis 0,8 g.
Auswahl je Fold nur auf den Trainingsprobanden (balancierte Genauigkeit).

| Methode | TP | TN | FP | FN | Fehler | Bal. Gen. |
|---|---|---|---|---|---|---|
| SWD_acc | 1775 | 2663 | 44 | 23 | 67 | 0,985 |
| SWD_acc_gyro | 1774 | 2663 | 44 | 24 | 68 | 0,985 |

* Gewählt (Median der Folds): T_a 1,7 g, T_tilt 40 Grad, T_w 80 °/s (Gyro-Variante). Freier Fall in keinem Fold gewählt.
* Liegende ADL (Protokollrisiko): Fehlalarmrate D12 0 %, D13 0,8 %, **D14 7,4 %**.
* Gegen SWD ist kein ML-Verfahren nach Holm signifikant besser (SWD_acc gegen RF_acc: McNemar
  p = 0,06 / p_Holm = 1, Wilcoxon p = 0,03 / p_Holm = 0,72).

### 2.2 1D-CNN (neu, `05_cnn.py`)

3 Faltungsschichten (16, 32, 32 Filter), 6497 bzw. 6737 Parameter, int8-TFLite 17432 bzw. 17672 Byte.
Early Stopping auf 3 zufälligen Trainingsprobanden je Fold. Eingang je Kanal normiert
(Mittelwert und Std nur aus dem Training), damit die int8-Quantisierung die Beschleunigung nicht
verliert (ohne diese Normierung verpasste CNN_acc_gyro_int8 im Testlauf 15 statt 1 Sturz).

| Methode | TP | TN | FP | FN | Fehler |
|---|---|---|---|---|---|
| CNN_acc | 1793 | 2637 | 70 | 5 | 75 |
| CNN_acc_gyro | 1797 | 2643 | 64 | 1 | 65 |
| CNN_acc_int8 | 1792 | 2634 | 73 | 6 | 79 |
| CNN_acc_gyro_int8 | 1797 | 2641 | 66 | 1 | 67 |

Laufzeit ca. 33 Minuten (38 Folds, 8 CPU-Kerne). Zwei vollständige Läufe ergaben identische Vorhersagen.

### 2.3 Export und Firmware (neu, `06_export.py`, `firmware/`)

* RF mit emlearn (inline, float, Blätter mit 8-bit-Anteilen wie predict_proba): 50 Bäume,
  8720 bzw. 8594 Knoten, Tiefe 10. Header 856 bzw. 840 KB **Quelltext**; übersetzt ca. 101 bzw.
  100 KiB Flash (siehe Phase 4, `ff3_modellgroessen.csv`).
* Merkmale in C (float), SW, SWD und Vorfilter in Festkomma (quadrierte Schwellen, cos² als Q12).
* Holdout SA01: Das Modell ohne SA01 ist identisch mit dem LOSO-Modell des Folds SA01 (score-Abweichung 0,0000).
* C-Code auf dem PC (gcc) gegen Python: **100 % Übereinstimmung** bei allen 8 Methoden
  (308 Testfenster, 11 Testaufnahmen), p weicht höchstens um 0,0013 ab.
* Board-Messungen (Flash, RAM, Latenz) stehen noch aus.

### 2.4 Robustheit

5 Seeds (42 bis 46), Fehler Mittelwert ± Std: RF_acc 47,4 ± 3,3; RF_acc_gyro 49,4 ± 2,1;
HYB_acc 60,0 ± 1,9; HYB_acc_gyro 63,4 ± 2,1. Neu: `vergleich_pro_proband.csv` mit Boxplot.

### 2.5 Grenzfälle

Grenzfall-ADL D03, D04, D06, D11, D18, D19 (Fehlalarme) und Grenzfall-Stürze F10, F13, F14 (verpasst):

| Methode | Fehlalarme Grenzfall-ADL | verpasste Grenzfall-Stürze |
|---|---|---|
| SW_acc | 433 | 51 |
| SW_acc_gyro | 203 | 121 |
| SWD_acc | 25 | 10 |
| RF_acc | 28 | 6 |
| HYB_acc | 28 | 12 |
| CNN_acc | 46 | 0 |
| CNN_acc_gyro | 24 | 0 |

Restfehler (falsch in allen 6 Ausgangsmethoden): 17 (D18 6, D11 3, D06 2, F10 3, F13 3), wie im Audit.
Neue Fehler des RF gegenüber SW: vor allem D14 (9 bzw. 8) und D13 (5).

### 2.6 F14

SW_acc_gyro verpasst 72 von 120 F14-Stürzen (alle jung), SW_acc 6. Bei allen 72 bleibt max |w|
in der ganzen Aufnahme unter 160 °/s; max |a| erreicht 2,0 g in 70 von 72 Fällen. Die verpassten
Fälle häufen sich bei SA14 bis SA23 (43 von 72), also in der Gerätegruppe C. Ob das am Gerät
oder an den Probanden liegt, lässt sich mit diesen Daten nicht trennen.

### 2.7 Hybrid-Vorfilter

| Perzentil | Vorfilter (Median) | FN HYB_acc | FP HYB_acc | eingesparte RF-Aufrufe |
|---|---|---|---|---|
| 0 | 1,47 g | 6 | 43 | 70,1 % |
| 0,5 | 1,67 g | 10 | 39 | 78,0 % |
| 1 (Haupt) | 1,77 g | 23 | 37 | 79,7 % |
| 2 | 1,90 g | 37 | 31 | 81,4 % |
| 5 | 2,21 g | 91 | 26 | 85,1 % |

### 2.8 bis 2.10

* `score` (höchste Fensterwahrscheinlichkeit) in den predictions von RF, Hybrid und CNN; ROC-AUC
  RF_acc 0,9997, CNN_acc 0,9984. ROC/PR-Kurven nur für RF und CNN (beim Hybrid ist der score bei
  geschlossenem Vorfilter 0).
* Konfusionsmatrizen aller Methoden in einer Grafik.
* Altersgruppen: Stürze der Älteren nur von SE06 (75 Aufnahmen); D06, D13, D18, D19 bei den Älteren
  nur von SE06. Sensitivität bei den Älteren deshalb nicht verallgemeinerbar (z. B. RF_acc 0,933, SWD_acc 0,880).
* Optional umgesetzt: Gerätegruppen A, B, C (`vergleich_geraetegruppen.csv`).
* Fehlalarme pro Stunde: zunächst je Aufnahme in 04 (Untergrenze), auf Ereignisebene in Phase 4.

## Phase 3: Abschluss

Pipeline 01, 02, 03 (--holdout SA01), 05, 04, 06 vollständig neu gelaufen, alle Prüfungen bestanden.
Die Kennzahlen der 6 Ausgangsmethoden sind unverändert gegenüber der Referenz.
