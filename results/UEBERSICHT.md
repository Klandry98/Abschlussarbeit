# Übersicht der Ergebnisdateien

Alle Kennzahlen: LOSO über 38 Probanden, Bewertungseinheit = Aufnahme (4505 Aufnahmen),
sofern nicht anders angegeben. Grafiken liegen jeweils als `.pdf` (für die Arbeit) und `.png` (300 dpi) vor.
FF = Forschungsfrage, "-" = Hilfsdatei ohne eigene Forschungsfrage.

## Datensatz

| Datei | Inhalt | Skript | FF |
|---|---|---|---|
| `datensatz_uebersicht.csv` | Aufnahmen je Aktivität, getrennt nach jung/älter | 01 | - |
| `datensatz_probanden.csv` | ADL- und Sturzaufnahmen je Proband | 01 | - |
| `run_info.json` | Datum, Konfiguration, Paketversionen und Git-Commit je Skript | alle | - |
| `AENDERUNGEN.md` | Änderungen gegenüber dem Stand vom 16.11.2026 mit alten und neuen Zahlen | von Hand | - |

## Schwellenwertverfahren (02)

| Datei | Inhalt | FF |
|---|---|---|
| `predictions_SW_acc.csv`, `predictions_SW_acc_gyro.csv` | Vorhersage je Aufnahme, statische Schwelle | FF1, FF2 |
| `predictions_SWD_acc.csv`, `predictions_SWD_acc_gyro.csv` | Vorhersage je Aufnahme, mehrstufige Schwelle (Aufprall + Lage) | FF2 |
| `sw_kennzahlen.csv`, `swd_kennzahlen.csv` | Gesamtkennzahlen je Variante | FF1, FF2 |
| `sw_fehler_pro_aktivitaet.csv` / `.pdf` | Fehlerrate je Aktivität (ADL: FP, Sturz: FN), auch nach Altersgruppe | **FF1** |
| `swd_fehler_pro_aktivitaet.csv` | dasselbe für SWD | FF2 |
| `sw_gewaehlte_schwellen.csv`, `swd_gewaehlte_schwellen.csv` | gewählte Schwellen je LOSO-Fold | FF1, FF3 |
| `sw_schwellenkurve` | Sensitivität und Spezifität über T_a (beschreibend, alle Daten) mit LOSO-Schwelle | FF1 |
| `beispiele_signale` | Beispielsignale für Grenzfälle (D19, D06, D18, D11, F13, F10) mit Schwellen | FF1 |
| `f14_diagnose.csv` / `.pdf` | warum SW_acc_gyro bei F14 Stürze verpasst | FF1 |

## Random Forest und Hybrid (03)

| Datei | Inhalt | FF |
|---|---|---|
| `predictions_RF_*.csv`, `predictions_HYB_*.csv` | Vorhersage je Aufnahme, Spalte `score` = höchste Fensterwahrscheinlichkeit | FF2 |
| `rf_kennzahlen.csv` | Gesamtkennzahlen, beim Hybrid mit Anteil der RF-Aufrufe | FF2, FF3 |
| `rf_fehler_pro_aktivitaet.csv` | Fehlerrate je Aktivität | FF2 |
| `rf_merkmalswichtigkeit.csv` | mittlere Merkmalswichtigkeit über die Folds | FF2 |
| `hybrid_vorfilter.csv` / `.pdf` | Vorfilter-Perzentil 0 bis 5: verpasste Stürze, Fehlalarme, eingesparte RF-Aufrufe | FF3 |
| `vergleich_robustheit.csv` | Mittelwert und Standardabweichung über 5 Seeds (42 bis 46) | FF2 |
| `vergleich_robustheit_je_seed.csv` | Einzelwerte je Seed | FF2 |

## 1D-CNN (05)

| Datei | Inhalt | FF |
|---|---|---|
| `predictions_CNN_acc.csv`, `predictions_CNN_acc_gyro.csv` | Vorhersage je Aufnahme (float), mit `score` | FF2 |
| `predictions_CNN_*_int8.csv` | dasselbe mit dem int8-quantisierten Modell | FF2, FF3 |
| `cnn_kennzahlen.csv` | Kennzahlen float und int8, Größe der `.tflite`-Datei | FF2, FF3 |
| `cnn_fehler_pro_aktivitaet.csv` | Fehlerrate je Aktivität | FF2 |
| `cnn_architektur.txt` | Schichten, Parameter, Größe des int8-Modells | FF3 |
| `cnn_verlauf.csv` | beste Epoche und Validierungsprobanden je Fold | - |
| `cnn_robustheit.csv`, `cnn_robustheit_je_seed.csv` | LOSO mit 5 Seeds (42 bis 46, nur float), wie beim RF | FF2 |

## Vergleich (04)

| Datei | Inhalt | FF |
|---|---|---|
| `vergleich_gesamt.csv` | Kennzahlen aller Methoden | FF2 |
| `vergleich_gesamt_ki.csv` | 95-%-Intervalle (Wilson) für Sensitivität, Spezifität, Präzision | FF2 |
| `vergleich_aktivitaeten.csv` | Fehlerrate je Aktivität und Methode | FF1, FF2 |
| `vergleich_heatmap` | dieselbe Tabelle als Heatmap (Skala 0 bis 1) | **FF1, FF2** |
| `vergleich_heatmap_ml` | nur RF, Hybrid, CNN (Skala 0 bis 0,15) | FF2 |
| `vergleich_mcnemar.csv` | exakter McNemar-Test je Methodenpaar, mit Holm-Korrektur | **FF2** |
| `vergleich_wilcoxon.csv` | Wilcoxon-Test über die 38 Probanden je Methodenpaar, mit Holm-Korrektur | **FF2** |
| `vergleich_bootstrap.csv` | Unterschied A - B je Methodenpaar (Fehlerrate, Sensitivität, Spezifität, Fehlalarme/h) mit 95-%-Bootstrap-Intervall über Probanden | **FF2** |
| `vergleich_robustheit_alle.csv` | RF, Hybrid und CNN über 5 Seeds: Mittelwert, Std, Min, Max | **FF2** |
| `vergleich_fehlalarme_pro_stunde.csv` | ADL-Aufnahmen mit Fehlalarm je Stunde ADL (Untergrenze) | FF2 |
| `vergleich_zerlegung.txt` / `.csv` | 2x2-Design: Modell- und Sensoreffekte, getrennt nach FP und FN | **FF2** |
| `vergleich_pro_proband.csv` / `.pdf` | Fehlerrate, FP und FN je Proband; Boxplot | FF2 |
| `vergleich_gruppen.csv` | Sensitivität und Spezifität je Altersgruppe (mit Hinweis auf SE06) | FF2 |
| `vergleich_geraetegruppen.csv` | Fehler je Gerätegruppe A, B, C (optional) | FF2 |
| `vergleich_konfusionsmatrizen` | Konfusionsmatrizen aller Methoden | FF2 |
| `vergleich_roc_pr`, `vergleich_auc.csv` | ROC- und Precision-Recall-Kurven für RF und CNN, Arbeitspunkt 0,5 | FF2 |
| `grenzfall_auswertung.csv` | Fehlalarme bzw. verpasste Stürze auf den Grenzfällen aus `config.py` | **FF2** |
| `grenzfall_mcnemar.csv` | McNemar mit Holm nur auf den Grenzfällen | **FF2** |
| `grenzfall_restfehler.csv` | Aufnahmen, die in allen Kernmethoden falsch sind, und neue Fehler des RF | **FF2** |

## Eingebettetes System (06)

| Datei | Inhalt | FF |
|---|---|---|
| `ff3_messungen.csv` | Flash, RAM, Latenz und Übereinstimmung Board gegen Python je Methode (wird nach dem Board-Lauf gefüllt) | **FF3** |
| `ff3_modellgroessen.csv` | Bäume, Knoten, Tiefe; **übersetzte** Größe (Flash, statischer RAM) mit Angabe des Compilers; Quelltextgröße nur zur Information; CNN int8 (.tflite) zum Vergleich | FF3 |
| `ff3_gleichheit_host.csv` | C-Code auf dem PC gegen Python (Holdout SA01) | FF3 |
| `ff3_gleichheit_board.csv` | Board gegen Python (nach dem Board-Lauf) | FF3 |
| `ff3_speicher_builds.csv` | Flash und RAM je Build (nach `build_all.sh`) | FF3 |

## Ereignisebene (07)

| Datei | Inhalt | FF |
|---|---|---|
| `ereignis_fehlalarme_pro_stunde.csv` | Fehlalarm-Ereignisse je Stunde ADL (Sperrzeit 10 s), daneben Aufnahmen mit Fehlalarm je Stunde | FF2 |
| `ereignis_alarmzeitpunkt.csv` | Zeit vom Aufprall bis zum ersten Alarm (Median, Quartile, Anteile vor dem Aufprall, bis 1 s, bis 3 s) | FF2, FF3 |
| `ereignis_je_aufnahme.csv` | je Aufnahme und Methode: Alarmfenster, Ereignisse, erster Alarm, Aufprall | - |
