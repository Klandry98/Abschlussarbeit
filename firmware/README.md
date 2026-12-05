# Firmware für FF3 (Arduino Nano 33 BLE Sense)

Der Sketch `sturz_benchmark/` misst Latenz und Entscheidungen von Schwellenwert (SW),
mehrstufiger Schwelle (SWD), Random Forest (RF) und Hybrid auf **festen Testfenstern** des
Holdout-Probanden (Standard SA01). Es werden keine Sensoren gelesen. Deshalb ist es für den
Benchmark egal, ob das Board Rev1 (LSM9DS1) oder Rev2 (BMI270) ist: Beide nutzen denselben
nRF52840 (Cortex-M4F, 64 MHz) und dieselbe FQBN `arduino:mbed_nano:nano33ble`.

## Dateien

| Datei | Inhalt | erzeugt von |
|---|---|---|
| `sturz_benchmark/sturz_benchmark.ino` | Sketch: Messschleifen, Ausgabe über Serial | von Hand |
| `sturz_benchmark/sturz_merkmale.h` | Merkmale wie `preprocessing.window_features` (float) | von Hand |
| `sturz_benchmark/sturz_schwelle.h` | SW, SWD und Vorfilter in Festkomma (nur Ganzzahlen) | von Hand |
| `sturz_benchmark/sturz_methoden.h` | Auswahl der Methoden per `BUILD_METHODE` / `BUILD_GYRO` | von Hand |
| `sturz_benchmark/sturz_config.h` | Schwellen des LOSO-Folds des Holdout-Probanden | `06_export.py` |
| `sturz_benchmark/rf_acc_model.h`, `rf_acc_gyro_model.h` | Random Forests (emlearn) | `06_export.py` |
| `sturz_benchmark/testdaten.h` | Testfenster und Testaufnahmen (int16) | `06_export.py` |
| `host_test/host_test.c` | derselbe Code auf dem PC, Vergleich mit Python | von Hand |
| `referenz_python.csv`, `testfenster_info.csv`, `testaufnahmen_info.csv` | Python-Referenz und Zuordnung | `06_export.py` |
| `build_all.sh` | ein Build je Methode, Speicherausgabe nach `build_logs/` | von Hand |
| `serial_mitschnitt.py` | serielle Ausgabe bis `ENDE` in eine Datei schreiben (pyserial) | von Hand |
| `board_messung.sh` | alle Board-Schritte in einem Durchgang | von Hand |

## Ablauf

Kurzform, Board per USB angeschlossen (nach Schritt 1 und 2 unten):

```bash
./firmware/board_messung.sh            # oder mit Port: ./firmware/board_messung.sh /dev/ttyACM0
```

Das Skript übersetzt alle Builds, wertet Flash und RAM aus, lädt den Build `alle` hoch, schneidet
die Ausgabe bis `ENDE` mit und vergleicht sie mit Python. Einzelschritte:

```bash
# 1. Modelle ohne SA01 und Header erzeugen (prüft den C-Code automatisch auf dem PC)
python 03_random_forest.py --holdout SA01 --nur-modelle
python 06_export.py

# 2. arduino-cli einrichten (einmalig)
arduino-cli core update-index
arduino-cli core install arduino:mbed_nano

# 3. Speicherbedarf: ein Build je Methode, danach auswerten
./firmware/build_all.sh
python 06_export.py --speicher-logs firmware/build_logs

# 4. Latenz und Entscheidungen: Build "alle" flashen und Ausgabe speichern
arduino-cli board list                      # Port herausfinden, z. B. /dev/ttyACM0
arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:mbed_nano:nano33ble \
    --input-dir firmware/build_out/alle
python firmware/serial_mitschnitt.py /dev/ttyACM0 firmware/serial_alle.txt   # endet bei "ENDE"
python 06_export.py --serial-log firmware/serial_alle.txt
```

Unter Windows statt `build_all.sh` die Befehle aus dem Skript einzeln ausführen. In der
Arduino-IDE geht es auch: `#define BUILD_METHODE` und `#define BUILD_GYRO` oben in
`sturz_methoden.h` setzen und die Speicheranzeige nach "Überprüfen" abschreiben.

## Ergebnisse

* `results/ff3_messungen.csv`: Flash und RAM (Differenz zum leeren Build), Latenz je Fenster
  (Merkmale, Modell, gesamt; bei SWD je Messwert), Übereinstimmung Board gegen Python in %.
* `results/ff3_gleichheit_host.csv`: C-Code auf dem PC gegen Python.
* `results/ff3_gleichheit_board.csv`: Board gegen Python.
* `results/ff3_modellgroessen.csv`: Bäume, Knoten, Tiefe und die **übersetzte** Größe
  (`Flash_Byte`, `RAM_statisch_Byte`); `Quelltext_Byte` ist nur zur Information. Die Spalte
  `Compiler` sagt, womit gemessen wurde: `arm-none-eabi-gcc` aus dem Arduino-Kern (maßgeblich,
  sobald `arduino:mbed_nano` installiert ist; `--speicher-logs` rechnet die Tabelle dann neu) oder
  `gcc` des PCs (nur Näherung). Beim CNN int8 ist es die Größe der .tflite-Datei, ohne die
  Laufzeitbibliothek TensorFlow Lite Micro und ohne Tensor-Arena.

## Hinweise

* Der RAM-Wert von arduino-cli enthält nur globale Variablen. Der Stack (Merkmalsberechnung:
  zwei float-Puffer mit je 100 Werten, ca. 1 KB) kommt hinzu.
* Die Testdaten belegen ca. 500 KB Flash. Sie stecken in jedem Build, auch im leeren, und fallen
  bei der Differenz heraus. Passt der Build `alle` nicht in den Flash, `python 06_export.py
  --zufallsfenster 0` benutzen (nur das Peak-Fenster je Aufnahme).
* SWD arbeitet hier auf einer gespeicherten Aufnahme. Im Dauerbetrieb reicht ein Ringpuffer
  von 5 s (2 s vor und 3 s nach dem Aufprall); die Entscheidung fällt dann 3 s nach dem Aufprall.
