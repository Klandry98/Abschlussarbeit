#!/usr/bin/env bash
# board_messung.sh - Komplette FF3-Messung auf dem Arduino Nano 33 BLE Sense in einem Durchgang.
#
#   1. alle Builds übersetzen (build_all.sh) und Flash/RAM auswerten
#   2. Build "alle" hochladen
#   3. serielle Ausgabe bis "ENDE" mitschneiden (serial_mitschnitt.py)
#   4. Entscheidungen Board gegen Python vergleichen und Latenzen eintragen
#
# Aufruf (aus dem Projektordner, Board per USB angeschlossen):
#   ./firmware/board_messung.sh                 Port wird automatisch gesucht
#   ./firmware/board_messung.sh /dev/ttyACM0    Port selbst angeben
#
# Voraussetzung: python 06_export.py ist gelaufen (Header vorhanden), arduino-cli installiert,
# pyserial installiert (pip install -r requirements.txt).
set -euo pipefail
cd "$(dirname "$0")/.."
FQBN="${FQBN:-arduino:mbed_nano:nano33ble}"
PYTHON="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"

if ! arduino-cli core list | grep -q "arduino:mbed_nano"; then
    echo "=== Arduino-Kern arduino:mbed_nano installieren ==="
    arduino-cli core update-index
    arduino-cli core install arduino:mbed_nano
fi

PORT="${1:-}"
if [ -z "$PORT" ]; then
    PORT=$(arduino-cli board list | awk '/nano33ble|Nano 33 BLE/ {print $1; exit}')
fi
if [ -z "$PORT" ]; then
    echo "Kein Nano 33 BLE gefunden. Port angeben: $0 /dev/ttyACM0" >&2
    arduino-cli board list >&2
    exit 1
fi
echo "Board an $PORT"

echo "=== 1. Builds und Speicher ==="
./firmware/build_all.sh
"$PYTHON" 06_export.py --speicher-logs firmware/build_logs

echo "=== 2. Build 'alle' hochladen ==="
arduino-cli upload -p "$PORT" --fqbn "$FQBN" --input-dir firmware/build_out/alle
sleep 3   # das Board startet nach dem Hochladen neu

echo "=== 3. Serielle Ausgabe mitschneiden (dauert einige Minuten) ==="
"$PYTHON" firmware/serial_mitschnitt.py "$PORT" firmware/serial_alle.txt

echo "=== 4. Auswertung ==="
"$PYTHON" 06_export.py --serial-log firmware/serial_alle.txt
echo "Fertig: results/ff3_messungen.csv, ff3_gleichheit_board.csv, ff3_speicher_builds.csv, ff3_modellgroessen.csv"
