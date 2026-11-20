#!/usr/bin/env bash
# build_all.sh - Übersetzt den Sketch einmal je Methode und speichert die Speicherausgabe.
#
# Ergebnis: firmware/build_logs/<build>.txt, auswerten mit
#   python 06_export.py --speicher-logs firmware/build_logs
#
# Voraussetzung: arduino-cli mit dem Kern arduino:mbed_nano (siehe firmware/README.md).
set -euo pipefail
cd "$(dirname "$0")"
FQBN="${FQBN:-arduino:mbed_nano:nano33ble}"
mkdir -p build_logs

# Name  BUILD_METHODE  BUILD_GYRO  (muss zu BUILDS in 06_export.py passen)
BUILDS="leer:0:0 sw_acc:1:0 sw_acc_gyro:1:1 swd_acc:2:0 swd_acc_gyro:2:1
rf_acc:3:0 rf_acc_gyro:3:1 hyb_acc:4:0 hyb_acc_gyro:4:1 alle:9:2"

for entry in $BUILDS; do
    IFS=: read -r name methode gyro <<< "$entry"
    echo "=== Build $name (BUILD_METHODE=$methode, BUILD_GYRO=$gyro) ==="
    flags="-DBUILD_METHODE=$methode -DBUILD_GYRO=$gyro"
    arduino-cli compile --fqbn "$FQBN" \
        --build-property "compiler.cpp.extra_flags=$flags" \
        --build-property "compiler.c.extra_flags=$flags" \
        --output-dir "build_out/$name" \
        sturz_benchmark 2>&1 | tee "build_logs/$name.txt"
done
