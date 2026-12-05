"""
serial_mitschnitt.py - Speichert die Ausgabe des Sketches sturz_benchmark bis zur Zeile "ENDE".

Zweck:
    Ersetzt "arduino-cli monitor ... | tee", bei dem man selbst auf "ENDE" warten und mit
    Strg+C abbrechen muss. Das Skript öffnet den Port (das startet die Messung, weil der
    Sketch auf den seriellen Monitor wartet), schreibt jede Zeile in die Datei und hört
    bei "ENDE" von selbst auf.

Aufruf:
    python firmware/serial_mitschnitt.py /dev/ttyACM0 firmware/serial_alle.txt
    (Windows: COM3 statt /dev/ttyACM0)

Braucht pyserial (pip install pyserial, steht in requirements.txt).
"""
import argparse
import sys
import time

import serial


def open_port(port, baudrate, wait_s):
    """Öffnet den Port; nach dem Hochladen startet das Board neu, deshalb mehrere Versuche."""
    deadline = time.time() + wait_s
    while True:
        try:
            return serial.Serial(port, baudrate, timeout=1)
        except serial.SerialException:
            if time.time() > deadline:
                raise
            time.sleep(0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port", help="z. B. /dev/ttyACM0 oder COM3")
    parser.add_argument("datei", help="Zieldatei, z. B. firmware/serial_alle.txt")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--max-minuten", type=float, default=30, help="Abbruch, falls ENDE nicht kommt")
    args = parser.parse_args()

    connection = open_port(args.port, args.baud, wait_s=20)
    connection.dtr = True   # der Sketch wartet mit "while (!Serial)" auf diese Leitung
    deadline = time.time() + 60 * args.max_minuten
    n_lines = 0
    with open(args.datei, "w", encoding="utf-8") as output:
        while time.time() < deadline:
            line = connection.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            output.write(line + "\n")
            output.flush()
            n_lines += 1
            if line.startswith(("START", "L,", "R,")):
                print(line)   # Fortschritt: Kopfzeile und Latenzen anzeigen
            if line == "ENDE":
                print(f"{n_lines} Zeilen gespeichert in {args.datei}")
                return
    sys.exit(f"Abbruch: kein ENDE nach {args.max_minuten} min ({n_lines} Zeilen in {args.datei}).")


if __name__ == "__main__":
    main()
