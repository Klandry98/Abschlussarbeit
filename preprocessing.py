"""
preprocessing.py - Vorverarbeitung und Merkmalsextraktion.

Zweck:
    Werkzeuge, um aus den Rohsignalen etwas Auswertbares zu machen:
      - Tiefpassfilter und Heruntertasten (wird beim Einlesen benutzt)
      - Betrag (Länge) des Beschleunigungs- und Drehratenvektors
      - Schiebefenster: das Signal in überlappende 2-s-Stücke schneiden
      - Merkmale (Kennzahlen) pro Fenster für den Random Forest

Wie passt die Datei ins Projekt?
    Wird nicht direkt gestartet. sisfall_loader.py benutzt die Filterfunktionen,
    01 bis 03 benutzen die Fenster- und Merkmalsfunktionen.

Bewusst KAUSAL gefiltert (nur vergangene Werte werden benutzt), damit die
Python-Ergebnisse dem späteren Verhalten auf dem Mikrocontroller entsprechen.
Der Mikrocontroller kennt die Zukunft ja auch nicht.

Python-Hinweis zu Array-Formen:
    Ein Signal hat die Form (n x 6): n Zeitpunkte, 6 Kanäle.
    Viele Fenster auf einmal haben die Form (k x win x 6):
    k Fenster, jeweils win Zeitpunkte, 6 Kanäle.
    "axis=1" bei mean/max usw. heißt: entlang der Zeit innerhalb jedes Fensters rechnen.
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

import config


# ---------------------------------------------------------------------------
# Filter und Abtastrate
# ---------------------------------------------------------------------------
def lowpass_causal(signal, fs, cutoff_hz, order=4):
    """
    Kausaler Butterworth-Tiefpass: lässt langsame Bewegungen durch, dämpft schnelles Rauschen.

    Parameter:
        signal:    Array (n x Kanäle).
        fs:        Abtastrate des Signals in Hz.
        cutoff_hz: Grenzfrequenz in Hz.
        order:     Filterordnung.

    Rückgabe:
        Gefiltertes Array mit derselben Form wie signal.
    """
    # Filterkoeffizienten berechnen. Die Grenzfrequenz wird relativ zur halben
    # Abtastrate (Nyquist-Frequenz) angegeben. "sos" = numerisch stabile Form.
    sos = butter(order, cutoff_hz / (fs / 2), btype="low", output="sos")

    # Startzustand des Filters so setzen, als hätte das Signal schon immer den
    # ersten Messwert gehabt. Sonst "schwingt" der Filter am Anfang ein und
    # erzeugt einen künstlichen Peak, der wie ein Sturz aussehen könnte.
    initial_state = sosfilt_zi(sos)                                     # (n_sections, 2)
    # [:, :, None] fügt eine Achse hinzu, damit für jeden Kanal ein eigener
    # Startzustand entsteht (numpy-"Broadcasting": Formen werden passend gestreckt).
    initial_state = initial_state[:, :, None] * signal[0][None, None, :]

    # sosfilt gibt (gefiltertes Signal, Endzustand) zurück; "_" = Wert wird nicht gebraucht.
    filtered, _ = sosfilt(sos, signal, axis=0, zi=initial_state)
    return filtered


def downsample(signal, fs_in, fs_out):
    """
    Reduziert die Abtastrate, indem nur jeder k-te Wert behalten wird.

    Zulässig, weil vorher auf 5 Hz tiefpassgefiltert wurde (weit unter 25 Hz,
    der Hälfte der neuen Rate).

    Parameter:
        signal: Array (n x Kanäle).
        fs_in:  alte Abtastrate in Hz (z. B. 200).
        fs_out: neue Abtastrate in Hz (z. B. 50).

    Rückgabe:
        Array mit ca. n * fs_out / fs_in Zeilen.
    """
    factor = int(round(fs_in / fs_out))   # 200 / 50 = 4 -> jeden 4. Wert behalten
    # [::factor] heißt: von Anfang bis Ende in Schritten von "factor".
    return signal[::factor]


# ---------------------------------------------------------------------------
# Beträge und Fenster
# ---------------------------------------------------------------------------
def acc_magnitude(signal):
    """
    Betrag der Beschleunigung |a| = Wurzel(ax² + ay² + az²) für jeden Zeitpunkt.

    Der Betrag hängt nicht davon ab, wie der Sensor gedreht ist. In Ruhe ist er ca. 1 g.

    Parameter:
        signal: Array (n x 6).

    Rückgabe:
        Array (n,) mit |a| in g.
    """
    return np.linalg.norm(signal[:, 0:3], axis=1)


def gyro_magnitude(signal):
    """
    Betrag der Drehrate |w| = Wurzel(wx² + wy² + wz²) für jeden Zeitpunkt.

    Parameter:
        signal: Array (n x 6).

    Rückgabe:
        Array (n,) mit |w| in deg/s.
    """
    return np.linalg.norm(signal[:, 3:6], axis=1)


def window_params():
    """
    Rechnet Fensterlänge und Schrittweite von Sekunden in Anzahl Messwerte um.

    Rückgabe:
        (window_len, step_len), bei 50 Hz: (100, 25).
    """
    window_len = int(round(config.WINDOW_S * config.FS))
    step_len = int(round(config.STEP_S * config.FS))
    return window_len, step_len


def sliding_starts(n_samples, window_len, step_len):
    """
    Startindizes aller Schiebefenster einer Aufnahme.

    Parameter:
        n_samples:  Länge der Aufnahme (Anzahl Messwerte).
        window_len: Fensterlänge (Anzahl Messwerte).
        step_len:   Schrittweite (Anzahl Messwerte).

    Rückgabe:
        Array mit Startindizes, z. B. [0, 25, 50, ...].
        Ist die Aufnahme kürzer als ein Fenster, gibt es genau ein Fenster ab 0.
    """
    if n_samples <= window_len:
        return np.array([0])
    # np.arange(start, stop, schritt) erzeugt 0, step, 2*step, ... (stop ist nicht dabei)
    return np.arange(0, n_samples - window_len + 1, step_len)


def make_windows(signal, starts, window_len):
    """
    Schneidet mehrere Fenster auf einmal aus einem Signal.

    Parameter:
        signal:     Array (n x Kanäle).
        starts:     Startindizes der Fenster.
        window_len: Fensterlänge (Anzahl Messwerte).

    Rückgabe:
        Array (k x window_len x Kanäle), k = Anzahl Startindizes.
        Ist das Signal zu kurz, wird am Ende mit dem letzten Wert aufgefüllt.
    """
    if len(signal) < window_len:
        # Letzte Zeile so oft wiederholen, bis das Signal ein ganzes Fenster lang ist.
        padding = np.repeat(signal[-1:], window_len - len(signal), axis=0)
        signal = np.vstack([signal, padding])

    # Index-Tabelle bauen: Zeile i enthält start_i, start_i+1, ..., start_i+window_len-1.
    # Damit holt signal[indices] alle Fenster in einem Schritt (schneller als eine Schleife).
    indices = np.asarray(starts)[:, None] + np.arange(window_len)[None, :]
    # Sicherheitshalber auf gültige Indizes begrenzen (nicht über das Ende hinaus).
    indices = np.clip(indices, 0, len(signal) - 1)
    return signal[indices]


def peak_window_starts(n_samples, peak_index, window_len,
                       relative_positions=(0.25, 0.375, 0.5, 0.625, 0.75)):
    """
    Fensteranfänge so wählen, dass der Peak an verschiedenen Stellen im Fenster liegt.

    Damit lernt der Random Forest den Aufprall, egal ob er am Anfang, in der
    Mitte oder am Ende eines Fensters auftaucht.

    Parameter:
        n_samples:          Länge der Aufnahme.
        peak_index:         Index des Peaks (z. B. größtes |a|).
        window_len:         Fensterlänge.
        relative_positions: Wo im Fenster der Peak liegen soll (0 = Anfang, 1 = Ende).

    Rückgabe:
        Array mit Startindizes, begrenzt auf den gültigen Bereich.
    """
    starts = [int(peak_index - position * window_len) for position in relative_positions]
    # Startindex darf nicht negativ sein und das Fenster nicht über das Ende hinausgehen.
    return np.clip(np.array(starts), 0, max(n_samples - window_len, 0))


def training_window_starts(n_samples, peak_index, is_fall, all_starts, rng):
    """
    Wählt die Trainingsfenster einer Aufnahme aus (gemeinsam für Random Forest und CNN).

    Stürze: 5 Fenster um den Aufprall-Peak (Peak an 25 bis 75 % der Fensterlänge).
    ADL:    zufällige Schiebefenster (höchstens config.ADL_WINDOWS_PER_RECORDING)
            plus das Fenster mit dem größten Peak in der Mitte. Das ist genau der
            Grenzfall, den ein Schwellenwert falsch macht.

    Parameter:
        n_samples:  Länge der Aufnahme.
        peak_index: Index des größten |a|.
        is_fall:    True/1 bei Sturzaufnahmen.
        all_starts: alle Startindizes der Schiebefenster (aus sliding_starts).
        rng:        Zufallsgenerator (numpy), damit die Auswahl reproduzierbar ist.

    Rückgabe:
        Array der Startindizes der Trainingsfenster.
    """
    window_len, _ = window_params()
    if is_fall:
        return peak_window_starts(n_samples, peak_index, window_len)
    n_random = min(config.ADL_WINDOWS_PER_RECORDING, len(all_starts))
    random_starts = rng.choice(all_starts, size=n_random, replace=False)
    peak_start = peak_window_starts(n_samples, peak_index, window_len, (0.5,))
    return np.concatenate([random_starts, peak_start])


# ---------------------------------------------------------------------------
# Merkmale für Random Forest (pro Fenster, vektorisiert = alle Fenster auf einmal)
# ---------------------------------------------------------------------------
# Namen der Merkmale in genau der Reihenfolge, in der window_features sie berechnet.
# a = Betrag Beschleunigung, ax/ay/az = einzelne Achsen, w = Betrag Drehrate.
ACC_FEATURES = [
    "a_mean", "a_std", "a_min", "a_max", "a_range", "a_jerk_max",
    "ax_mean", "ay_mean", "az_mean", "ax_std", "ay_std", "az_std",
    "tilt_change_deg",
]
GYRO_FEATURES = [
    "w_mean", "w_std", "w_max", "wx_std", "wy_std", "wz_std", "w_integral_deg",
]


def feature_names(use_gyro):
    """
    Liste der Merkmalsnamen.

    Parameter:
        use_gyro: True = Beschleunigungs- und Gyro-Merkmale, False = nur Beschleunigung.

    Rückgabe:
        Liste von Strings (13 bzw. 20 Namen).
    """
    # "+" hängt zwei Listen aneinander. "A if Bedingung else B" ist eine Kurzform von if/else.
    return ACC_FEATURES + (GYRO_FEATURES if use_gyro else [])


def window_features(windows, use_gyro, fs=None):
    """
    Berechnet die Merkmale für viele Fenster gleichzeitig.

    Parameter:
        windows:  Array (k x window_len x 6) aus make_windows.
        use_gyro: True = zusätzlich die 7 Gyro-Merkmale berechnen.
        fs:       Abtastrate in Hz; None = config.FS.

    Rückgabe:
        Array (k x n_features), eine Zeile pro Fenster, Spalten wie feature_names(use_gyro).
    """
    fs = fs or config.FS
    acc = windows[:, :, 0:3]                    # (k x win x 3)
    acc_mag = np.linalg.norm(acc, axis=2)       # (k x win) Betrag |a|

    # Lageänderung (Kippwinkel): mittlere Beschleunigungsrichtung im ersten und
    # im letzten Viertel des Fensters vergleichen. Nach einem Sturz liegt man
    # meist, die Schwerkraft zeigt dann in eine andere Richtung als vorher.
    quarter = max(windows.shape[1] // 4, 1)     # // = ganzzahlige Division
    direction_start = acc[:, :quarter].mean(axis=1)
    direction_end = acc[:, -quarter:].mean(axis=1)
    # Winkel zwischen zwei Vektoren über das Skalarprodukt: cos(winkel) = (v1·v2) / (|v1|·|v2|).
    # + 1e-9 verhindert eine Division durch 0.
    cos_angle = np.sum(direction_start * direction_end, axis=1) / (
        np.linalg.norm(direction_start, axis=1) * np.linalg.norm(direction_end, axis=1) + 1e-9)
    # clip auf [-1, 1], weil Rundungsfehler sonst arccos ungültig machen könnten.
    tilt_change_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))

    # .mean(1) ist dasselbe wie .mean(axis=1): Mittelwert über die Zeit je Fenster.
    features = [
        acc_mag.mean(1), acc_mag.std(1), acc_mag.min(1), acc_mag.max(1),
        acc_mag.max(1) - acc_mag.min(1),
        # "Ruck" (jerk): größte Änderung von |a| zwischen zwei Messwerten, in g pro Sekunde.
        np.abs(np.diff(acc_mag, axis=1)).max(1) * fs,
        acc[:, :, 0].mean(1), acc[:, :, 1].mean(1), acc[:, :, 2].mean(1),
        acc[:, :, 0].std(1), acc[:, :, 1].std(1), acc[:, :, 2].std(1),
        tilt_change_deg,
    ]
    if use_gyro:
        gyro = windows[:, :, 3:6]
        gyro_mag = np.linalg.norm(gyro, axis=2)
        # "+=" hängt bei Listen weitere Einträge an.
        features += [
            gyro_mag.mean(1), gyro_mag.std(1), gyro_mag.max(1),
            gyro[:, :, 0].std(1), gyro[:, :, 1].std(1), gyro[:, :, 2].std(1),
            # Summe der Drehrate / fs = ungefähr der gesamte Drehwinkel im Fenster (in Grad).
            gyro_mag.sum(1) / fs,
        ]
    # column_stack stellt die einzelnen Merkmale als Spalten nebeneinander -> (k x n_features).
    return np.column_stack(features).astype(np.float32)
