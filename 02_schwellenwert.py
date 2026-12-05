"""
02_schwellenwert.py - Schritt 2: Schwellenwert-Baseline (Methode 1) und Fehlerprofil pro Aktivität (FF1).

Zweck:
    Das einfachste Verfahren zur Sturzerkennung: Alarm, sobald die Beschleunigung
    (und optional die Drehrate) eine feste Schwelle überschreitet. Es dient als
    Vergleichsbasis ("Baseline") für den Random Forest.

Wie passt die Datei ins Projekt?
    Braucht den Cache aus 01. Schreibt predictions_SW_*.csv, die 04 einliest.

Varianten:
    SW_acc       Alarm, wenn in einem Fenster max |a| >= T_a
    SW_acc_gyro  Alarm, wenn im SELBEN Fenster max |a| >= T_a UND max |w| >= T_w
    SWD_acc      mehrstufig: Aufprall |a| >= T_a, danach Lage um mindestens T_tilt gekippt,
                 optional vorher freier Fall (min |a| < T_ff); Details in config.py
    SWD_acc_gyro wie SWD_acc, zusätzlich max |w| um den Aufprall >= T_w

Die Schwellen werden NICHT von Hand gesetzt, sondern per LOSO gewählt
(Leave-One-Subject-Out = "einen Probanden weglassen"):
Für jeden Testprobanden wird auf allen ANDEREN Probanden die beste Schwelle
(Kriterium: config.THRESHOLD_CRITERION) aus einem Raster gesucht und dann
auf den Testprobanden angewendet. Der Testproband hat die Schwelle also nie
"gesehen". Damit ist die Baseline fair und ohne Leckage.

Ergebnisse in results/:
    predictions_SW_acc.csv, predictions_SW_acc_gyro.csv
    sw_fehler_pro_aktivitaet.csv        <- Tabelle für FF1
    sw_gewaehlte_schwellen.csv          <- gewählte Schwelle je LOSO-Fold
    predictions_SWD_acc.csv, predictions_SWD_acc_gyro.csv  <- mehrstufige Schwelle
    swd_gewaehlte_schwellen.csv, swd_fehler_pro_aktivitaet.csv, swd_kennzahlen.csv
    sw_kennzahlen.csv                   <- Gesamtkennzahlen je Variante
    sw_fehler_pro_aktivitaet.pdf/.png
    sw_schwellenkurve.pdf/.png          <- Sensitivität/Spezifität über T_a (beschreibend)
    beispiele_signale.pdf/.png          <- typische Grenzfälle mit eingezeichneten Schwellen
    f14_diagnose.csv, f14_diagnose.pdf/.png <- warum SW_acc_gyro bei F14 Stürze verpasst
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluation import metrics, per_activity_table, print_metrics, save_predictions, write_run_info
from plotting import display_name, save_figure
# Klammern erlauben, einen langen Import über mehrere Zeilen zu schreiben.
from preprocessing import (acc_magnitude, gyro_magnitude, make_windows,
                           sliding_starts, window_params)
from sisfall_loader import ACTIVITIES, load_dataset

# Aktivitäten für die Abbildung beispiele_signale:
# Grenzfall-ADL (oft Fehlalarm) und oft verpasste Stürze.
EXAMPLE_ACTIVITIES = ["D19", "D06", "D18", "D11", "F13", "F10"]


def window_maxima(signals):
    """
    Berechnet pro Aufnahme für jedes Schiebefenster das Maximum von |a| und |w|.

    Mehr braucht das Schwellenwertverfahren nicht: Es schaut nur, ob die Spitze
    im Fenster über der Schwelle liegt.

    Parameter:
        signals: Liste der Signal-Arrays (n x 6).

    Rückgabe:
        (acc_max_per_window, gyro_max_per_window): zwei Listen mit je einem Array
        pro Aufnahme (ein Wert pro Fenster).
    """
    window_len, step_len = window_params()
    acc_max_per_window, gyro_max_per_window = [], []
    for signal in signals:
        starts = sliding_starts(len(signal), window_len, step_len)
        # [:, None] macht aus (n,) die Form (n x 1), weil make_windows Kanäle erwartet;
        # [:, :, 0] nimmt den einen Kanal danach wieder heraus -> (k x window_len).
        acc_windows = make_windows(acc_magnitude(signal)[:, None], starts, window_len)[:, :, 0]
        gyro_windows = make_windows(gyro_magnitude(signal)[:, None], starts, window_len)[:, :, 0]
        acc_max_per_window.append(acc_windows.max(1))
        gyro_max_per_window.append(gyro_windows.max(1))
    return acc_max_per_window, gyro_max_per_window


def decision_matrix(acc_max_per_window, gyro_max_per_window, acc_thresholds, gyro_thresholds):
    """
    Berechnet für ALLE Schwellenkombinationen auf einmal, ob eine Aufnahme Alarm auslöst.

    Parameter:
        acc_max_per_window, gyro_max_per_window: Ergebnis von window_maxima.
        acc_thresholds:  Liste der Beschleunigungsschwellen T_a (g).
        gyro_thresholds: Liste der Drehratenschwellen T_w (deg/s).

    Rückgabe:
        Bool-Array alarms[ia, iw, r]: True = Aufnahme r löst bei den Schwellen
        (acc_thresholds[ia], gyro_thresholds[iw]) Alarm aus.
    """
    # Schwellen als 3D-Arrays formen, damit numpy sie gegen alle Fenster
    # gleichzeitig vergleichen kann (Broadcasting, siehe preprocessing.py).
    acc_t = np.asarray(acc_thresholds)[:, None, None]    # (nA x 1 x 1)
    gyro_t = np.asarray(gyro_thresholds)[None, :, None]  # (1 x nW x 1)
    alarms = np.zeros((acc_t.shape[0], gyro_t.shape[1], len(acc_max_per_window)), dtype=bool)

    # zip(a, b) läuft über beide Listen gleichzeitig.
    for rec, (acc_max, gyro_max) in enumerate(zip(acc_max_per_window, gyro_max_per_window)):
        # Pro Fenster: beide Schwellen überschritten? -> (nA x nW x Fenster)
        window_alarm = (acc_max[None, None, :] >= acc_t) & (gyro_max[None, None, :] >= gyro_t)
        # Aufnahme-Alarm, wenn IRGENDEIN Fenster Alarm gibt (np.any über die Fenster).
        alarms[:, :, rec] = np.any(window_alarm, axis=2)
    return alarms


def score_threshold_combinations(alarms, y):
    """
    Bewertet alle Schwellenkombinationen gleichzeitig.

    Parameter:
        alarms: Bool-Array (Kombinationen x Aufnahmen).
        y:      wahre Labels der Aufnahmen (1 = Sturz, 0 = ADL).

    Rückgabe:
        Array mit einer Bewertung pro Kombination (höher = besser):
        Balanced Accuracy oder F1, je nach config.THRESHOLD_CRITERION.
    """
    is_fall, is_adl = y == 1, y == 0
    if config.THRESHOLD_CRITERION == "f1":
        tp = alarms[:, is_fall].sum(1)
        fp = alarms[:, is_adl].sum(1)
        fn = is_fall.sum() - tp
        # F1 = 2TP / (2TP + FP + FN); np.maximum(..., 1) verhindert Division durch 0.
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    # Mittelwert von True/False = Anteil der True-Werte.
    sensitivity = alarms[:, is_fall].mean(1) if is_fall.any() else np.zeros(len(alarms))
    specificity = 1 - alarms[:, is_adl].mean(1) if is_adl.any() else np.zeros(len(alarms))
    return (sensitivity + specificity) / 2


def select_thresholds_loso(alarms, y, subjects, acc_thresholds, gyro_thresholds, method_name):
    """
    Wählt die Schwellen per Leave-One-Subject-Out und erzeugt die Testvorhersagen.

    Parameter:
        alarms:          Bool-Array (Kombinationen x Aufnahmen). Reihenfolge der
                         Kombinationen: für jedes T_a alle T_w (wie in combos unten).
        y:               wahre Labels pro Aufnahme.
        subjects:        Proband pro Aufnahme.
        acc_thresholds:  Liste der T_a-Werte.
        gyro_thresholds: Liste der T_w-Werte.
        method_name:     Name der Variante (für die Tabelle).

    Rückgabe:
        (predictions, chosen_table): Vorhersage pro Aufnahme und eine Tabelle
        mit der gewählten Schwelle je Testproband.
    """
    predictions = np.zeros(len(y), dtype=int)
    chosen_rows = []
    # Alle Kombinationen (T_a, T_w) in derselben Reihenfolge wie die Zeilen von alarms.
    combos = [(acc_t, gyro_t) for acc_t in acc_thresholds for gyro_t in gyro_thresholds]

    for test_subject in np.unique(subjects):
        is_test = subjects == test_subject
        # ~ kehrt True/False um: ~is_test = alle Aufnahmen der anderen Probanden (Training).
        scores = score_threshold_combinations(alarms[:, ~is_test], y[~is_test])
        best = int(np.argmax(scores))   # Index der besten Kombination
        # Die beste Kombination auf den Testprobanden anwenden.
        predictions[is_test] = alarms[best, is_test]
        chosen_rows.append(dict(methode=method_name, test_proband=test_subject,
                                T_a_g=combos[best][0], T_w_dps=combos[best][1],
                                score_train=scores[best]))
    return predictions, pd.DataFrame(chosen_rows)


# ---------------------------------------------------------------------------
# Mehrstufige Schwelle SWD (Aufprall + Lage, optional freier Fall)
# ---------------------------------------------------------------------------
def swd_candidates(signal):
    """
    Merkmale aller möglichen Aufprall-Zeitpunkte einer Aufnahme für die mehrstufige Schwelle.

    Kandidaten sind die lokalen Maxima von |a| ab der kleinsten Rasterschwelle.
    Für jeden Kandidaten t werden nur Mittelwerte, Minima, Maxima und ein
    Skalarprodukt berechnet. Das lässt sich später ohne Kommazahlen in C umsetzen:
    "Winkel >= T_tilt" ist dasselbe wie "cos(Winkel) <= cos(T_tilt)".

    Parameter:
        signal: Array (n x 6) bei config.FS.

    Rückgabe:
        dict mit Arrays je Kandidat: index (Messwert t), acc_peak (|a| bei t),
        gyro_max (max |w| in t ± 1 s), tilt_deg (Lageänderung), freefall_min (min |a| in [t-1 s, t]).
        index wird nur von 07_ereignisse.py gebraucht (Alarmzeitpunkt).
    """
    fs = config.FS
    acc = signal[:, 0:3].astype(float)
    acc_mag = acc_magnitude(signal)
    gyro_mag = gyro_magnitude(signal)
    n = len(signal)

    # Lokale Maxima: größer gleich dem linken und größer als der rechte Nachbar.
    padded = np.concatenate([[-np.inf], acc_mag, [-np.inf]])
    is_peak = (padded[1:-1] >= padded[:-2]) & (padded[1:-1] > padded[2:])
    peaks = np.where(is_peak & (acc_mag >= min(config.SWD_ACC_THRESHOLDS_G)))[0]

    # Kumulierte Summen: Mittelwert über [i, j) = (cumsum[j] - cumsum[i]) / (j - i).
    acc_cumsum = np.vstack([np.zeros((1, 3)), np.cumsum(acc, axis=0)])

    def clamp(index):
        return int(min(max(index, 0), n))

    def mean_vector(start, stop):
        start, stop = clamp(start), clamp(stop)
        if stop <= start:                 # Bereich liegt außerhalb der Aufnahme:
            start, stop = clamp(stop - 1), clamp(stop - 1) + 1   # nächsten Messwert nehmen
        return (acc_cumsum[stop] - acc_cumsum[start]) / (stop - start)

    rows = dict(index=[], acc_peak=[], gyro_max=[], tilt_deg=[], freefall_min=[])
    for t in peaks:
        before = mean_vector(t + int(config.SWD_PRE_WINDOW_S[0] * fs), t + int(config.SWD_PRE_WINDOW_S[1] * fs))
        after = mean_vector(t + int(config.SWD_POST_WINDOW_S[0] * fs), t + int(config.SWD_POST_WINDOW_S[1] * fs))
        cos_angle = np.dot(before, after) / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-9)
        half = int(config.SWD_GYRO_HALF_WINDOW_S * fs)
        ff_start = clamp(t + int(config.SWD_FREEFALL_WINDOW_S[0] * fs))
        ff_stop = clamp(t + int(config.SWD_FREEFALL_WINDOW_S[1] * fs)) + 1   # t selbst gehört dazu
        rows["index"].append(t)
        rows["acc_peak"].append(acc_mag[t])
        rows["gyro_max"].append(gyro_mag[clamp(t - half):clamp(t + half + 1)].max())
        rows["tilt_deg"].append(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))
        rows["freefall_min"].append(acc_mag[ff_start:ff_stop].min())
    return {key: np.array(values, dtype=float) for key, values in rows.items()}


def swd_alarm_matrix(signals, gyro_thresholds):
    """
    Alarm für ALLE Schwellenkombinationen der mehrstufigen Schwelle auf einmal.

    Trick: Für feste (T_ff, T_w, T_tilt) gibt es genau dann Alarm, wenn der größte
    Aufprall unter den Kandidaten, die Stufe 0 und 2 (und die Gyro-Bedingung)
    erfüllen, mindestens T_a ist. Deshalb reicht je Aufnahme dieser größte Wert.

    Parameter:
        signals:         Liste der Signale.
        gyro_thresholds: T_w-Raster (für SWD_acc nur [0]).

    Rückgabe:
        Bool-Array (nA x nFF x nW x nTilt x R).
    """
    acc_t = np.asarray(config.SWD_ACC_THRESHOLDS_G)
    # None (Stufe aus) wird zu "unendlich": min |a| < unendlich ist immer wahr.
    ff_t = np.array([np.inf if v is None else v for v in config.SWD_FREEFALL_THRESHOLDS_G])
    gyro_t = np.asarray(gyro_thresholds, dtype=float)
    tilt_t = np.asarray(config.SWD_TILT_THRESHOLDS_DEG, dtype=float)
    best_peak = np.zeros((len(ff_t), len(gyro_t), len(tilt_t), len(signals)))
    for rec, signal in enumerate(signals):
        c = swd_candidates(signal)
        if len(c["acc_peak"]) == 0:
            continue   # kein Kandidat -> nie Alarm (best_peak bleibt 0)
        # Bedingungen je Stufe als (Schwellen x Kandidaten), dann kombiniert:
        ok = ((c["freefall_min"][None, None, None, :] < ff_t[:, None, None, None])
              & (c["gyro_max"][None, None, None, :] >= gyro_t[None, :, None, None])
              & (c["tilt_deg"][None, None, None, :] >= tilt_t[None, None, :, None]))
        best_peak[:, :, :, rec] = np.where(ok, c["acc_peak"][None, None, None, :], 0.0).max(axis=3)
    return best_peak[None, ...] >= acc_t[:, None, None, None, None]


def select_thresholds_loso_fast(alarms, y, subjects, combos, combo_columns, method_name):
    """
    Schwellenwahl per LOSO für sehr viele Kombinationen (gleiches Kriterium wie select_thresholds_loso).

    Statt in jedem Fold alle Aufnahmen neu zu zählen, werden die Alarme einmal je
    Proband aufsummiert. Training = alle minus Testproband. Das Ergebnis ist
    dasselbe, nur viel schneller.

    Parameter:
        alarms:        Bool-Array (Kombinationen x Aufnahmen).
        y, subjects:   Labels und Probanden je Aufnahme.
        combos:        Liste der Schwellen-Tupel in derselben Reihenfolge wie alarms.
        combo_columns: Spaltennamen für die Tupel in der Ausgabetabelle.
        method_name:   Name der Variante.

    Rückgabe:
        (predictions, chosen_table) wie select_thresholds_loso.
    """
    subject_list = np.unique(subjects)
    # One-Hot-Matrix: Spalte j = 1 für Aufnahmen von Proband j.
    onehot = (subjects[:, None] == subject_list[None, :]).astype(np.int32)
    is_fall = (y == 1)
    falls_per_subject = alarms[:, is_fall].astype(np.int32) @ onehot[is_fall]     # Alarme bei Stürzen
    adl_per_subject = alarms[:, ~is_fall].astype(np.int32) @ onehot[~is_fall]     # Alarme bei ADL
    n_fall_subject = onehot[is_fall].sum(0)
    n_adl_subject = onehot[~is_fall].sum(0)

    predictions = np.zeros(len(y), dtype=int)
    chosen_rows = []
    for j, test_subject in enumerate(subject_list):
        tp = falls_per_subject.sum(1) - falls_per_subject[:, j]
        fp = adl_per_subject.sum(1) - adl_per_subject[:, j]
        n_pos = n_fall_subject.sum() - n_fall_subject[j]
        n_neg = n_adl_subject.sum() - n_adl_subject[j]
        if config.THRESHOLD_CRITERION == "f1":
            scores = 2 * tp / np.maximum(2 * tp + fp + (n_pos - tp), 1)
        else:
            sensitivity = tp / n_pos if n_pos else np.zeros(len(tp))
            specificity = 1 - fp / n_neg if n_neg else np.zeros(len(fp))
            scores = (sensitivity + specificity) / 2
        best = int(np.argmax(scores))
        is_test = subjects == test_subject
        predictions[is_test] = alarms[best, is_test]
        row = dict(methode=method_name, test_proband=test_subject, score_train=scores[best])
        row.update(dict(zip(combo_columns, combos[best])))
        chosen_rows.append(row)
    return predictions, pd.DataFrame(chosen_rows)


def run_swd(meta, signals):
    """
    Führt SWD_acc und SWD_acc_gyro mit LOSO aus und schreibt die Ergebnisse.

    Ausgaben: predictions_SWD_*.csv, swd_gewaehlte_schwellen.csv,
    swd_fehler_pro_aktivitaet.csv, swd_kennzahlen.csv.

    Rückgabe:
        {Methode: Vorhersagen}
    """
    y = meta.is_fall.to_numpy()
    subjects = meta.subject.to_numpy()
    columns = ["T_a_g", "T_ff_g", "T_w_dps", "T_tilt_deg"]
    variants = {"SWD_acc": [0], "SWD_acc_gyro": config.SWD_GYRO_THRESHOLDS_DPS}
    summary, activity_tables, chosen_tables, all_predictions = {}, [], [], {}
    for method_name, gyro_thresholds in variants.items():
        print(f"Berechne mehrstufige Schwelle {method_name} ...")
        alarms = swd_alarm_matrix(signals, gyro_thresholds)
        combos = [(a, ff, w, tilt) for a in config.SWD_ACC_THRESHOLDS_G
                  for ff in config.SWD_FREEFALL_THRESHOLDS_G
                  for w in gyro_thresholds for tilt in config.SWD_TILT_THRESHOLDS_DEG]
        alarms_2d = alarms.reshape(len(combos), -1)   # gleiche Reihenfolge wie combos
        predictions, chosen = select_thresholds_loso_fast(alarms_2d, y, subjects, combos, columns,
                                                          method_name)
        metric_values = metrics(y, predictions)
        print_metrics(method_name, metric_values)
        print(f"  Balancierte Genauigkeit {metric_values['Balanced_Accuracy']:.3f}")
        ff_used = chosen.T_ff_g.notna().mean()
        print(f"  gewählt (Median über Folds): T_a {chosen.T_a_g.median():.2f} g, "
              f"T_w {chosen.T_w_dps.median():.0f} deg/s, T_tilt {chosen.T_tilt_deg.median():.0f} Grad, "
              f"freier Fall in {100 * ff_used:.0f} % der Folds benutzt")
        save_predictions(meta, predictions, method_name)
        activity_table = per_activity_table(meta, predictions)
        activity_table.insert(0, "Methode", method_name)
        activity_tables.append(activity_table)
        chosen_tables.append(chosen)
        summary[method_name] = metric_values
        all_predictions[method_name] = predictions

    error_table = pd.concat(activity_tables)
    error_table.to_csv(config.RESULTS_DIR / "swd_fehler_pro_aktivitaet.csv", index=False, float_format="%.3f")
    pd.concat(chosen_tables).to_csv(config.RESULTS_DIR / "swd_gewaehlte_schwellen.csv", index=False)
    pd.DataFrame(summary).T.to_csv(config.RESULTS_DIR / "swd_kennzahlen.csv", float_format="%.4f")

    # Protokollrisiko: In SisFall bleiben die Probanden nach Stürzen meist liegen.
    # Liegende ADL (D12, D13, D14) könnten deshalb von Stufe 2 als Sturz gewertet werden.
    lying = error_table[error_table.Aktivitaet.isin(["D12", "D13", "D14"])]
    print("\n=== SWD: liegende ADL (Fehlalarmrate) ===")
    print(lying.pivot(index="Aktivitaet", columns="Methode", values="Fehlerrate").to_string(float_format="%.3f"))
    return all_predictions


def diagnose_activity(meta, signals, predictions, chosen, activity="F14"):
    """
    Diagnose für eine Aktivität: Warum verpasst SW_acc_gyro dort Stürze?

    Je Aufnahme: max |a|, max |w| über die ganze Aufnahme und max |w| in den Fenstern,
    in denen |a| die Schwelle T_a erreicht (nur dort zählt die Drehrate, weil beide
    Bedingungen im SELBEN Fenster erfüllt sein müssen). Schwellen: Median der LOSO-Folds.

    Schreibt <aktivität>_diagnose.csv und eine Streugrafik <aktivität>_diagnose.pdf/.png.
    """
    acc_t = chosen.T_a_g.median()
    gyro_t = chosen.T_w_dps.median()
    window_len, step_len = window_params()
    rows = []
    for index in np.where(meta.activity.to_numpy() == activity)[0]:
        signal = signals[index]
        starts = sliding_starts(len(signal), window_len, step_len)
        acc_windows = make_windows(acc_magnitude(signal)[:, None], starts, window_len)[:, :, 0].max(1)
        gyro_windows = make_windows(gyro_magnitude(signal)[:, None], starts, window_len)[:, :, 0].max(1)
        impact = acc_windows >= acc_t
        rows.append(dict(recording_id=meta.recording_id[index], Proband=meta.subject[index],
                         Gruppe=meta.group[index], max_a_g=acc_windows.max(), max_w_dps=gyro_windows.max(),
                         max_w_in_Aufprallfenstern_dps=gyro_windows[impact].max() if impact.any() else np.nan,
                         SW_acc_gyro_Alarm=int(predictions["SW_acc_gyro"][index]),
                         SW_acc_Alarm=int(predictions["SW_acc"][index])))
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / f"{activity.lower()}_diagnose.csv", index=False, float_format="%.3f")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for alarm, label, marker in ((1, "erkannt (SW Acc+Gyro)", "o"), (0, "verpasst (SW Acc+Gyro)", "x")):
        part = table[table.SW_acc_gyro_Alarm == alarm]
        ax.scatter(part.max_a_g, part.max_w_dps, marker=marker, s=22, label=f"{label}, n = {len(part)}")
    ax.axvline(acc_t, color="tab:red", ls="--", lw=1, label=f"T_a = {acc_t:.1f} g")
    ax.axhline(gyro_t, color="tab:orange", ls="--", lw=1, label=f"T_w = {gyro_t:.0f} °/s")
    ax.set_xlabel("max |a| der Aufnahme [g]")
    ax.set_ylabel("max |w| der Aufnahme [°/s]")
    ax.set_title(f"{activity} {ACTIVITIES.get(activity, '')}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save_figure(fig, f"{activity.lower()}_diagnose")

    missed = table[table.SW_acc_gyro_Alarm == 0]
    print(f"\n=== Diagnose {activity} (Schwellen {acc_t:.1f} g und {gyro_t:.0f} °/s) ===")
    print(f"  verpasst SW_acc_gyro: {len(missed)} von {len(table)}, SW_acc: {int((table.SW_acc_Alarm == 0).sum())}")
    print(f"  davon max |a| < T_a: {int((missed.max_a_g < acc_t).sum())}, "
          f"max |w| der Aufnahme < T_w: {int((missed.max_w_dps < gyro_t).sum())}, "
          f"|w| nur außerhalb der Aufprallfenster hoch genug: "
          f"{int(((missed.max_w_dps >= gyro_t) & (missed.max_w_in_Aufprallfenstern_dps < gyro_t)).sum())}")
    print(f"  max |w| bei {activity}: Median {table.max_w_dps.median():.0f} °/s, "
          f"verpasste Median {missed.max_w_dps.median():.0f} °/s")
    print(f"  verpasste nach Gruppe: {missed.Gruppe.value_counts().to_dict()}")


def plot_error_per_activity(error_table):
    """
    Balkendiagramm: Fehlerrate pro Aktivität, ein Balken je Variante.

    Parameter:
        error_table: zusammengefügte Tabellen aus per_activity_table (mit Spalte "Methode").
    """
    pivot = error_table.pivot(index="Aktivitaet", columns="Methode", values="Fehlerrate")
    pivot = pivot.rename(columns=display_name)   # Anzeigenamen in der Legende
    fig, ax = plt.subplots(figsize=(12, 4))
    pivot.plot.bar(ax=ax, width=0.8)
    ax.set_xlabel("Aktivität")
    ax.set_ylabel("Fehlerrate (ADL: FP, Sturz: FN)")
    ax.set_title("Schwellenwertverfahren: Fehlerrate pro SisFall-Aktivität (LOSO)")
    # Gestrichelte Trennlinie zwischen den ADL (D..) und den Stürzen (F..).
    ax.axvline(pivot.index.str.startswith("D").sum() - 0.5, color="grey", ls="--", lw=0.8)
    ax.legend(title=None)
    save_figure(fig, "sw_fehler_pro_aktivitaet")


def plot_threshold_curve(alarms, y, acc_thresholds, chosen):
    """
    Sensitivität und Spezifität über der Beschleunigungsschwelle T_a (ohne Gyro).

    Die Kurve ist BESCHREIBEND und auf allen Daten berechnet. Die tatsächlich
    benutzten Schwellen wurden je LOSO-Fold nur auf den Trainingsprobanden gewählt;
    sie sind als senkrechte Linie (Median) und grauer Bereich (Minimum bis Maximum) eingezeichnet.

    Parameter:
        alarms:         Ergebnis von decision_matrix.
        y:              wahre Labels.
        acc_thresholds: Liste der T_a-Werte.
        chosen:         Tabelle der gewählten Schwellen von SW_acc.
    """
    acc_only_alarms = alarms[:, 0, :]   # T_w = 0, also nur Beschleunigung
    sensitivity = acc_only_alarms[:, y == 1].mean(1)
    specificity = 1 - acc_only_alarms[:, y == 0].mean(1)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(acc_thresholds, sensitivity, label="Sensitivität")
    ax.plot(acc_thresholds, specificity, label="Spezifität")
    ax.axvspan(chosen.T_a_g.min(), chosen.T_a_g.max(), color="grey", alpha=0.2,
               label="LOSO-Schwellen (Min. bis Max.)")
    ax.axvline(chosen.T_a_g.median(), color="black", ls="--", lw=1,
               label=f"LOSO-Schwelle (Median {chosen.T_a_g.median():.1f} g)")
    ax.set_xlabel("Schwelle T_a [g]")
    ax.set_ylabel("Anteil")
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("Zielkonflikt der Beschleunigungsschwelle")
    fig.text(0.01, -0.02, "Beschreibende Darstellung, berechnet auf allen Daten. "
             "Die Schwellen der Auswertung wurden je Fold nur auf den Trainingsprobanden gewählt.",
             fontsize=7, ha="left")
    save_figure(fig, "sw_schwellenkurve")


def plot_example_signals(meta, signals, sw_acc_predictions, chosen_acc, chosen_acc_gyro):
    """
    Zeigt je ein Beispiel für typische Grenzfälle (EXAMPLE_ACTIVITIES):
    links |a| mit T_a, rechts |w| mit T_w.

    Als Beispiel wird je Aktivität die erste Aufnahme (nach recording_id sortiert)
    genommen, die SW_acc falsch klassifiziert; gibt es keine, die erste Aufnahme.

    Parameter:
        meta, signals:      Datensatz.
        sw_acc_predictions: Vorhersagen von SW_acc (für die Auswahl der Beispiele).
        chosen_acc:         gewählte Schwellen von SW_acc.
        chosen_acc_gyro:    gewählte Schwellen von SW_acc_gyro.
    """
    acc_t = chosen_acc.T_a_g.median()
    combo_acc_t = chosen_acc_gyro.T_a_g.median()
    combo_gyro_t = chosen_acc_gyro.T_w_dps.median()
    is_wrong = sw_acc_predictions != meta.is_fall.to_numpy()

    fig, axes = plt.subplots(len(EXAMPLE_ACTIVITIES), 2, figsize=(11, 2.1 * len(EXAMPLE_ACTIVITIES)),
                             sharex=False)
    for row, activity in enumerate(EXAMPLE_ACTIVITIES):
        candidates = meta.index[(meta.activity == activity).to_numpy()]
        wrong_candidates = [i for i in candidates if is_wrong[i]]
        index = wrong_candidates[0] if wrong_candidates else candidates[0]
        signal = signals[index]
        time_s = np.arange(len(signal)) / config.FS
        info = meta.loc[index]
        result = "falsch" if is_wrong[index] else "richtig"

        ax_acc, ax_gyro = axes[row]
        ax_acc.plot(time_s, acc_magnitude(signal), lw=0.8)
        ax_acc.axhline(acc_t, color="tab:red", ls="--", lw=1, label=f"T_a SW (Acc) = {acc_t:.1f} g")
        ax_acc.axhline(combo_acc_t, color="tab:orange", ls=":", lw=1,
                       label=f"T_a SW (Acc+Gyro) = {combo_acc_t:.1f} g")
        ax_acc.set_ylabel("|a| [g]")
        ax_acc.set_title(f"{activity} {ACTIVITIES.get(activity, '')} ({info.subject}, R{info.trial:02d}), "
                         f"SW (Acc) {result}", fontsize=8, loc="left")
        ax_gyro.plot(time_s, gyro_magnitude(signal), lw=0.8, color="tab:green")
        ax_gyro.axhline(combo_gyro_t, color="tab:orange", ls=":", lw=1,
                        label=f"T_w SW (Acc+Gyro) = {combo_gyro_t:.0f} °/s")
        ax_gyro.set_ylabel("|w| [°/s]")
        if row == 0:
            ax_acc.legend(fontsize=7, loc="upper right")
            ax_gyro.legend(fontsize=7, loc="upper right")
        if row == len(EXAMPLE_ACTIVITIES) - 1:
            ax_acc.set_xlabel("Zeit [s]")
            ax_gyro.set_xlabel("Zeit [s]")
    fig.suptitle("Beispielsignale: Grenzfall-ADL und oft verpasste Stürze (Schwellen: Median der LOSO-Folds)",
                 fontsize=10)
    fig.tight_layout()
    save_figure(fig, "beispiele_signale")


def main():
    """Führt beide Schwellenwert-Varianten mit LOSO aus und speichert Tabellen und Abbildungen."""
    meta, signals = load_dataset()
    y = meta.is_fall.to_numpy()
    subjects = meta.subject.to_numpy()
    acc_thresholds, gyro_thresholds = config.ACC_THRESHOLDS_G, config.GYRO_THRESHOLDS_DPS

    print("Berechne Fenster-Maxima ...")
    acc_max_per_window, gyro_max_per_window = window_maxima(signals)
    print("Berechne Entscheidungsmatrix für alle Schwellenkombinationen ...")
    # Einmal für alle Kombinationen rechnen, danach nur noch auswählen (spart viel Zeit).
    alarms = decision_matrix(acc_max_per_window, gyro_max_per_window,
                             acc_thresholds, gyro_thresholds)            # (nA, nW, R)

    # Die 3D-Matrix wird mit reshape zu 2D (Kombinationen x Aufnahmen) umgeformt.
    # SW_acc: nur die Spalte T_w = 0 (gyro_thresholds[0]); |w| >= 0 ist immer
    # wahr, also ist das Gyroskop damit praktisch ausgeschaltet.
    variants = {
        "SW_acc": (alarms[:, [0], :].reshape(len(acc_thresholds), -1),
                   acc_thresholds, [gyro_thresholds[0]]),
        "SW_acc_gyro": (alarms.reshape(len(acc_thresholds) * len(gyro_thresholds), -1),
                        acc_thresholds, gyro_thresholds),
    }

    summary, activity_tables, chosen_tables, all_predictions = {}, [], [], {}
    for method_name, (variant_alarms, variant_acc_t, variant_gyro_t) in variants.items():
        predictions, chosen = select_thresholds_loso(variant_alarms, y, subjects,
                                                     variant_acc_t, variant_gyro_t, method_name)
        metric_values = metrics(y, predictions)
        print_metrics(method_name, metric_values)
        print(f"  gewählte T_a (Median über Folds): {chosen.T_a_g.median():.2f} g, "
              f"T_w: {chosen.T_w_dps.median():.0f} deg/s")
        save_predictions(meta, predictions, method_name)

        activity_table = per_activity_table(meta, predictions)
        activity_table.insert(0, "Methode", method_name)   # Spalte ganz vorne einfügen
        activity_tables.append(activity_table)
        chosen_tables.append(chosen)
        summary[method_name] = metric_values
        all_predictions[method_name] = predictions

    # pd.concat hängt mehrere Tabellen untereinander.
    error_table = pd.concat(activity_tables)
    error_table.to_csv(config.RESULTS_DIR / "sw_fehler_pro_aktivitaet.csv",
                       index=False, float_format="%.3f")
    pd.concat(chosen_tables).to_csv(config.RESULTS_DIR / "sw_gewaehlte_schwellen.csv", index=False)
    # .T = transponieren (Zeilen und Spalten tauschen): eine Zeile pro Methode.
    pd.DataFrame(summary).T.to_csv(config.RESULTS_DIR / "sw_kennzahlen.csv", float_format="%.4f")

    print("\n=== FF1: Aktivitäten mit den höchsten Fehlerraten (SW_acc) ===")
    top = (error_table[error_table.Methode == "SW_acc"]
           .sort_values("Fehlerrate", ascending=False)
           .head(10))
    print(top[["Aktivitaet", "Beschreibung", "Fehlerart", "n", "Fehlerrate"]].to_string(index=False))

    run_swd(meta, signals)

    plot_error_per_activity(error_table)
    sw_acc_chosen = chosen_tables[0]
    plot_threshold_curve(alarms, y, acc_thresholds, sw_acc_chosen)
    plot_example_signals(meta, signals, all_predictions["SW_acc"], sw_acc_chosen, chosen_tables[1])
    diagnose_activity(meta, signals, all_predictions, chosen_tables[1], "F14")
    write_run_info("02_schwellenwert.py")
    print(f"\nErgebnisse gespeichert in: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
