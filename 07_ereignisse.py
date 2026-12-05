"""
07_ereignisse.py - Schritt 7 (Zusatz): Alarmzeitpunkt und Fehlalarme auf Ereignisebene.

Zweck:
    Die Hauptauswertung (04) zählt je AUFNAHME nur "Alarm ja/nein". Für den Einsatz
    sind zwei weitere Fragen wichtig:
      1. Wann kommt der Alarm? Zeit vom Aufprall (größtes |a| der Sturzaufnahme) bis
         zum ersten Alarm. Negativ = Alarm schon vor dem Aufprall.
      2. Wie viele Fehlalarme gibt es pro Stunde? Eine lange ADL-Aufnahme (z. B. 100 s
         Joggen) kann mehrmals Alarm auslösen. 04 zählt sie nur einmal (Untergrenze);
         hier werden die einzelnen Alarmereignisse gezählt.

Wie werden Fenster zu Alarmen?
    Jedes Schiebefenster (2 s, alle 0,5 s) liefert eine Entscheidung. Die Entscheidung
    steht am ENDE des Fensters fest, so wie auf dem Gerät. Ein Alarmereignis beginnt
    mit dem ersten Alarmfenster; weitere Alarmfenster innerhalb der Sperrzeit
    (config.ALARM_SPERRZEIT_S, 10 s) gehören zum selben Ereignis.
    Mehrstufige Schwelle (SWD): Die Entscheidung steht fest, wenn das Lagefenster nach
    dem Aufprall vorbei ist (Aufprall + 3 s, höchstens Aufnahmeende).

Woher kommen die Fensterentscheidungen?
    SW, SWD: aus den gewählten Schwellen je LOSO-Fold (sw_/swd_gewaehlte_schwellen.csv).
    RF, Hybrid: LOSO wird mit dem Hauptseed neu gerechnet (Funktion aus 03, dauert
                einige Minuten) und liefert genau die Modelle des Hauptlaufs.
    CNN:        aus cache/cnn_fenster_seed<RANDOM_STATE>.npz (schreibt 05_cnn.py beim
                Hauptlauf und bei --seeds). Fehlt die Datei, wird das CNN übersprungen.
    Für jede Methode wird geprüft, dass die Aufnahme-Alarme genau den
    predictions_*.csv entsprechen (Spalte Abweichungen_zu_predictions muss 0 sein).

Aufruf:
    python 07_ereignisse.py

Ergebnisse in results/:
    ereignis_fehlalarme_pro_stunde.csv   Fehlalarm-Ereignisse je Stunde ADL (alle, jung, älter, lang, kurz)
    ereignis_alarmzeitpunkt.csv          Zeit Aufprall bis erster Alarm (Median, Quartile, Anteile)
    ereignis_je_aufnahme.csv             je Aufnahme und Methode: Alarmfenster, Ereignisse, Zeiten
"""
import importlib.util

import numpy as np
import pandas as pd

import config
from evaluation import write_run_info
from plotting import display_name
from preprocessing import acc_magnitude, sliding_starts, window_params
from sisfall_loader import load_dataset


def load_script(file_name, module_name):
    """Lädt ein Skript (z. B. 02_schwellenwert.py) als Modul; "import" geht wegen der Ziffer nicht."""
    spec = importlib.util.spec_from_file_location(module_name, config.PROJECT_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def window_end_times(signals):
    """
    Zeitpunkt (s), an dem jedes Schiebefenster vollständig ist, in derselben Reihenfolge
    wie in 03 und 05 (Aufnahme für Aufnahme, Fenster für Fenster).

    Rückgabe:
        (rec_ids, end_s): Aufnahme und Endzeit je Fenster.
    """
    window_len, step_len = window_params()
    rec_ids, end_s = [], []
    for rec, signal in enumerate(signals):
        starts = sliding_starts(len(signal), window_len, step_len)
        rec_ids.append(np.full(len(starts), rec))
        end_s.append(np.minimum(starts + window_len, len(signal)) / config.FS)
    return np.concatenate(rec_ids), np.concatenate(end_s)


def threshold_alarm_times(meta, signals, threshold_module):
    """
    Alarmzeiten von SW und SWD mit den Schwellen des jeweiligen LOSO-Folds.

    Rückgabe:
        {Methode: Liste (je Aufnahme) mit einem Array der Alarmzeiten in s}
    """
    subjects = meta.subject.to_numpy()
    window_len, step_len = window_params()
    sw = pd.read_csv(config.RESULTS_DIR / "sw_gewaehlte_schwellen.csv")
    swd = pd.read_csv(config.RESULTS_DIR / "swd_gewaehlte_schwellen.csv")
    acc_max, gyro_max = threshold_module.window_maxima(signals)
    times = {}
    for method in ("SW_acc", "SW_acc_gyro"):
        chosen = sw[sw.methode == method].set_index("test_proband")
        per_recording = []
        for rec, signal in enumerate(signals):
            t = chosen.loc[subjects[rec]]
            alarm = (acc_max[rec] >= t.T_a_g) & (gyro_max[rec] >= t.T_w_dps)
            starts = sliding_starts(len(signal), window_len, step_len)
            per_recording.append(np.minimum(starts[alarm] + window_len, len(signal)) / config.FS)
        times[method] = per_recording

    post_stop = int(config.SWD_POST_WINDOW_S[1] * config.FS)
    candidates = [threshold_module.swd_candidates(signal) for signal in signals]
    for method in ("SWD_acc", "SWD_acc_gyro"):
        chosen = swd[swd.methode == method].set_index("test_proband")
        per_recording = []
        for rec, signal in enumerate(signals):
            t, c = chosen.loc[subjects[rec]], candidates[rec]
            ok = ((c["acc_peak"] >= t.T_a_g) & (c["gyro_max"] >= t.T_w_dps)
                  & (c["tilt_deg"] >= t.T_tilt_deg))
            if not pd.isna(t.T_ff_g):
                ok &= c["freefall_min"] < t.T_ff_g
            decided = np.minimum(c["index"][ok] + post_stop, len(signal)) / config.FS
            per_recording.append(np.sort(decided))
        times[method] = per_recording
    return times


def split_by_recording(window_alarm, rec_ids, end_s, n_recordings):
    """Fensteralarme -> Liste (je Aufnahme) der Alarmzeiten."""
    result = [np.array([]) for _ in range(n_recordings)]
    alarm_rec, alarm_time = rec_ids[window_alarm], end_s[window_alarm]
    for rec in np.unique(alarm_rec):
        result[rec] = alarm_time[alarm_rec == rec]
    return result


def model_alarm_times(meta, signals, rec_ids, end_s):
    """
    Alarmzeiten von RF, Hybrid und (falls gespeichert) CNN.

    RF und Hybrid: LOSO mit dem Hauptseed (Funktionen aus 03), Vorfilter wie im Hauptlauf.
    """
    rf_module = load_script("03_random_forest.py", "random_forest")
    print("Rechne RF-LOSO mit dem Hauptseed neu (Fensterwahrscheinlichkeiten) ...")
    loso = rf_module.run_loso(meta, signals, config.RANDOM_STATE, verbose=False)
    assert np.array_equal(loso["eval_rec_ids"], rec_ids), "Fensterreihenfolge passt nicht zu 03"
    gate, _ = rf_module.gate_per_window(meta, signals, loso["eval_rec_ids"], config.GATE_FALL_PERCENTILE)
    gate_open = loso["eval_acc_max"] >= gate
    times = {}
    for fs_name in rf_module.FEATURE_SETS:
        rf_alarm = loso["window_probability"][fs_name] >= rf_module.PROBABILITY_THRESHOLD
        times[f"RF_{fs_name}"] = split_by_recording(rf_alarm, rec_ids, end_s, len(meta))
        times[f"HYB_{fs_name}"] = split_by_recording(rf_alarm & gate_open, rec_ids, end_s, len(meta))

    cnn_file = config.CACHE_DIR / f"cnn_fenster_seed{config.RANDOM_STATE}.npz"
    if cnn_file.exists():
        cnn = np.load(cnn_file)
        assert np.array_equal(cnn["eval_rec_ids"], rec_ids), "Fensterreihenfolge passt nicht zu 05"
        for method in ("CNN_acc", "CNN_acc_gyro", "CNN_acc_int8", "CNN_acc_gyro_int8"):
            if method in cnn.files:
                times[method] = split_by_recording(cnn[method] >= 0.5, rec_ids, end_s, len(meta))
    else:
        print(f"Hinweis: {cnn_file.name} fehlt, CNN wird übersprungen "
              f"(entsteht mit python 05_cnn.py oder python 05_cnn.py --seeds {config.RANDOM_STATE}).")
    return times


def count_events(alarm_times, lockout_s):
    """Anzahl Alarmereignisse: Ein neues Ereignis beginnt erst nach Ablauf der Sperrzeit."""
    n_events, last_event = 0, -np.inf
    for t in np.sort(alarm_times):
        if t >= last_event + lockout_s:
            n_events += 1
            last_event = t
    return n_events


def main():
    """Alarmzeiten aller Methoden bestimmen, prüfen und die drei Tabellen schreiben."""
    meta, signals = load_dataset()
    rec_ids, end_s = window_end_times(signals)
    threshold_module = load_script("02_schwellenwert.py", "schwellenwert")
    times = threshold_alarm_times(meta, signals, threshold_module)
    times.update(model_alarm_times(meta, signals, rec_ids, end_s))
    order = ["SW_acc", "SW_acc_gyro", "SWD_acc", "SWD_acc_gyro", "RF_acc", "RF_acc_gyro",
             "HYB_acc", "HYB_acc_gyro", "CNN_acc", "CNN_acc_gyro", "CNN_acc_int8", "CNN_acc_gyro_int8"]
    times = {m: times[m] for m in order if m in times}

    y = meta.is_fall.to_numpy()
    duration_s = meta.duration_s.to_numpy(dtype=float)
    impact_s = np.array([np.argmax(acc_magnitude(s)) / config.FS for s in signals])
    lockout = config.ALARM_SPERRZEIT_S

    rows = []
    mismatches = {}
    for method, per_recording in times.items():
        alarm = np.array([len(t) > 0 for t in per_recording], dtype=int)
        reference_file = config.RESULTS_DIR / f"predictions_{method}.csv"
        mismatches[method] = (int((pd.read_csv(reference_file).pred.to_numpy() != alarm).sum())
                              if reference_file.exists() else np.nan)
        for rec, t in enumerate(per_recording):
            first = float(t.min()) if len(t) else np.nan
            rows.append(dict(Methode=method, recording_id=meta.recording_id[rec], subject=meta.subject[rec],
                             group=meta.group[rec], activity=meta.activity[rec], is_fall=int(y[rec]),
                             Dauer_s=duration_s[rec], Alarm=int(len(t) > 0), Alarmfenster=len(t),
                             Ereignisse=count_events(t, lockout), erster_Alarm_s=first,
                             Aufprall_s=impact_s[rec],
                             Aufprall_bis_Alarm_s=first - impact_s[rec] if y[rec] == 1 else np.nan))
    per_recording_table = pd.DataFrame(rows)
    per_recording_table.to_csv(config.RESULTS_DIR / "ereignis_je_aufnahme.csv", index=False, float_format="%.3f")

    # Fehlalarme pro Stunde ADL: Ereignisse und (wie in 04) Aufnahmen mit Fehlalarm.
    adl = per_recording_table[per_recording_table.is_fall == 0]
    subsets = {"alle ADL": adl.Dauer_s >= 0, "ADL jung": adl.group == "jung", "ADL aelter": adl.group == "aelter",
               "ADL lang (>= 60 s)": adl.Dauer_s >= 60, "ADL kurz (< 60 s)": adl.Dauer_s < 60}
    fa_rows = []
    for method in times:
        for subset_name, in_subset in subsets.items():
            part = adl[(adl.Methode == method) & in_subset]
            hours = part.Dauer_s.sum() / 3600
            fa_rows.append(dict(Methode=method, Anzeigename=display_name(method), Teilmenge=subset_name,
                                ADL_Aufnahmen=len(part), ADL_Stunden=hours,
                                Fehlalarm_Aufnahmen=int(part.Alarm.sum()),
                                Fehlalarm_Ereignisse=int(part.Ereignisse.sum()),
                                Ereignisse_pro_Stunde=part.Ereignisse.sum() / hours,
                                Aufnahmen_pro_Stunde=part.Alarm.sum() / hours,
                                max_Ereignisse_je_Aufnahme=int(part.Ereignisse.max()),
                                Sperrzeit_s=lockout, Abweichungen_zu_predictions=mismatches[method]))
    false_alarms = pd.DataFrame(fa_rows)
    false_alarms.to_csv(config.RESULTS_DIR / "ereignis_fehlalarme_pro_stunde.csv", index=False, float_format="%.4f")

    # Alarmzeitpunkt bei Stürzen (nur erkannte Stürze haben einen Zeitpunkt).
    falls = per_recording_table[per_recording_table.is_fall == 1]
    time_rows = []
    for method in times:
        part = falls[falls.Methode == method]
        dt = part.Aufprall_bis_Alarm_s.dropna()
        time_rows.append(dict(Methode=method, Anzeigename=display_name(method), n_Stuerze=len(part),
                              n_erkannt=len(dt), Median_s=dt.median(), Q25_s=dt.quantile(0.25),
                              Q75_s=dt.quantile(0.75), Min_s=dt.min(), Max_s=dt.max(),
                              # kleine Toleranz: Zeiten sind Vielfache von 1/50 s (Rundung bei Kommazahlen)
                              Anteil_vor_Aufprall=(dt < -1e-6).mean(), Anteil_bis_1s=(dt <= 1 + 1e-6).mean(),
                              Anteil_bis_3s=(dt <= 3 + 1e-6).mean(),
                              Ereignisse_je_Sturz_Mittelwert=part.Ereignisse[part.Alarm == 1].mean(),
                              Abweichungen_zu_predictions=mismatches[method]))
    alarm_time = pd.DataFrame(time_rows)
    alarm_time.to_csv(config.RESULTS_DIR / "ereignis_alarmzeitpunkt.csv", index=False, float_format="%.4f")

    print(f"\n=== Fehlalarme pro Stunde ADL (Sperrzeit {lockout:.0f} s) ===")
    overview = false_alarms[false_alarms.Teilmenge == "alle ADL"].set_index("Methode")
    print(overview[["Fehlalarm_Aufnahmen", "Fehlalarm_Ereignisse", "Aufnahmen_pro_Stunde",
                    "Ereignisse_pro_Stunde", "Abweichungen_zu_predictions"]].to_string(float_format="%.2f"))
    print("\n=== Zeit vom Aufprall bis zum ersten Alarm (s, erkannte Stürze) ===")
    print(alarm_time.set_index("Methode")[["n_erkannt", "Median_s", "Q25_s", "Q75_s", "Max_s",
                                           "Anteil_vor_Aufprall", "Anteil_bis_3s"]].to_string(float_format="%.2f"))
    if any(v not in (0,) and not pd.isna(v) for v in mismatches.values()):
        print("\nACHTUNG: Aufnahme-Alarme weichen von predictions_*.csv ab (Spalte Abweichungen_zu_predictions).")
    write_run_info("07_ereignisse.py", dict(sperrzeit_s=lockout, methoden=list(times)))


if __name__ == "__main__":
    main()
