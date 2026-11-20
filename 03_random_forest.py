"""
03_random_forest.py - Schritt 3: Random Forest (Methode 2) und Hybrid-Kaskade (Methode 4),
jeweils mit und ohne Gyroskop. Validierung: Leave-One-Subject-Out (LOSO).

Zweck:
    Ein Random Forest ist eine Sammlung von Entscheidungsbäumen. Jeder Baum
    stellt Ja/Nein-Fragen zu den Merkmalen eines Fensters (z. B. "Ist a_max > 3 g?")
    und stimmt für "Sturz" oder "kein Sturz". Der Anteil der Sturz-Stimmen ist
    die Wahrscheinlichkeit p.

Wie passt die Datei ins Projekt?
    Braucht den Cache aus 01. Schreibt predictions_RF_*.csv und predictions_HYB_*.csv,
    die 04 einliest. Speichert außerdem fertige Modelle in models/ für den späteren
    Export auf den Mikrocontroller (06_export.py).

Fensterbildung:
    Training, Stürze : Fenster um den Aufprall-Peak (Peak an 25..75 % der Fensterlänge)
    Training, ADL    : zufällige Schiebefenster + das Fenster um den größten Peak
                       (das ist genau der "Grenzfall", den der Schwellenwert falsch macht)
    Test             : ALLE Schiebefenster der Aufnahme; Alarm, wenn ein Fenster p >= 0.5
                       -> gleiche Bewertungseinheit (Aufnahme) wie bei der Baseline

Hybrid: Ein Fenster zählt nur, wenn max |a| im Fenster die Vorfilter-Schwelle
überschreitet (1. Perzentil der Sturz-Peaks der TRAININGSPROBANDEN des Folds).
Der Anteil der Fenster, in denen der RF laufen muss, wird mitprotokolliert (FF3: Energie).

Ablauf im Code:
    1. run_loso(): je Fold einen RF nur auf den Trainingsprobanden trainieren und
       für alle Fenster des Testprobanden die Sturzwahrscheinlichkeit p speichern.
    2. derive_predictions(): aus p (und dem Vorfilter) die Aufnahme-Alarme bilden.
       Weil Schritt 2 billig ist, können Vorfilter-Varianten ohne neues Training
       ausgewertet werden.

Aufruf:
    python 03_random_forest.py                     (alles)
    python 03_random_forest.py --ohne-robustheit   (ohne die zusätzlichen Seeds, schneller)
    python 03_random_forest.py --holdout SA01      (zusätzlich Endmodelle ohne SA01 für den Board-Test)
    python 03_random_forest.py --holdout SA01 --nur-modelle   (nur die Endmodelle, ohne LOSO)

Ergebnisse in results/:
    predictions_RF_acc.csv, predictions_RF_acc_gyro.csv,
    predictions_HYB_acc.csv, predictions_HYB_acc_gyro.csv   (mit Spalte score = höchstes p)
    rf_fehler_pro_aktivitaet.csv, rf_kennzahlen.csv, rf_merkmalswichtigkeit.csv
    hybrid_vorfilter.csv, hybrid_vorfilter.pdf/.png          (Variation des Vorfilters)
    vergleich_robustheit.csv                                 (Mittelwert/Std über 5 Seeds)

Modelle in models/:
    rf_acc.pkl, rf_acc_gyro.pkl: auf ALLEN Daten trainiert, nur für den Export.
    ACHTUNG: Diese Modelle haben jede SisFall-Aufnahme im Training gesehen und dürfen
    NICHT auf SisFall-Daten bewertet werden. Für Vergleiche Board gegen Python die
    Modelle rf_*_ohne_<PROBAND>.pkl aus --holdout benutzen.
"""
import argparse
import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import config
from evaluation import (metrics, per_activity_table, print_metrics, save_predictions,
                        write_run_info)
from plotting import save_figure
from preprocessing import (ACC_FEATURES, acc_magnitude, feature_names, make_windows,
                           sliding_starts, training_window_starts, window_features, window_params)
from sisfall_loader import load_dataset

# Anzahl der Beschleunigungs-Merkmale. Die Merkmale stehen in der Reihenfolge
# [Acc-Merkmale ..., Gyro-Merkmale ...]; die ersten N_ACC Spalten sind also "nur Acc".
N_ACC = len(ACC_FEATURES)

# Welche Merkmalsspalten benutzt werden: slice(0, N_ACC) = die ersten N_ACC Spalten,
# slice(None) = alle Spalten. table[:, slice(0, 3)] ist dasselbe wie table[:, 0:3].
FEATURE_SETS = {"acc": slice(0, N_ACC), "acc_gyro": slice(None)}

# Ab dieser Wahrscheinlichkeit gilt ein Fenster als Sturz (Arbeitspunkt).
PROBABILITY_THRESHOLD = 0.5


def build_windows(meta, signals, rng):
    """
    Erzeugt Trainings- und Auswertefenster für alle Aufnahmen und berechnet deren Merkmale.

    Die Merkmale werden einmal für ALLE Aufnahmen berechnet. In der LOSO-Schleife
    wird dann nur noch ausgewählt, welche Zeilen Training und welche Test sind.

    Parameter:
        meta:    Tabelle der Aufnahmen.
        signals: Liste der Signal-Arrays.
        rng:     Zufallsgenerator (für die Auswahl zufälliger ADL-Fenster).

    Rückgabe: dict mit 6 Arrays
        train_features:  Merkmale der Trainingsfenster (immer mit Gyro-Merkmalen)
        train_labels:    1 = Sturzfenster, 0 = ADL-Fenster
        train_rec_ids:   Nummer der Aufnahme, aus der das Trainingsfenster stammt
        eval_features:   Merkmale aller Schiebefenster (für den Test)
        eval_acc_max:    max |a| je Schiebefenster (für den Hybrid-Vorfilter)
        eval_rec_ids:    Nummer der Aufnahme je Schiebefenster
    """
    window_len, step_len = window_params()
    train_features, train_labels, train_rec_ids = [], [], []
    eval_features, eval_acc_max, eval_rec_ids = [], [], []

    for rec, (signal, is_fall) in enumerate(zip(signals, meta.is_fall.to_numpy())):
        peak_index = int(np.argmax(acc_magnitude(signal)))   # Zeitpunkt des größten |a|

        # Auswertefenster: alle Schiebefenster, so wie es später auf dem Gerät laufen würde.
        starts = sliding_starts(len(signal), window_len, step_len)
        windows = make_windows(signal, starts, window_len)
        eval_features.append(window_features(windows, use_gyro=True))
        eval_acc_max.append(np.linalg.norm(windows[:, :, 0:3], axis=2).max(1))
        eval_rec_ids.append(np.full(len(starts), rec))   # np.full: Array, überall derselbe Wert

        # Trainingsfenster: gezielt ausgewählt (siehe Dateikopf und preprocessing.py).
        train_starts = training_window_starts(len(signal), peak_index, is_fall, starts, rng)
        train_windows = make_windows(signal, train_starts, window_len)
        train_features.append(window_features(train_windows, use_gyro=True))
        train_labels.append(np.full(len(train_starts), is_fall))
        train_rec_ids.append(np.full(len(train_starts), rec))

    # Die Listen (ein Array pro Aufnahme) zu je einem großen Array zusammenfügen:
    # vstack = untereinander stapeln (2D), concatenate = aneinanderhängen (1D).
    return dict(train_features=np.vstack(train_features),
                train_labels=np.concatenate(train_labels),
                train_rec_ids=np.concatenate(train_rec_ids),
                eval_features=np.vstack(eval_features),
                eval_acc_max=np.concatenate(eval_acc_max),
                eval_rec_ids=np.concatenate(eval_rec_ids))


def recording_alarm(window_alarm, window_rec_ids, n_recordings):
    """
    Fasst Fenster-Alarme zu Aufnahme-Alarmen zusammen: Alarm, wenn mindestens ein Fenster Alarm gibt.

    Parameter:
        window_alarm:   True/False pro Fenster.
        window_rec_ids: Nummer der Aufnahme pro Fenster.
        n_recordings:   Gesamtzahl der Aufnahmen.

    Rückgabe:
        Array (n_recordings,) mit 1 = Alarm, 0 = kein Alarm.
    """
    result = np.zeros(n_recordings, dtype=int)
    # np.maximum.at: für jedes Fenster result[rec_id] = max(result[rec_id], alarm).
    # Ein einziges Fenster mit 1 setzt also die ganze Aufnahme auf 1.
    np.maximum.at(result, window_rec_ids, window_alarm.astype(int))
    return result


def recording_max(window_values, window_rec_ids, n_recordings):
    """
    Höchster Fensterwert je Aufnahme (z. B. höchste Sturzwahrscheinlichkeit = score).

    Parameter wie recording_alarm, window_values sind Kommazahlen >= 0.

    Rückgabe:
        Array (n_recordings,) mit dem Maximum je Aufnahme.
    """
    result = np.zeros(n_recordings, dtype=float)
    np.maximum.at(result, window_rec_ids, window_values)
    return result


def new_random_forest(seed):
    """Erzeugt einen (noch untrainierten) Random Forest mit den Parametern aus config.py."""
    # "**config.RF_PARAMS" packt das dict als einzelne Parameter aus (siehe config.py).
    return RandomForestClassifier(random_state=seed, **config.RF_PARAMS)


def run_loso(meta, signals, seed, verbose=True):
    """
    LOSO-Durchlauf: je Testproband einen RF NUR auf den übrigen Probanden trainieren.

    Parameter:
        meta, signals: Datensatz.
        seed:          Startwert für die Fensterauswahl und den Random Forest.
        verbose:       True = Fortschritt ausgeben.

    Rückgabe:
        dict mit den Fenstern aus build_windows und zusätzlich
        window_probability: {Merkmalssatz: p je Auswertefenster}, jeweils aus dem
                            Modell des Folds, in dem die Aufnahme Testaufnahme war
        importances:        {Merkmalssatz: Liste der Merkmalswichtigkeiten je Fold}
    """
    rng = np.random.default_rng(seed)
    windows = build_windows(meta, signals, rng)
    subject_of_rec = meta.subject.to_numpy()
    # Für jedes Fenster nachschlagen, zu welchem Probanden es gehört.
    train_subjects = subject_of_rec[windows["train_rec_ids"]]
    eval_subjects = subject_of_rec[windows["eval_rec_ids"]]
    if verbose:
        print(f"  Trainingsfenster: {len(windows['train_labels'])} "
              f"({windows['train_labels'].sum()} Sturz), "
              f"Auswertefenster: {len(windows['eval_rec_ids'])}")

    window_probability = {fs_name: np.zeros(len(eval_subjects)) for fs_name in FEATURE_SETS}
    importances = {fs_name: [] for fs_name in FEATURE_SETS}
    subjects = np.unique(subject_of_rec)
    start_time = time.time()
    for fold, test_subject in enumerate(subjects, 1):
        is_train_window = train_subjects != test_subject
        is_test_window = eval_subjects == test_subject
        # Sicherheitsprüfung gegen Datenleck: kein Trainingsfenster vom Testprobanden.
        assert not np.any(train_subjects[is_train_window] == test_subject)
        for fs_name, columns in FEATURE_SETS.items():
            rf = new_random_forest(seed)
            rf.fit(windows["train_features"][is_train_window][:, columns],
                   windows["train_labels"][is_train_window])
            importances[fs_name].append(rf.feature_importances_)
            # predict_proba liefert pro Fenster [p(kein Sturz), p(Sturz)]; [:, 1] = p(Sturz).
            window_probability[fs_name][is_test_window] = rf.predict_proba(
                windows["eval_features"][is_test_window][:, columns])[:, 1]
        if verbose:
            print(f"  Fold {fold:2d}/{len(subjects)} ({test_subject}) fertig, "
                  f"{time.time() - start_time:.0f} s")
    return dict(windows, window_probability=window_probability, importances=importances)


def gate_per_window(meta, signals, eval_rec_ids, percentile):
    """
    Vorfilter-Schwelle je Auswertefenster, berechnet NUR aus den Trainingsprobanden des Folds.

    Für ein Fenster des Probanden s ist die Schwelle das Perzentil von max |a|
    über alle Sturzaufnahmen der ANDEREN Probanden.

    Parameter:
        meta, signals: Datensatz.
        eval_rec_ids:  Aufnahme je Auswertefenster.
        percentile:    Perzentil (z. B. 1.0).

    Rückgabe:
        (gate_of_window, gate_of_subject): Schwelle je Fenster und dict Proband -> Schwelle.
    """
    y = meta.is_fall.to_numpy()
    subject_of_rec = meta.subject.to_numpy()
    max_acc_per_rec = np.array([acc_magnitude(s).max() for s in signals])
    gate_of_subject = {
        subject: np.percentile(max_acc_per_rec[(subject_of_rec != subject) & (y == 1)], percentile)
        for subject in np.unique(subject_of_rec)
    }
    gate_of_window = np.array([gate_of_subject[s] for s in subject_of_rec[eval_rec_ids]])
    return gate_of_window, gate_of_subject


def derive_predictions(loso, gate_of_window, n_recordings):
    """
    Bildet aus den Fensterwahrscheinlichkeiten die Aufnahme-Vorhersagen für RF und Hybrid.

    Parameter:
        loso:           Ergebnis von run_loso.
        gate_of_window: Vorfilter-Schwelle je Auswertefenster (aus gate_per_window).
        n_recordings:   Anzahl Aufnahmen.

    Rückgabe:
        (predictions, scores, rf_call_share)
        predictions:   {"RF_acc": 0/1 je Aufnahme, ..., "HYB_acc_gyro": ...}
        scores:        dasselbe mit dem höchsten p je Aufnahme (Hybrid: nur Fenster mit offenem Vorfilter)
        rf_call_share: Anteil der Fenster, in denen der RF im Hybrid laufen muss
    """
    eval_rec_ids = loso["eval_rec_ids"]
    gate_open = loso["eval_acc_max"] >= gate_of_window
    predictions, scores = {}, {}
    for fs_name in FEATURE_SETS:
        probability = loso["window_probability"][fs_name]
        rf_window_alarm = probability >= PROBABILITY_THRESHOLD
        # RF: Alarm laut Modell. Hybrid: zusätzlich muss der Vorfilter offen sein.
        predictions[f"RF_{fs_name}"] = recording_alarm(rf_window_alarm, eval_rec_ids, n_recordings)
        predictions[f"HYB_{fs_name}"] = recording_alarm(rf_window_alarm & gate_open,
                                                        eval_rec_ids, n_recordings)
        scores[f"RF_{fs_name}"] = recording_max(probability, eval_rec_ids, n_recordings)
        scores[f"HYB_{fs_name}"] = recording_max(np.where(gate_open, probability, 0.0),
                                                 eval_rec_ids, n_recordings)
    # Feste Reihenfolge wie früher: erst alle RF-, dann alle Hybrid-Varianten.
    order = [f"{model}_{fs_name}" for model in ("RF", "HYB") for fs_name in FEATURE_SETS]
    predictions = {name: predictions[name] for name in order}
    return predictions, scores, float(gate_open.mean())


def save_main_results(meta, loso, predictions, scores, rf_call_share, gate_of_subject):
    """
    Schreibt die Hauptergebnisse (Seed RANDOM_STATE, Vorfilter GATE_FALL_PERCENTILE).

    Parameter: Ergebnisse aus run_loso, derive_predictions und gate_per_window.
    """
    y = meta.is_fall.to_numpy()
    activity_tables, summary = [], {}
    for method_name, method_predictions in predictions.items():
        metric_values = metrics(y, method_predictions)
        if method_name.startswith("HYB"):
            metric_values["RF_Aufrufe_Anteil"] = rf_call_share
        print_metrics(method_name, metric_values)
        if "RF_Aufrufe_Anteil" in metric_values:
            print(f"  RF läuft nur in {100 * rf_call_share:.1f} % der Fenster")
        save_predictions(meta, method_predictions, method_name,
                         extra=dict(score=np.round(scores[method_name], 4)))
        activity_table = per_activity_table(meta, method_predictions)
        activity_table.insert(0, "Methode", method_name)
        activity_tables.append(activity_table)
        summary[method_name] = metric_values

    pd.concat(activity_tables).to_csv(config.RESULTS_DIR / "rf_fehler_pro_aktivitaet.csv",
                                      index=False, float_format="%.3f")
    pd.DataFrame(summary).T.to_csv(config.RESULTS_DIR / "rf_kennzahlen.csv", float_format="%.4f")

    # Mittlere Merkmalswichtigkeit über alle Folds, eine Spalte pro Merkmalssatz.
    importance_table = pd.DataFrame({
        fs_name: pd.Series(np.mean(values, axis=0), index=feature_names(fs_name == "acc_gyro"))
        for fs_name, values in loso["importances"].items()
    })
    importance_table.sort_values("acc_gyro", ascending=False).to_csv(
        config.RESULTS_DIR / "rf_merkmalswichtigkeit.csv", float_format="%.4f")
    print(f"\nVorfilter-Schwelle Hybrid (Median über Folds): "
          f"{np.median(list(gate_of_subject.values())):.2f} g")


def evaluate_gate_variants(meta, signals, loso):
    """
    Wertet den Hybrid für mehrere Vorfilter-Perzentile aus (config.GATE_PERCENTILE_VARIANTS).

    Kein neues Training nötig: Die Fensterwahrscheinlichkeiten bleiben gleich,
    nur die Vorfilter-Schwelle ändert sich. Die Schwelle kommt je Fold weiterhin
    nur aus den Trainingsprobanden.

    Schreibt hybrid_vorfilter.csv und die Grafik hybrid_vorfilter.pdf/.png.
    """
    y = meta.is_fall.to_numpy()
    rows = []
    for percentile in config.GATE_PERCENTILE_VARIANTS:
        gate_of_window, gate_of_subject = gate_per_window(meta, signals, loso["eval_rec_ids"], percentile)
        predictions, _, rf_call_share = derive_predictions(loso, gate_of_window, len(meta))
        for fs_name in FEATURE_SETS:
            metric_values = metrics(y, predictions[f"HYB_{fs_name}"])
            rows.append(dict(Methode=f"HYB_{fs_name}", Perzentil=percentile,
                             Vorfilter_Median_g=np.median(list(gate_of_subject.values())),
                             verpasste_Stuerze=metric_values["FN"], Fehlalarme=metric_values["FP"],
                             RF_Aufrufe_Anteil=rf_call_share,
                             eingesparte_RF_Aufrufe=1 - rf_call_share))
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "hybrid_vorfilter.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method_name, method_rows in table.groupby("Methode"):
        label = "Hybrid (Acc)" if method_name == "HYB_acc" else "Hybrid (Acc+Gyro)"
        ax.plot(100 * method_rows.eingesparte_RF_Aufrufe, method_rows.verpasste_Stuerze,
                marker="o", label=label)
        for _, row in method_rows.iterrows():
            ax.annotate(f"P{row.Perzentil:g}", (100 * row.eingesparte_RF_Aufrufe, row.verpasste_Stuerze),
                        textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("Eingesparte RF-Aufrufe [% der Fenster]")
    ax.set_ylabel("Verpasste Stürze (FN)")
    ax.set_title("Hybrid: Vorfilter-Perzentil, verpasste Stürze gegen eingesparte RF-Aufrufe")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "hybrid_vorfilter")
    print("\n=== Hybrid-Vorfilter ===")
    print(table.to_string(index=False, float_format="%.3f"))


def evaluate_robustness(meta, signals, main_loso):
    """
    Wiederholt RF und Hybrid mit allen Seeds aus config.ROBUSTNESS_SEEDS.

    Der Seed beeinflusst die zufällige Auswahl der ADL-Trainingsfenster und den
    Random Forest. Schreibt vergleich_robustheit.csv (eine Zeile pro Seed und Methode)
    und zusätzlich Mittelwert und Standardabweichung.

    Parameter:
        main_loso: bereits berechnetes Ergebnis für config.RANDOM_STATE (wird wiederverwendet).
    """
    y = meta.is_fall.to_numpy()
    rows = []
    for seed in config.ROBUSTNESS_SEEDS:
        print(f"  Robustheit: Seed {seed} ...")
        loso = main_loso if seed == config.RANDOM_STATE else run_loso(meta, signals, seed, verbose=False)
        gate_of_window, _ = gate_per_window(meta, signals, loso["eval_rec_ids"], config.GATE_FALL_PERCENTILE)
        predictions, _, _ = derive_predictions(loso, gate_of_window, len(meta))
        for method_name, method_predictions in predictions.items():
            metric_values = metrics(y, method_predictions)
            rows.append(dict(Seed=seed, Methode=method_name, Fehler=metric_values["FP"] + metric_values["FN"],
                             **{k: metric_values[k] for k in
                                ("FP", "FN", "Sensitivitaet", "Spezifitaet", "F1", "Balanced_Accuracy")}))
    per_seed = pd.DataFrame(rows)
    value_columns = ["Fehler", "FP", "FN", "Sensitivitaet", "Spezifitaet", "F1", "Balanced_Accuracy"]
    # agg(["mean", "std"]) berechnet Mittelwert und Standardabweichung je Methode.
    summary = per_seed.groupby("Methode", sort=False)[value_columns].agg(["mean", "std"])
    summary.columns = [f"{column}_{'Mittelwert' if stat == 'mean' else 'Std'}"
                       for column, stat in summary.columns]
    summary.insert(0, "Anzahl_Seeds", len(config.ROBUSTNESS_SEEDS))
    summary.to_csv(config.RESULTS_DIR / "vergleich_robustheit.csv", float_format="%.4f")
    per_seed.to_csv(config.RESULTS_DIR / "vergleich_robustheit_je_seed.csv", index=False, float_format="%.4f")
    print("\n=== Robustheit über Seeds (Fehler) ===")
    print(summary[["Fehler_Mittelwert", "Fehler_Std", "FP_Mittelwert", "FN_Mittelwert"]]
          .to_string(float_format="%.1f"))


def train_final_models(meta, signals, holdout_subject=None):
    """
    Trainiert Endmodelle für den Export auf den Mikrocontroller.

    Ohne holdout_subject: auf ALLEN Daten. Diese Modelle dürfen NICHT auf
    SisFall-Daten bewertet werden, denn sie haben jede Aufnahme im Training gesehen.
    Mit holdout_subject (z. B. "SA01"): auf allen Probanden AUSSER diesem. Dann
    lassen sich die Board-Entscheidungen für diesen Probanden fair mit Python vergleichen.

    Speichert models/rf_<satz>.pkl bzw. models/rf_<satz>_ohne_<PROBAND>.pkl.
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    windows = build_windows(meta, signals, rng)
    y = meta.is_fall.to_numpy()
    subject_of_rec = meta.subject.to_numpy()
    max_acc_per_rec = np.array([acc_magnitude(s).max() for s in signals])

    if holdout_subject is None:
        is_train_window = np.ones(len(windows["train_labels"]), dtype=bool)
        is_train_rec = np.ones(len(meta), dtype=bool)
        suffix = ""
    else:
        if holdout_subject not in set(subject_of_rec):
            raise SystemExit(f"Unbekannter Proband für --holdout: {holdout_subject}")
        is_train_window = subject_of_rec[windows["train_rec_ids"]] != holdout_subject
        is_train_rec = subject_of_rec != holdout_subject
        suffix = f"_ohne_{holdout_subject}"

    config.MODELS_DIR.mkdir(exist_ok=True)
    for fs_name, columns in FEATURE_SETS.items():
        rf = new_random_forest(config.RANDOM_STATE)
        rf.fit(windows["train_features"][is_train_window][:, columns],
               windows["train_labels"][is_train_window])
        model_info = dict(
            model=rf,
            features=feature_names(fs_name == "acc_gyro"),
            # Vorfilter nur aus den Trainingsaufnahmen dieses Modells
            gate_g=float(np.percentile(max_acc_per_rec[is_train_rec & (y == 1)],
                                       config.GATE_FALL_PERCENTILE)),
            fs=config.FS,
            window_s=config.WINDOW_S,
            holdout_subject=holdout_subject,
            hinweis=("Auf ALLEN SisFall-Daten trainiert. Nicht auf SisFall bewerten!"
                     if holdout_subject is None else
                     f"Ohne {holdout_subject} trainiert. Nur auf {holdout_subject} bewerten."),
        )
        path = config.MODELS_DIR / f"rf_{fs_name}{suffix}.pkl"
        with open(path, "wb") as file:
            pickle.dump(model_info, file)
        print(f"  Modell gespeichert: {path}")


def main():
    """Trainiert und testet RF und Hybrid per LOSO, speichert Ergebnisse und Endmodelle."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", metavar="PROBAND",
                        help="zusätzlich Endmodelle ohne diesen Probanden trainieren (z. B. SA01)")
    parser.add_argument("--nur-modelle", action="store_true",
                        help="LOSO überspringen, nur Endmodelle trainieren")
    parser.add_argument("--ohne-robustheit", action="store_true",
                        help="die zusätzlichen Seeds überspringen")
    args = parser.parse_args()

    meta, signals = load_dataset()

    if not args.nur_modelle:
        print("Erzeuge Fenster und Merkmale, LOSO ...")
        loso = run_loso(meta, signals, config.RANDOM_STATE)
        gate_of_window, gate_of_subject = gate_per_window(meta, signals, loso["eval_rec_ids"],
                                                          config.GATE_FALL_PERCENTILE)
        predictions, scores, rf_call_share = derive_predictions(loso, gate_of_window, len(meta))
        save_main_results(meta, loso, predictions, scores, rf_call_share, gate_of_subject)
        evaluate_gate_variants(meta, signals, loso)
        if not args.ohne_robustheit:
            evaluate_robustness(meta, signals, loso)

    # Endmodelle (nur für den Export auf den Mikrocontroller, NICHT zur Bewertung)
    print("\nTrainiere Endmodelle ...")
    train_final_models(meta, signals)
    if args.holdout:
        train_final_models(meta, signals, holdout_subject=args.holdout.upper())
    write_run_info("03_random_forest.py", dict(optionen=vars(args)))
    print(f"Ergebnisse in {config.RESULTS_DIR}, Modelle in {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
