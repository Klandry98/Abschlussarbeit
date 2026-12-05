"""
05_cnn.py - Schritt 5: kleines 1D-CNN (Methode 3), mit und ohne Gyroskop, LOSO.

Zweck:
    Ein 1D-CNN ("Convolutional Neural Network") bekommt keine von Hand
    berechneten Merkmale, sondern direkt das gefilterte Signal eines Fensters
    (2 s = 100 Werte je Kanal). Es lernt selbst, welche Muster einen Sturz
    ausmachen. Faltungsschichten (Conv1D) schieben kleine Filter über die Zeit
    und reagieren auf typische Formen, z. B. einen kurzen, starken Ausschlag.

Wie passt die Datei ins Projekt?
    Braucht den Cache aus 01. Benutzt dieselben Trainings- und Testfenster wie
    der Random Forest (preprocessing.training_window_starts, gleicher Seed).
    Schreibt predictions_CNN_*.csv, die 04 automatisch mit auswertet.
    Das CNN läuft nur in Python, nicht auf dem Board. Die int8-Variante zeigt,
    wie viel Genauigkeit die Quantisierung kostet, und liefert die Modellgröße für FF3.

Kein Datenleck: In jedem Fold kommen Normierung, Training, Early Stopping
(3 zufällig gezogene TRAININGSprobanden als Validierung) und die repräsentativen
Daten für die int8-Quantisierung nur aus den Trainingsprobanden.

Aufruf:
    python 05_cnn.py               (alle 38 Folds)
    python 05_cnn.py --folds 2     (schneller Testlauf mit 2 Folds, schreibt cnn_testlauf_*.csv)
    python 05_cnn.py --seeds 43 44 45 46
                                   (Robustheit wie beim RF: LOSO je Seed, nur float, ca. 35 min
                                    je Seed; ändert die Hauptergebnisse nicht. Seed 42 kommt aus
                                    dem Hauptlauf; mit "--seeds 42 ..." wird er neu gerechnet und
                                    mit dem Hauptlauf verglichen)

Ergebnisse in results/:
    predictions_CNN_acc.csv, predictions_CNN_acc_gyro.csv,
    predictions_CNN_acc_int8.csv, predictions_CNN_acc_gyro_int8.csv  (mit Spalte score)
    cnn_kennzahlen.csv, cnn_architektur.txt, cnn_verlauf.csv
    cnn_robustheit_je_seed.csv, cnn_robustheit.csv   (nur mit --seeds)
Modelle in models/: cnn_<satz>_int8.tflite und cnn_<satz>_normierung.npz
(auf allen Daten trainiert, nur Größenvergleich)
Fensterwahrscheinlichkeiten für 07_ereignisse.py: cache/cnn_fenster_seed<seed>.npz
"""
import argparse
import os
import time

# Weniger Meldungen von TensorFlow in der Konsole (muss vor dem Import stehen).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

import config
from evaluation import metrics, per_activity_table, print_metrics, save_predictions, write_run_info
from preprocessing import (acc_magnitude, make_windows, sliding_starts, training_window_starts,
                           window_params)
from sisfall_loader import load_dataset

# Kanäle je Variante: Spalten 0-2 Beschleunigung, 3-5 Gyroskop.
CHANNEL_SETS = {"acc": slice(0, 3), "acc_gyro": slice(0, 6)}
PROBABILITY_THRESHOLD = 0.5
N_VALIDATION_SUBJECTS = 3       # Validierungsprobanden für Early Stopping (aus dem Training)
MAX_EPOCHS = 40
PATIENCE = 5                    # Early Stopping: so viele Epochen ohne Verbesserung abwarten
BATCH_SIZE = 256
N_REPRESENTATIVE = 500          # Fenster für die int8-Kalibrierung


def build_raw_windows(meta, signals, rng):
    """
    Schneidet Trainings- und Auswertefenster als Rohsignal (statt Merkmalen) aus.

    Gleiche Auswahl wie im Random Forest (03), weil dieselbe Funktion und
    derselbe Seed benutzt werden.

    Rückgabe:
        dict mit train_windows (k x 100 x 6), train_labels, train_rec_ids,
        eval_windows, eval_rec_ids, eval_starts (erster Messwert je Auswertefenster).
    """
    window_len, step_len = window_params()
    train_windows, train_labels, train_rec_ids = [], [], []
    eval_windows, eval_rec_ids, eval_starts = [], [], []
    for rec, (signal, is_fall) in enumerate(zip(signals, meta.is_fall.to_numpy())):
        peak_index = int(np.argmax(acc_magnitude(signal)))
        starts = sliding_starts(len(signal), window_len, step_len)
        eval_windows.append(make_windows(signal, starts, window_len).astype(np.float32))
        eval_rec_ids.append(np.full(len(starts), rec))
        eval_starts.append(np.asarray(starts))
        train_starts = training_window_starts(len(signal), peak_index, is_fall, starts, rng)
        train_windows.append(make_windows(signal, train_starts, window_len).astype(np.float32))
        train_labels.append(np.full(len(train_starts), is_fall))
        train_rec_ids.append(np.full(len(train_starts), rec))
    return dict(train_windows=np.concatenate(train_windows), train_labels=np.concatenate(train_labels),
                train_rec_ids=np.concatenate(train_rec_ids),
                eval_windows=np.concatenate(eval_windows), eval_rec_ids=np.concatenate(eval_rec_ids),
                eval_starts=np.concatenate(eval_starts))


def channel_normalization(fit_windows):
    """
    Mittelwert und Standardabweichung je Kanal, NUR aus den Lernfenstern des Folds.

    Die Normierung passiert VOR dem Modell und nicht als Schicht im Modell. Grund:
    Der int8-Eingang hat eine gemeinsame Skala für alle Kanäle. Ohne Normierung
    bestimmt das Gyroskop (Hunderte °/s) die Skala, und für die Beschleunigung
    (wenige g) bleiben kaum Stufen übrig. Auf dem Board ist das ein billiger
    Vorverarbeitungsschritt (Subtraktion und Multiplikation je Kanal).

    Rückgabe:
        (mean, std), je ein Array mit einem Wert pro Kanal.
    """
    mean = fit_windows.mean(axis=(0, 1))
    std = fit_windows.std(axis=(0, 1)) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def build_model(n_channels):
    """
    Erzeugt das kleine 1D-CNN (Eingang: bereits normierte Fenster).

    Aufbau: 3 Faltungsschichten mit Pooling → Mittelwert über die Zeit
    → kleine Dense-Schicht → Ausgabe p (Sturz).

    Parameter:
        n_channels: 3 (acc) oder 6 (acc+gyro).

    Rückgabe:
        kompiliertes Keras-Modell.
    """
    window_len, _ = window_params()
    model = keras.Sequential([
        keras.Input(shape=(window_len, n_channels)),
        keras.layers.Conv1D(16, 5, activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(32, 5, activation="relu"),
        keras.layers.MaxPooling1D(2),
        keras.layers.Conv1D(32, 3, activation="relu"),
        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model


def class_weights(labels):
    """Klassengewichte wie class_weight="balanced" im Random Forest: n / (2 * n_klasse)."""
    n = len(labels)
    n_fall = int(labels.sum())
    return {0: n / (2 * (n - n_fall)), 1: n / (2 * n_fall)}


def convert_int8(model, representative_windows):
    """
    Wandelt ein Keras-Modell in ein voll int8-quantisiertes TFLite-Modell um.

    Die repräsentativen Daten legen fest, welcher Zahlenbereich auf -128 ... 127
    abgebildet wird. Sie stammen nur aus den Trainingsdaten.

    Rückgabe:
        TFLite-Modell als Bytes.
    """
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([w[None, ...]] for w in representative_windows)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    return converter.convert()


def predict_int8(tflite_bytes, windows):
    """
    Wertet ein int8-TFLite-Modell auf vielen Fenstern aus.

    Eingaben werden mit Skala und Nullpunkt des Modells in int8 umgerechnet,
    die Ausgabe zurück in eine Wahrscheinlichkeit.

    Rückgabe:
        Array der Wahrscheinlichkeiten p(Sturz).
    """
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    input_detail = interpreter.get_input_details()[0]
    interpreter.resize_tensor_input(input_detail["index"], list(windows.shape))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    in_scale, in_zero = input_detail["quantization"]
    out_scale, out_zero = output_detail["quantization"]
    quantized = np.clip(np.round(windows / in_scale + in_zero), -128, 127).astype(np.int8)
    interpreter.set_tensor(input_detail["index"], quantized)
    interpreter.invoke()
    raw = interpreter.get_tensor(output_detail["index"]).astype(np.float32)
    return ((raw - out_zero) * out_scale).ravel()


def recording_max(values, rec_ids, n_recordings):
    """Höchster Fensterwert je Aufnahme."""
    result = np.zeros(n_recordings, dtype=float)
    np.maximum.at(result, rec_ids, values)
    return result


def representative_sample(fit_windows, fit_labels, rng):
    """
    Fenster für die int8-Kalibrierung: je zur Hälfte Sturz- und ADL-Fenster,
    damit auch die großen Ausschläge bei Stürzen im Zahlenbereich liegen.
    """
    half = N_REPRESENTATIVE // 2
    falls = np.where(fit_labels == 1)[0]
    adl = np.where(fit_labels == 0)[0]
    pick = np.concatenate([rng.choice(falls, size=min(half, len(falls)), replace=False),
                           rng.choice(adl, size=min(half, len(adl)), replace=False)])
    return fit_windows[pick]


def train_fold(windows, channels, is_fit, is_val, seed):
    """
    Trainiert ein CNN mit Early Stopping.

    Parameter:
        windows:  Ergebnis von build_raw_windows.
        channels: slice der Kanäle.
        is_fit:   True für Trainingsfenster, mit denen gelernt wird.
        is_val:   True für Validierungsfenster (Early Stopping).
        seed:     Startwert für die Gewichte.

    Rückgabe:
        (model, Anzahl Epochen bis zum besten Validierungsfehler, (mean, std) der Normierung)
    """
    keras.utils.set_random_seed(seed)
    x_fit = windows["train_windows"][is_fit][:, :, channels]
    mean, std = channel_normalization(x_fit)
    x_fit = (x_fit - mean) / std
    y_fit = windows["train_labels"][is_fit]
    x_val = (windows["train_windows"][is_val][:, :, channels] - mean) / std
    y_val = windows["train_labels"][is_val]
    model = build_model(x_fit.shape[2])
    stopper = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                            restore_best_weights=True)
    history = model.fit(x_fit, y_fit, validation_data=(x_val, y_val), epochs=MAX_EPOCHS,
                        batch_size=BATCH_SIZE, class_weight=class_weights(y_fit),
                        callbacks=[stopper], verbose=0)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    return model, best_epoch, (mean, std)


def run_loso(meta, signals, seed, subjects, with_int8=True):
    """
    Ein vollständiger LOSO-Durchlauf für beide Kanalvarianten mit einem Seed.

    Der Seed bestimmt (wie beim Random Forest in 03) alles, was zufällig ist:
    die Auswahl der Trainingsfenster, die Validierungsprobanden je Fold, die
    Startgewichte des Netzes und die Kalibrierfenster für int8. Mit
    seed = config.RANDOM_STATE entsteht genau der Hauptlauf.

    Parameter:
        meta, signals: Datensatz.
        seed:          Startwert.
        subjects:      Testprobanden (alle oder bei --folds nur die ersten N).
        with_int8:     False = int8-Quantisierung überspringen (schneller, für --seeds).

    Rückgabe:
        dict mit windows (aus build_raw_windows), probabilities ({Methode: p je
        Auswertefenster, NaN = nicht getestet}), history_rows und model_sizes.
    """
    subject_of_rec = meta.subject.to_numpy()
    rng = np.random.default_rng(seed)
    print(f"Erzeuge Fenster (Seed {seed}) ...")
    windows = build_raw_windows(meta, signals, rng)
    train_subjects = subject_of_rec[windows["train_rec_ids"]]
    eval_subjects = subject_of_rec[windows["eval_rec_ids"]]
    print(f"  Trainingsfenster: {len(windows['train_labels'])}, Auswertefenster: {len(eval_subjects)}")

    suffixes = ("", "_int8") if with_int8 else ("",)
    probabilities = {f"CNN_{name}{suffix}": np.full(len(eval_subjects), np.nan)
                     for name in CHANNEL_SETS for suffix in suffixes}
    history_rows = []
    model_sizes = {}
    start_time = time.time()

    for fold, test_subject in enumerate(subjects, 1):
        # Validierungsprobanden zufällig, aber fest (Seed je Fold) aus den Trainingsprobanden ziehen.
        candidates = np.array([s for s in np.unique(subject_of_rec) if s != test_subject])
        fold_rng = np.random.default_rng(seed + fold)
        validation_subjects = fold_rng.choice(candidates, size=N_VALIDATION_SUBJECTS, replace=False)
        is_train = train_subjects != test_subject
        is_val = is_train & np.isin(train_subjects, validation_subjects)
        is_fit = is_train & ~is_val
        is_test_window = eval_subjects == test_subject
        assert not np.any(train_subjects[is_train] == test_subject)   # Sicherheitsprüfung

        for name, channels in CHANNEL_SETS.items():
            model, best_epoch, (mean, std) = train_fold(windows, channels, is_fit, is_val, seed)
            x_test = (windows["eval_windows"][is_test_window][:, :, channels] - mean) / std
            probabilities[f"CNN_{name}"][is_test_window] = model.predict(
                x_test, batch_size=4096, verbose=0).ravel()

            if with_int8:
                # int8: repräsentative Daten nur aus den Lernfenstern dieses Folds.
                fit_windows = (windows["train_windows"][is_fit][:, :, channels] - mean) / std
                representative = representative_sample(fit_windows, windows["train_labels"][is_fit],
                                                       fold_rng)
                tflite_bytes = convert_int8(model, representative)
                model_sizes[name] = len(tflite_bytes)
                probabilities[f"CNN_{name}_int8"][is_test_window] = predict_int8(tflite_bytes, x_test)
            history_rows.append(dict(Seed=seed, Fold=fold, Testproband=test_subject, Variante=name,
                                     Validierungsprobanden=" ".join(validation_subjects),
                                     beste_Epoche=best_epoch))
        print(f"  Seed {seed}, Fold {fold:2d}/{len(subjects)} ({test_subject}) fertig, "
              f"{time.time() - start_time:.0f} s")
    seconds_per_fold = (time.time() - start_time) / len(subjects)
    print(f"  Zeit je Fold: {seconds_per_fold:.0f} s, geschätzt für 38 Folds: "
          f"{38 * seconds_per_fold / 60:.0f} min")
    return dict(windows=windows, probabilities=probabilities, history_rows=history_rows,
                model_sizes=model_sizes)


def recording_results(meta, windows, probabilities, tested_recordings):
    """
    Aufnahme-Vorhersagen aus den Fensterwahrscheinlichkeiten.

    Rückgabe:
        {Methode: (alarm je Aufnahme, score je Aufnahme, Kennzahlen auf den getesteten Aufnahmen)}
    """
    y = meta.is_fall.to_numpy()
    results = {}
    for method_name, window_probability in probabilities.items():
        tested_windows = ~np.isnan(window_probability)
        score = recording_max(np.nan_to_num(window_probability), windows["eval_rec_ids"], len(meta))
        alarm = np.zeros(len(meta), dtype=int)
        np.maximum.at(alarm, windows["eval_rec_ids"][tested_windows],
                      (window_probability[tested_windows] >= PROBABILITY_THRESHOLD).astype(int))
        results[method_name] = (alarm, score, metrics(y[tested_recordings], alarm[tested_recordings]))
    return results


def save_window_probabilities(windows, probabilities, seed):
    """
    Speichert die Fensterwahrscheinlichkeiten (für 07_ereignisse.py) in cache/.

    Gespeichert werden Aufnahme und Start je Auswertefenster und p je Methode.
    """
    config.CACHE_DIR.mkdir(exist_ok=True)
    path = config.CACHE_DIR / f"cnn_fenster_seed{seed}.npz"
    np.savez_compressed(path, eval_rec_ids=windows["eval_rec_ids"], eval_starts=windows["eval_starts"],
                        **{name: p.astype(np.float32) for name, p in probabilities.items()})
    print(f"  Fensterwahrscheinlichkeiten gespeichert: {path}")


def run_seeds(meta, signals, seeds):
    """
    Robustheit: kompletter LOSO-Durchlauf (nur float, ohne int8) für jeden Seed.

    Gegenstück zu vergleich_robustheit_je_seed.csv des Random Forest (03). Erst mit
    gleich vielen Seeds ist der Vergleich RF gegen CNN fair, weil beide Verfahren
    vom Zufall abhängen. Die Hauptergebnisse (predictions_CNN_*.csv) bleiben unberührt.
    Ist config.RANDOM_STATE unter den Seeds, wird geprüft, ob der Hauptlauf exakt
    wiederholt wird.

    Schreibt cnn_robustheit_je_seed.csv und cnn_robustheit.csv (gleicher Aufbau wie bei 03).
    """
    subjects = np.unique(meta.subject.to_numpy())
    all_recordings = np.ones(len(meta), dtype=bool)
    rows = []
    if config.RANDOM_STATE not in seeds:
        # Hauptseed nicht neu rechnen: Werte aus dem Hauptlauf (predictions_CNN_*.csv) übernehmen.
        for name in CHANNEL_SETS:
            main_file = config.RESULTS_DIR / f"predictions_CNN_{name}.csv"
            if not main_file.exists():
                raise SystemExit(f"{main_file.name} fehlt: zuerst python 05_cnn.py oder "
                                 f"Seed {config.RANDOM_STATE} in --seeds aufnehmen.")
            metric_values = metrics(meta.is_fall.to_numpy(), pd.read_csv(main_file).pred.to_numpy())
            rows.append(dict(Seed=config.RANDOM_STATE, Methode=f"CNN_{name}",
                             Fehler=metric_values["FP"] + metric_values["FN"], FP=metric_values["FP"],
                             FN=metric_values["FN"], Sensitivitaet=metric_values["Sensitivitaet"],
                             Spezifitaet=metric_values["Spezifitaet"], F1=metric_values["F1"],
                             Balanced_Accuracy=metric_values["Balanced_Accuracy"]))
        print(f"Seed {config.RANDOM_STATE}: Werte aus dem Hauptlauf übernommen.")
    for seed in seeds:
        loso = run_loso(meta, signals, seed, subjects, with_int8=False)
        save_window_probabilities(loso["windows"], loso["probabilities"], seed)
        for method_name, (alarm, _, metric_values) in recording_results(
                meta, loso["windows"], loso["probabilities"], all_recordings).items():
            print_metrics(f"{method_name} (Seed {seed})", metric_values)
            rows.append(dict(Seed=seed, Methode=method_name, Fehler=metric_values["FP"] + metric_values["FN"],
                             FP=metric_values["FP"], FN=metric_values["FN"],
                             Sensitivitaet=metric_values["Sensitivitaet"],
                             Spezifitaet=metric_values["Spezifitaet"], F1=metric_values["F1"],
                             Balanced_Accuracy=metric_values["Balanced_Accuracy"]))
            main_file = config.RESULTS_DIR / f"predictions_{method_name}.csv"
            if seed == config.RANDOM_STATE and main_file.exists():
                n_different = int((pd.read_csv(main_file).pred.to_numpy() != alarm).sum())
                print(f"  Prüfung gegen den Hauptlauf ({main_file.name}): "
                      f"{n_different} abweichende Aufnahmen")
        # Nach jedem Seed speichern, damit ein Abbruch nicht alles verwirft.
        per_seed = pd.DataFrame(rows)
        per_seed.to_csv(config.RESULTS_DIR / "cnn_robustheit_je_seed.csv", index=False, float_format="%.4f")
        value_columns = [c for c in per_seed.columns if c not in ("Seed", "Methode")]
        summary = per_seed.groupby("Methode", sort=False)[value_columns].agg(["mean", "std"])
        summary.columns = [f"{column}_{'Mittelwert' if s == 'mean' else 'Std'}" for column, s in summary.columns]
        summary.insert(0, "Anzahl_Seeds", per_seed.groupby("Methode", sort=False).Seed.nunique())
        summary.to_csv(config.RESULTS_DIR / "cnn_robustheit.csv", float_format="%.4f")
    print("\n=== CNN über Seeds (Fehler) ===")
    print(summary[["Anzahl_Seeds", "Fehler_Mittelwert", "Fehler_Std"]].to_string(float_format="%.1f"))


def main():
    """LOSO für beide Kanalvarianten, Float- und int8-Auswertung, Ausgabe aller Ergebnisse."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=None,
                        help="nur die ersten N Folds (Testlauf, schreibt keine predictions_CNN_*.csv)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="nur Robustheit: LOSO (float) für diese Seeds, z. B. --seeds 42 43 44 45 46")
    args = parser.parse_args()

    tf.config.experimental.enable_op_determinism()   # gleiche Ergebnisse bei jedem Lauf
    meta, signals = load_dataset()
    subject_of_rec = meta.subject.to_numpy()

    if args.seeds:
        run_seeds(meta, signals, args.seeds)
        write_run_info("05_cnn.py --seeds", dict(optionen=vars(args), tensorflow=tf.__version__))
        return

    subjects = np.unique(subject_of_rec)
    if args.folds:
        subjects = subjects[:args.folds]
    loso = run_loso(meta, signals, config.RANDOM_STATE, subjects)
    windows, history_rows, model_sizes = loso["windows"], loso["history_rows"], loso["model_sizes"]
    prefix = "cnn_testlauf" if args.folds else "cnn"
    pd.DataFrame(history_rows).drop(columns="Seed").to_csv(config.RESULTS_DIR / f"{prefix}_verlauf.csv",
                                                           index=False)

    # Aufnahme-Vorhersagen. Bei einem Testlauf nur die getesteten Aufnahmen auswerten.
    is_tested_rec = np.isin(subject_of_rec, subjects)
    summary = {}
    activity_tables = []
    for method_name, (alarm, score, metric_values) in recording_results(
            meta, windows, loso["probabilities"], is_tested_rec).items():
        print_metrics(method_name, metric_values)
        summary[method_name] = metric_values
        if args.folds:
            continue
        save_predictions(meta, alarm, method_name, extra=dict(score=np.round(score, 4)))
        activity_table = per_activity_table(meta, alarm)
        activity_table.insert(0, "Methode", method_name)
        activity_tables.append(activity_table)

    summary_table = pd.DataFrame(summary).T
    summary_table["tflite_int8_Byte"] = [model_sizes[m.replace("CNN_", "").replace("_int8", "")]
                                         for m in summary_table.index]
    summary_table.to_csv(config.RESULTS_DIR / f"{prefix}_kennzahlen.csv", float_format="%.4f")
    if activity_tables:
        pd.concat(activity_tables).to_csv(config.RESULTS_DIR / "cnn_fehler_pro_aktivitaet.csv",
                                          index=False, float_format="%.3f")

    if not args.folds:
        save_window_probabilities(windows, loso["probabilities"], config.RANDOM_STATE)
        write_architecture_and_final_models(windows, history_rows)
    write_run_info("05_cnn.py", dict(optionen=vars(args), tensorflow=tf.__version__))
    print(f"Ergebnisse in {config.RESULTS_DIR}")


def write_architecture_and_final_models(windows, history_rows):
    """
    Trainiert je Variante ein Endmodell auf ALLEN Daten (feste Epochenzahl = Median der
    besten Epochen aus LOSO), speichert die int8-Datei und schreibt cnn_architektur.txt.

    Diese Modelle dienen nur dem Größenvergleich für FF3 und werden nicht bewertet.
    """
    history = pd.DataFrame(history_rows)
    lines = ["1D-CNN: Architektur und Größe", ""]
    config.MODELS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(config.RANDOM_STATE)
    for name, channels in CHANNEL_SETS.items():
        epochs = int(history.loc[history.Variante == name, "beste_Epoche"].median())
        keras.utils.set_random_seed(config.RANDOM_STATE)
        x_all = windows["train_windows"][:, :, channels]
        mean, std = channel_normalization(x_all)
        x_all = (x_all - mean) / std
        y_all = windows["train_labels"]
        model = build_model(x_all.shape[2])
        model.fit(x_all, y_all, epochs=epochs, batch_size=BATCH_SIZE,
                  class_weight=class_weights(y_all), verbose=0)
        tflite_bytes = convert_int8(model, representative_sample(x_all, y_all, rng))
        path = config.MODELS_DIR / f"cnn_{name}_int8.tflite"
        path.write_bytes(tflite_bytes)
        # Normierung speichern, sie gehört zum Modell (Eingang = (x - mean) / std).
        np.savez(config.MODELS_DIR / f"cnn_{name}_normierung.npz", mean=mean, std=std)

        summary_lines = []
        model.summary(print_fn=lambda line, **kwargs: summary_lines.append(line))
        lines += [f"Variante {name} ({x_all.shape[2]} Kanäle)",
                  f"  Parameter gesamt: {model.count_params()}",
                  f"  Epochen Endmodell (Median der besten LOSO-Epochen): {epochs}",
                  f"  Größe int8-TFLite: {len(tflite_bytes)} Byte ({path.name})",
                  f"  Eingang: je Kanal normiert, (x - Mittelwert) / Std (cnn_{name}_normierung.npz)", ""]
        lines += summary_lines + [""]
    lines.append("Hinweis: Endmodelle auf allen Daten trainiert, nur für den Größenvergleich, nicht bewerten.")
    (config.RESULTS_DIR / "cnn_architektur.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
