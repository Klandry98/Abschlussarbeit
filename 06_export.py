"""
06_export.py - Schritt 6: Export auf den Mikrocontroller und Vorbereitung der FF3-Messungen.

Zweck:
    Bringt Schwellenwert, mehrstufige Schwelle, Random Forest und Hybrid auf den
    Arduino Nano 33 BLE Sense (Cortex-M4F) und prüft, ob der C-Code dieselben
    Entscheidungen trifft wie Python.

Wie passt die Datei ins Projekt?
    Braucht die Ergebnisse von 02 (gewählte Schwellen je Fold) und die Holdout-Modelle
    aus 03 (python 03_random_forest.py --holdout SA01). Schreibt die C-Header in
    firmware/sturz_benchmark/ und die Tabellen für FF3 in results/.

Ablauf (ohne Optionen):
    1. Random Forest (acc, acc_gyro) ohne den Holdout-Probanden mit emlearn nach C exportieren.
    2. Schwellen des Folds, in dem der Holdout-Proband Testperson war, als Festkomma-Konstanten.
    3. Testfenster und Testaufnahmen des Holdout-Probanden als C-Header (int16: mg und 0,1 °/s).
    4. Python-Referenz auf genau diesen (gerundeten) Daten berechnen.
    5. C-Code mit gcc auf dem PC übersetzen, ausführen und mit Python vergleichen.
    6. Vorlagen results/ff3_messungen.csv und results/ff3_modellgroessen.csv schreiben.
       Die Modellgröße ist die ÜBERSETZTE Größe (Flash), nicht die Größe des Quelltextes:
       mit arm-none-eabi-gcc aus dem Arduino-Kern, falls installiert, sonst mit gcc als Näherung.

Weitere Aufrufe nach dem Board-Lauf:
    python 06_export.py --serial-log firmware/serial_alle.txt     Board gegen Python, Latenzen eintragen
    python 06_export.py --speicher-logs firmware/build_logs       Flash/RAM aus arduino-cli eintragen
                                                                  (berechnet auch ff3_modellgroessen.csv neu)
Alles in einem Durchgang: firmware/board_messung.sh (siehe firmware/README.md).

Kein Datenleck: Die Modelle sind ohne den Holdout-Probanden trainiert, die Schwellen
stammen aus dem LOSO-Fold dieses Probanden. Damit sind die Board-Ergebnisse direkt mit
den Python-Ergebnissen dieses Probanden vergleichbar.
"""
import argparse
import importlib.util
import math
import pickle
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from evaluation import write_run_info
from preprocessing import (acc_magnitude, make_windows, sliding_starts, window_features,
                           window_params)
from sisfall_loader import load_dataset

FIRMWARE_DIR = config.PROJECT_DIR / "firmware"
SKETCH_DIR = FIRMWARE_DIR / "sturz_benchmark"
HOST_DIR = FIRMWARE_DIR / "host_test"

# Festkomma-Einheiten auf dem Board: Beschleunigung in mg, Drehrate in 0,1 °/s.
ACC_UNITS_PER_G = 1000
GYRO_UNITS_PER_DPS = 10

# Aktivitäten für die SWD-Testaufnahmen (ganze Aufnahmen, jeweils die erste Wiederholung)
SWD_TEST_ACTIVITIES = ["D01", "D06", "D11", "D13", "D14", "D18", "D19", "F01", "F10", "F13", "F14"]

# Methoden der FF3-Tabelle: (Name, Sensoren)
FF3_METHODS = [("SW_acc", "Acc"), ("SW_acc_gyro", "Acc+Gyro"), ("SWD_acc", "Acc"),
               ("SWD_acc_gyro", "Acc+Gyro"), ("RF_acc", "Acc"), ("RF_acc_gyro", "Acc+Gyro"),
               ("HYB_acc", "Acc"), ("HYB_acc_gyro", "Acc+Gyro")]
FF3_COLUMNS = ["Methode", "Sensoren", "Flash_Byte", "RAM_Byte", "Latenz_Merkmale_us",
               "Latenz_Modell_us", "Latenz_gesamt_us", "Uebereinstimmung_Python"]

# Builds für die Speichermessung: Name -> (BUILD_METHODE, BUILD_GYRO, Methoden in diesem Build)
BUILDS = {
    "leer": (0, 0, []),
    "sw_acc": (1, 0, ["SW_acc"]), "sw_acc_gyro": (1, 1, ["SW_acc_gyro"]),
    "swd_acc": (2, 0, ["SWD_acc"]), "swd_acc_gyro": (2, 1, ["SWD_acc_gyro"]),
    "rf_acc": (3, 0, ["RF_acc"]), "rf_acc_gyro": (3, 1, ["RF_acc_gyro"]),
    "hyb_acc": (4, 0, ["HYB_acc"]), "hyb_acc_gyro": (4, 1, ["HYB_acc_gyro"]),
}


def load_threshold_module():
    """
    Lädt 02_schwellenwert.py als Modul, um swd_candidates() wiederzuverwenden.

    Ein normales "import" geht nicht, weil der Dateiname mit einer Ziffer beginnt.
    """
    spec = importlib.util.spec_from_file_location("schwellenwert", config.PROJECT_DIR / "02_schwellenwert.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quantize(signal):
    """Signal (n x 6, g und °/s) -> int16 in mg und 0,1 °/s, wie es das Board bekommt."""
    scale = np.array([ACC_UNITS_PER_G] * 3 + [GYRO_UNITS_PER_DPS] * 3, dtype=float)
    return np.clip(np.round(signal * scale), -32768, 32767).astype(np.int16)


def dequantize(quantized):
    """int16 (mg und 0,1 °/s) -> float32 in g und °/s, für die Python-Referenz."""
    scale = np.array([ACC_UNITS_PER_G] * 3 + [GYRO_UNITS_PER_DPS] * 3, dtype=np.float32)
    return (quantized.astype(np.float32) / scale).astype(np.float32)


def squared_threshold(value, units_per_unit):
    """Schwelle für den Vergleich x²+y²+z² >= T²: aufgerundet auf die nächste ganze Zahl."""
    return int(math.ceil((value * units_per_unit) ** 2))


def load_holdout_models(holdout):
    """Lädt models/rf_<satz>_ohne_<PROBAND>.pkl. Bricht ab, wenn sie fehlen."""
    models = {}
    for fs_name in ("acc", "acc_gyro"):
        path = config.MODELS_DIR / f"rf_{fs_name}_ohne_{holdout}.pkl"
        if not path.exists():
            raise SystemExit(f"Modell fehlt: {path}\nZuerst: python 03_random_forest.py "
                             f"--holdout {holdout} --nur-modelle")
        with open(path, "rb") as file:
            models[fs_name] = pickle.load(file)
    return models


def export_random_forests(models):
    """
    Exportiert beide Random Forests mit emlearn nach C (firmware/sturz_benchmark/rf_*_model.h).

    leaf_bits=8: In den Blättern stehen die Klassenanteile (8 bit), und der Wald
    mittelt sie wie predict_proba in scikit-learn. Ohne diese Option würde emlearn
    nur mehrheitlich abstimmen.
    """
    import emlearn   # erst hier importieren: nur dieses Skript braucht emlearn

    for fs_name, info in models.items():
        converted = emlearn.convert(info["model"], method="inline", dtype="float", leaf_bits=8)
        converted.save(name=f"rf_{fs_name}", file=str(SKETCH_DIR / f"rf_{fs_name}_model.h"))


def find_compiler():
    """
    Sucht den ARM-Compiler des Arduino-Kerns (arduino:mbed_nano), sonst gcc des PCs.

    Rückgabe:
        (Pfad zum Compiler, Pfad zu size, Compilerflags, Beschreibung)
    """
    candidates = [shutil.which("arm-none-eabi-gcc")]
    candidates += sorted(str(p) for p in (Path.home() / ".arduino15/packages/arduino/tools/arm-none-eabi-gcc")
                         .glob("*/bin/arm-none-eabi-gcc"))
    for compiler in filter(None, candidates):
        size_tool = Path(compiler).with_name("arm-none-eabi-size")
        if size_tool.exists():
            # Flags wie im Arduino-Kern für den Nano 33 BLE (Cortex-M4F)
            flags = ["-Os", "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=softfp", "-mfpu=fpv4-sp-d16"]
            return compiler, str(size_tool), flags, "arm-none-eabi-gcc -Os (Cortex-M4F)"
    return "gcc", "size", ["-Os"], "gcc -Os (PC, x86-64, nur Näherung)"


def compiled_size(header, function_prefix, n_features):
    """
    Übersetzt einen Modell-Header allein und misst, wie viel Speicher er belegt.

    Die Größe der .h-Datei (Quelltext) sagt wenig: Sie enthält Einrückungen und
    Kommazahlen als Text. Entscheidend ist, was nach dem Übersetzen im Flash landet.
    Dazu wird eine kleine C-Datei übersetzt, die nur predict_proba aufruft;
    "size" liefert dann text (Code und Konstanten), data und bss.

    Rückgabe:
        dict mit Flash_Byte (text + data), RAM_statisch_Byte (data + bss) und Compiler.
    """
    compiler, size_tool, flags, description = find_compiler()
    with tempfile.TemporaryDirectory() as folder:
        source, obj = Path(folder) / "groesse.c", Path(folder) / "groesse.o"
        source.write_text(f'#include "{header.name}"\n'
                          f"void sturz_groesse(const float *x, float *out)\n"
                          f"{{ {function_prefix}_predict_proba(x, {n_features}, out, 2); }}\n", encoding="utf-8")
        subprocess.run([compiler, *flags, "-c", "-I", str(header.parent), str(source), "-o", str(obj)],
                       check=True)
        output = subprocess.run([size_tool, str(obj)], capture_output=True, text=True, check=True).stdout
    text, data, bss = (int(v) for v in output.splitlines()[1].split()[:3])
    return dict(Flash_Byte=text + data, RAM_statisch_Byte=data + bss, Compiler=description)


def model_size_rows(models):
    """
    Kennzahlen der exportierten Random Forests für ff3_modellgroessen.csv.

    Quelltext_Byte ist nur zur Information; maßgeblich ist Flash_Byte (übersetzt).
    """
    rows = []
    for fs_name, info in models.items():
        rf = info["model"]
        path = SKETCH_DIR / f"rf_{fs_name}_model.h"
        row = dict(Modell=f"RF_{fs_name}", Art="Random Forest (emlearn, inline, float)",
                   Baeume=len(rf.estimators_),
                   Knoten_gesamt=int(sum(e.tree_.node_count for e in rf.estimators_)),
                   Tiefe_max=int(max(e.tree_.max_depth for e in rf.estimators_)),
                   Merkmale=len(info["features"]), Datei=path.name)
        row.update(compiled_size(path, f"rf_{fs_name}", len(info["features"])))
        row["Quelltext_Byte"] = path.stat().st_size
        rows.append(row)
    return rows


def fold_thresholds(holdout):
    """Gewählte Schwellen des LOSO-Folds, in dem der Holdout-Proband Testperson war."""
    sw = pd.read_csv(config.RESULTS_DIR / "sw_gewaehlte_schwellen.csv")
    swd = pd.read_csv(config.RESULTS_DIR / "swd_gewaehlte_schwellen.csv")
    thresholds = {}
    for method in ("SW_acc", "SW_acc_gyro"):
        row = sw[(sw.methode == method) & (sw.test_proband == holdout)].iloc[0]
        thresholds[method] = dict(T_a_g=float(row.T_a_g), T_w_dps=float(row.T_w_dps))
    for method in ("SWD_acc", "SWD_acc_gyro"):
        row = swd[(swd.methode == method) & (swd.test_proband == holdout)].iloc[0]
        thresholds[method] = dict(T_a_g=float(row.T_a_g), T_w_dps=float(row.T_w_dps),
                                  T_tilt_deg=float(row.T_tilt_deg),
                                  T_ff_g=None if pd.isna(row.T_ff_g) else float(row.T_ff_g))
    return thresholds


def select_test_data(meta, signals, holdout, n_random):
    """
    Wählt Testfenster und Testaufnahmen des Holdout-Probanden.

    Fenster: je Aufnahme das Schiebefenster, in dessen Mitte der größte Peak liegt
    (das entscheidende Fenster), plus n_random zufällige Schiebefenster.
    Aufnahmen (für SWD): die erste Wiederholung der Aktivitäten in SWD_TEST_ACTIVITIES.

    Rückgabe:
        (window_info, windows_q, recording_info, recordings_q)
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    window_len, step_len = window_params()
    info_rows, windows = [], []
    for index in np.where(meta.subject.to_numpy() == holdout)[0]:
        signal_q = quantize(signals[index])
        starts = sliding_starts(len(signal_q), window_len, step_len)
        peak = int(np.argmax(acc_magnitude(signals[index])))
        peak_start = starts[int(np.argmin(np.abs(starts + window_len // 2 - peak)))]
        others = [s for s in starts if s != peak_start]
        chosen = [("Peak", peak_start)] + [("Zufall", s) for s in
                                           rng.choice(others, size=min(n_random, len(others)), replace=False)]
        for kind, start in chosen:
            windows.append(make_windows(signal_q, [start], window_len)[0])
            info_rows.append(dict(recording_id=meta.recording_id[index], activity=meta.activity[index],
                                  is_fall=int(meta.is_fall[index]), start=int(start), art=kind))

    recording_rows, recordings = [], []
    holdout_meta = meta[meta.subject == holdout]
    for activity in SWD_TEST_ACTIVITIES:
        candidates = holdout_meta[holdout_meta.activity == activity].sort_values("trial")
        if candidates.empty:
            continue
        index = candidates.index[0]
        recordings.append(quantize(signals[index]))
        recording_rows.append(dict(recording_id=meta.recording_id[index], activity=activity,
                                   is_fall=int(meta.is_fall[index]), n_samples=len(signals[index])))
    return pd.DataFrame(info_rows), np.stack(windows), pd.DataFrame(recording_rows), recordings


def swd_decision(module, signal, thresholds):
    """Python-Entscheidung der mehrstufigen Schwelle für eine Aufnahme mit festen Schwellen."""
    candidates = module.swd_candidates(signal)
    if len(candidates["acc_peak"]) == 0:
        return 0
    ok = ((candidates["acc_peak"] >= thresholds["T_a_g"])
          & (candidates["gyro_max"] >= thresholds["T_w_dps"])
          & (candidates["tilt_deg"] >= thresholds["T_tilt_deg"]))
    if thresholds["T_ff_g"] is not None:
        ok &= candidates["freefall_min"] < thresholds["T_ff_g"]
    return int(ok.any())


def python_reference(window_info, windows_q, recording_info, recordings_q, thresholds, models):
    """
    Entscheidungen von Python auf genau den gerundeten Daten, die auch das Board bekommt.

    Rückgabe:
        DataFrame mit Spalten Typ (E = Fenster, A = Aufnahme), Methode, Index, Entscheidung, p.
    """
    module = load_threshold_module()
    windows = dequantize(windows_q)
    acc_max = np.linalg.norm(windows[:, :, 0:3], axis=2).max(1)
    gyro_max = np.linalg.norm(windows[:, :, 3:6], axis=2).max(1)
    rows = []

    def add(kind, method, values, probabilities):
        for index, (decision, p) in enumerate(zip(values, probabilities)):
            rows.append(dict(Typ=kind, Methode=method, Index=index, Entscheidung=int(decision), p=float(p)))

    for method in ("SW_acc", "SW_acc_gyro"):
        t = thresholds[method]
        decision = (acc_max >= t["T_a_g"]) & (gyro_max >= t["T_w_dps"])
        add("E", method, decision, decision.astype(float))
    features = window_features(windows, use_gyro=True)
    for fs_name, columns in (("acc", slice(0, 13)), ("acc_gyro", slice(None))):
        info = models[fs_name]
        p = info["model"].predict_proba(features[:, columns])[:, 1]
        add("E", f"RF_{fs_name}", p >= 0.5, p)
        gate_open = acc_max >= info["gate_g"]
        p_hybrid = np.where(gate_open, p, 0.0)
        add("E", f"HYB_{fs_name}", p_hybrid >= 0.5, p_hybrid)
    for method in ("SWD_acc", "SWD_acc_gyro"):
        decisions = [swd_decision(module, dequantize(r), thresholds[method]) for r in recordings_q]
        add("A", method, decisions, np.array(decisions, dtype=float))
    return pd.DataFrame(rows)


def c_array(values, per_line=12):
    """Formatiert eine Zahlenfolge als C-Initialisierer (mehrere Zeilen)."""
    values = [str(int(v)) for v in values]
    lines = [", ".join(values[i:i + per_line]) for i in range(0, len(values), per_line)]
    return ",\n    ".join(lines)


def write_config_header(thresholds, models, holdout):
    """Schreibt firmware/sturz_benchmark/sturz_config.h mit allen Konstanten (Festkomma)."""
    fs = config.FS
    window_len, _ = window_params()

    def cos2_q12(tilt_deg):
        if tilt_deg <= 0:
            return 4096   # Stufe 2 aus
        return int(math.floor(math.cos(math.radians(tilt_deg)) ** 2 * 4096))

    def freefall(t):
        return 0 if t is None else squared_threshold(t, ACC_UNITS_PER_G)

    sw_acc, sw_gyro = thresholds["SW_acc"], thresholds["SW_acc_gyro"]
    swd_acc, swd_gyro = thresholds["SWD_acc"], thresholds["SWD_acc_gyro"]
    lines = [
        "/* sturz_config.h - automatisch erzeugt von 06_export.py, nicht von Hand ändern. */",
        "#ifndef STURZ_CONFIG_H", "#define STURZ_CONFIG_H", "",
        f'#define STURZ_TEST_PROBAND "{holdout}"',
        f"#define STURZ_FS {fs}",
        f"#define STURZ_FENSTER_LAENGE {window_len}",
        f"#define STURZ_ACC_SKALA {1 / ACC_UNITS_PER_G:.6f}f    /* mg -> g */",
        f"#define STURZ_GYRO_SKALA {1 / GYRO_UNITS_PER_DPS:.6f}f   /* 0,1 °/s -> °/s */",
        "#define STURZ_RF_SCHWELLE 0.5f", "",
        f"/* SW_acc: T_a = {sw_acc['T_a_g']} g (Fold {holdout}) */",
        f"#define STURZ_SW_ACC_T2 {squared_threshold(sw_acc['T_a_g'], ACC_UNITS_PER_G)}u",
        f"/* SW_acc_gyro: T_a = {sw_gyro['T_a_g']} g, T_w = {sw_gyro['T_w_dps']} °/s */",
        f"#define STURZ_SW_ACC_GYRO_T2 {squared_threshold(sw_gyro['T_a_g'], ACC_UNITS_PER_G)}u",
        f"#define STURZ_SW_ACC_GYRO_GYRO_T2 {squared_threshold(sw_gyro['T_w_dps'], GYRO_UNITS_PER_DPS)}u", "",
        f"/* SWD_acc: {swd_acc} */",
        f"#define STURZ_SWD_ACC_T2 {squared_threshold(swd_acc['T_a_g'], ACC_UNITS_PER_G)}u",
        f"#define STURZ_SWD_ACC_FREIFALL_T2 {freefall(swd_acc['T_ff_g'])}u",
        f"#define STURZ_SWD_ACC_COS2_Q12 {cos2_q12(swd_acc['T_tilt_deg'])}u",
        f"/* SWD_acc_gyro: {swd_gyro} */",
        f"#define STURZ_SWD_ACC_GYRO_T2 {squared_threshold(swd_gyro['T_a_g'], ACC_UNITS_PER_G)}u",
        f"#define STURZ_SWD_ACC_GYRO_GYRO_T2 {squared_threshold(swd_gyro['T_w_dps'], GYRO_UNITS_PER_DPS)}u",
        f"#define STURZ_SWD_ACC_GYRO_FREIFALL_T2 {freefall(swd_gyro['T_ff_g'])}u",
        f"#define STURZ_SWD_ACC_GYRO_COS2_Q12 {cos2_q12(swd_gyro['T_tilt_deg'])}u", "",
        "/* Zeitbereiche der mehrstufigen Schwelle in Messwerten relativ zum Aufprall */",
        f"#define STURZ_SWD_GYRO_HALB {int(config.SWD_GYRO_HALF_WINDOW_S * fs)}",
        f"#define STURZ_SWD_FREIFALL_START ({int(config.SWD_FREEFALL_WINDOW_S[0] * fs)})",
        f"#define STURZ_SWD_FREIFALL_STOP ({int(config.SWD_FREEFALL_WINDOW_S[1] * fs)})",
        f"#define STURZ_SWD_VOR_START ({int(config.SWD_PRE_WINDOW_S[0] * fs)})",
        f"#define STURZ_SWD_VOR_STOP ({int(config.SWD_PRE_WINDOW_S[1] * fs)})",
        f"#define STURZ_SWD_NACH_START ({int(config.SWD_POST_WINDOW_S[0] * fs)})",
        f"#define STURZ_SWD_NACH_STOP ({int(config.SWD_POST_WINDOW_S[1] * fs)})", "",
        f"/* Hybrid-Vorfilter (aus den Trainingsprobanden des Modells): "
        f"{models['acc']['gate_g']:.4f} g bzw. {models['acc_gyro']['gate_g']:.4f} g */",
        f"#define STURZ_VORFILTER_ACC_T2 {squared_threshold(models['acc']['gate_g'], ACC_UNITS_PER_G)}u",
        f"#define STURZ_VORFILTER_ACC_GYRO_T2 {squared_threshold(models['acc_gyro']['gate_g'], ACC_UNITS_PER_G)}u",
        "", "#endif", "",
    ]
    (SKETCH_DIR / "sturz_config.h").write_text("\n".join(lines), encoding="utf-8")


def write_testdata_header(window_info, windows_q, recording_info, recordings_q, holdout):
    """Schreibt firmware/sturz_benchmark/testdaten.h (Testfenster und Testaufnahmen als int16)."""
    starts = np.cumsum([0] + [len(r) for r in recordings_q[:-1]])
    all_samples = np.concatenate(recordings_q)
    lines = [
        "/* testdaten.h - automatisch erzeugt von 06_export.py, nicht von Hand ändern.",
        f" * Proband {holdout}: {len(windows_q)} Testfenster, {len(recordings_q)} Testaufnahmen.",
        " * Werte: Beschleunigung in mg, Drehrate in 0,1 °/s. */",
        "#ifndef STURZ_TESTDATEN_H", "#define STURZ_TESTDATEN_H", "", "#include <stdint.h>", "",
        f"#define STURZ_N_TESTFENSTER {len(windows_q)}",
        f"static const int16_t sturz_testfenster[STURZ_N_TESTFENSTER][{windows_q.shape[1]}][6] = {{",
    ]
    for window in windows_q:
        lines.append("  {" + ", ".join("{" + ", ".join(str(int(v)) for v in row) + "}" for row in window) + "},")
    lines += ["};", "",
              f"#define STURZ_N_TESTAUFNAHMEN {len(recordings_q)}",
              f"static const int32_t sturz_aufnahme_start[STURZ_N_TESTAUFNAHMEN] = {{{c_array(starts)}}};",
              f"static const int32_t sturz_aufnahme_laenge[STURZ_N_TESTAUFNAHMEN] = "
              f"{{{c_array([len(r) for r in recordings_q])}}};",
              f"static const int16_t sturz_aufnahme_daten[{len(all_samples)}][6] = {{"]
    for row in all_samples:
        lines.append("  {" + ", ".join(str(int(v)) for v in row) + "},")
    lines += ["};", "", "#endif", ""]
    (SKETCH_DIR / "testdaten.h").write_text("\n".join(lines), encoding="utf-8")
    size = windows_q.nbytes + all_samples.nbytes
    print(f"  Testdaten: {len(windows_q)} Fenster, {len(recordings_q)} Aufnahmen, {size / 1024:.0f} KiB im Flash")


def parse_decisions(text):
    """Liest E- und A-Zeilen (Board oder PC-Test) in eine Tabelle."""
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if parts[0] == "E" and len(parts) == 5:
            rows.append(dict(Typ="E", Methode=parts[1], Index=int(parts[2]), Entscheidung=int(parts[3]),
                             p=float(parts[4])))
        elif parts[0] == "A" and len(parts) == 4:
            rows.append(dict(Typ="A", Methode=parts[1], Index=int(parts[2]), Entscheidung=int(parts[3]),
                             p=float(parts[3])))
    return pd.DataFrame(rows)


def compare(reference, other, label):
    """
    Übereinstimmung der Entscheidungen je Methode in Prozent.

    Rückgabe:
        DataFrame mit Methode, n, gleich, Uebereinstimmung_Prozent, max. Abweichung von p.
    """
    merged = reference.merge(other, on=["Typ", "Methode", "Index"], suffixes=("_python", f"_{label}"))
    rows = []
    for method, group in merged.groupby("Methode", sort=False):
        same = int((group.Entscheidung_python == group[f"Entscheidung_{label}"]).sum())
        rows.append(dict(Methode=method, Einheit="Aufnahme" if group.Typ.iloc[0] == "A" else "Fenster",
                         n=len(group), gleich=same, Uebereinstimmung_Prozent=100 * same / len(group),
                         p_max_Abweichung=float((group.p_python - group[f"p_{label}"]).abs().max())))
    return pd.DataFrame(rows)


def run_host_test():
    """Übersetzt firmware/host_test/host_test.c mit gcc (als C und als C++) und gibt die Ausgabe zurück."""
    binary = HOST_DIR / "host_test"
    command = ["gcc", "-O2", "-std=c11", "-Wall", "-I", str(SKETCH_DIR), str(HOST_DIR / "host_test.c"),
               "-o", str(binary), "-lm"]
    subprocess.run(command, check=True)
    # Zusätzlich als C++ prüfen, weil die Arduino-Umgebung .ino-Dateien als C++ übersetzt.
    subprocess.run(["g++", "-fsyntax-only", "-x", "c++", "-I", str(SKETCH_DIR),
                    str(HOST_DIR / "host_test.c")], check=True)
    return subprocess.run([str(binary)], capture_output=True, text=True, check=True).stdout


def write_model_sizes(rf_rows):
    """
    Schreibt results/ff3_modellgroessen.csv: RF übersetzt (Flash, RAM) und CNN int8.

    Beim CNN ist die .tflite-Datei selbst das, was als Konstante in den Flash kommt
    (Gewichte und Graph). Die Laufzeitbibliothek TensorFlow Lite Micro und der
    Arbeitsspeicher für die Zwischenergebnisse (Tensor-Arena) kommen hinzu und sind
    hier NICHT enthalten.
    """
    rows = list(rf_rows)
    for name in ("acc", "acc_gyro"):
        path = config.MODELS_DIR / f"cnn_{name}_int8.tflite"
        if path.exists():
            rows.append(dict(Modell=f"CNN_{name}_int8",
                             Art="1D-CNN int8 (TFLite-Datei, ohne TFLM-Laufzeit und Tensor-Arena)",
                             Datei=path.name, Flash_Byte=path.stat().st_size,
                             Compiler="keine (Datei wird unverändert eingebunden)"))
    # convert_dtypes: Ganzzahlen bleiben Ganzzahlen, auch wenn beim CNN Felder leer sind (50 statt 50.0).
    table = pd.DataFrame(rows).convert_dtypes()
    table.to_csv(config.RESULTS_DIR / "ff3_modellgroessen.csv", index=False)
    print(table[["Modell", "Flash_Byte", "RAM_statisch_Byte", "Compiler"]].to_string(index=False))


def load_ff3_table():
    """Lädt results/ff3_messungen.csv oder legt die Vorlage an (vorhandene Messwerte bleiben erhalten)."""
    path = config.RESULTS_DIR / "ff3_messungen.csv"
    if path.exists():
        return pd.read_csv(path)
    table = pd.DataFrame([dict(Methode=m, Sensoren=s) for m, s in FF3_METHODS], columns=FF3_COLUMNS)
    return table


def save_ff3_table(table):
    table.to_csv(config.RESULTS_DIR / "ff3_messungen.csv", index=False)


def evaluate_serial_log(path, reference):
    """Vergleicht die Board-Ausgabe mit Python und trägt Latenzen und Übereinstimmung ein."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    board = parse_decisions(text)
    agreement = compare(reference, board, "board")
    agreement.to_csv(config.RESULTS_DIR / "ff3_gleichheit_board.csv", index=False, float_format="%.4f")
    print("\n=== Board gegen Python ===")
    print(agreement.to_string(index=False, float_format="%.2f"))

    table = load_ff3_table()
    latency = {}
    for line in text.splitlines():
        parts = line.strip().split(",")
        if parts[0] == "L" and len(parts) == 7:
            latency[(parts[1], parts[2])] = float(parts[4])
    for index, row in table.iterrows():
        method = row.Methode
        if method.startswith("SWD"):
            table.loc[index, "Latenz_gesamt_us"] = latency.get((method, "je_Messwert"))
        else:
            table.loc[index, "Latenz_Merkmale_us"] = latency.get((method, "Merkmale"))
            table.loc[index, "Latenz_Modell_us"] = latency.get((method, "Modell"))
            table.loc[index, "Latenz_gesamt_us"] = latency.get((method, "gesamt"))
        match = agreement[agreement.Methode == method]
        if len(match):
            table.loc[index, "Uebereinstimmung_Python"] = round(float(match.Uebereinstimmung_Prozent.iloc[0]), 2)
    save_ff3_table(table)
    print("Hinweis: SWD-Latenz ist je Messwert (Aufnahme-Puffer), die übrigen je Fenster.")


def evaluate_memory_logs(directory):
    """
    Liest die Ausgaben von arduino-cli compile (eine Datei je Build, Name wie in BUILDS)
    und trägt Flash und RAM als Differenz zum leeren Build ein.
    """
    # Englische und deutsche Ausgabe von arduino-cli
    pattern_flash = re.compile(r"(?:Sketch uses|Der Sketch verwendet) (\d+) [Bb]ytes")
    pattern_ram = re.compile(r"(?:Global variables use|Globale Variablen verwenden) (\d+) [Bb]ytes")
    sizes = {}
    for name in BUILDS:
        path = directory / f"{name}.txt"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        flash, ram = pattern_flash.search(text), pattern_ram.search(text)
        if flash and ram:
            sizes[name] = (int(flash.group(1)), int(ram.group(1)))
    if "leer" not in sizes:
        raise SystemExit(f"Kein leerer Build gefunden ({directory / 'leer.txt'}).")
    table = load_ff3_table()
    rows = []
    for name, (flash, ram) in sizes.items():
        rows.append(dict(Build=name, Flash_Byte=flash, RAM_Byte=ram,
                         Flash_Differenz=flash - sizes["leer"][0], RAM_Differenz=ram - sizes["leer"][1]))
        for method in BUILDS[name][2]:
            table.loc[table.Methode == method, "Flash_Byte"] = flash - sizes["leer"][0]
            table.loc[table.Methode == method, "RAM_Byte"] = ram - sizes["leer"][1]
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "ff3_speicher_builds.csv", index=False)
    save_ff3_table(table)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Hinweis: RAM_Byte ist nur der statische RAM (globale Variablen); der Stack kommt hinzu.")


def check_holdout_equals_loso(meta, signals, models, holdout):
    """
    Prüft, ob das Holdout-Modell dieselben Ergebnisse liefert wie das LOSO-Modell des Folds.

    Das Holdout-Modell wird auf allen Schiebefenstern des Probanden (ungerundete Daten)
    ausgewertet; das höchste p je Aufnahme wird mit der Spalte score aus
    predictions_RF_*.csv verglichen (dort auf 4 Stellen gerundet).
    """
    window_len, step_len = window_params()
    indices = np.where(meta.subject.to_numpy() == holdout)[0]
    for fs_name, columns in (("acc", slice(0, 13)), ("acc_gyro", slice(None))):
        loso = pd.read_csv(config.RESULTS_DIR / f"predictions_RF_{fs_name}.csv").set_index("recording_id")
        differences = []
        for index in indices:
            signal = signals[index]
            windows = make_windows(signal, sliding_starts(len(signal), window_len, step_len), window_len)
            p = models[fs_name]["model"].predict_proba(window_features(windows, use_gyro=True)[:, columns])[:, 1]
            differences.append(abs(round(float(p.max()), 4) - loso.score[meta.recording_id[index]]))
        print(f"  Holdout-Modell RF_{fs_name} gegen LOSO-Fold {holdout}: "
              f"größte Abweichung des score {max(differences):.4f} über {len(indices)} Aufnahmen")


def main():
    """Export, Testdaten, PC-Prüfung und FF3-Vorlagen; optional Auswertung von Board-Ausgaben."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", default="SA01", help="Proband für Board-Test (Standard SA01)")
    parser.add_argument("--zufallsfenster", type=int, default=1,
                        help="zusätzliche zufällige Testfenster je Aufnahme (Standard 1)")
    parser.add_argument("--serial-log", type=str, help="gespeicherte Serial-Ausgabe des Boards auswerten")
    parser.add_argument("--speicher-logs", type=str, help="Ordner mit den arduino-cli-Ausgaben je Build")
    args = parser.parse_args()
    holdout = args.holdout.upper()

    meta, signals = load_dataset()
    models = load_holdout_models(holdout)
    thresholds = fold_thresholds(holdout)
    window_info, windows_q, recording_info, recordings_q = select_test_data(
        meta, signals, holdout, args.zufallsfenster)
    reference = python_reference(window_info, windows_q, recording_info, recordings_q, thresholds, models)

    if args.serial_log:
        evaluate_serial_log(config.PROJECT_DIR / args.serial_log, reference)
    if args.speicher_logs:
        evaluate_memory_logs(config.PROJECT_DIR / args.speicher_logs)
        print("\nÜbersetzte Modellgrößen (nach der Arduino-Installation mit dem ARM-Compiler):")
        write_model_sizes(model_size_rows(models))
    if args.serial_log or args.speicher_logs:
        return

    print("Exportiere Random Forests mit emlearn ...")
    export_random_forests(models)
    write_config_header(thresholds, models, holdout)
    write_testdata_header(window_info, windows_q, recording_info, recordings_q, holdout)
    window_info.to_csv(FIRMWARE_DIR / "testfenster_info.csv", index_label="Index")
    recording_info.to_csv(FIRMWARE_DIR / "testaufnahmen_info.csv", index_label="Index")
    reference.to_csv(FIRMWARE_DIR / "referenz_python.csv", index=False)

    # Ist das Holdout-Modell dasselbe wie das LOSO-Modell dieses Folds? Dann sind die
    # Board-Ergebnisse direkt mit der LOSO-Auswertung vergleichbar.
    check_holdout_equals_loso(meta, signals, models, holdout)

    print("Übersetze und starte den C-Code auf dem PC ...")
    host = parse_decisions(run_host_test())
    agreement = compare(reference, host, "c")
    agreement.to_csv(config.RESULTS_DIR / "ff3_gleichheit_host.csv", index=False, float_format="%.4f")
    print("\n=== C-Code (PC) gegen Python ===")
    print(agreement.to_string(index=False, float_format="%.4f"))

    print("\nÜbersetzte Modellgrößen:")
    write_model_sizes(model_size_rows(models))
    table = load_ff3_table()
    save_ff3_table(table)
    print(f"\nVorlage {config.RESULTS_DIR / 'ff3_messungen.csv'} bereit, "
          f"Modellgrößen in {config.RESULTS_DIR / 'ff3_modellgroessen.csv'}")
    write_run_info("06_export.py", dict(optionen=vars(args)))


if __name__ == "__main__":
    main()
