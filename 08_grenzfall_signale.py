"""
08_grenzfall_signale.py - Zusatzauswertung: Signalmerkmale der Grenzfälle (Ursachenanalyse zu FF1/FF2).

Zweck:
    Die Vorhersagedateien sagen nur, WELCHE Aufnahme falsch eingeordnet wurde.
    Dieses Skript schaut in die Signale dieser Aufnahmen und beantwortet, WARUM:
      - Mehrstufige Schwelle (SWD): An welcher Stufe scheitert ein übersehener Sturz
        (Aufprall zu schwach, Lageänderung zu klein, Drehrate zu klein)? Welche
        Werte hatte der Aufprall, der einen Fehlalarm ausgelöst hat?
      - Statische Schwelle (SW): Werden die Entscheidungen aus den gespeicherten
        Schwellen genau nachgebildet? (Prüfung, dass Cache und Vorhersagen zusammenpassen)
      - Sensor: Erreicht die Beschleunigung oder die Drehrate im Rohsignal (200 Hz,
        ungefiltert) die Messbereichsgrenze (ADXL345 ±16 g, ITG3200 ±2000 °/s)?
        Wie stark senkt der 5-Hz-Tiefpass die Spitzen?
      - Haltung: Neigung des Rumpfes gegen die Senkrechte am Anfang und am Ende der
        Aufnahme sowie vor und nach der größten Spitze.
      - Merkmale des Fensters um die größte Spitze (dieselben 20 Merkmale wie beim RF):
        Unterscheiden sich falsch eingeordnete Aufnahmen von richtig eingeordneten
        Aufnahmen DERSELBEN Aktivität?

    Es wird nichts neu trainiert. Alle Entscheidungen kommen aus results/predictions_*.csv
    (LOSO). Das Skript beschreibt nur die Signale dazu.

Annahme (bitte im Text so kennzeichnen):
    Die Neigung gegen die Senkrechte wird aus der y-Achse des Sensors berechnet. Laut
    Sucerquia et al. (2017) zeigt die y-Achse beim Stehen in Richtung der Schwerkraft
    (Gerät als Gürtelschnalle an der Hüfte). 0° = aufrecht, 90° = waagerecht (liegend).
    Wie genau jeder Proband das Gerät trug, ist nicht bekannt.

Wie passt die Datei ins Projekt?
    Braucht den Cache aus 01 (bzw. den SisFall-Ordner) und die Ergebnisse aus 02 bis 05.
    Ändert keine bestehende Ergebnisdatei.

Aufruf:
    python 08_grenzfall_signale.py                  (alles, liest einmal alle Rohdateien: einige Minuten)
    python 08_grenzfall_signale.py --ohne-rohdaten  (ohne Sensorgrenzen und ungefilterte Spitzen, schneller)

Ergebnisse in results/:
    grenzfall_signale.csv             je Aufnahme: Signalmerkmale, Entscheidungen aller Methoden, Fehler
    grenzfall_swd_stufen.csv          je SWD-Fehler: entscheidende Stufe und Werte
    grenzfall_merkmalsvergleich.csv   je Methode und Aktivität (mind. 3 Fehler): Median falsch gegen richtig
    grenzfall_sensorgrenzen.csv       je Aktivität: Anteil Aufnahmen an der Messbereichsgrenze, Spitzen roh/gefiltert
    grenzfall_swd_streuung.pdf/.png   Aufprall gegen Lageänderung mit den SWD-Schwellen, Fehler markiert
"""
import argparse
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from evaluation import write_run_info
from plotting import save_figure
from preprocessing import (acc_magnitude, feature_names, gyro_magnitude, make_windows,
                           peak_window_starts, sliding_starts, window_features, window_params)
from sisfall_loader import ACTIVITIES, find_files, load_dataset, read_sisfall_file

# Der Dateiname beginnt mit einer Ziffer, deshalb geht "import 02_schwellenwert" nicht.
# importlib lädt das Modul trotzdem; main() wird dabei NICHT ausgeführt.
schwelle = importlib.import_module("02_schwellenwert")

METHODS = ["SW_acc", "SW_acc_gyro", "SWD_acc", "SWD_acc_gyro", "RF_acc", "RF_acc_gyro",
           "HYB_acc", "HYB_acc_gyro", "CNN_acc", "CNN_acc_gyro"]

# Grenzen der Messbereiche im Rohsignal (etwas unter dem Nennwert, weil die
# Umrechnung in g bzw. °/s nicht genau auf dem Nennwert landet).
ACC_LIMIT_G = 15.9      # ADXL345: ±16 g
GYRO_LIMIT_DPS = 1990   # ITG3200: ±2000 °/s

# Merkmale, die im Vergleich "falsch gegen richtig" gezeigt werden.
COMPARE_COLUMNS = [
    "a_max", "w_max", "a_max_roh", "swd_aufprall_g", "swd_lage_grad",
    "neigung_start_grad", "neigung_ende_grad", "lage_vor_nach_spitze_grad",
    "freifall_min_g", "ruhe_std_nach_g",
    "pf_a_std", "pf_a_jerk_max", "pf_tilt_change_deg", "pf_w_max", "pf_w_integral_deg",
    "n_fenster",
]


def load_predictions(meta):
    """
    Liest die Entscheidungen aller Methoden und hängt sie an meta an (über recording_id).

    Bricht ab, wenn eine Aufnahme fehlt oder das Label nicht passt.
    """
    table = meta[["recording_id", "subject", "group", "activity", "is_fall"]].copy()
    for method in METHODS:
        # Fehlt eine Datei (z. B. CNN noch nicht gerechnet), läuft der Rest trotzdem.
        path = config.RESULTS_DIR / f"predictions_{method}.csv"
        if not path.exists():
            print(f"WARNUNG: {path.name} fehlt, Methode wird übersprungen")
            continue
        pred = pd.read_csv(path)
        # Über recording_id zusammenführen (nicht über die Zeilenreihenfolge).
        # validate="one_to_one" bricht ab, wenn eine Aufnahme doppelt vorkommt.
        merged = table[["recording_id", "is_fall"]].merge(
            pred[["recording_id", "is_fall", "pred"] + (["score"] if "score" in pred else [])],
            on="recording_id", how="left", suffixes=("", "_pred"), validate="one_to_one")
        if merged.pred.isna().any():
            raise SystemExit(f"{path.name}: {int(merged.pred.isna().sum())} Aufnahmen fehlen")
        if (merged.is_fall != merged.is_fall_pred).any():
            raise SystemExit(f"{path.name}: Labels passen nicht zu meta")
        table[method] = merged.pred.astype(int).to_numpy()
        # 1 = diese Methode hat die Aufnahme falsch eingeordnet (Fehlalarm oder übersehen)
        table[f"{method}_falsch"] = (table[method] != table.is_fall).astype(int)
        if "score" in merged:
            table[f"{method}_score"] = merged.score.to_numpy()
    return table


def fold_thresholds():
    """Gewählte Schwellen je Testproband (LOSO-Fold) aus 02."""
    sw = pd.read_csv(config.RESULTS_DIR / "sw_gewaehlte_schwellen.csv")
    swd = pd.read_csv(config.RESULTS_DIR / "swd_gewaehlte_schwellen.csv")
    result = {}
    for method, table in (("SW_acc", sw), ("SW_acc_gyro", sw), ("SWD_acc", swd), ("SWD_acc_gyro", swd)):
        part = table[table.methode == method].set_index("test_proband")
        result[method] = part
    return result


def tilt_from_vertical(vector):
    """Winkel (Grad) zwischen einem mittleren a-Vektor und der y-Achse des Sensors (0° = aufrecht)."""
    # abs(): Ob das Gerät "richtig herum" oder umgedreht getragen wird, spielt keine Rolle.
    # + 1e-9 verhindert eine Division durch 0.
    norm = np.linalg.norm(vector) + 1e-9
    return float(np.degrees(np.arccos(np.clip(abs(vector[1]) / norm, 0, 1))))


def angle_between(v1, v2):
    """Winkel (Grad) zwischen zwei Vektoren."""
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1, 1))))


def mean_vector(acc, start, stop):
    """Mittlerer a-Vektor über [start, stop), auf die Aufnahme begrenzt."""
    n = len(acc)
    start, stop = int(min(max(start, 0), n)), int(min(max(stop, 0), n))
    if stop <= start:
        start, stop = max(min(stop, n) - 1, 0), max(min(stop, n), 1)
    return acc[start:stop].mean(axis=0)


def swd_decision(candidates, thresholds, use_gyro):
    """
    Bildet die SWD-Entscheidung aus den Kandidaten nach und bestimmt die entscheidende Stufe.

    Rückgabe: dict mit alarm (0/1), stufe (Text), Aufprall und Lage des "knappsten"
    Kandidaten (der am nächsten an beiden Schwellen liegt) bzw. des auslösenden Kandidaten.
    """
    t_a = float(thresholds.T_a_g)
    t_tilt = float(thresholds.T_tilt_deg)
    t_w = float(thresholds.T_w_dps) if use_gyro else 0.0
    # Leeres T_ff (Stufe "freier Fall" aus) wird zu unendlich: min |a| < unendlich ist immer wahr.
    # Genau so macht es swd_alarm_matrix in 02.
    t_ff = np.inf if pd.isna(thresholds.T_ff_g) else float(thresholds.T_ff_g)
    acc_peak = candidates["acc_peak"]
    if len(acc_peak) == 0:
        return dict(alarm=0, stufe="kein Kandidat (keine Spitze >= 1,2 g)",
                    aufprall_g=np.nan, lage_grad=np.nan, drehrate_dps=np.nan)
    # Dieselben Bedingungen wie in 02 (>= bzw. <), je Kandidat ein True/False:
    ok_acc = acc_peak >= t_a
    ok_tilt = candidates["tilt_deg"] >= t_tilt
    ok_gyro = candidates["gyro_max"] >= t_w
    ok_ff = candidates["freefall_min"] < t_ff
    ok = ok_acc & ok_tilt & ok_gyro & ok_ff
    if ok.any():
        # Auslösender Kandidat = der mit dem größten Aufprall unter denen, die alles erfüllen
        index = int(np.argmax(np.where(ok, acc_peak, -np.inf)))
        stufe = "Alarm: Aufprall und Lageänderung erfüllt"
    else:
        # Knappster Kandidat: größtes min(Aufprall/T_a, Lage/T_tilt)
        ratio_tilt = candidates["tilt_deg"] / t_tilt if t_tilt > 0 else np.full(len(acc_peak), np.inf)
        index = int(np.argmax(np.minimum(acc_peak / t_a, ratio_tilt)))
        # Die Stufen werden der Reihe nach geprüft: Die erste, an der ALLE Kandidaten
        # scheitern, gilt als entscheidende Stufe.
        if not ok_acc.any():
            stufe = "Aufprall zu schwach (max |a| < T_a)"
        elif not (ok_acc & ok_tilt).any():
            stufe = "Lageänderung zu klein (< T_tilt)"
        elif not (ok_acc & ok_tilt & ok_gyro).any():
            stufe = "Drehrate zu klein (< T_w)"
        else:
            stufe = "freier Fall nicht erkannt"
    return dict(alarm=int(ok.any()), stufe=stufe, aufprall_g=float(acc_peak[index]),
                lage_grad=float(candidates["tilt_deg"][index]), drehrate_dps=float(candidates["gyro_max"][index]))


def describe_recordings(meta, signals, table, thresholds, use_raw):
    """Signalmerkmale je Aufnahme und nachgebildete Entscheidungen von SW und SWD."""
    fs = config.FS
    window_len, step_len = window_params()
    pf_names = feature_names(True)
    rows, swd_rows = [], []
    # Pfade der Rohdateien so suchen wie der Loader (rekursiv). Die Dateien können in einem
    # Unterordner liegen (z. B. SisFall_dataset/SisFall_dataset/SA01/...), deshalb reicht
    # SISFALL_DIR / recording_id nicht. Schlüssel = recording_id ("Ordner/Datei").
    raw_paths = {f"{path.parent.name}/{path.name}": path
                 for path, *_ in find_files(config.SISFALL_DIR)} if use_raw else {}
    for index, signal in enumerate(signals):
        rec = meta.iloc[index]
        subject = rec.subject
        acc = signal[:, 0:3].astype(float)
        a = acc_magnitude(signal)
        w = gyro_magnitude(signal)
        peak = int(np.argmax(a))
        # Schiebefenster wie in 02: je Fenster das größte |a| und das größte |w|
        starts = sliding_starts(len(signal), window_len, step_len)
        a_win = make_windows(a[:, None], starts, window_len)[:, :, 0].max(1)
        w_win = make_windows(w[:, None], starts, window_len)[:, :, 0].max(1)

        row = dict(recording_id=rec.recording_id, n_fenster=len(starts),
                   a_max=float(a.max()), w_max=float(w.max()), zeit_spitze_s=peak / fs)

        # Statische Schwelle nachbilden (Schwellen des Folds, in dem dieser Proband Test war).
        # Bei SW_acc ist T_w = 0, die Gyro-Bedingung ist dann immer erfüllt.
        for method in ("SW_acc", "SW_acc_gyro"):
            th = thresholds[method].loc[subject]
            alarm = np.any((a_win >= th.T_a_g) & (w_win >= th.T_w_dps))
            row[f"{method}_nachgebildet"] = int(alarm)
        th = thresholds["SW_acc_gyro"].loc[subject]
        impact = a_win >= th.T_a_g
        row["w_max_in_aufprallfenstern"] = float(w_win[impact].max()) if impact.any() else np.nan

        # Mehrstufige Schwelle nachbilden
        candidates = schwelle.swd_candidates(signal)
        for method, use_gyro in (("SWD_acc", False), ("SWD_acc_gyro", True)):
            decision = swd_decision(candidates, thresholds[method].loc[subject], use_gyro)
            row[f"{method}_nachgebildet"] = decision["alarm"]
            if method == "SWD_acc":
                row["swd_aufprall_g"] = decision["aufprall_g"]
                row["swd_lage_grad"] = decision["lage_grad"]
            swd_rows.append(dict(recording_id=rec.recording_id, methode=method, **decision))

        # Haltung: mittlerer a-Vektor (Schwerkraftrichtung) in der ersten und letzten Sekunde
        # sowie vor [t-2 s, t-1 s] und nach [t+1 s, t+3 s] der größten Spitze (wie bei SWD)
        one_s = int(fs)
        start_vec, end_vec = mean_vector(acc, 0, one_s), mean_vector(acc, len(acc) - one_s, len(acc))
        before = mean_vector(acc, peak - 2 * fs, peak - fs)
        after = mean_vector(acc, peak + fs, peak + 3 * fs)
        row.update(neigung_start_grad=tilt_from_vertical(start_vec), neigung_ende_grad=tilt_from_vertical(end_vec),
                   lage_start_ende_grad=angle_between(start_vec, end_vec),
                   lage_vor_nach_spitze_grad=angle_between(before, after),
                   freifall_min_g=float(a[max(peak - fs, 0):peak + 1].min()),
                   ruhe_std_nach_g=float(a[peak + fs:peak + 3 * fs].std()) if peak + fs < len(a) else np.nan)

        # RF-Merkmale des Fensters mit der größten Spitze in der Mitte
        pw_start = peak_window_starts(len(signal), peak, window_len, (0.5,))
        features = window_features(make_windows(signal, pw_start, window_len), use_gyro=True)[0]
        row.update({f"pf_{name}": float(value) for name, value in zip(pf_names, features)})

        # Rohsignal (200 Hz, ohne Tiefpass): Messbereichsgrenzen und ungefilterte Spitzen.
        # Im gefilterten 50-Hz-Signal sieht man die Sättigung nicht mehr.
        if use_raw:
            raw = read_sisfall_file(raw_paths[rec.recording_id])
            raw_a = np.linalg.norm(raw[:, 0:3], axis=1)
            raw_w = np.linalg.norm(raw[:, 3:6], axis=1)
            row.update(a_max_roh=float(raw_a.max()), w_max_roh=float(raw_w.max()),
                       acc_an_grenze=int((np.abs(raw[:, 0:3]) >= ACC_LIMIT_G).any()),
                       gyro_an_grenze=int((np.abs(raw[:, 3:6]) >= GYRO_LIMIT_DPS).any()),
                       n_messwerte_acc_an_grenze=int((np.abs(raw[:, 0:3]) >= ACC_LIMIT_G).any(axis=1).sum()))
        rows.append(row)
        if (index + 1) % 500 == 0:
            print(f"  {index + 1}/{len(signals)} Aufnahmen ausgewertet ...")
    features = table.merge(pd.DataFrame(rows), on="recording_id", validate="one_to_one")
    return features, pd.DataFrame(swd_rows)


def check_reproduction(features):
    """Vergleicht nachgebildete SW-/SWD-Entscheidungen mit den gespeicherten Vorhersagen."""
    print("\n=== Prüfung: Nachbildung der Schwellenwert-Entscheidungen ===")
    ok = True
    for method in ("SW_acc", "SW_acc_gyro", "SWD_acc", "SWD_acc_gyro"):
        if method not in features:
            continue
        diff = int((features[f"{method}_nachgebildet"] != features[method]).sum())
        print(f"  {method}: {diff} Abweichungen von {len(features)}")
        ok &= diff == 0
    if not ok:
        print("  ACHTUNG: Cache und Vorhersagen passen nicht genau zusammen. Die Merkmale unten\n"
              "  beschreiben dann nicht exakt die Entscheidungen. Vorher 02_schwellenwert.py neu laufen lassen.")
    return ok


def swd_error_stages(features, swd_table):
    """Entscheidende Stufe je SWD-Fehler (Fehlalarm oder übersehener Sturz)."""
    merged = swd_table.merge(features[["recording_id", "subject", "activity", "is_fall"]], on="recording_id")
    rows = []
    for method in ("SWD_acc", "SWD_acc_gyro"):
        part = merged[merged.methode == method]
        wrong = part[part.alarm != part.is_fall]
        rows.append(wrong)
        print(f"\n=== {method}: entscheidende Stufe bei den Fehlern ===")
        print(wrong.groupby(["activity", "stufe"]).size().rename("Anzahl").to_string())
    result = pd.concat(rows)
    result.to_csv(config.RESULTS_DIR / "grenzfall_swd_stufen.csv", index=False, float_format="%.3f")
    return result


def compare_wrong_right(features):
    """Median der Merkmale: falsch gegen richtig eingeordnete Aufnahmen derselben Aktivität."""
    columns = [c for c in COMPARE_COLUMNS if c in features]
    rows = []
    for method in METHODS:
        if f"{method}_falsch" not in features:
            continue
        for activity, part in features.groupby("activity"):
            wrong = part[part[f"{method}_falsch"] == 1]
            right = part[part[f"{method}_falsch"] == 0]
            if len(wrong) < 3:
                continue
            for label, group in (("falsch", wrong), ("richtig", right)):
                row = dict(Methode=method, Aktivitaet=activity, Gruppe=label, n=len(group),
                           Probanden=", ".join(sorted(group.subject.unique())) if label == "falsch" else "")
                row.update({c: group[c].median() for c in columns})
                rows.append(row)
    # Bezugsgrößen: Median über ALLE Stürze bzw. ALLE ADL (unabhängig von richtig/falsch)
    for label, mask in (("alle Stürze", features.is_fall == 1), ("alle ADL", features.is_fall == 0)):
        row = dict(Methode="-", Aktivitaet=label, Gruppe="alle", n=int(mask.sum()), Probanden="")
        row.update({c: features.loc[mask, c].median() for c in columns})
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "grenzfall_merkmalsvergleich.csv", index=False, float_format="%.3f")
    print("\n=== Merkmalsvergleich (Median), Auszug: größte Fehlerhäufungen ===")
    show = ["a_max", "swd_lage_grad", "neigung_start_grad", "neigung_ende_grad", "pf_a_std", "pf_tilt_change_deg"]
    show = [c for c in show if c in table]
    focus = table[(table.Methode.isin(["SWD_acc", "RF_acc", "CNN_acc", "CNN_acc_gyro"]))
                  & (table.Aktivitaet.isin(["D04", "D13", "D14", "D18", "D11", "F08", "F10", "F13"]))]
    print(focus[["Methode", "Aktivitaet", "Gruppe", "n"] + show].to_string(index=False, float_format="%.2f"))
    return table


def sensor_limits(features):
    """Je Aktivität: Messbereichsgrenze erreicht? Spitzen roh gegen gefiltert."""
    if "a_max_roh" not in features:
        return None
    table = features.groupby("activity").agg(
        n=("recording_id", "size"),
        acc_an_grenze=("acc_an_grenze", "sum"),
        gyro_an_grenze=("gyro_an_grenze", "sum"),
        a_max_roh_median=("a_max_roh", "median"),
        a_max_gefiltert_median=("a_max", "median"),
        w_max_roh_median=("w_max_roh", "median"),
        w_max_gefiltert_median=("w_max", "median"))
    table["verhaeltnis_a_gefiltert_roh"] = table.a_max_gefiltert_median / table.a_max_roh_median
    table.insert(0, "Beschreibung", [ACTIVITIES.get(a, "") for a in table.index])
    table.to_csv(config.RESULTS_DIR / "grenzfall_sensorgrenzen.csv", float_format="%.3f")
    print("\n=== Messbereichsgrenzen im Rohsignal (Anzahl Aufnahmen) ===")
    print(table[["n", "acc_an_grenze", "gyro_an_grenze", "a_max_roh_median", "a_max_gefiltert_median"]]
          .to_string(float_format="%.2f"))
    return table


def plot_swd_scatter(features, thresholds):
    """Aufprall gegen Lageänderung des knappsten SWD-Kandidaten, mit den Schwellen (Median der Folds)."""
    t_a = thresholds["SWD_acc"].T_a_g.median()
    t_tilt = thresholds["SWD_acc"].T_tilt_deg.median()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.0), sharey=True)
    groups = [
        (axes[0], features.is_fall == 0, "ADL: Fehlalarme von SWD_acc",
         {"D14": "tab:red", "D04": "tab:orange", "D03": "tab:brown"}),
        (axes[1], features.is_fall == 1, "Stürze: von SWD_acc übersehen",
         {"F13": "tab:blue", "F08": "tab:purple", "F10": "tab:green"}),
    ]
    for ax, mask, title, colors in groups:
        part = features[mask]
        ax.scatter(part.swd_aufprall_g, part.swd_lage_grad, s=6, color="0.8", label="alle anderen", zorder=1)
        for activity, color in colors.items():
            sub = part[part.activity == activity]
            wrong = sub[sub.SWD_acc_falsch == 1]
            right = sub[sub.SWD_acc_falsch == 0]
            ax.scatter(right.swd_aufprall_g, right.swd_lage_grad, s=10, facecolor="none", edgecolor=color,
                       lw=0.7, label=f"{activity} richtig (n = {len(right)})", zorder=2)
            ax.scatter(wrong.swd_aufprall_g, wrong.swd_lage_grad, s=28, marker="X", color=color,
                       label=f"{activity} falsch (n = {len(wrong)})", zorder=3)
        ax.axvline(t_a, color="k", ls="--", lw=0.8)
        ax.axhline(t_tilt, color="k", ls=":", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Aufprall |a| des knappsten Kandidaten [g]")
        ax.grid(alpha=0.3)
        # Legende unter die Achse, damit sie keine Punkte verdeckt
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    axes[0].set_ylabel("Lageänderung [Grad]")
    fig.suptitle(f"Mehrstufige Schwelle: Alarm nur oben rechts (T_a = {t_a:.1f} g, T_tilt = {t_tilt:.0f}°)")
    save_figure(fig, "grenzfall_swd_streuung")


def main():
    parser = argparse.ArgumentParser(description="Signalmerkmale der Grenzfälle")
    parser.add_argument("--ohne-rohdaten", action="store_true",
                        help="Rohdateien nicht lesen (keine Sensorgrenzen, keine ungefilterten Spitzen)")
    args = parser.parse_args()

    meta, signals = load_dataset()
    table = load_predictions(meta)
    thresholds = fold_thresholds()
    print(f"Werte {len(signals)} Aufnahmen aus ...")
    features, swd_table = describe_recordings(meta, signals, table, thresholds, use_raw=not args.ohne_rohdaten)
    features.to_csv(config.RESULTS_DIR / "grenzfall_signale.csv", index=False, float_format="%.4f")

    check_reproduction(features)
    swd_error_stages(features, swd_table)
    compare_wrong_right(features)
    sensor_limits(features)
    plot_swd_scatter(features, thresholds)
    write_run_info("08_grenzfall_signale.py", extra=dict(ohne_rohdaten=args.ohne_rohdaten))
    print(f"\nErgebnisse gespeichert in: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
