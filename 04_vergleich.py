"""
04_vergleich.py - Schritt 4: Vergleich aller Methoden auf denselben Testaufnahmen (FF1 + FF2).

Zweck:
    Führt die Vorhersagen aller Methoden zusammen und vergleicht sie:
    Gesamtkennzahlen mit Konfidenzintervallen, Fehler je Aktivität, je Proband
    und je Altersgruppe, Signifikanztests, Grenzfälle und die Frage, ob eine
    Verbesserung vom Modell (RF statt Schwelle) oder vom Sensor (Gyroskop) kommt.

Wie passt die Datei ins Projekt?
    Letztes Auswerteskript. Liest alle results/predictions_*.csv, die 02, 03 und
    05 geschrieben haben. Neue Methoden werden automatisch mit ausgewertet, sobald
    ihre CSV-Datei existiert.

Harte Prüfung: Jede predictions-Datei muss exakt dieselben Aufnahmen (recording_id)
in derselben Reihenfolge wie der Datensatz enthalten. Sonst bricht das Skript ab.

Erzeugt in results/ (Grafiken jeweils als .pdf und .png):
    vergleich_gesamt.csv           Kennzahlen je Methode
    vergleich_gesamt_ki.csv        95-%-Intervalle (Wilson) für Sensitivität, Spezifität, Präzision
    vergleich_aktivitaeten.csv     Fehlerrate je Aktivität x Methode
    vergleich_heatmap              Fehlerrate je Aktivität und Methode (Skala 0 bis 1)
    vergleich_heatmap_ml           nur RF, Hybrid und CNN (Skala 0 bis 0,15)
    vergleich_mcnemar.csv          exakter McNemar-Test je Methodenpaar, mit Holm-Korrektur
    vergleich_wilcoxon.csv         Wilcoxon-Test über Probanden je Methodenpaar, mit Holm-Korrektur
    vergleich_bootstrap.csv        95-%-Bootstrap-Intervalle (über Probanden) für die Unterschiede je Paar
    vergleich_robustheit_alle.csv  RF, Hybrid und CNN über mehrere Seeds (aus 03 und 05 --seeds)
    vergleich_zerlegung.txt/.csv   Modell- und Sensoreffekte (2x2-Design), getrennt nach FP und FN
    vergleich_pro_proband.csv      Fehlerrate, FP und FN je Proband und Methode
    vergleich_pro_proband          Boxplot der Fehlerrate je Proband
    vergleich_gruppen.csv          Sensitivität und Spezifität je Altersgruppe
    vergleich_geraetegruppen.csv   Fehler je Gerätegruppe A, B, C (optional, config.DEVICE_GROUPS)
    vergleich_konfusionsmatrizen   Konfusionsmatrizen aller Methoden
    vergleich_roc_pr               ROC- und Precision-Recall-Kurven (RF und CNN), dazu vergleich_auc.csv
    grenzfall_auswertung.csv       Fehler auf den Grenzfällen aus config.py
    grenzfall_mcnemar.csv          McNemar mit Holm, nur auf den Grenzfällen
    grenzfall_restfehler.csv       hartnäckige Fehler und neue Fehler des RF
    vergleich_fehlalarme_pro_stunde.csv  ADL-Aufnahmen mit Fehlalarm je Stunde ADL-Aufzeichnung

Die Zerlegung nutzt das 2x2-Design  {Schwellenwert, RF} x {nur Acc, Acc+Gyro}.
Es werden alle vier Einzeleffekte gezeigt (positiv = weniger Fehler):
    Modell bei Acc       = SW_acc      - RF_acc
    Modell bei Acc+Gyro  = SW_acc_gyro - RF_acc_gyro
    Sensor beim SW       = SW_acc      - SW_acc_gyro
    Sensor beim RF       = RF_acc      - RF_acc_gyro
    Interaktion          = Sensor beim SW - Sensor beim RF
Ein Mittelwert der Effekte wird bewusst NICHT angegeben: Wenn die Interaktion groß
ist, hängt der Nutzen des Gyroskops vom Verfahren ab, und ein Mittelwert täuscht.
"""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import auc, precision_recall_curve, roc_curve

import config
from evaluation import holm_correction, metrics, wilson_interval, write_run_info
from plotting import display_name, save_figure
from sisfall_loader import ACTIVITIES, load_dataset

# Gewünschte Reihenfolge der Methoden in Tabellen und Abbildungen.
# Methoden, die (noch) nicht existieren, werden einfach übersprungen.
METHOD_ORDER = ["SW_acc", "SW_acc_gyro", "SWD_acc", "SWD_acc_gyro",
                "RF_acc", "RF_acc_gyro", "HYB_acc", "HYB_acc_gyro",
                "CNN_acc", "CNN_acc_gyro", "CNN_acc_int8", "CNN_acc_gyro_int8"]


# ---------------------------------------------------------------------------
# Einlesen und Prüfen
# ---------------------------------------------------------------------------
def load_predictions():
    """
    Liest alle predictions_*.csv und prüft sie hart gegen den Datensatz.

    Rückgabe:
        (reference, predictions, methods)
        reference:   Tabelle der Aufnahmen aus dem Datensatz (recording_id, activity, ...)
        predictions: {Methode: Tabelle}
        methods:     Methodennamen in der Reihenfolge METHOD_ORDER, unbekannte hinten

    Bricht mit Fehlermeldung ab, wenn Aufnahmen fehlen, doppelt sind, zusätzlich
    vorkommen, anders sortiert sind oder die Labels nicht stimmen.
    """
    files = sorted(config.RESULTS_DIR.glob("predictions_*.csv"))
    if not files:
        raise SystemExit("Keine predictions_*.csv gefunden. Zuerst 02 und 03 ausführen.")

    meta, _ = load_dataset()
    # duration_s (Dauer je Aufnahme in s) wird für die Fehlalarme pro Stunde gebraucht.
    reference = meta[["recording_id", "file", "subject", "group", "activity", "is_fall", "duration_s"]]
    reference_ids = reference.recording_id.to_numpy()

    # Dict-Comprehension: Methodenname (Dateiname ohne "predictions_") -> Tabelle.
    predictions = {f.stem.replace("predictions_", ""): pd.read_csv(f) for f in files}
    problems = []
    for method, table in predictions.items():
        if "recording_id" not in table.columns:
            problems.append(f"{method}: Spalte recording_id fehlt (Datei veraltet, Skript neu starten)")
            continue
        ids = table.recording_id
        if ids.duplicated().any():
            problems.append(f"{method}: {ids.duplicated().sum()} doppelte Aufnahmen, "
                            f"z. B. {ids[ids.duplicated()].iloc[0]}")
        missing = set(reference_ids) - set(ids)
        extra = set(ids) - set(reference_ids)
        if missing:
            problems.append(f"{method}: {len(missing)} Aufnahmen fehlen, z. B. {sorted(missing)[0]}")
        if extra:
            problems.append(f"{method}: {len(extra)} unbekannte Aufnahmen, z. B. {sorted(extra)[0]}")
        if not (missing or extra or ids.duplicated().any()):
            if not np.array_equal(ids.to_numpy(), reference_ids):
                problems.append(f"{method}: Aufnahmen in anderer Reihenfolge als im Datensatz")
            elif not np.array_equal(table.is_fall.to_numpy(), reference.is_fall.to_numpy()):
                problems.append(f"{method}: Labels (is_fall) stimmen nicht mit dem Datensatz überein")
    if problems:
        raise SystemExit("Predictions passen nicht zum Datensatz:\n  " + "\n  ".join(problems))

    methods = ([m for m in METHOD_ORDER if m in predictions]
               + [m for m in predictions if m not in METHOD_ORDER])
    print(f"Geprüft: {len(methods)} Methoden auf denselben {len(reference)} Aufnahmen.")
    return reference.reset_index(drop=True), predictions, methods


def tested_methods(methods):
    """Methoden für die paarweisen Tests: alle außer den int8-Varianten (die sind eine Quantisierungsprüfung)."""
    return [m for m in methods if not m.endswith("_int8")]


def binary_heatmap_colors(value, vmax):
    """Textfarbe in einer Heatmap-Zelle: Weiß auf dunklem Rot, sonst Schwarz."""
    return "white" if value > 0.6 * vmax else "black"


# ---------------------------------------------------------------------------
# Kennzahlen
# ---------------------------------------------------------------------------
def overall_tables(y, predictions, methods):
    """Schreibt vergleich_gesamt.csv und vergleich_gesamt_ki.csv und gibt die Gesamttabelle zurück."""
    overall = pd.DataFrame({m: metrics(y, predictions[m].pred) for m in methods}).T
    overall.insert(0, "Anzeigename", [display_name(m) for m in overall.index])
    overall.to_csv(config.RESULTS_DIR / "vergleich_gesamt.csv", float_format="%.4f")
    print("=== Gesamtkennzahlen (LOSO, Einheit = Aufnahme) ===")
    print(overall[["TP", "TN", "FP", "FN", "Sensitivitaet", "Spezifitaet", "F1"]]
          .to_string(float_format="%.3f"))

    rows = []
    for method in methods:
        row = overall.loc[method]
        tp, tn, fp, fn = (int(row[k]) for k in ("TP", "TN", "FP", "FN"))
        entry = dict(Methode=method, Anzeigename=display_name(method))
        # (Name, Treffer, Anzahl): Sensitivität = TP von TP+FN usw.
        for name, successes, n in (("Sensitivitaet", tp, tp + fn),
                                   ("Spezifitaet", tn, tn + fp),
                                   ("Praezision", tp, tp + fp)):
            lower, upper = wilson_interval(successes, n)
            entry[name] = successes / n if n else np.nan
            entry[f"{name}_KI_unten"] = lower
            entry[f"{name}_KI_oben"] = upper
        rows.append(entry)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "vergleich_gesamt_ki.csv", index=False,
                              float_format="%.4f")
    return overall


def activity_tables(reference, is_correct, methods):
    """Fehlerrate je Aktivität: CSV und zwei Heatmaps."""
    errors = pd.DataFrame({m: (~is_correct[m]).astype(int) for m in methods})
    errors["activity"] = reference.activity
    activity_errors = errors.groupby("activity")[methods].mean()
    activity_errors.insert(0, "Beschreibung", [ACTIVITIES.get(a, "") for a in activity_errors.index])
    activity_errors.to_csv(config.RESULTS_DIR / "vergleich_aktivitaeten.csv", float_format="%.3f")

    plot_heatmap(activity_errors, methods, vmax=1.0, name="vergleich_heatmap",
                 title="Fehlerrate je Aktivität und Methode (LOSO)")
    ml_methods = [m for m in methods if m.startswith(("RF", "HYB", "CNN"))]
    if ml_methods:
        plot_heatmap(activity_errors, ml_methods, vmax=0.15, name="vergleich_heatmap_ml",
                     title="Fehlerrate je Aktivität, nur ML-Methoden (Skala bis 0,15)")


def plot_heatmap(activity_errors, methods, vmax, name, title):
    """
    Heatmap: Zeilen = Aktivitäten (vollständiger Name), Spalten = Methoden, Farbe = Fehlerrate.

    Werte über vmax werden in der dunkelsten Farbe gezeigt; die Zahl in der Zelle
    ist immer der echte Wert.
    """
    values = activity_errors[methods].to_numpy()
    fig, ax = plt.subplots(figsize=(1.25 * len(methods) + 6, 0.3 * len(activity_errors) + 2))
    image = ax.imshow(values, cmap="Reds", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(methods)), [display_name(m) for m in methods], rotation=35, ha="right",
                  fontsize=8)
    ax.set_yticks(range(len(activity_errors)),
                  [f"{a} {ACTIVITIES.get(a, '')}" for a in activity_errors.index], fontsize=7)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            ax.text(col, row, f"{values[row, col]:.2f}", ha="center", va="center", fontsize=6,
                    color=binary_heatmap_colors(min(values[row, col], vmax), vmax))
    fig.colorbar(image, ax=ax, label="Fehlerrate (ADL: FP, Sturz: FN)")
    ax.set_title(title)
    save_figure(fig, name)


def false_alarms_per_hour(reference, predictions, methods):
    """
    Fehlalarme pro Stunde ADL-Aufzeichnung (Ergänzung zur Spezifität).

    Warum: Die Spezifität zählt Aufnahmen. Die ADL-Aufnahmen sind aber unterschiedlich
    lang (D01 bis D04 je 100 s, D05, D06, D17 je 25 s, die übrigen 12 s). Eine Kennzahl
    je Zeit ist für den Alltag anschaulicher: Wie oft gibt das Gerät pro Stunde
    grundlos Alarm?

    Rechnung je Methode:
        Fehlalarm-Aufnahmen = Anzahl ADL-Aufnahmen mit pred = 1 (= FP)
        ADL-Stunden         = Summe von duration_s über alle ADL-Aufnahmen / 3600
        Fehlalarme_pro_h    = Fehlalarm-Aufnahmen / ADL-Stunden

    Wichtig für die Deutung: Die Vorhersagen liegen nur je Aufnahme vor (Alarm ja/nein).
    Löst eine Aufnahme in mehreren Fenstern Alarm aus, zählt sie trotzdem nur einmal.
    Der Wert ist deshalb eine UNTERGRENZE für die Zahl der Alarmereignisse. Getrennte
    Alarme innerhalb einer Aufnahme ließen sich nur mit den Fensterentscheidungen zählen,
    die 02, 03 und 05 nicht speichern.

    Ausgewertet für alle ADL sowie getrennt nach jung/älter und nach Aufnahmelänge
    (lang = mindestens 60 s, also D01 bis D04; kurz = alle übrigen ADL).

    Schreibt vergleich_fehlalarme_pro_stunde.csv und gibt die Tabelle zurück.
    """
    is_adl = (reference.is_fall == 0).to_numpy()
    duration_s = reference.duration_s.to_numpy(dtype=float)
    subsets = {
        "alle ADL": is_adl,
        "ADL jung": is_adl & (reference.group == "jung").to_numpy(),
        "ADL aelter": is_adl & (reference.group == "aelter").to_numpy(),
        "ADL lang (>= 60 s)": is_adl & (duration_s >= 60),
        "ADL kurz (< 60 s)": is_adl & (duration_s < 60),
    }
    rows = []
    for method in methods:
        alarm = predictions[method].pred.to_numpy() == 1
        for subset_name, in_subset in subsets.items():
            hours = duration_s[in_subset].sum() / 3600
            n_false_alarms = int((alarm & in_subset).sum())
            rows.append(dict(Methode=method, Anzeigename=display_name(method), Teilmenge=subset_name,
                             ADL_Aufnahmen=int(in_subset.sum()), ADL_Stunden=hours,
                             Fehlalarm_Aufnahmen=n_false_alarms,
                             Fehlalarme_pro_Stunde=n_false_alarms / hours if hours > 0 else np.nan))
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "vergleich_fehlalarme_pro_stunde.csv", index=False,
                 float_format="%.4f")
    overview = table[table.Teilmenge == "alle ADL"].set_index("Methode")
    print(f"\n=== Fehlalarme pro Stunde ADL ({overview.ADL_Stunden.iloc[0]:.2f} h ADL, "
          f"Untergrenze: höchstens 1 Alarm je Aufnahme) ===")
    print(overview[["Fehlalarm_Aufnahmen", "Fehlalarme_pro_Stunde"]].to_string(float_format="%.2f"))
    return table


# ---------------------------------------------------------------------------
# Statistik
# ---------------------------------------------------------------------------
def mcnemar_table(is_correct, methods, subset=None):
    """
    Exakter McNemar-Test je Methodenpaar mit Holm-Korrektur.

    Idee: Nur die Aufnahmen zählen, bei denen die beiden Methoden sich UNTERSCHEIDEN.
    Wären beide gleich gut, müssten "nur A richtig" und "nur B richtig" etwa gleich
    oft vorkommen (wie Münzwurf, p = 0,5). Der Binomialtest prüft genau das.

    Parameter:
        is_correct: {Methode: True/False je Aufnahme}.
        methods:    zu testende Methoden; combinations liefert jedes Paar genau einmal.
        subset:     optional True/False je Aufnahme, um nur eine Teilmenge zu testen.
    """
    rows = []
    for method_a, method_b in combinations(methods, 2):
        correct_a, correct_b = is_correct[method_a], is_correct[method_b]
        if subset is not None:
            correct_a, correct_b = correct_a[subset], correct_b[subset]
        only_a_correct = int(np.sum(correct_a & ~correct_b))
        only_b_correct = int(np.sum(~correct_a & correct_b))
        n_disagree = only_a_correct + only_b_correct
        p_value = (binomtest(min(only_a_correct, only_b_correct), n_disagree, 0.5).pvalue
                   if n_disagree else 1.0)
        rows.append(dict(Methode_A=method_a, Methode_B=method_b,
                         nur_A_richtig=only_a_correct, nur_B_richtig=only_b_correct, p_Wert=p_value))
    table = pd.DataFrame(rows)
    table["p_Holm"] = holm_correction(table.p_Wert)
    table["signifikant_Holm"] = table.p_Holm < config.ALPHA
    return table


def per_subject_table(reference, predictions, methods):
    """Fehlerrate, FP und FN je Proband und Methode (Langformat)."""
    rows = []
    for method in methods:
        table = reference[["subject", "group", "is_fall"]].copy()
        table["pred"] = predictions[method].pred.to_numpy()
        for subject, subject_rows in table.groupby("subject"):
            fp = int(((subject_rows.pred == 1) & (subject_rows.is_fall == 0)).sum())
            fn = int(((subject_rows.pred == 0) & (subject_rows.is_fall == 1)).sum())
            rows.append(dict(Proband=subject, Gruppe=subject_rows.group.iloc[0], Methode=method,
                             n=len(subject_rows), n_ADL=int((subject_rows.is_fall == 0).sum()),
                             n_Sturz=int(subject_rows.is_fall.sum()), FP=fp, FN=fn,
                             Fehler=fp + fn, Fehlerrate=(fp + fn) / len(subject_rows)))
    return pd.DataFrame(rows)


def wilcoxon_table(per_subject, methods):
    """
    Wilcoxon-Vorzeichen-Rang-Test über die Probanden (gepaart: Fehlerrate je Proband).

    Berücksichtigt, dass Aufnahmen derselben Person nicht unabhängig sind: Jede
    Person zählt einmal. Probanden ohne Unterschied fallen weg (zero_method="wilcox").
    """
    rates = per_subject.pivot(index="Proband", columns="Methode", values="Fehlerrate")
    rows = []
    for method_a, method_b in combinations(methods, 2):
        difference = rates[method_a] - rates[method_b]
        n_different = int((difference != 0).sum())
        if n_different == 0:
            statistic, p_value = np.nan, 1.0
        else:
            result = wilcoxon(rates[method_a], rates[method_b], zero_method="wilcox")
            statistic, p_value = result.statistic, result.pvalue
        rows.append(dict(Methode_A=method_a, Methode_B=method_b, n_Probanden=len(rates),
                         n_mit_Unterschied=n_different,
                         Median_Fehlerrate_A=rates[method_a].median(),
                         Median_Fehlerrate_B=rates[method_b].median(),
                         A_besser=int((difference < 0).sum()), B_besser=int((difference > 0).sum()),
                         Statistik=statistic, p_Wert=p_value))
    table = pd.DataFrame(rows)
    table["p_Holm"] = holm_correction(table.p_Wert)
    table["signifikant_Holm"] = table.p_Holm < config.ALPHA
    return table


def bootstrap_differences(reference, predictions, methods):
    """
    95-%-Bootstrap-Intervalle für den UNTERSCHIED zwischen zwei Methoden (je Methodenpaar).

    Warum zusätzlich zu McNemar und Wilcoxon: Die Tests sagen nur, OB sich zwei Methoden
    unterscheiden. Das Intervall sagt, WIE GROSS der Unterschied ist und wie genau er
    bestimmt ist (z. B. "RF macht 0,4 Prozentpunkte weniger Fehler, 95 % KI 0,1 bis 0,7").

    Vorgehen (Cluster-Bootstrap über Probanden):
        1. Aus den 38 Probanden 38 MIT Zurücklegen ziehen (manche doppelt, manche fehlen).
        2. Alle Aufnahmen der gezogenen Probanden bilden eine neue Stichprobe; beide
           Methoden werden auf GENAU DIESER Stichprobe bewertet (gepaart).
        3. Unterschied A - B berechnen. Das config.BOOTSTRAP_N-mal wiederholen.
        4. Das 2,5-%- und das 97,5-%-Quantil der Unterschiede sind das Intervall (Perzentil-Methode).
    Gezogen werden Probanden und nicht einzelne Aufnahmen, weil Aufnahmen derselben
    Person sich ähneln (wie beim Wilcoxon-Test).

    Kennzahlen (A - B; negativ bei Fehlerrate und Fehlalarmen = A besser):
        Fehlerrate, Sensitivität, Spezifität, Fehlalarme pro Stunde ADL (Aufnahmen mit Fehlalarm).

    Keine Korrektur für viele Paare: Die Intervalle beschreiben die Größe des Unterschieds;
    für die Entscheidung "signifikant" gelten die Holm-korrigierten Tests.

    Schreibt vergleich_bootstrap.csv (eine Zeile je Paar) und gibt die Tabelle zurück.
    """
    subjects = np.unique(reference.subject)
    subject_index = pd.Categorical(reference.subject, categories=subjects).codes
    y = reference.is_fall.to_numpy()
    adl_seconds = np.bincount(subject_index, weights=reference.duration_s.to_numpy(dtype=float) * (y == 0),
                              minlength=len(subjects))
    # counts[s, m, :] = (TP, FN, FP, TN) des Probanden s für Methode m
    counts = np.zeros((len(subjects), len(methods), 4))
    for m, method in enumerate(methods):
        pred = predictions[method].pred.to_numpy()
        for k, mask in enumerate(((y == 1) & (pred == 1), (y == 1) & (pred == 0),
                                  (y == 0) & (pred == 1), (y == 0) & (pred == 0))):
            counts[:, m, k] = np.bincount(subject_index, weights=mask, minlength=len(subjects))

    def measures(tp, fn, fp, tn, seconds):
        """Kennzahlen aus aufsummierten Zählwerten (funktioniert für Zahlen und Arrays)."""
        return {"Fehlerrate": (fp + fn) / (tp + fn + fp + tn),
                "Sensitivitaet": tp / (tp + fn),
                "Spezifitaet": tn / (tn + fp),
                "Fehlalarme_pro_Stunde": fp / (seconds / 3600)}

    # Bootstrap: weights[b, s] = wie oft Proband s in Wiederholung b gezogen wurde.
    rng = np.random.default_rng(config.RANDOM_STATE)
    draws = rng.integers(0, len(subjects), size=(config.BOOTSTRAP_N, len(subjects)))
    weights = np.zeros((config.BOOTSTRAP_N, len(subjects)))
    np.add.at(weights, (np.arange(config.BOOTSTRAP_N)[:, None], draws), 1)
    boot_counts = np.einsum("bs,smk->bmk", weights, counts)   # (B x Methoden x 4)
    boot_seconds = weights @ adl_seconds
    total_counts = counts.sum(axis=0)

    rows = []
    for method_a, method_b in combinations(methods, 2):
        a, b = methods.index(method_a), methods.index(method_b)
        point_a = measures(*total_counts[a], adl_seconds.sum())
        point_b = measures(*total_counts[b], adl_seconds.sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            boot_a = measures(*boot_counts[:, a].T, boot_seconds)
            boot_b = measures(*boot_counts[:, b].T, boot_seconds)
        row = dict(Methode_A=method_a, Methode_B=method_b)
        for name in point_a:
            difference = boot_a[name] - boot_b[name]
            lower, upper = np.nanpercentile(difference, [2.5, 97.5])
            row[f"{name}_Diff"] = point_a[name] - point_b[name]
            row[f"{name}_KI_unten"] = lower
            row[f"{name}_KI_oben"] = upper
            row[f"{name}_KI_ohne_0"] = bool(lower > 0 or upper < 0)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "vergleich_bootstrap.csv", index=False, float_format="%.5f")
    print(f"\n=== Bootstrap über Probanden ({config.BOOTSTRAP_N} Wiederholungen), "
          f"Fehlerrate A - B mit 95-%-KI ===")
    for _, row in table.iterrows():
        print(f"  {row.Methode_A:>14s} - {row.Methode_B:<14s} {100 * row.Fehlerrate_Diff:+6.2f} %-Pkt. "
              f"[{100 * row.Fehlerrate_KI_unten:+6.2f}; {100 * row.Fehlerrate_KI_oben:+6.2f}]"
              + ("" if row.Fehlerrate_KI_ohne_0 else "   (0 im Intervall)"))
    return table


def robustness_overview():
    """
    Fasst die Wiederholungen mit mehreren Seeds von RF/Hybrid (03) und CNN (05) zusammen.

    Liest vergleich_robustheit_je_seed.csv (aus 03) und cnn_robustheit_je_seed.csv (aus
    05_cnn.py --seeds ...). Fehlt eine der Dateien, wird nur die vorhandene benutzt.
    Schreibt vergleich_robustheit_alle.csv mit Mittelwert, Standardabweichung, Minimum
    und Maximum je Methode. So stehen RF und CNN mit gleich vielen Seeds nebeneinander.
    """
    parts = [pd.read_csv(config.RESULTS_DIR / name)
             for name in ("vergleich_robustheit_je_seed.csv", "cnn_robustheit_je_seed.csv")
             if (config.RESULTS_DIR / name).exists()]
    if not parts:
        return
    per_seed = pd.concat(parts, ignore_index=True)
    columns = ["Fehler", "FP", "FN", "Sensitivitaet", "Spezifitaet", "F1", "Balanced_Accuracy"]
    summary = per_seed.groupby("Methode", sort=False)[columns].agg(["mean", "std", "min", "max"])
    german = {"mean": "Mittelwert", "std": "Std", "min": "Min", "max": "Max"}
    summary.columns = [f"{column}_{german[statistic]}" for column, statistic in summary.columns]
    summary.insert(0, "Seeds", per_seed.groupby("Methode", sort=False).Seed
                   .apply(lambda s: " ".join(str(v) for v in sorted(s))))
    summary.insert(0, "Anzahl_Seeds", per_seed.groupby("Methode", sort=False).Seed.nunique())
    summary.to_csv(config.RESULTS_DIR / "vergleich_robustheit_alle.csv", float_format="%.4f")
    print("\n=== Robustheit über Seeds (Fehler: Mittelwert ± Std, Min bis Max) ===")
    for method, row in summary.iterrows():
        print(f"  {method:14s} {row.Fehler_Mittelwert:6.1f} ± {row.Fehler_Std:4.1f} "
              f"({row.Fehler_Min:.0f} bis {row.Fehler_Max:.0f}, {row.Anzahl_Seeds} Seeds)")


def plot_per_subject(per_subject, methods):
    """Boxplot der Fehlerrate je Proband, eine Box pro Methode."""
    fig, ax = plt.subplots(figsize=(1.0 * len(methods) + 3, 4.5))
    data = [per_subject.loc[per_subject.Methode == m, "Fehlerrate"] for m in methods]
    ax.boxplot(data, showfliers=True)
    ax.set_xticks(range(1, len(methods) + 1), [display_name(m) for m in methods],
                  rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Fehlerrate je Proband")
    ax.set_title(f"Fehlerrate je Proband (n = {per_subject.Proband.nunique()}, LOSO)")
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, "vergleich_pro_proband")


# ---------------------------------------------------------------------------
# Zerlegung Modell gegen Sensor
# ---------------------------------------------------------------------------
def decomposition(reference, predictions, methods):
    """Schreibt vergleich_zerlegung.txt und .csv (nur wenn alle vier Methoden des 2x2-Designs vorliegen)."""
    required = ["SW_acc", "SW_acc_gyro", "RF_acc", "RF_acc_gyro"]
    if not all(m in methods for m in required):
        return
    y = reference.is_fall.to_numpy()
    counts = {}
    for method in required:
        pred = predictions[method].pred.to_numpy()
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        counts[method] = dict(FP=fp, FN=fn, Fehler=fp + fn)

    rows = []
    for measure in ("Fehler", "FP", "FN"):
        c = {m: counts[m][measure] for m in required}
        effects = {
            "Modell bei Acc (SW_acc - RF_acc)": c["SW_acc"] - c["RF_acc"],
            "Modell bei Acc+Gyro (SW_acc_gyro - RF_acc_gyro)": c["SW_acc_gyro"] - c["RF_acc_gyro"],
            "Sensor beim Schwellenwert (SW_acc - SW_acc_gyro)": c["SW_acc"] - c["SW_acc_gyro"],
            "Sensor beim RF (RF_acc - RF_acc_gyro)": c["RF_acc"] - c["RF_acc_gyro"],
        }
        effects["Interaktion (Sensor beim SW - Sensor beim RF)"] = (
            effects["Sensor beim Schwellenwert (SW_acc - SW_acc_gyro)"]
            - effects["Sensor beim RF (RF_acc - RF_acc_gyro)"])
        for effect, value in effects.items():
            rows.append(dict(Kennzahl=measure, Effekt=effect, Reduktion=value))
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "vergleich_zerlegung.csv", index=False)

    lines = ["Zerlegung Modell gegen Sensor (2x2-Design, LOSO, Einheit = Aufnahme)",
             "Positive Werte = weniger Fehler.", ""]
    lines.append("2x2-Tabelle (Fehler / FP / FN):")
    lines.append(f"{'':22s}{'nur Acc':>22s}{'Acc+Gyro':>22s}")
    for label, prefix in (("Schwellenwert", "SW"), ("Random Forest", "RF")):
        cells = [counts[f"{prefix}_{s}"] for s in ("acc", "acc_gyro")]
        lines.append(f"{label:22s}" + "".join(f"{c['Fehler']:>8d} / {c['FP']:>4d} / {c['FN']:>4d}"
                                              for c in cells))
    lines.append("")
    for measure in ("Fehler", "FP", "FN"):
        lines.append(f"Effekte auf {measure}:")
        for _, row in table[table.Kennzahl == measure].iterrows():
            lines.append(f"  {row.Effekt:52s} {row.Reduktion:>6d}")
        lines.append("")
    lines.append("Hinweis: Ist die Interaktion groß, hängt der Nutzen des Gyroskops vom Verfahren ab.")
    lines.append("Deshalb werden die Einzeleffekte berichtet und kein gemittelter Anteil.")
    text = "\n".join(lines) + "\n"
    (config.RESULTS_DIR / "vergleich_zerlegung.txt").write_text(text, encoding="utf-8")
    print("\n=== Zerlegung (FF2) ===\n" + text)


# ---------------------------------------------------------------------------
# Altersgruppen, Konfusionsmatrizen, ROC/PR
# ---------------------------------------------------------------------------
def group_table(reference, predictions, methods):
    """
    Sensitivität und Spezifität je Altersgruppe, mit Wilson-Intervallen und Hinweisen.

    Bei den Älteren stammen die Stürze nur von einem Probanden (SE06). Auch manche
    ADL gibt es bei den Älteren nur von SE06. Beides wird aus den Daten ermittelt
    und als Hinweis in die Tabelle geschrieben.
    """
    older = reference[reference.group == "aelter"]
    fall_subjects = sorted(older.loc[older.is_fall == 1, "subject"].unique())
    single_subject_adl = sorted(a for a, rows in older[older.is_fall == 0].groupby("activity")
                                if rows.subject.nunique() == 1)
    single_subject_names = {a: older.loc[older.activity == a, "subject"].iloc[0]
                            for a in single_subject_adl}
    hint = (f"Stürze bei Älteren nur von {', '.join(fall_subjects)} "
            f"({int(older.is_fall.sum())} Aufnahmen). ADL bei Älteren nur von einem Probanden: "
            + ", ".join(f"{a} ({s})" for a, s in single_subject_names.items()))

    rows = []
    for method in methods:
        for group in ("jung", "aelter"):
            is_group = (reference.group == group).to_numpy()
            y = reference.is_fall.to_numpy()[is_group]
            pred = predictions[method].pred.to_numpy()[is_group]
            tp = int(((pred == 1) & (y == 1)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            sens_low, sens_high = wilson_interval(tp, tp + fn)
            spec_low, spec_high = wilson_interval(tn, tn + fp)
            rows.append(dict(Methode=method, Gruppe=group,
                             n_Probanden=reference.subject[is_group].nunique(),
                             n_Sturz=tp + fn, n_ADL=tn + fp, TP=tp, FN=fn, TN=tn, FP=fp,
                             Sensitivitaet=tp / (tp + fn) if tp + fn else np.nan,
                             Sensitivitaet_KI_unten=sens_low, Sensitivitaet_KI_oben=sens_high,
                             Spezifitaet=tn / (tn + fp) if tn + fp else np.nan,
                             Spezifitaet_KI_unten=spec_low, Spezifitaet_KI_oben=spec_high,
                             Hinweis=hint if group == "aelter" else ""))
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "vergleich_gruppen.csv", index=False,
                              float_format="%.4f")
    print(f"\nHinweis Altersgruppen: {hint}")


def device_group_table(reference, predictions, methods):
    """
    Optionale Auswertung nach Gerätegruppen (config.DEVICE_GROUPS): Fehler, FP, FN,
    Sensitivität und Spezifität je Methode und Gruppe.
    """
    group_of = {s: g for g, subjects in config.DEVICE_GROUPS.items() for s in subjects}
    device = reference.subject.map(group_of).fillna("unbekannt").to_numpy()
    y = reference.is_fall.to_numpy()
    rows = []
    for method in methods:
        pred = predictions[method].pred.to_numpy()
        for group in sorted(set(device)):
            is_group = device == group
            tp = int(((pred == 1) & (y == 1) & is_group).sum())
            fn = int(((pred == 0) & (y == 1) & is_group).sum())
            tn = int(((pred == 0) & (y == 0) & is_group).sum())
            fp = int(((pred == 1) & (y == 0) & is_group).sum())
            rows.append(dict(Methode=method, Geraetegruppe=group,
                             n_Probanden=reference.subject[is_group].nunique(), n=int(is_group.sum()),
                             FP=fp, FN=fn, Fehler=fp + fn, Fehlerrate=(fp + fn) / max(int(is_group.sum()), 1),
                             Sensitivitaet=tp / (tp + fn) if tp + fn else np.nan,
                             Spezifitaet=tn / (tn + fp) if tn + fp else np.nan))
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "vergleich_geraetegruppen.csv", index=False,
                              float_format="%.4f")


def plot_confusion_matrices(reference, predictions, methods):
    """Konfusionsmatrizen aller Methoden als kleine Einzeldiagramme in einer Grafik."""
    n_cols = 4
    n_rows = int(np.ceil(len(methods) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 3.0 * n_rows), squeeze=False)
    y = reference.is_fall.to_numpy()
    for ax, method in zip(axes.flat, methods):
        pred = predictions[method].pred.to_numpy()
        # Zeilen = wahre Klasse (ADL, Sturz), Spalten = Vorhersage (kein Alarm, Alarm)
        matrix = np.array([[((y == 0) & (pred == 0)).sum(), ((y == 0) & (pred == 1)).sum()],
                           [((y == 1) & (pred == 0)).sum(), ((y == 1) & (pred == 1)).sum()]])
        ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for row in range(2):
            for col in range(2):
                share = matrix[row, col] / matrix[row].sum()
                ax.text(col, row, f"{labels[row][col]}\n{matrix[row, col]}", ha="center", va="center",
                        fontsize=8, color="white" if share > 0.6 else "black")
        ax.set_xticks([0, 1], ["kein Alarm", "Alarm"], fontsize=7)
        ax.set_yticks([0, 1], ["ADL", "Sturz"], fontsize=7)
        ax.set_title(display_name(method), fontsize=8)
    for ax in list(axes.flat)[len(methods):]:
        ax.axis("off")   # leere Felder ausblenden
    fig.suptitle("Konfusionsmatrizen (LOSO, Einheit = Aufnahme)")
    fig.tight_layout()
    save_figure(fig, "vergleich_konfusionsmatrizen")


def plot_roc_pr(reference, predictions, methods):
    """
    ROC- und Precision-Recall-Kurven für RF und CNN (Methoden mit Spalte score).

    score = höchste Fensterwahrscheinlichkeit der Aufnahme. Der Arbeitspunkt
    (Alarm bei p >= 0,5) ist als Punkt markiert. Der Hybrid fehlt bewusst: Bei
    geschlossenem Vorfilter ist sein score 0, die Kurve wäre dort nicht sinnvoll.
    """
    scored = [m for m in methods if m.startswith(("RF", "CNN")) and "score" in predictions[m].columns]
    if not scored:
        return
    y = reference.is_fall.to_numpy()
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
    rows = []
    for method in scored:
        score = predictions[method].score.to_numpy()
        pred = predictions[method].pred.to_numpy()
        fpr, tpr, _ = roc_curve(y, score)
        precision, recall, _ = precision_recall_curve(y, score)
        roc_auc, pr_auc = auc(fpr, tpr), auc(recall, precision)
        rows.append(dict(Methode=method, ROC_AUC=roc_auc, PR_AUC=pr_auc))
        line, = ax_roc.plot(fpr, tpr, lw=1, label=f"{display_name(method)} (AUC {roc_auc:.4f})")
        ax_pr.plot(recall, precision, lw=1, color=line.get_color(),
                   label=f"{display_name(method)} (AUC {pr_auc:.4f})")
        # Arbeitspunkt 0,5
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        ax_roc.plot(fp / (y == 0).sum(), tp / (y == 1).sum(), "o", color=line.get_color(), ms=5)
        ax_pr.plot(tp / (y == 1).sum(), tp / max(tp + fp, 1), "o", color=line.get_color(), ms=5)
    ax_roc.set_xlabel("Falsch-Positiv-Rate (1 - Spezifität)")
    ax_roc.set_ylabel("Sensitivität")
    ax_roc.set_title("ROC (Punkt: Arbeitspunkt p = 0,5)")
    ax_pr.set_xlabel("Recall (Sensitivität)")
    ax_pr.set_ylabel("Precision (Präzision)")
    ax_pr.set_title("Precision-Recall (Punkt: Arbeitspunkt p = 0,5)")
    # Ausschnitt vergrößern, die Kurven liegen sehr nah an der Ecke.
    ax_roc.set_xlim(-0.005, 0.2)
    ax_roc.set_ylim(0.8, 1.005)
    ax_pr.set_xlim(0.8, 1.005)
    ax_pr.set_ylim(0.8, 1.005)
    for ax in (ax_roc, ax_pr):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right" if ax is ax_roc else "lower left")
    fig.text(0.01, -0.02, "Achsen vergrößert dargestellt. score = höchste Fensterwahrscheinlichkeit "
             "je Aufnahme.", fontsize=7)
    save_figure(fig, "vergleich_roc_pr")
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "vergleich_auc.csv", index=False, float_format="%.4f")


# ---------------------------------------------------------------------------
# Grenzfälle
# ---------------------------------------------------------------------------
def borderline_tables(reference, predictions, is_correct, methods):
    """
    Grenzfall-Auswertung (FF2) auf den Listen config.GRENZFALL_ADL und config.GRENZFALL_STURZ.

    Schreibt grenzfall_auswertung.csv, grenzfall_mcnemar.csv und grenzfall_restfehler.csv.
    """
    subsets = {
        "Grenzfall-ADL (Fehlalarme)": reference.activity.isin(config.GRENZFALL_ADL).to_numpy(),
        "Grenzfall-Stürze (verpasst)": reference.activity.isin(config.GRENZFALL_STURZ).to_numpy(),
    }
    rows = []
    for method in methods:
        wrong = ~is_correct[method]
        for subset_name, in_subset in subsets.items():
            rows.append(dict(Teilmenge=subset_name, Aktivitaet="alle", Methode=method,
                             n=int(in_subset.sum()), Fehler=int(wrong[in_subset].sum()),
                             Fehlerrate=wrong[in_subset].mean()))
            activities = config.GRENZFALL_ADL if subset_name.startswith("Grenzfall-ADL") \
                else config.GRENZFALL_STURZ
            for activity in activities:
                in_activity = (reference.activity == activity).to_numpy()
                rows.append(dict(Teilmenge=subset_name, Aktivitaet=activity, Methode=method,
                                 n=int(in_activity.sum()), Fehler=int(wrong[in_activity].sum()),
                                 Fehlerrate=wrong[in_activity].mean()))
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "grenzfall_auswertung.csv", index=False,
                              float_format="%.4f")

    test_methods = tested_methods(methods)
    mcnemar_parts = []
    for subset_name, in_subset in subsets.items():
        part = mcnemar_table(is_correct, test_methods, subset=in_subset)
        part.insert(0, "Teilmenge", subset_name)
        mcnemar_parts.append(part)
    pd.concat(mcnemar_parts).to_csv(config.RESULTS_DIR / "grenzfall_mcnemar.csv", index=False)

    # Restfehler: in allen Kernmethoden falsch; neue Fehler des RF gegenüber dem Schwellenwert.
    core = [m for m in config.CORE_METHODS if m in methods]
    always_wrong = np.all([~is_correct[m] for m in core], axis=0)
    rest_rows = []

    def add_rows(mask, kind):
        for index in np.where(mask)[0]:
            entry = dict(Art=kind, recording_id=reference.recording_id[index],
                         Aktivitaet=reference.activity[index],
                         Beschreibung=ACTIVITIES.get(reference.activity[index], ""),
                         Proband=reference.subject[index], is_fall=int(reference.is_fall[index]))
            entry.update({m: int(predictions[m].pred[index]) for m in methods})
            rest_rows.append(entry)

    add_rows(always_wrong, f"falsch in allen Kernmethoden ({', '.join(core)})")
    for rf_method, sw_method in (("RF_acc", "SW_acc"), ("RF_acc_gyro", "SW_acc_gyro")):
        if rf_method in methods and sw_method in methods:
            add_rows(~is_correct[rf_method] & is_correct[sw_method],
                     f"neuer Fehler {rf_method} ({sw_method} richtig)")
    rest = pd.DataFrame(rest_rows)
    rest.to_csv(config.RESULTS_DIR / "grenzfall_restfehler.csv", index=False)
    print(f"\n=== Restfehler: {int(always_wrong.sum())} Aufnahmen in allen Kernmethoden falsch ===")
    if len(rest):
        print(rest.groupby(["Art", "Aktivitaet"]).size().to_string())


def main():
    """Liest alle Vorhersagen ein und erzeugt alle Vergleichstabellen und -grafiken."""
    reference, predictions, methods = load_predictions()
    y = reference.is_fall.to_numpy()
    # Pro Methode: True = Aufnahme richtig klassifiziert.
    is_correct = {m: (predictions[m].pred.to_numpy() == y) for m in methods}
    test_methods = tested_methods(methods)

    overall_tables(y, predictions, methods)
    activity_tables(reference, is_correct, methods)
    false_alarms_per_hour(reference, predictions, methods)

    mcnemar = mcnemar_table(is_correct, test_methods)
    mcnemar.to_csv(config.RESULTS_DIR / "vergleich_mcnemar.csv", index=False)
    print("\n=== McNemar (exakt, Holm-korrigiert) ===")
    print(mcnemar.to_string(index=False, float_format="%.4g"))

    per_subject = per_subject_table(reference, predictions, methods)
    per_subject.to_csv(config.RESULTS_DIR / "vergleich_pro_proband.csv", index=False, float_format="%.4f")
    plot_per_subject(per_subject, methods)
    wilcoxon_results = wilcoxon_table(per_subject, test_methods)
    wilcoxon_results.to_csv(config.RESULTS_DIR / "vergleich_wilcoxon.csv", index=False)
    print("\n=== Wilcoxon über Probanden (Holm-korrigiert) ===")
    print(wilcoxon_results[["Methode_A", "Methode_B", "A_besser", "B_besser", "p_Wert", "p_Holm"]]
          .to_string(index=False, float_format="%.4g"))
    bootstrap_differences(reference, predictions, test_methods)
    robustness_overview()

    decomposition(reference, predictions, methods)
    group_table(reference, predictions, methods)
    device_group_table(reference, predictions, methods)
    plot_confusion_matrices(reference, predictions, methods)
    plot_roc_pr(reference, predictions, methods)
    borderline_tables(reference, predictions, is_correct, methods)

    write_run_info("04_vergleich.py", dict(methoden=methods))
    print(f"\nErgebnisse gespeichert in: {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()