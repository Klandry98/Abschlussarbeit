"""
grenzfallen.py - Zusatzauswertung: Grenzfallanalyse je Aufnahme (Tabellen und Abbildungen für Kapitel 4.6).

Zweck:
    Die Kennzahlen in 04 zeigen nur, WIE VIELE Fehler eine Methode macht. Dieses Skript
    schaut, WELCHE Aufnahmen falsch eingeordnet werden und ob es immer dieselben sind:
      - Fehler je Aktivität und Konfiguration (welche ADL lösen Fehlalarme aus,
        welche Stürze werden übersehen?)
      - Übergänge zwischen zwei Konfigurationen: Welche Fehler behebt z. B. der RF
        gegenüber der statischen Schwelle, welche bleiben, welche kommen neu dazu?
      - Probanden je Aktivität: Hängen die Fehler an wenigen Personen?
      - "Schwere" Aufnahmen: falsch bei mindestens 5 der 8 nicht-statischen Konfigurationen
      - Kombinationsregeln (UND/ODER/Mehrheit): nur als Hinweis, weil sie nachträglich
        auf den Testdaten gebildet werden
      - Andere Alarmgrenzen für RF und CNN: ebenfalls nur beschreibend (keine Bewertung)

    Es wird nichts neu trainiert. Gelesen werden nur die LOSO-Vorhersagen
    (results/predictions_*.csv) und die Beschreibungen aus results/vergleich_aktivitaeten.csv.

Wie passt die Datei ins Projekt?
    Braucht die Ergebnisse aus 02 bis 05 (alle predictions_*.csv, auch die int8-CNNs) und 04.
    Ändert keine bestehende Ergebnisdatei; alles landet im Unterordner results/grenzfall/.
    Die Ursachen in den Signalen (WARUM falsch?) untersucht 08_grenzfall_signale.py.

Aufruf (im Projektordner Abschluss_ML, venv aktiv):
    python grenzfallen.py                          (liest results/, schreibt results/grenzfall/)
    python grenzfallen.py PFAD/results PFAD/ausgabe

Ergebnisse in results/grenzfall/:
    grenzfall_fehler_je_aktivitaet.csv      Fehler je Aktivität und Konfiguration
    grenzfall_uebergaenge.csv               behoben / bleibt / neu zwischen zwei Konfigurationen
    grenzfall_probanden.csv                 Fehler je Aktivität, Konfiguration und Proband
    grenzfall_schwere_aufnahmen.csv         Aufnahmen, die >= 5 der 8 nicht-statischen falsch machen
    grenzfall_kombinationen.csv             nachträgliche UND/ODER/Mehrheit-Regeln (nur Hinweis!)
    grenzfall_alarmgrenze_beschreibend.csv  FP/FN bei anderen Alarmgrenzen (beschreibend)
    grenzfall_restfehler.pdf                Abbildung fig:erg_restfehler
    grenzfall_score.pdf                     Abbildung fig:erg_score
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

# "Agg" zeichnet ohne Fenster direkt in Dateien (läuft auch ohne Bildschirm).
# Muss VOR "import matplotlib.pyplot" stehen, deshalb die noqa-Hinweise unten.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Ordner: optional über die Kommandozeile (1. Argument = results, 2. Argument = Ausgabe)
HIER = Path(__file__).resolve().parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else HIER / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RESULTS / "grenzfall"

# Alle Konfigurationen; CORE = die 10 ohne die int8-Varianten des CNN.
# NONSTAT = alle außer der statischen Schwelle (SW), sie dienen als Maß für "schwere" Aufnahmen.
METHODS = ["SW_acc", "SW_acc_gyro", "SWD_acc", "SWD_acc_gyro", "RF_acc", "RF_acc_gyro",
           "HYB_acc", "HYB_acc_gyro", "CNN_acc", "CNN_acc_gyro", "CNN_acc_int8", "CNN_acc_gyro_int8"]
CORE = METHODS[:10]
NONSTAT = ["SWD_acc", "SWD_acc_gyro", "RF_acc", "RF_acc_gyro", "HYB_acc", "HYB_acc_gyro",
           "CNN_acc", "CNN_acc_gyro"]
# Paare (von, nach) für die Übergangstabelle: Was ändert sich beim Wechsel von "von" zu "nach"?
PAIRS = [("SW_acc", "RF_acc"), ("SW_acc_gyro", "RF_acc_gyro"), ("SW_acc", "SWD_acc"),
         ("SW_acc", "CNN_acc"), ("SW_acc_gyro", "CNN_acc_gyro"), ("SWD_acc", "RF_acc"),
         ("RF_acc", "CNN_acc"), ("RF_acc_gyro", "CNN_acc_gyro"), ("RF_acc", "HYB_acc"),
         ("RF_acc_gyro", "HYB_acc_gyro"), ("RF_acc", "RF_acc_gyro"), ("CNN_acc", "CNN_acc_gyro"),
         ("SW_acc", "SW_acc_gyro"), ("SWD_acc", "SWD_acc_gyro"), ("HYB_acc", "HYB_acc_gyro")]


def load():
    """
    Liest die Vorhersagen aller Konfigurationen.

    Rückgabe:
        base: Tabelle der Aufnahmen (recording_id, subject, group, activity, is_fall).
        P:    {Methode: Array mit 0/1-Entscheidung je Aufnahme}.
        S:    {Methode: Array mit Score (Sturzwahrscheinlichkeit)}, nur für RF, HYB und CNN.

    Fehler:
        AssertionError, wenn die Dateien nicht dieselben Aufnahmen in derselben
        Reihenfolge oder unterschiedliche Labels haben.
    """
    base, P, S = None, {}, {}
    for m in METHODS:
        d = pd.read_csv(RESULTS / f"predictions_{m}.csv")
        if base is None:
            base = d[["recording_id", "subject", "group", "activity", "is_fall"]].copy()
        else:  # alle Dateien müssen dieselben Aufnahmen in derselben Reihenfolge haben
            assert (d.recording_id.values == base.recording_id.values).all(), m
            assert (d.is_fall.values == base.is_fall.values).all(), m
        P[m] = d.pred.values.astype(int)
        if "score" in d:   # die Schwellenwert-Methoden haben keinen Score
            S[m] = d.score.values
    assert base.recording_id.is_unique
    return base, P, S


def main():
    """Erzeugt alle Tabellen und Abbildungen der Grenzfallanalyse."""
    OUT.mkdir(parents=True, exist_ok=True)
    base, P, S = load()
    y = base.is_fall.values
    # E: 1 = Methode hat die Aufnahme falsch eingeordnet, 0 = richtig (je Spalte eine Methode)
    E = pd.DataFrame({m: (P[m] != y).astype(int) for m in METHODS})
    df = pd.concat([base.reset_index(drop=True), E], axis=1)

    # Kontrolle: Gesamtzahlen
    print(f"{len(df)} Aufnahmen, {df.subject.nunique()} Probanden, {y.sum()} Stürze, {(y == 0).sum()} ADL")
    for m in CORE:
        fp = int(((P[m] == 1) & (y == 0)).sum()); fn = int(((P[m] == 0) & (y == 1)).sum())
        print(f"  {m:14s} FP {fp:3d}  FN {fn:3d}  Fehler {fp + fn:3d}")

    # 1) Fehler je Aktivität: Summe der falsch eingeordneten Aufnahmen je Aktivität.
    #    Bei D-Aktivitäten (ADL) sind das Fehlalarme, bei F-Aktivitäten übersehene Stürze.
    n_act = df.groupby("activity").size()
    err_act = df.groupby("activity")[METHODS].sum()
    err_act.insert(0, "n", n_act)
    besch = pd.read_csv(RESULTS / "vergleich_aktivitaeten.csv")[["activity", "Beschreibung"]]
    besch = besch.set_index("activity").Beschreibung.to_dict()
    err_act.insert(0, "Beschreibung", [besch.get(a, "") for a in err_act.index])
    out = err_act.copy(); out.index.name = "Aktivitaet"
    out["Fehlerart"] = ["Fehlalarm" if a.startswith("D") else "uebersehener Sturz" for a in out.index]
    out.to_csv(OUT / "grenzfall_fehler_je_aktivitaet.csv")

    rang = err_act[NONSTAT].sum(axis=1).sort_values(ascending=False)
    print("\nRangfolge (Summe der Fehler der 8 nicht-statischen Konfigurationen):")
    print(rang.head(13).to_string())

    # 2) Übergänge behoben / bleibt / neu, gesamt und je Aktivität.
    #    behoben = falsch bei "von", richtig bei "nach"; bleibt = bei beiden falsch;
    #    neu = richtig bei "von", falsch bei "nach". FP und FN getrennt.
    rows = []
    for a, b in PAIRS:
        for act in ["alle"] + sorted(df.activity.unique()):
            d = df if act == "alle" else df[df.activity == act]
            for kind, ylab in (("FP", 0), ("FN", 1)):
                dd = d[d.is_fall == ylab]
                if len(dd) == 0:
                    continue
                ea, eb = dd[a] == 1, dd[b] == 1
                r = dict(von=a, nach=b, Aktivitaet=act, Art=kind, behoben=int((ea & ~eb).sum()),
                         bleibt=int((ea & eb).sum()), neu=int((~ea & eb).sum()))
                # Aktivitäten ohne jeden Fehler weglassen, damit die Tabelle lesbar bleibt
                if act == "alle" or r["behoben"] + r["bleibt"] + r["neu"] > 0:
                    rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "grenzfall_uebergaenge.csv", index=False)

    # 3) Probanden je Aktivität und Konfiguration: "SA01:2; SE06:1" = 2 Fehler bei SA01 usw.
    rows = []
    for act in sorted(df.activity.unique()):
        for m in METHODS:
            s = df[(df.activity == act) & (df[m] == 1)].subject.value_counts()
            if len(s):
                rows.append(dict(Aktivitaet=act, Methode=m, Fehler=int(s.sum()), n_Probanden=len(s),
                                 Probanden="; ".join(f"{k}:{v}" for k, v in s.items())))
    pd.DataFrame(rows).to_csv(OUT / "grenzfall_probanden.csv", index=False)

    # 4) Schwere Aufnahmen: von mindestens 5 der 8 nicht-statischen Konfigurationen falsch
    df["falsch_in_8_nichtstatischen"] = df[NONSTAT].sum(axis=1)
    hard = df[df.falsch_in_8_nichtstatischen >= 5].sort_values(["is_fall", "activity", "subject"])
    hard[["recording_id", "subject", "activity", "is_fall", "falsch_in_8_nichtstatischen"] + CORE].to_csv(
        OUT / "grenzfall_schwere_aufnahmen.csv", index=False)
    print(f"\nAufnahmen, die >= 5 der 8 nicht-statischen Konfigurationen falsch machen: {len(hard)}")

    # 5) Kombinationsregeln (nachträglich, nur als Hinweis).
    #    UND (&): Alarm nur, wenn beide Methoden Alarm geben -> weniger Fehlalarme.
    #    ODER (|): Alarm, wenn eine der beiden Alarm gibt -> weniger übersehene Stürze.
    #    Mehrheit: mindestens 2 von 3. Die Regeln wurden NACH dem Blick auf die Testdaten
    #    gewählt, die Zahlen sind deshalb zu optimistisch und keine Bewertung.
    def fpfn(p):
        """Anzahl Fehlalarme (FP) und übersehene Stürze (FN) für die Entscheidungen p."""
        return int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())

    combos = {}
    for tag, sfx in (("acc", "acc"), ("acc_gyro", "acc_gyro")):
        a, b, c = P[f"SWD_{sfx}"], P[f"RF_{sfx}"], P[f"CNN_{sfx}"]
        combos[f"SWD UND RF ({tag})"] = a & b
        combos[f"SWD UND CNN ({tag})"] = a & c
        combos[f"RF UND CNN ({tag})"] = b & c
        combos[f"Mehrheit SWD/RF/CNN ({tag})"] = ((a + b + c) >= 2).astype(int)
        combos[f"SWD ODER RF ({tag})"] = a | b
        combos[f"RF ODER CNN ({tag})"] = b | c
    combos["RF_acc UND CNN_acc_gyro"] = P["RF_acc"] & P["CNN_acc_gyro"]
    combos["SWD_acc UND CNN_acc_gyro"] = P["SWD_acc"] & P["CNN_acc_gyro"]
    combos["Mehrheit SWD_acc/RF_acc/CNN_acc_gyro"] = (
        (P["SWD_acc"] + P["RF_acc"] + P["CNN_acc_gyro"]) >= 2).astype(int)
    rows = [dict(Regel=k, FP=fpfn(v)[0], FN=fpfn(v)[1], Fehler=sum(fpfn(v))) for k, v in combos.items()]
    for m in ["SWD_acc", "RF_acc", "CNN_acc_gyro", "RF_acc_gyro", "CNN_acc"]:
        rows.append(dict(Regel="einzeln " + m, FP=fpfn(P[m])[0], FN=fpfn(P[m])[1], Fehler=sum(fpfn(P[m]))))
    pd.DataFrame(rows).sort_values("Fehler", kind="stable").to_csv(OUT / "grenzfall_kombinationen.csv", index=False)

    # 6) Alarmgrenze (beschreibend, auf den Testdaten selbst -> keine Bewertung!)
    #    Zuerst prüfen, dass Score >= 0,5 genau die gespeicherten Entscheidungen ergibt.
    rows = []
    for m in ["RF_acc", "RF_acc_gyro", "CNN_acc", "CNN_acc_gyro"]:
        assert int(((S[m] >= 0.5).astype(int) != P[m]).sum()) == 0, m
        for thr in [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            pr = (S[m] >= thr).astype(int)
            rows.append(dict(Methode=m, Alarmgrenze=thr, FP=int(((pr == 1) & (y == 0)).sum()),
                             FN=int(((pr == 0) & (y == 1)).sum())))
    pd.DataFrame(rows).to_csv(OUT / "grenzfall_alarmgrenze_beschreibend.csv", index=False)

    plot_restfehler(err_act)
    plot_score(P, S, y)
    print(f"\nGeschrieben nach {OUT}:")
    for f in sorted(OUT.glob("grenzfall_*")):
        print("  ", f.name)


# Einheitliches Aussehen der beiden Abbildungen (kleine Schrift für eine Spalte in LaTeX,
# pdf.fonttype 42 = Schrift im PDF bleibt als Text eingebettet).
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})

# Methodenfamilie -> (Farbe, Marker, Name in der Legende); Farben farbenblind-freundlich (Okabe-Ito)
FAM = {"SWD": ("#0072B2", "s", "Mehrstufige Schwelle"), "RF": ("#D55E00", "o", "Random Forest"),
       "HYB": ("#009E73", "^", "Hybrid"), "CNN": ("#CC79A7", "D", "1D-CNN")}
# Kurze Beschreibungen für die y-Achse von grenzfall_restfehler.pdf
SHORT = {"D14": "Drehen im Liegen", "D18": "Stolpern ohne Sturz", "D04": "Schnell joggen",
         "D11": "In Stuhl zurückfallen", "D06": "Treppe schnell", "D13": "Schnell hinlegen",
         "D03": "Langsam joggen", "D19": "Leicht springen", "F13": "Vorwärts aus dem Sitzen",
         "F10": "Vorwärts beim Hinsetzen", "F08": "Vorwärts beim Aufstehen",
         "F11": "Rückwärts beim Hinsetzen", "F15": "Seitlich aus dem Sitzen",
         "F07": "Beim Gehen, an Tisch", "F14": "Rückwärts aus dem Sitzen"}


def plot_restfehler(err_act):
    """
    Abbildung fig:erg_restfehler: Fehler je Aktivität für SWD, RF, Hybrid und CNN.

    Oben die ADL mit den meisten Fehlalarmen, unten die am häufigsten übersehenen Stürze.
    Je Familie zwei Punkte: offen = nur Beschleunigung, gefüllt = mit Gyroskop.

    Parameter:
        err_act: Tabelle "Fehler je Aktivität" aus main() (Zeilen = Aktivitäten).
    """
    a_list = ["D14", "D18", "D04", "D11", "D06", "D13", "D03", "D19"]
    f_list = ["F13", "F10", "F08", "F11", "F15", "F07", "F14"]
    # Senkrechter Versatz je Familie, damit sich die Punkte einer Zeile nicht überdecken
    offs = {"SWD": -0.3, "RF": -0.1, "HYB": 0.1, "CNN": 0.3}
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.9),
                             gridspec_kw=dict(height_ratios=[len(a_list), len(f_list)], hspace=0.42))
    for ax, acts, title in ((axes[0], a_list, "Fehlalarme: Liegen, Stolpern, Joggen"),
                            (axes[1], f_list, "Übersehene Stürze: aus dem Sitzen")):
        for i, a in enumerate(acts):
            yy = len(acts) - 1 - i
            if i % 2 == 0:   # jede zweite Zeile grau hinterlegen (bessere Lesbarkeit)
                ax.axhspan(yy - 0.5, yy + 0.5, color="#F2F2F2", zorder=0, lw=0)
            for f, (col, mk, _) in FAM.items():
                for s, dy, face in (("acc", -0.045, "white"), ("acc_gyro", 0.045, col)):
                    v = err_act.loc[a, f"{f}_{s}"]
                    ax.plot(v, yy + offs[f] + dy, marker=mk, ms=5, mfc=face, mec=col, mew=1.1,
                            ls="none", zorder=3)
        ax.set_yticks(range(len(acts)))
        ax.set_yticklabels([f"{a} {SHORT[a]}" for a in acts][::-1])
        ax.set_ylim(-0.6, len(acts) - 0.4)
        ax.set_title(title)
        ax.set_xlim(-0.6, None)
        ax.margins(x=0.04)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.tick_params(axis="y", length=0)
    axes[0].set_xlabel("Aufnahmen mit Fehlalarm")
    axes[1].set_xlabel("Übersehene Stürze")
    handles = [Line2D([], [], marker=mk, color=col, mfc=col, ls="none", ms=5, label=lab)
               for col, mk, lab in FAM.values()]
    handles += [Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", ms=5, label="nur Beschleunigung"),
                Line2D([], [], marker="o", color="0.3", mfc="0.3", ls="none", ms=5, label="mit Gyroskop")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.22, 0.035), ncol=3, fontsize=7,
               handletextpad=0.3, columnspacing=0.9)
    # Teilbild-Buchstaben a und b links oben (x = -1.0: links neben den langen Achsenbeschriftungen)
    for ax, letter in zip(axes, "ab"):
        ax.text(-1.0, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    fig.savefig(OUT / "grenzfall_restfehler.pdf")
    plt.close(fig)


def plot_score(P, S, y):
    """
    Abbildung fig:erg_score: Score (Sturzwahrscheinlichkeit) der Fehler von RF und CNN.

    Je Methode links die Fehlalarme (Punkte, mit Median-Linie), rechts die übersehenen
    Stürze (Kreuze). Liegen Fehlalarme weit über 0,5, ist das Modell bei ihnen "sicher"
    falsch, und eine andere Alarmgrenze hilft wenig.
    """
    ml = [("RF_acc", "RF\nAcc"), ("RF_acc_gyro", "RF\nAcc+Gyro"), ("CNN_acc", "CNN\nAcc"),
          ("CNN_acc_gyro", "CNN\nAcc+Gyro")]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    # Zufälliger waagerechter Versatz (fester Seed), damit gleiche Scores nicht übereinander liegen
    rng = np.random.default_rng(1)
    for i, (m, _) in enumerate(ml):
        s = S[m]; fp = s[(y == 0) & (P[m] == 1)]; fn = s[(y == 1) & (P[m] == 0)]
        print(f"{m}: Fehlalarme {len(fp)}, Median-Score {np.median(fp):.3f}; übersehene Stürze {len(fn)}")
        ax.scatter(i - 0.12 + rng.uniform(-0.09, 0.09, len(fp)), fp, s=10, marker="o", facecolor="#D55E00",
                   edgecolor="none", alpha=0.75, zorder=3)
        ax.scatter(i + 0.12 + rng.uniform(-0.09, 0.09, len(fn)), fn, s=14, marker="x", color="#0072B2",
                   lw=1.0, zorder=3)
        ax.plot([i - 0.25, i + 0.01], [np.median(fp)] * 2, color="0.15", lw=1.6, zorder=4)
    ax.axhline(0.5, color="0.4", ls="--", lw=0.8, zorder=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([lab for _, lab in ml])
    ax.set_ylim(-0.03, 1.03); ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("Höchste Sturzwahrscheinlichkeit")
    ax.set_title("CNN-Fehlalarme sind sicherer als RF-Fehlalarme")
    ax.legend(handles=[Line2D([], [], marker="o", color="#D55E00", ls="none", ms=4, label="Fehlalarm"),
                       Line2D([], [], marker="x", color="#0072B2", ls="none", ms=5, label="übersehener\nSturz"),
                       Line2D([], [], color="0.15", lw=1.6, label="Median der\nFehlalarme"),
                       Line2D([], [], color="0.4", lw=0.8, ls="--", label="Alarmgrenze 0,5")],
              loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    fig.savefig(OUT / "grenzfall_score.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
