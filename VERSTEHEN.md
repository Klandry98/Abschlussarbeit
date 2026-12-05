# Spickzettel: Wie funktioniert das Projekt?

## Die Frage in einem Satz

Ein Sensor an der Hüfte misst Bewegungen. Das Programm soll erkennen, ob ein
Mensch **gestürzt** ist oder nur etwas **Alltägliches** gemacht hat (gehen,
hinsetzen, springen ...). Verglichen werden ein **einfaches** Verfahren
(feste Schwelle) und ein **lernendes** Verfahren (Random Forest).

## Die Daten (SisFall)

- 38 Personen, ca. 4500 Aufnahmen, jede Aufnahme ist eine Textdatei.
- Jede Aufnahme ist **eine** Aktivität: `D01` bis `D19` = Alltag (ADL), `F01` bis `F15` = Sturz.
- Der Sensor misst 200-mal pro Sekunde:
  - **Beschleunigung** (wie stark wird man geschoben/gebremst?) in *g*. Im Stillstand ist das 1 g (die Erdanziehung).
  - **Drehrate** (Gyroskop: wie schnell dreht man sich?) in Grad pro Sekunde.

## Der Ablauf: die Skripte nacheinander

```
SisFall-Textdateien
        │
        ▼
01_datensatz_check.py   Einlesen, aufbereiten, prüfen  ──► cache/ (schneller Zwischenspeicher)
        │
        ├──► 02_schwellenwert.py   Methode 1: feste Schwelle       ──► predictions_SW_*.csv
        │
        ├──► 03_random_forest.py   Methode 2: Random Forest + Hybrid ──► predictions_RF_*/HYB_*.csv
        │
        ├──► 05_cnn.py            Methode 3: 1D-CNN                ──► predictions_CNN_*.csv
        │
        ▼
04_vergleich.py         Alle Methoden vergleichen ──► Tabellen, Heatmap, Signifikanztest
        │
        ▼
06_export.py            Schwelle und RF nach C für den Arduino ──► firmware/, ff3_*.csv
        │
        ▼
07_ereignisse.py        Wann kommt der Alarm? Fehlalarme pro Stunde ──► ereignis_*.csv
```

Die Hilfsdateien werden nicht selbst gestartet, die Skripte benutzen sie wie einen Werkzeugkasten:

| Datei | Vergleich aus dem Alltag |
|---|---|
| `config.py` | Der **Einstellungszettel**: alle Zahlen an einer Stelle |
| `sisfall_loader.py` | Der **Postbote**: holt die Dateien und packt sie aus |
| `preprocessing.py` | Die **Küche**: schneiden, filtern, Kennzahlen ausrechnen |
| `evaluation.py` | Der **Schiedsrichter**: zählt Treffer und Fehler, immer nach denselben Regeln |

## Schritt für Schritt

### 1. Aufbereiten (`sisfall_loader.py`, `preprocessing.py`)
1. **Umrechnen:** Die Zahlen in den Dateien sind Rohwerte des Sensors. Mit einer Formel
   aus der Datensatz-Beschreibung werden daraus g und Grad/s.
2. **Glätten (Tiefpass 5 Hz):** Zitterndes Rauschen wird entfernt, die eigentliche Bewegung bleibt.
   Der Filter schaut nur in die **Vergangenheit**, genau wie später der Mikrocontroller.
3. **Ausdünnen (200 → 50 Hz):** Es wird nur jeder 4. Wert behalten. Das reicht und spart Speicher.
4. **Betrag:** Aus x, y und z wird eine Zahl: *wie stark insgesamt?* Dann ist egal, wie der Sensor gedreht ist.
5. **Fenster:** Die Aufnahme wird in Stücke von 2 Sekunden geschnitten. Alle 0,5 Sekunden
   beginnt ein neues Stück, die Stücke überlappen sich also.

### 2. Methode 1: Schwellenwert (`02_schwellenwert.py`)
- Regel: **Alarm, wenn die Beschleunigung in einem Fenster über T_a liegt**
  (Variante mit Gyro: *und* die Drehrate über T_w).
- Welche Schwelle ist die beste? Das Programm probiert alle Werte von 1,2 bis 6,0 g aus
  (mit Gyro zusätzlich 0 bis 500 °/s) und nimmt den, bei dem die **balancierte Genauigkeit**
  am höchsten ist: der Mittelwert aus Sensitivität und Spezifität. Das ist nicht dasselbe
  wie „die meisten Aufnahmen richtig“: Stürze und Alltag zählen so gleich viel, auch wenn es
  mehr ADL- als Sturzaufnahmen gibt.
- Gesucht wird nur auf den 37 Trainingspersonen (LOSO), die Testperson ist nie dabei.

### 3. Methode 2: Random Forest (`03_random_forest.py`)
- Pro Fenster werden **13 bzw. 20 Kennzahlen** berechnet: Mittelwert, stärkste Spitze,
  wie stark es schwankt, wie sehr sich die Lage geändert hat (Kippwinkel) usw.
- Der **Random Forest** besteht aus 50 Entscheidungsbäumen. Jeder Baum stellt Ja/Nein-Fragen
  („Spitze größer als 3 g?“, „Lage um mehr als 60° geändert?“) und landet in einem Blatt.
  Das Blatt liefert keine Ja/Nein-Stimme, sondern eine **Wahrscheinlichkeit** für „Sturz“
  (Anteil der Sturzfenster, die im Training dort gelandet sind, z. B. 0,8).
  Der Wald **mittelt** diese Wahrscheinlichkeiten über alle 50 Bäume. Ist der Mittelwert
  mindestens 0,5, gibt das Fenster Alarm.
- **Hybrid:** Vor den Random Forest kommt eine einfache Schwelle als Türsteher. Nur wenn die
  Beschleunigung überhaupt hoch genug ist, wird der (rechenintensivere) Random Forest gefragt.
  Das spart auf dem Gerät Energie, denn er läuft nur in ca. 20 % der Fenster.

### 3b. Methode 3: 1D-CNN (`05_cnn.py`)
- Ein kleines neuronales Netz bekommt direkt das Signal des Fensters (keine Kennzahlen).
  Es lernt selbst, welche Formen einen Sturz verraten.
- Läuft nur am PC. Die int8-Variante zeigt, wie groß es auf einem Mikrocontroller wäre (ca. 17 KB).

### 3c. Mehrstufige Schwelle (in `02_schwellenwert.py`)
- Stufe 1: starker Aufprall. Stufe 2: 1 bis 3 Sekunden danach ist der Körper um mindestens
  ca. 40° anders geneigt als vorher (man liegt). Nur einfache Vergleiche und Mittelwerte.

### 4. Vergleich (`04_vergleich.py`)
- Alle Methoden werden an **denselben Aufnahmen** gemessen.
- **Heatmap:** Bei welcher Aktivität macht welche Methode die meisten Fehler?
- **McNemar-Test:** Ist der Unterschied zwischen zwei Methoden echt oder nur Zufall?
- **Wilcoxon-Test:** dieselbe Frage, aber jede Person zählt nur einmal (fairer, weil Aufnahmen
  derselben Person sich ähneln). **Holm-Korrektur:** Wer viele Tests macht, findet sonst zufällig
  „Treffer“; Holm macht die Schwelle entsprechend strenger.
- **Bootstrap-Intervalle:** Die Tests sagen nur, *ob* zwei Methoden verschieden sind. Das Intervall
  sagt, *wie groß* der Unterschied ist. Dazu werden 10 000-mal 38 Personen mit Zurücklegen gezogen
  und der Unterschied jedes Mal neu berechnet. Liegt 0 im Intervall, ist kein Unterschied gesichert.
- **Mehrere Seeds:** RF und CNN hängen vom Zufall ab (Startwerte). Beide werden deshalb mit
  5 Seeds wiederholt; verglichen werden Mittelwert und Streuung, nicht ein einzelner Lauf.
- **Zerlegung:** Was bringt das **bessere Verfahren** (RF statt Schwelle), was der **zusätzliche
  Sensor** (Gyroskop)? Beides wird einzeln gezeigt, weil das Gyroskop beim RF nichts bringt.

### 5. Auf das Board (`06_export.py`, `firmware/`)
- Schwelle und Random Forest werden in C übersetzt. Am PC wurde geprüft: Der C-Code entscheidet
  in 100 % der Testfälle genau wie Python. Auf dem Arduino werden dann Rechenzeit und Speicher gemessen.
- Größe eines Random Forest: Die C-Datei ist ca. 850 KB groß, aber das ist nur **Text**.
  Übersetzt belegt er ca. 100 KB Flash (Näherung mit dem PC-Compiler; der genaue Wert für den
  Arduino entsteht bei der Board-Messung).

### 6. Ereignisse (`07_ereignisse.py`)
- Die Hauptauswertung sagt je Aufnahme nur „Alarm ja/nein“. Hier wird nachgespielt, **wann** der
  Alarm kommt (Zeit vom Aufprall bis zum Alarm) und **wie oft** es im Alltag Fehlalarm gibt
  (pro Stunde; Alarme innerhalb von 10 s zählen als einer).

## Wichtige Begriffe

| Begriff | Einfach erklärt |
|---|---|
| **Aufnahme** | Eine Datei = eine Person macht einmal eine Aktivität. Das ist die Einheit, die bewertet wird. |
| **Alarm einer Aufnahme** | Mindestens **ein** Fenster der Aufnahme sagt „Sturz“. |
| **TP / FN** | Sturz erkannt / Sturz **verpasst** (gefährlich!) |
| **FP / TN** | Fehlalarm bei Alltag (nervig) / Alltag richtig ignoriert |
| **Sensitivität** | Wie viele der echten Stürze werden erkannt? |
| **Spezifität** | Wie viele Alltagsaktivitäten laufen ohne Fehlalarm durch? |
| **LOSO** (Leave-One-Subject-Out) | Eine Person wird beiseitegelegt, mit den anderen 37 wird gelernt bzw. die Schwelle gewählt, getestet wird an der beiseitegelegten Person. Das wird für alle 38 Personen wiederholt. So wird das Programm immer an einer Person getestet, die es **noch nie gesehen** hat, wie im echten Einsatz. |
| **Leckage** | Wenn Testdaten heimlich beim Lernen helfen. Das Ergebnis sieht dann zu gut aus. LOSO verhindert das. |
| **Grenzfall** | Eine Alltagsbewegung, die wie ein Sturz aussieht (z. B. schnell hinsetzen, springen). |

## Ergebnisse (Lauf vom 18.11.2026)

| Methode | Sensitivität | Spezifität | Fehlalarme (FP) | verpasste Stürze (FN) |
|---|---|---|---|---|
| Schwelle, nur Acc | 0,935 | 0,833 | 453 | 117 |
| Schwelle, Acc + Gyro | 0,904 | 0,919 | 220 | 172 |
| Mehrstufige Schwelle, nur Acc | 0,987 | 0,984 | 44 | 23 |
| Mehrstufige Schwelle, Acc + Gyro | 0,987 | 0,984 | 44 | 24 |
| Random Forest, nur Acc | 0,997 | 0,984 | 43 | 6 |
| Random Forest, Acc + Gyro | 0,993 | 0,985 | 40 | 12 |
| Hybrid, nur Acc | 0,987 | 0,986 | 37 | 23 |
| Hybrid, Acc + Gyro | 0,984 | 0,986 | 38 | 28 |
| 1D-CNN, nur Acc | 0,997 | 0,974 | 70 | 5 |
| 1D-CNN, Acc + Gyro | 0,999 | 0,976 | 64 | 1 |

**Kernaussagen:**
* Eine **einfache** Schwelle (nur „Spitze über 2,3 g“) macht viele Fehler, besonders Fehlalarme.
* Eine **mehrstufige** Schwelle („Aufprall, und danach liegt man anders als vorher“) ist fast so gut
  wie die lernenden Verfahren. Der Unterschied zum Random Forest ist statistisch nicht gesichert.
* Das Gyroskop hilft nur der einfachen Schwelle, und auch dort nur gegen Fehlalarme; den lernenden Verfahren bringt es kaum etwas.
* Was übrig bleibt, sind Grenzfälle wie Stolpern (D18) oder Zurückfallen in den Stuhl (D11),
  bei denen alle Verfahren manchmal falsch liegen.

## Python in 60 Sekunden (für Zuhörer ohne Vorkenntnisse)

- `import numpy as np`: Fertige Werkzeugkiste laden (numpy = Rechnen mit vielen Zahlen auf einmal).
- `def name(...):`: Eine **Funktion** definieren, also ein Rezept mit Zutaten (Parameter) und Ergebnis (`return`).
- `for x in liste:`: Etwas für jedes Element wiederholen.
- `[f(x) for x in liste]`: **List-Comprehension**, die Kurzform „mach aus jedem Element etwas Neues“.
- `{"D01": "Langsam gehen"}`: **Wörterbuch (dict)**, schlägt zu einem Schlüssel einen Wert nach.
- `with open(datei) as f:`: Datei öffnen, und am Ende **automatisch wieder schließen**.
- `if __name__ == "__main__":`: „Nur ausführen, wenn diese Datei direkt gestartet wird.“
- Eingerückter Code gehört zum Block darüber. In Python ersetzt die Einrückung die Klammern.
