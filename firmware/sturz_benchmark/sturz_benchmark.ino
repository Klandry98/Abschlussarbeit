/*
 * sturz_benchmark.ino - Messung von Latenz und Entscheidungen auf dem Arduino Nano 33 BLE Sense (FF3).
 *
 * Zweck:
 *   Verarbeitet feste Testfenster aus testdaten.h (vom PC erzeugt mit 06_export.py,
 *   Holdout-Proband) mit Schwellenwert, mehrstufiger Schwelle, Random Forest und Hybrid.
 *   Es werden keine Sensoren gelesen, damit alle Methoden exakt dieselben Daten bekommen.
 *
 * Ausgabe über Serial (115200 Baud) als CSV, eine Zeile pro Ergebnis:
 *   E,<methode>,<fenster>,<entscheidung>,<p>        Entscheidung je Testfenster
 *   A,<methode>,<aufnahme>,<entscheidung>           Entscheidung je Testaufnahme (SWD)
 *   L,<methode>,<teil>,<n>,<mittel_us>,<min_us>,<max_us>   Latenz (Merkmale, Modell, gesamt)
 *   ENDE
 * Die Ausgabe in eine Datei speichern und mit
 *   python 06_export.py --serial-log <datei>
 * auswerten.
 *
 * Builds: BUILD_METHODE und BUILD_GYRO siehe sturz_methoden.h, Befehle in firmware/README.md.
 */
#include <Arduino.h>

#include "sturz_methoden.h"
#include "testdaten.h"

#define STURZ_MIN_WIEDERHOLUNGEN 1000

/* Laufende Statistik einer Zeitmessung */
typedef struct {
    uint32_t n;
    uint64_t summe;
    uint32_t minimum;
    uint32_t maximum;
} Messung;

static void messung_start(Messung *m)
{
    m->n = 0;
    m->summe = 0;
    m->minimum = UINT32_MAX;
    m->maximum = 0;
}

static void messung_add(Messung *m, uint32_t dauer)
{
    m->n++;
    m->summe += dauer;
    if (dauer < m->minimum) m->minimum = dauer;
    if (dauer > m->maximum) m->maximum = dauer;
}

static void messung_ausgeben(const char *methode, const char *teil, const Messung *m)
{
    Serial.print("L,");
    Serial.print(methode);
    Serial.print(",");
    Serial.print(teil);
    Serial.print(",");
    Serial.print(m->n);
    Serial.print(",");
    Serial.print(m->n ? (float)m->summe / (float)m->n : 0.0f, 2);
    Serial.print(",");
    Serial.print(m->n ? m->minimum : 0);
    Serial.print(",");
    Serial.println(m->maximum);
}

static void entscheidung_ausgeben(const char *methode, int index, int alarm, float p)
{
    Serial.print("E,");
    Serial.print(methode);
    Serial.print(",");
    Serial.print(index);
    Serial.print(",");
    Serial.print(alarm);
    Serial.print(",");
    Serial.println(p, 4);
}

/* Verhindert, dass der Compiler Berechnungen wegoptimiert, deren Ergebnis sonst niemand liest. */
static volatile float senke;

#if BUILD_METHODE == 1 || BUILD_METHODE == 9
static void teste_sw(const char *name, uint32_t acc_t2, uint32_t gyro_t2)
{
    Messung merkmale, modell, gesamt;
    messung_start(&merkmale);
    messung_start(&modell);
    messung_start(&gesamt);
    for (uint32_t runde = 0; gesamt.n < STURZ_MIN_WIEDERHOLUNGEN || runde == 0; runde++) {
        for (int i = 0; i < STURZ_N_TESTFENSTER; i++) {
            uint32_t a2, w2;
            const uint32_t t0 = micros();
            sturz_fenster_maxima(sturz_testfenster[i], STURZ_FENSTER_LAENGE, &a2, &w2);
            const uint32_t t1 = micros();
            const int alarm = sturz_sw_entscheidung(a2, w2, acc_t2, gyro_t2);
            const uint32_t t2 = micros();
            senke = alarm;
            messung_add(&merkmale, t1 - t0);
            messung_add(&modell, t2 - t1);
            messung_add(&gesamt, t2 - t0);
            if (runde == 0) entscheidung_ausgeben(name, i, alarm, (float)alarm);
        }
    }
    messung_ausgeben(name, "Merkmale", &merkmale);
    messung_ausgeben(name, "Modell", &modell);
    messung_ausgeben(name, "gesamt", &gesamt);
}
#endif

#if BUILD_METHODE == 2 || BUILD_METHODE == 9
static void teste_swd(const char *name, const SturzSwdParameter *p)
{
    Messung gesamt, je_wert;
    messung_start(&gesamt);
    messung_start(&je_wert);
    for (uint32_t runde = 0; gesamt.n < STURZ_MIN_WIEDERHOLUNGEN / 10 || runde == 0; runde++) {
        for (int r = 0; r < STURZ_N_TESTAUFNAHMEN; r++) {
            const int16_t(*aufnahme)[6] = &sturz_aufnahme_daten[sturz_aufnahme_start[r]];
            const int n = sturz_aufnahme_laenge[r];
            const uint32_t t0 = micros();
            const int alarm = sturz_swd_aufnahme(aufnahme, n, p);
            const uint32_t dauer = micros() - t0;
            senke = alarm;
            messung_add(&gesamt, dauer);
            messung_add(&je_wert, dauer / (uint32_t)n);
            if (runde == 0) {
                Serial.print("A,");
                Serial.print(name);
                Serial.print(",");
                Serial.print(r);
                Serial.print(",");
                Serial.println(alarm);
            }
        }
    }
    messung_ausgeben(name, "Aufnahme", &gesamt);
    messung_ausgeben(name, "je_Messwert", &je_wert);
}
#endif

#if STURZ_MIT_RF
/* RF (vorfilter = 0) oder Hybrid (vorfilter = quadrierte Schwelle) */
static void teste_rf(const char *name, int mit_gyro, uint32_t vorfilter_t2)
{
    float m[STURZ_N_MERKMALE_ACC_GYRO];
    Messung merkmale, modell, gesamt;
    messung_start(&merkmale);
    messung_start(&modell);
    messung_start(&gesamt);
    uint32_t rf_aufrufe = 0;
    for (uint32_t runde = 0; gesamt.n < STURZ_MIN_WIEDERHOLUNGEN || runde == 0; runde++) {
        for (int i = 0; i < STURZ_N_TESTFENSTER; i++) {
            float p = 0.0f;
            const uint32_t t0 = micros();
            int offen = 1;
            if (vorfilter_t2 > 0) {
                uint32_t a2, w2;
                sturz_fenster_maxima(sturz_testfenster[i], STURZ_FENSTER_LAENGE, &a2, &w2);
                offen = a2 >= vorfilter_t2;
            }
            if (offen) sturz_merkmale(sturz_testfenster[i], mit_gyro, m);
            const uint32_t t1 = micros();
            if (offen) p = sturz_rf_wahrscheinlichkeit(m, mit_gyro);
            const uint32_t t2 = micros();
            senke = p;
            rf_aufrufe += offen;
            messung_add(&merkmale, t1 - t0);
            messung_add(&modell, t2 - t1);
            messung_add(&gesamt, t2 - t0);
            if (runde == 0) entscheidung_ausgeben(name, i, p >= STURZ_RF_SCHWELLE, p);
        }
    }
    messung_ausgeben(name, "Merkmale", &merkmale);
    messung_ausgeben(name, "Modell", &modell);
    messung_ausgeben(name, "gesamt", &gesamt);
    Serial.print("R,");
    Serial.print(name);
    Serial.print(",");
    Serial.println((float)rf_aufrufe / (float)gesamt.n, 4);
}
#endif

void setup()
{
    Serial.begin(115200);
    while (!Serial) {
        /* warten, bis der serielle Monitor geöffnet ist */
    }
    delay(500);
    Serial.print("START,BUILD_METHODE=");
    Serial.print(BUILD_METHODE);
    Serial.print(",BUILD_GYRO=");
    Serial.print(BUILD_GYRO);
    Serial.print(",Testfenster=");
    Serial.print(STURZ_N_TESTFENSTER);
    Serial.print(",Proband=");
    Serial.println(STURZ_TEST_PROBAND);

    /* In JEDEM Build alle Testdaten einmal lesen, damit Testfenster UND Testaufnahmen im Flash
     * bleiben. Sonst entfernt der Linker in SW/RF die Aufnahmen und in SWD die Fenster, und die
     * Differenz zum leeren Build wird negativ (Messung vom 16.12.2026). */
    {
        int32_t summe = 0;
        for (int i = 0; i < STURZ_N_TESTFENSTER; i++) summe += sturz_testfenster[i][0][0];
        for (int i = 0; i < STURZ_N_TESTAUFNAHMEN; i++) summe += sturz_aufnahme_daten[sturz_aufnahme_start[i]][0];
        senke = summe;
    }
#if (BUILD_METHODE == 1 || BUILD_METHODE == 9) && STURZ_MIT_ACC
    teste_sw("SW_acc", STURZ_SW_ACC_T2, 0u);
#endif
#if (BUILD_METHODE == 1 || BUILD_METHODE == 9) && STURZ_MIT_GYRO
    teste_sw("SW_acc_gyro", STURZ_SW_ACC_GYRO_T2, STURZ_SW_ACC_GYRO_GYRO_T2);
#endif
#if (BUILD_METHODE == 2 || BUILD_METHODE == 9) && STURZ_MIT_ACC
    teste_swd("SWD_acc", &STURZ_SWD_ACC);
#endif
#if (BUILD_METHODE == 2 || BUILD_METHODE == 9) && STURZ_MIT_GYRO
    teste_swd("SWD_acc_gyro", &STURZ_SWD_ACC_GYRO);
#endif
#if (BUILD_METHODE == 3 || BUILD_METHODE == 9) && STURZ_MIT_ACC
    teste_rf("RF_acc", 0, 0u);
#endif
#if (BUILD_METHODE == 3 || BUILD_METHODE == 9) && STURZ_MIT_GYRO
    teste_rf("RF_acc_gyro", 1, 0u);
#endif
#if (BUILD_METHODE == 4 || BUILD_METHODE == 9) && STURZ_MIT_ACC
    teste_rf("HYB_acc", 0, STURZ_VORFILTER_ACC_T2);
#endif
#if (BUILD_METHODE == 4 || BUILD_METHODE == 9) && STURZ_MIT_GYRO
    teste_rf("HYB_acc_gyro", 1, STURZ_VORFILTER_ACC_GYRO_T2);
#endif
    Serial.println("ENDE");
}

void loop()
{
}
