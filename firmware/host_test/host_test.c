/*
 * host_test.c - Prüft den C-Code auf dem PC, bevor er auf das Board kommt.
 *
 * Zweck:
 *   Benutzt genau dieselben Header wie der Arduino-Sketch und gibt die
 *   Entscheidungen im selben CSV-Format aus (ohne Zeitmessung). 06_export.py
 *   übersetzt die Datei mit gcc, startet sie und vergleicht mit Python.
 *
 * Übersetzen (macht 06_export.py automatisch):
 *   gcc -O2 -I ../sturz_benchmark host_test.c -o host_test -lm
 */
#include <stdio.h>

#include "sturz_methoden.h"
#include "testdaten.h"

static void fenster_sw(const char *name, uint32_t acc_t2, uint32_t gyro_t2)
{
    for (int i = 0; i < STURZ_N_TESTFENSTER; i++) {
        uint32_t a2, w2;
        sturz_fenster_maxima(sturz_testfenster[i], STURZ_FENSTER_LAENGE, &a2, &w2);
        const int alarm = sturz_sw_entscheidung(a2, w2, acc_t2, gyro_t2);
        printf("E,%s,%d,%d,%.4f\n", name, i, alarm, (float)alarm);
    }
}

static void aufnahmen_swd(const char *name, const SturzSwdParameter *p)
{
    for (int r = 0; r < STURZ_N_TESTAUFNAHMEN; r++) {
        const int16_t(*aufnahme)[6] = &sturz_aufnahme_daten[sturz_aufnahme_start[r]];
        printf("A,%s,%d,%d\n", name, r, sturz_swd_aufnahme(aufnahme, sturz_aufnahme_laenge[r], p));
    }
}

static void fenster_rf(const char *name, int mit_gyro, uint32_t vorfilter_t2)
{
    float m[STURZ_N_MERKMALE_ACC_GYRO];
    for (int i = 0; i < STURZ_N_TESTFENSTER; i++) {
        int offen = 1;
        float p = 0.0f;
        if (vorfilter_t2 > 0) {
            uint32_t a2, w2;
            sturz_fenster_maxima(sturz_testfenster[i], STURZ_FENSTER_LAENGE, &a2, &w2);
            offen = a2 >= vorfilter_t2;
        }
        if (offen) {
            sturz_merkmale(sturz_testfenster[i], mit_gyro, m);
            p = sturz_rf_wahrscheinlichkeit(m, mit_gyro);
        }
        printf("E,%s,%d,%d,%.4f\n", name, i, p >= STURZ_RF_SCHWELLE, p);
    }
}

int main(void)
{
    fenster_sw("SW_acc", STURZ_SW_ACC_T2, 0u);
    fenster_sw("SW_acc_gyro", STURZ_SW_ACC_GYRO_T2, STURZ_SW_ACC_GYRO_GYRO_T2);
    aufnahmen_swd("SWD_acc", &STURZ_SWD_ACC);
    aufnahmen_swd("SWD_acc_gyro", &STURZ_SWD_ACC_GYRO);
    fenster_rf("RF_acc", 0, 0u);
    fenster_rf("RF_acc_gyro", 1, 0u);
    fenster_rf("HYB_acc", 0, STURZ_VORFILTER_ACC_T2);
    fenster_rf("HYB_acc_gyro", 1, STURZ_VORFILTER_ACC_GYRO_T2);
    printf("ENDE\n");
    return 0;
}
