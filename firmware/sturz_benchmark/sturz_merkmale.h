/*
 * sturz_merkmale.h - Merkmalsberechnung für den Random Forest in C.
 *
 * Zweck:
 *   Berechnet für ein Fenster (2 s = 100 Messwerte, 6 Kanäle) genau dieselben
 *   Merkmale wie preprocessing.window_features() in Python, in derselben
 *   Reihenfolge. Rechnet mit float (der Cortex-M4F hat eine FPU für float).
 *
 * Eingabe-Format (gilt für alle Dateien in firmware/):
 *   int16_t fenster[STURZ_FENSTER_LAENGE][6]
 *   Spalten 0-2: Beschleunigung in mg (1 g = 1000)
 *   Spalten 3-5: Drehrate in 0,1 °/s (100 °/s = 1000)
 *
 * Merkmale (13 bzw. 20):
 *   a_mean, a_std, a_min, a_max, a_range, a_jerk_max,
 *   ax_mean, ay_mean, az_mean, ax_std, ay_std, az_std, tilt_change_deg,
 *   [w_mean, w_std, w_max, wx_std, wy_std, wz_std, w_integral_deg]
 */
#ifndef STURZ_MERKMALE_H
#define STURZ_MERKMALE_H

#include <math.h>
#include <stdint.h>

#include "sturz_config.h"

#define STURZ_N_MERKMALE_ACC 13
#define STURZ_N_MERKMALE_ACC_GYRO 20

/* Mittelwert und Standardabweichung (wie numpy: durch n teilen, nicht n-1). */
static inline void sturz_mittel_std(const float *werte, int n, float *mittel, float *std_abw)
{
    float summe = 0.0f;
    for (int i = 0; i < n; i++) {
        summe += werte[i];
    }
    const float m = summe / (float)n;
    float quadrat_summe = 0.0f;
    for (int i = 0; i < n; i++) {
        const float d = werte[i] - m;
        quadrat_summe += d * d;
    }
    *mittel = m;
    *std_abw = sqrtf(quadrat_summe / (float)n);
}

/*
 * Berechnet die Merkmale eines Fensters.
 *   fenster:  Eingabe (siehe oben)
 *   mit_gyro: 0 = 13 Merkmale, 1 = 20 Merkmale
 *   out:      Ausgabe, mindestens 20 Einträge
 */
static inline void sturz_merkmale(const int16_t fenster[][6], int mit_gyro, float *out)
{
    const int n = STURZ_FENSTER_LAENGE;
    float betrag[STURZ_FENSTER_LAENGE];
    float achse[STURZ_FENSTER_LAENGE];
    float mittel, std_abw;

    /* Betrag |a| in g */
    for (int i = 0; i < n; i++) {
        const float x = fenster[i][0] * STURZ_ACC_SKALA;
        const float y = fenster[i][1] * STURZ_ACC_SKALA;
        const float z = fenster[i][2] * STURZ_ACC_SKALA;
        betrag[i] = sqrtf(x * x + y * y + z * z);
    }
    sturz_mittel_std(betrag, n, &mittel, &std_abw);
    float minimum = betrag[0], maximum = betrag[0], ruck = 0.0f;
    for (int i = 0; i < n; i++) {
        if (betrag[i] < minimum) minimum = betrag[i];
        if (betrag[i] > maximum) maximum = betrag[i];
        if (i > 0) {
            const float d = fabsf(betrag[i] - betrag[i - 1]);
            if (d > ruck) ruck = d;
        }
    }
    out[0] = mittel;
    out[1] = std_abw;
    out[2] = minimum;
    out[3] = maximum;
    out[4] = maximum - minimum;
    out[5] = ruck * (float)STURZ_FS;

    /* Einzelne Achsen: erst alle Mittelwerte, dann alle Standardabweichungen */
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < n; i++) {
            achse[i] = fenster[i][k] * STURZ_ACC_SKALA;
        }
        sturz_mittel_std(achse, n, &mittel, &std_abw);
        out[6 + k] = mittel;
        out[9 + k] = std_abw;
    }

    /* Lageänderung: Richtung im ersten und letzten Viertel vergleichen */
    const int viertel = n / 4 > 0 ? n / 4 : 1;
    float v1[3] = {0.0f, 0.0f, 0.0f}, v2[3] = {0.0f, 0.0f, 0.0f};
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < viertel; i++) {
            v1[k] += fenster[i][k] * STURZ_ACC_SKALA;
            v2[k] += fenster[n - viertel + i][k] * STURZ_ACC_SKALA;
        }
        v1[k] /= (float)viertel;
        v2[k] /= (float)viertel;
    }
    const float skalar = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    const float laengen = sqrtf(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
                        * sqrtf(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
    float cos_winkel = skalar / (laengen + 1e-9f);
    if (cos_winkel > 1.0f) cos_winkel = 1.0f;
    if (cos_winkel < -1.0f) cos_winkel = -1.0f;
    out[12] = acosf(cos_winkel) * (180.0f / 3.14159265358979f);

    if (!mit_gyro) {
        return;
    }

    /* Betrag |w| in °/s */
    float summe = 0.0f;
    for (int i = 0; i < n; i++) {
        const float x = fenster[i][3] * STURZ_GYRO_SKALA;
        const float y = fenster[i][4] * STURZ_GYRO_SKALA;
        const float z = fenster[i][5] * STURZ_GYRO_SKALA;
        betrag[i] = sqrtf(x * x + y * y + z * z);
        summe += betrag[i];
    }
    sturz_mittel_std(betrag, n, &mittel, &std_abw);
    maximum = betrag[0];
    for (int i = 1; i < n; i++) {
        if (betrag[i] > maximum) maximum = betrag[i];
    }
    out[13] = mittel;
    out[14] = std_abw;
    out[15] = maximum;
    for (int k = 0; k < 3; k++) {
        for (int i = 0; i < n; i++) {
            achse[i] = fenster[i][3 + k] * STURZ_GYRO_SKALA;
        }
        sturz_mittel_std(achse, n, &mittel, &std_abw);
        out[16 + k] = std_abw;
    }
    out[19] = summe / (float)STURZ_FS;
}

#endif /* STURZ_MERKMALE_H */
