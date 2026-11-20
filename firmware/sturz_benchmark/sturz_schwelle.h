/*
 * sturz_schwelle.h - Schwellenwertverfahren in Festkomma-C (nur Ganzzahlen).
 *
 * Zweck:
 *   SW  (statisch):    Alarm im Fenster, wenn max |a| >= T_a (und max |w| >= T_w).
 *   SWD (mehrstufig):  Aufprall |a| >= T_a, Lage danach um mindestens T_tilt gekippt,
 *                      optional freier Fall vorher und Drehrate um den Aufprall.
 *   Hybrid-Vorfilter:  max |a| im Fenster >= Vorfilter-Schwelle.
 *
 * Trick: Statt |a| = Wurzel(x² + y² + z²) mit T_a zu vergleichen, wird
 * x² + y² + z² mit T_a² verglichen. Das braucht keine Wurzel und keine Kommazahl.
 * Die quadrierten Schwellen erzeugt 06_export.py in sturz_config.h.
 *
 * Eingabe-Format wie in sturz_merkmale.h (mg und 0,1 °/s als int16_t).
 */
#ifndef STURZ_SCHWELLE_H
#define STURZ_SCHWELLE_H

#include <stdint.h>

#include "sturz_config.h"

/* Quadrat des Betrags. Größter Wert 3 * 32767² passt in uint32_t. */
static inline uint32_t sturz_betrag2(int16_t x, int16_t y, int16_t z)
{
    const int32_t xx = (int32_t)x * x, yy = (int32_t)y * y, zz = (int32_t)z * z;
    return (uint32_t)xx + (uint32_t)yy + (uint32_t)zz;
}

/* Maxima der quadrierten Beträge in einem Fenster ("Merkmale" des Schwellenwerts). */
static inline void sturz_fenster_maxima(const int16_t fenster[][6], int n,
                                        uint32_t *acc_max2, uint32_t *gyro_max2)
{
    uint32_t a_max = 0, w_max = 0;
    for (int i = 0; i < n; i++) {
        const uint32_t a2 = sturz_betrag2(fenster[i][0], fenster[i][1], fenster[i][2]);
        const uint32_t w2 = sturz_betrag2(fenster[i][3], fenster[i][4], fenster[i][5]);
        if (a2 > a_max) a_max = a2;
        if (w2 > w_max) w_max = w2;
    }
    *acc_max2 = a_max;
    *gyro_max2 = w_max;
}

/* Entscheidung SW: 1 = Alarm. Für SW_acc ist gyro_t2 = 0 (immer erfüllt). */
static inline int sturz_sw_entscheidung(uint32_t acc_max2, uint32_t gyro_max2,
                                        uint32_t acc_t2, uint32_t gyro_t2)
{
    return acc_max2 >= acc_t2 && gyro_max2 >= gyro_t2;
}

static inline int sturz_klemme(int i, int n)
{
    return i < 0 ? 0 : (i > n ? n : i);
}

/*
 * Mittlerer Beschleunigungsvektor über [start, stop) in Einheiten von 8 mg.
 * Wie in Python: liegt der Bereich außerhalb der Aufnahme, wird der nächste
 * Messwert genommen.
 */
static inline void sturz_mittelvektor(const int16_t aufnahme[][6], int n, int start, int stop,
                                      int32_t out[3])
{
    start = sturz_klemme(start, n);
    stop = sturz_klemme(stop, n);
    if (stop <= start) {
        start = sturz_klemme(stop - 1, n);
        stop = start + 1;
    }
    const int32_t laenge = stop - start;
    for (int k = 0; k < 3; k++) {
        int32_t summe = 0;
        for (int i = start; i < stop; i++) {
            summe += aufnahme[i][k];
        }
        /* gerundete Division, dann in 8-mg-Einheiten (damit nichts überläuft) */
        const int32_t teiler = laenge * 8;
        out[k] = (summe >= 0 ? summe + teiler / 2 : summe - teiler / 2) / teiler;
    }
}

/*
 * Lage gekippt um mindestens T_tilt? Ohne Winkelfunktion:
 *   Winkel >= T  <=>  cos(Winkel) <= cos(T)  <=>  v1·v2 <= cos(T) * |v1| * |v2|
 * Bei v1·v2 <= 0 ist der Winkel >= 90° und damit >= T (T liegt zwischen 0 und 90°).
 * Sonst beide Seiten quadrieren; cos²(T) liegt als Q12-Zahl vor (4096 = 1,0).
 */
static inline int sturz_gekippt(const int32_t v1[3], const int32_t v2[3], uint32_t cos2_q12)
{
    const int64_t skalar = (int64_t)v1[0] * v2[0] + (int64_t)v1[1] * v2[1] + (int64_t)v1[2] * v2[2];
    if (skalar <= 0) {
        return 1;
    }
    const uint64_t n1 = (uint64_t)((int64_t)v1[0] * v1[0] + (int64_t)v1[1] * v1[1] + (int64_t)v1[2] * v1[2]);
    const uint64_t n2 = (uint64_t)((int64_t)v2[0] * v2[0] + (int64_t)v2[1] * v2[1] + (int64_t)v2[2] * v2[2]);
    return (uint64_t)skalar * (uint64_t)skalar * 4096u <= n1 * n2 * cos2_q12;
}

/* Parameter der mehrstufigen Schwelle (alle quadriert bzw. als Q12). */
typedef struct {
    uint32_t acc_t2;        /* (T_a in mg)² */
    uint32_t gyro_t2;       /* (T_w in 0,1 °/s)², 0 = aus */
    uint32_t freifall_t2;   /* (T_ff in mg)², 0 = Stufe 0 aus */
    uint32_t cos2_q12;      /* cos²(T_tilt) * 4096; 4096 = Stufe 2 aus (T_tilt = 0) */
} SturzSwdParameter;

/*
 * Mehrstufige Schwelle über eine ganze Aufnahme (Puffer). 1 = Alarm.
 * Entspricht in Python swd_candidates() + den gewählten Schwellen. Im Dauerbetrieb
 * reicht dafür ein Ringpuffer von 5 s (2 s vor und 3 s nach dem Aufprall).
 */
static inline int sturz_swd_aufnahme(const int16_t aufnahme[][6], int n, const SturzSwdParameter *p)
{
    for (int t = 0; t < n; t++) {
        const uint32_t a2 = sturz_betrag2(aufnahme[t][0], aufnahme[t][1], aufnahme[t][2]);
        if (a2 < p->acc_t2) {
            continue;                                   /* Stufe 1: kein Aufprall */
        }
        /* lokales Maximum: >= linker Nachbar, > rechter Nachbar */
        if (t > 0 && a2 < sturz_betrag2(aufnahme[t - 1][0], aufnahme[t - 1][1], aufnahme[t - 1][2])) {
            continue;
        }
        if (t < n - 1 && a2 <= sturz_betrag2(aufnahme[t + 1][0], aufnahme[t + 1][1], aufnahme[t + 1][2])) {
            continue;
        }
        if (p->gyro_t2 > 0) {                           /* Stufe 1: Drehrate um den Aufprall */
            const int start = sturz_klemme(t - STURZ_SWD_GYRO_HALB, n);
            const int stop = sturz_klemme(t + STURZ_SWD_GYRO_HALB + 1, n);
            uint32_t w_max = 0;
            for (int i = start; i < stop; i++) {
                const uint32_t w2 = sturz_betrag2(aufnahme[i][3], aufnahme[i][4], aufnahme[i][5]);
                if (w2 > w_max) w_max = w2;
            }
            if (w_max < p->gyro_t2) continue;
        }
        if (p->freifall_t2 > 0) {                       /* Stufe 0: freier Fall vorher */
            const int start = sturz_klemme(t + STURZ_SWD_FREIFALL_START, n);
            const int stop = sturz_klemme(t + STURZ_SWD_FREIFALL_STOP, n) + 1;
            uint32_t a_min = UINT32_MAX;
            for (int i = start; i < stop && i < n; i++) {
                const uint32_t v = sturz_betrag2(aufnahme[i][0], aufnahme[i][1], aufnahme[i][2]);
                if (v < a_min) a_min = v;
            }
            if (a_min >= p->freifall_t2) continue;
        }
        if (p->cos2_q12 < 4096u) {                      /* Stufe 2: Lage danach */
            int32_t vorher[3], nachher[3];
            sturz_mittelvektor(aufnahme, n, t + STURZ_SWD_VOR_START, t + STURZ_SWD_VOR_STOP, vorher);
            sturz_mittelvektor(aufnahme, n, t + STURZ_SWD_NACH_START, t + STURZ_SWD_NACH_STOP, nachher);
            if (!sturz_gekippt(vorher, nachher, p->cos2_q12)) continue;
        }
        return 1;
    }
    return 0;
}

#endif /* STURZ_SCHWELLE_H */
