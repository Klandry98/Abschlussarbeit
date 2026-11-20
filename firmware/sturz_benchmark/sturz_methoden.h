/*
 * sturz_methoden.h - Entscheidung je Fenster für alle Methoden (gemeinsam für Board und PC-Test).
 *
 * Welche Methoden einkompiliert werden, steuert BUILD_METHODE:
 *   0 = leer (nur Testdaten, Vergleichsbasis für Flash und RAM)
 *   1 = Schwellenwert SW      2 = mehrstufige Schwelle SWD
 *   3 = Random Forest RF      4 = Hybrid (Vorfilter + RF)
 *   9 = alle Methoden (für Entscheidungen und Latenzen in einem Lauf)
 * und BUILD_GYRO: 0 = nur Beschleunigung, 1 = mit Gyroskop, 2 = beide (nur bei 9).
 */
#ifndef STURZ_METHODEN_H
#define STURZ_METHODEN_H

#include <stdint.h>

#include "sturz_config.h"
#include "sturz_merkmale.h"
#include "sturz_schwelle.h"

#ifndef BUILD_METHODE
#define BUILD_METHODE 9
#endif
#ifndef BUILD_GYRO
#define BUILD_GYRO 2
#endif

#define STURZ_MIT_ACC (BUILD_GYRO == 0 || BUILD_GYRO == 2)
#define STURZ_MIT_GYRO (BUILD_GYRO == 1 || BUILD_GYRO == 2)
#define STURZ_MIT_RF (BUILD_METHODE == 3 || BUILD_METHODE == 4 || BUILD_METHODE == 9)

#if STURZ_MIT_RF && STURZ_MIT_ACC
#include "rf_acc_model.h"
#endif
#if STURZ_MIT_RF && STURZ_MIT_GYRO
#include "rf_acc_gyro_model.h"
#endif

/* Wahrscheinlichkeit p(Sturz) des Random Forest für fertige Merkmale. */
static inline float sturz_rf_wahrscheinlichkeit(const float *merkmale, int mit_gyro)
{
    float proba[2] = {0.0f, 0.0f};
#if STURZ_MIT_RF && STURZ_MIT_GYRO
    if (mit_gyro) {
        rf_acc_gyro_predict_proba(merkmale, STURZ_N_MERKMALE_ACC_GYRO, proba, 2);
        return proba[1];
    }
#endif
#if STURZ_MIT_RF && STURZ_MIT_ACC
    if (!mit_gyro) {
        rf_acc_predict_proba(merkmale, STURZ_N_MERKMALE_ACC, proba, 2);
        return proba[1];
    }
#endif
    (void)merkmale;
    (void)mit_gyro;
    return proba[1];
}

static const SturzSwdParameter STURZ_SWD_ACC = {
    STURZ_SWD_ACC_T2, 0u, STURZ_SWD_ACC_FREIFALL_T2, STURZ_SWD_ACC_COS2_Q12};
static const SturzSwdParameter STURZ_SWD_ACC_GYRO = {
    STURZ_SWD_ACC_GYRO_T2, STURZ_SWD_ACC_GYRO_GYRO_T2, STURZ_SWD_ACC_GYRO_FREIFALL_T2,
    STURZ_SWD_ACC_GYRO_COS2_Q12};

#endif /* STURZ_METHODEN_H */
