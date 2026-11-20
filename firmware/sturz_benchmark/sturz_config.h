/* sturz_config.h - automatisch erzeugt von 06_export.py, nicht von Hand ändern. */
#ifndef STURZ_CONFIG_H
#define STURZ_CONFIG_H

#define STURZ_TEST_PROBAND "SA01"
#define STURZ_FS 50
#define STURZ_FENSTER_LAENGE 100
#define STURZ_ACC_SKALA 0.001000f    /* mg -> g */
#define STURZ_GYRO_SKALA 0.100000f   /* 0,1 °/s -> °/s */
#define STURZ_RF_SCHWELLE 0.5f

/* SW_acc: T_a = 2.3 g (Fold SA01) */
#define STURZ_SW_ACC_T2 5290000u
/* SW_acc_gyro: T_a = 2.0 g, T_w = 160.0 °/s */
#define STURZ_SW_ACC_GYRO_T2 4000000u
#define STURZ_SW_ACC_GYRO_GYRO_T2 2560000u

/* SWD_acc: {'T_a_g': 1.7, 'T_w_dps': 0.0, 'T_tilt_deg': 40.0, 'T_ff_g': None} */
#define STURZ_SWD_ACC_T2 2890000u
#define STURZ_SWD_ACC_FREIFALL_T2 0u
#define STURZ_SWD_ACC_COS2_Q12 2403u
/* SWD_acc_gyro: {'T_a_g': 1.7, 'T_w_dps': 80.0, 'T_tilt_deg': 40.0, 'T_ff_g': None} */
#define STURZ_SWD_ACC_GYRO_T2 2890000u
#define STURZ_SWD_ACC_GYRO_GYRO_T2 640000u
#define STURZ_SWD_ACC_GYRO_FREIFALL_T2 0u
#define STURZ_SWD_ACC_GYRO_COS2_Q12 2403u

/* Zeitbereiche der mehrstufigen Schwelle in Messwerten relativ zum Aufprall */
#define STURZ_SWD_GYRO_HALB 50
#define STURZ_SWD_FREIFALL_START (-50)
#define STURZ_SWD_FREIFALL_STOP (0)
#define STURZ_SWD_VOR_START (-100)
#define STURZ_SWD_VOR_STOP (-50)
#define STURZ_SWD_NACH_START (50)
#define STURZ_SWD_NACH_STOP (150)

/* Hybrid-Vorfilter (aus den Trainingsprobanden des Modells): 1.7629 g bzw. 1.7629 g */
#define STURZ_VORFILTER_ACC_T2 3107716u
#define STURZ_VORFILTER_ACC_GYRO_T2 3107716u

#endif
