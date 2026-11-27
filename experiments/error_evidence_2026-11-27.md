# Evidencia de casos de error

Fuente: predicciones finales guardadas, `test.csv` (solo lectura), `train.csv` y la serie diaria de `daily_wide.csv`. No se entrenaron modelos ni se recalcularon resultados globales.

El percentil de |cambio real| es la fracción empírica de cambios absolutos de train menores o iguales al caso. ρ por caso = |error del modelo| / |error de persistencia|; si el denominador es cero, se indica como no definido. Los errores se expresan como predicción − valor real.

Rango de `y_next` en train: [61,173, 1.942,712] COP/kWh.

## Caso 1: 2025-01-02

| Campo | Valor |
|---|---|
| Fecha t | 2025-01-01 |
| Fecha objetivo | 2025-01-02 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | alto |
| Tipo de día | habil |
| y_real | 469,710 COP/kWh |
| Persistencia | 223,300 COP/kWh |
| Predicción HGB-S1 | 204,315 COP/kWh |
| Predicción RF-S1 | 222,040 COP/kWh |
| Error HGB-S1 (predicción − real) | -265,395 COP/kWh |
| Error RF-S1 (predicción − real) | -247,671 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,0770 |
| ρ RF-S1 / persistencia del caso | 1,0051 |
| Precio de hoy (`price_t`) | 223,300 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -219,826 COP/kWh |
| Aportes / media histórica | 192.407.100,000 / 139.490.000,000; razón guardada = 1,3794 |
| Volumen útil | 11.712.873.900,000 |
| Percentil de |cambio real| en train | 99,7 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -18,985 vs. real 246,410 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho -1,260 vs. real 246,410 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2024-12-26: 547,607 COP/kWh
- 2024-12-27: 405,349 COP/kWh
- 2024-12-28: 495,844 COP/kWh
- 2024-12-29: 304,374 COP/kWh
- 2024-12-30: 399,391 COP/kWh
- 2024-12-31: 168,293 COP/kWh
- 2025-01-01: 223,300 COP/kWh
- 2025-01-02: 469,710 COP/kWh

## Caso 2: 2026-07-30

| Campo | Valor |
|---|---|
| Fecha t | 2026-07-29 |
| Fecha objetivo | 2026-07-30 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 977,429 COP/kWh |
| Persistencia | 723,549 COP/kWh |
| Predicción HGB-S1 | 732,097 COP/kWh |
| Predicción RF-S1 | 724,999 COP/kWh |
| Error HGB-S1 (predicción − real) | -245,331 COP/kWh |
| Error RF-S1 (predicción − real) | -252,430 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,9663 |
| ρ RF-S1 / persistencia del caso | 0,9943 |
| Precio de hoy (`price_t`) | 723,549 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -230,700 COP/kWh |
| Aportes / media histórica | 145.490.543,370 / 252.560.000,000; razón guardada = 0,5761 |
| Volumen útil | 14.005.347.100,000 |
| Percentil de |cambio real| en train | 99,8 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 8,548 vs. real 253,880 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 1,450 vs. real 253,880 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-07-23: 949,880 COP/kWh
- 2026-07-24: 849,289 COP/kWh
- 2026-07-25: 696,902 COP/kWh
- 2026-07-26: 569,182 COP/kWh
- 2026-07-27: 628,010 COP/kWh
- 2026-07-28: 708,163 COP/kWh
- 2026-07-29: 723,549 COP/kWh
- 2026-07-30: 977,429 COP/kWh

## Caso 3: 2025-02-12

| Campo | Valor |
|---|---|
| Fecha t | 2025-02-11 |
| Fecha objetivo | 2025-02-12 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | alto |
| Tipo de día | habil |
| y_real | 620,881 COP/kWh |
| Persistencia | 427,908 COP/kWh |
| Predicción HGB-S1 | 410,705 COP/kWh |
| Predicción RF-S1 | 428,523 COP/kWh |
| Error HGB-S1 (predicción − real) | -210,175 COP/kWh |
| Error RF-S1 (predicción − real) | -192,357 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,0891 |
| ρ RF-S1 / persistencia del caso | 0,9968 |
| Precio de hoy (`price_t`) | 427,908 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -250,698 COP/kWh |
| Aportes / media histórica | 136.083.700,000 / 127.970.000,000; razón guardada = 1,0634 |
| Volumen útil | 9.770.288.400,000 |
| Percentil de |cambio real| en train | 99,6 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -17,203 vs. real 192,972 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho 0,615 vs. real 192,972 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-02-05: 710,990 COP/kWh
- 2025-02-06: 740,333 COP/kWh
- 2025-02-07: 648,831 COP/kWh
- 2025-02-08: 492,626 COP/kWh
- 2025-02-09: 627,928 COP/kWh
- 2025-02-10: 601,263 COP/kWh
- 2025-02-11: 427,908 COP/kWh
- 2025-02-12: 620,881 COP/kWh

## Caso 4: 2025-01-05

| Campo | Valor |
|---|---|
| Fecha t | 2025-01-04 |
| Fecha objetivo | 2025-01-05 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | alto |
| Tipo de día | no_laboral |
| y_real | 181,587 COP/kWh |
| Persistencia | 417,171 COP/kWh |
| Predicción HGB-S1 | 388,469 COP/kWh |
| Predicción RF-S1 | 400,307 COP/kWh |
| Error HGB-S1 (predicción − real) | 206,882 COP/kWh |
| Error RF-S1 (predicción − real) | 218,720 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8782 |
| ρ RF-S1 / persistencia del caso | 0,9284 |
| Precio de hoy (`price_t`) | 417,171 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -78,673 COP/kWh |
| Aportes / media histórica | 232.149.400,000 / 139.490.000,000; razón guardada = 1,6643 |
| Volumen útil | 11.836.294.000,000 |
| Percentil de |cambio real| en train | 99,7 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -28,702 vs. real -235,584 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho -16,864 vs. real -235,584 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2024-12-29: 304,374 COP/kWh
- 2024-12-30: 399,391 COP/kWh
- 2024-12-31: 168,293 COP/kWh
- 2025-01-01: 223,300 COP/kWh
- 2025-01-02: 469,710 COP/kWh
- 2025-01-03: 509,858 COP/kWh
- 2025-01-04: 417,171 COP/kWh
- 2025-01-05: 181,587 COP/kWh

## Caso 5: 2026-10-11

| Campo | Valor |
|---|---|
| Fecha t | 2026-10-10 |
| Fecha objetivo | 2026-10-11 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | no_laboral |
| y_real | 543,075 COP/kWh |
| Persistencia | 773,110 COP/kWh |
| Predicción HGB-S1 | 745,739 COP/kWh |
| Predicción RF-S1 | 747,603 COP/kWh |
| Error HGB-S1 (predicción − real) | 202,664 COP/kWh |
| Error RF-S1 (predicción − real) | 204,528 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8810 |
| ρ RF-S1 / persistencia del caso | 0,8891 |
| Precio de hoy (`price_t`) | 773,110 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 113,843 COP/kWh |
| Aportes / media histórica | 172.820.775,320 / 247.190.000,000; razón guardada = 0,6991 |
| Volumen útil | 13.239.558.400,000 |
| Percentil de |cambio real| en train | 99,7 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -27,371 vs. real -230,035 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho -25,507 vs. real -230,035 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-10-04: 652,798 COP/kWh
- 2026-10-05: 615,792 COP/kWh
- 2026-10-06: 598,778 COP/kWh
- 2026-10-07: 652,541 COP/kWh
- 2026-10-08: 769,031 COP/kWh
- 2026-10-09: 871,171 COP/kWh
- 2026-10-10: 773,110 COP/kWh
- 2026-10-11: 543,075 COP/kWh

## Caso 6: 2026-05-12

| Campo | Valor |
|---|---|
| Fecha t | 2026-05-11 |
| Fecha objetivo | 2026-05-12 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 611,294 COP/kWh |
| Persistencia | 394,089 COP/kWh |
| Predicción HGB-S1 | 413,300 COP/kWh |
| Predicción RF-S1 | 408,012 COP/kWh |
| Error HGB-S1 (predicción − real) | -197,993 COP/kWh |
| Error RF-S1 (predicción − real) | -203,281 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,9116 |
| ρ RF-S1 / persistencia del caso | 0,9359 |
| Precio de hoy (`price_t`) | 394,089 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 96,015 COP/kWh |
| Aportes / media histórica | 172.058.710,740 / 284.300.000,000; razón guardada = 0,6052 |
| Volumen útil | 10.915.794.700,000 |
| Percentil de |cambio real| en train | 99,7 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 19,211 vs. real 217,205 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 13,923 vs. real 217,205 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-05-05: 338,813 COP/kWh
- 2026-05-06: 325,737 COP/kWh
- 2026-05-07: 319,173 COP/kWh
- 2026-05-08: 344,750 COP/kWh
- 2026-05-09: 214,557 COP/kWh
- 2026-05-10: 245,275 COP/kWh
- 2026-05-11: 394,089 COP/kWh
- 2026-05-12: 611,294 COP/kWh

## Caso 7: 2025-09-27

| Campo | Valor |
|---|---|
| Fecha t | 2025-09-26 |
| Fecha objetivo | 2025-09-27 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | no_laboral |
| y_real | 302,401 COP/kWh |
| Persistencia | 486,252 COP/kWh |
| Predicción HGB-S1 | 498,002 COP/kWh |
| Predicción RF-S1 | 479,922 COP/kWh |
| Error HGB-S1 (predicción − real) | 195,602 COP/kWh |
| Error RF-S1 (predicción − real) | 177,522 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,0639 |
| ρ RF-S1 / persistencia del caso | 0,9656 |
| Precio de hoy (`price_t`) | 486,252 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 175,354 COP/kWh |
| Aportes / media histórica | 147.082.276,770 / 208.200.000,000; razón guardada = 0,7064 |
| Volumen útil | 13.955.969.900,000 |
| Percentil de |cambio real| en train | 99,6 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 11,751 vs. real -183,851 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho -6,329 vs. real -183,851 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-09-20: 275,658 COP/kWh
- 2025-09-21: 256,666 COP/kWh
- 2025-09-22: 369,819 COP/kWh
- 2025-09-23: 359,008 COP/kWh
- 2025-09-24: 432,725 COP/kWh
- 2025-09-25: 512,115 COP/kWh
- 2025-09-26: 486,252 COP/kWh
- 2025-09-27: 302,401 COP/kWh

## Caso 8: 2026-08-03

| Campo | Valor |
|---|---|
| Fecha t | 2026-08-02 |
| Fecha objetivo | 2026-08-03 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 1.001,715 COP/kWh |
| Persistencia | 789,293 COP/kWh |
| Predicción HGB-S1 | 815,018 COP/kWh |
| Predicción RF-S1 | 846,073 COP/kWh |
| Error HGB-S1 (predicción − real) | -186,697 COP/kWh |
| Error RF-S1 (predicción − real) | -155,642 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8789 |
| ρ RF-S1 / persistencia del caso | 0,7327 |
| Precio de hoy (`price_t`) | 789,293 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 220,111 COP/kWh |
| Aportes / media histórica | 126.380.260,700 / 219.470.000,000; razón guardada = 0,5758 |
| Volumen útil | 13.869.512.400,000 |
| Percentil de |cambio real| en train | 99,7 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 25,725 vs. real 212,422 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 56,780 vs. real 212,422 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-07-27: 628,010 COP/kWh
- 2026-07-28: 708,163 COP/kWh
- 2026-07-29: 723,549 COP/kWh
- 2026-07-30: 977,429 COP/kWh
- 2026-07-31: 978,483 COP/kWh
- 2026-08-01: 964,757 COP/kWh
- 2026-08-02: 789,293 COP/kWh
- 2026-08-03: 1.001,715 COP/kWh

## Caso 9: 2026-06-22

| Campo | Valor |
|---|---|
| Fecha t | 2026-06-21 |
| Fecha objetivo | 2026-06-22 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 654,557 COP/kWh |
| Persistencia | 430,429 COP/kWh |
| Predicción HGB-S1 | 469,979 COP/kWh |
| Predicción RF-S1 | 460,322 COP/kWh |
| Error HGB-S1 (predicción − real) | -184,577 COP/kWh |
| Error RF-S1 (predicción − real) | -194,235 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8235 |
| ρ RF-S1 / persistencia del caso | 0,8666 |
| Precio de hoy (`price_t`) | 430,429 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 20,934 COP/kWh |
| Aportes / media histórica | 199.563.004,960 / 280.280.000,000; razón guardada = 0,7120 |
| Volumen útil | 12.623.350.500,000 |
| Percentil de |cambio real| en train | 99,7 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 39,550 vs. real 224,127 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 29,893 vs. real 224,127 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-06-15: 368,144 COP/kWh
- 2026-06-16: 525,022 COP/kWh
- 2026-06-17: 451,833 COP/kWh
- 2026-06-18: 440,588 COP/kWh
- 2026-06-19: 514,177 COP/kWh
- 2026-06-20: 487,472 COP/kWh
- 2026-06-21: 430,429 COP/kWh
- 2026-06-22: 654,557 COP/kWh

## Caso 10: 2025-12-24

| Campo | Valor |
|---|---|
| Fecha t | 2025-12-23 |
| Fecha objetivo | 2025-12-24 |
| Selección | `10_mayores_errores_HGB` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 273,437 COP/kWh |
| Persistencia | 435,848 COP/kWh |
| Predicción HGB-S1 | 450,130 COP/kWh |
| Predicción RF-S1 | 441,671 COP/kWh |
| Error HGB-S1 (predicción − real) | 176,692 COP/kWh |
| Error RF-S1 (predicción − real) | 168,234 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,0879 |
| ρ RF-S1 / persistencia del caso | 1,0359 |
| Precio de hoy (`price_t`) | 435,848 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 109,583 COP/kWh |
| Aportes / media histórica | 144.202.999,030 / 197.400.000,000; razón guardada = 0,7305 |
| Volumen útil | 13.893.288.300,000 |
| Percentil de |cambio real| en train | 99,4 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 14,282 vs. real -162,411 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho 5,823 vs. real -162,411 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-12-17: 347,094 COP/kWh
- 2025-12-18: 381,708 COP/kWh
- 2025-12-19: 386,990 COP/kWh
- 2025-12-20: 394,314 COP/kWh
- 2025-12-21: 403,272 COP/kWh
- 2025-12-22: 438,637 COP/kWh
- 2025-12-23: 435,848 COP/kWh
- 2025-12-24: 273,437 COP/kWh

## Caso 11: 2026-10-05

| Campo | Valor |
|---|---|
| Fecha t | 2026-10-04 |
| Fecha objetivo | 2026-10-05 |
| Selección | `5_mayores_empeoramientos_vs_B1` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 615,792 COP/kWh |
| Persistencia | 652,798 COP/kWh |
| Predicción HGB-S1 | 686,467 COP/kWh |
| Predicción RF-S1 | 679,258 COP/kWh |
| Error HGB-S1 (predicción − real) | 70,676 COP/kWh |
| Error RF-S1 (predicción − real) | 63,467 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,9098 |
| ρ RF-S1 / persistencia del caso | 1,7150 |
| Precio de hoy (`price_t`) | 652,798 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 43,899 COP/kWh |
| Aportes / media histórica | 108.186.139,600 / 247.190.000,000; razón guardada = 0,4377 |
| Volumen útil | 13.311.224.900,000 |
| Percentil de |cambio real| en train | 87,2 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 33,670 vs. real -37,006 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho 26,460 vs. real -37,006 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-09-28: 744,923 COP/kWh
- 2026-09-29: 716,628 COP/kWh
- 2026-09-30: 768,885 COP/kWh
- 2026-10-01: 771,221 COP/kWh
- 2026-10-02: 807,450 COP/kWh
- 2026-10-03: 659,267 COP/kWh
- 2026-10-04: 652,798 COP/kWh
- 2026-10-05: 615,792 COP/kWh

## Caso 12: 2025-02-09

| Campo | Valor |
|---|---|
| Fecha t | 2025-02-08 |
| Fecha objetivo | 2025-02-09 |
| Selección | `5_mayores_empeoramientos_vs_B1` |
| Régimen hidrológico | alto |
| Tipo de día | no_laboral |
| y_real | 627,928 COP/kWh |
| Persistencia | 492,626 COP/kWh |
| Predicción HGB-S1 | 459,315 COP/kWh |
| Predicción RF-S1 | 475,764 COP/kWh |
| Error HGB-S1 (predicción − real) | -168,613 COP/kWh |
| Error RF-S1 (predicción − real) | -152,164 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,2462 |
| ρ RF-S1 / persistencia del caso | 1,1246 |
| Precio de hoy (`price_t`) | 492,626 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -142,396 COP/kWh |
| Aportes / media histórica | 132.728.800,000 / 127.970.000,000; razón guardada = 1,0372 |
| Volumen útil | 9.852.711.700,000 |
| Percentil de |cambio real| en train | 99,2 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -33,311 vs. real 135,302 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho -16,862 vs. real 135,302 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-02-02: 499,375 COP/kWh
- 2025-02-03: 655,340 COP/kWh
- 2025-02-04: 678,607 COP/kWh
- 2025-02-05: 710,990 COP/kWh
- 2025-02-06: 740,333 COP/kWh
- 2025-02-07: 648,831 COP/kWh
- 2025-02-08: 492,626 COP/kWh
- 2025-02-09: 627,928 COP/kWh

## Caso 13: 2026-08-23

| Campo | Valor |
|---|---|
| Fecha t | 2026-08-22 |
| Fecha objetivo | 2026-08-23 |
| Selección | `5_mayores_empeoramientos_vs_B1` |
| Régimen hidrológico | medio |
| Tipo de día | no_laboral |
| y_real | 768,629 COP/kWh |
| Persistencia | 747,956 COP/kWh |
| Predicción HGB-S1 | 721,075 COP/kWh |
| Predicción RF-S1 | 702,129 COP/kWh |
| Error HGB-S1 (predicción − real) | -47,554 COP/kWh |
| Error RF-S1 (predicción − real) | -66,500 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 2,3002 |
| ρ RF-S1 / persistencia del caso | 3,2167 |
| Precio de hoy (`price_t`) | 747,956 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -272,213 COP/kWh |
| Aportes / media histórica | 226.323.971,290 / 219.470.000,000; razón guardada = 1,0312 |
| Volumen útil | 13.836.706.300,000 |
| Percentil de |cambio real| en train | 72,3 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -26,880 vs. real 20,673 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho -45,827 vs. real 20,673 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-08-16: 1.006,352 COP/kWh
- 2026-08-17: 1.008,455 COP/kWh
- 2026-08-18: 884,266 COP/kWh
- 2026-08-19: 776,107 COP/kWh
- 2026-08-20: 815,786 COP/kWh
- 2026-08-21: 796,127 COP/kWh
- 2026-08-22: 747,956 COP/kWh
- 2026-08-23: 768,629 COP/kWh

## Caso 14: 2026-09-07

| Campo | Valor |
|---|---|
| Fecha t | 2026-09-06 |
| Fecha objetivo | 2026-09-07 |
| Selección | `5_mayores_empeoramientos_vs_B1` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 700,582 COP/kWh |
| Persistencia | 749,009 COP/kWh |
| Predicción HGB-S1 | 774,198 COP/kWh |
| Predicción RF-S1 | 823,358 COP/kWh |
| Error HGB-S1 (predicción − real) | 73,617 COP/kWh |
| Error RF-S1 (predicción − real) | 122,776 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,5201 |
| ρ RF-S1 / persistencia del caso | 2,5353 |
| Precio de hoy (`price_t`) | 749,009 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -170,311 COP/kWh |
| Aportes / media histórica | 136.123.622,950 / 208.690.000,000; razón guardada = 0,6523 |
| Volumen útil | 13.914.152.200,000 |
| Percentil de |cambio real| en train | 91,8 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 25,189 vs. real -48,427 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho 74,349 vs. real -48,427 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-08-31: 990,670 COP/kWh
- 2026-09-01: 1.005,970 COP/kWh
- 2026-09-02: 1.009,085 COP/kWh
- 2026-09-03: 953,714 COP/kWh
- 2026-09-04: 937,298 COP/kWh
- 2026-09-05: 857,351 COP/kWh
- 2026-09-06: 749,009 COP/kWh
- 2026-09-07: 700,582 COP/kWh

## Caso 15: 2026-07-19

| Campo | Valor |
|---|---|
| Fecha t | 2026-07-18 |
| Fecha objetivo | 2026-07-19 |
| Selección | `5_mayores_empeoramientos_vs_B1` |
| Régimen hidrológico | bajo |
| Tipo de día | no_laboral |
| y_real | 823,223 COP/kWh |
| Persistencia | 789,598 COP/kWh |
| Predicción HGB-S1 | 764,420 COP/kWh |
| Predicción RF-S1 | 757,046 COP/kWh |
| Error HGB-S1 (predicción − real) | -58,802 COP/kWh |
| Error RF-S1 (predicción − real) | -66,177 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 1,7488 |
| ρ RF-S1 / persistencia del caso | 1,9681 |
| Precio de hoy (`price_t`) | 789,598 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 30,228 COP/kWh |
| Aportes / media histórica | 172.915.407,060 / 252.560.000,000; razón guardada = 0,6847 |
| Volumen útil | 13.730.490.600,000 |
| Percentil de |cambio real| en train | 85,2 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -25,177 vs. real 33,625 COP/kWh; signo coincide: no |
| Cambio predicho RF-S1 vs. real | predicho -32,552 vs. real 33,625 COP/kWh; signo coincide: no |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-07-12: 788,733 COP/kWh
- 2026-07-13: 807,568 COP/kWh
- 2026-07-14: 862,248 COP/kWh
- 2026-07-15: 860,840 COP/kWh
- 2026-07-16: 822,248 COP/kWh
- 2026-07-17: 864,115 COP/kWh
- 2026-07-18: 789,598 COP/kWh
- 2026-07-19: 823,223 COP/kWh

## Caso 16: 2026-06-16

| Campo | Valor |
|---|---|
| Fecha t | 2026-06-15 |
| Fecha objetivo | 2026-06-16 |
| Selección | `5_mejoras_aleatorias_semilla_42` |
| Régimen hidrológico | bajo |
| Tipo de día | habil |
| y_real | 525,022 COP/kWh |
| Persistencia | 368,144 COP/kWh |
| Predicción HGB-S1 | 392,930 COP/kWh |
| Predicción RF-S1 | 380,340 COP/kWh |
| Error HGB-S1 (predicción − real) | -132,093 COP/kWh |
| Error RF-S1 (predicción − real) | -144,682 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8420 |
| ρ RF-S1 / persistencia del caso | 0,9223 |
| Precio de hoy (`price_t`) | 368,144 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -73,071 COP/kWh |
| Aportes / media histórica | 185.297.142,140 / 280.280.000,000; razón guardada = 0,6611 |
| Volumen útil | 12.434.360.000,000 |
| Percentil de |cambio real| en train | 99,4 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 24,786 vs. real 156,879 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 12,196 vs. real 156,879 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-06-09: 404,298 COP/kWh
- 2026-06-10: 416,621 COP/kWh
- 2026-06-11: 436,711 COP/kWh
- 2026-06-12: 445,278 COP/kWh
- 2026-06-13: 572,230 COP/kWh
- 2026-06-14: 409,495 COP/kWh
- 2026-06-15: 368,144 COP/kWh
- 2026-06-16: 525,022 COP/kWh

## Caso 17: 2025-11-18

| Campo | Valor |
|---|---|
| Fecha t | 2025-11-17 |
| Fecha objetivo | 2025-11-18 |
| Selección | `5_mejoras_aleatorias_semilla_42` |
| Régimen hidrológico | alto |
| Tipo de día | habil |
| y_real | 245,983 COP/kWh |
| Persistencia | 194,026 COP/kWh |
| Predicción HGB-S1 | 201,590 COP/kWh |
| Predicción RF-S1 | 204,445 COP/kWh |
| Error HGB-S1 (predicción − real) | -44,393 COP/kWh |
| Error RF-S1 (predicción − real) | -41,538 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8544 |
| ρ RF-S1 / persistencia del caso | 0,7995 |
| Precio de hoy (`price_t`) | 194,026 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -49,797 COP/kWh |
| Aportes / media histórica | 402.053.071,720 / 270.490.000,000; razón guardada = 1,4864 |
| Volumen útil | 14.672.449.800,000 |
| Percentil de |cambio real| en train | 93,0 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 7,564 vs. real 51,957 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 10,418 vs. real 51,957 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-11-11: 294,812 COP/kWh
- 2025-11-12: 310,749 COP/kWh
- 2025-11-13: 306,473 COP/kWh
- 2025-11-14: 299,275 COP/kWh
- 2025-11-15: 246,451 COP/kWh
- 2025-11-16: 182,229 COP/kWh
- 2025-11-17: 194,026 COP/kWh
- 2025-11-18: 245,983 COP/kWh

## Caso 18: 2026-04-08

| Campo | Valor |
|---|---|
| Fecha t | 2026-04-07 |
| Fecha objetivo | 2026-04-08 |
| Selección | `5_mejoras_aleatorias_semilla_42` |
| Régimen hidrológico | medio |
| Tipo de día | habil |
| y_real | 281,960 COP/kWh |
| Persistencia | 266,196 COP/kWh |
| Predicción HGB-S1 | 271,743 COP/kWh |
| Predicción RF-S1 | 272,087 COP/kWh |
| Error HGB-S1 (predicción − real) | -10,217 COP/kWh |
| Error RF-S1 (predicción − real) | -9,873 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,6481 |
| ρ RF-S1 / persistencia del caso | 0,6263 |
| Precio de hoy (`price_t`) | 266,196 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 55,671 COP/kWh |
| Aportes / media histórica | 174.255.727,740 / 220.850.000,000; razón guardada = 0,7890 |
| Volumen útil | 10.589.145.300,000 |
| Percentil de |cambio real| en train | 64,3 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 5,547 vs. real 15,763 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 5,891 vs. real 15,763 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2026-04-01: 169,327 COP/kWh
- 2026-04-02: 152,028 COP/kWh
- 2026-04-03: 142,897 COP/kWh
- 2026-04-04: 148,301 COP/kWh
- 2026-04-05: 131,582 COP/kWh
- 2026-04-06: 222,495 COP/kWh
- 2026-04-07: 266,196 COP/kWh
- 2026-04-08: 281,960 COP/kWh

## Caso 19: 2025-03-03

| Campo | Valor |
|---|---|
| Fecha t | 2025-03-02 |
| Fecha objetivo | 2025-03-03 |
| Selección | `5_mejoras_aleatorias_semilla_42` |
| Régimen hidrológico | alto |
| Tipo de día | habil |
| y_real | 220,385 COP/kWh |
| Persistencia | 153,137 COP/kWh |
| Predicción HGB-S1 | 175,367 COP/kWh |
| Predicción RF-S1 | 182,517 COP/kWh |
| Error HGB-S1 (predicción − real) | -45,017 COP/kWh |
| Error RF-S1 (predicción − real) | -37,868 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,6694 |
| ρ RF-S1 / persistencia del caso | 0,5631 |
| Precio de hoy (`price_t`) | 153,137 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | -41,877 COP/kWh |
| Aportes / media histórica | 166.990.700,000 / 152.920.000,000; razón guardada = 1,0920 |
| Volumen útil | 9.327.512.300,000 |
| Percentil de |cambio real| en train | 95,9 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho 22,230 vs. real 67,248 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho 29,380 vs. real 67,248 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-02-24: 274,313 COP/kWh
- 2025-02-25: 317,221 COP/kWh
- 2025-02-26: 273,303 COP/kWh
- 2025-02-27: 245,442 COP/kWh
- 2025-02-28: 243,415 COP/kWh
- 2025-03-01: 170,090 COP/kWh
- 2025-03-02: 153,137 COP/kWh
- 2025-03-03: 220,385 COP/kWh

## Caso 20: 2025-11-16

| Campo | Valor |
|---|---|
| Fecha t | 2025-11-15 |
| Fecha objetivo | 2025-11-16 |
| Selección | `5_mejoras_aleatorias_semilla_42` |
| Régimen hidrológico | medio |
| Tipo de día | no_laboral |
| y_real | 182,229 COP/kWh |
| Persistencia | 246,451 COP/kWh |
| Predicción HGB-S1 | 237,708 COP/kWh |
| Predicción RF-S1 | 240,170 COP/kWh |
| Error HGB-S1 (predicción − real) | 55,480 COP/kWh |
| Error RF-S1 (predicción − real) | 57,941 COP/kWh |
| ρ HGB-S1 / persistencia del caso | 0,8639 |
| ρ RF-S1 / persistencia del caso | 0,9022 |
| Precio de hoy (`price_t`) | 246,451 COP/kWh |
| Cambio del precio en 7 días (t − t−7) | 88,124 COP/kWh |
| Aportes / media histórica | 255.970.906,210 / 270.490.000,000; razón guardada = 0,9463 |
| Volumen útil | 14.336.309.700,000 |
| Percentil de |cambio real| en train | 95,6 |
| y_real fuera del rango de train | no |
| y_real idéntico a un precio en ±3 días | no |
| Cambio predicho HGB-S1 vs. real | predicho -8,743 vs. real -64,222 COP/kWh; signo coincide: sí |
| Cambio predicho RF-S1 vs. real | predicho -6,281 vs. real -64,222 COP/kWh; signo coincide: sí |

**Secuencia de precios desde t−6 hasta t+1:**

- 2025-11-09: 147,009 COP/kWh
- 2025-11-10: 243,823 COP/kWh
- 2025-11-11: 294,812 COP/kWh
- 2025-11-12: 310,749 COP/kWh
- 2025-11-13: 306,473 COP/kWh
- 2025-11-14: 299,275 COP/kWh
- 2025-11-15: 246,451 COP/kWh
- 2025-11-16: 182,229 COP/kWh
