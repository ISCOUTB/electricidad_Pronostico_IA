# Comparacion de modelos - 2026-11-26

Fuentes: `experiments/compare_models_2026-11-26.json` y `experiments/frozen_candidates.json`.

## 1. Metricas de validacion por algoritmo y conjunto

Las medias y desviaciones se leen de los resumenes de las cinco semillas. El conteo rolling corresponde al fold reportado con hiperparametros de semilla 42, no es una media entre semillas.

| Algoritmo | Set | MAE | Mediana AE | rho global | rho 2023 | rho 2024 | rho anual medio | Fraccion top-30 | MAE sin top-30 | Pliegues rolling rho<1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF | S0 | 69.187 +/- 2.328 | 39.113 +/- 1.686 | 1.0440 +/- 0.0351 | 1.0547 +/- 0.0431 | 1.0380 +/- 0.0340 | 1.0463 +/- 0.0363 | 29.8% +/- 0.8% | 50.657 +/- 2.272 | 3 |
| RF | S1 | 66.440 +/- 0.955 | 37.894 +/- 1.047 | 1.0025 +/- 0.0144 | 1.0029 +/- 0.0143 | 1.0023 +/- 0.0262 | 1.0026 +/- 0.0106 | 30.8% +/- 0.5% | 47.941 +/- 0.992 | 4 |
| RF | S2 | 65.711 +/- 0.510 | 36.511 +/- 0.659 | 0.9915 +/- 0.0077 | 1.0042 +/- 0.0172 | 0.9844 +/- 0.0196 | 0.9943 +/- 0.0046 | 31.1% +/- 0.1% | 47.221 +/- 0.384 | 4 |
| HGB | S0 | 65.320 +/- 0.193 | 34.946 +/- 0.840 | 0.9856 +/- 0.0029 | 0.9933 +/- 0.0028 | 0.9813 +/- 0.0037 | 0.9873 +/- 0.0027 | 31.5% +/- 0.1% | 46.690 +/- 0.171 | 4 |
| HGB | S1 | 64.405 +/- 0.222 | 34.661 +/- 0.544 | 0.9718 +/- 0.0033 | 0.9560 +/- 0.0068 | 0.9806 +/- 0.0022 | 0.9683 +/- 0.0040 | 31.9% +/- 0.1% | 45.768 +/- 0.205 | 4 |
| HGB | S2 | 64.207 +/- 0.087 | 34.908 +/- 0.181 | 0.9688 +/- 0.0013 | 0.9526 +/- 0.0014 | 0.9779 +/- 0.0020 | 0.9652 +/- 0.0011 | 32.0% +/- 0.0% | 45.554 +/- 0.078 | 4 |

## 2. Aplicacion de la regla de seleccion

Se usa rho anual medio guardado (2023 y 2024 con igual peso, promedio de semillas). Entre conjuntos a menos de 0,02 del minimo, se elige el de menos variables; la tolerancia es estricta.

### RF

| Set | rho anual medio (media +/- desv.) | Diferencia vs. mejor | Variables | A menos de 0,02 | Congelado |
|---|---:|---:|---:|---|---|
| S0 | 1.0463 +/- 0.0363 | 0.0520 | 16 | No | No |
| S1 | 1.0026 +/- 0.0106 | 0.0083 | 23 | Si | Si |
| S2 | 0.9943 +/- 0.0046 | 0.0000 | 53 | Si | No |

Diferencias entre pares: |rho(S0) - rho(S1)| = 0.0437; |rho(S0) - rho(S2)| = 0.0520; |rho(S1) - rho(S2)| = 0.0083.
Regla: gana S1; el candidato congelado es S1 y coincide con la aplicacion a los puntajes guardados.
S0 dentro de 0,02 del mejor: No. Conjuntos dentro de tolerancia: S1, S2.

### HGB

| Set | rho anual medio (media +/- desv.) | Diferencia vs. mejor | Variables | A menos de 0,02 | Congelado |
|---|---:|---:|---:|---|---|
| S0 | 0.9873 +/- 0.0027 | 0.0221 | 16 | No | No |
| S1 | 0.9683 +/- 0.0040 | 0.0031 | 23 | Si | Si |
| S2 | 0.9652 +/- 0.0011 | 0.0000 | 53 | Si | No |

Diferencias entre pares: |rho(S0) - rho(S1)| = 0.0190; |rho(S0) - rho(S2)| = 0.0221; |rho(S1) - rho(S2)| = 0.0031.
Regla: gana S1; el candidato congelado es S1 y coincide con la aplicacion a los puntajes guardados.
S0 dentro de 0,02 del mejor: No. Conjuntos dentro de tolerancia: S1, S2.

## 3. Rolling-origin de los candidatos congelados

Los rangos y rho se leen de rolling_origin en el JSON. La clasificacion usa el period_group guardado: mayoritariamente en validacion o mayoritariamente dentro de train.

### RF - S1

**Ventanas mayoritariamente dentro de train**

| Pliegue | Entrenamiento | Ventana de prueba | Fraccion dentro de val | rho |
|---:|---|---|---:|---:|
| 1 | 2015-01-31 a 2016-09-29 | 2016-09-30 a 2018-05-25 | 0.0% | 1.1601 |
| 2 | 2015-01-31 a 2018-05-25 | 2018-05-26 a 2020-01-18 | 0.0% | 0.9574 |
| 3 | 2015-01-31 a 2020-01-18 | 2020-01-19 a 2021-09-12 | 0.0% | 0.9547 |
| 4 | 2015-01-31 a 2021-09-12 | 2021-09-13 a 2023-05-08 | 21.2% | 0.9508 |
| - | Resumen: 4 pliegues | - | - | rho medio 1.0058 |

**Ventanas mayoritariamente en val**

| Pliegue | Entrenamiento | Ventana de prueba | Fraccion dentro de val | rho |
|---:|---|---|---:|---:|
| 5 | 2015-01-31 a 2023-05-08 | 2023-05-09 a 2024-12-31 | 100.0% | 0.9938 |
| - | Resumen: 1 pliegues | - | - | rho medio 0.9938 |

### HGB - S1

**Ventanas mayoritariamente dentro de train**

| Pliegue | Entrenamiento | Ventana de prueba | Fraccion dentro de val | rho |
|---:|---|---|---:|---:|
| 1 | 2015-01-31 a 2016-09-29 | 2016-09-30 a 2018-05-25 | 0.0% | 1.1024 |
| 2 | 2015-01-31 a 2018-05-25 | 2018-05-26 a 2020-01-18 | 0.0% | 0.9551 |
| 3 | 2015-01-31 a 2020-01-18 | 2020-01-19 a 2021-09-12 | 0.0% | 0.9592 |
| 4 | 2015-01-31 a 2021-09-12 | 2021-09-13 a 2023-05-08 | 21.2% | 0.9613 |
| - | Resumen: 4 pliegues | - | - | rho medio 0.9945 |

**Ventanas mayoritariamente en val**

| Pliegue | Entrenamiento | Ventana de prueba | Fraccion dentro de val | rho |
|---:|---|---|---:|---:|
| 5 | 2015-01-31 a 2023-05-08 | 2023-05-09 a 2024-12-31 | 100.0% | 0.9735 |
| - | Resumen: 1 pliegues | - | - | rho medio 0.9735 |

## 4. rho por subgrupo en val

Valores informativos guardados para cada candidato congelado.

### RF - S1

**Regimen hidrico**

| Grupo | rho |
|---|---:|
| alto | 0.9217 |
| bajo | 1.0190 |
| medio | 0.9799 |

**Tipo de dia**

| Grupo | rho |
|---|---:|
| habil | 1.0085 |
| no_laboral | 0.9546 |

### HGB - S1

**Regimen hidrico**

| Grupo | rho |
|---|---:|
| alto | 0.9198 |
| bajo | 0.9867 |
| medio | 0.9790 |

**Tipo de dia**

| Grupo | rho |
|---|---:|
| habil | 0.9793 |
| no_laboral | 0.9620 |

## 5. Ejecuciones con rho global < 1

| Algoritmo | Set | Ejecuciones rho < 1 | Total guardado |
|---|---|---:|---:|
| RF | S0 | 0 | 5 |
| RF | S1 | 3 | 5 |
| RF | S2 | 4 | 5 |
| HGB | S0 | 5 | 5 |
| HGB | S1 | 5 | 5 |
| HGB | S2 | 5 | 5 |

## Datos no guardados

Ninguno de los solicitados.
