# Análisis exploratorio post hoc

Umbral de dirección τ (mediana de |cambio diario| en TRAIN): 9.995745 COP/kWh.

## Transiciones

| Transición | n | Fracción | Fiabilidad | MAE B1 | MAE HGB-S1 | MAE RF-S1 | ρ HGB-S1 (IC 95 %) | ρ RF-S1 (IC 95 %) | Mediana |predicho|/|real| HGB-S1 | Signo correcto HGB-S1 | Mediana |predicho|/|real| RF-S1 | Signo correcto RF-S1 |
|---|---:|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| lab→lab | 350 | 51,62% | Adecuada | 35,9203 | 35,8619 | 35,8402 | 0,9984 [0,9808, 1,0215] | 0,9978 [0,9829, 1,0182] | 0,1782 | 0,5538 | 0,1764 | 0,5538 |
| lab→no lab | 102 | 15,04% | Adecuada | 44,1030 | 40,2746 | 40,3641 | 0,9132 [0,8729, 0,9514] | 0,9152 [0,8711, 0,9673] | 0,1559 | 0,7432 | 0,1435 | 0,8649 |
| no lab→lab | 102 | 15,04% | Adecuada | 59,0281 | 48,2872 | 48,7116 | 0,8180 [0,7099, 0,8778] | 0,8252 [0,7420, 0,8871] | 0,3019 | 0,8193 | 0,3812 | 0,8554 |
| no lab→no lab | 124 | 18,29% | Adecuada | 36,3517 | 34,6792 | 34,9481 | 0,9540 [0,9218, 1,0118] | 0,9614 [0,9304, 1,0407] | 0,2501 | 0,6988 | 0,2787 | 0,7229 |

## Cambios extremos

Umbral: percentil 95 de |cambio| en train = 60.754578 COP/kWh.
Días incluidos: 151 (22.27%).

| Modelo | Mediana de cambio predicho/cambio real | Fracción con signo correcto |
|---|---:|---:|
| HGB-S1 | 0,0930 | 0,7616 |
| RF-S1 | 0,0820 | 0,8344 |

## Dirección: matrices de confusión

La matriz muestra reales en filas y predicciones en columnas.

### B1

| Clase real | Baja | Estable | Sube |
|---|---:|---:|---:|
| Baja | 0 | 252 | 0 |
| Estable | 0 | 178 | 0 |
| Sube | 0 | 248 | 0 |

| Métrica | Valor |
|---|---:|
| Exactitud | 0,2625 |
| Exactitud balanceada | 0,3333 |
| F1 macro | 0,1386 |

| Clase | Precisión | Exhaustividad | F1 |
|---|---:|---:|---:|
| Baja | 0,0000 | 0,0000 | 0,0000 |
| Estable | 0,2625 | 1,0000 | 0,4159 |
| Sube | 0,0000 | 0,0000 | 0,0000 |

### HGB-S1

| Clase real | Baja | Estable | Sube |
|---|---:|---:|---:|
| Baja | 46 | 169 | 37 |
| Estable | 5 | 148 | 25 |
| Sube | 15 | 134 | 99 |

| Métrica | Valor |
|---|---:|
| Exactitud | 0,4322 |
| Exactitud balanceada | 0,4711 |
| F1 macro | 0,4147 |

| Clase | Precisión | Exhaustividad | F1 |
|---|---:|---:|---:|
| Baja | 0,6970 | 0,1825 | 0,2893 |
| Estable | 0,3282 | 0,8315 | 0,4706 |
| Sube | 0,6149 | 0,3992 | 0,4841 |

### RF-S1

| Clase real | Baja | Estable | Sube |
|---|---:|---:|---:|
| Baja | 41 | 191 | 20 |
| Estable | 3 | 152 | 23 |
| Sube | 15 | 134 | 99 |

| Métrica | Valor |
|---|---:|
| Exactitud | 0,4307 |
| Exactitud balanceada | 0,4719 |
| F1 macro | 0,4118 |

| Clase | Precisión | Exhaustividad | F1 |
|---|---:|---:|---:|
| Baja | 0,6949 | 0,1627 | 0,2637 |
| Estable | 0,3187 | 0,8539 | 0,4641 |
| Sube | 0,6972 | 0,3992 | 0,5077 |
