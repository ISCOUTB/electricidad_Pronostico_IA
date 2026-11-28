# Análisis de errores — energy_prediccion

> **Estado:** borrador completo de los 20 casos, redactado con apoyo de IA a partir de `error_evidence_2026-11-27.md` y `error_cases_2026-11-27_v2.csv`. **Ustedes deben leerlo caso por caso contra las tarjetas, corregir lo que no coincida y reescribir con sus palabras lo que vayan a defender.** Distinguimos siempre entre **evidencia** (sale de los archivos) e **hipótesis** (conjetura sin comprobar a nivel de toda la prueba).

## 1. Método

- **Casos (20), elegidos por una regla fijada antes de verlos:** 10 de mayor error absoluto de HGB-S1, 5 de mayor empeoramiento frente a la persistencia y 5 al azar (semilla 42) entre los días con mejora.
- **Por caso:** cifras de la tarjeta; cambio real frente a cambio predicho (predicción − precio de hoy); percentil del |cambio real| en train; si el precio real queda fuera del rango de train o repite exactamente un precio de ±3 días; secuencia de precios t−6…t+1; y el calendario de t y t+1 (verificado con la librería `holidays` de Colombia, la misma del proyecto).
- **Notación:** errores = predicción − real, en COP/kWh. ρ del caso = |error HGB| / |error persistencia|. «Signo ✓/✗» = si el cambio predicho tiene el mismo signo que el real.
- **Tipos** (taxonomía del archivo de instrucciones): valor extremo / evento raro · cambio de distribución · calidad del dato · variable faltante · límite del modelo · sesgo temporal · ruido de etiqueta · desbalance.

## 2. Hallazgos que descartan causas

- **Calidad del dato: 0/20.** Ningún precio real repite exactamente un precio de los ±3 días vecinos.
- **Extrapolación fuera de rango: 0/20.** Todos los precios reales están dentro de [61,2; 1.942,7] observado en train.
- **Los 10 mayores errores son saltos extremos:** |cambio real| entre 162 y 254 COP/kWh, en el **0,6 % superior** de los cambios diarios de train (percentil ≥ 99,4).

## 3. Casos

### A. Los 10 mayores errores de HGB-S1

**Caso 1 — 2025-01-02 (jueves).** Real 469,7 · persistencia 223,3 · HGB 204,3 · error −265,4 · ρ 1,08. Cambio real **+246,4** (pct 99,7) vs. predicho −19,0 (signo ✗). Régimen alto (aportes/media 1,38). Secuencia: 399 → 168 → 223 → 470.
*Qué pasó:* t = 1-ene (**Año Nuevo, festivo**): el precio estaba en mínimos (168–223) y rebotó al reanudarse el día hábil. *Tipo:* **variable faltante** (sec. valor extremo). *Hipótesis:* el modelo sabe que el objetivo es día hábil, pero no recibe «hoy fue festivo» como variable (podría inferirlo de la demanda de t; no comprobado). *Comprobación:* festivo de t confirmado con la librería; los casos 8 y 9 repiten el rebote tras día no laboral. *Mitigación:* variables «t es no laboral» y «días desde el último festivo».

**Caso 2 — 2026-07-30 (jueves).** Real 977,4 · persistencia 723,5 · HGB 732,1 · error −245,3 · ρ 0,97. Cambio real **+253,9** (pct 99,8) vs. predicho +8,5 (signo ✓). Régimen bajo (0,58). Secuencia: 950 → 569 → 724 → 977.
*Tipo:* **valor extremo** (sec. variable faltante). *Qué pasó:* salto de +254 en día hábil, sin festivo ni fin de semana. *Hipótesis:* la hidrología baja anunciaba precios altos, pero no este día; probable influencia de ofertas o disponibilidad térmica que no están en el dataset (conjetura). *Comprobación:* ningún efecto de calendario; el precio ya oscilaba ±150 en la semana. *Mitigación:* información de ofertas/despacho si está disponible antes del cierre de t.

**Caso 3 — 2025-02-12 (miércoles).** Real 620,9 · persistencia 427,9 · HGB 410,7 · error −210,2 · ρ 1,09. Cambio real **+193,0** (pct 99,6) vs. predicho −17,2 (signo ✗). Régimen alto (1,06). Secuencia: 711 → 740 → 649 → 493 → 628 → 601 → 428 → 621.
*Tipo:* **valor extremo** (sec. límite del modelo). *Qué pasó:* rebote de +193 tras una semana de caída (−251). *Hipótesis:* el modelo extrapoló la caída reciente y no anticipó la reversión. *Comprobación:* la semana previa oscila con saltos de ±100–150; en 6 de los 10 mayores errores el cambio real tiene signo contrario al de los 7 días previos (reversiones). *Mitigación:* variables de volatilidad reciente por rezago y modelos que den la probabilidad de reversión.

**Caso 4 — 2025-01-05 (domingo).** Real 181,6 · persistencia 417,2 · HGB 388,5 · error +206,9 · ρ 0,88. Cambio real **−235,6** (pct 99,7) vs. predicho −28,7 (signo ✓). Régimen alto (1,66). Secuencia: … 510 → 417 → 182.
*Tipo:* **límite del modelo** (sec. valor extremo). *Qué pasó:* caída del domingo (sábado → domingo). *Hipótesis:* el modelo acierta la dirección del efecto de fin de semana pero con ≈12 % de la magnitud; con pérdida absoluta predice la mediana condicional, que es pequeña (conjetura). *Comprobación:* el caso 5 repite la proporción (−27,4 vs. −230,0, ≈12 %).

**Caso 5 — 2026-10-11 (domingo).** Real 543,1 · persistencia 773,1 · HGB 745,7 · error +202,7 · ρ 0,88. Cambio real **−230,0** (pct 99,7) vs. predicho −27,4 (signo ✓). Régimen bajo (0,70). Secuencia: 653 → 769 → 871 → 773 → 543.
*Tipo:* **límite del modelo** (sec. valor extremo). Mismo patrón que el caso 4 (caída del domingo subestimada, ≈12 %).

**Caso 6 — 2026-05-12 (martes).** Real 611,3 · persistencia 394,1 · HGB 413,3 · error −198,0 · ρ 0,91. Cambio real **+217,2** (pct 99,7) vs. predicho +19,2 (signo ✓). Régimen bajo (0,61). Secuencia: 339 → 326 → 319 → 345 → 215 → 245 → 394 → 611.
*Tipo:* **valor extremo** (sec. variable faltante). *Qué pasó:* subida de dos días seguidos (+149 y +217) en días laborales tras precios bajos y estables. *Hipótesis:* ninguna variable disponible anuncia ese salto; posible efecto de ofertas o disponibilidad (conjetura). *Mitigación:* como el caso 2.

**Caso 7 — 2025-09-27 (sábado).** Real 302,4 · persistencia 486,3 · HGB 498,0 · error +195,6 · ρ 1,06. Cambio real **−183,9** (pct 99,6) vs. predicho +11,8 (signo ✗). Régimen bajo (0,71). Secuencia: 257 → 370 → 359 → 433 → 512 → 486 → 302.
*Tipo:* **límite del modelo** (sec. valor extremo). *Qué pasó:* caída del sábado (viernes → sábado) no anticipada: el modelo predijo una subida leve. *Hipótesis:* la tendencia alcista de la semana (+175 en 7 días) pesó más que el efecto de sábado (conjetura; el caso 5 tenía también tendencia alcista y sí predijo la caída, así que no es concluyente).

**Caso 8 — 2026-08-03 (lunes).** Real 1.001,7 · persistencia 789,3 · HGB 815,0 · error −186,7 · ρ 0,88. Cambio real **+212,4** (pct 99,7) vs. predicho +25,7 (signo ✓). Régimen bajo (0,58). Secuencia: 977 → 978 → 965 → 789 → 1.002.
*Tipo:* **límite del modelo** (sec. valor extremo). *Qué pasó:* rebote del lunes tras la caída del domingo (−176 y luego +212). Dirección correcta, ≈12 % de la magnitud.

**Caso 9 — 2026-06-22 (lunes).** Real 654,6 · persistencia 430,4 · HGB 470,0 · error −184,6 · ρ 0,82. Cambio real **+224,1** (pct 99,7) vs. predicho +39,6 (signo ✓). Régimen bajo (0,71).
*Tipo:* **límite del modelo** (sec. valor extremo). Mismo patrón (domingo → lunes); es el caso donde el modelo capturó más magnitud (≈18 %).

**Caso 10 — 2025-12-24 (miércoles).** Real 273,4 · persistencia 435,8 · HGB 450,1 · error +176,7 · ρ 1,09. Cambio real **−162,4** (pct 99,4) vs. predicho +14,3 (signo ✗). Régimen bajo (0,73). Secuencia: 439 → 436 → 273.
*Tipo:* **variable faltante** (sec. valor extremo). *Qué pasó:* caída de la víspera de Navidad (día hábil; el 25-dic es festivo). *Hipótesis:* efecto «víspera de festivo» que el calendario del dataset no refleja (solo marca t+1 como hábil). *Comprobación:* un solo caso; no se ha medido en otras vísperas. *Mitigación:* variable «víspera de festivo / puente».

### B. Los 5 mayores empeoramientos frente a la persistencia

**Caso 11 — 2026-10-05 (lunes).** Real 615,8 · persistencia 652,8 · HGB 686,5 · error +70,7 · ρ **1,91**. Cambio real −37,0 (pct 87,2) vs. predicho +33,7 (signo ✗). Régimen bajo, el más seco de los 20 (0,44).
*Tipo:* **límite del modelo**. *Qué pasó:* el modelo aplicó un rebote de lunes (+34) que no ocurrió; el domingo no había caído (sábado 659 → domingo 653). *Hipótesis:* el efecto de calendario se aplica sin condicionar bien a si el domingo realmente tuvo caída (conjetura).

**Caso 12 — 2025-02-09 (domingo).** Real 627,9 · persistencia 492,6 · HGB 459,3 · error −168,6 · ρ 1,25. Cambio real +135,3 (pct 99,2) vs. predicho −33,3 (signo ✗). Régimen alto (1,04). Secuencia: 649 → 493 → 628.
*Tipo:* **límite del modelo** (sec. valor extremo). *Qué pasó:* el sábado cayó y el domingo subió; el modelo predijo la caída típica del fin de semana.

**Caso 13 — 2026-08-23 (domingo).** Real 768,6 · persistencia 748,0 · HGB 721,1 · error −47,6 · ρ **2,30**. Cambio real +20,7 (pct 72,3) vs. predicho −26,9 (signo ✗). Régimen medio. Secuencia: 1.006 → 884 → 776 → 748 → 769.
*Tipo:* **límite del modelo**. El precio venía en baja (−272 en 7 días) y se estabilizó; el modelo aplicó el efecto de domingo.

**Caso 14 — 2026-09-07 (lunes).** Real 700,6 · persistencia 749,0 · HGB 774,2 · error +73,6 · ρ 1,52. Cambio real −48,4 (pct 91,8) vs. predicho +25,2 (signo ✗). Régimen bajo (0,65). Secuencia: 991 → 1.006 → 1.009 → 954 → 937 → 857 → 749 → 701.
*Tipo:* **límite del modelo**. Caída sostenida (de 991 a 749 en la semana previa); el modelo predijo el rebote típico del lunes y el precio siguió bajando.

**Caso 15 — 2026-07-19 (domingo).** Real 823,2 · persistencia 789,6 · HGB 764,4 · error −58,8 · ρ 1,75. Cambio real +33,6 (pct 85,2) vs. predicho −25,2 (signo ✗). Régimen bajo (0,69).
*Tipo:* **límite del modelo**. Predijo caída de domingo; el precio subió levemente.

**Patrón de B (evidencia):** en los **5 de 5** casos, t es sábado o domingo y el modelo predijo ±25–34 COP/kWh en la dirección del patrón típico de fin de semana o lunes, que **no** se materializó (3 domingos con caída predicha y alza real; 2 lunes con rebote predicho y baja real).

### C. 5 días con mejora (elegidos al azar)

**Caso 16 — 2026-06-16 (martes).** Real 525,0 · persistencia 368,1 · HGB 392,9 · error −132,1 · ρ 0,84. Cambio real +156,9 (pct 99,4) vs. predicho +24,8 (signo ✓). t = 15-jun, festivo (Sagrado Corazón, observado). Régimen bajo.
*Tipo:* **límite del modelo** (acierto parcial). Rebote tras festivo: dirección correcta, ≈16 % de la magnitud.

**Caso 17 — 2025-11-18 (martes).** Real 246,0 · persistencia 194,0 · HGB 201,6 · error −44,4 · ρ 0,85. Cambio real +52,0 (pct 93,0) vs. predicho +7,6 (signo ✓). t = 17-nov, festivo (observado). Régimen alto.
*Tipo:* **límite del modelo** (acierto parcial). Rebote tras festivo (≈15 %).

**Caso 18 — 2026-04-08 (miércoles).** Real 282,0 · persistencia 266,2 · HGB 271,7 · error −10,2 · ρ 0,65. Cambio real +15,8 (pct 64,3) vs. predicho +5,5 (signo ✓).
*Tipo:* **sin falla relevante.** Cambio pequeño, en la dirección de la tendencia de tres días; es un caso de contraste.

**Caso 19 — 2025-03-03 (lunes).** Real 220,4 · persistencia 153,1 · HGB 175,4 · error −45,0 · ρ 0,67. Cambio real +67,2 (pct 95,9) vs. predicho +22,2 (signo ✓). t = domingo.
*Tipo:* **límite del modelo** (acierto parcial). Rebote del lunes: ≈33 % de la magnitud.

**Caso 20 — 2025-11-16 (domingo).** Real 182,2 · persistencia 246,5 · HGB 237,7 · error +55,5 · ρ 0,86. Cambio real −64,2 (pct 95,6) vs. predicho −8,7 (signo ✓). t = sábado.
*Tipo:* **límite del modelo** (acierto parcial). Caída de domingo: ≈14 % de la magnitud.

## 4. Resumen

### 4.1 Conteo por tipo (principal)

| Tipo | n | % | Casos |
|---|---:|---:|---|
| Valor extremo / evento raro | 3 | 15 % | 2, 3, 6 |
| Variable faltante | 2 | 10 % | 1, 10 |
| Límite del modelo — magnitud subestimada con signo correcto | 8 | 40 % | 4, 5, 8, 9 (grandes errores) y 16, 17, 19, 20 (aciertos parciales) |
| Límite del modelo — efecto de calendario o tendencia aplicado donde no ocurrió | 6 | 30 % | 7, 11, 12, 13, 14, 15 |
| Sin falla relevante | 1 | 5 % | 18 |
| Calidad del dato · Cambio de distribución · Sesgo temporal · Ruido de etiqueta · Desbalance | 0 | 0 % | — |
| **Total** | **20** | 100 % | |

*Nota:* el tipo «límite del modelo» es el más amplio. Lo usamos cuando el modelo tenía información relevante (p. ej., calendario) y aun así se equivocó en magnitud o en dirección.

### 4.2 Patrones

1. **Los grandes errores son saltos que casi nadie anticipa.** Los 10 mayores son saltos de 162–254 COP/kWh (0,6 % superior de train) que el modelo anticipó entre 3 % y 18 % en magnitud; su error es prácticamente el de la persistencia (ρ medio de esos casos 0,97; error medio 207,2 vs. 215,9).
2. **Calendario.** 6 de los 10 mayores errores ocurren en transiciones con fin de semana o festivo, y los 5 mayores empeoramientos ocurren con t en sábado o domingo. Los 5 aciertos al azar tienen el signo correcto, pero capturan solo 14–35 % del cambio.
3. **Reversiones.** En 6 de los 10 mayores errores el cambio real tiene signo contrario al de los 7 días previos.
4. **Régimen hídrico.** 7 de los 10 mayores errores caen en régimen bajo, frente a 27 % de los días de prueba (182/678). **No es concluyente:** seleccionar por error absoluto favorece los periodos de precio alto, que en 2026 coinciden con régimen bajo; habría que mirar el error relativo.

### 4.3 Qué haríamos con más tiempo

- **Variables:** «t es no laboral», días desde el último festivo, víspera de festivo y puente; volatilidad reciente; información de ofertas y despacho si estuviera disponible antes del cierre.
- **Modelo:** pronóstico probabilístico (cuantiles) o un modelo de dos etapas (probabilidad de salto + magnitud) en lugar de predecir solo la mediana.
- **Monitoreo:** advertir al usuario en días posteriores a festivos y fines de semana, donde el modelo es menos fiable.

### 4.4 Límites de este análisis

- Son 20 casos elegidos por regla: no representan toda la prueba.
- Los patrones de calendario son **hipótesis post hoc**: salen de estos 20 casos y deben confirmarse en los 678 días (prompt 13), como análisis exploratorio.
- Las causas atribuidas a ofertas, disponibilidad o a la pérdida absoluta son conjeturas: no hay datos para comprobarlas.
- Los festivos vienen de una librería; no se contrastaron con el calendario oficial.

Se analizaron 20 días de prueba elegidos por una regla fijada de antemano: los 10 de mayor error absoluto de HGB-S1, los 5 de mayor empeoramiento frente a la persistencia y 5 al azar entre los días con mejora. Ningún caso se explica por calidad del dato (0/20 valores repetidos) ni por precios fuera del rango de entrenamiento (0/20). Los 10 mayores errores son saltos diarios de 162 a 254 COP/kWh, en el 0,6 % superior de los cambios de entrenamiento, que el modelo anticipó solo entre 3 % y 18 % en magnitud; su error es prácticamente el de la persistencia (ρ medio 0,97). Seis de esos diez ocurren en transiciones con fin de semana o festivo, y los cinco mayores empeoramientos ocurren cuando t es sábado o domingo, con el modelo aplicando un efecto de calendario (±25–34 COP/kWh) que no se materializó. Los cinco días con mejora tienen el signo correcto, pero capturan solo 14–35 % del cambio. [[PENDIENTE: añadir el resultado del prompt 13 (transiciones en los 678 días) y la matriz de confusión de dirección.]]

Dentro de los 20 casos analizados, el modelo falla sobre todo en saltos extremos de un día y en transiciones de fin de semana o festivo: reconoce la dirección de los efectos de calendario, pero subestima su magnitud y a veces los aplica cuando no ocurren.
