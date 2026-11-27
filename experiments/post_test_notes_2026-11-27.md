# Notas técnicas posteriores a la prueba — 2026-11-27

No se ejecutó otra evaluación final, ni se reajustaron los candidatos finales. Las cifras de prueba que se describen abajo son lecturas de los artefactos ya guardados.

## Reconstrucción del nivel e importancia por permutación

HGB-S1 se ajusta al cambio `y_next - price_t`. En `TargetFormRegressor.predict()`, `inverse_target()` reconstruye el precio sumando la columna `price_t` a la predicción del cambio. Sí: la importancia original permutó también `price_t`, porque esa columna estaba dentro del grupo `price`. El modelo recibió, por tanto, un ancla de otra fila y el nivel predicho se desplazó artificialmente; el aumento de MAE de +314,7563 COP/kWh no medía la importancia real de los rezagos.

La versión `_v2` mantiene `price_t` en su fila original durante la permutación grupal. Con el mismo HGB-S1 ajustado solo en train, hiperparámetros congelados, validación, semilla 42 y 10 repeticiones, el aumento medio de MAE de `price` pasó a **+0,4200 COP/kWh** (desviación 0,1150): una reducción de 314,3363 COP/kWh, aproximadamente 99,87 %. Esto confirma que el valor original era un artefacto de permutar el ancla; no cambió la interpretación del resto de grupos.

| Grupo | Original (COP/kWh) | `_v2` (COP/kWh) |
|---|---:|---:|
| price | 314,7563 | 0,4200 |
| demand | -0,0082 | -0,0082 |
| calendar | 1,3207 | 1,3207 |
| hydro | 1,7603 | 1,7603 |

Las tres variables de precio más importantes sin el ancla fueron `price_lag_2` (+0,0983), `price_lag_3` (+0,0750) y `price_mean_7d` (+0,0275) COP/kWh de aumento medio. Para hydro, las importancias individuales fueron: `aportes_t` +0,0692; `aportes_media_hist_t` +0,0975; `aportes_ratio_t` +0,4825; `aportes_ratio_mean_7d` -0,0250; `aportes_ratio_mean_30d` -0,0371; `volumen_util_t` -0,0053; `volumen_util_change_7d` +0,2317 COP/kWh. Son importancias predictivas bajo esta permutación, no evidencia causal.

## Fechas y casos de error

`error_cases_2026-11-27_v2.csv` conserva la regla original (10 mayores errores HGB-S1, hasta 5 mayores deterioros frente a B1, y 5 mejoras aleatorias sin reemplazo, semilla 42). Se verificó para las 20 filas que `fecha_t + 1 día == target_date` y que `y_real` coincide exactamente con `y_next` en `test.csv`. El archivo de evidencia reúne los datos disponibles para cada caso; el test se leyó únicamente para verificar y documentar, nunca para entrenar.

## Bootstrap de RF y agregación de semillas

El ρ = 0,940733 y ΔMAE = -2,412556 COP/kWh del bootstrap se calcularon sobre `pred_RF-S1` de `experiments/predictions/final_test_2026-11-26.csv`. Cada fila de ese archivo es la **media de las predicciones de las cinco semillas (42–46)**, no una semilla aislada, según `prediction_aggregation` en el JSON final. En cambio, la tabla final informa ρ = 0,9420 y ΔMAE = -2,36 a partir de la media de las métricas calculadas por separado para cada semilla. No coinciden porque el MAE de la predicción promedio no es, en general, igual al promedio de los MAE individuales; no se recalculó ninguna de esas métricas.

## Aleatoriedad de HGB

La configuración pasa `random_state` (semillas 42–46) a `HistGradientBoostingRegressor`. Scikit-learn usa esa semilla para el submuestreo de la construcción de bins y para la división interna si se activa el early stopping. En este proyecto, el ajuste de explicación usa 2.892 filas y el ajuste final guardado 3.623; `early_stopping="auto"` solo se activa por encima de 10.000 filas, y el muestreo de bins tiene un tope de 200.000. Por esos tamaños, las rutas aleatorias documentadas no muestrean filas ni separan validación interna: la configuración conserva una semilla, pero no hay una fuente efectiva de aleatoriedad en estos ajustes. La desviación entre semillas de HGB guardada en la evaluación final es cero.
