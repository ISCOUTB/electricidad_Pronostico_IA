# Pronóstico del precio de bolsa de la electricidad en Colombia

Proyecto final de Inteligencia Artificial — Ruta C: aprendizaje automático con CRISP-ML(Q).

# link de descarga del video de sustentacion 

https://drive.google.com/file/d/1gnLVUvb0fwyUIwRR8tdhZLfniHpXj19U/view?usp=sharing 

## Estado

Preparación de datos para el pronóstico de precio de bolsa nacional diario. La propuesta del proyecto se encuentra en [`docs/propuesta.md`](docs/propuesta.md).

## Estructura

Los datos crudos de XM y Open-Meteo están en `data/raw/`; la preparación produce el panel diario y las particiones en `data/interim/` y `data/processed/`. La evaluación final única está registrada en `experiments/final_test_2026-11-26.json`; para el seguimiento posterior se usan sus predicciones guardadas. Uso citando la fuente XM (confirmado por el equipo, 2026-11-16).

## Requisitos

Python ≥ 3.10.4. Las dependencias fijadas están en `requirements.txt`.

## Explorar el catálogo y muestras de XM

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.data.explore_xm
```

## Preparar el dataset

```powershell
.\.venv\Scripts\python.exe -m src.data.prepare_dataset
.\.venv\Scripts\python.exe -m pytest
```

## Evaluar líneas base (solo train y val)

```powershell
.\.venv\Scripts\python.exe -m src.models.baselines
```

## Comparar objetivo y pérdida (solo train y val)

```powershell
.\.venv\Scripts\python.exe -m src.models.study_target
```

## Comparar modelos y ablaciones (solo train y val)

```powershell
.\.venv\Scripts\python.exe -m src.models.compare_models
```

## Generar reporte de comparacion (solo JSON del experimento)

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.report_compare
```

## Validar candidatos congelados

```powershell
.\.venv\Scripts\python.exe -m src.models.final_test --dry-run
```

`--dry-run` reajusta solo con train y valida en val. La evaluación final ya se ejecutó una vez; no volver a usar `--final`.

## Reportes posteriores de solo lectura

Comando para la suite completa: `python -m pytest` (en PowerShell, usar el ejecutable del entorno virtual mostrado abajo).

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.post_test_v2
.\.venv\Scripts\python.exe -m src.evaluation.explain
.\.venv\Scripts\python.exe -m src.evaluation.make_figures
.\.venv\Scripts\python.exe -m pytest
```

Estos reportes usan artefactos guardados; `post_test_v2` lee `test.csv` solo para verificar fechas y valores reales, y ningún reporte o figura modifica ese archivo ni lo usa para entrenar. `explain` ajusta HGB-S1 solo con train para la importancia sobre validación y conserva fijo el precio-ancla.

## Análisis exploratorio post hoc

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.exploratory_post_test
```

## Prototipo local

La app carga el modelo y su tarjeta guardados; no consulta APIs ni reentrena.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Para escuchar el servidor local en una dirección verificable:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\app.py --server.headless=true --server.address=127.0.0.1 --server.port=8765
```

## Sensibilidad what-if (solo train y validación)

Usa los hiperparámetros HGB congelados y no vuelve a buscarlos.

```powershell
.\.venv\Scripts\python.exe -m src.models.what_if --set S0
```

El argumento `--set` acepta `S0`, `S1` o `S2`; este comando no lee `test.csv`.

## Cuadernos CRISP-ML(Q)

```powershell
.\.venv\Scripts\python.exe -m tools.build_notebooks
```
