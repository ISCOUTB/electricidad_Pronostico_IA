# Evaluación final — 2026-11-26

Unidades: COP/kWh. El criterio principal se aplica a HGB-S1; RF-S1 se reporta con la misma regla.

## Métricas en prueba

| Modelo | MAE | RMSE | MASE | Mediana AE | ρ | Top-30 del error | MAE sin top-30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | 197.612 | 261.305 | 10.745 | 162.497 | 4.8545 | 15.404% | 174.910 |
| B1 | 40.707 | 59.978 | 2.213 | 25.922 | 1.0000 | 19.190% | 34.418 |
| B2 | 42.425 | 60.356 | 2.307 | 28.802 | 1.0422 | 18.318% | 36.258 |
| RF-S1 | 38.346 | 55.901 | 2.085 | 23.167 | 0.9420 | 19.144% | 32.441 |
| HGB-S1 | 38.179 | 56.052 | 2.076 | 24.119 | 0.9379 | 19.463% | 32.172 |

## Criterios del Hito 1

| Modelo | MAE/modelo ÷ MAE B1 | Criterio (i) | Pliegues mejores que persistencia | ρ pliegue 5 | Criterio (ii) |
|---|---:|---|---:|---:|---|
| RF-S1 | 0.9420 | False | 4/5 | 0.9938 | True |
| HGB-S1 | 0.9379 | False | 4/5 | 0.9735 | True |

## ρ por año, régimen hídrico y tipo de día

| Modelo | ρ por año | ρ por régimen hídrico | ρ por tipo de día |
|---|---|---|---|
| B0 | `{"2025": 3.797431634881111, "2026": 5.778471103467566}` | `{"alto": 5.058297089111567, "bajo": 5.322294698083318, "medio": 4.027913661523433}` | `{"habil": 4.799411869900342, "no_laboral": 4.968343707537302}` |
| B1 | `{"2025": 1.0, "2026": 1.0}` | `{"alto": 1.0, "bajo": 1.0, "medio": 1.0}` | `{"habil": 1.0, "no_laboral": 1.0}` |
| B2 | `{"2025": 1.0417470606561336, "2026": 1.0426091455993807}` | `{"alto": 1.0500173061578821, "bajo": 1.0596007674975156, "medio": 1.0112280101203321}` | `{"habil": 1.0299725718457555, "no_laboral": 1.0674650164646935}` |
| RF-S1 | `{"2025": {"mean": 0.957063438029979, "std": 0.006671666313993723}, "2026": {"mean": 0.9288342058164811, "std": 0.006493762508499101}}` | `{"alto": {"mean": 0.9804717082490042, "std": 0.01757419155052603}, "bajo": {"mean": 0.9461300197297255, "std": 0.001955845800369874}, "medio": {"mean": 0.8968591672411532, "std": 0.0018096960189519305}}` | `{"habil": {"mean": 0.9431266383570241, "std": 0.004315910690437214}, "no_laboral": {"mean": 0.9396740366089661, "std": 0.01401925310128358}}` |
| HGB-S1 | `{"2025": {"mean": 0.9498542187187888, "std": 0.0}, "2026": {"mean": 0.9274525292079427, "std": 1.2412670766236366e-16}}` | `{"alto": {"mean": 0.9521598474776816, "std": 0.0}, "bajo": {"mean": 0.9570135032469818, "std": 0.0}, "medio": {"mean": 0.8980007961368394, "std": 1.2412670766236366e-16}}` | `{"habil": {"mean": 0.9399771499888241, "std": 1.2412670766236366e-16}, "no_laboral": {"mean": 0.9336130265842071, "std": 0.0}}` |

## Procedencia

- Datos: `{"train": {"file": "data/processed/train.csv", "sha256": "45f309bf99ae4c069c84506a29a979a48eaaecf9a4969b5d0a8b4af4335c975a", "rows": 2892}, "val": {"file": "data/processed/val.csv", "sha256": "c7c34a7f7e666697b8a0fc6fc84c6b65d51e1571da3cabf39bf140d1a4e2cc07", "rows": 731}, "evaluation": {"file": "data/processed/test.csv", "sha256": "09ce85bf552b0c8e9f21ff8140205760c1717f3431535e5f67c27d1cfbe32665", "rows": 678}, "fit_rows": 3623, "fit_period": "train+val cronológico"}`
- Commit: `746780e339e1dc5baecc3d7fe8c841f040aa247a`
- Etiqueta: `{"tag_object": "98ed06ab1f27a972de0fbce203a5fdd16366ca05", "tag_commit": "746780e339e1dc5baecc3d7fe8c841f040aa247a"}`
- Versiones: `{"python": "3.12.0", "numpy": "2.5.5", "pandas": "3.0.3", "scikit_learn": "1.9.1", "pyyaml": "6.0.3"}`
