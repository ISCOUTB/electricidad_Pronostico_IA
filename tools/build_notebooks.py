"""Genera y ejecuta los cuadernos de documentación CRISP-ML(Q)."""

from __future__ import annotations

import json
import asyncio
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
KERNEL_NAME = "proyecto-ia"

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"]


def markdown(text: str) -> dict:
    return nbformat.v4.new_markdown_cell(text)


def code(source: str) -> dict:
    return nbformat.v4.new_code_cell(source)


def notebook(title: str, cells: list[dict]) -> nbformat.NotebookNode:
    nb = nbformat.v4.new_notebook(
        cells=[
            markdown(f"# {title}\n\n> Raíz del proyecto: `Path.cwd()`; artefactos locales."),
            *cells,
        ],
        metadata={
            "kernelspec": {
                "display_name": "Proyecto IA (.venv)",
                "language": "python",
                "name": KERNEL_NAME,
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    return nb


def qa(text: str) -> dict:
    return markdown("## Aseguramiento de calidad de la fase\n\n" + text)


def learned(text: str) -> dict:
    return markdown("## Qué aprendimos\n\n" + text)


def setup_code(extra: str = "") -> dict:
    return code(
        "from pathlib import Path\n"
        "import json, warnings\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "warnings.filterwarnings('ignore')\n"
        "plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 150,\n"
        "                     'axes.unicode_minus': False, 'figure.figsize': (9, 4)})\n"
        "ROOT = Path.cwd()\n"
        "SEED = 42\n"
        "COLORS = ['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#D55E00']\n"
        "print(f'Semilla fija: {SEED}')\n" + extra
    )


def build_notebooks() -> dict[str, float]:
    if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    specs = {
        "00_indice_crispml.ipynb": notebook("Índice CRISP-ML(Q)", [
            markdown("## Mapa del proyecto"),
            setup_code(),
            code(
                "phases = ['Comprensión', 'Preparación', 'Modelado', 'Evaluación', 'Despliegue', 'Monitoreo']\n"
                "tasks = ['Negocio y datos','Variables y partición','Líneas base y búsqueda','Prueba y errores','Prototipo','Deriva y mantenimiento']\n"
                "risks = ['Cobertura/licencia','Fuga temporal','Sobreajuste','Métrica/umbral','Modo sin red','Cambio de distribución']\n"
                "qa = ['Fuentes/licencias','Ventana cronológica','CV y semillas','Prueba una vez','Modelo ya exportado','Reentrenar por regla']\n"
                "fig, ax = plt.subplots(figsize=(10,5))\n"
                "for i,(p,t,r,q) in enumerate(zip(phases,tasks,risks,qa),start=1):\n"
                "    ax.scatter(i,0,s=1800,color=COLORS[(i-1)%len(COLORS)],edgecolor='white')\n"
                "    ax.text(i,0,str(i),ha='center',va='center',color='white',fontsize=11,fontweight='bold')\n"
                "    ax.text(i,-0.16,p,ha='center',va='top',fontsize=9)\n"
                "    ax.text(i,0.28,t+'\\nQA: '+q,ha='center',va='bottom',fontsize=7)\n"
                "ax.plot(range(1,7),[0]*6,color='#333333',lw=2)\n"
                "ax.set_xlim(0.5,6.5); ax.set_ylim(-0.5,0.55); ax.axis('off')\n"
                "ax.set_title('Las seis fases de CRISP-ML(Q)')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Tras el diagrama: el flujo conserva la métrica y partición declaradas antes del modelado. "
                     "Cada fase tiene una evidencia verificable en el repositorio."),
            code(
                "evidence = pd.DataFrame([\n"
                "['1. Comprensión','Problema, usuario, datos y licencia','Cobertura y licencia','docs/propuesta.md; data/README.md'],\n"
                "['2. Preparación','Limpieza, variables y partición','Cero fuga, train-only','src/data/; src/features/; data/processed/'],\n"
                "['3. Modelado','B0/B1/B2, RF, HGB y búsqueda','CV temporal y semillas','experiments/*.json'],\n"
                "['4. Evaluación','Prueba única, subgrupos y errores','Umbral no cambiado','experiments/; docs/errores.md'],\n"
                "['5. Despliegue','App con modelo exportado','Modo local y entradas válidas','app/app.py; models/'],\n"
                "['6. Monitoreo','Deriva y mantenimiento','Reentrenar con regla','docs/crispml_q.md; cuaderno 06']\n"
                "],columns=['Fase','Tareas','Riesgos y QA','Evidencia'])\n"
                "display(evidence)\n"
            ),
            code(
                "text=(ROOT/'.github/copilot-instructions.md').read_text(encoding='utf-8')\n"
                "section=text.split('## 19. Registro de decisiones y cambios',1)[1]\n"
                "bold=[line for line in section.splitlines() if line.startswith('**2026-')]\n"
                "display(pd.DataFrame({'Decisión':bold}).head(20))\n"
            ),
            code(
                "milestones=pd.DataFrame({'Hito':['Hito 1','Hito 2','Hito 3','Hito 4'],\n"
                "'Estado':['Propuesta redactada','Datos y línea base','Entrega final','Sustentación'],\n"
                "'Fecha':[ '2026-11-05','2026-11-16','Pendiente','Pendiente']})\n"
                "display(milestones)\n"
                "fig,ax=plt.subplots(figsize=(9,2.5))\n"
                "ax.plot([1,2,3,4],[1,2,3,4],color='#0072B2',marker='o')\n"
                "for i,row in milestones.iterrows(): ax.text(i+1, i+1.12, row['Hito'],ha='center')\n"
                "ax.set_xticks([]); ax.set_yticks([]); ax.set_ylim(.5,4.8); ax.axis('off')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            qa("El diagrama conecta fases, riesgos y archivos reales. "
               "No se usan cifras de prueba para elegir modelos."),
            learned("CRISP-ML(Q) hace visible dónde se controla fuga, qué artefacto demuestra cada fase "
                    "y cuándo se usa validación frente a prueba."),
        ]),
        "01_comprension_datos_eda.ipynb": notebook("Comprensión y EDA — fases 1–2", [
            setup_code(),
            markdown("**Etiqueta:** EDA exclusivamente sobre TRAIN. Las decisiones estadísticas se hacen con este conjunto."),
            code(
                "train=pd.read_csv(ROOT/'data/processed/train.csv',parse_dates=['date','target_date'])\n"
                "val=pd.read_csv(ROOT/'data/processed/val.csv',parse_dates=['date','target_date'])\n"
                "test=pd.read_csv(ROOT/'data/processed/test.csv',parse_dates=['date','target_date'])\n"
                "print('TRAIN, VAL, PRUEBA:',len(train),len(val),len(test))\n"
            ),
            code(
                "data_md=(ROOT/'data/README.md').read_text(encoding='utf-8')\n"
                "feature_cols=[c for c in train.columns if c not in {'date','target_date','y_next','hydro_regime','tipo_dia','year'}]\n"
                "dictionary=pd.DataFrame({'Variable':feature_cols,\n"
                "'Unidad/uso':[str(train[c].dtype) for c in feature_cols],\n"
                "'Grupo':['price' if c.startswith('price') else 'demand' if c.startswith('demand') else 'calendar' if c.startswith('target') else 'hydro' if c.startswith(('aportes','volumen')) else 'climate' for c in feature_cols],\n"
                "'Minimo':[train[c].min() for c in feature_cols],\n"
                "'Mediana':[train[c].median() for c in feature_cols],\n"
                "'Máximo':[train[c].max() for c in feature_cols],\n"
                "'Nulos':[train[c].isna().sum() for c in feature_cols]})\n"
                "display(dictionary)\n"
            ),
            code(
                "quality=pd.DataFrame({'n_huecos':train.isna().sum(),'duplicados_target_date':train.duplicated(['target_date']).sum(),'ceros':(train.select_dtypes('number')==0).sum()})\n"
                "quality=quality.loc[quality.sum(axis=1)>0]\n"
                "print('Filas totales con objetivo nulo:',train['y_next'].isna().sum())\n"
                "display(quality.head(30))\n"
            ),
            code(
                "numeric_summary=train.select_dtypes(include=['number'])\n"
                "quantiles=numeric_summary.quantile([.25,.75])\n"
                "summary=pd.DataFrame({'min':numeric_summary.min(),'p25':quantiles.loc[.25],\n"
                "'mediana':numeric_summary.median(),'p75':quantiles.loc[.75],'máximo':numeric_summary.max(),\n"
                "'ceros':(numeric_summary==0).sum()})\n"
                "display(summary.head(25))\n"
            ),
            code(
                "fig,ax=plt.subplots(figsize=(10,4))\n"
                "ax.plot(train['target_date'],train['y_next'],color='#333333',lw=.7,label='Precio TRAIN')\n"
                "top=train.nlargest(10,'y_next')\n"
                "ax.scatter(top['target_date'],top['y_next'],color='#D55E00',s=18,label='10 máximos')\n"
                "ax.set(xlabel='Fecha objetivo',ylabel='Precio (COP/kWh)')\n"
                "ax.legend(frameon=False); ax.grid(axis='y',alpha=.25)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("La serie presenta cambios de régimen y máximos aislados dentro de TRAIN. "
                     "Los extremos justifican analizar colas y no fijar umbrales a partir de la prueba."),
            code(
                "change=train['y_next']-train['price_t']\n"
                "fig,axes=plt.subplots(1,2,figsize=(10,4))\n"
                "axes[0].hist(train['y_next'],bins=60,color=COLORS[0],alpha=.85); axes[0].set(xlabel='Precio (COP/kWh)',ylabel='Frecuencia')\n"
                "axes[1].hist(change,bins=60,color=COLORS[1],alpha=.85); axes[1].set(xlabel='Cambio diario (COP/kWh)',ylabel='Frecuencia')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Ambas distribuciones son asimétricas y el cambio diario tiene colas largas. "
                     "Esto explica por qué la persistencia puede ser fuerte en nivel y débil ante saltos."),
            code(
                "calendar=pd.DataFrame({'Día':['Lun','Mar','Mié','Jue','Vie','Sáb','Dom'],\n"
                "'Objetivo':[train.loc[train['target_day_of_week']==i,'y_next'].mean() for i in range(7)]})\n"
                "monthly=train.groupby('target_month')['y_next'].mean()\n"
                "fig,axes=plt.subplots(1,2,figsize=(10,4))\n"
                "axes[0].bar(calendar['Día'],calendar['Objetivo'],color=COLORS[0]); axes[0].set(ylabel='Precio medio (COP/kWh)',xlabel='Día de semana')\n"
                "axes[1].bar(monthly.index,monthly.values,color=COLORS[1]); axes[1].set(ylabel='Precio medio (COP/kWh)',xlabel='Mes')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Los promedios por calendario muestran patrones agregados, no efectos causales individuales. "
                     "Se conservan solo como contexto dentro de TRAIN."),
            code(
                "def acf(x,k):\n"
                "    x=np.asarray(x,float); x=x-x.mean(); return np.dot(x[:-k] if k>0 else x,x[k:] if k>0 else x)/np.dot(x,x)\n"
                "lags=np.arange(1,31)\n"
                "acf_vals=np.array([acf(change.dropna(),k) for k in lags])\n"
                "pacf=np.zeros(30)\n"
                "for k in range(1,31):\n"
                "    y=np.asarray(change.dropna(),float)\n"
                "    X=np.column_stack([np.roll(y,i)[k:] for i in range(1,k+1)])\n"
                "    yy=y[k:]; coef=np.linalg.lstsq(X,yy,rcond=None)[0]\n"
                "    pacf[k-1]=coef[-1]\n"
                "fig,axes=plt.subplots(1,2,figsize=(10,4))\n"
                "axes[0].stem(lags,acf_vals,basefmt=' '); axes[0].set(xlabel='Lag',ylabel='ACF',title='Cambio diario')\n"
                "axes[1].stem(lags,pacf,basefmt=' '); axes[1].set(xlabel='Lag',ylabel='PACF',title='Cambio diario')\n"
                "for ax in axes: ax.axhline(0,color='#333333',lw=.8)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Las primeras autocorrelaciones ayudan a justificar rezagos móviles en el nivel. "
                     "El procedimiento PACF usa regresiones retrospectivas sin datos futuros."),
            code(
                "groups={'precio':[c for c in train if c.startswith('price')],\n"
                "'demanda':[c for c in train if c.startswith('demand')],\n"
                "'calendario':[c for c in train if c.startswith('target')],\n"
                "'hidrología':[c for c in train if c.startswith(('aportes','volumen'))],\n"
                "'clima':[c for c in train if c.startswith('climate')]}\n"
                "representatives={name:cols[:8] for name,cols in groups.items()}\n"
                "cols=list(dict.fromkeys([c for cs in representatives.values() for c in cs if c in train]))\n"
                "corr=train[cols].corr()\n"
                "fig,ax=plt.subplots(figsize=(11,8)); im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1)\n"
                "ax.set_xticks(range(len(cols)),cols,rotation=90,fontsize=7); ax.set_yticks(range(len(cols)),cols,fontsize=7)\n"
                "fig.colorbar(im,ax=ax,fraction=.025,label='Correlación')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("La matriz representa variables representativas de cada grupo. "
                     "Correlación no implica que una variable mejore el pronóstico fuera de su rezago temporal."),
            code(
                "fig,ax=plt.subplots(figsize=(8,4))\n"
                "ax.scatter(train['aportes_ratio_t'],train['y_next'],s=5,alpha=.25,color=COLORS[2])\n"
                "ax.set(xlabel='Aportes / media histórica',ylabel='Precio (COP/kWh)')\n"
                "ax.grid(alpha=.25); plt.tight_layout(); plt.show()\n"
            ),
            markdown("La nube relaciona hidrología e precio sin asumir una línea causal. "
                     "Los valores extremos pueden representar régimen seco o cambios de disponibilidad."),
            code(
                "cutoffs=pd.qcut(train['aportes_ratio_t'],q=3,retbins=True,duplicates='drop')[1]\n"
                "regimes=pd.cut(train['aportes_ratio_t'],bins=[-np.inf,*cutoffs[1:-1],np.inf],labels=['bajo','medio','alto'])\n"
                "counts=regimes.value_counts(sort=False)\n"
                "fig,ax=plt.subplots(figsize=(7,4)); ax.bar(counts.index.astype(str),counts.values,color=COLORS[:3])\n"
                "ax.set(xlabel='Régimen hídrico ajustado en TRAIN',ylabel='Número de días')\n"
                "print('Cortes ajustados en TRAIN:',np.round(cutoffs,4).tolist())\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Los cortes provienen únicamente de TRAIN y se aplican después a otras particiones. "
                     "El gráfico conserva n y evita inferir terciles con prueba."),
            code(
                "climate_cols=[c for c in train if c.startswith('climate_') and c.endswith('_t')]\n"
                "if climate_cols:\n"
                "    subset=train[['aportes_t','y_next']+climate_cols].corr(numeric_only=True)\n"
                "    vals=subset.loc['y_next',climate_cols]\n"
                "    fig,ax=plt.subplots(figsize=(9,4)); ax.bar(range(len(vals)),vals.values,color=COLORS[4]); ax.set_xticks(range(len(vals)),[c.replace('climate_','').replace('_temperature_mean_t','').replace('_precipitation_t','') for c in vals.index],rotation=90)\n"
                "    ax.set(ylabel='Correlación con precio',xlabel='Variable climática'); ax.axhline(0,color='#333333',lw=.8)\n"
                "    plt.tight_layout(); plt.show()\n"
            ),
            markdown("Las correlaciones de clima son descriptivas y pueden depender de autocorrelación estacional. "
                     "Se presentan sin afirmar causalidad ni usar val/prueba para decidir."),
            qa("Solo se abrió TRAIN para análisis y cortes. "
               "La figura descriptiva de particiones no usa val/prueba para ajustar decisiones."),
            learned("TRAIN muestra colas pesadas, cambios de régimen y rezago persistente. "
                    "El diseño temporal previene que una partición aleatoria filtre información."),
        ]),
        "02_preparacion_sin_fuga.ipynb": notebook("Preparación sin fuga — fase 2", [
            setup_code(),
            markdown("## Construcción paso a paso"),
            code(
                "config=json.loads((ROOT/'config/config.yaml').read_text(encoding='utf-8')) if False else __import__('yaml').safe_load((ROOT/'config/config.yaml').read_text(encoding='utf-8'))\n"
                "train=pd.read_csv(ROOT/'data/processed/train.csv',parse_dates=['date','target_date'])\n"
                "val=pd.read_csv(ROOT/'data/processed/val.csv',parse_dates=['date','target_date'])\n"
                "test=pd.read_csv(ROOT/'data/processed/test.csv',parse_dates=['date','target_date'])\n"
                "sizes=pd.DataFrame({'Conjunto':['train','val','test'],'n':[len(train),len(val),len(test)],\n"
                "'Inicio':[train.target_date.min(),val.target_date.min(),test.target_date.min()],\n"
                "'Fin':[train.target_date.max(),val.target_date.max(),test.target_date.max()]})\n"
                "display(sizes)\n"
            ),
            code(
                "fig,ax=plt.subplots(figsize=(9,2.5))\n"
                "starts=[sizes.loc[i,'Inicio'].toordinal() for i in range(3)]\n"
                "ends=[sizes.loc[i,'Fin'].toordinal() for i in range(3)]\n"
                "for i,(s,e,n) in enumerate(zip(starts,ends,sizes.n)): ax.broken_barh([(s,e-s)],(i-.35,.7),facecolors=COLORS[i])\n"
                "ax.set_yticks([0,1,2],['train','val','test']); ax.set_xlabel('Fecha objetivo')\n"
                "ax.set_xticks([]); ax.grid(axis='x',alpha=.2); plt.tight_layout(); plt.show()\n"
            ),
            markdown("Las barras muestran una partición cronológica contigua. "
                     "No hay mezcla aleatoria ni solape entre las fechas objetivo."),
            code(
                "from src.data.prepare_dataset import build_feature_frame\n"
                "daily=pd.read_csv(ROOT/'data/interim/daily_wide.csv',parse_dates=['date']).set_index('date')\n"
            ),
            code(
                "print('Datos diarios cargados:',len(daily),'filas')\n"
                "example=train.target_date.iloc[len(train)//2]\n"
                "full=build_feature_frame(daily,config).loc[lambda d:d['target_date']==example]\n"
                "truncated=daily.loc[:example-pd.Timedelta(days=1)]\n"
                "truncated_features=build_feature_frame(truncated,config).loc[lambda d:d['target_date']==example]\n"
                "print('Fecha truncada de demostración:',example.date())\n"
                "if len(full)==1 and len(truncated_features)==1:\n"
                "    print('Máxima diferencia entre ventana completa y truncada:',np.abs(full.select_dtypes('number').iloc[0]-truncated_features.select_dtypes('number').iloc[0]).max())\n"
            ),
            markdown("La prueba compara una fecha usando el histórico completo contra un panel recortado al cierre de t. "
                     "Las mismas funciones del proyecto construyen ambas vistas."),
            code(
                "lag1=train['price_t'].autocorr(lag=1)\n"
                "rng=np.random.default_rng(SEED)\n"
                "random_corr=pd.Series(rng.permutation(train['y_next'])).corr(pd.Series(train['price_t']))\n"
                "print(f'Autocorrelación lag-1 del precio en TRAIN: {lag1:.4f}')\n"
                "print(f'Correlación de un control aleatorio: {random_corr:.4f}')\n"
                "fig,ax=plt.subplots(figsize=(7,4))\n"
                "ax.bar(['Serie temporal','Control permutado'],[lag1,random_corr],color=['#0072B2','#E69F00'])\n"
                "ax.set_ylabel('Correlación lag-1 / control'); ax.axhline(0,color='#333333',lw=.8)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("El lag-1 alto muestra que mezclar filas cercanas permitiría que información vecina pase entre particiones. "
                     "El control permutado rompe esa dependencia y sirve solo como contraste."),
            qa("Variables derivadas antes de t, terciles ajustados en TRAIN y partición por fecha objetivo. "
               "La demostración usa funciones reales y no cambia datos."),
            learned("La partición aleatoria sería vulnerable a autocorrelación y duplicación temporal. "
                    "El patrón cronológico conserva el mecanismo de pronóstico a un día."),
        ]),
        "03_modelado_validacion.ipynb": notebook("Modelado y validación — fase 3", [
            setup_code(),
            markdown("**Validación:** todos los resultados provienen de artefactos JSON guardados."),
            code(
                "study=json.loads((ROOT/'experiments/study_target_2026-11-26.json').read_text(encoding='utf-8'))\n"
                "compare=json.loads((ROOT/'experiments/compare_models_2026-11-26.json').read_text(encoding='utf-8'))\n"
                "baselines=json.loads((ROOT/'experiments/baselines_2026-11-16.json').read_text(encoding='utf-8'))\n"
            ),
            code(
                "base_metrics=baselines['validation_metrics']\n"
                "base_table=pd.DataFrame([{'Modelo':k,'MAE validación':v['global']['mae_cop_kwh'],'ρ':v['global'].get('rho',np.nan)} for k,v in base_metrics.items()])\n"
                "display(base_table)\n"
            ),
            code(
                "rows=[]\n"
                "for r in study['results']:\n"
                "    val=r['validation']['global']\n"
                "    rows.append({'Forma':r['target_form'],'Pérdida':r['loss'],'Conjunto':r['feature_set'],'MAE':val['mae_cop_kwh'],'ρ':val['rho'],'ρ medio anual':r['validation']['mean_year_rho']})\n"
                "study_table=pd.DataFrame(rows)\n"
                "display(study_table)\n"
                "fig,ax=plt.subplots(figsize=(10,4)); labels=[f\"{r['target_form']}\\n{r['loss']}\\n{r['feature_set']}\" for r in study['results']]\n"
                "vals=[r['validation']['mean_year_rho'] for r in study['results']]\n"
                "ax.bar(labels,vals,color=COLORS[:len(vals)]); ax.axhline(1,color='#333333',ls='--'); ax.set_ylabel('ρ medio anual'); ax.tick_params(axis='x',rotation=45)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("El estudio compara 8 combinaciones declaradas antes del entrenamiento. "
                     "La selección usa validación anual y no prueba."),
            code(
                "rows=[]\n"
                "for r in compare['results']:\n"
                "    for seed in r['seed_results']:\n"
                "        rows.append({'Algoritmo':r['algorithm'],'Conjunto':r['feature_set'],'Semilla':seed['random_state'],'ρ anual':seed['validation_metrics']['mean_year_rho'],'MAE':seed['validation_metrics']['mae_cop_kwh']})\n"
                "abl=pd.DataFrame(rows)\n"
                "summary=abl.groupby(['Algoritmo','Conjunto']).agg(media=('ρ anual','mean'),desviación=('ρ anual','std'),n=('ρ anual','size')).reset_index()\n"
                "display(summary)\n"
                "fig,ax=plt.subplots(figsize=(9,4))\n"
                "for i,(alg,g) in enumerate(summary.groupby('Algoritmo')):\n"
                "    ax.errorbar([f\"{alg}-{x}\" for x in g.Conjunto],g.media,yerr=g.desviación,marker='o',capsize=4,label=alg,color=COLORS[i])\n"
                "ax.axhline(1,color='#333333',ls='--'); ax.set_ylabel('ρ medio anual ± desviación'); ax.tick_params(axis='x',rotation=30); ax.legend(frameon=False)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Cada punto agrega las cinco semillas por conjunto de variables. "
                     "Las barras son evidencia de estabilidad, no de ajuste sobre prueba."),
            code(
                "train=pd.read_csv(ROOT/'data/processed/train.csv',parse_dates=['target_date'])\n"
                "val=pd.read_csv(ROOT/'data/processed/val.csv',parse_dates=['target_date'])\n"
                "combined=pd.concat([train[['target_date']],val[['target_date']]],ignore_index=True).sort_values('target_date')\n"
                "from sklearn.model_selection import TimeSeriesSplit\n"
                "tscv=TimeSeriesSplit(n_splits=5)\n"
                "folds=[]\n"
                "for i,(tr,te) in enumerate(tscv.split(combined),start=1):\n"
                "    folds.append({'Pliegue':i,'Entrena inicio':combined.target_date.iloc[tr[0]].date(),'Entrena fin':combined.target_date.iloc[tr[-1]].date(),\n"
                "                  'Valida inicio':combined.target_date.iloc[te[0]].date(),'Valida fin':combined.target_date.iloc[te[-1]].date(),'n valida':len(te)})\n"
                "display(pd.DataFrame(folds))\n"
            ),
            code(
                "selection=compare['protocol']['selection']\n"
                "print('Regla de selección:',selection)\n"
                "print('Candidatos congelados: RF-S1 y HGB-S1; hiperparámetros fijados con semilla 42.')\n"
            ),
            qa("Se reutilizan JSON existentes. Búsqueda, semillas y presupuesto son iguales según el protocolo registrado."),
            learned("La validación separa candidatos de prueba y registra incerteza entre semillas. "
                    "La congelación evita reoptimizar el modelo después de la evaluación final."),
        ]),
        "04_evaluacion_prueba.ipynb": notebook("Evaluación en prueba — fase 4 (post hoc)", [
            setup_code(),
            markdown("## post hoc: prueba ya evaluada"),
            code(
                "final=json.loads((ROOT/'experiments/final_test_2026-11-26.json').read_text(encoding='utf-8'))\n"
                "post=json.loads((ROOT/'experiments/post_test_2026-11-26.json').read_text(encoding='utf-8'))\n"
                "expl=json.loads((ROOT/'experiments/exploratory_post_test_2026-11-27.json').read_text(encoding='utf-8'))\n"
                "pred=pd.read_csv(ROOT/'experiments/predictions/final_test_2026-11-26.csv',parse_dates=['target_date'])\n"
            ),
            code(
                "rows=[]\n"
                "for model,result in final['results'].items():\n"
                "    metrics=result.get('metrics',result.get('metrics_mean',{}))\n"
                "    if 'mae_cop_kwh' in metrics and isinstance(metrics['mae_cop_kwh'],dict): mae=metrics['mae_cop_kwh']['mean']; rho=metrics['rho']['mean']\n"
                "    else: mae=metrics['mae_cop_kwh']; rho=metrics['rho']\n"
                "    rows.append({'Modelo':model,'MAE':mae,'ρ':rho})\n"
                "display(pd.DataFrame(rows))\n"
            ),
            code(
                "hgb=post['bootstrap']['models']['14']['HGB']['rho_vs_B1']\n"
                "rf=post['bootstrap']['models']['14']['RF']['rho_vs_B1']\n"
                "fig,ax=plt.subplots(figsize=(7,4))\n"
                "ax.bar(['HGB-S1','RF-S1'],[hgb['estimate'],rf['estimate']],yerr=[[hgb['estimate']-hgb['ci_95_percentile'][0],rf['estimate']-rf['ci_95_percentile'][0]],\n"
                "       [hgb['ci_95_percentile'][1]-hgb['estimate'],rf['ci_95_percentile'][1]-rf['estimate']]],capsize=5,color=['#0072B2','#E69F00'])\n"
                "ax.axhline(1,color='#333333',ls='--'); ax.set_ylabel('ρ frente a persistencia'); ax.set_xlabel('Modelo')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Los intervalos usan bloques móviles de 14 días y 2.000 remuestreos con semilla 42. "
                     "Aún así el resultado global no alcanza la mejora mínima del 10 %."),
            code(
                "groups=[]\n"
                "for model in ['B1','RF-S1','HGB-S1']:\n"
                "    if model=='B1': metrics=final['results']['B1']['metrics']\n"
                "    else: metrics=final['results'][model]['subgroups_mean']['rho_by_year'] if 'subgroups_mean' in final['results'][model] else None\n"
                "    if model=='B1':\n"
                "        year=metrics['rho_by_year']; hydro=metrics['rho_by_hydro_regime']; day=metrics['rho_by_tipo_dia']\n"
                "    else:\n"
                "        sm=final['results'][model]['subgroups_mean']; year={k:v['mean'] for k,v in sm['rho_by_year'].items()}; hydro={k:v['mean'] for k,v in sm['rho_by_hydro_regime'].items()}; day={k:v['mean'] for k,v in sm['rho_by_tipo_dia'].items()}\n"
                "    groups += [{'Modelo':model,'Subgrupo':'Año '+str(k),'ρ':v,'n':len(pred[pred.año==int(k)]) if 'año' in pred else np.nan} for k,v in year.items()]\n"
                "    groups += [{'Modelo':model,'Subgrupo':'Régimen '+str(k),'ρ':v,'n':int((pred.hydro_regime==k).sum())} for k,v in hydro.items()]\n"
                "    groups += [{'Modelo':model,'Subgrupo':'Día '+str(k),'ρ':v,'n':int((pred.tipo_dia==k).sum())} for k,v in day.items()]\n"
                "display(pd.DataFrame(groups))\n"
            ),
            code(
                "b1=final['results']['B1']['metrics']['mae_cop_kwh']\n"
                "hgb=final['results']['HGB-S1']['metrics_mean']['mae_cop_kwh']['mean']\n"
                "threshold=.9*b1\n"
                "fig,ax=plt.subplots(figsize=(7,4))\n"
                "ax.bar(['B1 persistencia','HGB-S1'],[b1,hgb],color=['#0072B2','#E69F00'])\n"
                "ax.axhline(threshold,color='#CC79A7',ls='--',lw=2,label='Umbral Hito 1: 90 % de B1')\n"
                "ax.set_ylabel('MAE (COP/kWh)'); ax.legend(frameon=False)\n"
                "plt.tight_layout(); plt.show()\n"
                "print(f'MAE B1={b1:.2f}; MAE HGB={hgb:.2f}; umbral={threshold:.2f}; criterio 10% NO alcanzado')\n"
            ),
            markdown("La barra clara contrasta el modelo con persistencia y el umbral. "
                     "El resultado fue 38,2 frente a 40,7 COP/kWh: una mejora de 6,2 %, no 10 %."),
            code(
                "pred['cambio_real']=pred.y_real-pred.persistencia\n"
                "pred['cambio_hgb']=pred['pred_HGB-S1']-pred.persistencia\n"
                "pred['cambio_rf']=pred['pred_RF-S1']-pred.persistencia\n"
                "fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(pred.cambio_real,pred.cambio_hgb,s=8,alpha=.35,color='#0072B2',label='HGB-S1')\n"
                "limit=max(abs(pred.cambio_real).max(),abs(pred.cambio_hgb).max())\n"
                "ax.plot([-limit,limit],[-limit,limit],'k--',lw=1); ax.set(xlabel='Cambio real (COP/kWh)',ylabel='Cambio predicho (COP/kWh)')\n"
                "ax.legend(frameon=False); ax.grid(alpha=.2); plt.tight_layout(); plt.show()\n"
            ),
            markdown("Los puntos cercanos a la diagonal capturan mejor el cambio; la nube suele ser más conservadora. "
                     "La concentración cerca de cero coincide con la subestimación de saltos."),
            code(
                "pred['error_hgb_abs']=(pred['pred_HGB-S1']-pred.y_real).abs()\n"
                "pred['error_b1_abs']=(pred.persistencia-pred.y_real).abs()\n"
                "pred['mov30']=pred['error_hgb_abs'].rolling(30,min_periods=10).mean()\n"
                "fig,ax=plt.subplots(figsize=(10,4)); ax.plot(pred.target_date,pred['error_hgb_abs'],color='#56B4E9',alpha=.25,label='Error absoluto diario')\n"
                "ax.plot(pred.target_date,pred.mov30,color='#0072B2',lw=2,label='Media móvil 30 días')\n"
                "ax.set(xlabel='Fecha',ylabel='Error absoluto HGB-S1 (COP/kWh)'); ax.legend(frameon=False); ax.grid(alpha=.2)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("La media móvil revela periodos de mayor incertidumbre dentro de prueba. "
                     "No se usa para cambiar el umbral ni el modelo."),
            code(
                "for name,column in [('B1','persistencia'),('HGB-S1','pred_HGB-S1')]:\n"
                "    vals=np.sort((pred[column]-pred.y_real).abs().to_numpy())\n"
                "    ecdf=np.arange(1,len(vals)+1)/len(vals)\n"
                "    if name=='B1': fig,ax=plt.subplots(figsize=(8,4))\n"
                "    ax.plot(vals,ecdf,label=name,color='#0072B2' if name=='B1' else '#E69F00')\n"
                "ax.set(xlabel='Error absoluto (COP/kWh)',ylabel='Fracción acumulada'); ax.legend(frameon=False); ax.grid(alpha=.2)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("A cada cuantía, HGB-S1 queda a la izquierda si domina en menor error absoluto. "
                     "Esta lectura complementa, no reemplaza, el MAE."),
            code(
                "conf=expl['matrices_direccion']\n"
                "fig,axes=plt.subplots(1,3,figsize=(11,4))\n"
                "classes=conf['B1']['clases']\n"
                "for ax,name in zip(axes,['B1','HGB-S1','RF-S1']):\n"
                "    matrix=np.array(conf[name]['matriz_normalizada_filas'])\n"
                "    im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1); ax.set_xticks(range(3),classes); ax.set_yticks(range(3),classes)\n"
                "    ax.set_title(name); ax.set_xlabel('Predicho'); ax.set_ylabel('Real')\n"
                "    for i in range(3):\n"
                "        for j in range(3): ax.text(j,i,f'{matrix[i,j]:.2f}\\n(n={conf[name][\"matriz_conteos\"][i][j]})',ha='center',va='center',fontsize=7)\n"
                "plt.tight_layout(); plt.show()\n"
                "print('Nota: el problema es de regresión; esta matriz deriva dirección por umbral post hoc.')\n"
            ),
            markdown("La persistencia predice estable y concentra aciertos solo en cambios pequeños. "
                     "La matriz derivada no cambia la métrica primaria ni el criterio de éxito."),
            code(
                "trans=expl['transiciones']\n"
                "names=list(trans)\n"
                "hgb=[trans[n]['rho_vs_B1']['HGB-S1']['estimate'] for n in names]\n"
                "low=[trans[n]['rho_vs_B1']['HGB-S1']['ci_95_percentile'][0] for n in names]\n"
                "high=[trans[n]['rho_vs_B1']['HGB-S1']['ci_95_percentile'][1] for n in names]\n"
                "fig,ax=plt.subplots(figsize=(9,4)); x=np.arange(len(names))\n"
                "ax.bar(x,hgb,yerr=[np.array(hgb)-np.array(low),np.array(high)-np.array(hgb)],capsize=4,color='#0072B2')\n"
                "ax.axhline(1,color='#333333',ls='--'); ax.set_xticks(x,names,rotation=25); ax.set_ylabel('ρ HGB-S1 frente a B1')\n"
                "for n in names:\n"
                "    if trans[n]['poco_fiable']: ax.text(names.index(n),.1,'n<50',ha='center')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("Los tipos de transición contrastan la hipótesis de calendario en los 678 días post hoc. "
                     "Las barras pequeñas o inestables se interpretan con n en el artefacto."),
            qa("Las cifras se leen de JSON y predicciones guardadas. "
               "La prueba no se usa para reentrenar ni recalibrar."),
            learned("HGB-S1 mejora el MAE global, pero no alcanza la mejora mínima predeclarada. "
                    "La ventaja es desigual por subgrupo y saltos extremos siguen siendo el principal riesgo."),
        ]),
        "05_explicabilidad_errores.ipynb": notebook("Explicabilidad y errores — fase 4", [
            setup_code(),
            markdown("**Validación/post hoc:** la permutación es sobre validación; los casos son de prueba ya evaluada."),
            code(
                "perm=json.loads((ROOT/'experiments/permutation_importance_2026-11-27_v2.json').read_text(encoding='utf-8'))\n"
                "compare=json.loads((ROOT/'experiments/compare_models_2026-11-26.json').read_text(encoding='utf-8'))\n"
                "cases=pd.read_csv(ROOT/'experiments/error_cases_2026-11-27_v2.csv',parse_dates=['target_date','fecha_t'])\n"
            ),
            code(
                "group_rows=[]\n"
                "for group,data in perm['feature_groups'].items():\n"
                "    m=data['mae_increase_cop_kwh']; group_rows.append({'Grupo':group,'Importancia media':m['mean'],'Desviación':m['std']})\n"
                "display(pd.DataFrame(group_rows))\n"
                "fig,ax=plt.subplots(figsize=(8,4)); g=pd.DataFrame(group_rows)\n"
                "ax.bar(g.Grupo,g['Importancia media'],yerr=g.Desviación,capsize=4,color=COLORS[:len(g)])\n"
                "ax.axhline(0,color='#333333',lw=.8); ax.set_ylabel('Aumento MAE (COP/kWh)'); plt.tight_layout(); plt.show()\n"
            ),
            markdown("La permutación usa HGB-S1 ajustado solo con TRAIN y se evalúa sobre VALIDACIÓN. "
                     "El precio-ancla sigue fijo porque se suma al cambio reconstruido."),
            code(
                "feature_rows=[]\n"
                "for group,data in perm['feature_importance'].items():\n"
                "    if not isinstance(data,dict): continue\n"
                "    for feature,values in data.items():\n"
                "        if not isinstance(values,dict) or 'mae_increase_cop_kwh' not in values: continue\n"
                "        m=values['mae_increase_cop_kwh']; feature_rows.append({'Grupo':group,'Variable':feature,'Importancia media':m['mean'],'Desviación':m['std']})\n"
                "feature_table=pd.DataFrame(feature_rows).sort_values('Importancia media',ascending=False)\n"
                "display(feature_table)\n"
                "top=feature_table.head(12)\n"
                "fig,ax=plt.subplots(figsize=(9,5)); ax.barh(top.Variable[::-1],top['Importancia media'][::-1],xerr=top.Desviación[::-1],color='#56B4E9')\n"
                "ax.set_xlabel('Aumento MAE (COP/kWh)'); plt.tight_layout(); plt.show()\n"
            ),
            markdown("Las variables individuales muestran efectos locales heterogéneos. "
                     "Su suma no debe interpretarse como contribución aditiva exacta."),
            code(
                "abl=[]\n"
                "for r in compare['results']:\n"
                "    vals=[s['validation_metrics']['mean_year_rho'] for s in r['seed_results']]\n"
                "    abl.append({'Algoritmo':r['algorithm'],'Conjunto':r['feature_set'],'ρ medio anual':np.mean(vals),'Desviación':np.std(vals,ddof=1)})\n"
                "display(pd.DataFrame(abl))\n"
            ),
            markdown("El contraste con ablación compara conjuntos completos S0/S1/S2. "
                     "La permutación mide qué variables pierden valor una vez dentro de un modelo congelado."),
            code(
                "types={1:'magnitud subestimada',2:'valor extremo',3:'reversión',4:'magnitud subestimada',5:'magnitud subestimada',6:'valor extremo',\n"
                "7:'calendario/tendencia',8:'magnitud subestimada',9:'magnitud subestimada',10:'variable faltante',11:'calendario/tendencia',12:'calendario/tendencia',\n"
                "13:'calendario/tendencia',14:'calendario/tendencia',15:'calendario/tendencia',16:'magnitud subestimada',17:'magnitud subestimada',18:'sin falla relevante',\n"
                "19:'magnitud subestimada',20:'magnitud subestimada'}\n"
                "cases['tipo']=cases.index.map(lambda i:types.get(i+1,'no clasificado'))\n"
                "display(cases[['tipo','target_date','y_real','pred_HGB-S1','abs_error_HGB-S1','tipo_dia']].sort_values('abs_error_HGB-S1',ascending=False).head(20))\n"
            ),
            code(
                "daily=pd.read_csv(ROOT/'data/interim/daily_wide.csv',usecols=['date','PPPrecBolsNaci'],parse_dates=['date']).set_index('date')\n"
                "chosen=[]\n"
                "for typ in ['valor extremo','variable faltante','calendario/tendencia','magnitud subestimada','sin falla relevante']:\n"
                "    subset=cases[cases['tipo']==typ]\n"
                "    if len(subset): chosen.append(subset.iloc[0])\n"
                "for row in chosen:\n"
                "    target=pd.Timestamp(row.target_date); dates=pd.date_range(target-pd.Timedelta(days=6),target,freq='D')\n"
                "    seq=[]\n"
                "    for d in dates:\n"
                "        seq.append(daily.loc[d,'PPPrecBolsNaci'] if d in daily.index else np.nan)\n"
                "    fig,ax=plt.subplots(figsize=(8,3)); ax.plot(dates,seq,marker='o',color='#333333',label='Secuencia real')\n"
                "    ax.scatter([target],[row['pred_HGB-S1']],color='#0072B2',s=80,label='Pronóstico HGB-S1')\n"
                "    ax.scatter([target],[row.y_real],color='#E69F00',s=60,label='Real')\n"
                "    ax.set_title(f\"Caso {row.name+1}: {row['tipo']}\"); ax.set_ylabel('COP/kWh'); ax.grid(alpha=.2); ax.legend(frameon=False)\n"
                "    plt.tight_layout(); plt.show()\n"
            ),
            markdown("Cada gráfica muestra el caso representativo seleccionado por tipo. "
                     "Las hipótesis siguen siendo limitadas por ausencia de ofertas/despacho y datos operativos."),
            code(
                "summary=pd.DataFrame([{'Tipo':'Valor extremo / evento raro','n':3,'%':15,'Hipótesis':'Saltos casi nadie anticipa'},\n"
                " {'Tipo':'Variable faltante','n':2,'%':10,'Hipótesis':'Festivo o efecto no disponible'},\n"
                " {'Tipo':'Magnitud subestimada','n':8,'%':40,'Hipótesis':'Pérdida absoluta conserva mediana'},\n"
                " {'Tipo':'Calendario/tendencia aplicado','n':6,'%':30,'Hipótesis':'Patrón no se materializa'},\n"
                " {'Tipo':'Sin falla relevante','n':1,'%':5,'Hipótesis':'Cambio pequeño'}])\n"
                "display(summary)\n"
            ),
            qa("El archivo de casos y docs/errores.md son la evidencia. "
               "Los tipos se rotulan como hipótesis, no causas probadas."),
            learned("Los errores se concentran en magnitud subestimada y aplicación incorrecta de patrones temporales. "
                    "Las variables hidrológicas y de calendario tienen mayor importancia relativa que demanda."),
        ]),
        "06_despliegue_monitoreo.ipynb": notebook("Despliegue y monitoreo — fases 5–6", [
            setup_code(),
            markdown("## Carga local sin reentrenamiento"),
            code(
                "from src.app_logic import AppLogic\n"
                "logic=AppLogic.load(ROOT)\n"
                "print('Modelo:',logic.model_card['model'],'variables:',len(logic.feature_columns))\n"
            ),
            code(
                "test=pd.read_csv(ROOT/'data/processed/test.csv')\n"
                "row=test.iloc[0].loc[logic.feature_columns]\n"
                "prediction=logic.predict_next(row)\n"
                "persistence=logic.persistence(row)\n"
                "print(f'Predicción: {prediction:.6f} COP/kWh')\n"
                "print(f'Persistencia: {persistence:.6f} COP/kWh')\n"
            ),
            code(
                "saved=pd.read_csv(ROOT/'experiments/predictions/final_test_2026-11-26.csv',usecols=['pred_HGB-S1'])['pred_HGB-S1'].to_numpy(float)\n"
                "features=test[logic.feature_columns]\n"
                "reproduced=logic.predict_frame(features)\n"
                "maxdiff=np.max(np.abs(reproduced-saved))\n"
                "print(f'Diferencia máxima 678 predicciones: {maxdiff:.12g} COP/kWh')\n"
                "print('Reproducible a 1e-9:',bool(maxdiff<=1e-9))\n"
            ),
            code(
                "pred=pd.read_csv(ROOT/'experiments/predictions/final_test_2026-11-26.csv',parse_dates=['target_date'])\n"
                "pred['error_hgb']= (pred['pred_HGB-S1']-pred.y_real).abs()\n"
                "pred['error_b1']= (pred.persistencia-pred.y_real).abs()\n"
                "pred['rho30']=pred.error_hgb.rolling(30,min_periods=30).mean()/pred.error_b1.rolling(30,min_periods=30).mean()\n"
                "fig,ax=plt.subplots(figsize=(10,4)); ax.plot(pred.target_date,pred.rho30,color='#0072B2',lw=1.5)\n"
                "ax.axhline(1,color='#333333',ls='--',label='Límite de regla ilustrativa')\n"
                "ax.set(xlabel='Fecha',ylabel='ρ rodante 30 días'); ax.legend(frameon=False); ax.grid(alpha=.2)\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("La regla «reentrenar si ρ > 1 sostenidamente» es ilustrativa y no está implementada. "
                     "Debe confirmarse con periodos fuera de prueba antes de usarse."),
            code(
                "train=pd.read_csv(ROOT/'data/processed/train.csv')\n"
                "test_features=pd.read_csv(ROOT/'data/processed/test.csv')\n"
                "key=['price_t','demand_t','aportes_ratio_t','volumen_util_t','climate_bogota_temperature_mean_t']\n"
                "def psi(ref,cur,bins=10):\n"
                "    edges=np.quantile(ref,np.linspace(0,1,bins+1)); edges[0]=-np.inf; edges[-1]=np.inf\n"
                "    a=np.histogram(ref,bins=edges)[0]/len(ref); b=np.histogram(cur,bins=edges)[0]/len(cur)\n"
                "    a=np.clip(a,1e-6,None); b=np.clip(b,1e-6,None)\n"
                "    return np.sum((b-a)*np.log(b/a))\n"
                "from scipy.stats import ks_2samp\n"
                "drift=[]\n"
                "for c in key:\n"
                "    ks=ks_2samp(train[c].dropna(),test_features[c].dropna())\n"
                "    drift.append({'Variable':c,'PSI':psi(train[c].dropna().to_numpy(),test_features[c].dropna().to_numpy()),'KS':ks.statistic,'p KS':ks.pvalue})\n"
                "display(pd.DataFrame(drift))\n"
                "fig,ax=plt.subplots(figsize=(9,4)); d=pd.DataFrame(drift); ax.barh(d.Variable,d.PSI,color='#0072B2'); ax.set_xlabel('PSI train vs. prueba')\n"
                "plt.tight_layout(); plt.show()\n"
            ),
            markdown("PSI y KS describen deriva entre TRAIN y PRUEBA en cinco variables clave. "
                     "La significación no implica automáticamente daño de desempeño."),
            code(
                "limitations=pd.DataFrame([\n"
                "['Clima ERA5','Resolución aproximada de 25 km','Revisión geográfica'],\n"
                "['XM','Rezago cercano a 7 días','Usar datos históricos/cacheados'],\n"
                "['Saltos','Calendario subestimado','Alertar y ampliar variables'],\n"
                "['Uso','No es asesoría financiera','Límite permanente'],\n"
                "['Monitoreo','Regla ilustrativa de ρ','Validar antes de automatizar']\n"
                "],columns=['Área','Limitación','Mitigación'])\n"
                "display(limitations)\n"
            ),
            qa("Se carga el artefacto existente y se leen 678 predicciones. "
               "No se ejecuta búsqueda ni entrenamiento final."),
            learned("El prototipo puede reproducir el modelo guardado sin nuevas llamadas. "
                    "Deriva, rezago y comportamiento ante saltos requieren monitoreo humano y una regla aún no activada."),
        ]),
    }
    for filename, nb in specs.items():
        nbformat.write(nb, NOTEBOOK_DIR / filename)

    kernel_python = ROOT / ".venv" / "Scripts" / "python.exe"
    subprocess.run(
        [str(kernel_python), "-m", "ipykernel", "install", "--user",
         "--name", KERNEL_NAME, "--display-name", "Proyecto IA (.venv)"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for filename in specs:
        start = time.perf_counter()
        path = NOTEBOOK_DIR / filename
        nb = nbformat.read(path, as_version=4)
        NotebookClient(
            nb,
            timeout=180,
            kernel_name=KERNEL_NAME,
            allow_errors=False,
            resources={"metadata": {"path": str(ROOT)}},
        ).execute()
        nbformat.write(nb, path)
        timings[filename] = time.perf_counter() - start
    return timings


if __name__ == "__main__":
    timings = build_notebooks()
    for name, elapsed in timings.items():
        path = NOTEBOOK_DIR / name
        print(f"{name}: {path.stat().st_size/1024:.1f} KiB; {elapsed:.1f} s")
