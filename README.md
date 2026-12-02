# Predicción de Popularidad y Segmentación de Canciones en Spotify

Proyecto de Machine Learning de Spotify que **predice el porcentaje de popularidad (0-100) de una canción** a partir de sus atributos de audio y géneros, identifica candidatas al **top 20%** y **segmenta el catálogo** por perfil sonoro, para que una discográfica o plataforma priorice su inversión en promoción con datos.

El proyecto sigue la metodología **CRISP-DM** y se desarrolló en tres etapas:

| Etapa | Contenido | Notebook |
|---|---|---|
| EV1 (+ actualización EP2) | Análisis exploratorio, calidad de datos, consideraciones éticas e impacto de eliminar las canciones con popularidad 0 | `notebooks/01_analisis_spotify.ipynb` |
| EP2 | Preparación para modelar, PCA de géneros, regresión (4 modelos), clasificación top 20%, clustering y evaluación | `notebooks/02_modelamiento_spotify.ipynb` |
| **EP3** | **Optimización de hiperparámetros, técnicas de ensamble (bagging, boosting, voting, stacking), generalización con validación cruzada y selección del modelo óptimo** | `notebooks/03_optimizacion_ensambles.ipynb` |

El informe técnico completo está en [`docs/informe_tecnico.md`](docs/informe_tecnico.md).

La entrega de la EV1 (análisis exploratorio) está en su propio repositorio: https://github.com/Starlitbloom/Spotify-Tracks-Dataset

## Resultados principales

| Componente | Resultado en el conjunto de prueba |
|---|---|
| **Regresión (modelo final EP3: Gradient Boosting + PCA optimizado)** | MAE = 8,26 puntos (línea base 15,0; EP2 8,44) · R² = 0,543 |
| Priorización (top 10% del ranking del modelo) | 77,7% son realmente top 20% (3,8 veces mejor que el azar) |
| Optimización de hiperparámetros | MAE en validación cruzada: 8,85 (por defecto) → 8,58 (EP2) → 8,47 (EP3) |
| Ensambles vs. árbol individual | Bagging −7,3% · Boosting −7,6% · Voting −7,9% · Stacking −8,1% de error |
| Generalización | Validación cruzada agrupada de 5 particiones: variación del error menor a 1% entre particiones |
| Clasificación top 20% (popularidad ≥ 54) | ROC-AUC = 0,901 · Recall = 83% |
| Segmentación K-Means (k = 7) | 7 perfiles sonoros con tasas de éxito entre 2,9% y 25,1% |

Los 5 KPIs definidos se cumplen (sección 7.4 del notebook 03 y sección 3 del informe).

## Estructura del proyecto

```
Spotify-Tracks-Dataset/
│
├── data/
│   ├── raw/dataset.csv                       # dataset original sin modificar (Kaggle)
│   └── processed/canciones_procesadas.csv    # 1 fila por canción, sin ceros, con split, segmento y macro-géneros
│
├── docs/
│   └── informe_tecnico.md                    # informe técnico completo (EV1 + EP2 + EP3)
│
├── notebooks/
│   ├── 01_analisis_spotify.ipynb             # EDA (EV1) + impacto de eliminar los ceros
│   ├── 02_modelamiento_spotify.ipynb         # EP2: PCA, modelamiento y evaluación
│   └── 03_optimizacion_ensambles.ipynb       # EP3: optimización, ensambles, generalización y selección
│
├── models/
│   ├── modelo_final_ep3.joblib               # MODELO FINAL (PCA + Gradient Boosting optimizado)
│   ├── metricas_ep3.json                     # métricas, hiperparámetros, ensambles y KPIs de la EP3
│   ├── modelo_regresion_popularidad.joblib   # modelo final de la EP2
│   ├── modelo_clasificacion_top20.joblib     # clasificador top 20%
│   ├── kmeans_segmentos.joblib               # escalador + K-Means + nombres de segmentos
│   └── metricas.json                         # métricas, hiperparámetros, KPIs y macro-géneros de la EP2
│
├── images/                                   # gráficos exportados (eda_* = notebook 01, ep3_* = notebook 03)
├── README.md
└── requirements.txt
```

## Cómo ejecutar

**En local (VS Code o Jupyter):**

```bash
git clone https://github.com/fanny698/Spotify-Tracks-Dataset-EV2.git
cd Spotify-Tracks-Dataset-EV2/Spotify-Tracks-Dataset
pip install -r requirements.txt
jupyter notebook
```

Ejecutar los notebooks en orden, cada uno con *Run All*:

| Notebook | Lee | Genera | Tiempo aproximado |
|---|---|---|---|
| `01_analisis_spotify.ipynb` | `data/raw/dataset.csv` | `images/eda_*` | < 1 minuto |
| `02_modelamiento_spotify.ipynb` | `data/raw/dataset.csv` | `data/processed/`, modelos y métricas de la EP2, figuras | 5 a 9 minutos |
| `03_optimizacion_ensambles.ipynb` | `data/processed/canciones_procesadas.csv` | `models/modelo_final_ep3.joblib`, `models/metricas_ep3.json`, `images/ep3_*` | 20 a 40 minutos (según los núcleos del computador) |

El archivo `data/processed/canciones_procesadas.csv` ya viene incluido, así que el notebook 03 se puede ejecutar sin correr antes el 02.

**En Google Colab:** abrir el notebook, ejecutar todas las celdas y subir el CSV que se solicite (`dataset.csv` para los notebooks 01 y 02, `canciones_procesadas.csv` para el 03).

**Usar el modelo final sin reentrenar:**

```python
import joblib
modelo = joblib.load('models/modelo_final_ep3.joblib')
# X debe tener las 130 columnas listadas en models/metricas_ep3.json -> "features" (el PCA se aplica dentro del modelo)
popularidad_estimada = modelo.predict(X)
```

## Metodología (resumen)

1. **Una fila por canción:** las canciones repetidas por género se consolidan y sus géneros se codifican en formato *multi-hot* (114 columnas 0/1).
2. **Eliminación de ceros:** se excluyen las canciones con popularidad 0 (10,5%), que distorsionan la regresión. El notebook 01 analiza el antes y después.
3. **División 80/20 agrupada por canción** (artista + título), para que ninguna canción ni versión quede a la vez en entrenamiento y prueba.
4. **PCA de géneros:** las 114 columnas se reducen a componentes principales dentro del *pipeline* (89 en la EP2; 97 elegidas por la optimización de la EP3).
5. **EP2:** Ridge, Random Forest, Gradient Boosting y Gradient Boosting + PCA; clasificación top 20%; clustering jerárquico de géneros y K-Means de canciones.
6. **EP3 - Optimización:** configuración por defecto vs. optimizada, búsqueda por *successive halving* (`HalvingRandomSearchCV`) y curva de error por número de árboles.
7. **EP3 - Ensambles:** árbol individual vs. *bagging* (Random Forest), *boosting* (Gradient Boosting), *voting* y *stacking*.
8. **EP3 - Generalización y selección:** validación cruzada agrupada de 5 particiones, brecha entrenamiento-validación, curvas de aprendizaje y una regla de selección definida de antemano (menor error en validación; si la diferencia es menor que la variabilidad, se elige el modelo más simple).

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset), publicado en Kaggle por maharshipandya. Contiene 114.000 filas, 114 géneros y 21 columnas. Ya está incluido en `data/raw/dataset.csv`.

## Integrantes

- María Calfileo
- Stephanie Chamorro

**Asignatura:** Machine Learning
**Docente:** Victor Trigo
**Institución:** Duoc UC, 2026
