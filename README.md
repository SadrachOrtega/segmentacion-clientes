# Segmentación de clientes para marketing (Tema 15)

Proyecto semestral de Inteligencia Artificial 2026-2, Universidad del Bío-Bío. Agrupa a los clientes de una tienda en línea según cómo compran (variables RFM: recencia, frecuencia y monto) usando K-Means, y lo compara con una segmentación RFM por cuantiles (baseline), con clustering jerárquico (Ward) y con DBSCAN. Incluye una interfaz en Streamlit que carga el modelo guardado y muestra los clusters, el perfil de cada segmento y la campaña sugerida para cada uno.

**Integrantes:** Felipe Andrés Merino Gutiérrez, Gabriel Alonso Ganga Vásquez, Sadrach Roy Ortega Torres.
**Docente:** Danelys Brito Gonzalez.

## Datos
Online Retail II, UCI Machine Learning Repository, licencia CC BY 4.0: https://archive.ics.uci.edu/dataset/502/online+retail+ii
Son 1.067.371 líneas de factura de una tienda en línea del Reino Unido, entre el 01-12-2009 y el 09-12-2011.

- `data/processed/transacciones_limpias.csv.gz` (5,4 MB): las 779.425 transacciones ya limpias (sin clientes vacíos, cancelaciones, cantidades o precios no positivos ni duplicados). Viene incluido.
- `data/processed/rfm.csv`: la tabla RFM de los 5.878 clientes. Viene incluida.
- `data/processed/clientes_info.csv`: país principal y n° de productos distintos de cada cliente. Viene incluida.
- `data/raw/online_retail_II.xlsx`: el Excel original (45 MB). **No** viene incluido: `src/datos.py` lo descarga solo desde la UCI la primera vez (necesita internet).
- `data/ejemplo_clientes.csv`: 300 clientes para probar la opción «Subir CSV propio» de la interfaz.

## Instalación

Probado con Python 3.11 y 3.14 en Windows 11.

```bash
git clone <url-del-repositorio>
cd <carpeta-del-repositorio>
python -m venv .venv
.venv\Scripts\activate             # en Linux o macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

1. Ejecutar todo el flujo (alrededor de 1 minuto; la primera vez tarda unos 3 a 4 minutos más porque descarga y lee el Excel):

```bash
cd src
python run_all.py
```

`run_all.py` ejecuta las etapas en orden, guarda la salida de cada una en `resultados/log_<etapa>.txt` y deja el modelo final en `modelos/segmentador.joblib`. Las figuras quedan en `resultados/figuras` y las tablas en `resultados/tablas`.

2. Abrir la interfaz (desde `src/`):

```bash
streamlit run app.py
```

Se abre en el navegador (http://localhost:8501). En el panel lateral se elige la fuente de datos, el periodo y el país, el algoritmo (K-Means, jerárquico o DBSCAN), k, eps y min_samples, y se presiona «Ejecutar segmentación». Las cinco pestañas muestran los datos, los clusters (con PCA), los perfiles, las campañas sugeridas (con un formulario para clasificar a un cliente nuevo) y la comparación con el baseline. Los clientes segmentados se pueden descargar en CSV.

3. Para ejecutar una etapa por separado (desde `src/`):

```bash
python datos.py             # descarga, limpieza, tabla RFM y transacciones limpias -> data/processed/
python exploracion.py       # análisis exploratorio -> resultados/figuras y resultados/tablas
python modelos.py           # baseline RFM + K-Means (codo y silueta para elegir k)
python configuraciones.py   # configuraciones de preprocesamiento, variable extra y estabilidad por semillas
python comparacion.py       # K-Means vs jerárquico (Ward) vs DBSCAN vs baseline, y convergencia
python segmentos.py         # nombres de segmentos, campañas, análisis por país y modelo guardado (joblib)
python wireframe.py         # boceto de la interfaz (Avance 1)
```

## Decisiones principales
- **Partición 60/20/20** con semilla 42: 3.526 clientes de entrenamiento, 1.176 de validación y 1.176 de prueba. El escalador y los modelos se ajustan solo con entrenamiento; k, eps, min_samples y la configuración se eligen con validación; la prueba se usa una sola vez, para el resultado final.
- **Preprocesamiento:** log1p sobre R, F y M (las tres tienen cola larga) y luego StandardScaler.
- **Modelo final:** K-Means con k = 4, n_init = 10, inicialización k-means++, max_iter = 300 y random_state = 42.
- **DBSCAN:** min_samples = 6 (el doble de las 3 variables) y eps = 0,4, elegidos con el gráfico k-distancia y un barrido en validación.

## Resultados que se deben obtener
Conjunto de prueba (1.176 clientes), archivo `resultados/tablas/comparacion_metodos.csv`:

| Técnica | Grupos | Silueta ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|---|
| Baseline RFM por cuantiles | 6 | 0,197 | 1,299 | 563,0 |
| **K-Means k = 4** | 4 | **0,352** | **0,930** | **959,4** |
| Jerárquico Ward k = 4 | 4 | 0,341 | 0,951 | 944,8 |
| DBSCAN (eps 0,4; min_samples 6) | 2 + 4,0 % ruido | 0,277 | 1,002 | 563,7 |

Segmentos del modelo final (`resultados/tablas/perfil_segmentos.csv`): VIP (1.195 clientes, 73,8 % de las ventas), Recientes poco frecuentes (1.289), En riesgo (1.417) y Perdidos (1.977). Los tiempos de ejecución pueden variar según el computador; todo lo demás debe dar exactamente igual.

## Estructura
```
data/raw/          Excel original (se descarga con datos.py)
data/processed/    transacciones limpias, rfm.csv y clientes_info.csv
modelos/           segmentador.joblib (escalador + K-Means k=4 + nombres y campañas)
src/               código (app.py es la interfaz y run_all.py ejecuta todo)
resultados/        figuras, tablas y logs de ejecución
requirements.txt   librerías necesarias
```

## Aviso
Los resultados son académicos: las campañas sugeridas son una propuesta basada en el perfil de cada grupo y no se probaron con una empresa real.


Nota: Este README.md fue elaborado con apoyo de IA (Claude) en el diseño, formalización, organización y estructuración de su contenido.
