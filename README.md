# Predicción del Fenómeno El Niño con Machine Learning

Este proyecto se enfoca en predecir el Índice del Niño Oceánico (ONI) para el mes siguiente utilizando una variedad de variables oceanográficas y atmosféricas. La solución emplea ingeniería de variables avanzada y un ensamble de modelos de machine learning para lograr pronósticos precisos.

## Estructura del Proyecto

- `data/`: Directorio para los datasets de entrada (train.csv, test.csv) y los archivos de salida.
- `notebooks/`: Análisis Exploratorio de Datos (EDA) y notebooks de experimentación.
- `src/`: Código fuente modularizado para facilitar el mantenimiento.
  - `preprocessing.py`: Carga de datos y limpieza inicial.
  - `features.py`: Pipeline de ingeniería de variables incluyendo lags y estadísticas móviles.
  - `models.py`: Definiciones de modelos y lógica del ensamble.
- `main.py`: Script de orquestación para ejecutar el pipeline completo.

## Metodología

### 1. Ingeniería de Variables (Feature Engineering)
El modelo aprovecha la naturaleza temporal del fenómeno ENSO mediante la generación de:
- Lags históricos (1, 2, 3, 6, 12 meses).
- Estadísticas móviles (media y desviación estándar).
- Codificación estacional (transformación seno/coseno de los meses).
- Interacciones entre índices climáticos (SOI, MEI, regiones del Niño).

### 2. Estrategia de Modelado
Se utiliza un enfoque de ensamble para equilibrar el sesgo y la varianza:
- Regresor Random Forest
- Regresor Gradient Boosting
- Regresión Ridge

La predicción final es un promedio ponderado de estos modelos, validado mediante `TimeSeriesSplit` para respetar el orden cronológico de los datos.

## Instalación y Uso

1. Clonar el repositorio.
2. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Colocar los archivos `train.csv` y `test.csv` en la carpeta `data/`.
4. Ejecutar el pipeline:
   ```bash
   python main.py
   ```

## Métricas
El rendimiento se evalúa utilizando el Error Cuadrático Medio de la Raíz (RMSE).
