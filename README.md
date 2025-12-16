# Proyecto de Predicción de Precios de Viviendas

Este proyecto implementa un modelo de Machine Learning para predecir precios de viviendas (utilizando el dataset de California Housing) y lo expone mediante una API REST construida con Flask.

## Estructura del Repositorio

- **`Predicción_de_Precios_de_Casas_Boston_Housing_Dataset.ipynb`**: Notebook (Google Colab) que contiene:
  - Carga y limpieza de datos.
  - Análisis Exploratorio de Datos (EDA).
  - Entrenamiento del modelo.
  - Evaluación y exportación del modelo.

- **`backend/`**: Carpeta que contiene el código de la API.
  - `app.py`: Aplicación Flask.
  - `requirements.txt`: Dependencias necesarias para ejecutar el backend.
  - `README.md`: Instrucciones específicas para ejecutar y desplegar la API.

- **`model/`**: Contiene los artefactos generados por el entrenamiento.
  - `housing_price_predictor.pkl`: El modelo entrenado serializado.
  - `model_metrics.json`: Métricas de rendimiento del modelo.

## Despliegue

La API está lista para ser desplegada en servicios Cloud como Render.com.
Consulte [backend/README.md](backend/README.md) para ver las instrucciones detalladas de despliegue.
