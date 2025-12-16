# Backend: API de Predicción de Precios de Casas (California Housing)

## Estructura
- `train_and_save.py`: entrena el modelo (GradientBoosting + StandardScaler) y guarda artefactos en `../model`.
- `app.py`: API Flask que carga los artefactos y expone endpoints.
- `requirements.txt`: dependencias para el backend.

## Entrenar y exportar artefactos (local o Colab)
```bash
python backend/train_and_save.py
```
Genera en `model/`:
- `housing_price_predictor.pkl`
- `model_metrics.json`

Si prefieres Colab, copia las celdas finales del notebook para guardar los archivos y descárgalos a `model/`.

## Ejecutar localmente

### Windows (PowerShell)
```powershell
pip install -r backend/requirements.txt
python backend/app.py
```

### Linux/Mac
```bash
pip install -r backend/requirements.txt
python backend/app.py
```

**Nota:** Por defecto busca el modelo en `./model/`. Si necesitas cambiar la ruta:
- Windows: `$env:MODEL_DIR = "./model"`
- Linux/Mac: `export MODEL_DIR=./model`

### Probar la API

**Windows (PowerShell):**
```powershell
curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"data":[{"MedInc":5,"HouseAge":30,"AveRooms":6,"AveBedrms":1,"Population":1500,"AveOccup":3,"Latitude":34,"Longitude":-118}]}'
```

**Linux/Mac:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"data":[{"MedInc":5,"HouseAge":30,"AveRooms":6,"AveBedrms":1,"Population":1500,"AveOccup":3,"Latitude":34,"Longitude":-118}]}'
```

**Verificar estado:**
```bash
curl http://localhost:8000/health
```

## Despliegue sugerido (Render free tier)
1) Crear repo en GitHub con esta carpeta y la carpeta `model/` con los `.pkl`/`json`.
2) En Render: **New Web Service** → conectar repo → runtime *Python 3*.
3) Comando de inicio: `gunicorn backend.app:app --bind 0.0.0.0:$PORT`.
4) Variables de entorno: `MODEL_DIR=/opt/render/project/src/model`.

## Endpoints
- `GET /health` → estado y métricas.
- `POST /predict` → body `{"data":[{features}]}`. Respuesta: `{"predictions":[...], "units":"100k USD (MedHouseVal)"}`.

