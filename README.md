# Backend - Deep Learning Recaudo API

Backend desarrollado con FastAPI para el proyecto de predicción de recaudo usando modelos de Deep Learning.

## Instalación

1. Crear un entorno virtual:
```bash
python -m venv venv
```

2. Activar el entorno virtual:
- Windows: `venv\Scripts\activate`
- Linux/Mac: `source venv/bin/activate`

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

## Ejecución

```bash
python main.py
```

O usando uvicorn directamente:
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

La API estará disponible en: `http://localhost:8000`

## Documentación

Una vez ejecutando el servidor, puedes acceder a:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Endpoints

- `GET /api/data` - Obtener todos los datos del dataset
- `GET /api/data/stats` - Obtener estadísticas descriptivas
- `GET /api/data/training-test-split` - Obtener división entrenamiento/prueba
- `POST /api/models/train` - Entrenar un modelo (RNN, LSTM, GRU)
- `POST /api/models/predict` - Realizar predicciones
- `GET /api/models/{model_id}/metrics` - Obtener métricas de un modelo
- `GET /api/models` - Listar todos los modelos entrenados

## Fuente de Datos

Los datos se obtienen desde:
`https://raw.githubusercontent.com/algoritmomaestro/Proyecto_DeepLearning/refs/heads/main/datos_recaudo_total.csv`





