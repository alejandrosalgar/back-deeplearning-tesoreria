from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, List
import uvicorn

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.model_service import ModelService
from services.data_service import DataService

class TrainModelRequest(BaseModel):
    model_type: str
    look_back: int = 10
    dropout: float = 0.3
    units: List[int] = [50, 50, 50]
    epochs: int = 50
    batch_size: int = 32

class PredictRequest(BaseModel):
    model_id: str
    dates: Optional[List[str]] = None

app = FastAPI(title="Deep Learning Recaudo API", version="1.0.0")

# Configurar CORS para permitir conexiones desde Angular
# Obtener origen permitido desde variable de entorno o usar localhost por defecto
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:4200").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inicializar servicios
data_service = DataService()
model_service = ModelService()

@app.get("/")
async def root():
    return {"message": "Deep Learning Recaudo API", "version": "1.0.0"}

@app.get("/api/data")
async def get_data():
    """Obtener todos los datos del dataset"""
    try:
        data = await data_service.get_data()
        return JSONResponse(content={
            "success": True,
            "data": data,
            "total_records": len(data)
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/data/stats")
async def get_statistics():
    """Obtener estadísticas descriptivas del dataset"""
    try:
        stats = await data_service.get_statistics()
        return JSONResponse(content={
            "success": True,
            "statistics": stats
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/data/training-test-split")
async def get_training_test_split():
    """Obtener división de datos de entrenamiento y prueba"""
    try:
        split = await data_service.get_training_test_split()
        return JSONResponse(content={
            "success": True,
            "training": split["training"],
            "test": split["test"]
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/models/train")
async def train_model(request: TrainModelRequest):
    """Entrenar un modelo de deep learning"""
    try:
        if request.model_type not in ["RNN", "LSTM", "GRU"]:
            raise HTTPException(status_code=400, detail="model_type debe ser RNN, LSTM o GRU")
        
        result = await model_service.train_model(
            model_type=request.model_type,
            look_back=request.look_back,
            dropout=request.dropout,
            units=request.units,
            epochs=request.epochs,
            batch_size=request.batch_size
        )
        
        return JSONResponse(content={
            "success": True,
            "model_type": request.model_type,
            "metrics": result["metrics"],
            "model_id": result["model_id"]
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/models/predict")
async def predict(request: PredictRequest):
    """Realizar predicciones con un modelo entrenado"""
    try:
        predictions = await model_service.predict(model_id=request.model_id, dates=request.dates)
        return JSONResponse(content={
            "success": True,
            "predictions": predictions
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/models/{model_id}/metrics")
async def get_model_metrics(model_id: str):
    """Obtener métricas de un modelo específico"""
    try:
        metrics = await model_service.get_model_metrics(model_id)
        return JSONResponse(content={
            "success": True,
            "metrics": metrics
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/models")
async def list_models():
    """Listar todos los modelos entrenados"""
    try:
        models = await model_service.list_models()
        return JSONResponse(content={
            "success": True,
            "models": models
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

