import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, GRU, SimpleRNN
import math
import uuid
import os
from typing import Dict, List, Any, Optional
import json
from datetime import datetime

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.data_service import DataService

class ModelService:
    """Servicio para manejar modelos de deep learning"""
    
    MODELS_DIR = "saved_models"
    
    def __init__(self):
        self.data_service = DataService()
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._ensure_models_dir()
    
    def _ensure_models_dir(self):
        """Asegurar que el directorio de modelos existe"""
        if not os.path.exists(self.MODELS_DIR):
            os.makedirs(self.MODELS_DIR)
    
    def _create_dataset(self, data: np.ndarray, look_back: int):
        """Crear dataset para entrenamiento de RNN"""
        X, y = [], []
        for i in range(look_back, len(data)):
            X.append(data[i-look_back:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)
    
    def _reshape_for_rnn(self, X: np.ndarray):
        """Reformatear datos para entrada de RNN"""
        return np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calcular métricas de evaluación"""
        # Métricas básicas
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        # sMAPE
        smape = np.mean(200 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))
        
        # MASE (usando naive forecast como baseline)
        naive_forecast = np.roll(y_true, 1)
        naive_forecast[0] = y_true[0]
        mae_naive = mean_absolute_error(y_true[1:], naive_forecast[1:])
        mase = mae / (mae_naive + 1e-8) if mae_naive > 0 else 0
        
        return {
            "RMSE": float(rmse),
            "MAE": float(mae),
            "MAPE": float(mape),
            "sMAPE": float(smape),
            "MASE": float(mase),
            "R2": float(r2)
        }
    
    async def train_model(
        self,
        model_type: str,
        look_back: int = 10,
        dropout: float = 0.3,
        units: List[int] = [50, 50, 50],
        epochs: int = 50,
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """Entrenar un modelo de deep learning"""
        
        # Obtener datos
        training_set = self.data_service.get_training_set()
        test_set = self.data_service.get_test_set()
        
        # Escalar datos
        training_set_scaled = self.scaler.fit_transform(training_set)
        test_set_scaled = self.scaler.transform(test_set)
        
        # Preparar datos de entrenamiento
        X_train, y_train = self._create_dataset(training_set_scaled, look_back)
        X_train = self._reshape_for_rnn(X_train)
        
        # Preparar datos de prueba
        X_test, y_test = self._create_dataset(test_set_scaled, look_back)
        X_test = self._reshape_for_rnn(X_test)
        
        # Crear modelo
        model = Sequential()
        
        # Primera capa
        if model_type == "LSTM":
            model.add(LSTM(units=units[0], return_sequences=True, input_shape=(look_back, 1)))
        elif model_type == "GRU":
            model.add(GRU(units=units[0], return_sequences=True, input_shape=(look_back, 1)))
        else:  # RNN
            model.add(SimpleRNN(units=units[0], return_sequences=True, input_shape=(look_back, 1)))
        
        model.add(Dropout(dropout))
        
        # Segunda capa
        if model_type == "LSTM":
            model.add(LSTM(units=units[1], return_sequences=True))
        elif model_type == "GRU":
            model.add(GRU(units=units[1], return_sequences=True))
        else:  # RNN
            model.add(SimpleRNN(units=units[1], return_sequences=True))
        
        model.add(Dropout(dropout))
        
        # Tercera capa
        if model_type == "LSTM":
            model.add(LSTM(units=units[2], return_sequences=False))
        elif model_type == "GRU":
            model.add(GRU(units=units[2], return_sequences=False))
        else:  # RNN
            model.add(SimpleRNN(units=units[2], return_sequences=False))
        
        model.add(Dropout(dropout))
        
        # Capa de salida
        model.add(Dense(units=1))
        
        # Compilar modelo
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        # Entrenar modelo
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            verbose=0
        )
        
        # Hacer predicciones
        train_predictions = model.predict(X_train, verbose=0)
        test_predictions = model.predict(X_test, verbose=0)
        
        # Invertir escalado
        train_predictions = self.scaler.inverse_transform(train_predictions)
        y_train_actual = self.scaler.inverse_transform(y_train.reshape(-1, 1))
        test_predictions = self.scaler.inverse_transform(test_predictions)
        y_test_actual = self.scaler.inverse_transform(y_test.reshape(-1, 1))
        
        # Calcular métricas
        train_metrics = self._calculate_metrics(y_train_actual.flatten(), train_predictions.flatten())
        test_metrics = self._calculate_metrics(y_test_actual.flatten(), test_predictions.flatten())
        
        # Guardar modelo
        model_id = str(uuid.uuid4())
        model_path = os.path.join(self.MODELS_DIR, f"{model_id}.h5")
        model.save(model_path)
        
        # Guardar metadatos
        metadata = {
            "model_id": model_id,
            "model_type": model_type,
            "look_back": look_back,
            "dropout": dropout,
            "units": units,
            "epochs": epochs,
            "batch_size": batch_size,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "created_at": datetime.now().isoformat(),
            "model_path": model_path
        }
        
        metadata_path = os.path.join(self.MODELS_DIR, f"{model_id}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return {
            "model_id": model_id,
            "metrics": {
                "training": train_metrics,
                "test": test_metrics
            }
        }
    
    async def predict(self, model_id: str, dates: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Realizar predicciones con un modelo entrenado"""
        # Cargar modelo y metadatos
        metadata_path = os.path.join(self.MODELS_DIR, f"{model_id}_metadata.json")
        if not os.path.exists(metadata_path):
            raise ValueError(f"Modelo {model_id} no encontrado")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        from tensorflow.keras.models import load_model
        model = load_model(metadata["model_path"])
        
        # Obtener datos
        dataset = self.data_service.get_dataset()
        look_back = metadata["look_back"]
        
        # Si no se especifican fechas, usar datos de prueba
        if dates is None:
            test_set = self.data_service.get_test_set()
            test_set_scaled = self.scaler.fit_transform(test_set)
            X_test, _ = self._create_dataset(test_set_scaled, look_back)
            X_test = self._reshape_for_rnn(X_test)
            
            predictions_scaled = model.predict(X_test, verbose=0)
            predictions = self.scaler.inverse_transform(predictions_scaled)
            
            # Obtener fechas correspondientes
            test_dates = dataset['2023':].index[look_back:]
            results = []
            for i, date in enumerate(test_dates):
                results.append({
                    "fecha_hora": date.strftime("%Y-%m-%d %H:%M:%S"),
                    "prediccion": float(predictions[i][0])
                })
            return results
        else:
            # Implementar predicción para fechas específicas
            # Por ahora, retornar predicciones de prueba
            return await self.predict(model_id, None)
    
    async def get_model_metrics(self, model_id: str) -> Dict[str, Any]:
        """Obtener métricas de un modelo"""
        metadata_path = os.path.join(self.MODELS_DIR, f"{model_id}_metadata.json")
        if not os.path.exists(metadata_path):
            raise ValueError(f"Modelo {model_id} no encontrado")
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        return {
            "model_id": metadata["model_id"],
            "model_type": metadata["model_type"],
            "train_metrics": metadata["train_metrics"],
            "test_metrics": metadata["test_metrics"],
            "created_at": metadata["created_at"]
        }
    
    async def list_models(self) -> List[Dict[str, Any]]:
        """Listar todos los modelos entrenados"""
        models = []
        if os.path.exists(self.MODELS_DIR):
            for filename in os.listdir(self.MODELS_DIR):
                if filename.endswith("_metadata.json"):
                    model_id = filename.replace("_metadata.json", "")
                    try:
                        metrics = await self.get_model_metrics(model_id)
                        models.append({
                            "model_id": metrics["model_id"],
                            "model_type": metrics["model_type"],
                            "created_at": metrics["created_at"],
                            "test_metrics": metrics["test_metrics"]
                        })
                    except:
                        continue
        return models

