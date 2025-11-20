import pandas as pd
import numpy as np
from typing import Dict, List, Any
import asyncio

class DataService:
    """Servicio para manejar operaciones con los datos"""
    
    DATA_URL = "https://raw.githubusercontent.com/algoritmomaestro/Proyecto_DeepLearning/refs/heads/main/datos_recaudo_total.csv"
    
    def __init__(self):
        self._dataset = None
        self._training_set = None
        self._test_set = None
    
    async def _load_data(self):
        """Cargar datos desde GitHub"""
        if self._dataset is None:
            loop = asyncio.get_event_loop()
            self._dataset = await loop.run_in_executor(
                None,
                lambda: pd.read_csv(
                    self.DATA_URL,
                    index_col='Fecha_Hora',
                    parse_dates=['Fecha_Hora']
                )
            )
            self._dataset = self._dataset.sort_index()
    
    async def get_data(self) -> List[Dict[str, Any]]:
        """Obtener todos los datos en formato JSON"""
        await self._load_data()
        
        # Convertir a formato JSON-friendly
        data = []
        for date, row in self._dataset.iterrows():
            data.append({
                "fecha_hora": date.strftime("%Y-%m-%d %H:%M:%S"),
                "valor_pago": float(row['Valor Pago']) if pd.notna(row['Valor Pago']) else None
            })
        
        return data
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Obtener estadísticas descriptivas"""
        await self._load_data()
        
        stats = self._dataset['Valor Pago'].describe().to_dict()
        
        return {
            "count": int(stats.get('count', 0)),
            "mean": float(stats.get('mean', 0)),
            "std": float(stats.get('std', 0)),
            "min": float(stats.get('min', 0)),
            "25%": float(stats.get('25%', 0)),
            "50%": float(stats.get('50%', 0)),
            "75%": float(stats.get('75%', 0)),
            "max": float(stats.get('max', 0)),
            "missing_values": int(self._dataset['Valor Pago'].isnull().sum())
        }
    
    async def get_training_test_split(self) -> Dict[str, List[Dict[str, Any]]]:
        """Obtener división de datos de entrenamiento y prueba"""
        await self._load_data()
        
        # División: entrenamiento hasta 2022, prueba desde 2023
        training_data = self._dataset[:'2022']
        test_data = self._dataset['2023':]
        
        # Manejar valores faltantes en test
        test_data = test_data.copy()
        test_data['Valor Pago'] = test_data['Valor Pago'].fillna(self._dataset['Valor Pago'].max())
        
        training_list = []
        for date, row in training_data.iterrows():
            training_list.append({
                "fecha_hora": date.strftime("%Y-%m-%d %H:%M:%S"),
                "valor_pago": float(row['Valor Pago']) if pd.notna(row['Valor Pago']) else None
            })
        
        test_list = []
        for date, row in test_data.iterrows():
            test_list.append({
                "fecha_hora": date.strftime("%Y-%m-%d %H:%M:%S"),
                "valor_pago": float(row['Valor Pago']) if pd.notna(row['Valor Pago']) else None
            })
        
        return {
            "training": training_list,
            "test": test_list
        }
    
    def get_dataset(self) -> pd.DataFrame:
        """Obtener el dataset completo (síncrono, para uso interno)"""
        if self._dataset is None:
            self._dataset = pd.read_csv(
                self.DATA_URL,
                index_col='Fecha_Hora',
                parse_dates=['Fecha_Hora']
            )
            self._dataset = self._dataset.sort_index()
        return self._dataset
    
    def get_training_set(self) -> np.ndarray:
        """Obtener set de entrenamiento como array numpy"""
        dataset = self.get_dataset()
        training_set = dataset[:'2022'].iloc[:, 0:1].values
        return training_set
    
    def get_test_set(self) -> np.ndarray:
        """Obtener set de prueba como array numpy"""
        dataset = self.get_dataset()
        test_set = dataset['2023':].iloc[:, 0:1].values
        # Manejar valores faltantes
        test_set[np.isnan(test_set)] = dataset['Valor Pago'].max()
        return test_set





