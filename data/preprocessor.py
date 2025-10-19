import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib

class DataPreprocessor:
    def __init__(self, method='standard'):
        self.method = method
        self.scaler = None
        self.is_fitted = False
        
    def fit_transform(self, vectors):
        """Обучение и преобразование данных"""
        if self.method == 'standard':
            self.scaler = StandardScaler()
        elif self.method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("Метод должен быть 'standard' или 'minmax'")
        
        vectors_normalized = self.scaler.fit_transform(vectors)
        self.is_fitted = True
        
        return vectors_normalized
    
    def transform(self, vectors):
        """Преобразование новых данных"""
        if not self.is_fitted:
            raise ValueError("Сначала вызовите fit_transform для обучения")
        
        return self.scaler.transform(vectors)
    
    def inverse_transform(self, vectors_normalized):
        """Обратное преобразование"""
        if not self.is_fitted:
            raise ValueError("Скалер не обучен")
        
        return self.scaler.inverse_transform(vectors_normalized)
    
    def save_scaler(self, filepath='saved_models/scaler.pkl'):
        """Сохранение обученного скалера"""
        if self.is_fitted:
            import joblib
            joblib.dump(self.scaler, filepath)
            print(f"  Скалер сохранен в {filepath}")
    
    def load_scaler(self, filepath='saved_models/scaler.pkl'):
        """Загрузка обученного скалера"""
        self.scaler = joblib.load(filepath)
        self.is_fitted = True
        print(f"Скалер загружен из {filepath}")