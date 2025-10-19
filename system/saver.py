import os
import numpy as np
import joblib

class SystemSaver:
    def __init__(self, config):
        self.config = config
    
    def save_system(self, system_components, save_dir=None):
        """Сохранение всей системы"""
        if save_dir is None:
            save_dir = self.config.MODEL_SAVE_PATH
        print("\n=== СОХРАНЕНИЕ СИСТЕМЫ ===")
        print(f"\n  Папка сохранения: {save_dir}")
        
        # Создание папки для сохранения
        os.makedirs(save_dir, exist_ok=True)
        
        
        try:
            # Сохранение моделей
            self._save_models(system_components, save_dir)
            
            # Сохранение данных
            self._save_data(system_components, save_dir)
            
            # Сохранение конфигурации
            self._save_config(save_dir)
            
            print("  Система полностью сохранена!")
            return True
            
        except Exception as e:
            print(f"  Ошибка сохранения системы: {e}")
            return False
    
    def _save_models(self, components, save_dir):
        """Сохранение моделей нейросети"""
        autoencoder = components.get('autoencoder')
        encoder = components.get('encoder')
        
        if autoencoder:
            autoencoder.save(os.path.join(save_dir, 'autoencoder.keras'))
            print("     Autoencoder сохранен")
        
        if encoder:
            encoder.save(os.path.join(save_dir, 'encoder.keras'))
            print("     Encoder сохранен")
    
    def _save_data(self, components, save_dir):
        """Сохранение данных и препроцессора"""
        search_engine = components.get('search_engine')
        preprocessor = components.get('preprocessor')
        vectors = components.get('vectors')
        vector_names = components.get('vector_names')
        
        # Сохранение поискового индекса
        if search_engine:
            search_engine.save_search_index(os.path.join(save_dir, 'search_index.npz'))
            print("     Поисковый индекс сохранен")
        elif vectors is not None and vector_names is not None:
            # Альтернативное сохранение если search_engine нет
            np.savez(
                os.path.join(save_dir, 'search_data.npz'),
                vectors=vectors,
                vector_names=vector_names
            )
            print("     Данные векторов сохранены")
        
        # Сохранение препроцессора
        if preprocessor:
            preprocessor.save_scaler(os.path.join(save_dir, 'scaler.pkl'))
            print("     Препроцессор сохранен")
    
    def _save_config(self, save_dir):
        """Сохранение конфигурации"""
        config_dict = {
            'INPUT_DIM': self.config.INPUT_DIM,
            'EMBEDDING_DIM': self.config.EMBEDDING_DIM,
            'EPOCHS': self.config.EPOCHS,
            'BATCH_SIZE': self.config.BATCH_SIZE,
            'MODEL_SAVE_PATH': self.config.MODEL_SAVE_PATH
        }
        
        import json
        with open(os.path.join(save_dir, 'config.json'), 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        print("     Конфигурация сохранена")