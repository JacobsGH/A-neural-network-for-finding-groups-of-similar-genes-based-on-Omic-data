import os
import numpy as np
import tensorflow as tf
import joblib
import json



class SystemLoader:
    def __init__(self, config):
        self.config = config
    
    def load_system(self, system_components, load_dir=None):
        """Загрузка всей системы"""
        if load_dir is None:
            load_dir = self.config.MODEL_SAVE_PATH
        
        
        print("\n=== ЗАГРУЗКА СИСТЕМЫ ===")
        print(f" Папка загрузки: {load_dir}")
        
        if not os.path.exists(load_dir):
            print(f"  Папка {load_dir} не существует")
            return False
        
        try:
            # Загрузка конфигурации
            if not self._load_config(load_dir):
                return False
            
            # Загрузка моделей
            if not self._load_models(system_components, load_dir):
                return False
            
            # Загрузка данных
            if not self._load_data(system_components, load_dir):
                return False
            
            print("  Система успешно загружена!")
            return True
            
        except Exception as e:
            print(f"  Ошибка загрузки системы: {e}")
            return False
    
    def _load_config(self, load_dir):
        """Загрузка конфигурации"""
        config_path = os.path.join(load_dir, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                saved_config = json.load(f)
            
            # Обновление конфига сохраненными значениями
            for key, value in saved_config.items():
                if hasattr(self.config, key):
                    setattr(self.config, key, value)
            
            print("     Конфигурация загружена")
            return True
        else:
            print("      Конфигурация не найдена, используются значения по умолчанию")
            return True
    
    def _load_models(self, components, load_dir):
        """Загрузка моделей нейросети"""
        autoencoder_path = os.path.join(load_dir, 'autoencoder.keras')
        encoder_path = os.path.join(load_dir, 'encoder.keras')
        
        try:
            # Загрузка моделей без компиляции для лучшей совместимости
            if os.path.exists(autoencoder_path):
                components['autoencoder'] = tf.keras.models.load_model(
                    autoencoder_path, 
                    compile=False
                )
                print("     Autoencoder загружен")
            
            if os.path.exists(encoder_path):
                components['encoder'] = tf.keras.models.load_model(
                    encoder_path, 
                    compile=False
                )
                print("     Encoder загружен")
            
            return True
            
        except Exception as e:
            print(f"     Ошибка загрузки моделей: {e}")
            return False
    
    def _load_data(self, components, load_dir):
        """Загрузка данных и препроцессора"""
        # Загрузка препроцессора
        scaler_path = os.path.join(load_dir, 'scaler.pkl')
        if os.path.exists(scaler_path):
            try:
                preprocessor = components.get('preprocessor')
                if preprocessor:
                    preprocessor.load_scaler(scaler_path)
                    print("     Препроцессор загружен")
            except Exception as e:
                print(f"     Ошибка загрузки препроцессора: {e}")
                return False
        
        # Загрузка поискового индекса
        search_index_path = os.path.join(load_dir, 'search_index.npz')
        if os.path.exists(search_index_path):
            try:
                # Добавление allow_pickle=True для загрузки объектных массивов
                search_data = np.load(search_index_path, allow_pickle=True)
                
                # Восстанавление search_engine
                from search.similarity_search import VectorSimilaritySearch
                
                search_engine = VectorSimilaritySearch(
                    components['encoder'],
                    search_data['original_vectors'],
                    search_data['vector_names'],
                    max_neighbors=self.config.MAX_NEIGHBORS,
                    default_threshold=self.config.DEFAULT_THRESHOLD
                )
                
                # Восстанавление embeddings
                search_engine.embeddings = search_data['embeddings']
                components['search_engine'] = search_engine
                
                # Загрузка векторов и имен в компоненты
                components['vectors'] = search_data['original_vectors']
                components['vector_names'] = search_data['vector_names']
                
                print("     Поисковый движок загружен")
                print(f"     Загружено векторов: {len(search_data['original_vectors'])}")
                print(f"     Загружено имен: {len(search_data['vector_names'])}")
                
            except Exception as e:
                print(f"     Ошибка загрузки поискового движка: {e}")
                return False
        
        return True
    
    def check_system_exists(self, load_dir=None):
        """Проверка существования сохраненной системы"""
        if load_dir is None:
            load_dir = self.config.MODEL_SAVE_PATH
            
        required_files = [
            'autoencoder.keras',
            'encoder.keras', 
            'search_index.npz',
            'scaler.pkl',
            'config.json'
        ]
        
        if not os.path.exists(load_dir):
            return False
        
        existing_files = []
        for file in required_files:
            if os.path.exists(os.path.join(load_dir, file)):
                existing_files.append(file)
        
        print(f" В папке {load_dir} найдено файлов: {len(existing_files)}/{len(required_files)}")
        
        # Система считается полной если есть основные файлы
        main_files = ['encoder.keras', 'search_index.npz']
        return all(os.path.exists(os.path.join(load_dir, f)) for f in main_files)