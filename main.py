import sys
import os
import numpy as np


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

# Пути к модулям
sys.path.append('config')
sys.path.append('data')
sys.path.append('models')
sys.path.append('search')
sys.path.append('utils')
sys.path.append('interactive')


from data.data_loader import DataLoader
from data.preprocessor import DataPreprocessor
from models.autoencoder import AutoencoderBuilder
from models.trainer import ModelTrainer
from search.similarity_search import VectorSimilaritySearch
from utils.visualization import ResultVisualizer
from utils.helpers import SystemUtils, VectorAnalyzer
from config.model_config import DenoisingConfig

from interactive.interface import InteractiveMode


from system.saver import SystemSaver
from system.loader import SystemLoader





class VectorSimilaritySystem:
    def __init__(self, config=None):
        self.config = config or DenoisingConfig()
        
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.visualizer = ResultVisualizer()
        self.utils = SystemUtils()
        
        # Инициализация загрузчика и сохранителя
        self.system_loader = SystemLoader(self.config)
        self.system_saver = SystemSaver(self.config)
        
        # Компоненты системы
        self.autoencoder = None
        self.encoder = None
        self.search_engine = None
        self.vectors_normalized = None
        self.vector_names = None
    
    
    @SystemUtils.timer
    def load_and_preprocess_data(self):
        """Загрузка и предобработка данных"""
        print("\n=== ЗАГРУЗКА ДАННЫХ ===")
        
        # Загрузка данных
        self.vectors, self.vector_names = self.data_loader.load_from_csv(self.config.FILE_NAME)
        
        # Получание статистики по данным
        data_stats = self.data_loader.get_data_stats(self.vectors)
        
        # Автонастройка параметров модели (на данный момент слабо используется)
        self.config.auto_configure(data_stats)
        
        # Предобработка
        print("\n=== ПРЕДОБРАБОТКА ДАННЫХ ===")
        self.vectors_normalized = self.preprocessor.fit_transform(self.vectors)
        
        return self.vectors_normalized, self.vector_names    
    
    
    @SystemUtils.timer
    def build_and_train_model(self):
        """Построение и обучение модели"""
        print("\n=== ПОСТРОЕНИЕ МОДЕЛИ ===")
        
        builder = AutoencoderBuilder(self.config)
        self.autoencoder, self.encoder = builder.build_denoising_autoencoder()
        
        print("\nАрхитектура Autoencoder:")
        self.autoencoder.summary()
        
        # Обучение
        print("\n=== ОБУЧЕНИЕ МОДЕЛИ ===")
        trainer = ModelTrainer(config=self.config)
        
        # Передача параметров
        history = trainer.train_autoencoder(
            self.autoencoder, 
            self.vectors_normalized,
            validation_split=self.config.VALIDATION_SPLIT,
            epochs=self.config.EPOCHS,
            batch_size=self.config.BATCH_SIZE
        )
        
        # Визуализация
        trainer.plot_training_history()
        trainer.save_training_report()
        
        return history
    
    
    @SystemUtils.timer
    def create_search_engine(self):
        """Создание поисковой системы"""
        print("\n=== СОЗДАНИЕ ПОИСКОВОЙ СИСТЕМЫ ===")
        
        self.search_engine = VectorSimilaritySearch(
            self.encoder,
            self.vectors_normalized,
            self.vector_names,
            max_neighbors=self.config.MAX_NEIGHBORS,
            default_threshold=self.config.DEFAULT_THRESHOLD
        )
        
        return self.search_engine

        
    def interactive_search(self):
        """Интерактивный режим работы с системой"""
        interactive_mode = InteractiveMode(self.search_engine)
        interactive_mode.run()
    
    def load_system(self):
        """Загрузка системы через отдельный модуль"""
        # Создание словаря для компонентов системы
        system_components = {
            'autoencoder': self.autoencoder,
            'encoder': self.encoder,
            'preprocessor': self.preprocessor,
            'search_engine': self.search_engine,
            'vectors': self.vectors_normalized,
            'vector_names': self.vector_names
        }
        
        # Загрузка системы
        success = self.system_loader.load_system(system_components)
        
        # Если загрузка успешна => обновление компоненты в основном классе
        if success:
            self.autoencoder = system_components['autoencoder']
            self.encoder = system_components['encoder']
            self.preprocessor = system_components['preprocessor']
            self.search_engine = system_components['search_engine']
            self.vectors_normalized = system_components['vectors']
            self.vector_names = system_components['vector_names']
            print("     Компоненты системы обновлены")
        
        return success

    def system_exists(self):
        """Проверка существования сохраненной системы"""
        return self.system_loader.check_system_exists()
    
    def save_system(self):
        """Сохранение системы через отдельный модуль"""
        components = {
            'autoencoder': self.autoencoder,
            'encoder': self.encoder,
            'preprocessor': self.preprocessor,
            'search_engine': self.search_engine,
            'vectors': self.vectors_normalized,
            'vector_names': self.vector_names
        }
        
        return self.system_saver.save_system(components)
        
    def show_training_settings(self):
        """Показать настройки обучения"""
        print(f"\n  НАСТРОЙКИ ОБУЧЕНИЯ:")
        print(f"   Эпох: {self.config.EPOCHS}")
        print(f"   Batch size: {self.config.BATCH_SIZE}")
        print(f"   Размерность: {self.config.INPUT_DIM} -> {self.config.EMBEDDING_DIM}")
        print(f"   Архитектура encoder: {self.config.ENCODER_LAYERS}")
        print(f"   Архитектура decoder: {self.config.DECODER_LAYERS}")
        
    def show_project_info(self):
        """Показать информацию о путях проекта"""
        print(f" Папка проекта: {self.config.PROJECT_DIR}")
        print(f" Данные: {self.config.DATA_PATH}")
        print(f" Модели: {self.config.MODEL_SAVE_PATH}")
        print(f" Файл: {self.config.FILE_NAME}")












def main():
    """Главная функция запуска системы"""
    print("=" * 50)
    print("======================СТАРТ=======================")
    print("=" * 50)
    
    # Инициализация системы
    system = VectorSimilaritySystem()
    system.show_project_info()
    
    
    try:
        
        if system.config.USE_LOAD_DATA and system.system_exists() and system.load_system():
            print("\n Найдена сохраненная система, используем ее для обучения!")
            system.interactive_search()
        else:
            print("\n Начинаем обучение без сохраненной системы.\n")
            
            # Загрузка и обработка данных
            system.load_and_preprocess_data()
            
            # Обучение модели
            system.build_and_train_model()
            
            # Создание поисковой системы
            system.create_search_engine()
            
            # Сохранение системы
            system.save_system()
            
            # Интерактивный режим
            system.interactive_search()
        
    except Exception as e:
        print(f"  Ошибка в работе системы: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()