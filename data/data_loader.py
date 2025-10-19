import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

class DataLoader:
    def __init__(self, data_path=None):
        if data_path is None:
            from config.model_config import ModelConfig
            self.data_path = ModelConfig.DATA_PATH
        else:
            self.data_path = data_path
        
    def load_from_csv(self, filename):
        """Загрузка данных из CSV файла"""
        file_path = os.path.join(self.data_path, filename)
        
        print(f"Поиск файла: {file_path}")
        
        if not os.path.exists(file_path):
            os.makedirs(self.data_path, exist_ok=True)
            available_files = self._get_available_files()
            
            raise FileNotFoundError(
                f"Файл {filename} не найден в папке {self.data_path}!\n"
                f"Доступные файлы: {available_files}\n"
                f"Положите ваш CSV файл в папку: {self.data_path}"
            )
        
        print(f"Файл найден: {file_path}")
        data = pd.read_csv(file_path)
        
        return self._load_standard(data)
    
    def _get_available_files(self):
        """Получить список доступных CSV файлов"""
        if not os.path.exists(self.data_path):
            return "папка не существует"
        
        csv_files = []
        for file in os.listdir(self.data_path):
            if file.lower().endswith('.csv'):
                file_path = os.path.join(self.data_path, file)
                file_size = os.path.getsize(file_path) / (1024 * 1024)
                csv_files.append(f"{file} ({file_size:.1f} MB)")
        
        return csv_files if csv_files else "нет CSV файлов"

    def _load_standard(self, data):
        """Загрузка данных когда векторы в столбцах"""
        sample_names = data.iloc[:, 0].values
        gene_names = data.columns[1:].values
        
        expression_data = data.iloc[:, 1:].values.astype(np.float32)
        
        print(f"Количество строк: {len(sample_names)}")
        print(f"Количество столбцов: {len(gene_names)}")
        
        # Транспонируем для автоэнкодера
        vectors = expression_data.T
        
        # НОРМАЛИЗАЦИЯ
        vectors = self._normalize_data(vectors)
        
        return vectors, gene_names
    
    def _normalize_data(self, vectors):
        """Специальная нормализация"""
        print("Применение специализированной нормализации...")
        
        # Сохранение оригинальных данных для отладки
        original_min = vectors.min()
        original_max = vectors.max()
        original_mean = vectors.mean()
        original_std = vectors.std()
        
        print(f"До нормализации: min={original_min:.6f}, max={original_max:.6f}, mean={original_mean:.6f}, std={original_std:.6f}")
        
        # Проверка на NaN, Inf и отрицательные значения
        nan_count = np.isnan(vectors).sum()
        inf_count = np.isinf(vectors).sum()
        negative_count = np.sum(vectors < 0)

        if nan_count > 0:
            print(f"Найдено {nan_count} NaN значений. Заменяю на 0...")
            vectors = np.nan_to_num(vectors, nan=0.0)

        if inf_count > 0:
            print(f"Найдено {inf_count} Inf значений. Заменяю на граничные значения...")
            vectors = np.nan_to_num(vectors, posinf=original_max if original_max > 0 else 1.0, 
                                   neginf=original_min if original_min < 0 else -1.0)

        if negative_count > 0:
            print(f"Найдено {negative_count} отрицательных значений. Заменяю на 0...")
            vectors = np.where(vectors < 0, 0.0, vectors)
        
        # 1. Логарифмическое преобразование - ТОЛЬКО если данные положительные
        if vectors.min() >= 0 and vectors.max() > 1:
            print("Логарифмическое преобразование (log1p)...")
            vectors = np.log1p(vectors)
        else:
            print("Пропуск логарифмического преобразования")
         
        print("Z-score нормализация по строкам...")
        
        # Нормализуем по строкам, а не по столбцам
        sample_means = np.mean(vectors, axis=1, keepdims=True)
        sample_stds = np.std(vectors, axis=1, keepdims=True)
        
        # Защита от деления на 0
        sample_stds = np.where(sample_stds == 0, 1.0, sample_stds)
        vectors = (vectors - sample_means) / sample_stds
        
        # Статистика после нормализации
        print(f"После нормализации: min={vectors.min():.6f}, max={vectors.max():.6f}")
        
        # Проверка, что данные не все нули
        if np.all(vectors == 0):
            print("ПРЕДУПРЕЖДЕНИЕ: Все данные стали нулями после нормализации!")
            print("Использую исходные данные без нормализации")
            # Возврат исходных данных без NaN
            return np.nan_to_num(self.original_vectors, nan=0.0).astype(np.float32)
        
        return vectors.astype(np.float32)
    
    def _clean_data(self, vectors):
        """Очистка данных от нечисловых значений"""
        cleaned_vectors = []
        problematic_cells = 0
        
        for i in range(vectors.shape[0]):
            cleaned_row = []
            for j in range(vectors.shape[1]):
                try:
                    value = float(vectors[i, j])
                    cleaned_row.append(value)
                except (ValueError, TypeError):
                    cleaned_row.append(0.0)
                    problematic_cells += 1
            
            cleaned_vectors.append(cleaned_row)
        
        cleaned_vectors = np.array(cleaned_vectors, dtype=np.float32)
        print(f"Данные очищены. Заменено {problematic_cells} проблемных ячеек.")
        return cleaned_vectors
    
    def get_data_stats(self, vectors):
        """Статистика данных для адаптивной настройки"""
        stats = {
            'num_vectors': len(vectors),
            'vector_dim': vectors.shape[1],
            'data_size_mb': vectors.nbytes / (1024 * 1024),
            'mean_value': np.mean(vectors),
            'std_value': np.std(vectors),
            'min_value': np.min(vectors),
            'max_value': np.max(vectors),
            'nan_count': np.isnan(vectors).sum(),
            'zero_count': np.sum(vectors == 0)
        }
        
        print(f"\nСТАТИСТИКА ДАННЫХ:")
        print(f"   Количество векторов: {stats['num_vectors']:,}")
        print(f"   Размерность: {stats['vector_dim']}")
        print(f"   Размер в памяти: {stats['data_size_mb']:.2f} MB")
        print(f"   Среднее значение: {stats['mean_value']:.6f}")
        print(f"   Стандартное отклонение: {stats['std_value']:.6f}")
        print(f"   Минимальное значение: {stats['min_value']:.4f}")
        print(f"   Максимальное значение: {stats['max_value']:.4f}")
        print(f"   Пропущенные значения: {stats['nan_count']}")
        print(f"   Нулевые значения: {stats['zero_count']} ({stats['zero_count']/vectors.size*100:.1f}%)")
        
        # Анализ нормализации
        if abs(stats['mean_value']) < 0.01 and 0.9 < stats['std_value'] < 1.1:
            print("Среднее значение близко к 0, отклонение близко к 1 =>")
            print("   Данные успешно нормализованы (Z-score)")
        else:
            print("   Данные не полностью нормализованы")
        
        return stats