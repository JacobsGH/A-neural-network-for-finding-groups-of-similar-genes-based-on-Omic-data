import numpy as np
import json
import time
from datetime import datetime

class SystemUtils:
    @staticmethod
    def timer(func):
        """Декоратор для измерения времени выполнения"""
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            print(f"Время выполнения {func.__name__}: {end_time - start_time:.2f} секунд")
            return result
        return wrapper
    
    @staticmethod
    def save_results(similar_results, threshold, filename=None):
        """Сохранение результатов поиска в JSON"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"search_results_{timestamp}.json"
        
        results_data = {
            'timestamp': datetime.now().isoformat(),
            'threshold_used': threshold,
            'total_found': len(similar_results),
            'results': similar_results
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2, ensure_ascii=False)
        
        print(f"Результаты сохранены в {filename}")
        return filename
    
    @staticmethod
    def generate_report(search_engine, test_vectors, num_test_samples=20):
        """Генерация отчета о качестве системы"""
        print("Генерация отчета о системе...")
        
        all_similarities = []
        found_counts = []
        
        for i in range(min(num_test_samples, len(test_vectors))):
            test_vector = test_vectors[i]
            similar_results, _ = search_engine.find_similar_vectors(test_vector)
            
            similarities = [result['similarity'] for result in similar_results]
            all_similarities.extend(similarities)
            found_counts.append(len(similar_results))
        
        report = {
            'test_date': datetime.now().isoformat(),
            'test_samples': num_test_samples,
            'avg_similarity': np.mean(all_similarities),
            'median_similarity': np.median(all_similarities),
            'std_similarity': np.std(all_similarities),
            'avg_found_per_query': np.mean(found_counts),
            'median_found_per_query': np.median(found_counts),
            'total_vectors_in_system': len(search_engine.vector_names)
        }
        
        print("\n" + "="*50)
        print("ОТЧЕТ О СИСТЕМЕ ПОИСКА")
        print("="*50)
        for key, value in report.items():
            if key != 'test_date':
                print(f"{key.replace('_', ' ').title()}: {value:.4f}")
        
        return report

class VectorAnalyzer:
    @staticmethod
    def analyze_vector_stats(vectors, vector_names=None):
        """Анализ статистики векторов"""
        print("Анализ статистики векторов:")
        print(f"  Количество векторов: {len(vectors)}")
        print(f"  Размерность векторов: {vectors.shape[1]}")
        print(f"  Среднее значение: {np.mean(vectors):.6f}")
        print(f"  Стандартное отклонение: {np.std(vectors):.6f}")
        print(f"  Минимальное значение: {np.min(vectors):.6f}")
        print(f"  Максимальное значение: {np.max(vectors):.6f}")
        print(f"  Пропущенные значения: {np.isnan(vectors).sum()}")