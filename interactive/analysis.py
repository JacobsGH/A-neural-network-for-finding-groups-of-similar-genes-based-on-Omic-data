import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

class EmbeddingAnalysis:
    def analyze_quality(self, engine):
        """Анализ качества эмбеддингов"""
        if engine.embeddings is None:
            print("Эмбеддинги не загружены")
            return
        
        print("\n=== АНАЛИЗ КАЧЕСТВА ЭМБЕДДИНГОВ ===")
        
        similarities = cosine_similarity(engine.embeddings)
        np.fill_diagonal(similarities, -1)  # Исключаем диагональ
        
        flat_similarities = similarities.flatten()
        flat_similarities = flat_similarities[flat_similarities != -1]
        
        print(f"Статистика попарных схожестей:")
        print(f"  Среднее: {np.mean(flat_similarities):.4f}")
        print(f"  Медиана: {np.median(flat_similarities):.4f}")
        print(f"  STD: {np.std(flat_similarities):.4f}")
        print(f"  Min: {np.min(flat_similarities):.4f}")
        print(f"  Max: {np.max(flat_similarities):.4f}")
        
        high_sim = np.sum(flat_similarities > 0.9) / len(flat_similarities) * 100
        low_sim = np.sum(flat_similarities < 0.1) / len(flat_similarities) * 100
        
        print(f"\nРаспределение схожестей:")
        print(f"  > 0.9: {high_sim:.1f}%")
        print(f"  < 0.1: {low_sim:.1f}%")
        
        # Визуализация
        self._plot_similarity_distribution(flat_similarities)
    
    def _plot_similarity_distribution(self, similarities):
        """Построение графика распределения схожестей"""
        plt.figure(figsize=(10, 6))
        plt.hist(similarities, bins=50, alpha=0.7, edgecolor='black')
        plt.title('Распределение попарных схожестей между генами')
        plt.xlabel('Косинусная схожесть')
        plt.ylabel('Количество пар')
        plt.grid(True, alpha=0.3)
        plt.show()