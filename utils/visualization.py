import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import umap
from sklearn.manifold import TSNE

class ResultVisualizer:
    def __init__(self):
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_similarity_results(self, search_engine, new_vector, similar_results, 
                              max_display=20):
        """Визуализация результатов поиска похожих"""
        if not similar_results:
            print("Нет похожих векторов для визуализации")
            return
        
        # Подготовка данных для графика
        names = [result['name'] for result in similar_results[:max_display]]
        similarities = [result['similarity'] for result in similar_results[:max_display]]
        ranks = [result['rank'] for result in similar_results[:max_display]]
        
        # Создание графика
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # График схожестей
        bars = ax1.barh(range(len(similarities)), similarities)
        ax1.set_yticks(range(len(names)))
        ax1.set_yticklabels(names)
        ax1.set_xlabel('Cosine Similarity')
        ax1.set_title('Схожесть с найденными векторами')
        ax1.grid(True, alpha=0.3)
        
        # Добавление значений на bars
        for i, (bar, similarity) in enumerate(zip(bars, similarities)):
            ax1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{similarity:.3f}', ha='left', va='center')
        
        # Распределение схожестей
        all_similarities = [result['similarity'] for result in similar_results]
        ax2.hist(all_similarities, bins=15, alpha=0.7, edgecolor='black')
        ax2.axvline(np.mean(all_similarities), color='red', linestyle='--', 
                   label=f'Среднее: {np.mean(all_similarities):.3f}')
        ax2.set_xlabel('Cosine Similarity')
        ax2.set_ylabel('Количество')
        ax2.set_title('Распределение схожестей')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_embeddings_2d(self, search_engine, new_vector, similar_results, 
                          method='umap', perplexity=30):
        """Визуализация embeddings в 2D пространстве"""
        
        # Подготовка данных
        all_embeddings = search_engine.embeddings
        new_embedding = search_engine.encoder.predict(
            new_vector.reshape(1, -1), verbose=0
        )
        
        combined_embeddings = np.vstack([all_embeddings, new_embedding])
        
        # Сокращение размерности
        if method == 'umap':
            reducer = umap.UMAP(n_components=2, random_state=42)
        else:  # t-SNE
            reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        
        embeddings_2d = reducer.fit_transform(combined_embeddings)
        
        # Визуализация
        plt.figure(figsize=(12, 8))
        
        # Все точки
        plt.scatter(embeddings_2d[:-1, 0], embeddings_2d[:-1, 1], 
                   alpha=0.3, c='blue', label='Все векторы', s=20)
        
        # Похожие векторы
        similar_indices = [result['index'] for result in similar_results]
        if similar_indices:
            plt.scatter(embeddings_2d[similar_indices, 0], 
                       embeddings_2d[similar_indices, 1],
                       alpha=0.8, c='red', label='Похожие векторы', s=80,
                       edgecolors='black', linewidth=1)
        
        # Новый вектор
        plt.scatter(embeddings_2d[-1, 0], embeddings_2d[-1, 1],
                   alpha=1.0, c='green', marker='*', s=300, 
                   label='Новый вектор', edgecolors='black', linewidth=2)
        
        plt.title(f'Визуализация похожих векторов в 2D пространстве ({method.upper()})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_similarity_distribution(self, search_engine, test_vectors=None, 
                                   num_samples=50):
        """Анализ распределения схожестей в системе"""
        
        if test_vectors is None:
            test_vectors = search_engine.original_vectors
        
        similarities_all = []
        
        for i in range(min(num_samples, len(test_vectors))):
            test_vector = test_vectors[i]
            similar_results, _ = search_engine.find_similar_vectors(test_vector)
            similarities = [result['similarity'] for result in similar_results]
            similarities_all.extend(similarities)
        
        plt.figure(figsize=(10, 6))
        n, bins, patches = plt.hist(similarities_all, bins=30, alpha=0.7, 
                                   edgecolor='black', density=True)
        
        plt.axvline(np.mean(similarities_all), color='red', linestyle='--',
                   label=f'Среднее: {np.mean(similarities_all):.3f}')
        plt.axvline(np.median(similarities_all), color='orange', linestyle='--',
                   label=f'Медиана: {np.median(similarities_all):.3f}')
        
        plt.title('Распределение схожестей между векторами')
        plt.xlabel('Cosine Similarity')
        plt.ylabel('Плотность вероятности')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()
        
        print(f"Статистика схожестей:")
        print(f"  Среднее: {np.mean(similarities_all):.4f}")
        print(f"  Медиана: {np.median(similarities_all):.4f}")
        print(f"  Стандартное отклонение: {np.std(similarities_all):.4f}")
        print(f"  Минимум: {np.min(similarities_all):.4f}")
        print(f"  Максимум: {np.max(similarities_all):.4f}")