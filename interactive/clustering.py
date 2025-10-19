import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

class ClusteringAnalysis:
    def analyze(self, engine):
        """Интерактивный анализ кластеризации"""
        if engine.embeddings is None:
            print("Эмбеддинги не загружены")
            return
        
        print("\n=== АНАЛИЗ КЛАСТЕРИЗАЦИИ ===")
        
        print("Доступные алгоритмы:")
        print("1. K-Means (рекомендуется)")
        print("2. DBSCAN")
        choice = input("Выберите алгоритм (1-2): ").strip()
        
        if choice == '1':
            self._perform_kmeans_clustering(engine)
        elif choice == '2':
            self._perform_dbscan_clustering(engine)
        else:
            print("Неверный выбор, используется K-Means")
            self._perform_kmeans_clustering(engine)
    
    def _perform_kmeans_clustering(self, engine):
        """Кластеризация K-Means"""
        n_clusters = input("Введите количество кластеров (по умолчанию 10): ").strip()
        n_clusters = int(n_clusters) if n_clusters else 10
        
        print(f"Выполнение K-Means кластеризации на {n_clusters} кластеров...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(engine.embeddings)
        
        # Оценка качества
        silhouette_avg = silhouette_score(engine.embeddings, clusters)
        print(f"Silhouette Score: {silhouette_avg:.4f}")
        
        # Визуализация
        self._visualize_clusters(engine, clusters, f"K-Means Clustering (k={n_clusters})")
        
        # Статистика по кластерам
        self._show_cluster_stats(engine, clusters)
        
        # Новый график распределения по кластерам
        self._plot_cluster_distribution(clusters, f"Распределение элементов по кластерам (K-Means, k={n_clusters})")
    
    def _perform_dbscan_clustering(self, engine):
        """Кластеризация DBSCAN"""
        eps = input("Введите параметр eps (по умолчанию 0.5): ").strip()
        eps = float(eps) if eps else 0.5
        
        min_samples = input("Введите min_samples (по умолчанию 5): ").strip()
        min_samples = int(min_samples) if min_samples else 5
        
        print(f"Выполнение DBSCAN кластеризации (eps={eps}, min_samples={min_samples})...")
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(engine.embeddings)
        
        # Статистика
        n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        n_noise = list(clusters).count(-1)
        
        print(f"Найдено кластеров: {n_clusters}")
        print(f"Точек шума: {n_noise}")
        
        if n_clusters > 1:
            silhouette_avg = silhouette_score(engine.embeddings, clusters)
            print(f"Silhouette Score: {silhouette_avg:.4f}")
        
        self._visualize_clusters(engine, clusters, "DBSCAN Clustering")
        self._show_cluster_stats(engine, clusters)
        self._plot_cluster_distribution(clusters, f"Распределение элементов по кластерам (DBSCAN)")
    
    def _visualize_clusters(self, engine, clusters, title):
        """Визуализация кластеров в 2D пространстве"""
        if engine.embeddings.shape[1] > 2:
            pca = PCA(n_components=2)
            embeddings_2d = pca.fit_transform(engine.embeddings)
            explained_var = pca.explained_variance_ratio_.sum()
            title += f" (PCA: {explained_var:.2%})"
        else:
            embeddings_2d = engine.embeddings
        
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                             c=clusters, cmap='tab20', alpha=0.7, s=30)
        plt.colorbar(scatter, label='Кластер')
        plt.title(title)
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def _plot_cluster_distribution(self, clusters, title):
        """График распределения элементов по кластерам"""
        unique_clusters, counts = np.unique(clusters, return_counts=True)
        
        # Сортировка кластеров по размеру (по убыванию)
        sorted_indices = np.argsort(counts)[::-1]
        unique_clusters = unique_clusters[sorted_indices]
        counts = counts[sorted_indices]
        
        # Создание подписей для кластеров
        labels = []
        for cluster_id in unique_clusters:
            if cluster_id == -1:
                labels.append('Шум')
            else:
                labels.append(f'Кластер {cluster_id}')
        
        # Создание цветной схемы
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))
        
        # Создание фигуры с двумя графиками
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. Столбчатая диаграмма
        bars = ax1.bar(labels, counts, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_title(f'{title}\n(столбчатая диаграмма)')
        ax1.set_xlabel('Кластеры')
        ax1.set_ylabel('Количество элементов')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Добавление значений на столбцы
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{count}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Круговая диаграмма
        # Ограничение для читаемости (объединение маленьких кластеров в один сектор)
        if len(counts) > 10:
            top_n = 10
            other_count = sum(counts[top_n:])
            pie_counts = list(counts[:top_n]) + [other_count]
            pie_labels = list(labels[:top_n]) + [f'Остальные\n({len(counts)-top_n} кластеров)']
            explode = [0.1] + [0] * (len(pie_counts) - 1)  # Выделяем первый сегмент
        else:
            pie_counts = counts
            pie_labels = labels
            explode = [0.1] + [0] * (len(pie_counts) - 1)
        
        wedges, texts, autotexts = ax2.pie(pie_counts, labels=pie_labels, autopct='%1.1f%%',
                                          startangle=90, colors=plt.cm.tab20(np.linspace(0, 1, len(pie_counts))),
                                          explode=explode, shadow=True)
        
        # Улучшение читаемости текста
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        for text in texts:
            text.set_fontsize(9)
        
        ax2.set_title(f'{title}\n(круговая диаграмма)')
        
        # Общая статистика
        total_elements = len(clusters)
        noise_count = np.sum(clusters == -1) if -1 in clusters else 0
        avg_cluster_size = np.mean(counts)
        std_cluster_size = np.std(counts)
        
        # Добавление текстовой информации
        stats_text = f"Общая статистика:\n"
        stats_text += f"Всего элементов: {total_elements:,}\n"
        stats_text += f"Количество кластеров: {len(unique_clusters)}\n"
        if noise_count > 0:
            stats_text += f"Элементов шума: {noise_count} ({noise_count/total_elements*100:.1f}%)\n"
        stats_text += f"Средний размер кластера: {avg_cluster_size:.1f}\n"
        stats_text += f"Стандартное отклонение: {std_cluster_size:.1f}"
        
        fig.text(0.02, 0.02, stats_text, fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        plt.show()
        
        # Дополнительная информация в консоли
        print(f"\n  ДЕТАЛЬНАЯ СТАТИСТИКА КЛАСТЕРОВ:")
        print(f"Всего элементов: {total_elements:,}")
        print(f"Количество кластеров: {len(unique_clusters)}")
        if noise_count > 0:
            print(f"Элементов шума: {noise_count} ({noise_count/total_elements*100:.1f}%)")
        print(f"Средний размер кластера: {avg_cluster_size:.1f}")
        print(f"Стандартное отклонение размера: {std_cluster_size:.1f}")
        print(f"Минимальный размер кластера: {np.min(counts)}")
        print(f"Максимальный размер кластера: {np.max(counts)}")
    
    def _show_cluster_stats(self, engine, clusters):
        """Показать статистику по кластерам"""
        unique_clusters, counts = np.unique(clusters, return_counts=True)
        
        # Сортируем по размеру кластера (по убыванию)
        sorted_indices = np.argsort(counts)[::-1]
        unique_clusters = unique_clusters[sorted_indices]
        counts = counts[sorted_indices]
        
        print(f"\n  СТАТИСТИКА КЛАСТЕРОВ:")
        print("Кластер | Количество | % от общего")
        print("-" * 35)
        
        for cluster_id, count in zip(unique_clusters, counts):
            percentage = count / len(clusters) * 100
            cluster_label = 'Шум' if cluster_id == -1 else f'{cluster_id}'
            print(f"{cluster_label:7} | {count:10} | {percentage:8.1f}%")
        
        # Показать примеры из каждого кластера
        if hasattr(engine, 'vector_names') and engine.vector_names is not None:
            print(f"\n  ПРИМЕРЫ ИЗ КЛАСТЕРОВ:")
            for cluster_id in unique_clusters[:5]:  # Ограничение вывода (нужно сделать запрашиваемым значением)
                cluster_indices = np.where(clusters == cluster_id)[0]
                if len(cluster_indices) > 0:
                    sample_names = [engine.vector_names[i] for i in cluster_indices[:3]]
                    cluster_label = 'Шум' if cluster_id == -1 else f'Кластер {cluster_id}'
                    print(f"{cluster_label}: {', '.join(sample_names)}")

def visualize_search_results(engine, query_index, results):
    """Визуализация результатов поиска (отдельная функция)"""
    similar_indices = [result['index'] for result in results]
    scores = [result['similarity'] for result in results]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # График схожести
    positions = range(1, len(scores) + 1)
    bars = ax1.bar(positions, scores, color=plt.cm.viridis(np.linspace(0, 1, len(scores))))
    ax1.set_title('Схожесть с запросным вектором')
    ax1.set_xlabel('Ранг')
    ax1.set_ylabel('Косинусная схожесть')
    ax1.set_xticks(positions)
    
    for bar, score in zip(bars, scores):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{score:.3f}', ha='center', va='bottom')
    
    # 2D проекция
    if engine.embeddings.shape[1] > 2:
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(engine.embeddings)
    else:
        embeddings_2d = engine.embeddings
    
    # Визуализация
    all_indices = set(range(len(engine.embeddings)))
    similar_set = set(similar_indices) | {query_index}
    other_indices = list(all_indices - similar_set)
    
    if len(other_indices) > 1000:
        other_indices = np.random.choice(other_indices, 1000, replace=False)
    
    ax2.scatter(embeddings_2d[other_indices, 0], embeddings_2d[other_indices, 1],
               alpha=0.3, c='gray', s=10, label='Другие векторы')
    
    if similar_indices:
        ax2.scatter(embeddings_2d[similar_indices, 0], embeddings_2d[similar_indices, 1],
                   c=scores, cmap='viridis', s=50, label='Похожие', edgecolors='black')
    
    ax2.scatter(embeddings_2d[query_index, 0], embeddings_2d[query_index, 1],
               c='red', s=100, marker='*', label='Запрос', edgecolors='black')
    
    ax2.set_title('2D проекция эмбеддингов')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()