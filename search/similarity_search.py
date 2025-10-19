import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import pickle

class VectorSimilaritySearch:
    def __init__(self, encoder, vectors, vector_names, max_neighbors=100, default_threshold=0.8):
        self.encoder = encoder
        self.vector_names = vector_names
        
        # Безопасное определение параметров
        try:
            if hasattr(max_neighbors, 'MAX_NEIGHBORS'):
                actual_max_neighbors = max_neighbors.MAX_NEIGHBORS
                actual_threshold = max_neighbors.DEFAULT_THRESHOLD
            else:
                actual_max_neighbors = max_neighbors
                actual_threshold = default_threshold
        except:
            actual_max_neighbors = 100
            actual_threshold = 0.8
        
        self.max_neighbors = min(actual_max_neighbors, len(vectors))
        self.default_threshold = actual_threshold
        
        # Создание embeddings базы
        print("Создание embeddings базы...")
        self.embeddings = self._create_embeddings(vectors)
        self.original_vectors = vectors
        
        self.neighbors_index = self._build_search_index()
        print(f"Поисковый индекс создан для {len(self.embeddings)} векторов")
        
        # Анализ распределения схожестей
        self._analyze_similarity_distribution()
    
    def _create_embeddings(self, vectors, batch_size=1000):
        """Создание embeddings для всех векторов с проверкой NaN"""
        if len(vectors) <= batch_size:
            embeddings = self.encoder.predict(vectors, verbose=0)
        else:
            embeddings = []
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                batch_embeddings = self.encoder.predict(batch, verbose=0)
                embeddings.append(batch_embeddings)
            
            embeddings = np.vstack(embeddings)
        
        # Проверка на NaN
        nan_count = np.isnan(embeddings).sum()
        if nan_count > 0:
            print(f"ВНИМАНИЕ: Найдено {nan_count} NaN значений в эмбеддингах")
            print("Заменяю NaN на 0...")
            embeddings = np.nan_to_num(embeddings, nan=0.0)
        
        return embeddings

    def _build_search_index(self):
        """Построение индекса с проверкой данных"""
        # Проверяем эмбеддинги на NaN
        if np.isnan(self.embeddings).any():
            print("Очистка эмбеддингов от NaN...")
            self.embeddings = np.nan_to_num(self.embeddings, nan=0.0)
        
        neighbors_index = NearestNeighbors(
            n_neighbors=min(self.max_neighbors + 1, len(self.embeddings)),
            metric='cosine',
            algorithm='auto',
            n_jobs=-1
        )
        neighbors_index.fit(self.embeddings)
        return neighbors_index
    
    def _analyze_similarity_distribution(self):
        """Анализ распределения схожестей для настройки порогов"""
        if len(self.embeddings) > 1000:
            # Для больших datasets берем выборку
            sample_indices = np.random.choice(len(self.embeddings), 1000, replace=False)
            sample_embeddings = self.embeddings[sample_indices]
        else:
            sample_embeddings = self.embeddings
        
        similarities = cosine_similarity(sample_embeddings)
        np.fill_diagonal(similarities, -1)  # Исключаем самосхожесть
        
        flat_similarities = similarities.flatten()
        flat_similarities = flat_similarities[flat_similarities != -1]
        
        mean_sim = np.mean(flat_similarities)
        std_sim = np.std(flat_similarities)
        
        print(f"Анализ схожестей: mean={mean_sim:.4f}, std={std_sim:.4f}")
        
        # Автоматическая настройка порога если средняя схожесть слишком высокая
        if mean_sim > 0.9:
            self.default_threshold = max(0.7, self.default_threshold)
            print(f"Автоматически настроен порог: {self.default_threshold}")
    
    def find_similar_vectors(self, query_vector, top_k=None, metric='cosine', threshold=None):
        """Улучшенный поиск похожих векторов с поддержкой разных метрик"""
        if threshold is None:
            threshold = self.default_threshold
        
        if top_k is None:
            top_k = self.max_neighbors
        
        # Получение embedding запроса
        query_embedding = self.encoder.predict(query_vector.reshape(1, -1), verbose=0)
        
        if metric == 'cosine':
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        elif metric == 'euclidean':
            distances = euclidean_distances(query_embedding, self.embeddings)[0]
            similarities = 1 / (1 + distances)  # Конвертация в схожесть
        elif metric == 'combined':
            # Комбинированная метрика
            cos_sim = cosine_similarity(query_embedding, self.embeddings)[0]
            euc_dist = euclidean_distances(query_embedding, self.embeddings)[0]
            euc_sim = 1 / (1 + euc_dist)
            similarities = 0.7 * cos_sim + 0.3 * euc_sim
        else:
            similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Исключение вектора (если он в базе)
        if len(query_vector.shape) == 1 and len(query_vector) == self.original_vectors.shape[1]:
            # Поиск индекса запросного вектора в базе
            vector_diff = np.linalg.norm(self.original_vectors - query_vector, axis=1)
            min_diff_idx = np.argmin(vector_diff)
            if vector_diff[min_diff_idx] < 1e-6:  # Вектор найден в базе
                similarities[min_diff_idx] = -1
        
        # Применение порога и ограничение количества результатов
        above_threshold = similarities >= threshold
        
        if np.sum(above_threshold) == 0:
            # Если ничего не найдено, берем топ-K
            similar_indices = np.argsort(similarities)[::-1][:top_k]
            scores = similarities[similar_indices]
        else:
            # Использование значений только выше порога
            above_indices = np.where(above_threshold)[0]
            above_scores = similarities[above_indices]
            
            # Сортировка и ограничение количества
            sort_order = np.argsort(above_scores)[::-1][:top_k]
            similar_indices = above_indices[sort_order]
            scores = above_scores[sort_order]
        
        # Формирование результатов
        results = []
        for i, (idx, score) in enumerate(zip(similar_indices, scores)):
            results.append({
                'index': int(idx),
                'name': self.vector_names[idx],
                'similarity': float(score),
                'original_vector': self.original_vectors[idx],
                'rank': i + 1
            })
        
        return results, threshold
     
    def save_search_index(self, filepath='saved_models/search_index.npz'):
        """Сохранение поискового индекса и метаданных"""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        np.savez(
            filepath,
            embeddings=self.embeddings,
            vector_names=self.vector_names,
            original_vectors=self.original_vectors
        )
        
        # Сохранение метаданных
        metadata = {
            'max_neighbors': self.max_neighbors,
            'default_threshold': self.default_threshold,
            'num_vectors': len(self.embeddings),
            'embedding_dim': self.embeddings.shape[1]
        }
        
        with open(filepath.replace('.npz', '_metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"  Поисковый индекс сохранен в {filepath}")