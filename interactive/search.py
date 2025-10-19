import numpy as np

class SearchInterface:
    def search_by_index(self, engine, vector_index=None):
        """Поиск похожих векторов по индексу"""
        if engine.embeddings is None:
            print("Эмбеддинги не загружены")
            return
        
        # Если индекс не передан, запрашиваем его
        if vector_index is None:
            total_vectors = len(engine.embeddings)
            print(f"Всего векторов: {total_vectors}")
            
            try:
                index_input = input(f"Введите индекс вектора (0-{total_vectors-1}): ").strip()
                vector_index = int(index_input)
            except ValueError:
                print("Пожалуйста, введите корректное число")
                return
        
        if vector_index < 0 or vector_index >= len(engine.embeddings):
            print(f"Индекс должен быть в диапазоне 0-{len(engine.embeddings)-1}")
            return
        
        top_k = input("Сколько похожих векторов найти? (по умолчанию 5): ").strip()
        top_k = int(top_k) if top_k else 5
        
        print(f"Поиск {top_k} похожих векторов для индекса {vector_index}...")
        
        try:
            # Используем базовый метод поиска
            results, threshold = engine.find_similar_vectors(
                engine.original_vectors[vector_index], top_k=top_k
            )
            
            self._display_results(results, vector_index)
            
            # Предложение визуализации
            visualize = input("Показать визуализацию? (y/n): ").strip().lower()
            if visualize == 'y':
                from .clustering import visualize_search_results
                visualize_search_results(engine, vector_index, results)
            
        except Exception as e:
            print(f"Ошибка при поиске: {e}")
    
    def search_by_name(self, engine):
        """Поиск похожих векторов по названию с улучшенным поиском"""
        if engine.vector_names is None:
            print("Названия векторов не загружены")
            return
        
        print(f"Доступно {len(engine.vector_names)} векторов")
        print("Примеры названий:")
        for i, name in enumerate(engine.vector_names[:5]):
            print(f"  {i+1}. {name}")
        
        vector_name = input("\nВведите название вектора или его часть: ").strip().lower()
        
        if not vector_name:
            print("Название не может быть пустым")
            return
        
        # Улучшенный поиск по частичным совпадениям
        matches = []
        for i, name in enumerate(engine.vector_names):
            name_lower = name.lower()
            
            # Разные стратегии поиска
            if vector_name in name_lower:  # Частичное совпадение
                matches.append((name, i))
            elif self._fuzzy_match(vector_name, name_lower):  # Нечеткое совпадение
                matches.append((name, i))
        
        if not matches:
            print(f"Вектор с названием содержащим '{vector_name}' не найден")
            print("Попробуйте:")
            print("  - Ввести полное название")
            print("  - Использовать другую часть названия") 
            print("  - Использовать поиск по индексу")
            return
        
        # Сортировка по релевантности
        matches.sort(key=lambda x: self._calculate_relevance(vector_name, x[0].lower()))
        
        if len(matches) == 1:
            selected_name, vector_index = matches[0]
            print(f"Найден вектор: '{selected_name}' (индекс: {vector_index})")
            self.search_by_index(engine, vector_index)
        else:
            print(f"\nНайдено {len(matches)} совпадений:")
            print("(отсортированы по релевантности)")
            print("-" * 50)
            
            # Показываем топ-15 результатов
            for i, (name, idx) in enumerate(matches[:15]):
                print(f"{i+1:2}. [{idx:5}] {name}")
            
            if len(matches) > 15:
                print(f"... и еще {len(matches) - 15} результатов")
            
            print("-" * 50)
            
            try:
                choice = input("\nВыберите номер вектора (или 0 для отмены): ").strip()
                if choice == '0':
                    return
                
                selected_index = int(choice) - 1
                if 0 <= selected_index < len(matches):
                    selected_name, vector_index = matches[selected_index]
                    print(f"Выбран вектор: '{selected_name}' (индекс: {vector_index})")
                    self.search_by_index(engine, vector_index)
                else:
                    print("Неверный номер")
            except ValueError:
                print("Пожалуйста, введите корректный номер")
    
    def _fuzzy_match(self, search_term, gene_name):
        """Нечеткое сравнение названий"""
        # Простая эвристика для нечеткого поиска
        search_words = search_term.split()
        gene_words = gene_name.split()
        
        # Если все слова поиска содержатся в названии гена
        return all(any(word in gene_word for gene_word in gene_words) 
                  for word in search_words if len(word) > 2)
    
    def _calculate_relevance(self, search_term, gene_name):
        """Вычисление релевантности совпадения"""
        relevance = 0
        
        # Точное совпадение в начале названия - высший приоритет
        if gene_name.startswith(search_term):
            relevance += 100
        
        # Точное совпадение слова
        if search_term in gene_name:
            relevance += 50
        
        # Совпадение по первым буквам слов
        search_words = search_term.split()
        gene_words = gene_name.split()
        
        for search_word in search_words:
            for gene_word in gene_words:
                if gene_word.startswith(search_word):
                    relevance += 10
        
        # Длина совпадения (более длинные совпадения лучше)
        relevance += len(search_term)
        
        return -relevance  # Отрицательное для сортировки по убыванию
    
    def _display_results(self, results, query_index):
        """Отображение результатов поиска"""
        if not results:
            print("Похожих векторов не найдено")
            return
        
        # Получаем название запросного вектора
        query_name = f"Вектор {query_index}"
        if hasattr(self, 'engine') and self.engine.vector_names is not None:
            query_name = self.engine.vector_names[query_index]
        
        print(f"\nРезультаты для '{query_name}' (индекс: {query_index}):")
        print("=" * 70)
        print("Ранг | Индекс | Название" + " " * 30 + "| Схожесть")
        print("-" * 70)
        
        for i, result in enumerate(results):
            name = result.get('name', f'Вектор {result["index"]}')
            # Обрезаем длинные названия
            if len(name) > 40:
                name = name[:37] + "..."
            else:
                name = name.ljust(40)
            
            print(f"{i+1:4} | {result['index']:6} | {name} | {result['similarity']:.4f}")
        
        print("=" * 70)