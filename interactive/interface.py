from .search import SearchInterface
from .clustering import ClusteringAnalysis
from .analysis import EmbeddingAnalysis

class InteractiveMode:
    def __init__(self, search_engine):
        self.search_engine = search_engine
        self.search_interface = SearchInterface()
        self.clustering_analysis = ClusteringAnalysis()
        self.embedding_analysis = EmbeddingAnalysis()
    
        self.search_interface.engine = search_engine
        
        
    def run(self):
        """Запуск интерактивного режима"""
        if self.search_engine is None:
            print("Поисковая система не создана!")
            return
        
        print("\n" + "="*50)
        print("\tИНТЕРАКТИВНЫЙ РЕЖИМ")
        print("="*50)
        
        while True:
            print("\n\tДоступные действия:")
            print("\t1. Поиск похожих векторов по индексу")
            print("\t2. Поиск похожих векторов по названию") 
            print("\t3. Анализ кластеризации векторов")
            print("\t4. Анализ качества эмбеддингов")
            print("\t5. Выход")
            
            try:
                choice = input("\nВыберите действие (1-5): ").strip()
                
                if choice == '1':
                    self.search_interface.search_by_index(self.search_engine)
                elif choice == '2':
                    self.search_interface.search_by_name(self.search_engine)
                elif choice == '3':
                    self.clustering_analysis.analyze(self.search_engine)
                elif choice == '4':
                    self.embedding_analysis.analyze_quality(self.search_engine)
                elif choice == '5':
                    print("До свидания!")
                    break
                else:
                    print("Неверный выбор. Попробуйте снова.")
                    
            except KeyboardInterrupt:
                print("\nДо свидания!")
                break
            except Exception as e:
                print(f"Произошла ошибка: {e}")