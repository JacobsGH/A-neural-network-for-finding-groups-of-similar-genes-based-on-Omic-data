import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

class ModelTrainer:
    def __init__(self, model_save_path=None, config=None):
        if model_save_path is None and config is not None:
            self.model_save_path = Path(config.MODEL_SAVE_PATH)
        else:
            self.model_save_path = Path(model_save_path or 'saved_models/')
        
        self.model_save_path.mkdir(exist_ok=True)
        self.history = None
        
        print(f"Модели будут сохраняться в: {self.model_save_path.absolute()}")
    
    def train_autoencoder(self, autoencoder, vectors, validation_split=0.15, epochs=None, batch_size=None, validation_data=None):
        """Обучение autoencoder модели с улучшенными настройками"""
        
        if epochs is None:
            epochs = 300
        
        if batch_size is None:
            batch_size = 64
        
        print(f"Начало обучения на {epochs} эпох...")
        print(f"Данные: {len(vectors)} векторов, размерность: {vectors.shape[1]}")
        print(f"Batch size: {batch_size}")
        print(f"Validation split: {validation_split}")
        
        # Проверка данных на NaN
        if np.isnan(vectors).any():
            nan_count = np.isnan(vectors).sum()
            print(f"ВНИМАНИЕ: Найдено {nan_count} NaN значений в обучающих данных")
            print("Заменяю NaN на 0...")
            vectors = np.nan_to_num(vectors, nan=0.0)
        
        # Проверка данных на Inf
        if np.isinf(vectors).any():
            inf_count = np.isinf(vectors).sum()
            print(f"ВНИМАНИЕ: Найдено {inf_count} Inf значений в обучающих данных")
            print("Заменяю Inf на максимальные значения...")
            vectors = np.nan_to_num(vectors, posinf=np.finfo(np.float32).max, neginf=np.finfo(np.float32).min)
        
        # Статистика данных
        print(f"Статистика данных: min={vectors.min():.6f}, max={vectors.max():.6f}, mean={vectors.mean():.6f}")
        
        # Подготовка данных для валидации
        if validation_data is not None:
            X_val = validation_data
        else:
            from sklearn.model_selection import train_test_split
            X_train, X_val = train_test_split(
                vectors, 
                test_size=validation_split,
                random_state=42,
                shuffle=True
            )
            vectors = X_train
        
        callbacks = self._get_training_callbacks()
        
        try:
            self.history = autoencoder.fit(
                vectors, vectors,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val, X_val),
                callbacks=callbacks,
                verbose=1,
                shuffle=True
            )
            
            actual_epochs = len(self.history.history['loss'])
            final_train_loss = self.history.history['loss'][-1]
            final_val_loss = self.history.history['val_loss'][-1]
            
            print(f"Обучение завершено после {actual_epochs} эпох")
            print(f"Финальный training loss: {final_train_loss:.6f}")
            print(f"Финальный validation loss: {final_val_loss:.6f}")
            
            # Проверка на NaN в истории обучения
            if np.isnan(final_train_loss) or np.isnan(final_val_loss):
                print("ПРЕДУПРЕЖДЕНИЕ: Обнаружены NaN в метриках обучения!")
                print("Возможные причины:")
                print("1. Слишком высокий learning rate")
                print("2. Проблемы с данными")
                print("3. Слишком большие градиенты")
            
            return self.history
            
        except Exception as e:
            print(f"Ошибка во время обучения: {e}")
            raise
    
    def _get_training_callbacks(self):
        """Callback'и для обучения с улучшенными параметрами"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=30,
                restore_best_weights=True,
                min_delta=0.0001,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=15,
                min_lr=1e-6,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_save_path / 'best_autoencoder.keras'),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(self.model_save_path / 'encoder.keras'),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            tf.keras.callbacks.CSVLogger(
                str(self.model_save_path / 'training_log.csv'),
                append=True
            )
        ]
        
        return callbacks

    def plot_training_history(self, save_plot=True):
        """Визуализация процесса обучения с улучшенной информативностью"""
        if self.history is None:
            print("Нет данных истории обучения")
            return
        
        history = self.history.history
        epochs = range(1, len(history['loss']) + 1)
        
        # Определение метрик для отображения
        train_metrics = [k for k in history.keys() if not k.startswith('val_')]
        
        fig, axes = plt.subplots(1, len(train_metrics), figsize=(5 * len(train_metrics), 4))
        if len(train_metrics) == 1:
            axes = [axes]
        
        for i, metric in enumerate(train_metrics):
            ax = axes[i]
            ax.plot(epochs, history[metric], 'b-', label=f'Training {metric}', linewidth=2)
            
            val_metric = f'val_{metric}'
            if val_metric in history:
                ax.plot(epochs, history[val_metric], 'r-', label=f'Validation {metric}', linewidth=2)
            
            ax.set_title(f'Model {metric.upper()}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.upper())
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Добавление финальных значений в заголовок
            final_train = history[metric][-1]
            final_val = history.get(val_metric, [final_train])[-1]
            ax.set_title(f'{metric.upper()}\nTrain: {final_train:.4f}, Val: {final_val:.4f}')
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = self.model_save_path / 'training_history.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"График обучения сохранен: {plot_path}")
        
        plt.show()
    
    def save_training_report(self):
        """Сохранение детального отчета об обучении"""
        if self.history is None:
            return
        
        history = self.history.history
        final_epoch = len(history['loss'])
        
        # Нахождение лучшей эпохи по validation loss
        best_epoch = np.argmin(history['val_loss']) + 1
        best_val_loss = history['val_loss'][best_epoch - 1]
        
        report = f"""        ОТЧЕТ ОБ ОБУЧЕНИИ
        ОБЩАЯ ИНФОРМАЦИЯ:
        -----------------
        Общее количество эпох: {final_epoch}
        Лучшая эпоха: {best_epoch}

        ФИНАЛЬНЫЕ МЕТРИКИ:
        ------------------
        Training loss:    {history['loss'][-1]:.6f}
        Validation loss:  {history['val_loss'][-1]:.6f}

        ЛУЧШИЕ МЕТРИКИ:
        ---------------
        Лучший validation loss: {best_val_loss:.6f} (эпоха {best_epoch})

        ИСТОРИЯ ОБУЧЕНИЯ:
        -----------------
        Начальный loss:   {history['loss'][0]:.6f}
        Финальный loss:   {history['loss'][-1]:.6f}
        Улучшение:        {history['loss'][0] - history['loss'][-1]:.6f}
        """
        
        
        
        report_path = self.model_save_path / 'training_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"Отчет об обучении сохранен: {report_path}")
    
    def evaluate_model(self, autoencoder, test_data):
        """Оценка модели на тестовых данных"""
        print("Оценка модели на тестовых данных...")
        
        reconstructions = autoencoder.predict(test_data, verbose=0)
        
        # Вычисление различных метрик
        mse = np.mean((test_data - reconstructions) ** 2)
        mae = np.mean(np.abs(test_data - reconstructions))
        
        # Cosine similarity
        from sklearn.metrics.pairwise import cosine_similarity
        cos_similarities = []
        for i in range(len(test_data)):
            sim = cosine_similarity([test_data[i]], [reconstructions[i]])[0][0]
            cos_similarities.append(sim)
        avg_cos_sim = np.mean(cos_similarities)
        
        print("Результаты оценки:")
        print(f"MSE: {mse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"Average Cosine Similarity: {avg_cos_sim:.6f}")
        
        return {
            'mse': mse,
            'mae': mae,
            'cosine_similarity': avg_cos_sim
        }