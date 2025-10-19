import tensorflow as tf
from tensorflow import keras
from config.model_config import ModelConfig, DenoisingConfig

class AutoencoderBuilder:
    def __init__(self, config=None):
        self.config = config or ModelConfig()
    
    def build_autoencoder(self):
        """Построение Autoencoder"""
        encoder_input = keras.Input(shape=(self.config.INPUT_DIM,))
        
        x = self._build_encoder_layers(encoder_input)
        encoded = keras.layers.Dense(
            self.config.EMBEDDING_DIM, 
            activation='tanh',
            kernel_regularizer=keras.regularizers.l1_l2(l1=0.001, l2=0.001),
            name='bottleneck'
        )(x)
        
        # Decoder
        x = self._build_decoder_layers(encoded)
        decoded = keras.layers.Dense(
            self.config.INPUT_DIM, 
            activation='linear'
        )(x)
        
        # Модели
        autoencoder = keras.Model(encoder_input, decoded)
        encoder = keras.Model(encoder_input, encoded)
        
        # Компиляция с комбинированной функцией потерь
        autoencoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss=self._combined_loss,
            metrics=['mae', 'cosine_similarity']
        )
        
        return autoencoder, encoder
    
    def build_denoising_autoencoder(self):
        """Построение Denoising Autoencoder"""
        if not isinstance(self.config, DenoisingConfig):
            self.config = DenoisingConfig()
        
        # Входной слой с шумом
        input_layer = keras.Input(shape=(self.config.INPUT_DIM,))
        noisy_input = keras.layers.GaussianNoise(self.config.NOISE_FACTOR)(input_layer)
        
        # Encoder
        x = self._build_encoder_layers(noisy_input)
        encoded = keras.layers.Dense(
            self.config.EMBEDDING_DIM,
            activation='tanh',
            kernel_regularizer=keras.regularizers.l1_l2(l1=0.001, l2=0.001),
            name='bottleneck'
        )(x)
        
        # Decoder
        x = self._build_decoder_layers(encoded)
        decoded = keras.layers.Dense(self.config.INPUT_DIM, activation='linear')(x)
        
        # Модели
        autoencoder = keras.Model(input_layer, decoded)
        encoder = keras.Model(input_layer, encoded)
        
        autoencoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE),
            loss=self._combined_loss
        )
        
        return autoencoder, encoder
    
    def _build_encoder_layers(self, input_layer):
        """Построение слоев encoder"""
        x = input_layer
        
        for units in self.config.ENCODER_LAYERS:
            x = keras.layers.Dense(units, activation='selu')(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Dropout(self.config.DROPOUT_RATE)(x)
        
        return x
    
    def _build_decoder_layers(self, input_layer):
        """Построение слоев decoder"""
        x = input_layer
        
        for units in self.config.DECODER_LAYERS:
            x = keras.layers.Dense(units, activation='selu')(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Dropout(self.config.DROPOUT_RATE)(x)
        
        return x
    
    def _combined_loss(self, y_true, y_pred):
        """Комбинированная функция потерь для лучшей дискриминации"""
        # MSE loss для точного восстановления
        mse_loss = keras.losses.mse(y_true, y_pred)
        
        # Cosine similarity loss для сохранения структурных отношений
        cosine_loss = keras.losses.cosine_similarity(y_true, y_pred)
        
        # Конвертируем cosine similarity в distance (1 - similarity)
        cosine_distance = 1.0 + cosine_loss  # cosine_similarity [-1,1] -> distance [0,2]
        
        # Комбинация с весами
        return 0.6 * mse_loss + 0.4 * cosine_distance