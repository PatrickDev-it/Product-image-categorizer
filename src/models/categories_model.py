"""
CNN Model for Product Categories Classification.
Input: E-commerce product images
Output: Product category (14 classes)
"""

import tensorflow as tf
from tensorflow.keras import layers, Sequential
from src.models.base_model import BaseImageClassifier
from config import CategoriesConfig, ActivationFunctions, setup_logger

logger = setup_logger(__name__)


class CategoriesModel(BaseImageClassifier):
    """
    Specialized model for product category classification.
    
    Architecture:
    - 4 convolutional blocks with BatchNormalization
    - Progressive dropouts for regularization
    - Global Average Pooling
    - Dense layers with custom activation
    """
    
    def build_architecture(self) -> Sequential:
        """
        Build CNN architecture optimized for categories.
        
        Design choices:
        - BatchNormalization after convolutions for stability
        - Progressive dropout (0.2 -> 0.4)
        - Leaky ReLU to avoid dying ReLU
        - Global Average Pooling for robustness
        """
        
        model = Sequential([
            # Input
            layers.Input(shape=(self.img_height, self.img_width, 3)),
            
            # ===== Block 1: Low-level features extraction =====
            layers.Conv2D(
                filters=32,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv1'
            ),
            layers.BatchNormalization(momentum=CategoriesConfig.MOMENTUM),
            layers.Activation('swish'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(CategoriesConfig.DROPOUT_RATE * 0.67),
            
            # ===== Block 2: Mid-level features =====
            layers.Conv2D(
                filters=64,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv2'
            ),
            layers.BatchNormalization(momentum=CategoriesConfig.MOMENTUM),
            layers.Activation('swish'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(CategoriesConfig.DROPOUT_RATE * 0.75),
            
            # ===== Block 3: High-level features =====
            layers.Conv2D(
                filters=128,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv3'
            ),
            layers.BatchNormalization(momentum=CategoriesConfig.MOMENTUM),
            layers.Activation('swish'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(CategoriesConfig.DROPOUT_RATE * 0.85),
            
            # ===== Block 4: Semantic features =====
            layers.Conv2D(
                filters=256,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv4'
            ),
            layers.BatchNormalization(momentum=CategoriesConfig.MOMENTUM),
            layers.Activation('swish'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(CategoriesConfig.DROPOUT_RATE),
            
            # ===== Global Pooling e Dense Layers =====
            layers.GlobalAveragePooling2D(),
            
            # Dense with dropout
            layers.Dense(
                units=256,
                kernel_initializer='he_normal',
                name='dense1'
            ),
            layers.BatchNormalization(momentum=CategoriesConfig.MOMENTUM),
            layers.Activation('swish'),
            layers.Dropout(CategoriesConfig.DROPOUT_RATE),
            
            # Output
            layers.Dense(
                units=self.num_classes,
                name='predictions'
            ),
            layers.Activation(
                lambda x: ActivationFunctions.output_softmax(x),
                name='softmax_output'
            ),
        ], name='categories_classifier')
        
        # Compilazione
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=CategoriesConfig.LEARNING_RATE,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-7
            ),
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top_3_accuracy'),
                tf.keras.metrics.TopKCategoricalAccuracy(k=5, name='top_5_accuracy'),
            ]
        )
        
        logger.info("CategoriesModel compiled successfully")
        return model


def create_categories_model() -> CategoriesModel:
    """
    Factory function to create Categories model.
    
    Returns:
        CategoriesModel instance
    """
    model = CategoriesModel(
        name='categories_classifier',
        img_height=CategoriesConfig.IMG_HEIGHT,
        img_width=CategoriesConfig.IMG_WIDTH,
        num_classes=CategoriesConfig.NUM_CLASSES
    )
    model.build((None, CategoriesConfig.IMG_HEIGHT,
                CategoriesConfig.IMG_WIDTH, 3))
    return model
