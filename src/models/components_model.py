"""
CNN Model for Website Components Classification.
Input: Website screenshots
Output: Component type (captcha, filters, product, products)
"""

import tensorflow as tf
from tensorflow.keras import layers, Sequential
from src.models.base_model import BaseImageClassifier
from config import ComponentsConfig, ActivationFunctions, setup_logger

logger = setup_logger(__name__)


class ComponentsModel(BaseImageClassifier):
    """
    Specialized model for website component classification.
    
    Specific characteristics for screenshots:
    - Smaller input (400x400) for performance
    - Fewer filters compared to categories (screenshots less variable)
    - Reduced dropout (screenshots more uniform)
    - No horizontal flip in augmentation
    """
    
    def build_architecture(self) -> Sequential:
        """
        Build CNN architecture optimized for components.
        
        Design choices:
        - Lighter architecture compared to Categories
        - Optimized for website screenshots
        - BatchNormalization for stability on correlated data
        """
        
        model = Sequential([
            # Input
            layers.Input(shape=(self.img_height, self.img_width, 3)),
            
            # ===== Block 1 =====
            layers.Conv2D(
                filters=32,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv1'
            ),
            layers.BatchNormalization(momentum=ComponentsConfig.MOMENTUM),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(0.2),
            
            # ===== Block 2 =====
            layers.Conv2D(
                filters=64,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv2'
            ),
            layers.BatchNormalization(momentum=ComponentsConfig.MOMENTUM),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(0.25),
            
            # ===== Block 3 =====
            layers.Conv2D(
                filters=128,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv3'
            ),
            layers.BatchNormalization(momentum=ComponentsConfig.MOMENTUM),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(0.25),
            
            # ===== Block 4 =====
            layers.Conv2D(
                filters=256,
                kernel_size=3,
                padding='same',
                kernel_initializer='he_normal',
                name='conv4'
            ),
            layers.BatchNormalization(momentum=ComponentsConfig.MOMENTUM),
            layers.Activation('relu'),
            layers.MaxPooling2D(pool_size=2, strides=2),
            layers.Dropout(0.3),
            
            # ===== Global Pooling e Dense =====
            layers.GlobalAveragePooling2D(),
            
            layers.Dense(
                units=128,
                kernel_initializer='he_normal',
                name='dense1'
            ),
            layers.BatchNormalization(momentum=ComponentsConfig.MOMENTUM),
            layers.Activation('relu'),
            layers.Dropout(0.25),
            
            # Output
            layers.Dense(
                units=self.num_classes,
                name='predictions'
            ),
            layers.Activation(
                lambda x: ActivationFunctions.output_softmax_components(x),
                name='softmax_output'
            ),
        ], name='components_classifier')
        
        # Compilazione
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=ComponentsConfig.LEARNING_RATE,
                beta_1=0.9,
                beta_2=0.999,
                epsilon=1e-7
            ),
            loss='categorical_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy'),
            ]
        )
        
        logger.info("ComponentsModel compiled successfully")
        return model


def create_components_model() -> ComponentsModel:
    """
    Factory function to create Components model.
    
    Returns:
        ComponentsModel instance
    """
    model = ComponentsModel(
        name='components_classifier',
        img_height=ComponentsConfig.IMG_HEIGHT,
        img_width=ComponentsConfig.IMG_WIDTH,
        num_classes=ComponentsConfig.NUM_CLASSES
    )
    model.build((None, ComponentsConfig.IMG_HEIGHT,
                ComponentsConfig.IMG_WIDTH, 3))
    return model
