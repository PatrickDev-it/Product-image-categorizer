"""
Abstract base model for image classification.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional
import tensorflow as tf
from pathlib import Path
from config import setup_logger

logger = setup_logger(__name__)


class BaseImageClassifier(ABC, tf.keras.Model):
    """
    Abstract base class for CNN image classifiers.
    Implements template method pattern for training/evaluation.
    """
    
    def __init__(self, name: str, img_height: int, img_width: int,
                 num_classes: int, **kwargs):
        """
        Args:
            name: Model name
            img_height: Input height
            img_width: Input width
            num_classes: Number of classes
        """
        super().__init__(name=name, **kwargs)
        
        self.img_height = img_height
        self.img_width = img_width
        self.num_classes = num_classes
        self.model_name = name
        
        logger.info(f"Initializing {name}: "
                   f"{img_height}x{img_width}, {num_classes} classes")
    
    @abstractmethod
    def build_architecture(self) -> tf.keras.Sequential:
        """
        Build the model architecture.
        Must be implemented by subclasses.
        
        Returns:
            Compiled Keras model
        """
        pass
    
    def build(self, input_shape):
        """Build the model"""
        self.architecture = self.build_architecture()
        super().build(input_shape)
    
    def call(self, inputs, training=None):
        """Forward pass"""
        if not hasattr(self, 'architecture'):
            self.architecture = self.build_architecture()
        return self.architecture(inputs, training=training)
    
    def save_model(self, save_dir: Path):
        """
        Save the complete model.
        
        Args:
            save_dir: Directory for saving
        """
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save in format SavedModel (TensorFlow)
        model_path = save_dir / "saved_model"
        self.architecture.save(str(model_path))
        
        # Save weights in H5 (compatibility)
        weights_path = save_dir / "model_weights.h5"
        self.architecture.save_weights(str(weights_path))
        
        logger.info(f"Model saved in {save_dir}")
        return model_path, weights_path
    
    def load_weights_model(self, weights_path: Path):
        """
        Load model weights.
        
        Args:
            weights_path: Path to weights
        """
        if not hasattr(self, 'architecture'):
            self.architecture = self.build_architecture()
        
        self.architecture.load_weights(str(weights_path))
        logger.info(f"Weights loaded from {weights_path}")
    
    def get_config(self) -> dict:
        """Model configuration for serialization"""
        return {
            'name': self.model_name,
            'img_height': self.img_height,
            'img_width': self.img_width,
            'num_classes': self.num_classes
        }
    
    def summary(self):
        """Display model summary"""
        if hasattr(self, 'architecture'):
            self.architecture.summary()
        else:
            logger.warning("Architecture not yet built")
