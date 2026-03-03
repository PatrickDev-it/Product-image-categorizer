"""
Common utilities and helper functions.
"""

import os
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, List, Tuple, Any
from config import setup_logger

logger = setup_logger(__name__)


class MetricsTracker:
    """Track metrics during training"""
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rate': []
        }
    
    def update(self, epoch: int, train_loss: float, train_acc: float,
               val_loss: float, val_acc: float, lr: float):
        """Update metrics for an epoch"""
        self.history['train_loss'].append(float(train_loss))
        self.history['train_accuracy'].append(float(train_acc))
        self.history['val_loss'].append(float(val_loss))
        self.history['val_accuracy'].append(float(val_acc))
        self.history['learning_rate'].append(float(lr))
    
    def save(self, path: Path):
        """Save metrics in JSON"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"Metrics saved in {path}")
    
    def load(self, path: Path):
        """Load metrics from JSON"""
        if path.exists():
            with open(path, 'r') as f:
                self.history = json.load(f)
            logger.info(f"Metrics loaded from {path}")


class ProgressTracker:
    """Track training progress"""
    
    def __init__(self, total_epochs: int):
        self.total_epochs = total_epochs
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_epoch = 0
    
    def update(self, epoch: int, val_loss: float):
        """Update progress"""
        self.current_epoch = epoch
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_epoch = epoch
    
    def get_progress_pct(self) -> float:
        """Return completion percentage"""
        return (self.current_epoch / self.total_epochs) * 100


def set_seeds(seed: int = 42):
    """
    Configure seeds for reproducibility.
    
    Args:
        seed: Seed value
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    logger.info(f"Seeds configured to {seed}")


def save_class_indices(class_indices: Dict[str, int], path: Path):
    """
    Save class->index mapping in JSON.
    
    Args:
        class_indices: Dictionary {class: index}
        path: Path for saving
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(class_indices, f, indent=2)
    logger.info(f"Class indices saved in {path}")


def load_class_indices(path: Path) -> Dict[str, int]:
    """
    Load class->index mapping from JSON.
    
    Args:
        path: Path to JSON file
    
    Returns:
        Dictionary {class: index}
    """
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    logger.warning(f"Class indices file not found: {path}")
    return {}


def create_reverse_mapping(class_indices: Dict[str, int]) -> Dict[int, str]:
    """
    Create reverse mapping index->class.
    
    Args:
        class_indices: Dictionary {class: index}
    
    Returns:
        Dictionary {index: class}
    """
    return {v: k for k, v in class_indices.items()}


@tf.function
def compute_per_class_accuracy(y_true: tf.Tensor, y_pred: tf.Tensor,
                               num_classes: int) -> tf.Tensor:
    """
    Calculate per-class accuracy.
    
    Args:
        y_true: Ground truth (one-hot encoded)
        y_pred: Predictions (logits or probabilities)
        num_classes: Number of classes
    
    Returns:
        Tensor with per-class accuracy
    """
    y_true_labels = tf.argmax(y_true, axis=1)
    y_pred_labels = tf.argmax(y_pred, axis=1)
    
    per_class_acc = []
    for class_idx in range(num_classes):
        mask = tf.equal(y_true_labels, class_idx)
        class_pred = tf.boolean_mask(y_pred_labels, mask)
        class_true = tf.boolean_mask(y_true_labels, mask)
        
        if tf.shape(class_true)[0] > 0:
            acc = tf.reduce_mean(
                tf.cast(tf.equal(class_pred, class_true), tf.float32)
            )
        else:
            acc = 0.0
        
        per_class_acc.append(acc)
    
    return tf.stack(per_class_acc)


def count_model_parameters(model: tf.keras.Model) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: Keras model
    
    Returns:
        Dictionary with counts
    """
    trainable = np.sum([tf.keras.backend.count_params(w)
                        for w in model.trainable_weights])
    non_trainable = np.sum([tf.keras.backend.count_params(w)
                            for w in model.non_trainable_weights])
    
    return {
        'trainable': int(trainable),
        'non_trainable': int(non_trainable),
        'total': int(trainable + non_trainable)
    }


def print_model_summary(model: tf.keras.Model):
    """Print model summary"""
    params = count_model_parameters(model)
    logger.info(f"Model parameters - Trainable: {params['trainable']:,} | "
                f"Non-trainable: {params['non_trainable']:,} | "
                f"Total: {params['total']:,}")
