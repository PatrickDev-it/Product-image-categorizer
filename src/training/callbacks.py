"""
Custom training callbacks for best practices.
"""

import tensorflow as tf
from pathlib import Path
from typing import Optional, Dict, Any
from config import setup_logger

logger = setup_logger(__name__)


class CustomCheckpointCallback(tf.keras.callbacks.Callback):
    """
    Save model when validation loss improves.
    Supports both SavedModel and H5.
    """
    
    def __init__(self, save_dir: Path, monitor='val_loss', mode='min',
                 save_best_only=True, verbose=1):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.verbose = verbose
        
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        if mode == 'min':
            self.best_value = float('inf')
        else:
            self.best_value = float('-inf')
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        
        if current is None:
            return
        
        should_save = False
        if self.mode == 'min':
            should_save = current < self.best_value
        else:
            should_save = current > self.best_value
        
        if should_save:
            self.best_value = current
            
            # Save model
            model_path = self.save_dir / f"best_model_epoch_{epoch:03d}.h5"
            self.model.save(str(model_path))
            
            if self.verbose:
                logger.info(f"Epoch {epoch:03d}: {self.monitor} improved to {current:.4f} "
                           f"- Model saved")
        elif self.save_best_only and self.verbose:
            logger.debug(f"Epoch {epoch:03d}: {self.monitor} not improved "
                        f"(best: {self.best_value:.4f})")


class MetricsLoggerCallback(tf.keras.callbacks.Callback):
    """
    Record custom metrics during training.
    """
    
    def __init__(self, verbose=1):
        super().__init__()
        self.verbose = verbose
        self.metrics_history = {
            'epochs': [],
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        
        self.metrics_history['epochs'].append(epoch)
        self.metrics_history['train_loss'].append(logs.get('loss', 0))
        self.metrics_history['train_acc'].append(logs.get('accuracy', 0))
        self.metrics_history['val_loss'].append(logs.get('val_loss', 0))
        self.metrics_history['val_acc'].append(logs.get('val_accuracy', 0))
        
        # Log learning rate
        if hasattr(self.model.optimizer, 'learning_rate'):
            lr = float(self.model.optimizer.learning_rate)
            self.metrics_history['learning_rate'].append(lr)
        
        if self.verbose and epoch % 5 == 0:
            logger.info(f"Epoch {epoch:3d} | "
                       f"Loss: {logs.get('loss', 0):.4f} | "
                       f"Acc: {logs.get('accuracy', 0):.4f} | "
                       f"Val Loss: {logs.get('val_loss', 0):.4f} | "
                       f"Val Acc: {logs.get('val_accuracy', 0):.4f}")
    
    def get_history(self) -> Dict[str, Any]:
        """Return metrics history"""
        return self.metrics_history


class LearningRateMonitorCallback(tf.keras.callbacks.Callback):
    """
    Monitor learning rate during training.
    """
    
    def on_epoch_end(self, epoch, logs=None):
        if hasattr(self.model.optimizer, 'learning_rate'):
            lr = float(self.model.optimizer.learning_rate)
            logger.debug(f"Epoch {epoch}: Learning Rate = {lr:.2e}")


# ===== Factory functions =====

def create_standard_callbacks(checkpoint_dir: Path,
                            early_stopping_patience: int = 15,
                            reduce_lr_patience: int = 5) -> list:
    """
    Create standard set of callbacks for training.
    
    Args:
        checkpoint_dir: Directory for checkpoints
        early_stopping_patience: Early stopping patience
        reduce_lr_patience: LR reduction patience
    
    Returns:
        List of callbacks
    """
    
    callbacks = [
        # Early stopping
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Learning rate reduction
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Custom checkpoint
        CustomCheckpointCallback(
            save_dir=checkpoint_dir,
            monitor='val_loss',
            mode='min'
        ),
        
        # Metrics logger
        MetricsLoggerCallback(verbose=1),
        
        # Learning rate monitor
        LearningRateMonitorCallback(),
        
        # TensorBoard
        tf.keras.callbacks.TensorBoard(
            log_dir=str(checkpoint_dir / 'tensorboard'),
            histogram_freq=0,
            write_graph=True
        ),
    ]
    
    logger.info(f"Callbacks created (checkpoint: {checkpoint_dir})")
    return callbacks
