"""
Main training pipeline.
Manages the entire training cycle for models.
"""

import tensorflow as tf
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import json

from config import setup_logger, TrainingConfig
from src.data import load_train_dataset, load_validation_dataset
from src.training.callbacks import create_standard_callbacks
from src.utils import print_model_summary, count_model_parameters

logger = setup_logger(__name__)


class ModelTrainer:
    """
    Generic trainer for image classification models.
    
    Responsibilities:
    - Prepare datasets
    - Configure callbacks
    - Execute training
    - Save artifacts
    """
    
    def __init__(self, model: tf.keras.Model, model_name: str,
                 config: Any):
        """
        Args:
            model: Keras model
            model_name: Model name
            config: Configuration (CategoriesConfig or ComponentsConfig)
        """
        self.model = model
        self.model_name = model_name
        self.config = config
        self.history = None
        self.training_artifacts = {}
        
        logger.info(f"Trainer initialized for {model_name}")
    
    def prepare_datasets(self, augmentation_config: Dict) -> Tuple[
        tf.data.Dataset, tf.data.Dataset, Dict]:
        """
        Prepare train and validation datasets.
        
        Args:
            augmentation_config: Augmentation configuration
        
        Returns:
            Tuple (train_ds, val_ds, class_indices)
        """
        
        logger.info(f"Loading dataset from {self.config.TRAIN_DIR}")
        
        # Training dataset
        train_ds, train_classes, _ = load_train_dataset(
            data_dir=self.config.TRAIN_DIR,
            img_height=self.config.IMG_HEIGHT,
            img_width=self.config.IMG_WIDTH,
            batch_size=self.config.BATCH_SIZE,
            augmentation_config=augmentation_config
        )
        
        # Validation dataset
        val_ds, val_classes, _ = load_validation_dataset(
            data_dir=self.config.VAL_DIR,
            img_height=self.config.IMG_HEIGHT,
            img_width=self.config.IMG_WIDTH,
            batch_size=self.config.BATCH_SIZE
        )
        
        # Verify class consistency
        if train_classes != val_classes:
            logger.warning("Train and validation classes do not match!")
        
        logger.info(f"Datasets prepared - Classes: {len(train_classes)}")
        
        return train_ds, val_ds, train_classes
    
    def train(self,
             train_ds: tf.data.Dataset,
             val_ds: tf.data.Dataset,
             callbacks: list = None,
             epochs: Optional[int] = None) -> Dict:
        """
        Execute model training.
        
        Args:
            train_ds: Training dataset
            val_ds: Validation dataset
            callbacks: List of callbacks (None = use defaults)
            epochs: Number of epochs (None = from config)
        
        Returns:
            Training history
        """
        
        if epochs is None:
            epochs = self.config.EPOCHS
        
        if callbacks is None:
            checkpoint_dir = Path(self.config.MODEL_PATH).parent
            callbacks = create_standard_callbacks(
                checkpoint_dir=checkpoint_dir,
                early_stopping_patience=TrainingConfig.EARLY_STOPPING_PATIENCE,
                reduce_lr_patience=TrainingConfig.REDUCE_LR_PATIENCE
            )
        
        # Model summary
        print_model_summary(self.model)
        
        logger.info(f"Starting training: {epochs} epochs, "
                   f"batch_size={self.config.BATCH_SIZE}")
        
        # Training
        history = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history
        logger.info("Training completed")
        
        return history.history
    
    def save_model(self, save_dir: Optional[Path] = None):
        """
        Save the model.
        
        Args:
            save_dir: Save directory (None = from config)
        """
        
        if save_dir is None:
            save_dir = Path(self.config.MODEL_PATH).parent
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # SavedModel format
        model_path = save_dir / "saved_model"
        self.model.save(str(model_path))
        logger.info(f"Model saved in {model_path}")
        
        # H5 format (compatibility)
        weights_path = save_dir / "model_weights.h5"
        self.model.save_weights(str(weights_path))
        logger.info(f"Weights saved in {weights_path}")
        
        self.training_artifacts['model_path'] = str(model_path)
        self.training_artifacts['weights_path'] = str(weights_path)
    
    def save_training_history(self, save_dir: Optional[Path] = None):
        """
        Save training history as JSON.
        
        Args:
            save_dir: Save directory
        """
        
        if self.history is None:
            logger.warning("No training history available")
            return
        
        if save_dir is None:
            save_dir = Path(self.config.MODEL_PATH).parent
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy arrays to lists
        history_dict = {}
        for key, values in self.history.history.items():
            history_dict[key] = [float(v) for v in values]
        
        history_path = save_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        logger.info(f"Training history saved in {history_path}")
        self.training_artifacts['history_path'] = str(history_path)
    
    def evaluate(self, val_ds: tf.data.Dataset) -> Dict:
        """
        Evaluate model on validation set.
        
        Args:
            val_ds: Validation dataset
        
        Returns:
            Dictionary with evaluation metrics
        """
        
        logger.info("Evaluating on validation set...")
        results = self.model.evaluate(val_ds, verbose=1)
        
        # Parse results
        metric_names = self.model.metrics_names
        eval_dict = dict(zip(metric_names, results))
        
        logger.info(f"Evaluation completed: {eval_dict}")
        
        return eval_dict
    
    def get_artifacts(self) -> Dict:
        """Return training artifacts"""
        return self.training_artifacts


# ===== Convenience functions =====

def create_trainer_and_train(model: tf.keras.Model,
                            model_name: str,
                            config: Any,
                            augmentation_config: Dict,
                            epochs: Optional[int] = None) -> Tuple[ModelTrainer, Dict]:
    """
    Create a trainer and execute training in one call.
    
    Args:
        model: Model to train
        model_name: Model name
        config: Configuration
        augmentation_config: Augmentation config
        epochs: Number of epochs
    
    Returns:
        Tuple (trainer, history)
    """
    
    # Create trainer
    trainer = ModelTrainer(model, model_name, config)
    
    # Prepare datasets
    train_ds, val_ds, class_indices = trainer.prepare_datasets(augmentation_config)
    
    # Training
    history = trainer.train(train_ds, val_ds, epochs=epochs)
    
    # Save artifacts
    trainer.save_model()
    trainer.save_training_history()
    
    # Evaluation
    eval_results = trainer.evaluate(val_ds)
    
    logger.info(f"Training completed for {model_name}")
    
    return trainer, history
