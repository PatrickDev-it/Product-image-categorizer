#!/usr/bin/env python3
"""
Training script for Components model (UI Classification).

Usage:
    python scripts/train_components.py [--epochs EPOCHS]
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
from config import (
    ComponentsConfig, TrainingConfig, setup_logger, COMPONENTS_CLASSES
)
from src.models import create_components_model
from src.training import create_trainer_and_train
from src.utils import set_seeds, save_class_indices

logger = setup_logger(__name__, log_file=Path('logs/components_training.log'))


def main(epochs: int = None):
    """
    Main training function for Components.
    
    Args:
        epochs: Number of epochs (None = from config)
    """
    
    # Setup reproducibility
    set_seeds(TrainingConfig.SEED)
    
    # Enable GPU if available
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info(f"GPUs available: {len(gpus)}")
        except RuntimeError as e:
            logger.error(f"GPU error: {e}")
    else:
        logger.info("No GPU available, using CPU")
    
    logger.info("=" * 70)
    logger.info("TRAINING COMPONENTS MODEL")
    logger.info("=" * 70)
    
    # Verify dataset directory
    if not ComponentsConfig.TRAIN_DIR.exists():
        logger.error(f"Training dir not found: {ComponentsConfig.TRAIN_DIR}")
        return False
    
    if not ComponentsConfig.VAL_DIR.exists():
        logger.error(f"Validation dir not found: {ComponentsConfig.VAL_DIR}")
        return False
    
    logger.info(f"Training dir: {ComponentsConfig.TRAIN_DIR}")
    logger.info(f"Validation dir: {ComponentsConfig.VAL_DIR}")
    
    # Create model
    logger.info("Creating model...")
    model = create_components_model()
    model.summary()
    
    # Augmentation config
    augmentation_config = {
        'zoom_range': ComponentsConfig.ZOOM_RANGE,
        'width_shift': ComponentsConfig.WIDTH_SHIFT_RANGE,
        'height_shift': ComponentsConfig.HEIGHT_SHIFT_RANGE,
        'rotation_range': ComponentsConfig.ROTATION_RANGE,
        'horizontal_flip': ComponentsConfig.HORIZONTAL_FLIP
    }
    
    # Training
    logger.info("Starting training...")
    trainer, history = create_trainer_and_train(
        model=model,
        model_name='components_classifier',
        config=ComponentsConfig,
        augmentation_config=augmentation_config,
        epochs=epochs
    )
    
    # Save class indices
    artifacts = trainer.get_artifacts()
    model_dir = Path(ComponentsConfig.MODEL_PATH).parent
    save_class_indices(
        COMPONENTS_CLASSES,
        model_dir / 'class_indices.json'
    )
    
    logger.info("=" * 70)
    logger.info("TRAINING COMPLETED")
    logger.info("=" * 70)
    logger.info(f"Model saved in: {artifacts.get('model_path')}")
    logger.info(f"Weights saved in: {artifacts.get('weights_path')}")
    logger.info(f"History saved in: {artifacts.get('history_path')}")
    
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Components classification model'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Number of epochs'
    )
    
    args = parser.parse_args()
    
    success = main(epochs=args.epochs)
    sys.exit(0 if success else 1)
