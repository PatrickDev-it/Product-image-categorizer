#!/usr/bin/env python3
"""
Training script for Categories model (Product Classification).

Usage:
    python scripts/train_categories.py [--epochs EPOCHS]
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import tensorflow as tf
from config import (
    CategoriesConfig, TrainingConfig, setup_logger, CATEGORIES_CLASSES
)
from src.models import create_categories_model
from src.training import create_trainer_and_train
from src.utils import set_seeds, save_class_indices

logger = setup_logger(__name__, log_file=Path('logs/categories_training.log'))


def main(epochs: int = None):
    """
    Main training function for Categories.
    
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
    logger.info("TRAINING CATEGORIES MODEL")
    logger.info("=" * 70)
    
    # Verify dataset directory
    if not CategoriesConfig.TRAIN_DIR.exists():
        logger.error(f"Training dir not found: {CategoriesConfig.TRAIN_DIR}")
        return False
    
    if not CategoriesConfig.VAL_DIR.exists():
        logger.error(f"Validation dir not found: {CategoriesConfig.VAL_DIR}")
        return False
    
    logger.info(f"Training dir: {CategoriesConfig.TRAIN_DIR}")
    logger.info(f"Validation dir: {CategoriesConfig.VAL_DIR}")
    
    # Create model
    logger.info("Creating model...")
    model = create_categories_model()
    model.summary()
    
    # Augmentation config
    augmentation_config = {
        'zoom_range': CategoriesConfig.ZOOM_RANGE,
        'width_shift': CategoriesConfig.WIDTH_SHIFT_RANGE,
        'height_shift': CategoriesConfig.HEIGHT_SHIFT_RANGE,
        'rotation_range': CategoriesConfig.ROTATION_RANGE,
        'horizontal_flip': CategoriesConfig.HORIZONTAL_FLIP
    }
    
    # Training
    logger.info("Starting training...")
    trainer, history = create_trainer_and_train(
        model=model,
        model_name='categories_classifier',
        config=CategoriesConfig,
        augmentation_config=augmentation_config,
        epochs=epochs
    )
    
    # Save class indices
    artifacts = trainer.get_artifacts()
    model_dir = Path(CategoriesConfig.MODEL_PATH).parent
    save_class_indices(
        CATEGORIES_CLASSES,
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
        description='Train Categories classification model'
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
