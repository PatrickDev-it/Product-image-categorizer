"""
Data loading and preprocessing pipeline.
"""

import tensorflow as tf
from pathlib import Path
from typing import Tuple, Dict
from config import setup_logger

logger = setup_logger(__name__)


class ImageDataLoader:
    """
    Loader for image datasets with support for:
    - Data augmentation
    - Preprocessing
    - Train/validation split
    """
    
    def __init__(self, img_height: int, img_width: int, batch_size: int = 32):
        """
        Args:
            img_height: Target image height
            img_width: Target image width
            batch_size: Batch size
        """
        self.img_height = img_height
        self.img_width = img_width
        self.batch_size = batch_size
        self.class_indices = {}
    
    def create_augmentation_pipeline(self,
                                     zoom_range: float = 0.15,
                                     width_shift: float = 0.1,
                                     height_shift: float = 0.1,
                                     rotation_range: int = 20,
                                     horizontal_flip: bool = True) -> tf.keras.Sequential:
        """
        Create augmentation pipeline.
        
        Args:
            zoom_range: Random zoom range
            width_shift: Random width shift
            height_shift: Random height shift
            rotation_range: Random rotation
            horizontal_flip: Enable horizontal flip
        
        Returns:
            Augmentation Sequential model
        """
        
        augmentation_layers = [
            tf.keras.layers.RandomZoom(zoom_range),
            tf.keras.layers.RandomTranslation(width_shift, height_shift),
            tf.keras.layers.RandomRotation(rotation_range / 360.0),
        ]
        
        if horizontal_flip:
            augmentation_layers.append(
                tf.keras.layers.RandomFlip(mode='horizontal')
            )
        
        # Normalization
        augmentation_layers.append(
            tf.keras.layers.Rescaling(1./255)
        )
        
        pipeline = tf.keras.Sequential(augmentation_layers)
        logger.info("Augmentation pipeline created")
        return pipeline
    
    def load_from_directory(self,
                           data_dir: Path,
                           is_training: bool = True,
                           augmentation_config: Dict = None) -> Tuple[tf.data.Dataset, Dict[str, int]]:
        """
        Load dataset from directory.
        
        Expected structure:
        data_dir/
            class1/
                image1.jpg
                image2.jpg
            class2/
                image1.jpg
        
        Args:
            data_dir: Path to directory
            is_training: If True, apply augmentation
            augmentation_config: Augmentation configuration (dict)
        
        Returns:
            Tuple (dataset, class_indices)
        """
        
        if not data_dir.exists():
            raise ValueError(f"Directory not found: {data_dir}")
        
        # Load images from directory
        dataset = tf.keras.preprocessing.image_dataset_from_directory(
            directory=str(data_dir),
            labels='inferred',
            label_mode='categorical',
            class_names=None,
            color_mode='rgb',
            batch_size=self.batch_size,
            image_size=(self.img_height, self.img_width),
            shuffle=is_training,
            seed=42,
            validation_split=None,
            subset=None,
            interpolation='bilinear',
        )
        
        # Extract class indices
        self.class_indices = dict(
            zip(dataset.class_names, range(len(dataset.class_names)))
        )
        
        logger.info(f"Dataset loaded from {data_dir}")
        logger.info(f"Classes: {list(self.class_indices.keys())}")
        
        # Apply augmentation if training
        if is_training and augmentation_config:
            augmentation = self.create_augmentation_pipeline(**augmentation_config)
            dataset = dataset.map(
                lambda x, y: (augmentation(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            logger.info("Augmentation applied to training set")
        else:
            # Only normalization for validation
            dataset = dataset.map(
                lambda x, y: (x / 255.0, y),
                num_parallel_calls=tf.data.AUTOTUNE
            )
        
        # Optimizations
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        dataset = dataset.cache()
        
        return dataset, self.class_indices
    
    def get_class_indices(self) -> Dict[str, int]:
        """Return class indices"""
        return self.class_indices
    
    def get_num_batches(self, dataset: tf.data.Dataset) -> int:
        """Calculate number of batches in dataset"""
        return len(list(dataset))


# ===== Convenience functions =====

def load_train_dataset(data_dir: Path,
                       img_height: int,
                       img_width: int,
                       batch_size: int,
                       augmentation_config: Dict = None) -> Tuple[tf.data.Dataset, Dict]:  
    """
    Load training dataset with augmentation.
    
    Args:
        data_dir: Path to data
        img_height: Image height
        img_width: Image width
        batch_size: Batch size
        augmentation_config: Augmentation config
    
    Returns:
        Tuple (dataset, class_indices, loader)
    """
    loader = ImageDataLoader(img_height, img_width, batch_size)
    dataset, class_indices = loader.load_from_directory(
        data_dir,
        is_training=True,
        augmentation_config=augmentation_config
    )
    return dataset, class_indices, loader


def load_validation_dataset(data_dir: Path,
                            img_height: int,
                            img_width: int,
                            batch_size: int) -> Tuple[tf.data.Dataset, Dict]:
    """
    Load validation dataset without augmentation.
    
    Args:
        data_dir: Path to data
        img_height: Image height
        img_width: Image width
        batch_size: Batch size
    
    Returns:
        Tuple (dataset, class_indices, loader)
    """
    loader = ImageDataLoader(img_height, img_width, batch_size)
    dataset, class_indices = loader.load_from_directory(
        data_dir,
        is_training=False,
        augmentation_config=None
    )
    return dataset, class_indices, loader
