"""
Centralized project configuration.
Supports environment variables for flexible deployment.
"""

import os
from pathlib import Path
from enum import Enum

# ========== Base Paths ==========
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models_saved"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ========== CATEGORIES Model Configuration ==========
class CategoriesConfig:
    """Configuration for categories model (product classification)"""
    NAME = "categories"
    IMG_HEIGHT = 200
    IMG_WIDTH = 200
    NUM_CLASSES = 14  # Number of categories
    
    # Dataset paths
    TRAIN_DIR = DATA_DIR / "categories" / "train"
    VAL_DIR = DATA_DIR / "categories" / "validation"
    MODEL_PATH = MODELS_DIR / "categories" / "model.h5"
    WEIGHTS_PATH = MODELS_DIR / "categories" / "weights.h5"
    
    # Training hyperparameters
    BATCH_SIZE = int(os.getenv("CATEGORIES_BATCH_SIZE", 32))
    EPOCHS = int(os.getenv("CATEGORIES_EPOCHS", 100))
    LEARNING_RATE = float(os.getenv("CATEGORIES_LR", 0.001))
    DROPOUT_RATE = 0.3
    MOMENTUM = 0.95
    
    # Data augmentation
    ZOOM_RANGE = 0.15
    WIDTH_SHIFT_RANGE = 0.1
    HEIGHT_SHIFT_RANGE = 0.1
    ROTATION_RANGE = 20
    HORIZONTAL_FLIP = True
    VALIDATION_SPLIT = 0.1


# ========== COMPONENTS Model Configuration ==========
class ComponentsConfig:
    """Configuration for components model (website UI components)"""
    NAME = "components"
    IMG_HEIGHT = 400  # Reduced from 815 for performance
    IMG_WIDTH = 400   # Reduced from 635 for performance
    NUM_CLASSES = 4   # captcha, filters, product, products
    
    # Dataset paths
    TRAIN_DIR = DATA_DIR / "components" / "train"
    VAL_DIR = DATA_DIR / "components" / "validation"
    MODEL_PATH = MODELS_DIR / "components" / "model.h5"
    WEIGHTS_PATH = MODELS_DIR / "components" / "weights.h5"
    
    # Training hyperparameters
    BATCH_SIZE = int(os.getenv("COMPONENTS_BATCH_SIZE", 16))
    EPOCHS = int(os.getenv("COMPONENTS_EPOCHS", 100))
    LEARNING_RATE = float(os.getenv("COMPONENTS_LR", 0.0005))
    DROPOUT_RATE = 0.25
    MOMENTUM = 0.95
    
    # Data augmentation (less aggressive for screenshots)
    ZOOM_RANGE = 0.08
    WIDTH_SHIFT_RANGE = 0.08
    HEIGHT_SHIFT_RANGE = 0.08
    ROTATION_RANGE = 10
    HORIZONTAL_FLIP = False  # Screenshots should not be flipped
    VALIDATION_SPLIT = 0.15


# ========== Global Training Configuration ==========
class TrainingConfig:
    """Common configuration for all training processes"""
    
    EARLY_STOPPING_PATIENCE = int(os.getenv("EARLY_STOPPING_PATIENCE", 15))
    EARLY_STOPPING_MIN_DELTA = 0.001
    
    REDUCE_LR_PATIENCE = int(os.getenv("REDUCE_LR_PATIENCE", 5))
    REDUCE_LR_FACTOR = 0.5
    REDUCE_LR_MIN = 1e-7
    
    # Seed for reproducibility
    SEED = int(os.getenv("SEED", 42))
    
    # Validation and monitoring
    VALIDATION_STEPS = None
    STEPS_PER_EPOCH = None
    
    # GPU/CPU
    MIXED_PRECISION = os.getenv("MIXED_PRECISION", "False").lower() == "true"


# ========== Logging Configuration ==========
class LoggingConfig:
    """Logging configuration"""
    
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    LOG_DIR = LOGS_DIR
    
    # Log files
    CATEGORIES_LOG = LOG_DIR / "categories_training.log"
    COMPONENTS_LOG = LOG_DIR / "components_training.log"
    INFERENCE_LOG = LOG_DIR / "inference.log"


# ========== Deployment Configuration ==========
class DeploymentConfig:
    """Deployment configuration"""
    
    ENV = os.getenv("ENV", "development")
    DEBUG = os.getenv("DEBUG", "False").lower() == "true"
    
    # TensorFlow Serving
    ENABLE_TF_SERVING = os.getenv("ENABLE_TF_SERVING", "False").lower() == "true"
    TF_SERVING_PORT = int(os.getenv("TF_SERVING_PORT", 8501))


# ========== Activation Functions ==========
class ActivationFunctions:
    """Custom activation functions"""
    
    @staticmethod
    def output_softmax(x, temperature=1.615):
        """Softmax with temperature for confidence calibration"""
        import tensorflow as tf
        return tf.nn.softmax(x / temperature)
    
    @staticmethod
    def output_softmax_components(x, temperature=1.815):
        """Softmax with temperature for components"""
        import tensorflow as tf
        return tf.nn.softmax(x / temperature)


# ========== Class Mappings ==========
CATEGORIES_CLASSES = [
    'clothing and accessories',
    'computing',
    'do it yourself',
    'gaming and entertainment',
    'garden and patio',
    'health and beauty',
    'home and interior',
    'kids and family',
    'motor transport',
    'phones and wearables',
    'photography',
    'sound and vision',
    'sports and outdoor',
    'toys and hobbies'
]

COMPONENTS_CLASSES = [
    'captcha',
    'filters',
    'product',
    'products'
]
