#!/usr/bin/env python3
"""
Inference script for predictions on new images.

Usage:
    python scripts/predict.py <image_path> --model {categories|components} [--top-k 3]
"""

import argparse
import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    CategoriesConfig, ComponentsConfig, setup_logger,
    CATEGORIES_CLASSES, COMPONENTS_CLASSES
)
from src.models import create_categories_model, create_components_model
from src.inference import ImagePredictor

logger = setup_logger(__name__, log_file=Path('logs/inference.log'))


def main(image_path: str, model_name: str = 'categories', top_k: int = None):
    """
    Execute prediction on an image.
    
    Args:
        image_path: Path to image
        model_name: Model name ('categories' or 'components')
        top_k: Number of top predictions to return
    """
    
    image_path = Path(image_path)
    
    if not image_path.exists():
        logger.error(f"Image not found: {image_path}")
        return False
    
    logger.info("=" * 70)
    logger.info(f"PREDICTION - Model: {model_name}, Image: {image_path}")
    logger.info("=" * 70)
    
    try:
        # Load appropriate model
        if model_name == 'categories':
            logger.info("Loading Categories model...")
            model = create_categories_model()
            model_path = CategoriesConfig.WEIGHTS_PATH
            if model_path.exists():
                model.architecture.load_weights(str(model_path))
            
            class_indices = {cls: i for i, cls in enumerate(CATEGORIES_CLASSES)}
            config = CategoriesConfig
            
        elif model_name == 'components':
            logger.info("Loading Components model...")
            model = create_components_model()
            model_path = ComponentsConfig.WEIGHTS_PATH
            if model_path.exists():
                model.architecture.load_weights(str(model_path))
            
            class_indices = {cls: i for i, cls in enumerate(COMPONENTS_CLASSES)}
            config = ComponentsConfig
        else:
            logger.error(f"Unknown model: {model_name}")
            return False
        
        # Create predictor
        predictor = ImagePredictor(
            model=model.architecture,
            class_indices=class_indices,
            img_height=config.IMG_HEIGHT,
            img_width=config.IMG_WIDTH,
            model_name=model_name
        )
        
        # Predict
        result = predictor.predict_single(image_path, top_k=top_k)
        
        # Print results
        logger.info("Prediction results:")
        logger.info(f"  Predicted class: {result['predicted_class']}")
        logger.info(f"  Confidence: {result.get('confidence', 'N/A'):.4f}")
        
        if 'top_predictions' in result:
            logger.info("  Top predictions:")
            for i, pred in enumerate(result['top_predictions'], 1):
                logger.info(f"    {i}. {pred['class']}: {pred['confidence']:.4f}")
        
        # JSON output
        print(json.dumps(result, indent=2))
        
        return True
        
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run inference on images'
    )
    parser.add_argument(
        'image_path',
        type=str,
        help='Path to image'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['categories', 'components'],
        default='categories',
        help='Model to use'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=None,
        help='Number of top predictions'
    )
    
    args = parser.parse_args()
    
    success = main(
        image_path=args.image_path,
        model_name=args.model,
        top_k=args.top_k
    )
    sys.exit(0 if success else 1)
