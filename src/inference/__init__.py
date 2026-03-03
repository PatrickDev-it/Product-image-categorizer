"""
Inference module for predictions.
"""

import tensorflow as tf
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List, Optional
from config import setup_logger

logger = setup_logger(__name__)


class ImagePredictor:
    """
    Generic predictor for image classification models.
    """
    
    def __init__(self, model: tf.keras.Model,
                 class_indices: Dict[str, int],
                 img_height: int,
                 img_width: int,
                 model_name: str = "unknown"):
        """
        Args:
            model: Keras model
            class_indices: Mapping {class: index}
            img_height: Input height
            img_width: Input width
            model_name: Model name
        """
        self.model = model
        self.class_indices = class_indices
        self.class_names = list(class_indices.keys())
        self.class_indices_reverse = {v: k for k, v in class_indices.items()}
        
        self.img_height = img_height
        self.img_width = img_width
        self.model_name = model_name
        
        logger.info(f"ImagePredictor initialized for {model_name} "
                   f"({len(self.class_names)} classes)")
    
    @staticmethod
    def _load_and_preprocess_image(image_path: Path,
                                   img_height: int,
                                   img_width: int) -> np.ndarray:
        """
        Load and preprocess an image.
        
        Args:
            image_path: Path to image
            img_height: Target height
            img_width: Target width
        
        Returns:
            Normalized array [1, H, W, 3]
        """
        
        # Load image
        img = tf.keras.preprocessing.image.load_img(
            image_path,
            target_size=(img_height, img_width),
            interpolation='bilinear'
        )
        
        # Convert to array
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        
        # Normalize
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict_single(self, image_path: Path,
                      return_confidence: bool = True,
                      top_k: Optional[int] = None) -> Dict:
        """
        Predict single image.
        
        Args:
            image_path: Path to image
            return_confidence: If include confidence
            top_k: Return top-k predictions (None = only best)
        
        Returns:
            Dictionary with predictions
        """
        
        # Preprocessa
        img_array = self._load_and_preprocess_image(
            image_path,
            self.img_height,
            self.img_width
        )
        
        # Predict
        predictions = self.model.predict(img_array, verbose=0)
        
        # Extract class
        predicted_idx = np.argmax(predictions[0])
        predicted_class = self.class_indices_reverse[predicted_idx]
        confidence = float(predictions[0][predicted_idx])
        
        result = {
            'model': self.model_name,
            'image': str(image_path),
            'predicted_class': predicted_class,
            'predicted_index': int(predicted_idx),
        }
        
        if return_confidence:
            result['confidence'] = confidence
        
        # Top-k predizioni
        if top_k:
            top_indices = np.argsort(predictions[0])[-top_k:][::-1]
            result['top_predictions'] = [
                {
                    'class': self.class_indices_reverse[idx],
                    'confidence': float(predictions[0][idx])
                }
                for idx in top_indices
            ]
        
        return result
    
    def predict_batch(self, image_paths: List[Path],
                     return_confidence: bool = True) -> List[Dict]:
        """
        Predict batch of images.
        
        Args:
            image_paths: List of image paths
            return_confidence: If include confidence
        
        Returns:
            List of results
        """
        
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_single(image_path, return_confidence)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {image_path}: {str(e)}")
                results.append({
                    'image': str(image_path),
                    'error': str(e)
                })
        
        return results
    
    @staticmethod
    def load_model(model_path: Path) -> tf.keras.Model:
        """
        Load model from SavedModel or H5.
        
        Args:
            model_path: Path to model
        
        Returns:
            Loaded model
        """
        
        if (model_path / 'saved_model.pb').exists():
            # SavedModel format
            model = tf.keras.models.load_model(str(model_path))
        else:
            # H5 format
            model = tf.keras.models.load_model(str(model_path))
        
        logger.info(f"Model loaded from {model_path}")
        return model
    
    @staticmethod
    def create_from_checkpoint(model_path: Path,
                              class_indices: Dict[str, int],
                              img_height: int,
                              img_width: int,
                              model_name: str = "unknown") -> 'ImagePredictor':
        """
        Factory method to create predictor from checkpoint.
        
        Args:
            model_path: Path to checkpoint
            class_indices: Class indices
            img_height: Input height
            img_width: Input width
            model_name: Model name
        
        Returns:
            ImagePredictor instance
        """
        
        model = ImagePredictor.load_model(model_path)
        return ImagePredictor(
            model=model,
            class_indices=class_indices,
            img_height=img_height,
            img_width=img_width,
            model_name=model_name
        )


# ===== Batch inference utilities =====

class BatchPredictor:
    """
    Manage batch predictions for multiple models.
    """
    
    def __init__(self):
        self.predictors: Dict[str, ImagePredictor] = {}
    
    def register_predictor(self, name: str, predictor: ImagePredictor):
        """Register a predictor"""
        self.predictors[name] = predictor
        logger.info(f"Predictor '{name}' registered")
    
    def predict_all(self, image_path: Path) -> Dict[str, Dict]:
        """
        Execute prediction with all predictors.
        
        Args:
            image_path: Path to image
        
        Returns:
            Dictionary {model_name: prediction}
        """
        
        results = {}
        for model_name, predictor in self.predictors.items():
            try:
                result = predictor.predict_single(image_path)
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error with {model_name}: {str(e)}")
                results[model_name] = {'error': str(e)}
        
        return results
