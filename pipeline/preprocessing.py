"""
Preprocessing Module
Handles data preprocessing and preparation for model training
"""

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from typing import Tuple


class DataPreprocessor:
    """
    Class for preprocessing Fashion-MNIST data
    """
    
    @staticmethod
    def prepare_data_for_mlp(X_train: np.ndarray, y_train: np.ndarray,
                             X_test: np.ndarray, y_test: np.ndarray,
                             validation_split: float = 0.2) -> Tuple:
        """
        Prepare data for MLP model (flatten images)
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_test: Testing images
            y_test: Testing labels
            validation_split: Fraction of training data to use as validation
            
        Returns:
            Prepared data tuple (X_train_flat, X_val_flat, y_train_enc, y_val_enc, X_test_flat, y_test_enc)
        """
        # Split training data
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train, y_train, test_size=validation_split, random_state=42, stratify=y_train
        )
        
        # Flatten images
        X_train_flat = X_train_split.reshape(X_train_split.shape[0], -1)
        X_val_flat = X_val_split.reshape(X_val_split.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        # Encode labels
        y_train_enc = keras.utils.to_categorical(y_train_split, num_classes=10)
        y_val_enc = keras.utils.to_categorical(y_val_split, num_classes=10)
        y_test_enc = keras.utils.to_categorical(y_test, num_classes=10)
        
        return X_train_flat, X_val_flat, y_train_enc, y_val_enc, X_test_flat, y_test_enc
    
    @staticmethod
    def prepare_data_for_cnn(X_train: np.ndarray, y_train: np.ndarray,
                             X_test: np.ndarray, y_test: np.ndarray,
                             validation_split: float = 0.2) -> Tuple:
        """
        Prepare data for CNN model (reshape for 2D convolutions)
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_test: Testing images
            y_test: Testing labels
            validation_split: Fraction of training data to use as validation
            
        Returns:
            Prepared data tuple (X_train_cnn, X_val_cnn, y_train_enc, y_val_enc, X_test_cnn, y_test_enc)
        """
        # Split training data
        X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
            X_train, y_train, test_size=validation_split, random_state=42, stratify=y_train
        )
        
        # Reshape for CNN (add channel dimension)
        X_train_cnn = X_train_split.reshape(X_train_split.shape[0], 28, 28, 1)
        X_val_cnn = X_val_split.reshape(X_val_split.shape[0], 28, 28, 1)
        X_test_cnn = X_test.reshape(X_test.shape[0], 28, 28, 1)
        
        # Encode labels
        y_train_enc = keras.utils.to_categorical(y_train_split, num_classes=10)
        y_val_enc = keras.utils.to_categorical(y_val_split, num_classes=10)
        y_test_enc = keras.utils.to_categorical(y_test, num_classes=10)
        
        return X_train_cnn, X_val_cnn, y_train_enc, y_val_enc, X_test_cnn, y_test_enc
    
    @staticmethod
    def prepare_image_for_prediction(image: np.ndarray, model_type: str) -> np.ndarray:
        """
        Prepare a single image for prediction
        
        Args:
            image: Input image (28x28 or any size that will be resized to 28x28)
            model_type: Either 'mlp' or 'cnn'
            
        Returns:
            Prepared image ready for model prediction
        """
        # Resize to 28x28 if needed
        from PIL import Image
        if image.shape != (28, 28):
            img = Image.fromarray(image)
            img = img.resize((28, 28))
            image = np.array(img)
        
        # Normalize
        image = image.astype('float32') / 255.0
        
        # Prepare based on model type
        if model_type.lower() == 'mlp':
            return image.reshape(1, -1)
        else:  # CNN
            return image.reshape(1, 28, 28, 1)
    
    @staticmethod
    def augment_data(images: np.ndarray, augmentation_factor: float = 0.1) -> np.ndarray:
        """
        Apply simple data augmentation (random rotations and shifts)
        
        Args:
            images: Array of images
            augmentation_factor: Factor for augmentation intensity
            
        Returns:
            Augmented images
        """
        from scipy.ndimage import rotate, shift
        
        augmented = []
        for img in images:
            # Random rotation
            angle = np.random.uniform(-augmentation_factor * 10, augmentation_factor * 10)
            rotated = rotate(img, angle, reshape=False, cval=0)
            
            # Random shift
            shift_x = np.random.randint(-2, 3)
            shift_y = np.random.randint(-2, 3)
            shifted = shift(rotated, (shift_x, shift_y), cval=0)
            
            augmented.append(shifted)
        
        return np.array(augmented)
