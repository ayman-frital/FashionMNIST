"""
Dataset Loader Module
Handles loading and preprocessing Fashion-MNIST dataset
"""

import numpy as np
from tensorflow import keras
from typing import Tuple


class FashionMNISTLoader:
    """
    Loader class for Fashion-MNIST dataset.
    Provides methods to load, split, and normalize the dataset.
    """
    
    # Fashion-MNIST class labels
    CLASS_NAMES = {
        0: "T-shirt/top",
        1: "Trouser",
        2: "Pullover",
        3: "Dress",
        4: "Coat",
        5: "Sandal",
        6: "Shirt",
        7: "Sneaker",
        8: "Bag",
        9: "Ankle boot"
    }
    
    @staticmethod
    def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load Fashion-MNIST dataset from Keras
        
        Returns:
            Tuple containing (X_train, y_train, X_test, y_test)
        """
        (X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
        return X_train, y_train, X_test, y_test
    
    @staticmethod
    def normalize_data(X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize images to 0-1 range
        
        Args:
            X_train: Training images
            X_test: Testing images
            
        Returns:
            Normalized training and testing images
        """
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        return X_train, X_test
    
    @staticmethod
    def get_class_name(class_id: int) -> str:
        """
        Get human-readable class name from class ID
        
        Args:
            class_id: Integer class ID (0-9)
            
        Returns:
            Class name string
        """
        return FashionMNISTLoader.CLASS_NAMES.get(class_id, "Unknown")
    
    @staticmethod
    def get_dataset_statistics(X_train: np.ndarray, y_train: np.ndarray, 
                               X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Get dataset statistics
        
        Args:
            X_train: Training images
            y_train: Training labels
            X_test: Testing images
            y_test: Testing labels
            
        Returns:
            Dictionary containing dataset statistics
        """
        stats = {
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "image_shape": X_train[0].shape,
            "num_classes": len(np.unique(y_train)),
            "train_classes": np.unique(y_train),
            "class_distribution": {
                FashionMNISTLoader.get_class_name(i): int(np.sum(y_train == i))
                for i in np.unique(y_train)
            }
        }
        return stats
