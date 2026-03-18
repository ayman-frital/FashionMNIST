"""
CNN Model Module
Implements Convolutional Neural Network for Fashion-MNIST classification
"""

from tensorflow import keras
from tensorflow.keras import layers, Sequential
from typing import Tuple


class CNNModel:
    """
    Convolutional Neural Network model for image classification
    
    Architecture:
    - Conv2D (32 filters, 3x3 kernel, ReLU)
    - MaxPooling2D (2x2)
    - Conv2D (64 filters, 3x3 kernel, ReLU)
    - MaxPooling2D (2x2)
    - Flatten
    - Dense (64 units, ReLU)
    - Dropout (0.2)
    - Output Layer (10 units, Softmax)
    """
    
    @staticmethod
    def build(input_shape: Tuple[int, int, int] = (28, 28, 1),
              num_classes: int = 10,
              dropout_rate: float = 0.2) -> keras.Model:
        """
        Build CNN model
        
        Args:
            input_shape: Input shape (height, width, channels)
            num_classes: Number of output classes
            dropout_rate: Dropout rate for regularization
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            # First Convolutional Block
            layers.Conv2D(32, kernel_size=(3, 3), activation='relu', 
                         input_shape=input_shape, name='conv2d_1'),
            layers.MaxPooling2D(pool_size=(2, 2), name='max_pooling2d_1'),
            
            # Second Convolutional Block
            layers.Conv2D(64, kernel_size=(3, 3), activation='relu', name='conv2d_2'),
            layers.MaxPooling2D(pool_size=(2, 2), name='max_pooling2d_2'),
            
            # Flatten to dense layers
            layers.Flatten(name='flatten'),
            
            # Dense layers
            layers.Dense(64, activation='relu', name='dense_1'),
            layers.Dropout(dropout_rate, name='dropout_1'),
            
            # Output layer
            layers.Dense(num_classes, activation='softmax', name='output')
        ])
        
        return model
    
    @staticmethod
    def compile_model(model: keras.Model, 
                     learning_rate: float = 0.001) -> keras.Model:
        """
        Compile the model with optimizer and loss function
        
        Args:
            model: Keras model to compile
            learning_rate: Learning rate for Adam optimizer
            
        Returns:
            Compiled model
        """
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    @staticmethod
    def create(learning_rate: float = 0.001) -> keras.Model:
        """
        Create and compile CNN model in one step
        
        Args:
            learning_rate: Learning rate for optimizer
            
        Returns:
            Compiled CNN model
        """
        model = CNNModel.build()
        return CNNModel.compile_model(model, learning_rate)
    
    @staticmethod
    def get_model_info() -> dict:
        """
        Get information about the CNN model architecture
        
        Returns:
            Dictionary containing model architecture info
        """
        return {
            "name": "Convolutional Neural Network (CNN)",
            "architecture": [
                "Conv2D(32, 3×3, ReLU) + MaxPooling(2×2)",
                "Conv2D(64, 3×3, ReLU) + MaxPooling(2×2)",
                "Flatten",
                "Dense(64, ReLU) + Dropout(0.2)",
                "Dense(10, Softmax)"
            ],
            "strengths": [
                "Exploits spatial structure of images",
                "Better feature extraction for images",
                "Translation invariance",
                "Fewer parameters than fully connected networks",
                "Industry standard for image classification"
            ],
            "weaknesses": [
                "Longer training time",
                "More complex to understand",
                "Requires more data for optimal performance"
            ],
            "use_cases": [
                "Image classification",
                "Object detection",
                "Feature extraction",
                "Transfer learning applications"
            ]
        }
