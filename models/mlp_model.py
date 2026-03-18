"""
MLP Model Module
Implements Multi-Layer Perceptron for Fashion-MNIST classification
"""

from tensorflow import keras
from tensorflow.keras import layers, Sequential
from typing import Tuple


class MLPModel:
    """
    Multi-Layer Perceptron model for image classification
    
    Architecture:
    - Input Layer (784 units - flattened 28x28 images)
    - Dense Layer (128 units, ReLU activation)
    - Dropout (0.2)
    - Dense Layer (64 units, ReLU activation)
    - Dropout (0.2)
    - Output Layer (10 units, Softmax activation)
    """
    
    @staticmethod
    def build(input_shape: int = 784, 
              hidden_dim_1: int = 128, 
              hidden_dim_2: int = 64,
              num_classes: int = 10,
              dropout_rate: float = 0.2) -> keras.Model:
        """
        Build MLP model
        
        Args:
            input_shape: Input dimension (default 784 for 28x28 flattened)
            hidden_dim_1: First hidden layer dimension
            hidden_dim_2: Second hidden layer dimension
            num_classes: Number of output classes
            dropout_rate: Dropout rate for regularization
            
        Returns:
            Compiled Keras model
        """
        model = Sequential([
            # Input layer and first dense layer
            layers.Dense(hidden_dim_1, activation='relu', input_shape=(input_shape,),
                        name='dense_1'),
            layers.Dropout(dropout_rate, name='dropout_1'),
            
            # Second dense layer
            layers.Dense(hidden_dim_2, activation='relu', name='dense_2'),
            layers.Dropout(dropout_rate, name='dropout_2'),
            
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
        Create and compile MLP model in one step
        
        Args:
            learning_rate: Learning rate for optimizer
            
        Returns:
            Compiled MLP model
        """
        model = MLPModel.build()
        return MLPModel.compile_model(model, learning_rate)
    
    @staticmethod
    def get_model_info() -> dict:
        """
        Get information about the MLP model architecture
        
        Returns:
            Dictionary containing model architecture info
        """
        return {
            "name": "Multi-Layer Perceptron (MLP)",
            "architecture": [
                "Flatten (28x28 → 784)",
                "Dense(128, ReLU) + Dropout(0.2)",
                "Dense(64, ReLU) + Dropout(0.2)",
                "Dense(10, Softmax)"
            ],
            "strengths": [
                "Fast training",
                "Good for basic classification",
                "Low memory usage",
                "Suitable for small datasets"
            ],
            "weaknesses": [
                "Doesn't exploit spatial structure",
                "Requires more features for translation invariance",
                "Less effective for image data compared to CNN"
            ],
            "use_cases": [
                "Baseline models",
                "Quick experimentation",
                "Resource-constrained environments"
            ]
        }
