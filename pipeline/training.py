"""
Training Module
Handles model training, callbacks, and monitoring
"""

import numpy as np
import os
from tensorflow import keras
from tensorflow.keras import callbacks
from typing import Dict, Tuple
import streamlit as st
from functools import lru_cache


class TrainingPipeline:
    """
    Class for handling model training with callbacks and monitoring
    """
    
    @staticmethod
    def train_model(model: keras.Model, 
                   X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray,
                   epochs: int = 20, 
                   batch_size: int = 32,
                   model_name: str = "fashion_mnist_model",
                   use_streamlit_ui: bool = True) -> Dict:
        """
        Train a Keras model with progress tracking and optional Streamlit UI integration
        
        Args:
            model: Keras model to train
            X_train: Training data
            y_train: Training labels
            X_val: Validation data
            y_val: Validation labels
            epochs: Number of epochs
            batch_size: Batch size
            model_name: Name for saving the model
            use_streamlit_ui: Whether to use Streamlit UI components (default: True)
            
        Returns:
            Dictionary containing training history
        """
        
        # Define callbacks
        save_path = f"saved_models/{model_name}.h5"
        os.makedirs("saved_models", exist_ok=True)
        
        model_checkpoint = callbacks.ModelCheckpoint(
            save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=0
        )
        
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=0
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=0
        )
        
        # Create placeholders for real-time progress updates (only if UI is enabled)
        progress_placeholder = st.empty() if use_streamlit_ui else None
        metric_placeholder = st.empty() if use_streamlit_ui else None
        
        # Custom callback for Streamlit integration with minimal overhead
        class OptimizedStreamlitCallback(callbacks.Callback):
            """Optimized callback that updates progress without blocking"""
            def __init__(self, total_epochs, use_ui=True):
                super().__init__()
                self.total_epochs = total_epochs
                self.use_ui = use_ui
                self.update_frequency = max(1, total_epochs // 10)  # Update ~10 times
            
            def on_epoch_end(self, epoch, logs=None):
                # Only update display every N epochs to reduce overhead
                if self.use_ui and (epoch % self.update_frequency == 0 or epoch == self.total_epochs - 1):
                    logs = logs or {}
                    progress = (epoch + 1) / self.total_epochs
                    
                    try:
                        if progress_placeholder is not None:
                            progress_placeholder.progress(progress)
                        
                        if metric_placeholder is not None:
                            metric_text = f"""
                            **Epoch {epoch + 1}/{self.total_epochs}**
                            - Loss: {logs.get('loss', 0):.4f}
                            - Accuracy: {logs.get('accuracy', 0):.4f}
                            - Val Loss: {logs.get('val_loss', 0):.4f}
                            - Val Accuracy: {logs.get('val_accuracy', 0):.4f}
                            """
                            metric_placeholder.markdown(metric_text)
                    except Exception:
                        # Graceful degradation if placeholder updates fail
                        pass
        
        try:
            # Train model with optimized callbacks
            history = model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=[
                    model_checkpoint, 
                    early_stopping, 
                    reduce_lr, 
                    OptimizedStreamlitCallback(epochs, use_streamlit_ui)
                ],
                verbose=0
            )
            
            return history.history
        
        finally:
            # Clean up UI elements
            if use_streamlit_ui:
                try:
                    if progress_placeholder is not None:
                        progress_placeholder.empty()
                    if metric_placeholder is not None:
                        metric_placeholder.empty()
                except Exception:
                    pass
    
    @staticmethod
    def evaluate_model(model: keras.Model, 
                      X_test: np.ndarray, y_test: np.ndarray,
                      batch_size: int = 32) -> Tuple[float, float]:
        """
        Evaluate model on test data
        
        Args:
            model: Trained Keras model
            X_test: Test data
            y_test: Test labels
            batch_size: Batch size for evaluation
            
        Returns:
            Tuple of (loss, accuracy)
        """
        loss, accuracy = model.evaluate(X_test, y_test, batch_size=batch_size, verbose=0)
        return loss, accuracy
    
    @staticmethod
    def get_model_summary(model: keras.Model) -> Dict:
        """
        Get model summary information
        
        Args:
            model: Keras model
            
        Returns:
            Dictionary containing model info
        """
        total_params = model.count_params()
        
        # Count trainable and non-trainable parameters
        trainable_params = sum([keras.backend.count_params(w) 
                               for w in model.trainable_weights])
        non_trainable_params = sum([keras.backend.count_params(w) 
                                   for w in model.non_trainable_weights])
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "non_trainable_parameters": non_trainable_params,
            "layers": len(model.layers)
        }
    
    @staticmethod
    def load_model(model_path: str) -> keras.Model:
        """
        Load a saved model
        
        Args:
            model_path: Path to model file
            
        Returns:
            Loaded Keras model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        return keras.models.load_model(model_path)
    
    @staticmethod
    def save_model(model: keras.Model, model_path: str):
        """
        Save model to disk
        
        Args:
            model: Keras model
            model_path: Path to save model
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        model.save(model_path)
