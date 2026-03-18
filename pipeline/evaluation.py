"""
Evaluation Module
Handles model evaluation and metrics calculation
"""

import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report)
from tensorflow import keras
from typing import Dict, Tuple


class ModelEvaluator:
    """
    Class for evaluating model performance
    """
    
    @staticmethod
    def get_predictions(model: keras.Model, X_data: np.ndarray) -> np.ndarray:
        """
        Get model predictions
        
        Args:
            model: Trained Keras model
            X_data: Input data
            
        Returns:
            Predicted class labels
        """
        predictions = model.predict(X_data, verbose=0)
        return np.argmax(predictions, axis=1)
    
    @staticmethod
    def get_prediction_probabilities(model: keras.Model, X_data: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            model: Trained Keras model
            X_data: Input data
            
        Returns:
            Prediction probabilities for each class
        """
        return model.predict(X_data, verbose=0)
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Calculate evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary containing various metrics
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
            "recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
            "f1_score": f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        return metrics
    
    @staticmethod
    def calculate_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, 
                                   class_names: Dict[int, str]) -> Dict:
        """
        Calculate per-class metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Dictionary mapping class IDs to names
            
        Returns:
            Dictionary containing per-class metrics
        """
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        
        per_class = {}
        for class_id in range(len(class_names)):
            class_key = str(class_id)
            if class_key in report:
                per_class[class_names.get(class_id, f"Class {class_id}")] = {
                    "precision": report[class_key]['precision'],
                    "recall": report[class_key]['recall'],
                    "f1_score": report[class_key]['f1-score'],
                    "support": int(report[class_key]['support'])
                }
        
        return per_class
    
    @staticmethod
    def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Get confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Confusion matrix
        """
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def get_misclassified_samples(X_data: np.ndarray, y_true: np.ndarray, 
                                 y_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get misclassified samples
        
        Args:
            X_data: Input data
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Tuple of (misclassified_images, true_labels, predicted_labels)
        """
        misclassified_mask = y_true != y_pred
        misclassified_idx = np.where(misclassified_mask)[0]
        
        return (X_data[misclassified_idx], 
                y_true[misclassified_idx], 
                y_pred[misclassified_idx])
    
    @staticmethod
    def calculate_top_k_accuracy(y_true: np.ndarray, y_probs: np.ndarray, k: int = 5) -> float:
        """
        Calculate top-k accuracy
        
        Args:
            y_true: True labels
            y_probs: Prediction probabilities
            k: Top k predictions to consider
            
        Returns:
            Top-k accuracy score
        """
        top_k_preds = np.argsort(y_probs, axis=1)[:, -k:]
        correct = np.sum([y_true[i] in top_k_preds[i] for i in range(len(y_true))])
        return correct / len(y_true)
    
    @staticmethod
    def get_model_comparison(models: Dict[str, keras.Model], 
                            X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Compare multiple models
        
        Args:
            models: Dictionary of model_name -> model
            X_test: Test data
            y_test: Test labels
            
        Returns:
            Dictionary containing comparison metrics for each model
        """
        comparison = {}
        
        for model_name, model in models.items():
            predictions = ModelEvaluator.get_predictions(model, X_test)
            metrics = ModelEvaluator.calculate_metrics(y_test, predictions)
            comparison[model_name] = metrics
        
        return comparison
