"""
Error Analysis Module
Handles detailed error analysis and insights
"""

import numpy as np
from sklearn.metrics import confusion_matrix
from typing import Dict, List, Tuple


class ErrorAnalyzer:
    """
    Class for analyzing model errors and providing insights
    """
    
    @staticmethod
    def get_error_statistics(y_true: np.ndarray, y_pred: np.ndarray, 
                           class_names: Dict[int, str]) -> Dict:
        """
        Get error statistics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Dictionary mapping class IDs to names
            
        Returns:
            Dictionary containing error statistics
        """
        # Total errors
        total_samples = len(y_true)
        incorrect = np.sum(y_true != y_pred)
        error_rate = incorrect / total_samples if total_samples > 0 else 0
        
        # Per-class error rate
        per_class_errors = {}
        for class_id in range(len(class_names)):
            class_mask = y_true == class_id
            if np.sum(class_mask) > 0:
                class_incorrect = np.sum((y_true == class_id) & (y_pred != class_id))
                class_error_rate = class_incorrect / np.sum(class_mask)
                per_class_errors[class_names.get(class_id, f"Class {class_id}")] = {
                    "error_count": int(class_incorrect),
                    "total_samples": int(np.sum(class_mask)),
                    "error_rate": float(class_error_rate)
                }
        
        return {
            "total_samples": int(total_samples),
            "total_errors": int(incorrect),
            "overall_error_rate": float(error_rate),
            "per_class_errors": per_class_errors
        }
    
    @staticmethod
    def get_confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray, 
                           class_names: Dict[int, str], top_k: int = 5) -> List[Dict]:
        """
        Get top confusion pairs (classes frequently confused with each other)
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Dictionary mapping class IDs to names
            top_k: Number of top confusion pairs to return
            
        Returns:
            List of confusion pairs sorted by frequency
        """
        cm = confusion_matrix(y_true, y_pred)
        
        # Find off-diagonal elements (errors)
        confusion_pairs = []
        for i in range(len(cm)):
            for j in range(len(cm)):
                if i != j and cm[i][j] > 0:
                    confusion_pairs.append({
                        "true_class": class_names.get(i, f"Class {i}"),
                        "predicted_class": class_names.get(j, f"Class {j}"),
                        "count": int(cm[i][j])
                    })
        
        # Sort by frequency
        confusion_pairs.sort(key=lambda x: x["count"], reverse=True)
        return confusion_pairs[:top_k]
    
    @staticmethod
    def get_hardest_samples(X_data: np.ndarray, y_true: np.ndarray, 
                           y_pred: np.ndarray, y_probs: np.ndarray,
                           num_samples: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the hardest (lowest confidence) misclassified samples
        
        Args:
            X_data: Input data
            y_true: True labels
            y_pred: Predicted labels
            y_probs: Prediction probabilities
            num_samples: Number of samples to return
            
        Returns:
            Tuple of (images, true_labels, predicted_labels, confidence_scores)
        """
        # Find misclassified samples
        misclassified_mask = y_true != y_pred
        misclassified_idx = np.where(misclassified_mask)[0]
        
        if len(misclassified_idx) == 0:
            return np.array([]), np.array([]), np.array([]), np.array([])
        
        # Get confidence of misclassified predictions
        misclassified_probs = y_probs[misclassified_idx]
        confidence_scores = np.max(misclassified_probs, axis=1)
        
        # Sort by lowest confidence first
        sorted_idx = np.argsort(confidence_scores)[:num_samples]
        hard_sample_idx = misclassified_idx[sorted_idx]
        
        return (X_data[hard_sample_idx],
               y_true[hard_sample_idx],
               y_pred[hard_sample_idx],
               confidence_scores[sorted_idx])
    
    @staticmethod
    def get_easiest_samples(y_true: np.ndarray, y_pred: np.ndarray, 
                           y_probs: np.ndarray, num_samples: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the easiest (highest confidence) correctly classified samples
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_probs: Prediction probabilities
            num_samples: Number of samples to return
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        # Find correctly classified samples
        correct_mask = y_true == y_pred
        correct_idx = np.where(correct_mask)[0]
        
        if len(correct_idx) == 0:
            return np.array([]), np.array([])
        
        # Get confidence of correct predictions
        correct_probs = y_probs[correct_idx]
        confidence_scores = np.max(correct_probs, axis=1)
        
        # Sort by highest confidence first
        sorted_idx = np.argsort(confidence_scores)[-num_samples:][::-1]
        
        return (y_pred[correct_idx[sorted_idx]],
               confidence_scores[sorted_idx])
    
    @staticmethod
    def get_error_distribution_by_confidence(y_true: np.ndarray, y_pred: np.ndarray, 
                                            y_probs: np.ndarray, num_bins: int = 10) -> Dict:
        """
        Get error distribution by confidence level
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_probs: Prediction probabilities
            num_bins: Number of confidence bins
            
        Returns:
            Dictionary containing error distribution
        """
        confidence_scores = np.max(y_probs, axis=1)
        bins = np.linspace(0, 1, num_bins + 1)
        
        distribution = []
        for i in range(num_bins):
            mask = (confidence_scores >= bins[i]) & (confidence_scores < bins[i + 1])
            if np.sum(mask) > 0:
                errors = np.sum((y_true[mask] != y_pred[mask]))
                total = np.sum(mask)
                error_rate = errors / total
                
                distribution.append({
                    "confidence_range": f"{bins[i]:.2f} - {bins[i + 1]:.2f}",
                    "total_samples": int(total),
                    "errors": int(errors),
                    "error_rate": float(error_rate)
                })
        
        return distribution
    
    @staticmethod
    def generate_error_report(y_true: np.ndarray, y_pred: np.ndarray, 
                             class_names: Dict[int, str]) -> str:
        """
        Generate a detailed error analysis report
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Dictionary mapping class IDs to names
            
        Returns:
            Formatted error report string
        """
        stats = ErrorAnalyzer.get_error_statistics(y_true, y_pred, class_names)
        confusion_pairs = ErrorAnalyzer.get_confusion_pairs(y_true, y_pred, class_names, top_k=5)
        
        report = f"""
## Error Analysis Report

### Overall Statistics
- Total Samples: {stats['total_samples']}
- Total Errors: {stats['total_errors']}
- Error Rate: {stats['overall_error_rate']:.2%}

### Per-Class Error Rates
"""
        for class_name, errors in stats['per_class_errors'].items():
            report += f"\n- **{class_name}**: {errors['error_rate']:.2%} ({errors['error_count']}/{errors['total_samples']})"
        
        report += f"\n\n### Top Confusion Pairs (Classes Confused with Each Other)\n"
        for i, pair in enumerate(confusion_pairs, 1):
            report += f"\n{i}. {pair['true_class']} → {pair['predicted_class']}: {pair['count']} times"
        
        return report
