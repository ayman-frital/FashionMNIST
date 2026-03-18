"""
Plots Module
Handles all visualization and plotting functions
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from typing import List, Tuple, Dict
import streamlit as st


class PlotGenerator:
    """
    Class for generating various plots and visualizations
    """
    
    @staticmethod
    def plot_sample_images(images: np.ndarray, labels: np.ndarray, 
                          class_names: Dict[int, str], num_images: int = 10):
        """
        Plot sample images from dataset
        
        Args:
            images: Array of images
            labels: Array of labels
            class_names: Dictionary mapping class IDs to names
            num_images: Number of images to display
        """
        num_images = min(num_images, len(images))
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()
        
        for i in range(num_images):
            axes[i].imshow(images[i], cmap='gray')
            axes[i].set_title(class_names.get(labels[i], "Unknown"))
            axes[i].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    @staticmethod
    def plot_class_distribution(y_data: np.ndarray, class_names: Dict[int, str]):
        """
        Plot class distribution as bar chart
        
        Args:
            y_data: Array of labels
            class_names: Dictionary mapping class IDs to names
        """
        unique, counts = np.unique(y_data, return_counts=True)
        class_labels = [class_names.get(i, f"Class {i}") for i in unique]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(class_labels, counts, color='steelblue', alpha=0.8)
        ax.set_xlabel('Class', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
        ax.set_title('Class Distribution in Training Data', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    @staticmethod
    def plot_training_history(history: dict):
        """
        Plot training history (loss and accuracy curves)
        
        Args:
            history: Training history dictionary from model.fit()
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        axes[0].plot(history['loss'], label='Training Loss', linewidth=2)
        axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Loss', fontsize=11, fontweight='bold')
        axes[0].set_title('Model Loss Over Epochs', fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[1].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
        axes[1].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        axes[1].set_title('Model Accuracy Over Epochs', fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                            class_names: Dict[int, str]):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Dictionary mapping class IDs to names
        """
        cm = confusion_matrix(y_true, y_pred)
        class_labels = [class_names.get(i, f"Class {i}") for i in range(len(class_names))]
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_labels, yticklabels=class_labels,
                   ax=ax, cbar_kws={'label': 'Count'})
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    @staticmethod
    def plot_misclassified_samples(images: np.ndarray, y_true: np.ndarray, 
                                  y_pred: np.ndarray, class_names: Dict[int, str],
                                  num_samples: int = 10):
        """
        Plot misclassified images
        
        Args:
            images: Array of images
            y_true: True labels
            y_pred: Predicted labels
            class_names: Dictionary mapping class IDs to names
            num_samples: Number of misclassified samples to show
        """
        # Find misclassified samples
        misclassified_idx = np.where(y_true != y_pred)[0]
        
        if len(misclassified_idx) == 0:
            st.info("No misclassified samples found!")
            return
        
        num_samples = min(num_samples, len(misclassified_idx))
        selected_idx = np.random.choice(misclassified_idx, num_samples, replace=False)
        
        cols = 5
        rows = (num_samples + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        axes = axes.ravel()
        
        for idx, sample_idx in enumerate(selected_idx):
            axes[idx].imshow(images[sample_idx], cmap='gray')
            true_class = class_names.get(y_true[sample_idx], "Unknown")
            pred_class = class_names.get(y_pred[sample_idx], "Unknown")
            axes[idx].set_title(f"True: {true_class}\nPred: {pred_class}", 
                              color='red', fontweight='bold')
            axes[idx].axis('off')
        
        # Hide extra subplots
        for idx in range(len(selected_idx), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    @staticmethod
    def plot_prediction_confidence(probabilities: np.ndarray, class_names: Dict[int, str]):
        """
        Plot prediction confidence scores
        
        Args:
            probabilities: Array of prediction probabilities
            class_names: Dictionary mapping class IDs to names
        """
        class_labels = [class_names.get(i, f"Class {i}") for i in range(len(probabilities))]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ['green' if prob == max(probabilities) else 'steelblue' 
                 for prob in probabilities]
        bars = ax.barh(class_labels, probabilities, color=colors, alpha=0.8)
        ax.set_xlabel('Confidence Score', fontsize=12, fontweight='bold')
        ax.set_ylabel('Class', fontsize=12, fontweight='bold')
        ax.set_title('Prediction Confidence Scores', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f'{probabilities[i]:.4f}',
                   ha='left', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
