"""
Evaluation module for Plant Disease Recognition System.
Provides metrics calculation, confusion matrix, and visualization.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from tqdm import tqdm


class ModelEvaluator:
    """Comprehensive model evaluation with metrics and visualizations."""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        class_names: List[str],
        device: Optional[str] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            class_names: List of class names
            device: Device to evaluate on
        """
        self.model = model
        self.test_loader = test_loader
        self.class_names = class_names
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Store predictions
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
        
    def predict(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run predictions on test set.
        
        Returns:
            Tuple of (predictions, labels, probabilities)
        """
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="Evaluating"):
                images = images.to(self.device)
                
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                self.all_preds.extend(predicted.cpu().numpy())
                self.all_labels.extend(labels.numpy())
                self.all_probs.extend(probs.cpu().numpy())
                
        self.all_preds = np.array(self.all_preds)
        self.all_labels = np.array(self.all_labels)
        self.all_probs = np.array(self.all_probs)
        
        return self.all_preds, self.all_labels, self.all_probs
    
    def calculate_metrics(self) -> Dict[str, float]:
        """
        Calculate evaluation metrics.
        
        Returns:
            Dictionary of metrics
        """
        if len(self.all_preds) == 0:
            self.predict()
            
        metrics = {
            'accuracy': accuracy_score(self.all_labels, self.all_preds),
            'precision_macro': precision_score(
                self.all_labels, self.all_preds, average='macro', zero_division=0
            ),
            'precision_weighted': precision_score(
                self.all_labels, self.all_preds, average='weighted', zero_division=0
            ),
            'recall_macro': recall_score(
                self.all_labels, self.all_preds, average='macro', zero_division=0
            ),
            'recall_weighted': recall_score(
                self.all_labels, self.all_preds, average='weighted', zero_division=0
            ),
            'f1_macro': f1_score(
                self.all_labels, self.all_preds, average='macro', zero_division=0
            ),
            'f1_weighted': f1_score(
                self.all_labels, self.all_preds, average='weighted', zero_division=0
            )
        }
        
        return metrics
    
    def get_classification_report(self) -> str:
        """Get detailed classification report."""
        if len(self.all_preds) == 0:
            self.predict()
            
        return classification_report(
            self.all_labels,
            self.all_preds,
            target_names=self.class_names,
            zero_division=0
        )
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        if len(self.all_preds) == 0:
            self.predict()
            
        return confusion_matrix(self.all_labels, self.all_preds)
    
    def plot_confusion_matrix(
        self,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (20, 16),
        normalize: bool = True
    ) -> None:
        """
        Plot confusion matrix heatmap.
        
        Args:
            save_path: Path to save figure (None to display)
            figsize: Figure size
            normalize: Whether to normalize values
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm = np.nan_to_num(cm)
            
        plt.figure(figsize=figsize)
        sns.heatmap(
            cm,
            annot=True if len(self.class_names) <= 15 else False,
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        else:
            plt.show()
            
        plt.close()
    
    def plot_training_history(
        self,
        history: Dict,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot training history curves.
        
        Args:
            history: Dictionary with training history
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss plot
        axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(history['val_loss'], label='Val Loss', marker='o')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[1].plot(history['train_acc'], label='Train Acc', marker='o')
        axes[1].plot(history['val_acc'], label='Val Acc', marker='o')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training history saved to {save_path}")
        else:
            plt.show()
            
        plt.close()
    
    def plot_per_class_accuracy(
        self,
        save_path: Optional[str] = None,
        top_n: int = 20
    ) -> None:
        """
        Plot per-class accuracy bar chart.
        
        Args:
            save_path: Path to save figure
            top_n: Show only top N worst performing classes
        """
        cm = self.get_confusion_matrix()
        
        # Calculate per-class accuracy
        per_class_acc = np.diag(cm) / cm.sum(axis=1)
        per_class_acc = np.nan_to_num(per_class_acc)
        
        # Sort by accuracy
        sorted_idx = np.argsort(per_class_acc)
        
        # Take worst performing classes
        if len(sorted_idx) > top_n:
            sorted_idx = sorted_idx[:top_n]
            
        plt.figure(figsize=(12, max(6, len(sorted_idx) * 0.3)))
        
        y_pos = np.arange(len(sorted_idx))
        accuracies = per_class_acc[sorted_idx]
        class_labels = [self.class_names[i] for i in sorted_idx]
        
        colors = ['red' if acc < 0.7 else 'orange' if acc < 0.85 else 'green' 
                  for acc in accuracies]
        
        plt.barh(y_pos, accuracies, color=colors, alpha=0.8)
        plt.yticks(y_pos, class_labels)
        plt.xlabel('Accuracy')
        plt.title(f'Per-Class Accuracy (Showing {len(sorted_idx)} Worst Performing)')
        plt.axvline(x=0.85, color='green', linestyle='--', label='85% Target')
        plt.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Per-class accuracy saved to {save_path}")
        else:
            plt.show()
            
        plt.close()
    
    def generate_report(self, output_dir: str = "results") -> None:
        """
        Generate comprehensive evaluation report.
        
        Args:
            output_dir: Directory to save report files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        print("Generating evaluation report...")
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        
        # Print summary
        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        print(f"\nAccuracy: {metrics['accuracy'] * 100:.2f}%")
        print(f"Precision (weighted): {metrics['precision_weighted'] * 100:.2f}%")
        print(f"Recall (weighted): {metrics['recall_weighted'] * 100:.2f}%")
        print(f"F1 Score (weighted): {metrics['f1_weighted'] * 100:.2f}%")
        
        # Save classification report
        report = self.get_classification_report()
        report_path = os.path.join(output_dir, "classification_report.txt")
        with open(report_path, 'w') as f:
            f.write("CLASSIFICATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            f.write(report)
            f.write("\n\nMETRICS SUMMARY\n")
            f.write("=" * 50 + "\n")
            for metric, value in metrics.items():
                f.write(f"{metric}: {value:.4f}\n")
        print(f"\nClassification report saved to {report_path}")
        
        # Plot confusion matrix
        cm_path = os.path.join(output_dir, "confusion_matrix.png")
        self.plot_confusion_matrix(save_path=cm_path)
        
        # Plot per-class accuracy
        acc_path = os.path.join(output_dir, "per_class_accuracy.png")
        self.plot_per_class_accuracy(save_path=acc_path)
        
        print(f"\nAll results saved to {output_dir}/")
        
        return metrics


def compare_models(
    results: Dict[str, Dict],
    save_path: Optional[str] = None
) -> None:
    """
    Compare multiple model results.
    
    Args:
        results: Dictionary mapping model names to their metrics
        save_path: Path to save comparison chart
    """
    model_names = list(results.keys())
    metrics_to_compare = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    
    x = np.arange(len(metrics_to_compare))
    width = 0.8 / len(model_names)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, model_name in enumerate(model_names):
        values = [results[model_name][m] * 100 for m in metrics_to_compare]
        offset = width * i - width * (len(model_names) - 1) / 2
        ax.bar(x + offset, values, width, label=model_name)
        
    ax.set_xlabel('Metric')
    ax.set_ylabel('Score (%)')
    ax.set_title('Model Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1 Score'])
    ax.legend()
    ax.set_ylim(0, 100)
    ax.axhline(y=85, color='green', linestyle='--', label='85% Target')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Model comparison saved to {save_path}")
    else:
        plt.show()
        
    plt.close()


if __name__ == "__main__":
    # Example usage
    print("Evaluation module loaded successfully.")
    print("\nUsage:")
    print("  from evaluation.evaluate import ModelEvaluator")
    print("  evaluator = ModelEvaluator(model, test_loader, class_names)")
    print("  metrics = evaluator.generate_report()")
