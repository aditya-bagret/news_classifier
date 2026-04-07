"""
Evaluation Module for News Classification Pipeline

This module provides comprehensive evaluation capabilities:
- Classification metrics (accuracy, precision, recall, F1)
- Confusion matrix visualization
- Per-class performance analysis
- Cross-validation
"""

import os
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    precision_recall_fscore_support
)
from sklearn.model_selection import cross_val_score, StratifiedKFold

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Model evaluator for classification performance analysis.
    
    Provides comprehensive evaluation metrics and visualizations.
    
    Attributes:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels
    """
    
    def __init__(self, y_true: List[str], y_pred: List[str], labels: Optional[List[str]] = None):
        """
        Initialize ModelEvaluator.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: List of class labels (optional)
        """
        self.y_true = y_true
        self.y_pred = y_pred
        self.labels = labels or sorted(list(set(y_true) | set(y_pred)))
        
        logger.info(f"Initialized evaluator with {len(y_true)} samples and {len(self.labels)} classes")
    
    def get_accuracy(self) -> float:
        """Calculate accuracy."""
        return accuracy_score(self.y_true, self.y_pred)
    
    def get_precision(self, average: str = 'weighted') -> float:
        """Calculate precision."""
        return precision_score(self.y_true, self.y_pred, average=average, zero_division=0)
    
    def get_recall(self, average: str = 'weighted') -> float:
        """Calculate recall."""
        return recall_score(self.y_true, self.y_pred, average=average, zero_division=0)
    
    def get_f1_score(self, average: str = 'weighted') -> float:
        """Calculate F1 score."""
        return f1_score(self.y_true, self.y_pred, average=average, zero_division=0)
    
    def get_all_metrics(self, average: str = 'weighted') -> Dict[str, float]:
        """
        Get all metrics in a dictionary.
        
        Args:
            average: Averaging method
            
        Returns:
            Dict[str, float]: All metrics
        """
        return {
            'accuracy': self.get_accuracy(),
            'precision': self.get_precision(average),
            'recall': self.get_recall(average),
            'f1_score': self.get_f1_score(average)
        }
    
    def get_classification_report(self) -> str:
        """Get detailed classification report."""
        return classification_report(
            self.y_true, 
            self.y_pred, 
            labels=self.labels,
            zero_division=0
        )
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        return confusion_matrix(self.y_true, self.y_pred, labels=self.labels)
    
    def get_per_class_metrics(self) -> pd.DataFrame:
        """
        Get per-class precision, recall, and F1 score.
        
        Returns:
            pd.DataFrame: Per-class metrics
        """
        precision, recall, f1, support = precision_recall_fscore_support(
            self.y_true, 
            self.y_pred, 
            labels=self.labels,
            zero_division=0
        )
        
        df = pd.DataFrame({
            'class': self.labels,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'support': support.astype(int)
        })
        
        return df
    
    def plot_confusion_matrix(
        self,
        figsize: Tuple[int, int] = (10, 8),
        save_path: Optional[str] = None,
        normalize: bool = False
    ) -> plt.Figure:
        """
        Plot confusion matrix.
        
        Args:
            figsize: Figure size
            save_path: Path to save figure (optional)
            normalize: Whether to normalize the matrix
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        cm = self.get_confusion_matrix()
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.labels,
            yticklabels=self.labels,
            ax=ax
        )
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {save_path}")
        
        return fig
    
    def plot_per_class_metrics(
        self,
        figsize: Tuple[int, int] = (12, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot per-class metrics.
        
        Args:
            figsize: Figure size
            save_path: Path to save figure (optional)
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        df = self.get_per_class_metrics()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(df))
        width = 0.25
        
        ax.bar(x - width, df['precision'], width, label='Precision', alpha=0.8)
        ax.bar(x, df['recall'], width, label='Recall', alpha=0.8)
        ax.bar(x + width, df['f1_score'], width, label='F1 Score', alpha=0.8)
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Score')
        ax.set_title('Per-Class Performance Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(df['class'], rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved per-class metrics plot to {save_path}")
        
        return fig
    
    def plot_class_distribution(
        self,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot class distribution.
        
        Args:
            figsize: Figure size
            save_path: Path to save figure (optional)
            
        Returns:
            plt.Figure: Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # True distribution
        true_counts = pd.Series(self.y_true).value_counts().sort_index()
        ax1.bar(true_counts.index, true_counts.values, alpha=0.7, color='blue')
        ax1.set_title('True Class Distribution')
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)
        
        # Predicted distribution
        pred_counts = pd.Series(self.y_pred).value_counts().sort_index()
        ax2.bar(pred_counts.index, pred_counts.values, alpha=0.7, color='orange')
        ax2.set_title('Predicted Class Distribution')
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Count')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Saved class distribution plot to {save_path}")
        
        return fig
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            save_path: Path to save report (optional)
            
        Returns:
            str: Report text
        """
        report = []
        report.append("=" * 70)
        report.append("CLASSIFICATION EVALUATION REPORT")
        report.append("=" * 70)
        
        # Overall metrics
        report.append("\n📊 OVERALL METRICS:")
        metrics = self.get_all_metrics()
        for metric, value in metrics.items():
            report.append(f"   {metric.capitalize():12}: {value:.4f}")
        
        # Per-class metrics
        report.append("\n📋 PER-CLASS METRICS:")
        df = self.get_per_class_metrics()
        report.append(df.to_string(index=False))
        
        # Classification report
        report.append("\n\n📄 DETAILED CLASSIFICATION REPORT:")
        report.append(self.get_classification_report())
        
        # Confusion matrix
        report.append("\n📊 CONFUSION MATRIX:")
        cm = self.get_confusion_matrix()
        cm_df = pd.DataFrame(cm, index=self.labels, columns=self.labels)
        report.append(cm_df.to_string())
        
        report.append("\n" + "=" * 70)
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            logger.info(f"Saved evaluation report to {save_path}")
        
        return report_text


def cross_validate_classifier(
    classifier,
    X: List[str],
    y: List[str],
    cv: int = 5
) -> Dict[str, List[float]]:
    """
    Perform cross-validation on a classifier.
    
    Args:
        classifier: Classifier object with fit/predict methods
        X: Feature data
        y: Labels
        cv: Number of folds
        
    Returns:
        Dict[str, List[float]]: Cross-validation scores
    """
    logger.info(f"Performing {cv}-fold cross-validation...")
    
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    
    scores = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': []
    }
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        logger.info(f"Fold {fold}/{cv}...")
        
        X_train = [X[i] for i in train_idx]
        X_val = [X[i] for i in val_idx]
        y_train = [y[i] for i in train_idx]
        y_val = [y[i] for i in val_idx]
        
        # Train
        classifier.train(X_train, y_train)
        
        # Predict
        y_pred = classifier.predict(X_val)
        
        # Score
        scores['accuracy'].append(accuracy_score(y_val, y_pred))
        scores['precision'].append(precision_score(y_val, y_pred, average='weighted', zero_division=0))
        scores['recall'].append(recall_score(y_val, y_pred, average='weighted', zero_division=0))
        scores['f1'].append(f1_score(y_val, y_pred, average='weighted', zero_division=0))
    
    return scores


def evaluate_pipeline(
    pipeline,
    X_test: List[str],
    y_test: List[str],
    output_dir: str = "report"
) -> Dict[str, any]:
    """
    Comprehensive pipeline evaluation.
    
    Args:
        pipeline: NewsAnalysisPipeline instance
        X_test: Test texts
        y_test: Test labels
        output_dir: Directory to save evaluation outputs
        
    Returns:
        Dict[str, any]: Evaluation results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Preprocess test data
    X_test_processed = [pipeline.preprocessor.preprocess(text) for text in X_test]
    
    # Predict
    y_pred = pipeline.classifier.predict(X_test_processed)
    
    # Create evaluator
    evaluator = ModelEvaluator(y_test, y_pred)
    
    # Generate report
    report_path = os.path.join(output_dir, "evaluation_report.txt")
    report = evaluator.generate_report(report_path)
    print(report)
    
    # Generate plots
    evaluator.plot_confusion_matrix(
        save_path=os.path.join(output_dir, "confusion_matrix.png")
    )
    evaluator.plot_per_class_metrics(
        save_path=os.path.join(output_dir, "per_class_metrics.png")
    )
    evaluator.plot_class_distribution(
        save_path=os.path.join(output_dir, "class_distribution.png")
    )
    
    return {
        'metrics': evaluator.get_all_metrics(),
        'per_class': evaluator.get_per_class_metrics(),
        'confusion_matrix': evaluator.get_confusion_matrix()
    }


if __name__ == "__main__":
    # Test with sample data
    from data_loader import DataLoader
    from preprocessor import TextPreprocessor
    from classifier import NewsClassifier
    
    # Load data
    loader = DataLoader("../data")
    df = loader.load_articles()
    
    # Split
    X_train, X_test, y_train, y_test = loader.get_train_test_split()
    
    # Preprocess
    preprocessor = TextPreprocessor()
    X_train_processed = [preprocessor.preprocess(text) for text in X_train]
    X_test_processed = [preprocessor.preprocess(text) for text in X_test]
    
    # Train
    clf = NewsClassifier(model_type="logistic_regression")
    clf.train(X_train_processed, y_train)
    
    # Predict
    y_pred = clf.predict(X_test_processed)
    
    # Evaluate
    evaluator = ModelEvaluator(y_test, y_pred)
    
    # Print report
    print(evaluator.generate_report())
    
    # Plot
    evaluator.plot_confusion_matrix(save_path="../report/confusion_matrix.png")
    evaluator.plot_per_class_metrics(save_path="../report/per_class_metrics.png")
