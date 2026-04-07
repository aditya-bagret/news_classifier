"""
Training Script for News Classification Pipeline

This script trains the classification model on the dataset.
Usage: python train.py [--model_type MODEL_TYPE] [--test_size TEST_SIZE]
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from preprocessor import TextPreprocessor
from classifier import NewsClassifier
from evaluator import ModelEvaluator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_model(
    model_type: str = "logistic_regression",
    test_size: float = 0.2,
    data_path: str = "data",
    models_dir: str = "models",
    report_dir: str = "report"
):
    """
    Train the news classification model.
    
    Args:
        model_type: Type of classifier ('logistic_regression' or 'naive_bayes')
        test_size: Proportion of data for testing
        data_path: Path to data directory
        models_dir: Path to save models
        report_dir: Path to save evaluation reports
    """
    logger.info("=" * 60)
    logger.info("News Classification Model Training")
    logger.info("=" * 60)
    
    # Create directories
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)
    
    # Load data
    logger.info("Loading dataset...")
    loader = DataLoader(data_path)
    df = loader.load_articles()
    
    logger.info(f"Dataset loaded: {len(df)} articles")
    logger.info(f"Categories: {df['category'].unique()}")
    
    # Split data
    logger.info(f"Splitting data (test_size={test_size})...")
    X_train, X_test, y_train, y_test = loader.get_train_test_split(test_size=test_size)
    
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Test samples: {len(X_test)}")
    
    # Preprocess
    logger.info("Preprocessing text...")
    preprocessor = TextPreprocessor()
    
    X_train_processed = [preprocessor.preprocess(text) for text in X_train]
    X_test_processed = [preprocessor.preprocess(text) for text in X_test]
    
    # Train classifier
    logger.info(f"Training {model_type} classifier...")
    classifier = NewsClassifier(model_type=model_type)
    classifier.train(X_train_processed, y_train)
    
    # Evaluate
    logger.info("Evaluating model...")
    y_pred = classifier.predict(X_test_processed)
    evaluator = ModelEvaluator(y_test, y_pred)
    
    # Print metrics
    metrics = evaluator.get_all_metrics()
    logger.info("\nEvaluation Metrics:")
    logger.info("-" * 40)
    for metric, value in metrics.items():
        logger.info(f"  {metric:12}: {value:.4f}")
    
    # Print classification report
    logger.info("\nClassification Report:")
    logger.info("-" * 40)
    print(evaluator.get_classification_report())
    
    # Save model
    logger.info(f"Saving model to {models_dir}...")
    classifier.save(models_dir)
    
    # Save evaluation report
    report_path = os.path.join(report_dir, "evaluation_report.txt")
    evaluator.generate_report(report_path)
    logger.info(f"Evaluation report saved to {report_path}")
    
    # Generate plots
    logger.info("Generating evaluation plots...")
    evaluator.plot_confusion_matrix(
        save_path=os.path.join(report_dir, "confusion_matrix.png")
    )
    evaluator.plot_per_class_metrics(
        save_path=os.path.join(report_dir, "per_class_metrics.png")
    )
    evaluator.plot_class_distribution(
        save_path=os.path.join(report_dir, "class_distribution.png")
    )
    
    # Get top features
    logger.info("\nTop Features per Category:")
    logger.info("-" * 40)
    top_features = classifier.get_top_features(n=10)
    for category, features in top_features.items():
        logger.info(f"\n{category}:")
        for feature, score in features[:5]:
            logger.info(f"  {feature}: {score:.4f}")
    
    logger.info("\n" + "=" * 60)
    logger.info("Training complete!")
    logger.info("=" * 60)
    
    return classifier, metrics


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Train News Classification Model"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="logistic_regression",
        choices=["logistic_regression", "naive_bayes"],
        help="Type of classifier to train"
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Proportion of data for testing"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data",
        help="Path to data directory"
    )
    parser.add_argument(
        "--models_dir",
        type=str,
        default="models",
        help="Path to save models"
    )
    parser.add_argument(
        "--report_dir",
        type=str,
        default="report",
        help="Path to save evaluation reports"
    )
    
    args = parser.parse_args()
    
    train_model(
        model_type=args.model_type,
        test_size=args.test_size,
        data_path=args.data_path,
        models_dir=args.models_dir,
        report_dir=args.report_dir
    )


if __name__ == "__main__":
    main()
