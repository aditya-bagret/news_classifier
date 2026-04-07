"""
Classification Module for News Classification Pipeline

This module implements:
- TF-IDF vectorization (unigrams + bigrams)
- Machine learning classifiers (Naive Bayes, Logistic Regression)
- Model training, prediction, and evaluation
- Model persistence (save/load)
"""

import os
import pickle
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NewsClassifier:
    """
    NewsClassifier class for training and predicting article categories.
    
    Uses TF-IDF for feature extraction and supports multiple ML algorithms.
    
    Attributes:
        vectorizer: TF-IDF vectorizer
        classifier: ML classifier model
        model_type: Type of classifier used
        is_trained: Whether the model has been trained
    """
    
    def __init__(
        self,
        model_type: str = "logistic_regression",
        max_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95
    ):
        """
        Initialize NewsClassifier.
        
        Args:
            model_type: Type of classifier ('naive_bayes' or 'logistic_regression')
            max_features: Maximum number of TF-IDF features
            ngram_range: Range of n-grams to extract (min_n, max_n)
            min_df: Minimum document frequency for terms
            max_df: Maximum document frequency for terms
        """
        self.model_type = model_type
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.is_trained = False
        
        # Initialize vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
            strip_accents='unicode'
        )
        
        # Initialize classifier
        if model_type == "naive_bayes":
            self.classifier = MultinomialNB(alpha=0.1)
        elif model_type == "logistic_regression":
            self.classifier = LogisticRegression(
                max_iter=1000,
                C=1.0,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        logger.info(f"Initialized {model_type} classifier with TF-IDF vectorizer")
    
    def train(self, X_train: List[str], y_train: List[str]) -> None:
        """
        Train the classifier.
        
        Args:
            X_train: List of training texts
            y_train: List of training labels
        """
        logger.info("Training classifier...")
        
        # Fit vectorizer and transform training data
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        logger.info(f"TF-IDF matrix shape: {X_train_tfidf.shape}")
        
        # Train classifier
        self.classifier.fit(X_train_tfidf, y_train)
        self.is_trained = True
        
        logger.info("Training completed successfully")
    
    def predict(self, texts: List[str]) -> List[str]:
        """
        Predict categories for given texts.
        
        Args:
            texts: List of texts to classify
            
        Returns:
            List[str]: Predicted categories
        """
        if not self.is_trained:
            raise ValueError("Classifier not trained. Call train() first.")
        
        # Transform texts
        X_tfidf = self.vectorizer.transform(texts)
        
        # Predict
        predictions = self.classifier.predict(X_tfidf)
        
        return predictions.tolist()
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """
        Get prediction probabilities for each category.
        
        Args:
            texts: List of texts to classify
            
        Returns:
            np.ndarray: Probability matrix (n_samples, n_classes)
        """
        if not self.is_trained:
            raise ValueError("Classifier not trained. Call train() first.")
        
        X_tfidf = self.vectorizer.transform(texts)
        
        if hasattr(self.classifier, 'predict_proba'):
            return self.classifier.predict_proba(X_tfidf)
        else:
            # For Naive Bayes, we can use predict_proba
            return self.classifier.predict_proba(X_tfidf)
    
    def evaluate(
        self,
        X_test: List[str],
        y_test: List[str],
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Evaluate classifier performance.
        
        Args:
            X_test: List of test texts
            y_test: List of test labels
            average: Averaging method for metrics
            
        Returns:
            Dict[str, float]: Dictionary of metrics
        """
        if not self.is_trained:
            raise ValueError("Classifier not trained. Call train() first.")
        
        # Predict
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_test, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, average=average, zero_division=0)
        }
        
        logger.info(f"Evaluation metrics: {metrics}")
        
        return metrics
    
    def get_classification_report(
        self,
        X_test: List[str],
        y_test: List[str]
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            X_test: List of test texts
            y_test: List of test labels
            
        Returns:
            str: Classification report string
        """
        y_pred = self.predict(X_test)
        return classification_report(y_test, y_pred, zero_division=0)
    
    def get_confusion_matrix(
        self,
        X_test: List[str],
        y_test: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Get confusion matrix.
        
        Args:
            X_test: List of test texts
            y_test: List of test labels
            
        Returns:
            Tuple[np.ndarray, List[str]]: Confusion matrix and class labels
        """
        y_pred = self.predict(X_test)
        classes = sorted(list(set(y_test)))
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        return cm, classes
    
    def get_top_features(self, n: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get top features for each class.
        
        Args:
            n: Number of top features to return per class
            
        Returns:
            Dict[str, List[Tuple[str, float]]]: Top features per class
        """
        if not self.is_trained:
            raise ValueError("Classifier not trained.")
        
        feature_names = self.vectorizer.get_feature_names_out()
        top_features = {}
        
        if self.model_type == "logistic_regression":
            classes = self.classifier.classes_
            for i, class_name in enumerate(classes):
                # Get coefficients for this class
                coef = self.classifier.coef_[i]
                # Get top positive features
                top_indices = np.argsort(coef)[-n:][::-1]
                top_features[class_name] = [
                    (feature_names[idx], coef[idx]) for idx in top_indices
                ]
        
        elif self.model_type == "naive_bayes":
            classes = self.classifier.classes_
            feature_log_prob = self.classifier.feature_log_prob_
            for i, class_name in enumerate(classes):
                top_indices = np.argsort(feature_log_prob[i])[-n:][::-1]
                top_features[class_name] = [
                    (feature_names[idx], feature_log_prob[i][idx]) 
                    for idx in top_indices
                ]
        
        return top_features
    
    def save(self, models_dir: str = "models") -> None:
        """
        Save trained model and vectorizer.
        
        Args:
            models_dir: Directory to save models
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model.")
        
        os.makedirs(models_dir, exist_ok=True)
        
        # Save vectorizer
        vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        logger.info(f"Saved vectorizer to {vectorizer_path}")
        
        # Save classifier
        classifier_path = os.path.join(models_dir, "classifier.pkl")
        with open(classifier_path, 'wb') as f:
            pickle.dump(self.classifier, f)
        logger.info(f"Saved classifier to {classifier_path}")
        
        # Save config
        config = {
            'model_type': self.model_type,
            'max_features': self.max_features,
            'ngram_range': self.ngram_range,
            'min_df': self.min_df,
            'max_df': self.max_df
        }
        config_path = os.path.join(models_dir, "classifier_config.pkl")
        with open(config_path, 'wb') as f:
            pickle.dump(config, f)
    
    def load(self, models_dir: str = "models") -> None:
        """
        Load trained model and vectorizer.
        
        Args:
            models_dir: Directory containing saved models
        """
        # Load vectorizer
        vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        logger.info(f"Loaded vectorizer from {vectorizer_path}")
        
        # Load classifier
        classifier_path = os.path.join(models_dir, "classifier.pkl")
        with open(classifier_path, 'rb') as f:
            self.classifier = pickle.load(f)
        logger.info(f"Loaded classifier from {classifier_path}")
        
        # Load config
        config_path = os.path.join(models_dir, "classifier_config.pkl")
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
            self.model_type = config['model_type']
        
        self.is_trained = True
        logger.info("Model loaded successfully")


def train_classifier(
    X_train: List[str],
    y_train: List[str],
    model_type: str = "logistic_regression",
    **kwargs
) -> NewsClassifier:
    """
    Convenience function to train a classifier.
    
    Args:
        X_train: Training texts
        y_train: Training labels
        model_type: Type of classifier
        **kwargs: Additional arguments for NewsClassifier
        
    Returns:
        NewsClassifier: Trained classifier
    """
    classifier = NewsClassifier(model_type=model_type, **kwargs)
    classifier.train(X_train, y_train)
    return classifier


if __name__ == "__main__":
    # Test the classifier with sample data
    from data_loader import DataLoader
    from preprocessor import TextPreprocessor
    
    # Load data
    loader = DataLoader("../data")
    df = loader.load_articles()
    
    # Preprocess
    preprocessor = TextPreprocessor()
    df['processed_text'] = df['text'].apply(preprocessor.preprocess)
    
    # Split data
    X_train, X_test, y_train, y_test = loader.get_train_test_split()
    X_train = [preprocessor.preprocess(text) for text in X_train]
    X_test = [preprocessor.preprocess(text) for text in X_test]
    
    # Train classifier
    clf = NewsClassifier(model_type="logistic_regression")
    clf.train(X_train, y_train)
    
    # Evaluate
    metrics = clf.evaluate(X_test, y_test)
    print("\nEvaluation Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(clf.get_classification_report(X_test, y_test))
    
    # Save model
    clf.save("../models")
