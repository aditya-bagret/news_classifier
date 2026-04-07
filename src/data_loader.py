"""
Data Loader Module for News Classification Pipeline

This module handles loading and managing news article datasets.
Supports CSV format with columns: text, headline, category
"""

import pandas as pd
import os
import logging
from typing import Tuple, Optional
from sklearn.datasets import fetch_20newsgroups
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DataLoader:
    """
    DataLoader class for loading and managing news article datasets.
    
    Attributes:
        data_path (str): Path to the data directory
        articles_df (pd.DataFrame): Loaded articles dataframe
    """
    
    def __init__(self, data_path: str = "data"):
        """
        Initialize DataLoader with data path.
        
        Args:
            data_path: Path to the data directory
        """
        self.data_path = data_path
        self.articles_df = None
        
    def load_articles(self, filename: str = "articles.csv") -> pd.DataFrame:
        """
        Load articles from CSV file.
        
        Args:
            filename: Name of the CSV file
            
        Returns:
            pd.DataFrame: DataFrame with columns [text, headline, category]
            
        Raises:
            FileNotFoundError: If the CSV file doesn't exist
        """
        filepath = os.path.join(self.data_path, filename)
        
        if not os.path.exists(filepath):
            logger.warning(f"File {filepath} not found. Creating sample dataset...")
            self._create_sample_dataset(filepath)
        
        try:
            self.articles_df = pd.read_csv(filepath)
            logger.info(f"Loaded {len(self.articles_df)} articles from {filepath}")
            
            # Validate required columns
            required_cols = ['text', 'category']
            missing_cols = [col for col in required_cols if col not in self.articles_df.columns]
            
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Add headline column if missing
            if 'headline' not in self.articles_df.columns:
                self.articles_df['headline'] = self.articles_df['text'].apply(
                    lambda x: x[:100] + "..." if len(x) > 100 else x
                )
            
            return self.articles_df
            
        except Exception as e:
            logger.error(f"Error loading articles: {e}")
            raise
    
    def _create_sample_dataset(self, filepath: str, n_samples: int = 1000):
        """
        Create a sample dataset using 20 newsgroups if no CSV exists.
        
        Args:
            filepath: Path to save the sample dataset
            n_samples: Number of samples to generate per category
        """
        logger.info("Fetching 20 newsgroups dataset...")
        
        # Fetch 20 newsgroups dataset
        newsgroups = fetch_20newsgroups(
            subset='train',
            remove=('headers', 'footers', 'quotes'),
            random_state=42
        )
        
        # Map to broader categories
        category_mapping = {
            'comp.graphics': 'TECHNOLOGY',
            'comp.os.ms-windows.misc': 'TECHNOLOGY',
            'comp.sys.ibm.pc.hardware': 'TECHNOLOGY',
            'comp.sys.mac.hardware': 'TECHNOLOGY',
            'comp.windows.x': 'TECHNOLOGY',
            'rec.autos': 'AUTOMOTIVE',
            'rec.motorcycles': 'AUTOMOTIVE',
            'rec.sport.baseball': 'SPORTS',
            'rec.sport.hockey': 'SPORTS',
            'sci.crypt': 'SCIENCE',
            'sci.electronics': 'SCIENCE',
            'sci.med': 'SCIENCE',
            'sci.space': 'SCIENCE',
            'misc.forsale': 'BUSINESS',
            'talk.politics.misc': 'POLITICS',
            'talk.politics.guns': 'POLITICS',
            'talk.politics.mideast': 'POLITICS',
            'talk.religion.misc': 'RELIGION',
            'alt.atheism': 'RELIGION',
            'soc.religion.christian': 'RELIGION'
        }
        
        # Create dataframe
        texts = []
        headlines = []
        categories = []
        
        for text, target in zip(newsgroups.data, newsgroups.target):
            if len(text.strip()) > 50:  # Filter out very short texts
                category = category_mapping.get(newsgroups.target_names[target], 'OTHER')
                texts.append(text)
                headlines.append(text[:100].replace('\n', ' ') + "...")
                categories.append(category)
        
        # Balance dataset
        df = pd.DataFrame({
            'text': texts,
            'headline': headlines,
            'category': categories
        })
        
        # Sample evenly from each category
        balanced_dfs = []
        for cat in df['category'].unique():
            cat_df = df[df['category'] == cat]
            if len(cat_df) > n_samples:
                cat_df = cat_df.sample(n=n_samples, random_state=42)
            balanced_dfs.append(cat_df)
        
        df = pd.concat(balanced_dfs, ignore_index=True)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
        
        # Save to CSV
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        logger.info(f"Created sample dataset with {len(df)} articles at {filepath}")
    
    def get_train_test_split(self, test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """
        Split data into training and testing sets.
        
        Args:
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        if self.articles_df is None:
            raise ValueError("No data loaded. Call load_articles() first.")
        
        from sklearn.model_selection import train_test_split
        
        X = self.articles_df['text']
        y = self.articles_df['category']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Train set: {len(X_train)}, Test set: {len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def get_category_distribution(self) -> pd.Series:
        """
        Get distribution of categories in the dataset.
        
        Returns:
            pd.Series: Category counts
        """
        if self.articles_df is None:
            raise ValueError("No data loaded. Call load_articles() first.")
        
        return self.articles_df['category'].value_counts()
    
    def get_sample_by_category(self, category: str, n: int = 5) -> pd.DataFrame:
        """
        Get sample articles from a specific category.
        
        Args:
            category: Category name
            n: Number of samples to return
            
        Returns:
            pd.DataFrame: Sample articles
        """
        if self.articles_df is None:
            raise ValueError("No data loaded. Call load_articles() first.")
        
        cat_df = self.articles_df[self.articles_df['category'] == category]
        return cat_df.sample(min(n, len(cat_df)), random_state=42)


def load_articles(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience function to load articles.
    
    Args:
        filepath: Path to CSV file. If None, uses default path.
        
    Returns:
        pd.DataFrame: Loaded articles
    """
    loader = DataLoader()
    return loader.load_articles()


if __name__ == "__main__":
    # Test the data loader
    loader = DataLoader("../data")
    df = loader.load_articles()
    print(f"\nDataset shape: {df.shape}")
    print(f"\nCategory distribution:")
    print(loader.get_category_distribution())
    print(f"\nSample article:")
    print(df.iloc[0]['text'][:500])
