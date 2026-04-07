"""
N-gram Model Module for News Classification Pipeline

This module builds bigram and trigram frequency tables per category.
Useful for understanding language patterns in different news categories.
"""

import logging
from typing import List, Dict, Tuple, Counter
from collections import defaultdict
import nltk
from nltk import ngrams, FreqDist
from nltk.corpus import stopwords
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class NgramModel:
    """
    N-gram model for analyzing word sequences in text.
    
    Builds frequency tables for bigrams and trigrams per category.
    
    Attributes:
        ngram_freq: Dictionary storing n-gram frequencies per category
        stop_words: Set of stopwords to filter
    """
    
    def __init__(self, remove_stopwords: bool = True):
        """
        Initialize NgramModel.
        
        Args:
            remove_stopwords: Whether to remove stopwords from n-grams
        """
        self.ngram_freq = defaultdict(lambda: defaultdict(FreqDist))
        self.remove_stopwords = remove_stopwords
        self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()
        
        # Add custom stopwords
        self.stop_words.update(['said', 'says', 'would', 'could', 'also'])
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List[str]: List of tokens
        """
        tokens = nltk.word_tokenize(text.lower())
        
        # Filter stopwords and non-alphabetic tokens
        if self.remove_stopwords:
            tokens = [t for t in tokens if t.isalpha() and t not in self.stop_words]
        else:
            tokens = [t for t in tokens if t.isalpha()]
        
        return tokens
    
    def build_ngrams(
        self,
        texts: List[str],
        labels: List[str],
        n_values: List[int] = [2, 3]
    ) -> None:
        """
        Build n-gram frequency tables from texts.
        
        Args:
            texts: List of texts
            labels: List of category labels
            n_values: List of n-gram sizes to build (default: bigrams, trigrams)
        """
        logger.info(f"Building n-grams for n={n_values}")
        
        for text, label in zip(texts, labels):
            tokens = self.tokenize(text)
            
            for n in n_values:
                if len(tokens) >= n:
                    text_ngrams = list(ngrams(tokens, n))
                    self.ngram_freq[label][n].update(text_ngrams)
        
        logger.info("N-gram frequency tables built successfully")
    
    def get_top_ngrams(
        self,
        category: str,
        n: int = 2,
        top_k: int = 20
    ) -> List[Tuple[Tuple[str, ...], int]]:
        """
        Get top k n-grams for a category.
        
        Args:
            category: Category label
            n: N-gram size
            top_k: Number of top n-grams to return
            
        Returns:
            List[Tuple[Tuple[str, ...], int]]: Top n-grams with frequencies
        """
        if category not in self.ngram_freq:
            logger.warning(f"Category '{category}' not found in n-gram model")
            return []
        
        return self.ngram_freq[category][n].most_common(top_k)
    
    def get_ngram_probability(
        self,
        category: str,
        ngram: Tuple[str, ...]
    ) -> float:
        """
        Get probability of an n-gram in a category.
        
        Args:
            category: Category label
            ngram: N-gram tuple
            
        Returns:
            float: Probability of the n-gram
        """
        n = len(ngram)
        
        if category not in self.ngram_freq or n not in self.ngram_freq[category]:
            return 0.0
        
        freq_dist = self.ngram_freq[category][n]
        ngram_count = freq_dist[ngram]
        total_count = sum(freq_dist.values())
        
        if total_count == 0:
            return 0.0
        
        return ngram_count / total_count
    
    def get_category_ngram_score(
        self,
        text: str,
        category: str,
        n: int = 2
    ) -> float:
        """
        Calculate n-gram similarity score between text and category.
        
        Args:
            text: Input text
            category: Category to compare against
            n: N-gram size
            
        Returns:
            float: Similarity score (higher = more similar)
        """
        tokens = self.tokenize(text)
        
        if len(tokens) < n:
            return 0.0
        
        text_ngrams = list(ngrams(tokens, n))
        
        if not text_ngrams:
            return 0.0
        
        score = 0.0
        for ngram in text_ngrams:
            score += self.get_ngram_probability(category, ngram)
        
        return score / len(text_ngrams)
    
    def find_discriminative_ngrams(
        self,
        category: str,
        n: int = 2,
        top_k: int = 20
    ) -> List[Tuple[Tuple[str, ...], float]]:
        """
        Find n-grams that are most discriminative for a category.
        
        Args:
            category: Category label
            n: N-gram size
            top_k: Number of top discriminative n-grams
            
        Returns:
            List[Tuple[Tuple[str, ...], float]]: Discriminative n-grams with scores
        """
        if category not in self.ngram_freq:
            return []
        
        category_ngrams = self.ngram_freq[category][n]
        other_categories = [c for c in self.ngram_freq.keys() if c != category]
        
        discriminative = []
        
        for ngram, count in category_ngrams.items():
            if count < 3:  # Filter rare n-grams
                continue
            
            # Calculate category-specific score
            cat_prob = self.get_ngram_probability(category, ngram)
            
            # Calculate average probability in other categories
            other_probs = [
                self.get_ngram_probability(other_cat, ngram)
                for other_cat in other_categories
            ]
            avg_other_prob = sum(other_probs) / len(other_probs) if other_probs else 0
            
            # Discriminative score: ratio of category prob to avg other prob
            if avg_other_prob > 0:
                score = cat_prob / avg_other_prob
            else:
                score = cat_prob * 10  # Boost unique n-grams
            
            discriminative.append((ngram, score))
        
        # Sort by score and return top k
        discriminative.sort(key=lambda x: x[1], reverse=True)
        return discriminative[:top_k]
    
    def get_ngram_report(self, top_k: int = 10) -> Dict[str, Dict]:
        """
        Generate a comprehensive n-gram report for all categories.
        
        Args:
            top_k: Number of top n-grams to include
            
        Returns:
            Dict[str, Dict]: Report with top bigrams and trigrams per category
        """
        report = {}
        
        for category in self.ngram_freq.keys():
            report[category] = {
                'top_bigrams': self.get_top_ngrams(category, n=2, top_k=top_k),
                'top_trigrams': self.get_top_ngrams(category, n=3, top_k=top_k),
                'discriminative_bigrams': self.find_discriminative_ngrams(category, n=2, top_k=top_k)
            }
        
        return report
    
    def save(self, filepath: str) -> None:
        """
        Save n-gram model to file.
        
        Args:
            filepath: Path to save the model
        """
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(dict(self.ngram_freq), f)
        logger.info(f"Saved n-gram model to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load n-gram model from file.
        
        Args:
            filepath: Path to load the model from
        """
        import pickle
        with open(filepath, 'rb') as f:
            loaded_freq = pickle.load(f)
            self.ngram_freq = defaultdict(lambda: defaultdict(FreqDist))
            for cat, ngrams_dict in loaded_freq.items():
                for n, freq_dist in ngrams_dict.items():
                    self.ngram_freq[cat][n] = freq_dist
        logger.info(f"Loaded n-gram model from {filepath}")


def build_category_ngrams(
    df: pd.DataFrame,
    text_column: str = 'text',
    category_column: str = 'category'
) -> NgramModel:
    """
    Convenience function to build n-gram model from DataFrame.
    
    Args:
        df: DataFrame with texts and categories
        text_column: Name of text column
        category_column: Name of category column
        
    Returns:
        NgramModel: Trained n-gram model
    """
    model = NgramModel()
    model.build_ngrams(
        texts=df[text_column].tolist(),
        labels=df[category_column].tolist()
    )
    return model


if __name__ == "__main__":
    # Test with sample data
    sample_texts = [
        "The government announced new policies for economic growth today.",
        "Apple released a new iPhone with advanced features.",
        "The football team won the championship last night.",
        "Scientists discovered a new species in the Amazon rainforest."
    ]
    sample_labels = ['POLITICS', 'TECHNOLOGY', 'SPORTS', 'SCIENCE']
    
    # Build n-gram model
    model = NgramModel()
    model.build_ngrams(sample_texts, sample_labels)
    
    # Print top bigrams per category
    print("Top Bigrams per Category:")
    print("="*50)
    for category in sample_labels:
        top_bigrams = model.get_top_ngrams(category, n=2, top_k=5)
        print(f"\n{category}:")
        for bigram, freq in top_bigrams:
            print(f"  {' '.join(bigram)}: {freq}")
