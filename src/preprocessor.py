"""
Text Preprocessing Module for News Classification Pipeline

This module handles all text preprocessing tasks including:
- Tokenization
- Lowercasing
- Stopword removal
- Lemmatization
- Punctuation removal
"""

import re
import string
import logging
from typing import List, Union
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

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

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)


class TextPreprocessor:
    """
    TextPreprocessor class for cleaning and normalizing text data.
    
    Uses spaCy for lemmatization and NLTK for tokenization.
    
    Attributes:
        nlp: spaCy language model
        stop_words: Set of stopwords to remove
        remove_punctuation: Whether to remove punctuation
        lowercase: Whether to convert to lowercase
        lemmatize: Whether to apply lemmatization
    """
    
    def __init__(
        self,
        language: str = "en",
        remove_stopwords: bool = True,
        remove_punctuation: bool = True,
        lowercase: bool = True,
        lemmatize: bool = True
    ):
        """
        Initialize TextPreprocessor.
        
        Args:
            language: Language code (default: "en" for English)
            remove_stopwords: Whether to remove stopwords
            remove_punctuation: Whether to remove punctuation
            lowercase: Whether to convert to lowercase
            lemmatize: Whether to apply lemmatization
        """
        self.remove_stopwords = remove_stopwords
        self.remove_punctuation = remove_punctuation
        self.lowercase = lowercase
        self.lemmatize = lemmatize
        
        # Load spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("Loaded spaCy model: en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Installing...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load stopwords
        if self.remove_stopwords:
            self.stop_words = set(stopwords.words('english'))
            # Add domain-specific stopwords
            self.stop_words.update(['said', 'says', 'would', 'could', 'also', 'one', 'two'])
        else:
            self.stop_words = set()
    
    def clean_text(self, text: str) -> str:
        """
        Clean raw text by removing special characters, URLs, etc.
        
        Args:
            text: Raw input text
            
        Returns:
            str: Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove non-alphabetic characters (keep spaces)
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List[str]: List of tokens
        """
        return word_tokenize(text)
    
    def remove_punctuation_tokens(self, tokens: List[str]) -> List[str]:
        """
        Remove punctuation from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List[str]: Tokens without punctuation
        """
        if not self.remove_punctuation:
            return tokens
        
        punct_set = set(string.punctuation)
        return [token for token in tokens if token not in punct_set]
    
    def filter_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List[str]: Tokens without stopwords
        """
        if not self.remove_stopwords:
            return tokens
        
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens using spaCy.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List[str]: Lemmatized tokens
        """
        if not self.lemmatize:
            return tokens
        
        # Join tokens and process with spaCy
        text = ' '.join(tokens)
        doc = self.nlp(text)
        
        # Extract lemmas, filtering out stopwords if required
        lemmas = []
        for token in doc:
            if not token.is_space:
                if self.remove_stopwords and token.lemma_.lower() in self.stop_words:
                    continue
                if self.remove_punctuation and token.is_punct:
                    continue
                lemmas.append(token.lemma_.lower() if self.lowercase else token.lemma_)
        
        return lemmas
    
    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Raw input text
            
        Returns:
            str: Preprocessed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove punctuation
        tokens = self.remove_punctuation_tokens(tokens)
        
        # Filter stopwords (before lemmatization for efficiency)
        tokens = self.filter_stopwords(tokens)
        
        # Lemmatize
        if self.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        # Join back to string
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of raw texts
            
        Returns:
            List[str]: List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]
    
    def get_tokens(self, text: str) -> List[str]:
        """
        Get tokens from text without joining back.
        
        Args:
            text: Input text
            
        Returns:
            List[str]: List of tokens
        """
        text = self.clean_text(text)
        if self.lowercase:
            text = text.lower()
        
        tokens = self.tokenize(text)
        tokens = self.remove_punctuation_tokens(tokens)
        tokens = self.filter_stopwords(tokens)
        
        if self.lemmatize:
            tokens = self.lemmatize_tokens(tokens)
        
        return tokens
    
    def get_pos_tags(self, text: str) -> List[tuple]:
        """
        Get part-of-speech tags for text.
        
        Args:
            text: Input text
            
        Returns:
            List[tuple]: List of (token, pos_tag) tuples
        """
        doc = self.nlp(text)
        return [(token.text, token.pos_) for token in doc if not token.is_space]


def preprocess_text(text: str, **kwargs) -> str:
    """
    Convenience function for one-off text preprocessing.
    
    Args:
        text: Raw input text
        **kwargs: Additional arguments for TextPreprocessor
        
    Returns:
        str: Preprocessed text
    """
    preprocessor = TextPreprocessor(**kwargs)
    return preprocessor.preprocess(text)


if __name__ == "__main__":
    # Test the preprocessor
    sample_text = """
    Apple Inc. is planning to release a new iPhone next month. 
    The company said it would cost $999 and will be available at https://apple.com.
    Contact us at support@apple.com for more info!
    """
    
    preprocessor = TextPreprocessor()
    
    print("Original text:")
    print(sample_text)
    print("\n" + "="*50 + "\n")
    
    print("Preprocessed text:")
    result = preprocessor.preprocess(sample_text)
    print(result)
    print("\n" + "="*50 + "\n")
    
    print("POS tags:")
    pos_tags = preprocessor.get_pos_tags(sample_text)
    print(pos_tags[:10])
