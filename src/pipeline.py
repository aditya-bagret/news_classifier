"""
Main Pipeline Module for News Classification & Linguistic Analysis

This module integrates all components:
- Text preprocessing
- Category classification
- Named Entity Recognition
- SVO extraction
- Word Sense Disambiguation
- Coreference resolution

Provides a single analyze() function that processes articles and returns structured results.
"""

import os
import sys
import logging
from typing import Dict, List, Optional, Any
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import all modules
from preprocessor import TextPreprocessor
from classifier import NewsClassifier
from ner_extractor import NERExtractor
from svo_extractor import SVOExtractor
from wsd import WordSenseDisambiguator
from coref_resolver import CoreferenceResolver


class NewsAnalysisPipeline:
    """
    Main pipeline for news article analysis.
    
    Integrates all NLP components into a unified processing pipeline.
    
    Attributes:
        preprocessor: Text preprocessor
        classifier: News category classifier
        ner_extractor: Named entity extractor
        svo_extractor: SVO triple extractor
        wsd: Word sense disambiguator
        coref_resolver: Coreference resolver
    """
    
    def __init__(
        self,
        models_dir: str = "models",
        load_pretrained: bool = True
    ):
        """
        Initialize the analysis pipeline.
        
        Args:
            models_dir: Directory containing trained models
            load_pretrained: Whether to load pretrained models
        """
        logger.info("Initializing News Analysis Pipeline...")
        
        # Initialize components
        self.preprocessor = TextPreprocessor()
        self.ner_extractor = NERExtractor()
        self.svo_extractor = SVOExtractor()
        self.wsd = WordSenseDisambiguator()
        self.coref_resolver = CoreferenceResolver()
        
        # Initialize classifier
        self.classifier = NewsClassifier()
        if load_pretrained:
            try:
                self.classifier.load(models_dir)
                logger.info("Loaded pretrained classifier")
            except Exception as e:
                logger.warning(f"Could not load pretrained classifier: {e}")
                logger.warning("Classifier will need to be trained before use")
        
        logger.info("Pipeline initialization complete")
    
    def analyze(self, article_text: str) -> Dict[str, Any]:
        """
        Analyze a news article and return comprehensive results.
        
        This is the main entry point for the pipeline.
        
        Args:
            article_text: Raw article text to analyze
            
        Returns:
            Dict[str, Any]: Structured analysis results containing:
                - category: Predicted category
                - category_confidence: Confidence scores for each category
                - entities: Extracted named entities
                - svo: Subject-Verb-Object triples
                - word_senses: Disambiguated word senses
                - coref: Coreference resolution results
                - processed_text: Preprocessed text
        """
        if not article_text or not isinstance(article_text, str):
            raise ValueError("Invalid article text provided")
        
        logger.info("Starting article analysis...")
        
        results = {
            'category': None,
            'category_confidence': None,
            'entities': {},
            'svo': [],
            'word_senses': [],
            'coref': {},
            'processed_text': None
        }
        
        try:
            # Step 1: Preprocess text
            logger.info("Step 1: Preprocessing text...")
            processed_text = self.preprocessor.preprocess(article_text)
            results['processed_text'] = processed_text
            
            # Step 2: Classify category
            logger.info("Step 2: Classifying category...")
            if self.classifier.is_trained:
                category = self.classifier.predict([processed_text])[0]
                confidence = self.classifier.predict_proba([processed_text])[0]
                results['category'] = category
                results['category_confidence'] = {
                    cls: float(conf) 
                    for cls, conf in zip(self.classifier.classifier.classes_, confidence)
                }
            else:
                results['category'] = "UNCLASSIFIED"
                results['category_confidence'] = {}
            
            # Step 3: Extract named entities
            logger.info("Step 3: Extracting named entities...")
            entities = self.ner_extractor.extract_entities(article_text)
            results['entities'] = entities
            
            # Step 4: Extract SVO triples
            logger.info("Step 4: Extracting SVO triples...")
            svos = self.svo_extractor.extract_svo(article_text)
            results['svo'] = [svo.to_dict() for svo in svos]
            
            # Step 5: Word sense disambiguation
            logger.info("Step 5: Performing word sense disambiguation...")
            word_senses = self.wsd.disambiguate_text(article_text, content_words_only=True)
            results['word_senses'] = word_senses[:10]  # Limit to top 10
            
            # Step 6: Coreference resolution
            logger.info("Step 6: Resolving coreferences...")
            coref_result = self.coref_resolver.resolve_coreferences(article_text)
            results['coref'] = coref_result
            
            logger.info("Analysis complete!")
            
        except Exception as e:
            logger.error(f"Error during analysis: {e}")
            raise
        
        return results
    
    def analyze_batch(self, articles: List[str]) -> List[Dict[str, Any]]:
        """
        Analyze multiple articles in batch.
        
        Args:
            articles: List of article texts
            
        Returns:
            List[Dict[str, Any]]: List of analysis results
        """
        results = []
        for i, article in enumerate(articles):
            logger.info(f"Processing article {i+1}/{len(articles)}...")
            result = self.analyze(article)
            results.append(result)
        return results
    
    def get_summary(self, results: Dict[str, Any]) -> str:
        """
        Generate a human-readable summary of analysis results.
        
        Args:
            results: Analysis results from analyze()
            
        Returns:
            str: Formatted summary
        """
        summary = []
        summary.append("=" * 60)
        summary.append("NEWS ARTICLE ANALYSIS SUMMARY")
        summary.append("=" * 60)
        
        # Category
        summary.append(f"\n📰 CATEGORY: {results['category']}")
        if results['category_confidence']:
            top_conf = max(results['category_confidence'].items(), key=lambda x: x[1])
            summary.append(f"   Confidence: {top_conf[1]:.2%}")
        
        # Entities
        summary.append("\n🏢 NAMED ENTITIES:")
        for entity_type, entities in results['entities'].items():
            if entities:
                summary.append(f"   {entity_type}:")
                for ent in entities[:5]:  # Show top 5
                    summary.append(f"      - {ent['text']}")
        
        # SVO
        summary.append("\n🔗 SVO TRIPLES:")
        for svo in results['svo'][:5]:  # Show top 5
            summary.append(f"   [{svo['subject']}] --{svo['verb']}--> [{svo['object']}]")
        
        # Word senses
        summary.append("\n📖 WORD SENSES:")
        for ws in results['word_senses'][:5]:
            summary.append(f"   {ws['word']}: {ws['definition'][:60]}...")
        
        # Coreferences
        summary.append("\n🔗 COREFERENCES:")
        if results['coref'].get('num_chains', 0) > 0:
            summary.append(f"   Found {results['coref']['num_chains']} coreference chains")
        else:
            summary.append("   No coreferences found")
        
        summary.append("\n" + "=" * 60)
        
        return "\n".join(summary)
    
    def train_classifier(
        self,
        X_train: List[str],
        y_train: List[str],
        save_path: str = "models"
    ) -> None:
        """
        Train the category classifier.
        
        Args:
            X_train: Training texts
            y_train: Training labels
            save_path: Path to save trained model
        """
        logger.info("Training classifier...")
        
        # Preprocess training data
        X_train_processed = [self.preprocessor.preprocess(text) for text in X_train]
        
        # Train
        self.classifier.train(X_train_processed, y_train)
        
        # Save
        self.classifier.save(save_path)
        
        logger.info("Classifier training complete")
    
    def evaluate_classifier(
        self,
        X_test: List[str],
        y_test: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate classifier performance.
        
        Args:
            X_test: Test texts
            y_test: Test labels
            
        Returns:
            Dict[str, float]: Evaluation metrics
        """
        if not self.classifier.is_trained:
            raise ValueError("Classifier not trained")
        
        X_test_processed = [self.preprocessor.preprocess(text) for text in X_test]
        return self.classifier.evaluate(X_test_processed, y_test)


# Global pipeline instance
_pipeline_instance: Optional[NewsAnalysisPipeline] = None


def get_pipeline(models_dir: str = "models") -> NewsAnalysisPipeline:
    """
    Get or create global pipeline instance.
    
    Args:
        models_dir: Directory containing trained models
        
    Returns:
        NewsAnalysisPipeline: Pipeline instance
    """
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = NewsAnalysisPipeline(models_dir=models_dir)
    return _pipeline_instance


def analyze(article_text: str, models_dir: str = "models") -> Dict[str, Any]:
    """
    Main analysis function - single entry point for the entire pipeline.
    
    Args:
        article_text: Raw article text to analyze
        models_dir: Directory containing trained models
        
    Returns:
        Dict[str, Any]: Complete analysis results
        
    Example:
        >>> result = analyze("Apple announced new iPhone...")
        >>> print(result['category'])
        'TECHNOLOGY'
        >>> print(result['entities'])
        {'ORG': [{'text': 'Apple', ...}], ...}
    """
    pipeline = get_pipeline(models_dir)
    return pipeline.analyze(article_text)


def main():
    """Main function for testing the pipeline."""
    # Sample article
    sample_article = """
    Apple Inc. CEO Tim Cook announced on January 15, 2024 that the company 
    will release a new iPhone 16 next month. The device features advanced AI 
    capabilities and improved battery life. Cook said it would be available 
    in stores starting February 20. Microsoft and Google are also planning 
    similar product launches this year.
    """
    
    print("Testing News Analysis Pipeline")
    print("=" * 60)
    
    # Initialize pipeline (without pretrained classifier for demo)
    pipeline = NewsAnalysisPipeline(load_pretrained=False)
    
    # Analyze
    results = pipeline.analyze(sample_article)
    
    # Print summary
    print(pipeline.get_summary(results))
    
    # Print full results
    print("\n\nFULL RESULTS:")
    print("=" * 60)
    import json
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
