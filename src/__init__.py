"""
News Classification & Linguistic Analysis Pipeline

This package provides comprehensive NLP capabilities for news article analysis.

Modules:
    data_loader: Dataset loading utilities
    preprocessor: Text preprocessing
    classifier: Machine learning classification
    ner_extractor: Named Entity Recognition
    ngram_model: N-gram analysis
    parser: Syntactic parsing
    svo_extractor: SVO triple extraction
    wsd: Word Sense Disambiguation
    coref_resolver: Coreference resolution
    pipeline: Main integration pipeline

Example:
    >>> from src.pipeline import analyze
    >>> results = analyze("Apple announced new iPhone...")
    >>> print(results['category'])
    'TECHNOLOGY'
"""

__version__ = "1.0.0"
__author__ = "NLP Pipeline Team"

# Make key functions easily accessible
from .pipeline import analyze, NewsAnalysisPipeline
from .preprocessor import TextPreprocessor, preprocess_text
from .ner_extractor import NERExtractor, extract_entities
from .svo_extractor import SVOExtractor, extract_svo_triples
from .wsd import WordSenseDisambiguator, disambiguate
from .coref_resolver import CoreferenceResolver, resolve_coreferences

__all__ = [
    'analyze',
    'NewsAnalysisPipeline',
    'TextPreprocessor',
    'preprocess_text',
    'NERExtractor',
    'extract_entities',
    'SVOExtractor',
    'extract_svo_triples',
    'WordSenseDisambiguator',
    'disambiguate',
    'CoreferenceResolver',
    'resolve_coreferences',
]
