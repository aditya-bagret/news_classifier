"""
Test Script for News Classification Pipeline

This script tests all components of the pipeline with sample data.
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import logging
from pipeline import NewsAnalysisPipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Sample articles for testing
SAMPLE_ARTICLES = {
    "technology": """
    Apple Inc. CEO Tim Cook announced on January 15, 2024 that the company 
    will release a new iPhone 16 next month. The device features advanced AI 
    capabilities and improved battery life. Cook said it would be available 
    in stores starting February 20. Microsoft and Google are also planning 
    similar product launches this year.
    """,
    
    "politics": """
    President Biden met with European leaders in Brussels yesterday to discuss 
    new trade agreements. The White House announced that the United States 
    and the European Union have reached a preliminary deal. Congress will vote 
    on the bill next week. Republicans have expressed concerns about certain provisions.
    """,
    
    "sports": """
    The Los Angeles Lakers defeated the Boston Celtics 112-108 in an intense 
    game last night. LeBron James scored 35 points and had 10 assists. 
    Anthony Davis added 28 points and 12 rebounds. The team will play their 
    next game against the Golden State Warriors on Friday.
    """,
    
    "science": """
    NASA scientists announced the discovery of a new exoplanet yesterday. 
    The planet, located 100 light-years from Earth in the habitable zone, 
    may have conditions suitable for life. The findings were published in 
    the journal Nature. Researchers used the James Webb Space Telescope for observations.
    """,
    
    "business": """
    Tesla reported record quarterly earnings yesterday, exceeding analyst expectations. 
    The company's stock price rose 8% in after-hours trading. CEO Elon Musk 
    attributed the strong performance to increased production capacity. 
    Tesla plans to open new factories in India and Mexico next year.
    """
}


def test_preprocessor():
    """Test text preprocessor."""
    from preprocessor import TextPreprocessor
    
    logger.info("\n" + "="*60)
    logger.info("Testing Text Preprocessor")
    logger.info("="*60)
    
    preprocessor = TextPreprocessor()
    text = SAMPLE_ARTICLES['technology']
    
    processed = preprocessor.preprocess(text)
    tokens = preprocessor.get_tokens(text)
    pos_tags = preprocessor.get_pos_tags(text)
    
    logger.info(f"Original length: {len(text)} chars")
    logger.info(f"Processed length: {len(processed)} chars")
    logger.info(f"Number of tokens: {len(tokens)}")
    logger.info(f"Sample POS tags: {pos_tags[:10]}")
    
    return True


def test_classifier():
    """Test classifier."""
    from data_loader import DataLoader
    from preprocessor import TextPreprocessor
    from classifier import NewsClassifier
    
    logger.info("\n" + "="*60)
    logger.info("Testing Classifier")
    logger.info("="*60)
    
    # Load data
    loader = DataLoader("data")
    df = loader.load_articles()
    
    # Split
    X_train, X_test, y_train, y_test = loader.get_train_test_split(test_size=0.2)
    
    # Preprocess
    preprocessor = TextPreprocessor()
    X_train_proc = [preprocessor.preprocess(t) for t in X_train[:100]]  # Limit for testing
    X_test_proc = [preprocessor.preprocess(t) for t in X_test[:20]]
    y_train = y_train[:100]
    y_test = y_test[:20]
    
    # Train
    clf = NewsClassifier(model_type="naive_bayes")
    clf.train(X_train_proc, y_train)
    
    # Predict
    predictions = clf.predict(X_test_proc)
    
    logger.info(f"Trained on {len(X_train_proc)} samples")
    logger.info(f"Predicted {len(predictions)} samples")
    logger.info(f"Sample predictions: {predictions[:5]}")
    
    return True


def test_ner():
    """Test NER extractor."""
    from ner_extractor import NERExtractor
    
    logger.info("\n" + "="*60)
    logger.info("Testing NER Extractor")
    logger.info("="*60)
    
    ner = NERExtractor()
    text = SAMPLE_ARTICLES['technology']
    
    entities = ner.extract_entities(text)
    
    for entity_type, entity_list in entities.items():
        logger.info(f"{entity_type}: {len(entity_list)} entities")
        for ent in entity_list[:3]:
            logger.info(f"  - {ent['text']}")
    
    return True


def test_svo_extractor():
    """Test SVO extractor."""
    from svo_extractor import SVOExtractor
    
    logger.info("\n" + "="*60)
    logger.info("Testing SVO Extractor")
    logger.info("="*60)
    
    svo_ext = SVOExtractor()
    text = SAMPLE_ARTICLES['technology']
    
    svos = svo_ext.extract_svo(text)
    
    logger.info(f"Found {len(svos)} SVO triples")
    for svo in svos[:5]:
        logger.info(f"  [{svo.subject}] --{svo.verb}--> [{svo.object}]")
    
    return True


def test_wsd():
    """Test word sense disambiguation."""
    from wsd import WordSenseDisambiguator
    
    logger.info("\n" + "="*60)
    logger.info("Testing Word Sense Disambiguation")
    logger.info("="*60)
    
    wsd = WordSenseDisambiguator()
    text = "I went to the bank to deposit money."
    
    senses = wsd.disambiguate_text(text)
    
    for sense in senses:
        logger.info(f"Word: {sense['word']}")
        logger.info(f"  Definition: {sense['definition']}")
        logger.info(f"  Confidence: {sense['confidence']}")
    
    return True


def test_coref_resolver():
    """Test coreference resolver."""
    from coref_resolver import CoreferenceResolver
    
    logger.info("\n" + "="*60)
    logger.info("Testing Coreference Resolver")
    logger.info("="*60)
    
    coref = CoreferenceResolver()
    text = """
    Apple CEO Tim Cook announced that he will visit London next week.
    The company plans to open a new office there.
    """
    
    result = coref.resolve_coreferences(text)
    
    logger.info(f"Found {result['num_chains']} coreference chains")
    for chain in result['coreference_chains']:
        logger.info(f"Main entity: {chain['main_entity']}")
        mentions = [m['text'] for m in chain['mentions']]
        logger.info(f"Mentions: {' → '.join(mentions)}")
    
    return True


def test_full_pipeline():
    """Test full pipeline."""
    logger.info("\n" + "="*60)
    logger.info("Testing Full Pipeline")
    logger.info("="*60)
    
    pipeline = NewsAnalysisPipeline(load_pretrained=False)
    
    for category, text in SAMPLE_ARTICLES.items():
        logger.info(f"\n--- Testing {category.upper()} article ---")
        
        results = pipeline.analyze(text)
        
        logger.info(f"Category: {results['category']}")
        logger.info(f"Entities found: {sum(len(v) for v in results['entities'].values())}")
        logger.info(f"SVO triples: {len(results['svo'])}")
        logger.info(f"Word senses: {len(results['word_senses'])}")
        logger.info(f"Coref chains: {results['coref'].get('num_chains', 0)}")
    
    return True


def run_all_tests():
    """Run all tests."""
    logger.info("\n" + "="*70)
    logger.info("NEWS CLASSIFICATION PIPELINE - TEST SUITE")
    logger.info("="*70)
    
    tests = [
        ("Preprocessor", test_preprocessor),
        ("NER Extractor", test_ner),
        ("SVO Extractor", test_svo_extractor),
        ("Word Sense Disambiguation", test_wsd),
        ("Coreference Resolver", test_coref_resolver),
        ("Full Pipeline", test_full_pipeline),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            logger.info(f"\n{'='*60}")
            logger.info(f"Running {name} Test...")
            logger.info('='*60)
            
            if test_func():
                logger.info(f"✅ {name} test PASSED")
                passed += 1
            else:
                logger.error(f"❌ {name} test FAILED")
                failed += 1
                
        except Exception as e:
            logger.error(f"❌ {name} test FAILED with exception: {e}")
            failed += 1
    
    logger.info("\n" + "="*70)
    logger.info(f"TEST RESULTS: {passed} passed, {failed} failed")
    logger.info("="*70)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
