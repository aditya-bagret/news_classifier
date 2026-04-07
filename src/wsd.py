"""
Word Sense Disambiguation (WSD) Module for News Classification Pipeline

This module implements the Lesk algorithm for WSD using WordNet.
Identifies the correct meaning of words in context.
"""

import logging
from typing import List, Dict, Optional, Tuple
from collections import Counter
import nltk
from nltk.corpus import wordnet as wn
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
import re

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)


class WordSenseDisambiguator:
    """
    Word Sense Disambiguator using the Lesk algorithm.
    
    Determines the correct meaning of polysemous words in context.
    
    Attributes:
        stop_words: Set of stopwords to ignore
    """
    
    def __init__(self, remove_stopwords: bool = True):
        """
        Initialize WordSenseDisambiguator.
        
        Args:
            remove_stopwords: Whether to remove stopwords from context
        """
        self.remove_stopwords = remove_stopwords
        self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()
        
        # Add custom stopwords
        self.stop_words.update(['said', 'says', 'would', 'could', 'also'])
        
        # POS tag mapping (Penn Treebank to WordNet)
        self.pos_map = {
            'NN': wn.NOUN,      # Noun, singular
            'NNS': wn.NOUN,     # Noun, plural
            'NNP': wn.NOUN,     # Proper noun, singular
            'NNPS': wn.NOUN,    # Proper noun, plural
            'VB': wn.VERB,      # Verb, base form
            'VBD': wn.VERB,     # Verb, past tense
            'VBG': wn.VERB,     # Verb, gerund
            'VBN': wn.VERB,     # Verb, past participle
            'VBP': wn.VERB,     # Verb, non-3rd person singular present
            'VBZ': wn.VERB,     # Verb, 3rd person singular present
            'JJ': wn.ADJ,       # Adjective
            'JJR': wn.ADJ,      # Adjective, comparative
            'JJS': wn.ADJ,      # Adjective, superlative
            'RB': wn.ADV,       # Adverb
            'RBR': wn.ADV,      # Adverb, comparative
            'RBS': wn.ADV,      # Adverb, superlative
        }
    
    def lesk_algorithm(
        self,
        word: str,
        sentence: str,
        pos: Optional[str] = None
    ) -> Optional[wn.synset]:
        """
        Apply Lesk algorithm for word sense disambiguation.
        
        Args:
            word: Target word to disambiguate
            sentence: Context sentence
            pos: Part of speech (optional)
            
        Returns:
            Optional[wn.synset]: Best matching synset or None
        """
        # Get context (bag of words from sentence)
        context = self._get_context(sentence)
        
        # Get synsets for the word
        if pos:
            synsets = wn.synsets(word, pos=pos)
        else:
            synsets = wn.synsets(word)
        
        if not synsets:
            return None
        
        if len(synsets) == 1:
            return synsets[0]
        
        # Score each synset by overlap with context
        best_synset = None
        max_overlap = 0
        
        for synset in synsets:
            # Get signature (definition + examples)
            signature = self._get_signature(synset)
            
            # Calculate overlap
            overlap = len(context & signature)
            
            if overlap > max_overlap:
                max_overlap = overlap
                best_synset = synset
        
        # If no overlap, return first synset
        if best_synset is None:
            best_synset = synsets[0]
        
        return best_synset
    
    def _get_context(self, sentence: str) -> set:
        """
        Extract context words from sentence.
        
        Args:
            sentence: Input sentence
            
        Returns:
            set: Set of context words
        """
        # Tokenize and clean
        tokens = word_tokenize(sentence.lower())
        
        # Remove stopwords and non-alphabetic tokens
        if self.remove_stopwords:
            tokens = [t for t in tokens if t.isalpha() and t not in self.stop_words]
        else:
            tokens = [t for t in tokens if t.isalpha()]
        
        return set(tokens)
    
    def _get_signature(self, synset: wn.synset) -> set:
        """
        Get signature (definition + examples) of a synset.
        
        Args:
            synset: WordNet synset
            
        Returns:
            set: Set of signature words
        """
        signature = set()
        
        # Add definition words
        definition = synset.definition()
        signature.update(self._get_context(definition))
        
        # Add example words
        for example in synset.examples():
            signature.update(self._get_context(example))
        
        # Add hypernym and hyponym definitions
        for hypernym in synset.hypernyms():
            signature.update(self._get_context(hypernym.definition()))
        
        for hyponym in synset.hyponyms():
            signature.update(self._get_context(hyponym.definition()))
        
        return signature
    
    def disambiguate_word(
        self,
        word: str,
        sentence: str,
        pos: Optional[str] = None
    ) -> Dict:
        """
        Disambiguate a single word and return detailed results.
        
        Args:
            word: Target word
            sentence: Context sentence
            pos: Part of speech (optional)
            
        Returns:
            Dict: Disambiguation results
        """
        synset = self.lesk_algorithm(word, sentence, pos)
        
        if synset is None:
            return {
                'word': word,
                'synset': None,
                'definition': None,
                'examples': [],
                'lemmas': [],
                'num_senses': len(wn.synsets(word)),
                'confidence': 0.0
            }
        
        # Calculate confidence based on overlap
        context = self._get_context(sentence)
        signature = self._get_signature(synset)
        overlap = len(context & signature)
        confidence = min(1.0, overlap / max(len(signature), 1))
        
        return {
            'word': word,
            'synset': synset.name(),
            'definition': synset.definition(),
            'examples': synset.examples()[:2],  # Limit examples
            'lemmas': [lemma.name() for lemma in synset.lemmas()],
            'num_senses': len(wn.synsets(word, pos=synset.pos())),
            'confidence': confidence
        }
    
    def disambiguate_text(
        self,
        text: str,
        target_words: Optional[List[str]] = None,
        content_words_only: bool = True
    ) -> List[Dict]:
        """
        Disambiguate all content words in text.
        
        Args:
            text: Input text
            target_words: List of words to disambiguate (if None, all content words)
            content_words_only: Whether to only disambiguate nouns, verbs, adj, adv
            
        Returns:
            List[Dict]: List of disambiguation results
        """
        # Tokenize and POS tag
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        
        results = []
        processed = set()
        
        for word, pos in pos_tags:
            word_lower = word.lower()
            
            # Skip if already processed
            if word_lower in processed:
                continue
            
            # Skip stopwords and short words
            if len(word) < 3 or word_lower in self.stop_words:
                continue
            
            # Filter by target words if specified
            if target_words and word_lower not in [w.lower() for w in target_words]:
                continue
            
            # Filter by content words
            if content_words_only and pos not in self.pos_map:
                continue
            
            # Map POS tag
            wn_pos = self.pos_map.get(pos)
            
            # Disambiguate
            result = self.disambiguate_word(word_lower, text, wn_pos)
            
            # Only include if word has multiple senses
            if result['num_senses'] > 1:
                result['pos'] = pos
                results.append(result)
                processed.add(word_lower)
        
        return results
    
    def get_word_senses(self, word: str, pos: Optional[str] = None) -> List[Dict]:
        """
        Get all possible senses of a word.
        
        Args:
            word: Target word
            pos: Part of speech filter
            
        Returns:
            List[Dict]: List of sense information
        """
        synsets = wn.synsets(word, pos=pos) if pos else wn.synsets(word)
        
        senses = []
        for i, synset in enumerate(synsets, 1):
            senses.append({
                'sense_number': i,
                'synset': synset.name(),
                'definition': synset.definition(),
                'examples': synset.examples()[:2],
                'lemmas': [lemma.name() for lemma in synset.lemmas()]
            })
        
        return senses
    
    def compare_senses(self, word1: str, word2: str) -> float:
        """
        Calculate semantic similarity between two words.
        
        Args:
            word1: First word
            word2: Second word
            
        Returns:
            float: Similarity score (0-1)
        """
        synsets1 = wn.synsets(word1)
        synsets2 = wn.synsets(word2)
        
        if not synsets1 or not synsets2:
            return 0.0
        
        max_sim = 0.0
        
        for syn1 in synsets1:
            for syn2 in synsets2:
                try:
                    sim = syn1.path_similarity(syn2)
                    if sim and sim > max_sim:
                        max_sim = sim
                except:
                    continue
        
        return max_sim
    
    def get_semantic_relations(self, word: str) -> Dict:
        """
        Get semantic relations for a word.
        
        Args:
            word: Target word
            
        Returns:
            Dict: Semantic relations
        """
        synsets = wn.synsets(word)
        
        if not synsets:
            return {}
        
        synset = synsets[0]  # Use first sense
        
        return {
            'synonyms': [lemma.name() for lemma in synset.lemmas()],
            'antonyms': [ant.name() for lemma in synset.lemmas() for ant in lemma.antonyms()],
            'hypernyms': [h.name() for h in synset.hypernyms()],
            'hyponyms': [h.name() for h in synset.hyponyms()[:5]],
            'meronyms': [m.name() for m in synset.part_meronyms()[:5]],
            'holonyms': [h.name() for h in synset.part_holonyms()[:5]]
        }


def disambiguate(text: str, target_words: Optional[List[str]] = None) -> List[Dict]:
    """
    Convenience function for word sense disambiguation.
    
    Args:
        text: Input text
        target_words: Words to disambiguate
        
    Returns:
        List[Dict]: Disambiguation results
    """
    wsd = WordSenseDisambiguator()
    return wsd.disambiguate_text(text, target_words)


if __name__ == "__main__":
    # Test the WSD module
    wsd = WordSenseDisambiguator()
    
    # Test sentences with ambiguous words
    test_sentences = [
        "I went to the bank to deposit money.",  # bank (financial)
        "The river bank was covered with flowers.",  # bank (riverside)
        "The pitcher threw the ball.",  # pitcher (container vs person)
        "He poured water from the pitcher.",  # pitcher (container)
    ]
    
    for sentence in test_sentences:
        print(f"\nSentence: {sentence}")
        print("="*60)
        
        results = wsd.disambiguate_text(sentence)
        
        for result in results:
            print(f"\nWord: {result['word']}")
            print(f"  POS: {result.get('pos', 'N/A')}")
            print(f"  Synset: {result['synset']}")
            print(f"  Definition: {result['definition']}")
            print(f"  Confidence: {result['confidence']:.2f}")
            print(f"  Number of senses: {result['num_senses']}")
    
    # Test semantic similarity
    print("\n\nSemantic Similarity:")
    print("="*60)
    pairs = [('car', 'automobile'), ('car', 'boat'), ('happy', 'joyful')]
    for w1, w2 in pairs:
        sim = wsd.compare_senses(w1, w2)
        print(f"{w1} - {w2}: {sim:.3f}")
