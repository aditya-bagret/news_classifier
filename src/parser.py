"""
Syntactic Parser Module for News Classification Pipeline

This module implements:
- Context-Free Grammar (CFG) parsing using NLTK ChartParser
- Probabilistic CFG (PCFG) parsing
- Ambiguity detection in parsing
- Parse tree generation and visualization
"""

import os
import logging
from typing import List, Optional, Tuple
import nltk
from nltk import CFG, PCFG, ChartParser, ViterbiParser
from nltk.tree import Tree
from nltk.tokenize import word_tokenize
import spacy

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class SyntacticParser:
    """
    Syntactic Parser using CFG and PCFG.
    
    Parses sentences to extract syntactic structure.
    
    Attributes:
        cfg: Context-Free Grammar
        pcfg: Probabilistic CFG
        cfg_parser: ChartParser for CFG
        pcfg_parser: ViterbiParser for PCFG
        nlp: spaCy model for POS tagging
    """
    
    def __init__(self, grammar_path: Optional[str] = None):
        """
        Initialize SyntacticParser.
        
        Args:
            grammar_path: Path to grammar file. If None, uses default grammar.
        """
        # Load spaCy for POS tagging
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Installing...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
            self.nlp = spacy.load("en_core_web_sm")
        
        # Load or create grammar
        if grammar_path and os.path.exists(grammar_path):
            self.cfg = self._load_cfg(grammar_path)
            self.pcfg = self._create_pcfg_from_cfg(self.cfg)
        else:
            self.cfg = self._create_default_cfg()
            self.pcfg = self._create_default_pcfg()
        
        # Initialize parsers
        self.cfg_parser = ChartParser(self.cfg)
        self.pcfg_parser = ViterbiParser(self.pcfg)
        
        logger.info("Syntactic parser initialized")
    
    def _load_cfg(self, grammar_path: str) -> CFG:
        """
        Load CFG from file.
        
        Args:
            grammar_path: Path to grammar file
            
        Returns:
            CFG: Loaded grammar
        """
        with open(grammar_path, 'r') as f:
            grammar_str = f.read()
        return CFG.fromstring(grammar_str)
    
    def _create_default_cfg(self) -> CFG:
        """
        Create a default CFG for English sentences.
        
        Returns:
            CFG: Default grammar
        """
        grammar_str = """
        S -> NP VP
        NP -> DT NN | DT JJ NN | NNP | PRP | NN | NNS
        VP -> VBZ NP | VBD NP | VBP NP | VB NP | MD VP | VBZ JJ | VBD JJ
        DT -> 'the' | 'a' | 'an' | 'The' | 'A'
        JJ -> 'new' | 'old' | 'big' | 'small' | 'good' | 'important'
        NN -> 'company' | 'government' | 'team' | 'report' | 'study'
        NNS -> 'companies' | 'reports' | 'studies' | 'systems'
        NNP -> 'Apple' | 'Google' | 'Microsoft' | 'Amazon'
        PRP -> 'he' | 'she' | 'it' | 'they' | 'we'
        VBZ -> 'is' | 'has' | 'says' | 'announces' | 'releases'
        VBD -> 'was' | 'were' | 'had' | 'said' | 'announced'
        VBP -> 'are' | 'have' | 'say'
        VB -> 'be' | 'have' | 'say' | 'announce' | 'release'
        MD -> 'will' | 'would' | 'can' | 'could' | 'may' | 'might'
        """
        return CFG.fromstring(grammar_str)
    
    def _create_pcfg_from_cfg(self, cfg: CFG) -> PCFG:
        """
        Convert CFG to PCFG with uniform probabilities.
        
        Args:
            cfg: Context-Free Grammar
            
        Returns:
            PCFG: Probabilistic CFG
        """
        # This is a simplified conversion - in practice, you'd train probabilities
        productions = []
        for prod in cfg.productions():
            # Assign uniform probability to each alternative
            productions.append(prod)
        
        return PCFG(cfg.start(), productions)
    
    def _create_default_pcfg(self) -> PCFG:
        """
        Create a default PCFG.
        
        Returns:
            PCFG: Default probabilistic grammar
        """
        grammar_str = """
        S -> NP VP [1.0]
        NP -> DT NN [0.3] | DT JJ NN [0.2] | NNP [0.2] | PRP [0.15] | NN [0.15]
        VP -> VBZ NP [0.25] | VBD NP [0.2] | VBP NP [0.15] | VB NP [0.15] | MD VP [0.15] | VBZ JJ [0.1]
        DT -> 'the' [0.5] | 'a' [0.3] | 'an' [0.1] | 'The' [0.08] | 'A' [0.02]
        JJ -> 'new' [0.2] | 'old' [0.15] | 'big' [0.15] | 'small' [0.15] | 'good' [0.2] | 'important' [0.15]
        NN -> 'company' [0.2] | 'government' [0.2] | 'team' [0.15] | 'report' [0.25] | 'study' [0.2]
        NNP -> 'Apple' [0.25] | 'Google' [0.25] | 'Microsoft' [0.25] | 'Amazon' [0.25]
        PRP -> 'he' [0.2] | 'she' [0.2] | 'it' [0.3] | 'they' [0.2] | 'we' [0.1]
        VBZ -> 'is' [0.3] | 'has' [0.2] | 'says' [0.2] | 'announces' [0.15] | 'releases' [0.15]
        VBD -> 'was' [0.25] | 'were' [0.15] | 'had' [0.2] | 'said' [0.25] | 'announced' [0.15]
        VBP -> 'are' [0.4] | 'have' [0.35] | 'say' [0.25]
        VB -> 'be' [0.25] | 'have' [0.25] | 'say' [0.2] | 'announce' [0.15] | 'release' [0.15]
        MD -> 'will' [0.3] | 'would' [0.2] | 'can' [0.2] | 'could' [0.15] | 'may' [0.1] | 'might' [0.05]
        """
        return PCFG.fromstring(grammar_str)
    
    def tokenize_and_tag(self, sentence: str) -> List[Tuple[str, str]]:
        """
        Tokenize sentence and get POS tags using spaCy.
        
        Args:
            sentence: Input sentence
            
        Returns:
            List[Tuple[str, str]]: List of (token, pos_tag) tuples
        """
        doc = self.nlp(sentence)
        return [(token.text, token.tag_) for token in doc]
    
    def parse_cfg(self, sentence: str) -> List[Tree]:
        """
        Parse sentence using CFG.
        
        Args:
            sentence: Input sentence
            
        Returns:
            List[Tree]: List of parse trees (may be empty if parsing fails)
        """
        try:
            # Tokenize
            tokens = word_tokenize(sentence.lower())
            
            # Parse
            trees = list(self.cfg_parser.parse(tokens))
            
            return trees
        except Exception as e:
            logger.warning(f"CFG parsing failed: {e}")
            return []
    
    def parse_pcfg(self, sentence: str) -> Optional[Tree]:
        """
        Parse sentence using PCFG (returns most probable parse).
        
        Args:
            sentence: Input sentence
            
        Returns:
            Optional[Tree]: Most probable parse tree or None
        """
        try:
            # Tokenize
            tokens = word_tokenize(sentence.lower())
            
            # Parse with Viterbi parser
            trees = list(self.pcfg_parser.parse(tokens))
            
            if trees:
                return trees[0]  # Return most probable parse
            return None
        except Exception as e:
            logger.warning(f"PCFG parsing failed: {e}")
            return None
    
    def detect_ambiguity(self, sentence: str) -> Tuple[bool, int]:
        """
        Detect syntactic ambiguity in sentence.
        
        Args:
            sentence: Input sentence
            
        Returns:
            Tuple[bool, int]: (is_ambiguous, num_parse_trees)
        """
        trees = self.parse_cfg(sentence)
        num_trees = len(trees)
        is_ambiguous = num_trees > 1
        
        return is_ambiguous, num_trees
    
    def get_parse_tree_string(self, sentence: str, use_pcfg: bool = True) -> str:
        """
        Get parse tree as a string.
        
        Args:
            sentence: Input sentence
            use_pcfg: Whether to use PCFG (otherwise CFG)
            
        Returns:
            str: Parse tree as string
        """
        if use_pcfg:
            tree = self.parse_pcfg(sentence)
        else:
            trees = self.parse_cfg(sentence)
            tree = trees[0] if trees else None
        
        if tree:
            return str(tree)
        return "No parse tree found"
    
    def extract_constituents(self, tree: Tree, label: str) -> List[List[str]]:
        """
        Extract constituents with a specific label from parse tree.
        
        Args:
            tree: Parse tree
            label: Label to extract (e.g., 'NP', 'VP')
            
        Returns:
            List[List[str]]: List of constituents
        """
        constituents = []
        
        for subtree in tree.subtrees():
            if subtree.label() == label:
                leaves = subtree.leaves()
                constituents.append(leaves)
        
        return constituents
    
    def analyze_sentence(self, sentence: str) -> dict:
        """
        Perform comprehensive syntactic analysis of a sentence.
        
        Args:
            sentence: Input sentence
            
        Returns:
            dict: Analysis results
        """
        result = {
            'sentence': sentence,
            'pos_tags': self.tokenize_and_tag(sentence),
            'cfg_parses': [],
            'pcfg_parse': None,
            'is_ambiguous': False,
            'num_parses': 0,
            'noun_phrases': [],
            'verb_phrases': []
        }
        
        # CFG parsing
        cfg_trees = self.parse_cfg(sentence)
        result['cfg_parses'] = [str(tree) for tree in cfg_trees]
        result['num_parses'] = len(cfg_trees)
        result['is_ambiguous'] = len(cfg_trees) > 1
        
        # PCFG parsing
        pcfg_tree = self.parse_pcfg(sentence)
        if pcfg_tree:
            result['pcfg_parse'] = str(pcfg_tree)
            result['noun_phrases'] = self.extract_constituents(pcfg_tree, 'NP')
            result['verb_phrases'] = self.extract_constituents(pcfg_tree, 'VP')
        
        return result
    
    def analyze_text(self, text: str) -> List[dict]:
        """
        Analyze all sentences in a text.
        
        Args:
            text: Input text
            
        Returns:
            List[dict]: Analysis results for each sentence
        """
        doc = self.nlp(text)
        results = []
        
        for sent in doc.sents:
            result = self.analyze_sentence(sent.text)
            results.append(result)
        
        return results


def parse_sentence(sentence: str, use_pcfg: bool = True) -> Optional[Tree]:
    """
    Convenience function to parse a sentence.
    
    Args:
        sentence: Input sentence
        use_pcfg: Whether to use PCFG
        
    Returns:
        Optional[Tree]: Parse tree
    """
    parser = SyntacticParser()
    if use_pcfg:
        return parser.parse_pcfg(sentence)
    else:
        trees = parser.parse_cfg(sentence)
        return trees[0] if trees else None


if __name__ == "__main__":
    # Test the parser
    parser = SyntacticParser()
    
    test_sentences = [
        "Apple announces new iPhone",
        "The company released a report",
        "Google says AI is important"
    ]
    
    for sentence in test_sentences:
        print(f"\nSentence: {sentence}")
        print("="*50)
        
        # POS tags
        pos_tags = parser.tokenize_and_tag(sentence)
        print(f"POS Tags: {pos_tags}")
        
        # Parse
        tree = parser.parse_pcfg(sentence)
        if tree:
            print(f"\nParse Tree:\n{tree}")
            
            # Extract phrases
            nps = parser.extract_constituents(tree, 'NP')
            vps = parser.extract_constituents(tree, 'VP')
            print(f"\nNoun Phrases: {nps}")
            print(f"Verb Phrases: {vps}")
        else:
            print("No parse tree found")
