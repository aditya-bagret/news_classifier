"""
Coreference Resolution Module for News Classification Pipeline

This module resolves coreferences (pronouns and references) to their antecedents.
Uses spaCy with coreferee extension for neural coreference resolution.
"""

import logging
from typing import List, Dict, Tuple, Optional
import spacy

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CoreferenceResolver:
    """
    Coreference Resolver using spaCy and coreferee.
    
    Resolves pronouns and references to their antecedent entities.
    
    Attributes:
        nlp: spaCy pipeline with coreference resolution
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize CoreferenceResolver.
        
        Args:
            model_name: Name of spaCy model to use
        """
        try:
            self.nlp = spacy.load(model_name)
            logger.info(f"Loaded spaCy model: {model_name}")
        except OSError:
            logger.warning(f"Model {model_name} not found. Installing...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", model_name], check=True)
            self.nlp = spacy.load(model_name)
        
        # Try to add coreferee
        try:
            import coreferee
            if 'coreferee' not in self.nlp.pipe_names:
                self.nlp.add_pipe('coreferee')
            logger.info("Coreferee pipeline added")
            self.has_coreferee = True
        except ImportError:
            logger.warning("coreferee not installed. Using rule-based fallback.")
            self.has_coreferee = False
    
    def resolve_coreferences(self, text: str) -> Dict:
        """
        Resolve coreferences in text.
        
        Args:
            text: Input text
            
        Returns:
            Dict: Coreference resolution results
        """
        doc = self.nlp(text)
        
        if self.has_coreferee and hasattr(doc, '_'):
            return self._resolve_with_coreferee(doc, text)
        else:
            return self._resolve_rule_based(doc, text)
    
    def _resolve_with_coreferee(self, doc, text: str) -> Dict:
        """
        Resolve coreferences using coreferee.
        
        Args:
            doc: spaCy Doc object
            text: Original text
            
        Returns:
            Dict: Coreference chains
        """
        chains = []
        resolved_text = text
        
        try:
            # Get coreference chains
            if hasattr(doc._, 'coref_chains'):
                for chain in doc._.coref_chains:
                    chain_info = {
                        'mentions': [],
                        'main_entity': None
                    }
                    
                    # Get all mentions in the chain
                    for mention_idx in chain:
                        mention = doc[mention_idx]
                        mention_text = mention.text
                        
                        # Get entity type if available
                        ent_type = None
                        if mention.ent_type_:
                            ent_type = mention.ent_type_
                        
                        chain_info['mentions'].append({
                            'text': mention_text,
                            'start': mention.idx,
                            'end': mention.idx + len(mention_text),
                            'entity_type': ent_type,
                            'is_pronoun': mention.pos_ == 'PRON'
                        })
                    
                    # Set main entity (first non-pronoun mention)
                    for mention in chain_info['mentions']:
                        if not mention['is_pronoun']:
                            chain_info['main_entity'] = mention['text']
                            break
                    
                    if chain_info['main_entity'] is None:
                        chain_info['main_entity'] = chain_info['mentions'][0]['text']
                    
                    chains.append(chain_info)
        except Exception as e:
            logger.warning(f"Coreferee resolution failed: {e}")
        
        return {
            'coreference_chains': chains,
            'num_chains': len(chains),
            'resolved_text': self._generate_resolved_text(text, chains)
        }
    
    def _resolve_rule_based(self, doc, text: str) -> Dict:
        """
        Rule-based coreference resolution fallback.
        
        Args:
            doc: spaCy Doc object
            text: Original text
            
        Returns:
            Dict: Basic coreference information
        """
        chains = []
        
        # Find pronouns and their potential antecedents
        pronouns = [token for token in doc if token.pos_ == 'PRON']
        entities = [ent for ent in doc.ents if ent.label_ in ('PERSON', 'ORG', 'GPE')]
        
        for pronoun in pronouns:
            # Find nearest preceding entity of matching gender/number
            antecedent = self._find_antecedent(pronoun, entities)
            
            if antecedent:
                chain_info = {
                    'mentions': [
                        {
                            'text': antecedent.text,
                            'start': antecedent.start_char,
                            'end': antecedent.end_char,
                            'entity_type': antecedent.label_,
                            'is_pronoun': False
                        },
                        {
                            'text': pronoun.text,
                            'start': pronoun.idx,
                            'end': pronoun.idx + len(pronoun.text),
                            'entity_type': None,
                            'is_pronoun': True
                        }
                    ],
                    'main_entity': antecedent.text
                }
                chains.append(chain_info)
        
        return {
            'coreference_chains': chains,
            'num_chains': len(chains),
            'resolved_text': self._generate_resolved_text(text, chains),
            'method': 'rule_based'
        }
    
    def _find_antecedent(self, pronoun, entities):
        """
        Find the most likely antecedent for a pronoun.
        
        Args:
            pronoun: spaCy token (pronoun)
            entities: List of spaCy spans (entities)
            
        Returns:
            Optional span: Antecedent entity
        """
        # Simple heuristic: find nearest preceding entity
        candidates = [
            ent for ent in entities
            if ent.end < pronoun.i
        ]
        
        if not candidates:
            return None
        
        # Return the closest preceding entity
        return max(candidates, key=lambda e: e.end)
    
    def _generate_resolved_text(self, text: str, chains: List[Dict]) -> str:
        """
        Generate text with resolved coreferences.
        
        Args:
            text: Original text
            chains: List of coreference chains
            
        Returns:
            str: Text with pronouns replaced by antecedents
        """
        resolved = text
        
        # Sort chains by position (reverse to avoid index shifting)
        replacements = []
        for chain in chains:
            main_entity = chain['main_entity']
            for mention in chain['mentions']:
                if mention['is_pronoun']:
                    replacements.append({
                        'start': mention['start'],
                        'end': mention['end'],
                        'replacement': f"[{main_entity}]"
                    })
        
        # Apply replacements in reverse order
        replacements.sort(key=lambda x: x['start'], reverse=True)
        
        for rep in replacements:
            resolved = resolved[:rep['start']] + rep['replacement'] + resolved[rep['end']:]
        
        return resolved
    
    def get_pronoun_references(self, text: str) -> List[Dict]:
        """
        Get all pronouns and their references.
        
        Args:
            text: Input text
            
        Returns:
            List[Dict]: Pronoun reference information
        """
        doc = self.nlp(text)
        result = self.resolve_coreferences(text)
        
        pronoun_refs = []
        for chain in result['coreference_chains']:
            main_entity = chain['main_entity']
            for mention in chain['mentions']:
                if mention['is_pronoun']:
                    pronoun_refs.append({
                        'pronoun': mention['text'],
                        'position': mention['start'],
                        'refers_to': main_entity
                    })
        
        return pronoun_refs
    
    def replace_pronouns(self, text: str) -> str:
        """
        Replace pronouns with their antecedents.
        
        Args:
            text: Input text
            
        Returns:
            str: Text with pronouns replaced
        """
        result = self.resolve_coreferences(text)
        return result['resolved_text']
    
    def analyze_coreference_chains(self, text: str) -> Dict:
        """
        Analyze coreference chains in detail.
        
        Args:
            text: Input text
            
        Returns:
            Dict: Detailed analysis
        """
        doc = self.nlp(text)
        result = self.resolve_coreferences(text)
        
        analysis = {
            'num_chains': result['num_chains'],
            'num_pronouns': 0,
            'num_entities': 0,
            'chain_details': []
        }
        
        for chain in result['coreference_chains']:
            pronouns = [m for m in chain['mentions'] if m['is_pronoun']]
            entities = [m for m in chain['mentions'] if not m['is_pronoun']]
            
            analysis['num_pronouns'] += len(pronouns)
            analysis['num_entities'] += len(entities)
            
            analysis['chain_details'].append({
                'main_entity': chain['main_entity'],
                'entity_mentions': len(entities),
                'pronoun_mentions': len(pronouns),
                'mentions': [m['text'] for m in chain['mentions']]
            })
        
        return analysis


def resolve_coreferences(text: str) -> Dict:
    """
    Convenience function to resolve coreferences.
    
    Args:
        text: Input text
        
    Returns:
        Dict: Coreference resolution results
    """
    resolver = CoreferenceResolver()
    return resolver.resolve_coreferences(text)


if __name__ == "__main__":
    # Test the coreference resolver
    sample_text = """
    Apple CEO Tim Cook announced that he will visit London next week.
    The company plans to open a new office there.
    Cook said it would create hundreds of jobs.
    """
    
    resolver = CoreferenceResolver()
    
    print("Original text:")
    print(sample_text)
    print("\n" + "="*60 + "\n")
    
    # Resolve coreferences
    result = resolver.resolve_coreferences(sample_text)
    
    print(f"Number of coreference chains: {result['num_chains']}")
    print("\nCoreference Chains:")
    for i, chain in enumerate(result['coreference_chains'], 1):
        print(f"\nChain {i}:")
        print(f"  Main Entity: {chain['main_entity']}")
        print(f"  Mentions: {[m['text'] for m in chain['mentions']]}")
    
    print("\n" + "="*60 + "\n")
    print("Resolved text:")
    print(result['resolved_text'])
    
    # Detailed analysis
    print("\n" + "="*60 + "\n")
    print("Detailed Analysis:")
    analysis = resolver.analyze_coreference_chains(sample_text)
    print(f"Total chains: {analysis['num_chains']}")
    print(f"Total pronouns: {analysis['num_pronouns']}")
    print(f"Total entities: {analysis['num_entities']}")
