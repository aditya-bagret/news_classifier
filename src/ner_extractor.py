"""
Named Entity Recognition (NER) Module for News Classification Pipeline

This module extracts named entities from text using spaCy's pretrained models.
Supported entity types: PERSON, ORG, GPE (Geopolitical Entity), DATE
"""

import logging
from typing import List, Dict, Set, Tuple
import spacy
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Entity types of interest
TARGET_ENTITY_TYPES = {'PERSON', 'ORG', 'GPE', 'DATE'}


class NERExtractor:
    """
    Named Entity Extractor using spaCy.
    
    Extracts and categorizes named entities from text.
    
    Attributes:
        nlp: spaCy language model with NER pipeline
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize NERExtractor.
        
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
    
    def extract_entities(self, text: str) -> Dict[str, List[Dict]]:
        """
        Extract all named entities from text.
        
        Args:
            text: Input text
            
        Returns:
            Dict[str, List[Dict]]: Dictionary with entity types as keys
                Each entity contains: text, label, start_char, end_char
        """
        doc = self.nlp(text)
        
        entities = defaultdict(list)
        
        for ent in doc.ents:
            if ent.label_ in TARGET_ENTITY_TYPES:
                entity_info = {
                    'text': ent.text,
                    'label': ent.label_,
                    'start_char': ent.start_char,
                    'end_char': ent.end_char,
                    'description': self._get_entity_description(ent.label_)
                }
                entities[ent.label_].append(entity_info)
        
        # Remove duplicates while preserving order
        for entity_type in entities:
            seen = set()
            unique_entities = []
            for ent in entities[entity_type]:
                key = ent['text'].lower()
                if key not in seen:
                    seen.add(key)
                    unique_entities.append(ent)
            entities[entity_type] = unique_entities
        
        return dict(entities)
    
    def extract_entities_by_type(self, text: str, entity_type: str) -> List[str]:
        """
        Extract entities of a specific type.
        
        Args:
            text: Input text
            entity_type: Type of entity to extract (PERSON, ORG, GPE, DATE)
            
        Returns:
            List[str]: List of entity texts
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ == entity_type:
                entities.append(ent.text)
        
        # Remove duplicates
        return list(dict.fromkeys(entities))
    
    def get_all_entities_flat(self, text: str) -> List[Dict]:
        """
        Get all entities as a flat list.
        
        Args:
            text: Input text
            
        Returns:
            List[Dict]: List of entity dictionaries
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in TARGET_ENTITY_TYPES:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        
        return entities
    
    def count_entities(self, text: str) -> Dict[str, int]:
        """
        Count entities by type.
        
        Args:
            text: Input text
            
        Returns:
            Dict[str, int]: Count of each entity type
        """
        entities = self.extract_entities(text)
        counts = {entity_type: len(entities.get(entity_type, [])) 
                  for entity_type in TARGET_ENTITY_TYPES}
        return counts
    
    def get_entity_sentences(
        self,
        text: str,
        entity_type: str = None
    ) -> List[Dict]:
        """
        Get sentences containing entities.
        
        Args:
            text: Input text
            entity_type: Filter by entity type (optional)
            
        Returns:
            List[Dict]: Sentences with their entities
        """
        doc = self.nlp(text)
        results = []
        
        for sent in doc.sents:
            sent_entities = []
            for ent in sent.ents:
                if ent.label_ in TARGET_ENTITY_TYPES:
                    if entity_type is None or ent.label_ == entity_type:
                        sent_entities.append({
                            'text': ent.text,
                            'label': ent.label_
                        })
            
            if sent_entities:
                results.append({
                    'sentence': sent.text.strip(),
                    'entities': sent_entities
                })
        
        return results
    
    def _get_entity_description(self, label: str) -> str:
        """
        Get human-readable description of entity type.
        
        Args:
            label: Entity type label
            
        Returns:
            str: Description of entity type
        """
        descriptions = {
            'PERSON': 'People, including fictional',
            'ORG': 'Companies, agencies, institutions',
            'GPE': 'Countries, cities, states',
            'DATE': 'Absolute or relative dates'
        }
        return descriptions.get(label, 'Unknown entity type')
    
    def visualize_entities(self, text: str) -> str:
        """
        Create HTML visualization of entities in text.
        
        Args:
            text: Input text
            
        Returns:
            str: HTML string with highlighted entities
        """
        doc = self.nlp(text)
        
        # Color mapping for entity types
        colors = {
            'PERSON': '#ff9999',
            'ORG': '#99ccff',
            'GPE': '#99ff99',
            'DATE': '#ffcc99'
        }
        
        html_parts = []
        last_end = 0
        
        for ent in doc.ents:
            if ent.label_ in TARGET_ENTITY_TYPES:
                # Add text before entity
                html_parts.append(text[last_end:ent.start_char])
                
                # Add highlighted entity
                color = colors.get(ent.label_, '#cccccc')
                html_parts.append(
                    f'<mark style="background-color: {color}; padding: 2px; '
                    f'border-radius: 3px;" title="{ent.label_}">{ent.text}</mark>'
                )
                
                last_end = ent.end_char
        
        # Add remaining text
        html_parts.append(text[last_end:])
        
        return ''.join(html_parts)


def extract_entities(text: str) -> Dict[str, List[Dict]]:
    """
    Convenience function to extract entities from text.
    
    Args:
        text: Input text
        
    Returns:
        Dict[str, List[Dict]]: Extracted entities by type
    """
    extractor = NERExtractor()
    return extractor.extract_entities(text)


if __name__ == "__main__":
    # Test the NER extractor
    sample_text = """
    Apple Inc. CEO Tim Cook announced on January 15, 2024 that the company 
    will open a new office in London next month. The decision was made after 
    discussions with UK Prime Minister Rishi Sunak in December 2023.
    Microsoft and Google are also planning expansions in Europe.
    """
    
    extractor = NERExtractor()
    
    print("Sample text:")
    print(sample_text)
    print("\n" + "="*50 + "\n")
    
    # Extract entities
    entities = extractor.extract_entities(sample_text)
    
    print("Extracted Entities:")
    for entity_type, entity_list in entities.items():
        print(f"\n{entity_type}:")
        for ent in entity_list:
            print(f"  - {ent['text']}")
    
    print("\n" + "="*50 + "\n")
    
    # Entity counts
    counts = extractor.count_entities(sample_text)
    print("Entity Counts:")
    for entity_type, count in counts.items():
        print(f"  {entity_type}: {count}")
