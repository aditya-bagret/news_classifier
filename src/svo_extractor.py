"""
Subject-Verb-Object (SVO) Extraction Module for News Classification Pipeline

This module extracts SVO triples from text using spaCy dependency parsing.
Identifies who did what to whom in sentences.
"""

import logging
from typing import List, Dict, Tuple, Optional
import spacy
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class SVOTriple:
    """
    Data class representing a Subject-Verb-Object triple.
    
    Attributes:
        subject: Subject text
        subject_type: Type of subject (e.g., PERSON, ORG)
        verb: Verb text
        verb_lemma: Lemmatized verb
        object: Object text
        object_type: Type of object
        sentence: Source sentence
        confidence: Extraction confidence score
    """
    subject: str
    subject_type: Optional[str]
    verb: str
    verb_lemma: str
    object: str
    object_type: Optional[str]
    sentence: str
    confidence: float = 1.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'subject': self.subject,
            'subject_type': self.subject_type,
            'verb': self.verb,
            'verb_lemma': self.verb_lemma,
            'object': self.object,
            'object_type': self.object_type,
            'sentence': self.sentence,
            'confidence': self.confidence
        }
    
    def __str__(self) -> str:
        """String representation."""
        return f"[{self.subject}] --{self.verb}--> [{self.object}]"


class SVOExtractor:
    """
    Subject-Verb-Object extractor using spaCy dependency parsing.
    
    Extracts SVO triples to identify actions and their participants.
    
    Attributes:
        nlp: spaCy language model
    """
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize SVOExtractor.
        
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
    
    def extract_svo_from_sentence(self, sent) -> List[SVOTriple]:
        """
        Extract SVO triples from a spaCy sentence.
        
        Args:
            sent: spaCy Span object (sentence)
            
        Returns:
            List[SVOTriple]: List of extracted SVO triples
        """
        svos = []
        
        # Find root verb(s)
        root_verbs = [token for token in sent if token.pos_ == "VERB" and token.dep_ == "ROOT"]
        
        for verb in root_verbs:
            # Find subject
            subjects = self._find_subjects(verb)
            
            # Find objects
            objects = self._find_objects(verb)
            
            # Create SVO triples
            for subj in subjects:
                for obj in objects:
                    # Get entity types
                    subj_type = self._get_entity_type(subj)
                    obj_type = self._get_entity_type(obj)
                    
                    svo = SVOTriple(
                        subject=self._get_full_entity_text(subj),
                        subject_type=subj_type,
                        verb=verb.text,
                        verb_lemma=verb.lemma_,
                        object=self._get_full_entity_text(obj),
                        object_type=obj_type,
                        sentence=sent.text.strip(),
                        confidence=self._calculate_confidence(subj, verb, obj)
                    )
                    svos.append(svo)
        
        return svos
    
    def _find_subjects(self, verb) -> List:
        """
        Find subjects of a verb.
        
        Args:
            verb: spaCy token (verb)
            
        Returns:
            List: List of subject tokens
        """
        subjects = []
        
        # Look for nsubj (nominal subject) and nsubjpass (passive nominal subject)
        for child in verb.children:
            if child.dep_ in ("nsubj", "nsubjpass"):
                subjects.append(child)
            # Also check for conjunctions
            elif child.dep_ == "conj" and child.pos_ in ("NOUN", "PROPN", "PRON"):
                subjects.append(child)
        
        return subjects
    
    def _find_objects(self, verb) -> List:
        """
        Find objects of a verb.
        
        Args:
            verb: spaCy token (verb)
            
        Returns:
            List: List of object tokens
        """
        objects = []
        
        # Look for different object types
        for child in verb.children:
            if child.dep_ in ("dobj", "pobj", "obj", "iobj", "attr", "oprd"):
                objects.append(child)
            # Prepositional objects
            elif child.dep_ == "prep":
                for pobj in child.children:
                    if pobj.dep_ == "pobj":
                        objects.append(pobj)
        
        return objects
    
    def _get_full_entity_text(self, token) -> str:
        """
        Get full text of an entity including modifiers.
        
        Args:
            token: spaCy token
            
        Returns:
            str: Full entity text
        """
        # Get the full span including compound words and modifiers
        tokens = [token]
        
        # Add compound words and modifiers
        for child in token.children:
            if child.dep_ in ("compound", "amod", "nmod", "det"):
                tokens.append(child)
        
        # Sort by position in sentence
        tokens.sort(key=lambda t: t.i)
        
        return " ".join([t.text for t in tokens])
    
    def _get_entity_type(self, token) -> Optional[str]:
        """
        Get entity type of a token.
        
        Args:
            token: spaCy token
            
        Returns:
            Optional[str]: Entity type or None
        """
        # Check if token is part of a named entity
        if token.ent_type_:
            return token.ent_type_
        
        # Check if any of its children are named entities
        for child in token.children:
            if child.ent_type_:
                return child.ent_type_
        
        return None
    
    def _calculate_confidence(self, subj, verb, obj) -> float:
        """
        Calculate confidence score for SVO extraction.
        
        Args:
            subj: Subject token
            verb: Verb token
            obj: Object token
            
        Returns:
            float: Confidence score (0-1)
        """
        confidence = 1.0
        
        # Reduce confidence for passive voice
        if verb.dep_ == "nsubjpass":
            confidence *= 0.8
        
        # Reduce confidence for long distances
        distance = abs(subj.i - obj.i)
        if distance > 10:
            confidence *= 0.9
        
        # Reduce confidence for pronouns
        if subj.pos_ == "PRON":
            confidence *= 0.9
        if obj.pos_ == "PRON":
            confidence *= 0.9
        
        return confidence
    
    def extract_svo(self, text: str) -> List[SVOTriple]:
        """
        Extract all SVO triples from text.
        
        Args:
            text: Input text
            
        Returns:
            List[SVOTriple]: List of SVO triples
        """
        doc = self.nlp(text)
        all_svos = []
        
        for sent in doc.sents:
            svos = self.extract_svo_from_sentence(sent)
            all_svos.extend(svos)
        
        return all_svos
    
    def extract_svo_by_verb(self, text: str, target_verbs: List[str]) -> List[SVOTriple]:
        """
        Extract SVO triples with specific verbs.
        
        Args:
            text: Input text
            target_verbs: List of target verb lemmas
            
        Returns:
            List[SVOTriple]: Filtered SVO triples
        """
        all_svos = self.extract_svo(text)
        target_verbs_lower = [v.lower() for v in target_verbs]
        
        return [svo for svo in all_svos if svo.verb_lemma.lower() in target_verbs_lower]
    
    def extract_svo_by_entity_type(
        self,
        text: str,
        subject_type: Optional[str] = None,
        object_type: Optional[str] = None
    ) -> List[SVOTriple]:
        """
        Extract SVO triples filtered by entity types.
        
        Args:
            text: Input text
            subject_type: Filter by subject entity type
            object_type: Filter by object entity type
            
        Returns:
            List[SVOTriple]: Filtered SVO triples
        """
        all_svos = self.extract_svo(text)
        filtered = all_svos
        
        if subject_type:
            filtered = [svo for svo in filtered if svo.subject_type == subject_type]
        
        if object_type:
            filtered = [svo for svo in filtered if svo.object_type == object_type]
        
        return filtered
    
    def get_action_summary(self, text: str) -> Dict[str, List[SVOTriple]]:
        """
        Get summary of actions grouped by verb.
        
        Args:
            text: Input text
            
        Returns:
            Dict[str, List[SVOTriple]]: Actions grouped by verb lemma
        """
        svos = self.extract_svo(text)
        summary = {}
        
        for svo in svos:
            verb = svo.verb_lemma.lower()
            if verb not in summary:
                summary[verb] = []
            summary[verb].append(svo)
        
        return summary
    
    def to_dataframe(self, svos: List[SVOTriple]) -> 'pd.DataFrame':
        """
        Convert SVO triples to pandas DataFrame.
        
        Args:
            svos: List of SVO triples
            
        Returns:
            pd.DataFrame: DataFrame representation
        """
        import pandas as pd
        data = [svo.to_dict() for svo in svos]
        return pd.DataFrame(data)


def extract_svo_triples(text: str) -> List[Dict]:
    """
    Convenience function to extract SVO triples.
    
    Args:
        text: Input text
        
    Returns:
        List[Dict]: List of SVO triples as dictionaries
    """
    extractor = SVOExtractor()
    svos = extractor.extract_svo(text)
    return [svo.to_dict() for svo in svos]


if __name__ == "__main__":
    # Test the SVO extractor
    sample_text = """
    Apple CEO Tim Cook announced that the company will release a new iPhone next month.
    Microsoft acquired GitHub for $7.5 billion in 2018.
    The government passed a new law yesterday.
    Scientists discovered a new species in the Amazon rainforest.
    """
    
    extractor = SVOExtractor()
    
    print("Sample text:")
    print(sample_text)
    print("\n" + "="*60 + "\n")
    
    # Extract SVO triples
    svos = extractor.extract_svo(sample_text)
    
    print(f"Extracted {len(svos)} SVO triples:\n")
    for i, svo in enumerate(svos, 1):
        print(f"{i}. {svo}")
        print(f"   Subject Type: {svo.subject_type}")
        print(f"   Object Type: {svo.object_type}")
        print(f"   Confidence: {svo.confidence:.2f}")
        print()
    
    # Action summary
    print("\nAction Summary:")
    print("="*60)
    summary = extractor.get_action_summary(sample_text)
    for verb, triples in summary.items():
        print(f"\n'{verb}' ({len(triples)} occurrences):")
        for svo in triples:
            print(f"  - {svo}")
