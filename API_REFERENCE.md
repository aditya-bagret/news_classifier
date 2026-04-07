# API Reference

Complete API documentation for the News Classification & Linguistic Analysis Pipeline.

---

## Table of Contents

1. [Main Pipeline API](#1-main-pipeline-api)
2. [Data Loader](#2-data-loader)
3. [Preprocessor](#3-preprocessor)
4. [Classifier](#4-classifier)
5. [NER Extractor](#5-ner-extractor)
6. [SVO Extractor](#6-svo-extractor)
7. [Word Sense Disambiguation](#7-word-sense-disambiguation)
8. [Coreference Resolver](#8-coreference-resolver)

---

## 1. Main Pipeline API

### `analyze(article_text, models_dir="models")`

Main entry point for the entire pipeline.

**Parameters:**
- `article_text` (str): Raw article text to analyze
- `models_dir` (str): Directory containing trained models

**Returns:** `Dict[str, Any]`

```python
{
    'category': str,                          # Predicted category
    'category_confidence': Dict[str, float],  # Confidence per category
    'entities': Dict[str, List[Dict]],        # Named entities by type
    'svo': List[Dict],                        # SVO triples
    'word_senses': List[Dict],                # Disambiguated word senses
    'coref': Dict,                            # Coreference resolution
    'processed_text': str                     # Preprocessed text
}
```

**Example:**
```python
from src.pipeline import analyze

results = analyze("Apple announced new iPhone...")
print(results['category'])  # 'TECHNOLOGY'
```

### `NewsAnalysisPipeline`

Main pipeline class for advanced usage.

```python
from src.pipeline import NewsAnalysisPipeline

pipeline = NewsAnalysisPipeline(models_dir="models", load_pretrained=True)

# Analyze single article
results = pipeline.analyze(article_text)

# Analyze batch
results_list = pipeline.analyze_batch([article1, article2, article3])

# Get summary
summary = pipeline.get_summary(results)
print(summary)

# Train classifier
pipeline.train_classifier(X_train, y_train, save_path="models")

# Evaluate
metrics = pipeline.evaluate_classifier(X_test, y_test)
```

---

## 2. Data Loader

### `DataLoader`

```python
from src.data_loader import DataLoader

loader = DataLoader(data_path="data")

# Load articles
df = loader.load_articles(filename="articles.csv")

# Get train/test split
X_train, X_test, y_train, y_test = loader.get_train_test_split(
    test_size=0.2,
    random_state=42
)

# Get category distribution
cat_dist = loader.get_category_distribution()

# Get samples by category
samples = loader.get_sample_by_category("TECHNOLOGY", n=5)
```

### `load_articles(filepath=None)`

Convenience function to load articles.

```python
from src.data_loader import load_articles

df = load_articles("data/articles.csv")
```

---

## 3. Preprocessor

### `TextPreprocessor`

```python
from src.preprocessor import TextPreprocessor

preprocessor = TextPreprocessor(
    remove_stopwords=True,
    remove_punctuation=True,
    lowercase=True,
    lemmatize=True
)

# Preprocess text
clean_text = preprocessor.preprocess(raw_text)

# Get tokens
tokens = preprocessor.get_tokens(text)

# Get POS tags
pos_tags = preprocessor.get_pos_tags(text)

# Batch processing
texts = [text1, text2, text3]
clean_texts = preprocessor.preprocess_batch(texts)
```

### `preprocess_text(text, **kwargs)`

Convenience function for one-off preprocessing.

```python
from src.preprocessor import preprocess_text

clean = preprocess_text("Your text here...", lowercase=True)
```

---

## 4. Classifier

### `NewsClassifier`

```python
from src.classifier import NewsClassifier

# Initialize
clf = NewsClassifier(
    model_type="logistic_regression",  # or "naive_bayes"
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

# Train
clf.train(X_train, y_train)

# Predict
predictions = clf.predict(X_test)

# Predict with probabilities
probas = clf.predict_proba(X_test)

# Evaluate
metrics = clf.evaluate(X_test, y_test, average='weighted')
# Returns: {'accuracy': 0.87, 'precision': 0.86, 'recall': 0.87, 'f1_score': 0.86}

# Get classification report
report = clf.get_classification_report(X_test, y_test)

# Get confusion matrix
cm, classes = clf.get_confusion_matrix(X_test, y_test)

# Get top features per category
top_features = clf.get_top_features(n=20)

# Save model
clf.save("models")

# Load model
clf.load("models")
```

### `train_classifier(X_train, y_train, model_type, **kwargs)`

Convenience function for training.

```python
from src.classifier import train_classifier

clf = train_classifier(X_train, y_train, model_type="logistic_regression")
```

---

## 5. NER Extractor

### `NERExtractor`

```python
from src.ner_extractor import NERExtractor

ner = NERExtractor(model_name="en_core_web_sm")

# Extract all entities
entities = ner.extract_entities(text)
# Returns: {'PERSON': [...], 'ORG': [...], 'GPE': [...], 'DATE': [...]}

# Extract specific entity type
persons = ner.extract_entities_by_type(text, "PERSON")

# Get flat list
all_entities = ner.get_all_entities_flat(text)

# Count entities
counts = ner.count_entities(text)
# Returns: {'PERSON': 3, 'ORG': 2, 'GPE': 1, 'DATE': 2}

# Get sentences with entities
sent_entities = ner.get_entity_sentences(text, entity_type="PERSON")

# Visualize (returns HTML)
html = ner.visualize_entities(text)
```

### `extract_entities(text)`

Convenience function.

```python
from src.ner_extractor import extract_entities

entities = extract_entities("Apple CEO Tim Cook announced...")
```

---

## 6. SVO Extractor

### `SVOExtractor`

```python
from src.svo_extractor import SVOExtractor

svo_ext = SVOExtractor()

# Extract SVO triples
svos = svo_ext.extract_svo(text)
# Returns: List[SVOTriple]

# Extract by verb
svos = svo_ext.extract_svo_by_verb(text, ["announce", "release", "say"])

# Extract by entity type
svos = svo_ext.extract_svo_by_entity_type(
    text,
    subject_type="PERSON",
    object_type="ORG"
)

# Get action summary
summary = svo_ext.get_action_summary(text)
# Returns: Dict[verb, List[SVOTriple]]

# Convert to DataFrame
df = svo_ext.to_dataframe(svos)
```

### `SVOTriple`

Data class representing SVO triple.

```python
@dataclass
class SVOTriple:
    subject: str
    subject_type: Optional[str]
    verb: str
    verb_lemma: str
    object: str
    object_type: Optional[str]
    sentence: str
    confidence: float

# Methods
svo.to_dict()  # Convert to dictionary
str(svo)       # String representation: "[Subject] --verb--> [Object]"
```

### `extract_svo_triples(text)`

Convenience function.

```python
from src.svo_extractor import extract_svo_triples

svos = extract_svo_triples("Tim Cook announced the new iPhone...")
```

---

## 7. Word Sense Disambiguation

### `WordSenseDisambiguator`

```python
from src.wsd import WordSenseDisambiguator

wsd = WordSenseDisambiguator(remove_stopwords=True)

# Disambiguate single word
result = wsd.disambiguate_word("bank", "I went to the bank to deposit money.")
# Returns: {
#     'word': 'bank',
#     'synset': 'bank.n.01',
#     'definition': 'sloping land...',
#     'examples': [...],
#     'lemmas': [...],
#     'num_senses': 10,
#     'confidence': 0.75
# }

# Disambiguate all content words in text
senses = wsd.disambiguate_text(text, content_words_only=True)

# Disambiguate specific words
senses = wsd.disambiguate_text(text, target_words=["bank", "interest"])

# Get all senses of a word
all_senses = wsd.get_word_senses("bank", pos="n")

# Compare semantic similarity
sim = wsd.compare_senses("car", "automobile")  # Returns: 1.0

# Get semantic relations
relations = wsd.get_semantic_relations("car")
# Returns: {
#     'synonyms': ['auto', 'automobile', ...],
#     'antonyms': [...],
#     'hypernyms': ['motor_vehicle', ...],
#     'hyponyms': [...],
#     ...
# }
```

### `disambiguate(text, target_words=None)`

Convenience function.

```python
from src.wsd import disambiguate

senses = disambiguate("I went to the bank...", target_words=["bank"])
```

---

## 8. Coreference Resolver

### `CoreferenceResolver`

```python
from src.coref_resolver import CoreferenceResolver

coref = CoreferenceResolver()

# Resolve coreferences
result = coref.resolve_coreferences(text)
# Returns: {
#     'coreference_chains': [
#         {
#             'mentions': [
#                 {'text': 'Tim Cook', 'is_pronoun': False, ...},
#                 {'text': 'he', 'is_pronoun': True, ...}
#             ],
#             'main_entity': 'Tim Cook'
#         }
#     ],
#     'num_chains': 1,
#     'resolved_text': 'Tim Cook announced that [Tim Cook]...'
# }

# Get pronoun references
pronouns = coref.get_pronoun_references(text)
# Returns: [{'pronoun': 'he', 'position': 45, 'refers_to': 'Tim Cook'}]

# Replace pronouns with antecedents
resolved = coref.replace_pronouns(text)

# Analyze chains
analysis = coref.analyze_coreference_chains(text)
# Returns: {
#     'num_chains': 1,
#     'num_pronouns': 2,
#     'num_entities': 1,
#     'chain_details': [...]
# }
```

### `resolve_coreferences(text)`

Convenience function.

```python
from src.coref_resolver import resolve_coreferences

result = resolve_coreferences("Tim Cook said he would...")
```

---

## 9. Evaluator

### `ModelEvaluator`

```python
from src.evaluator import ModelEvaluator

evaluator = ModelEvaluator(y_true, y_pred, labels=None)

# Get metrics
accuracy = evaluator.get_accuracy()
precision = evaluator.get_precision(average='weighted')
recall = evaluator.get_recall(average='weighted')
f1 = evaluator.get_f1_score(average='weighted')

# Get all metrics
metrics = evaluator.get_all_metrics()

# Get classification report
report = evaluator.get_classification_report()

# Get confusion matrix
cm = evaluator.get_confusion_matrix()

# Get per-class metrics
df = evaluator.get_per_class_metrics()

# Plot confusion matrix
fig = evaluator.plot_confusion_matrix(
    figsize=(10, 8),
    save_path="confusion_matrix.png",
    normalize=False
)

# Plot per-class metrics
fig = evaluator.plot_per_class_metrics(save_path="per_class.png")

# Plot class distribution
fig = evaluator.plot_class_distribution(save_path="distribution.png")

# Generate full report
report_text = evaluator.generate_report(save_path="report.txt")
```

---

## 10. N-gram Model

### `NgramModel`

```python
from src.ngram_model import NgramModel

model = NgramModel(remove_stopwords=True)

# Build n-grams
model.build_ngrams(texts, labels, n_values=[2, 3])

# Get top n-grams
top_bigrams = model.get_top_ngrams("TECHNOLOGY", n=2, top_k=20)

# Get n-gram probability
prob = model.get_ngram_probability("TECHNOLOGY", ("artificial", "intelligence"))

# Get category n-gram score
score = model.get_category_ngram_score(text, "TECHNOLOGY", n=2)

# Find discriminative n-grams
discriminative = model.find_discriminative_ngrams("TECHNOLOGY", n=2, top_k=20)

# Get full report
report = model.get_ngram_report(top_k=10)

# Save/Load
model.save("models/ngram_model.pkl")
model.load("models/ngram_model.pkl")
```

---

## 11. Parser

### `SyntacticParser`

```python
from src.parser import SyntacticParser

parser = SyntacticParser(grammar_path="src/grammar.cfg")

# Tokenize and tag
pos_tags = parser.tokenize_and_tag(sentence)

# CFG parsing
trees = parser.parse_cfg(sentence)

# PCFG parsing (most probable)
tree = parser.parse_pcfg(sentence)

# Detect ambiguity
is_ambiguous, num_parses = parser.detect_ambiguity(sentence)

# Get parse tree string
tree_str = parser.get_parse_tree_string(sentence, use_pcfg=True)

# Extract constituents
nps = parser.extract_constituents(tree, "NP")
vps = parser.extract_constituents(tree, "VP")

# Analyze sentence
analysis = parser.analyze_sentence(sentence)
# Returns: {
#     'sentence': ...,
#     'pos_tags': [...],
#     'cfg_parses': [...],
#     'pcfg_parse': ...,
#     'is_ambiguous': False,
#     'num_parses': 1,
#     'noun_phrases': [...],
#     'verb_phrases': [...]
# }

# Analyze full text
results = parser.analyze_text(text)
```

### `parse_sentence(sentence, use_pcfg=True)`

Convenience function.

```python
from src.parser import parse_sentence

tree = parse_sentence("Apple announced new products", use_pcfg=True)
```

---

## Return Type Reference

### Entity Dictionary

```python
{
    'text': str,           # Entity text
    'label': str,          # Entity type (PERSON, ORG, GPE, DATE)
    'start_char': int,     # Start position
    'end_char': int,       # End position
    'description': str     # Human-readable description
}
```

### SVO Dictionary

```python
{
    'subject': str,
    'subject_type': Optional[str],
    'verb': str,
    'verb_lemma': str,
    'object': str,
    'object_type': Optional[str],
    'sentence': str,
    'confidence': float
}
```

### Word Sense Dictionary

```python
{
    'word': str,
    'synset': str,
    'definition': str,
    'examples': List[str],
    'lemmas': List[str],
    'num_senses': int,
    'confidence': float,
    'pos': str  # Optional
}
```

### Coreference Chain Dictionary

```python
{
    'mentions': List[{
        'text': str,
        'start': int,
        'end': int,
        'entity_type': Optional[str],
        'is_pronoun': bool
    }],
    'main_entity': str
}
```

---

For more examples, see the [README.md](README.md) and [test_pipeline.py](test_pipeline.py).
