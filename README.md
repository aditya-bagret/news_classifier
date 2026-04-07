# News Classification & Linguistic Analysis Pipeline

A comprehensive end-to-end NLP pipeline for news article analysis, featuring category classification, named entity recognition, SVO extraction, word sense disambiguation, and coreference resolution.

## 📋 Features

- **Category Classification**: Automatically categorize news articles using TF-IDF and machine learning
- **Named Entity Recognition (NER)**: Extract entities (PERSON, ORG, GPE, DATE) using spaCy
- **SVO Extraction**: Identify Subject-Verb-Object triples using dependency parsing
- **Word Sense Disambiguation (WSD)**: Determine word meanings using the Lesk algorithm
- **Coreference Resolution**: Link pronouns to their antecedents
- **Interactive Web UI**: Streamlit-based interface for easy analysis

## 🏗️ Project Structure

```
news_classifier/
│
├── data/
│   └── articles.csv              # News articles dataset
│
├── models/
│   ├── tfidf_vectorizer.pkl      # Saved TF-IDF vectorizer
│   ├── classifier.pkl            # Saved classification model
│   └── word2vec.model            # Word2Vec embeddings (optional)
│
├── src/
│   ├── data_loader.py            # Dataset loading utilities
│   ├── preprocessor.py           # Text preprocessing
│   ├── classifier.py             # ML classification
│   ├── ner_extractor.py          # Named Entity Recognition
│   ├── ngram_model.py            # N-gram analysis
│   ├── grammar.cfg               # CFG grammar rules
│   ├── parser.py                 # Syntactic parser
│   ├── svo_extractor.py          # SVO triple extraction
│   ├── wsd.py                    # Word Sense Disambiguation
│   ├── coref_resolver.py         # Coreference resolution
│   └── pipeline.py               # Main integration pipeline
│
├── app.py                        # Streamlit web application
├── train.py                      # Model training script
├── evaluator.py                  # Evaluation utilities
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## 🚀 Installation

### 1. Clone or Download the Project

```bash
cd news_classifier
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download spaCy Models

```bash
python -m spacy download en_core_web_sm
```

### 5. Download NLTK Data

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger')
```

## 📊 Usage

### Training the Model

Train the classification model on the dataset:

```bash
# Train with Logistic Regression (default)
python train.py

# Train with Naive Bayes
python train.py --model_type naive_bayes

# Custom test size
python train.py --test_size 0.3
```

### Using the Pipeline Programmatically

```python
from src.pipeline import analyze

# Analyze an article
article = """
Apple CEO Tim Cook announced that the company will release 
a new iPhone next month. The device features advanced AI capabilities.
"""

results = analyze(article)

# Access results
print(f"Category: {results['category']}")
print(f"Entities: {results['entities']}")
print(f"SVO Triples: {results['svo']}")
print(f"Word Senses: {results['word_senses']}")
print(f"Coreferences: {results['coref']}")
```

### Running the Web Application

Launch the Streamlit web interface:

```bash
streamlit run app.py
```

Then open your browser at `http://localhost:8501`

### Using Individual Modules

```python
from src.preprocessor import TextPreprocessor
from src.ner_extractor import NERExtractor
from src.svo_extractor import SVOExtractor

# Preprocess text
preprocessor = TextPreprocessor()
clean_text = preprocessor.preprocess("Your article text here...")

# Extract entities
ner = NERExtractor()
entities = ner.extract_entities("Apple announced new products...")

# Extract SVO triples
svo_extractor = SVOExtractor()
svos = svo_extractor.extract_svo("Tim Cook announced the new iPhone...")
```

## 📈 Example Output

### Category Classification
```python
{
    'category': 'TECHNOLOGY',
    'category_confidence': {
        'TECHNOLOGY': 0.92,
        'BUSINESS': 0.05,
        'POLITICS': 0.02,
        ...
    }
}
```

### Named Entities
```python
{
    'PERSON': [{'text': 'Tim Cook', 'label': 'PERSON', ...}],
    'ORG': [{'text': 'Apple', 'label': 'ORG', ...}],
    'GPE': [{'text': 'London', 'label': 'GPE', ...}],
    'DATE': [{'text': 'January 15, 2024', 'label': 'DATE', ...}]
}
```

### SVO Triples
```python
[
    {
        'subject': 'Tim Cook',
        'subject_type': 'PERSON',
        'verb': 'announced',
        'verb_lemma': 'announce',
        'object': 'new iPhone',
        'object_type': None,
        'confidence': 0.95
    }
]
```

## 🧪 Testing

Run the test suite:

```bash
# Test individual modules
python src/data_loader.py
python src/preprocessor.py
python src/classifier.py
python src/ner_extractor.py
python src/svo_extractor.py
python src/wsd.py
python src/coref_resolver.py
python src/pipeline.py
```

## 📊 Evaluation

The pipeline generates comprehensive evaluation reports:

- **Confusion Matrix**: Visual representation of classification performance
- **Per-Class Metrics**: Precision, recall, and F1 score for each category
- **Classification Report**: Detailed performance breakdown

Reports are saved in the `report/` directory after training.

## 🔧 Configuration

### Customizing the Classifier

Edit `src/classifier.py` to modify:
- TF-IDF parameters (max_features, ngram_range)
- Model type (Logistic Regression, Naive Bayes)
- Model hyperparameters

### Adding Custom Grammar Rules

Edit `src/grammar.cfg` to add:
- New syntactic rules
- Additional vocabulary
- Custom productions

## 📚 Dependencies

- **Python** 3.8+
- **spaCy** - Industrial-strength NLP
- **NLTK** - Natural Language Toolkit
- **scikit-learn** - Machine learning
- **gensim** - Topic modeling and document similarity
- **pandas** - Data manipulation
- **Streamlit** - Web application framework
- **matplotlib/seaborn** - Visualization

## 🎯 Performance

Typical performance metrics on the 20 Newsgroups dataset:

| Metric | Score |
|--------|-------|
| Accuracy | ~85-90% |
| Precision (weighted) | ~85-90% |
| Recall (weighted) | ~85-90% |
| F1 Score (weighted) | ~85-90% |

*Note: Performance varies based on dataset and model configuration.*

## 📝 License

This project is for educational purposes.

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional classification algorithms
- Enhanced NER with custom entities
- Improved coreference resolution
- Multi-language support
- Real-time news feed integration

## 📧 Contact

For questions or suggestions, please open an issue.

---

**Built with ❤️ using Python, spaCy, and scikit-learn**
