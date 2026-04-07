# Quick Start Guide

Get started with the News Classification & Linguistic Analysis Pipeline in 5 minutes!

## Step 1: Install Dependencies

```bash
# Install Python packages
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); 
           nltk.download('stopwords'); nltk.download('wordnet'); 
           nltk.download('omw-1.4'); nltk.download('averaged_perceptron_tagger'); 
           nltk.download('averaged_perceptron_tagger_eng')"
```

## Step 2: Train the Model

```bash
python train.py
```

This will:
- Load/create the dataset
- Train a Logistic Regression classifier
- Save the model to `models/`
- Generate evaluation reports in `report/`

## Step 3: Run the Web App

```bash
python -m streamlit run app.py
```

Open your browser at `http://localhost:8501`

## Step 4: Analyze Articles

### Using the Web Interface

1. Navigate to "📊 Analyze Article"
2. Paste your news article
3. Click "🔍 Analyze"
4. View results: category, entities, SVO triples, word senses, coreferences

### Using Python Code

```python
from src.pipeline import analyze

article = """
Apple CEO Tim Cook announced that the company will release 
a new iPhone next month with advanced AI features.
"""

results = analyze(article)

print(f"Category: {results['category']}")
print(f"Entities: {results['entities']}")
print(f"SVO: {results['svo']}")
```

## Common Commands

| Command | Description |
|---------|-------------|
| `python train.py` | Train classification model |
| `python -m streamlit run app.py` | Launch web interface |
| `python test_pipeline.py` | Run test suite |
| `python -m src.pipeline` | Test pipeline module |

## Troubleshooting

### spaCy Model Not Found

```bash
python -m spacy download en_core_web_sm
```

### NLTK Data Missing

```python
import nltk
nltk.download('all')
```

### Module Not Found

```bash
# Make sure you're in the project root
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

## Next Steps

- Read the full [README.md](README.md)
- Check the [Project Report](report/PROJECT_REPORT.md)
- Explore individual modules in `src/`
- Customize the grammar in `src/grammar.cfg`
- Train with different parameters: `python train.py --help`

Happy analyzing! 🚀
