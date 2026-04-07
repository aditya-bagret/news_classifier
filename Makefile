# Makefile for News Classification Pipeline

.PHONY: help install train test app clean lint format

help:
	@echo "News Classification Pipeline - Available Commands"
	@echo "================================================"
	@echo "make install    - Install dependencies"
	@echo "make train      - Train classification model"
	@echo "make test       - Run test suite"
	@echo "make app        - Launch Streamlit web app"
	@echo "make clean      - Clean generated files"
	@echo "make lint       - Run code linting"
	@echo "make format     - Format code with black"

install:
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm
	python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); \
		nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('averaged_perceptron_tagger'); \
		nltk.download('averaged_perceptron_tagger_eng')"

train:
	python train.py

train-nb:
	python train.py --model_type naive_bayes

test:
	python test_pipeline.py

app:
	python -m streamlit run app.py

clean:
	rm -rf __pycache__ src/__pycache__
	rm -rf build dist *.egg-info
	rm -rf .pytest_cache .coverage htmlcov
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

clean-all: clean
	rm -rf models/*.pkl
	rm -rf report/*.png report/*.txt

lint:
	flake8 src/ --max-line-length=100 --ignore=E501,W503
	pylint src/ --disable=R,C

format:
	black src/ --line-length=100
	isort src/ --profile black

# Development helpers
dev-install: install
	pip install black flake8 pylint pytest pytest-cov isort mypy

notebook:
	jupyter notebook

# Data management
download-data:
	python -c "from src.data_loader import DataLoader; DataLoader('data').load_articles()"

# Evaluation
evaluate:
	python -c "from src.evaluator import evaluate_pipeline; from src.pipeline import NewsAnalysisPipeline; \
		from src.data_loader import DataLoader; from src.preprocessor import TextPreprocessor; \
		loader = DataLoader('data'); df = loader.load_articles(); \
		X_train, X_test, y_train, y_test = loader.get_train_test_split(); \
		pipeline = NewsAnalysisPipeline(); \
		evaluate_pipeline(pipeline, X_test.tolist(), y_test.tolist())"

# Docker support (optional)
docker-build:
	docker build -t news-classifier .

docker-run:
	docker run -p 8501:8501 news-classifier
