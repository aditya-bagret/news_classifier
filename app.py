"""
Streamlit Web Application for News Classification & Linguistic Analysis Pipeline

This module provides an interactive web interface for:
- News article analysis
- Category classification
- Named Entity Recognition visualization
- SVO extraction
- Word sense disambiguation
- Coreference resolution
"""

import os
import sys
import json
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# Import pipeline modules
from pipeline import NewsAnalysisPipeline, analyze
from data_loader import DataLoader
from preprocessor import TextPreprocessor
from classifier import NewsClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="News Classification & Linguistic Analysis",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #3498db;
    }
    .entity-person {
        background-color: #ffcccc;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: bold;
    }
    .entity-org {
        background-color: #cce5ff;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: bold;
    }
    .entity-gpe {
        background-color: #ccffcc;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: bold;
    }
    .entity-date {
        background-color: #ffe5cc;
        padding: 2px 6px;
        border-radius: 4px;
        font-weight: bold;
    }
    .svo-triple {
        background-color: #f0f0f0;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        border-left: 3px solid #27ae60;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    """Get or create cached pipeline instance."""
    return NewsAnalysisPipeline(load_pretrained=True)


@st.cache_resource
def get_data_loader():
    """Get or create cached data loader."""
    return DataLoader("data")


def render_header():
    """Render application header."""
    st.markdown('<p class="main-header">📰 News Classification & Linguistic Analysis Pipeline</p>', 
                unsafe_allow_html=True)
    st.markdown("""
    This application performs comprehensive linguistic analysis on news articles:
    - **Category Classification** - Automatically categorizes articles
    - **Named Entity Recognition** - Extracts people, organizations, locations, dates
    - **SVO Extraction** - Identifies Subject-Verb-Object triples
    - **Word Sense Disambiguation** - Determines word meanings in context
    - **Coreference Resolution** - Links pronouns to their antecedents
    """)


def render_sidebar():
    """Render sidebar navigation and options."""
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Page",
            ["🏠 Home", "📊 Analyze Article", "📈 Model Training", "📋 Dataset Info", "ℹ️ About"]
        )
        
        st.markdown("---")
        st.header("Settings")
        
        # Analysis options
        st.subheader("Analysis Options")
        show_entities = st.checkbox("Show Named Entities", value=True)
        show_svo = st.checkbox("Show SVO Triples", value=True)
        show_wsd = st.checkbox("Show Word Senses", value=True)
        show_coref = st.checkbox("Show Coreferences", value=True)
        
        st.markdown("---")
        st.markdown("**Version:** 1.0.0")
        st.markdown("**Built with:** Python, spaCy, NLTK, scikit-learn, Streamlit")
        
    return page, {
        'show_entities': show_entities,
        'show_svo': show_svo,
        'show_wsd': show_wsd,
        'show_coref': show_coref
    }


def render_home():
    """Render home page."""
    st.markdown("## Welcome to the News Analysis Pipeline")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎯 Features
        
        **1. Category Classification**
        - Uses TF-IDF vectorization
        - Logistic Regression / Naive Bayes
        - Multi-class classification
        
        **2. Named Entity Recognition**
        - Extracts PERSON, ORG, GPE, DATE
        - Uses spaCy's pretrained models
        - Entity visualization
        
        **3. SVO Extraction**
        - Subject-Verb-Object triples
        - Dependency parsing
        - Action identification
        """)
    
    with col2:
        st.markdown("""
        ### 🚀 Getting Started
        
        **4. Word Sense Disambiguation**
        - Lesk algorithm
        - WordNet integration
        - Context-aware meanings
        
        **5. Coreference Resolution**
        - Pronoun resolution
        - Entity linking
        - spaCy + coreferee
        
        Navigate to **📊 Analyze Article** to start analyzing news articles!
        """)
    
    # Sample articles
    st.markdown("---")
    st.markdown("### 📄 Sample Articles")
    
    samples = {
        "Technology": """Apple CEO Tim Cook announced on January 15, 2024 that the company 
will release a new iPhone 16 next month. The device features advanced AI capabilities 
and improved battery life. Microsoft and Google are also planning similar product launches.""",
        
        "Politics": """President Biden met with European leaders in Brussels yesterday. 
The White House announced new trade agreements between the United States and the European Union. 
Congress will vote on the bill next week.""",
        
        "Sports": """The Los Angeles Lakers defeated the Boston Celtics 112-108 last night. 
LeBron James scored 35 points and had 10 assists. The team will play their next game on Friday.""",
        
        "Science": """NASA scientists announced the discovery of a new exoplanet yesterday. 
The planet, located 100 light-years from Earth, may have conditions suitable for life. 
The findings were published in the journal Nature."""
    }
    
    selected_sample = st.selectbox("Choose a sample article:", list(samples.keys()))
    st.text_area("Sample Text", samples[selected_sample], height=150)


def render_analyze_page(options):
    """Render article analysis page."""
    st.markdown('<p class="section-header">📊 Article Analysis</p>', unsafe_allow_html=True)
    
    # Text input
    article_text = st.text_area(
        "Enter news article text:",
        height=200,
        placeholder="Paste your news article here..."
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    if clear_button:
        st.session_state.analysis_results = None
        st.rerun()
    
    if analyze_button and article_text:
        with st.spinner("Analyzing article... This may take a moment."):
            try:
                # Get pipeline and analyze
                pipeline = get_pipeline()
                results = pipeline.analyze(article_text)
                st.session_state.analysis_results = results
            except Exception as e:
                st.error(f"Error during analysis: {str(e)}")
                logger.error(f"Analysis error: {e}")
    
    # Display results
    if 'analysis_results' in st.session_state and st.session_state.analysis_results:
        results = st.session_state.analysis_results
        
        # Category Classification
        st.markdown('<p class="section-header">📰 Category Classification</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Predicted Category", results['category'])
        with col2:
            if results['category_confidence']:
                top_conf = max(results['category_confidence'].items(), key=lambda x: x[1])
                st.metric("Confidence", f"{top_conf[1]:.2%}")
        
        # Confidence chart
        if results['category_confidence']:
            conf_df = pd.DataFrame({
                'Category': list(results['category_confidence'].keys()),
                'Confidence': list(results['category_confidence'].values())
            }).sort_values('Confidence', ascending=True)
            
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ['#3498db' if cat == results['category'] else '#95a5a6' 
                     for cat in conf_df['Category']]
            ax.barh(conf_df['Category'], conf_df['Confidence'], color=colors)
            ax.set_xlabel('Confidence')
            ax.set_title('Category Confidence Scores')
            ax.set_xlim(0, 1)
            st.pyplot(fig)
        
        # Named Entities
        if options['show_entities'] and results['entities']:
            st.markdown('<p class="section-header">🏢 Named Entities</p>', unsafe_allow_html=True)
            
            entity_colors = {
                'PERSON': ('#ff9999', 'entity-person'),
                'ORG': ('#99ccff', 'entity-org'),
                'GPE': ('#99ff99', 'entity-gpe'),
                'DATE': ('#ffcc99', 'entity-date')
            }
            
            # Entity counts
            entity_counts = {k: len(v) for k, v in results['entities'].items() if v}
            if entity_counts:
                cols = st.columns(len(entity_counts))
                for i, (entity_type, count) in enumerate(entity_counts.items()):
                    with cols[i]:
                        color, css_class = entity_colors.get(entity_type, ('#cccccc', ''))
                        st.markdown(
                            f"<div style='background-color: {color}; padding: 10px; "
                            f"border-radius: 5px; text-align: center;'>"
                            f"<strong>{entity_type}</strong><br/>{count}</div>",
                            unsafe_allow_html=True
                        )
            
            # Entity details
            for entity_type, entities in results['entities'].items():
                if entities:
                    with st.expander(f"{entity_type} ({len(entities)} found)"):
                        entity_df = pd.DataFrame(entities)
                        st.dataframe(entity_df[['text', 'label', 'description']], use_container_width=True)
        
        # SVO Triples
        if options['show_svo'] and results['svo']:
            st.markdown('<p class="section-header">🔗 Subject-Verb-Object Triples</p>', unsafe_allow_html=True)
            
            st.info(f"Found {len(results['svo'])} SVO triples")
            
            for i, svo in enumerate(results['svo'][:10], 1):  # Show top 10
                st.markdown(
                    f"<div class='svo-triple'>"
                    f"<strong>{i}.</strong> "
                    f"<span style='color: #e74c3c;'>[{svo['subject']}]</span> "
                    f"<span style='color: #3498db;'>--{svo['verb']}--></span> "
                    f"<span style='color: #27ae60;'>[{svo['object']}]</span>"
                    f"<br/><small>Confidence: {svo['confidence']:.2f}</small>"
                    f"</div>",
                    unsafe_allow_html=True
                )
        
        # Word Senses
        if options['show_wsd'] and results['word_senses']:
            st.markdown('<p class="section-header">📖 Word Sense Disambiguation</p>', unsafe_allow_html=True)
            
            st.info(f"Analyzed {len(results['word_senses'])} ambiguous words")
            
            for ws in results['word_senses'][:10]:
                with st.expander(f"📝 {ws['word']} ({ws['pos']}) - {ws['num_senses']} senses"):
                    st.markdown(f"**Selected Sense:** `{ws['synset']}`")
                    st.markdown(f"**Definition:** {ws['definition']}")
                    if ws['examples']:
                        st.markdown(f"**Example:** *{ws['examples'][0]}*")
                    st.markdown(f"**Confidence:** {ws['confidence']:.2f}")
        
        # Coreference Resolution
        if options['show_coref'] and results['coref']:
            st.markdown('<p class="section-header">🔗 Coreference Resolution</p>', unsafe_allow_html=True)
            
            coref_data = results['coref']
            st.info(f"Found {coref_data.get('num_chains', 0)} coreference chains")
            
            if coref_data.get('coreference_chains'):
                for i, chain in enumerate(coref_data['coreference_chains'], 1):
                    mentions_text = " → ".join([m['text'] for m in chain['mentions']])
                    st.markdown(
                        f"<div style='background-color: #f8f9fa; padding: 10px; "
                        f"border-radius: 5px; margin: 5px 0;'>"
                        f"<strong>Chain {i}:</strong> {mentions_text}"
                        f"<br/><small>Main Entity: {chain['main_entity']}</small>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
            
            if coref_data.get('resolved_text'):
                with st.expander("View Resolved Text"):
                    st.text(coref_data['resolved_text'])


def render_training_page():
    """Render model training page."""
    st.markdown('<p class="section-header">📈 Model Training</p>', unsafe_allow_html=True)
    
    st.info("Train a new classification model on the dataset.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox(
            "Model Type",
            ["logistic_regression", "naive_bayes"]
        )
    
    with col2:
        test_size = st.slider("Test Set Size", 0.1, 0.5, 0.2, 0.05)
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model... This may take a few minutes."):
            try:
                # Load data
                loader = get_data_loader()
                df = loader.load_articles()
                
                # Split
                X_train, X_test, y_train, y_test = loader.get_train_test_split(
                    test_size=test_size
                )
                
                # Preprocess
                preprocessor = TextPreprocessor()
                X_train_processed = [preprocessor.preprocess(text) for text in X_train]
                X_test_processed = [preprocessor.preprocess(text) for text in X_test]
                
                # Train
                clf = NewsClassifier(model_type=model_type)
                clf.train(X_train_processed, y_train)
                
                # Evaluate
                from evaluator import ModelEvaluator
                y_pred = clf.predict(X_test_processed)
                evaluator = ModelEvaluator(y_test, y_pred)
                
                # Save
                clf.save("models")
                
                # Display metrics
                metrics = evaluator.get_all_metrics()
                
                st.success("Model trained successfully!")
                
                cols = st.columns(4)
                for i, (metric, value) in enumerate(metrics.items()):
                    with cols[i]:
                        st.metric(metric.capitalize(), f"{value:.4f}")
                
                # Classification report
                with st.expander("View Classification Report"):
                    st.text(evaluator.get_classification_report())
                
            except Exception as e:
                st.error(f"Training failed: {str(e)}")
                logger.error(f"Training error: {e}")


def render_dataset_page():
    """Render dataset information page."""
    st.markdown('<p class="section-header">📋 Dataset Information</p>', unsafe_allow_html=True)
    
    try:
        loader = get_data_loader()
        df = loader.load_articles()
        
        st.info(f"Dataset contains **{len(df)}** articles")
        
        # Category distribution
        st.markdown("### Category Distribution")
        cat_counts = loader.get_category_distribution()
        
        fig, ax = plt.subplots(figsize=(10, 6))
        cat_counts.plot(kind='bar', ax=ax, color='#3498db')
        ax.set_xlabel('Category')
        ax.set_ylabel('Count')
        ax.set_title('Articles per Category')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        # Sample articles
        st.markdown("### Sample Articles")
        category = st.selectbox("Select Category", df['category'].unique())
        samples = loader.get_sample_by_category(category, n=3)
        
        for i, (_, row) in enumerate(samples.iterrows(), 1):
            with st.expander(f"Sample {i}: {row['headline'][:100]}..."):
                st.markdown(f"**Category:** {row['category']}")
                st.markdown(f"**Text:** {row['text'][:500]}...")
        
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")


def render_about_page():
    """Render about page."""
    st.markdown('<p class="section-header">ℹ️ About</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ## News Classification & Linguistic Analysis Pipeline
    
    This is a comprehensive NLP pipeline that combines multiple linguistic analysis techniques:
    
    ### Components
    
    1. **Text Preprocessing**
       - Tokenization, lemmatization
       - Stopword removal
       - spaCy-based processing
    
    2. **Category Classification**
       - TF-IDF vectorization
       - Logistic Regression / Naive Bayes
       - Multi-class news categorization
    
    3. **Named Entity Recognition**
       - spaCy pretrained models
       - Extracts PERSON, ORG, GPE, DATE
    
    4. **SVO Extraction**
       - Dependency parsing
       - Subject-Verb-Object triples
    
    5. **Word Sense Disambiguation**
       - Lesk algorithm
       - WordNet integration
    
    6. **Coreference Resolution**
       - spaCy + coreferee
       - Pronoun resolution
    
    ### Technologies
    
    - Python 3.8+
    - spaCy
    - NLTK
    - scikit-learn
    - gensim
    - pandas
    - Streamlit
    
    ### Author
    
    Built as an end-to-end NLP project demonstrating modern natural language processing techniques.
    """)


def main():
    """Main application entry point."""
    render_header()
    page, options = render_sidebar()
    
    if page == "🏠 Home":
        render_home()
    elif page == "📊 Analyze Article":
        render_analyze_page(options)
    elif page == "📈 Model Training":
        render_training_page()
    elif page == "📋 Dataset Info":
        render_dataset_page()
    elif page == "ℹ️ About":
        render_about_page()


if __name__ == "__main__":
    main()
