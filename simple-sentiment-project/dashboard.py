"""
Simple Streamlit Dashboard for Sentiment Analysis
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import pickle
import re
from PIL import Image
import os

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="🌟",
    layout="wide"
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def clean_text(text):
    """Clean the review text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = ' '.join(text.split())
    return text

@st.cache_resource
def load_model():
    """Load the saved model and vectorizer"""
    try:
        with open('sentiment_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except:
        return None, None

def predict_sentiment(text, model, vectorizer):
    """Predict sentiment of text"""
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]
    
    sentiment = 'Positive 😊' if prediction == 1 else 'Negative 😞'
    confidence = probability[prediction] * 100
    
    return sentiment, confidence

# ============================================================================
# MAIN DASHBOARD
# ============================================================================

# Title
st.title("🌟 Amazon Review Sentiment Analysis Dashboard")
st.markdown("Analyze the sentiment of product reviews using Machine Learning")
st.markdown("---")

# Sidebar
st.sidebar.header("About This Project")
st.sidebar.info(
    "This dashboard uses a Machine Learning model "
    "trained on Amazon reviews to predict whether "
    "a review is Positive or Negative."
)

st.sidebar.markdown("### How to use:")
st.sidebar.markdown("1. Type or paste a review")
st.sidebar.markdown("2. Click 'Analyze Sentiment'")
st.sidebar.markdown("3. See the prediction!")

st.sidebar.markdown("---")
st.sidebar.markdown("**Tech Stack:**")
st.sidebar.markdown("- Python, Scikit-learn")
st.sidebar.markdown("- Streamlit")
st.sidebar.markdown("- NLP & ML")

# Load model
model, vectorizer = load_model()

if model is None:
    st.error("⚠️ Model not found! Please run 'sentiment_analysis.py' first to train the model.")
    st.stop()

# ============================================================================
# TAB 1: SENTIMENT PREDICTOR
# ============================================================================

tab1, tab2, tab3 = st.tabs(["🔮 Predict Sentiment", "📊 Visualizations", "ℹ️ About"])

with tab1:
    st.header("Try the Sentiment Analyzer")
    
    # Text input
    user_input = st.text_area(
        "Enter a product review:",
        placeholder="Example: This product is amazing! I love it so much...",
        height=150
    )
    
    # Predict button
    if st.button("🚀 Analyze Sentiment", type="primary"):
        if user_input.strip():
            with st.spinner("Analyzing..."):
                sentiment, confidence = predict_sentiment(user_input, model, vectorizer)
                
                # Display results
                st.success("Analysis Complete!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Sentiment", sentiment)
                
                with col2:
                    st.metric("Confidence", f"{confidence:.1f}%")
                
                # Visual feedback
                if "Positive" in sentiment:
                    st.balloons()
                    st.info("🎉 This review has a positive sentiment!")
                else:
                    st.warning("😔 This review has a negative sentiment.")
        else:
            st.warning("Please enter a review to analyze!")
    
    # Examples
    st.markdown("---")
    st.subheader("Try these examples:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Example: Positive Review"):
            example = "This product exceeded my expectations! Great quality and fast shipping. Highly recommend!"
            st.text_area("Review:", example, height=100, key="pos_example")
            sentiment, confidence = predict_sentiment(example, model, vectorizer)
            st.success(f"**{sentiment}** - Confidence: {confidence:.1f}%")
    
    with col2:
        if st.button("Example: Negative Review"):
            example = "Very disappointed. Product broke after 2 days. Poor quality and terrible customer service."
            st.text_area("Review:", example, height=100, key="neg_example")
            sentiment, confidence = predict_sentiment(example, model, vectorizer)
            st.error(f"**{sentiment}** - Confidence: {confidence:.1f}%")

# ============================================================================
# TAB 2: VISUALIZATIONS
# ============================================================================

with tab2:
    st.header("Project Visualizations")
    st.markdown("These visualizations were generated during model training.")
    
    # Check if visualization files exist
    viz_dir = "visualizations"
    
    if os.path.exists(viz_dir):
        col1, col2 = st.columns(2)
        
        # Sentiment Distribution
        with col1:
            if os.path.exists(f"{viz_dir}/sentiment_distribution.png"):
                st.subheader("Sentiment Distribution")
                st.image(f"{viz_dir}/sentiment_distribution.png", use_container_width=True)
        
        # Confusion Matrix
        with col2:
            if os.path.exists(f"{viz_dir}/confusion_matrix.png"):
                st.subheader("Model Confusion Matrix")
                st.image(f"{viz_dir}/confusion_matrix.png", use_container_width=True)
        
        # Word Clouds
        st.markdown("---")
        col3, col4 = st.columns(2)
        
        with col3:
            if os.path.exists(f"{viz_dir}/positive_wordcloud.png"):
                st.subheader("Positive Reviews Word Cloud")
                st.image(f"{viz_dir}/positive_wordcloud.png", use_container_width=True)
        
        with col4:
            if os.path.exists(f"{viz_dir}/negative_wordcloud.png"):
                st.subheader("Negative Reviews Word Cloud")
                st.image(f"{viz_dir}/negative_wordcloud.png", use_container_width=True)
    else:
        st.warning("No visualizations found. Run 'sentiment_analysis.py' first to generate them!")

# ============================================================================
# TAB 3: ABOUT
# ============================================================================

with tab3:
    st.header("About This Project")
    
    st.markdown("""
    ### 🎯 Project Goal
    This project demonstrates sentiment analysis on Amazon product reviews using Natural Language Processing (NLP) 
    and Machine Learning.
    
    ### 🛠️ How It Works
    1. **Data Collection**: Uses Amazon Fine Food Reviews dataset
    2. **Text Preprocessing**: Cleans and processes review text
    3. **Feature Extraction**: Converts text to numerical features using CountVectorizer
    4. **Model Training**: Trains a Logistic Regression classifier
    5. **Prediction**: Classifies new reviews as Positive or Negative
    
    ### 📊 Model Details
    - **Algorithm**: Logistic Regression
    - **Features**: Bag of Words (top 1000 words)
    - **Classes**: Positive / Negative
    
    ### 🚀 Technologies Used
    - **Python**: Programming language
    - **Pandas & NumPy**: Data manipulation
    - **Scikit-learn**: Machine learning
    - **NLTK**: Text processing
    - **Streamlit**: Web dashboard
    - **Matplotlib & Seaborn**: Visualizations
    
    ### 📁 Project Structure
    ```
    simple-sentiment-project/
    ├── sentiment_analysis.py    # Main analysis script
    ├── dashboard.py              # This dashboard
    ├── requirements.txt          # Dependencies
    ├── README.md                 # Documentation
    ├── sentiment_model.pkl       # Trained model
    ├── vectorizer.pkl            # Text vectorizer
    └── visualizations/           # Generated plots
    ```
    
    ### 👨‍💻 Created By
    **Your Name**  
    Data Science Student  
    [GitHub](https://github.com/yourusername) | [LinkedIn](https://linkedin.com/in/yourprofile)
    
    ---
    *This is a portfolio project demonstrating data science and ML skills.*
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Made with ❤️ using Streamlit | Sentiment Analysis Project 2025"
    "</div>",
    unsafe_allow_html=True
)
