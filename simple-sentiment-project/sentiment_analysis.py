"""
Simple Sentiment Analysis on Amazon Reviews
This script analyzes product reviews and builds a sentiment classifier
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from textblob import TextBlob

# Download required NLTK data
print("Downloading NLTK data...")
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

print("\n" + "="*60)
print("AMAZON REVIEW SENTIMENT ANALYSIS")
print("="*60 + "\n")

# ============================================================================
# STEP 1: LOAD THE DATA
# ============================================================================
print("📁 Step 1: Loading data...")

# Load the dataset (make sure Reviews.csv is in the same folder)
df = pd.read_csv('Reviews.csv')

# Use a smaller sample for faster processing (remove this line to use all data)
df = df.sample(n=10000, random_state=42)

print(f"✓ Loaded {len(df)} reviews")
print(f"Columns: {df.columns.tolist()}\n")

# ============================================================================
# STEP 2: PREPARE THE DATA
# ============================================================================
print("🧹 Step 2: Preparing data...")

# Keep only the columns we need
df = df[['Score', 'Text']].copy()

# Remove any missing values
df = df.dropna()

# Create sentiment labels based on score
# Score 1-2 = Negative, Score 3 = Neutral, Score 4-5 = Positive
def get_sentiment(score):
    if score <= 2:
        return 'Negative'
    elif score == 3:
        return 'Neutral'
    else:
        return 'Positive'

df['Sentiment'] = df['Score'].apply(get_sentiment)

print(f"✓ Data prepared: {len(df)} reviews")
print(f"\nSentiment distribution:")
print(df['Sentiment'].value_counts())
print()

# ============================================================================
# STEP 3: CLEAN THE TEXT
# ============================================================================
print("✨ Step 3: Cleaning text...")

def clean_text(text):
    """Clean the review text"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra spaces
    text = ' '.join(text.split())
    
    return text

# Apply cleaning
df['Clean_Text'] = df['Text'].apply(clean_text)

print("✓ Text cleaned\n")

# ============================================================================
# STEP 4: VISUALIZE THE DATA
# ============================================================================
print("📊 Step 4: Creating visualizations...")

# Create output folder for plots
import os
os.makedirs('visualizations', exist_ok=True)

# 1. Sentiment Distribution Chart
plt.figure(figsize=(8, 5))
df['Sentiment'].value_counts().plot(kind='bar', color=['red', 'gray', 'green'])
plt.title('Sentiment Distribution', fontsize=16, fontweight='bold')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('visualizations/sentiment_distribution.png', dpi=300)
print("✓ Saved: sentiment_distribution.png")

# 2. Word Cloud for Positive Reviews
positive_text = ' '.join(df[df['Sentiment'] == 'Positive']['Clean_Text'])
wordcloud_pos = WordCloud(width=800, height=400, background_color='white').generate(positive_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud_pos, interpolation='bilinear')
plt.axis('off')
plt.title('Positive Reviews Word Cloud', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/positive_wordcloud.png', dpi=300)
print("✓ Saved: positive_wordcloud.png")

# 3. Word Cloud for Negative Reviews
negative_text = ' '.join(df[df['Sentiment'] == 'Negative']['Clean_Text'])
wordcloud_neg = WordCloud(width=800, height=400, background_color='white', colormap='Reds').generate(negative_text)

plt.figure(figsize=(10, 5))
plt.imshow(wordcloud_neg, interpolation='bilinear')
plt.axis('off')
plt.title('Negative Reviews Word Cloud', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('visualizations/negative_wordcloud.png', dpi=300)
print("✓ Saved: negative_wordcloud.png\n")

# ============================================================================
# STEP 5: BUILD MACHINE LEARNING MODEL
# ============================================================================
print("🤖 Step 5: Building ML model...")

# For simplicity, let's do binary classification: Positive vs Negative
# Remove neutral reviews
df_binary = df[df['Sentiment'] != 'Neutral'].copy()

# Convert sentiment to numbers (0 = Negative, 1 = Positive)
df_binary['Label'] = df_binary['Sentiment'].apply(lambda x: 1 if x == 'Positive' else 0)

# Split the data
X = df_binary['Clean_Text']
y = df_binary['Label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# Convert text to numbers using CountVectorizer
vectorizer = CountVectorizer(max_features=1000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train a Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

print("✓ Model trained!")

# ============================================================================
# STEP 6: EVALUATE THE MODEL
# ============================================================================
print("\n📈 Step 6: Evaluating model...")

# Make predictions
y_pred = model.predict(X_test_vec)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Model Accuracy: {accuracy:.2%}")

# Detailed metrics
print("\nDetailed Metrics:")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Negative', 'Positive'], 
            yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('visualizations/confusion_matrix.png', dpi=300)
print("\n✓ Saved: confusion_matrix.png")

# ============================================================================
# STEP 7: TEST WITH NEW REVIEWS
# ============================================================================
print("\n🧪 Step 7: Testing with sample reviews...")

# Function to predict sentiment of new review
def predict_sentiment(review_text):
    """Predict sentiment of a new review"""
    # Clean the text
    cleaned = clean_text(review_text)
    
    # Vectorize
    vectorized = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(vectorized)[0]
    probability = model.predict_proba(vectorized)[0]
    
    sentiment = 'Positive' if prediction == 1 else 'Negative'
    confidence = probability[prediction] * 100
    
    return sentiment, confidence

# Test samples
test_reviews = [
    "This product is absolutely amazing! Best purchase ever!",
    "Terrible quality. Waste of money. Very disappointed.",
    "It's okay, nothing special but does the job."
]

print("\nSample Predictions:")
print("-" * 60)
for review in test_reviews:
    sentiment, confidence = predict_sentiment(review)
    print(f"Review: {review}")
    print(f"→ Sentiment: {sentiment} (Confidence: {confidence:.1f}%)\n")

# ============================================================================
# STEP 8: SAVE THE MODEL
# ============================================================================
print("💾 Step 8: Saving model...")

import pickle

# Save the model and vectorizer
with open('sentiment_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("✓ Model saved: sentiment_model.pkl")
print("✓ Vectorizer saved: vectorizer.pkl")

# ============================================================================
# DONE!
# ============================================================================
print("\n" + "="*60)
print("✅ ANALYSIS COMPLETE!")
print("="*60)
print("\nWhat was created:")
print("1. Visualizations in 'visualizations/' folder")
print("2. Trained ML model saved as 'sentiment_model.pkl'")
print("3. Text vectorizer saved as 'vectorizer.pkl'")
print("\nNext step: Run the dashboard with 'streamlit run dashboard.py'")
print("="*60 + "\n")
