# app.py
import numpy as np
import pandas as pd
import streamlit as st
import re
import warnings
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')

# --- Load and preprocess dataset ---
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    df = df.fillna(' ')
    df['content'] = df['author'] + " " + df['title']
    return df

df = load_data()

# --- Text preprocessing and stemming ---
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    if not isinstance(text, str):
        return ''
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower().split()
    text = [ps.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

df['content'] = df['content'].apply(preprocess_text)

# --- Features and labels ---
X = df['content'].values
y = df['label'].values

# --- TF-IDF Vectorization ---
vector = TfidfVectorizer(max_features=5000)
vector.fit(X)
X = vector.transform(X)

# --- Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=1
)

# --- Model Training ---
model = LogisticRegression()
model.fit(X_train, y_train)

# --- Streamlit Web App ---
st.title("📰 Fake News Detector By Ajay")

input_text = st.text_input("Enter a news article:")

def predict_news(text):
    text = preprocess_text(text)  # Preprocess the input same as training
    text_vect = vector.transform([text])
    pred = model.predict(text_vect)[0]
    return pred


if input_text:
    result = predict_news(input_text)
    if result == 1:
        st.error("⚠️ The News is Fake")
    else:
        st.success("✅ The News is Real")