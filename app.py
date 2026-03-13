# ===========================================
# app.py – Multi-Language Emotion Detection (FULLY FIXED)
# ===========================================

import streamlit as st
import joblib
import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from deep_translator import GoogleTranslator

# ===========================================
# STEP 1: Download NLTK resources ONCE (Streamlit-safe)
# ===========================================
@st.cache_data
def download_nltk_data():
    """Download required NLTK data once and cache it"""
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    return True

# Initialize NLTK on first run
if 'nltk_initialized' not in st.session_state:
    download_nltk_data()
    st.session_state.nltk_initialized = True

# Global objects (initialized after NLTK download)
stop_words = set(stopwords.words('english'))
lemm = WordNetLemmatizer()

# ===========================================
# STEP 2: Load Model & Vectorizer
# ===========================================
@st.cache_resource
def load_models():
    """Load models with caching for performance"""
    svm_model = joblib.load("emotion_model.pkl")
    tfidf_vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return svm_model, tfidf_vectorizer

svm_model, tfidf_vectorizer = load_models()

# Emotion labels mapping
emotion_map = {
    "Angry": "Angry 😠",
    "Fear": "Fear 😨", 
    "Happy": "Happy 😊",
    "Neutral": "Neutral 😐",
    "Sad": "Sad 😢"
}

# ===========================================
# STEP 3: Text Cleaning Function (FIXED)
# ===========================================
def clean_text(text, stop_words):
    """Clean and preprocess text for emotion analysis"""
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase and remove URLs
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    
    # Keep only letters and spaces
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    
    # Lemmatize and remove stopwords
    cleaned_words = [lemm.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(cleaned_words)

# ===========================================
# STEP 4: Prediction Function (FIXED)
# ===========================================
def multilingual_emotion_predict(text):
    """Complete multilingual emotion prediction pipeline"""
    if not text or not text.strip():
        return None
    
    # Step 1: Translate to English (auto-detect language)
    try:
        translated = GoogleTranslator(source='auto', target='en').translate(text)
    except Exception:
        translated = text  # Fallback to original text
    
    # Step 2: Clean text using FIXED function
    cleaned = clean_text(translated, stop_words)
    
    # Step 3: Vectorize and predict
    vec = tfidf_vectorizer.transform([cleaned])
    pred_label = svm_model.predict(vec)[0]
    
    # Step 4: Calculate confidence score
    try:
        if hasattr(svm_model, "decision_function"):
            score = svm_model.decision_function(vec)
            pred_idx = list(svm_model.classes_).index(pred_label)
            confidence = 1 / (1 + np.exp(-score[0][pred_idx]))
        else:
            confidence = 1.0
    except Exception:
        confidence = 1.0
    
    confidence = round(float(confidence) * 100, 2)
    
    # Step 5: Translate emotion back to original language
    try:
        emotion_native = GoogleTranslator(source='en', target='auto').translate(emotion_map[pred_label])
    except Exception:
        emotion_native = emotion_map[pred_label]
    
    return {
        "original_text": text,
        "translated_text": translated,
        "cleaned_text": cleaned,
        "emotion": emotion_map[pred_label],
        "emotion_native": emotion_native,
        "confidence": confidence,
        "predicted_label": pred_label
    }

# ===========================================
# STEP 5: Streamlit UI (IMPROVED)
# ===========================================
st.set_page_config(
    page_title="🌍 Multi-Language Emotion Detection", 
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Multi-Language Emotion Detection")
st.markdown("Detect emotions from **any language** (Tamil, Hindi, Spanish, English…)")

# Input section
st.markdown("---")
user_text = st.text_area(
    "Enter text here:", 
    placeholder="Type your message in any language...",
    height=150
)

# Analyze button
if st.button("🌐 **Detect Emotion**", type="primary"):
    if user_text.strip() == "":
        st.warning("⚠️ Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing emotions..."):
            result = multilingual_emotion_predict(user_text)
            
            if result:
                # Results section
                st.markdown("## 📊 **Analysis Results**")
                
                # Main metrics
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.metric("🎭 Detected Emotion", result["emotion"], delta=None)
                with col2:
                    st.metric("📈 Confidence", f"{result['confidence']}%", delta=None)
                
                # Detailed breakdown
                st.markdown("### 📋 **Detailed Analysis**")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown("**📝 Original Text**")
                    st.write(result["original_text"])
                
                with col2:
                    st.markdown("**🌐 Translated (English)**")
                    st.write(result["translated_text"])
                
                with col3:
                    st.markdown("**🧹 Cleaned Text**")
                    st.caption(result["cleaned_text"])
                
                # Native emotion
                st.markdown("### 🌍 **Emotion in Your Language**")
                st.success(result["emotion_native"])

# Footer
st.markdown("---")