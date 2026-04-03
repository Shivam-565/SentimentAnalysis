import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="EmoSense", 
    page_icon="🧠", 
    layout="centered"
)

@st.cache_resource
def load_models():
    model = joblib.load('emotion_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer

try:
    model, vectorizer = load_models()
except FileNotFoundError:
    st.error("Model files not found. Please run train_model.py first.")
    st.stop()

st.title("🧠 EmoSense")
st.markdown("Analyze the **Valence** (Positivity) and **Arousal** (Intensity) of any given text. Scores range from 1.0 to 5.0.")

user_input = st.text_area(
    "Enter your sentence below:", 
    height=100, 
    placeholder="E.g., I am absolutely thrilled about the upcoming vacation! It's going to be amazing."
)

if st.button("Predict Emotion 🚀"):
    # Error handling for empty inputs
    if user_input.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing text..."):
            input_vectorized = vectorizer.transform([user_input])
            prediction = model.predict(input_vectorized)[0]
            
            raw_valence = prediction[0]
            raw_arousal = prediction[1]
            
            AMPLIFIER = 3.5
            amplified_valence = 3.0 + ((raw_valence - 3.0) * AMPLIFIER)
            amplified_arousal = 3.0 + ((raw_arousal - 3.0) * AMPLIFIER)

            valence = float(np.clip(amplified_valence, 1.0, 5.0))
            arousal = float(np.clip(amplified_arousal, 1.0, 5.0))

            recognized_words = input_vectorized.nnz

        st.divider()
        st.subheader("📊 Emotion Analysis Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"**Valence Score:** {valence:.2f} / 5.0")
            st.progress(float((valence - 1) / 4)) 
            
            if valence >= 3.3:
                st.write("**Vibe: Positive / Pleasant**")
            elif valence <= 2.7:
                st.write("**Vibe: Negative / Unpleasant**")
            else:
                st.write("**Vibe: Neutral**")

        with col2:
            st.warning(f"**Arousal Score:** {arousal:.2f} / 5.0")
            st.progress(float((arousal - 1) / 4))
            
            if arousal >= 3.3:
                st.write("**Energy: High / Excited**")
            elif arousal <= 2.7:
                st.write("**Energy: Low / Calm**")
            else:
                st.write("**Energy: Moderate**")