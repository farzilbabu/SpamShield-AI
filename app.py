import streamlit as st
import joblib

# Load trained model
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Page configuration
st.set_page_config(
    page_title="SpamShield AI",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #172554);
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.subtitle {
    color: #a5b4fc !important;
    text-align: center;
    font-size: 17px;
}

.stTextArea textarea {
    background-color: #1e293b;
    color: white;
    border-radius: 12px;
}

.stButton button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border-radius: 10px;
    border: none;
    width: 100%;
    height: 45px;
    font-weight: bold;
}

.stButton button:hover {
    border: 1px solid white;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.markdown("<h1 style='text-align:center;'>SpamShield AI</h1>",
            unsafe_allow_html=True)

st.markdown(
    "<p class='subtitle'>Intelligent Message Spam Detection Powered by Machine Learning</p>",
    unsafe_allow_html=True
)

st.divider()

# Model information
col1, col2 = st.columns(2)

with col1:
    st.metric("Model Accuracy", "97.31%")

with col2:
    st.metric("Algorithm", "Logistic Regression")

st.divider()

# Input section
st.subheader("Analyze Your Message")

message = st.text_area(
    "Enter your message below:",
    placeholder="Example: Congratulations! You won a free prize...",
    height=150
)

# Prediction
if st.button("Analyze Message"):

    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        message_tfidf = vectorizer.transform([message])

        prediction = model.predict(message_tfidf)[0]

        probabilities = model.predict_proba(message_tfidf)[0]

        confidence = max(probabilities) * 100

        if prediction == "spam":
            st.error("SPAM MESSAGE DETECTED!")

        else:
            st.success("LEGITIMATE MESSAGE (HAM)")

        st.write("### Prediction Confidence")
        st.progress(float(confidence / 100))
        st.write(f"Confidence: **{confidence:.2f}%**")

        # Save history
        st.session_state.history.append({
            "message": message,
            "prediction": prediction.upper(),
            "confidence": f"{confidence:.2f}%"
        })

st.divider()

# Message history
st.subheader("Recent Analysis")

if st.session_state.history:

    for item in reversed(st.session_state.history[-5:]):

        st.write("**Message:**", item["message"])
        st.write("**Prediction:**", item["prediction"])
        st.write("**Confidence:**", item["confidence"])
        st.divider()

else:
    st.info("Your analyzed messages will appear here.")

# Footer
st.markdown(
    "<p style='text-align:center;color:#94a3b8;'>"
    "Built with Python, Scikit-learn and Streamlit"
    "</p>",
    unsafe_allow_html=True
)