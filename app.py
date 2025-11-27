import streamlit as st
import pickle
import string
from nltk.corpus import stopwords
import nltk
from nltk.stem.porter import PorterStemmer

# Ensure NLTK data
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

ps = PorterStemmer()

# ---------------------------
# Preprocess Function
# ---------------------------
def preprocess_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = [i for i in text if i.isalnum()]
    text = y[:]
    y.clear()

    for i in text:
        if i not in stopwords.words("english") and i not in string.punctuation:
            y.append(ps.stem(i))

    return " ".join(y)

# ---------------------------
# Load Model + Vectorizer
# ---------------------------
try:
    tfidf = pickle.load(open("model/vectorizer.pkl", "rb"))
    model = pickle.load(open("model/model.pkl", "rb"))
except FileNotFoundError:
    st.error("❌ Model files not found. Please run train_model.py first.")
    st.stop()

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(
    page_title="Spam Classifier",
    page_icon="📨",
    layout="centered",
)

st.markdown(
    """
    <h1 style='text-align:center; font-size:42px; margin-bottom:5px;'>📨 Email/SMS Spam Classifier</h1>
    <p style='text-align:center; font-size:18px; color:gray;'>
        Detect spam instantly using Machine Learning
    </p>
    """,
    unsafe_allow_html=True,
)

st.write("---")

# Sample Inputs in Cards
col1, col2 = st.columns(2)

with col1:
    st.markdown("### Sample Spam")
    st.info("Try one of these spam examples:")
    if st.button("🎁 Win Lottery"):
        st.session_state["input_sms"] = (
            "Congratulations! You've won a $1000 Walmart gift card. Click the link to claim."
        )
    if st.button("⚠️ Urgent Prize"):
        st.session_state["input_sms"] = (
            "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt NOW"
        )

with col2:
    st.markdown("### Sample Ham")
    st.success("Try a normal human message:")
    if st.button("🍽️ Lunch Plan"):
        st.session_state["input_sms"] = "Hey, are we still on for lunch today?"
    if st.button("👩‍👦 Mom Message"):
        st.session_state["input_sms"] = "Mom, I'll be home late tonight. Don't wait up."

# Text input box card
st.markdown("### Enter your message below")
input_sms = st.text_area(
    "",
    value=st.session_state.get("input_sms", ""),
    height=130,
    placeholder="Type the SMS or email message here...",
)

st.write("")

# Predict Button
predict_btn = st.button(
    "Predict",
    help="Click to classify the message",
)

# ---------------------------
# Prediction Logic
# ---------------------------
if predict_btn:
    if not input_sms.strip():
        st.warning("⚠️ Please enter a message.")
    else:
        transformed_sms = preprocess_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        st.write("---")

        if result == 1:
            st.markdown(
                """
                <div style='text-align:center; padding:25px; 
                background-color:#ffdddd; border-radius:15px; border:1px solid #ff6a6a;'>
                    <h2 style='color:#c40000;'>🚫 This Message is SPAM</h2>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style='text-align:center; padding:25px; 
                background-color:#ddffdd; border-radius:15px; border:1px solid #4caf50;'>
                    <h2 style='color:#1b7d2b;'>✅ This Message is NOT Spam</h2>
                </div>
                """,
                unsafe_allow_html=True,
            )
