import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Wine Review Sentiment Analyzer",
    page_icon="🍷",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "./wine_sentiment_model"  # <-- your OLD working model folder

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
model.eval()

# ---------------- UI HEADER ----------------
st.markdown(
    """
    <h1 style="text-align:center;">🍷 Wine Review Sentiment Analyzer</h1>
    <p style="text-align:center; color:#9aa0a6;">
    Write a detailed wine review mentioning taste, aroma, finish, or balance.
    </p>
    """,
    unsafe_allow_html=True
)

st.info(
    "💡 **Writing tips:** Use words like *smooth, rich, fruity, balanced* (positive) or "
    "*bitter, harsh, sour* (negative) for clearer results."
)

# ---------------- INPUT ----------------
review = st.text_area(
    "✍️ Enter your wine review (minimum 5 words)",
    placeholder="Example: This wine has a smooth finish with rich fruity flavors and balanced acidity.",
    height=120
)

# ---------------- ANALYZE ----------------
if st.button("🔍 Analyze Sentiment"):
    if len(review.split()) < 5:
        st.warning("⚠️ Please write at least 5 words.")
    else:
        inputs = tokenizer(review, return_tensors="pt", truncation=True, padding=True)

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)[0]
        pred = torch.argmax(probs).item()

        labels = {0: "Negative", 1: "Neutral", 2: "Positive"}
        sentiment = labels[pred]

        color_map = {
            "Positive": "#1f7a1f",
            "Neutral": "#b58900",
            "Negative": "#8b0000"
        }

        # ---------------- RESULT CARD ----------------
        st.markdown(
            f"""
            <div style="
                background-color:{color_map[sentiment]};
                padding:18px;
                border-radius:12px;
                color:white;
                font-size:20px;
                text-align:center;
                margin-top:15px;
            ">
            Sentiment: <b>{sentiment}</b>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ---------------- CONFIDENCE ----------------
        st.subheader("📊 Confidence")
        st.progress(float(probs[2]))
        st.write(f"Positive: **{probs[2]*100:.2f}%**")

        st.progress(float(probs[1]))
        st.write(f"Neutral: **{probs[1]*100:.2f}%**")

        st.progress(float(probs[0]))
        st.write(f"Negative: **{probs[0]*100:.2f}%**")

        # ---------------- KEYWORD FEEDBACK ----------------
        positive_words = ["smooth", "great", "excellent", "rich", "fruity", "balanced", "amazing"]
        negative_words = ["bitter", "bad", "harsh", "poor", "sour", "thin"]
        neutral_words  = ["average", "okay", "decent", "fine"]

        found_pos = [w for w in positive_words if w in review.lower()]
        found_neg = [w for w in negative_words if w in review.lower()]
        found_neu = [w for w in neutral_words if w in review.lower()]

        st.subheader("🧠 Why this result?")

        if found_pos:
            st.success(f"Positive keywords detected: {', '.join(found_pos)}")
        if found_neg:
            st.error(f"Negative keywords detected: {', '.join(found_neg)}")
        if found_neu:
            st.info(f"Neutral keywords detected: {', '.join(found_neu)}")

        if not (found_pos or found_neg or found_neu):
            st.write("No strong keywords detected — sentiment inferred from overall sentence structure.")

# ---------------- FOOTER ----------------
st.markdown(
    "<hr><p style='text-align:center; color:gray;'>Built with ❤️ By Shaurya Seth & Streamlit</p>",
    unsafe_allow_html=True
)
