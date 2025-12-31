import streamlit as st
import nltk
import re

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- NLTK SETUP ----------------
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Resume Parser AI",
    page_icon="📄",
    layout="centered"
)

# ---------------- PREMIUM UI (WHITE + RUST ORANGE) ----------------
st.markdown("""
<style>

/* Page background */
.stApp {
    background: linear-gradient(180deg, #FFFFFF 0%, #FFF7F2 100%);
}

/* Title with gradient */
h1 {
    font-size: 44px;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(90deg, #C24E00, #FF8C42);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 18px;
    color: #555;
    margin-bottom: 40px;
}

/* Upload card */
section[data-testid="stFileUploader"] {
    background: linear-gradient(135deg, #FFF4EC, #FFFFFF);
    border: 2px solid #FF8C42;
    border-radius: 18px;
    padding: 28px;
    box-shadow: 0 12px 30px rgba(194, 78, 0, 0.18);
}

/* Success alert */
.stAlert-success {
    background: linear-gradient(90deg, #E8F9F0, #F4FFF9);
    border-left: 6px solid #28A745;
}

/* Score card */
.score-card {
    background: linear-gradient(135deg, #C24E00, #FF8C42);
    color: white;
    padding: 32px;
    border-radius: 22px;
    text-align: center;
    margin-top: 40px;
    box-shadow: 0 20px 45px rgba(194, 78, 0, 0.35);
    position: relative;
    overflow: hidden;
}

/* Glow effect */
.score-card::after {
    content: "";
    position: absolute;
    top: -50%;
    right: -30%;
    width: 220px;
    height: 220px;
    background: rgba(255,255,255,0.15);
    border-radius: 50%;
}

/* Score text */
.score-card h2 {
    font-size: 22px;
    margin-bottom: 10px;
    letter-spacing: 1px;
}

.score-card h1 {
    font-size: 52px;
    font-weight: 900;
    margin: 0;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    background: none !important;
}
.score-card h2 {
    color: #FFE6D5;
}
/* Result label */
.result-text {
    text-align: center;
    font-size: 20px;
    margin-top: 22px;
    font-weight: 600;
}

/* Footer */
.footer {
    margin-top: 60px;
    text-align: center;
    color: #777;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("Resume Parser AI")
st.markdown(
    "<div class='subtitle'>Upload a resume to analyze skills and generate an AI-based relevance score</div>",
    unsafe_allow_html=True
)

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader(
    "Upload Resume (TXT format only)",
    type=["txt"]
)

# ---------------- TEXT CLEANING ----------------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    return " ".join(tokens)

# ---------------- MODEL SETUP ----------------
base_resumes = [
    "Python developer with machine learning experience",
    "Web developer skilled in HTML CSS JavaScript",
    "Data scientist with statistics and python skills",
    "Project manager with leadership and communication skills",
    "AI engineer with deep learning and NLP experience"
]

cleaned_base = [clean_text(r) for r in base_resumes]

vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(cleaned_base)

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

# ---------------- SCORING ----------------
if uploaded_file is not None:
    resume_text = uploaded_file.read().decode("utf-8")
    cleaned_resume = clean_text(resume_text)

    resume_vector = vectorizer.transform([cleaned_resume])
    similarity = cosine_similarity(resume_vector, kmeans.cluster_centers_)
    score = round(similarity.max() * 10, 2)

    st.success("Resume analyzed successfully!")

    st.markdown(f"""
    <div class="score-card">
        <h2>Resume Score</h2>
        <h1>{score} / 10</h1>
    </div>
    """, unsafe_allow_html=True)

    if score >= 7:
        st.markdown("<div class='result-text'>✅ Strong Resume</div>", unsafe_allow_html=True)
    elif score >= 4:
        st.markdown("<div class='result-text'>⚠️ Average Resume</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-text'>❌ Needs Improvement</div>", unsafe_allow_html=True)

# ---------------- FOOTER ----------------
st.markdown(
    "<div class='footer'>© 2025 Resume Parser AI | Internship Project</div>",
    unsafe_allow_html=True
)
