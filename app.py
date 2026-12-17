import re
import nltk
import numpy as np
import streamlit as st
import trafilatura
from pypdf import PdfReader
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="Pure NLP Summarizer", layout="centered")
st.title("News & Research Paper Summarizer (Pure NLP)")
st.markdown("Built with **NLTK + TF-IDF** — fast, lightweight extractive summarization and keyword extraction.")

@st.cache_resource
def init_nltk():
    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
        nltk.download(pkg, quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()

stop_words, lemmatizer = init_nltk()

def preprocess_nlp(text: str) -> str:
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    tokens = word_tokenize(text)
    return " ".join([lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 2])

def extract_top_keywords(text: str, top_n: int = 5) -> list:
    cleaned = preprocess_nlp(text)
    if not cleaned.strip():
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50)
    mat = vec.fit_transform([cleaned]).toarray()[0]
    words = vec.get_feature_names_out()
    return [words[i] for i in np.argsort(mat)[::-1][:top_n] if mat[i] > 0]

def summarize_extractive_nlp(text: str, num_sentences: int = 3) -> str:
    sentences = sent_tokenize(text.strip())
    if len(sentences) <= num_sentences:
        return text.strip()
    cleaned_sents = [preprocess_nlp(s) for s in sentences]
    mat = TfidfVectorizer().fit_transform(cleaned_sents).toarray()
    scores = [(i, row.sum() / max(len(cleaned_sents[i].split()), 1)) for i, row in enumerate(mat)]
    top_idx = sorted([i for i, _ in sorted(scores, key=lambda x: x[1], reverse=True)[:num_sentences]])
    return " ".join([sentences[i] for i in top_idx])

tab1, tab2, tab3 = st.tabs(["Paste Text", "Upload PDF", "Article URL"])
article_text = ""

with tab1:
    pasted = st.text_area("Paste news article or research paper text:", height=220)
    if pasted:
        article_text = pasted

with tab2:
    pdf_file = st.file_uploader("Upload PDF document", type=["pdf"])
    if pdf_file:
        reader = PdfReader(pdf_file)
        article_text = "\n".join([p.extract_text() for p in reader.pages[:10] if p.extract_text()])
        st.info(f"Extracted {len(article_text.split())} words from PDF.")

with tab3:
    url = st.text_input("Enter news article URL:")
    if url.strip():
        html = trafilatura.fetch_url(url.strip())
        article_text = trafilatura.extract(html) if html else ""
        if article_text:
            st.info(f"Fetched {len(article_text.split())} words from link.")

num_sents = st.slider("Number of Summary Sentences", 1, 8, 3)

if st.button("Summarize", type="primary"):
    if len(article_text.split()) < 30:
        st.warning("Please provide at least 30 words.")
    else:
        summary = summarize_extractive_nlp(article_text, num_sentences=num_sents)
        keywords = extract_top_keywords(article_text, top_n=5)

        st.subheader("Extractive Summary")
        st.success(summary)

        if keywords:
            st.subheader("Top Keywords (TF-IDF)")
            st.write(", ".join([f"`{kw}`" for kw in keywords]))

        txt_out = f"SUMMARY\n-------\n{summary}\n\nKEYWORDS: {', '.join(keywords)}\n"
        md_out = f"# Summary\n\n{summary}\n\n## Keywords\n{', '.join(keywords)}\n"
        c1, c2 = st.columns(2)
        c1.download_button("Download (.txt)", txt_out, "summary.txt", "text/plain")
        c2.download_button("Download (.md)", md_out, "summary.md", "text/markdown")
